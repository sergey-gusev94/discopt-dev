"""Independent finite assignment oracles for the optional count presolver."""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
import time
from fractions import Fraction

import discopt.modeling as dm
import discopt.solver as solver_module
import pytest
from discopt import SolverTuning
from discopt.modeling.core import BinaryOp, Constant, SumOverExpression
from discopt.solvers import constrained_counts
from discopt.solvers.constrained_counts import _Source, _Unsupported, solve_constrained_counts


def build(n=5, groups=3, signed=False, coupled=False, maximize=False, reverse=False, flat=False):
    model = dm.Model("ordered_quota_assignment")
    indices = list(itertools.product(range(n), range(groups)))
    if reverse:
        indices.reverse()
    variables = {(i, g): model.binary(f"choice_{i}_{g}") for i, g in indices}
    costs = [[-i * g + 2 * g for g in range(groups)] for i in range(n)]
    profile = [
        [d * d - 2 * n * n if signed else (g + 1) * d * d + 1 for d in range(1, n)]
        for g in range(groups)
    ]
    if flat:
        profile[1] = [3] * (n - 1)
    for i in range(n):
        model.subject_to(sum(variables[i, g] for g in range(groups)) == 1)
    model.subject_to(sum(variables[i, 0] for i in range(n)) >= 1)
    model.subject_to(sum(variables[i, 1] for i in range(n)) <= n - 2)
    if coupled:
        # Item-row potentials are constant on the original assignment set.
        model.subject_to(
            sum((i + g + 1) * variables[i, g] for i in range(n) for g in range(groups))
            <= sum(range(n)) + 2 * n
        )
    expression = sum(costs[i][g] * variables[i, g] for i in range(n) for g in range(groups))
    expression += sum(
        profile[g][j - i - 1] * variables[i, g] * variables[j, g]
        for g in range(groups)
        for i in range(n)
        for j in range(i + 1, n)
    )
    expression += 7
    if maximize:
        model.maximize(-expression)
    else:
        model.minimize(expression)
    return model, variables, costs, profile


def exhaustive(n, groups, costs, profile, coupled):
    feasible = []
    for assignment in itertools.product(range(groups), repeat=n):
        counts = [assignment.count(g) for g in range(groups)]
        if counts[0] < 1 or counts[1] > n - 2:
            continue
        if coupled and sum((g + 1) * counts[g] for g in range(groups)) > 2 * n:
            continue
        value = 7 + sum(costs[i][assignment[i]] for i in range(n))
        value += sum(
            profile[assignment[i]][j - i - 1]
            for i in range(n)
            for j in range(i + 1, n)
            if assignment[i] == assignment[j]
        )
        feasible.append(value)
    assert feasible, "the independent oracle traversed no feasible assignment"
    return min(feasible)


@pytest.mark.parametrize("n,groups", [(4, 2), (5, 3), (6, 3)])
@pytest.mark.parametrize(
    "signed,coupled,maximize,reverse",
    [
        (False, False, False, False),
        (True, False, False, True),
        (False, True, False, True),
        (True, True, True, False),
    ],
)
def test_complete_original_assignment_oracle(n, groups, signed, coupled, maximize, reverse):
    model, variables, costs, profile = build(n, groups, signed, coupled, maximize, reverse)
    result = solve_constrained_counts(
        model, started=time.perf_counter(), deadline=time.perf_counter() + 10
    )
    assert result is not None
    optimum = exhaustive(n, groups, costs, profile, coupled)
    if maximize:
        optimum = -optimum
    assert result.status == "optimal" and result.gap_certified
    assert result.objective == result.bound == optimum
    assert result.bound_source == "exact_search"
    for i in range(n):
        assert sum(float(result.x[variables[i, g].name]) for g in range(groups)) == 1
    assert result.solver_stats["constrained_counts/completed_steps"] > 0
    # With two groups every count budget is a one-coordinate interval.
    assert result.solver_stats["constrained_counts/dynamic_program"] == int(
        not coupled or groups == 2
    )


def test_public_nl_entry_and_exact_option(tmp_path, monkeypatch):
    monkeypatch.setenv("DISCOPT_CONSTRAINED_COUNTS", "1")
    model, _, costs, profile = build(6, 3, coupled=True)
    path = tmp_path / "quota.nl"
    model.to_nl(str(path))
    fresh = dm.from_nl(str(path))
    result = fresh.solve(time_limit=600, max_nodes=20, threads=1, deterministic=True)
    assert result.algorithm_route.startswith("constrained-counts:")
    assert result.objective == exhaustive(6, 3, costs, profile, True)


def test_a_flat_profile_is_allowed_when_another_group_identifies_the_common_order():
    model, _, costs, profile = build(6, 3, coupled=True, reverse=True, flat=True)
    result = solve_constrained_counts(
        model, started=time.perf_counter(), deadline=time.perf_counter() + 10
    )
    assert result is not None
    assert result.objective == exhaustive(6, 3, costs, profile, True)


@pytest.mark.parametrize("damage", ["domain", "coupling", "foreign", "parameter", "monge"])
def test_unsupported_sources_decline_without_model_changes(damage):
    model, variables, _, _ = build()
    if damage == "domain":
        variables[0, 0].ub = 0
    elif damage == "coupling":
        model.subject_to(variables[0, 0] + variables[1, 1] <= 1)
    elif damage == "foreign":
        other = dm.Model().binary("foreign")
        model._objective.expression = model._objective.expression + other
    elif damage == "parameter":
        model.parameter("unused_parameter", value=1)
    else:
        # Nonmonotone increments across items cannot be made Monge by group order.
        model._objective.expression += 100 * variables[2, 1]
    before = tuple((id(v), float(v.lb), float(v.ub)) for v in model._variables)
    rows = tuple(id(r) for r in model._constraints)
    assert (
        solve_constrained_counts(
            model, started=time.perf_counter(), deadline=time.perf_counter() + 10
        )
        is None
    )
    assert before == tuple((id(v), float(v.lb), float(v.ub)) for v in model._variables)
    assert rows == tuple(id(r) for r in model._constraints)


@pytest.mark.parametrize("erasure", ["zero_multiplier", "zero_power"])
def test_erased_undefined_operand_is_refused(erasure):
    model, variables, _, _ = build()
    invalid = BinaryOp("/", Constant(1), variables[0, 0])
    hidden = (
        BinaryOp("*", Constant(0), invalid)
        if erasure == "zero_multiplier"
        else BinaryOp("**", invalid, Constant(0))
    )
    model._objective.expression += hidden
    assert (
        solve_constrained_counts(
            model, started=time.perf_counter(), deadline=time.perf_counter() + 10
        )
        is None
    )


def test_shared_dag_is_read_once_and_expired_allowance_declines():
    model = dm.Model()
    x = model.binary("x")
    expression = x
    for _ in range(80):
        expression = BinaryOp("+", expression, expression)
    source = _Source([x], time.perf_counter() + 1)
    assert source.polynomial(expression) == {(0,): Fraction(2**80)}
    assert source.work < 1000
    with pytest.raises(_Unsupported):
        _Source([x], time.perf_counter() - 1).polynomial(expression)


@pytest.mark.parametrize("phase", ["reading", "publication"])
def test_wide_source_is_refused_before_signature_or_stack_expansion(monkeypatch, phase):
    class Unvisitable(list):
        def __iter__(self):
            raise AssertionError("wide source children were traversed")

    if phase == "reading":
        model = dm.Model()
        x = model.binary("x")
        expression = SumOverExpression(Unvisitable([x] * (constrained_counts._MAX_SUM_FANOUT + 1)))
        expression.shape = ()
        with pytest.raises(_Unsupported, match="source fanout allowance"):
            _Source([x], time.perf_counter() + 1).polynomial(expression)
    else:
        model, _, _, _ = build()
        root = SumOverExpression([model._objective.expression])
        root.shape = ()
        model._objective.expression = root
        search = constrained_counts._best_counts

        def mutate(*args):
            answer = search(*args)
            root.terms = Unvisitable(
                [model._variables[0]] * (constrained_counts._MAX_SUM_FANOUT + 1)
            )
            return answer

        monkeypatch.setattr(constrained_counts, "_best_counts", mutate)
        assert (
            solve_constrained_counts(
                model, started=time.perf_counter(), deadline=time.perf_counter() + 10
            )
            is None
        )


@pytest.mark.parametrize("maximize", [False, True])
def test_exact_optimum_in_the_public_bound_sentinel_range_is_declined(maximize):
    model, _, _, _ = build(maximize=maximize)
    model._objective.expression *= 2**66
    assert (
        solve_constrained_counts(
            model, started=time.perf_counter(), deadline=time.perf_counter() + 10
        )
        is None
    )


@pytest.mark.parametrize("deterministic", [False, True])
def test_public_deadline_respects_the_deterministic_outer_budget(monkeypatch, deterministic):
    monkeypatch.setenv("DISCOPT_CONSTRAINED_COUNTS", "1")
    call = constrained_counts.solve_constrained_counts
    observed = []

    def record(model, *, started, deadline):
        observed.append((deadline, started, solver_module._role1_deadline(), time.perf_counter()))
        return call(model, started=started, deadline=deadline)

    monkeypatch.setattr(constrained_counts, "solve_constrained_counts", record)
    model, _, _, _ = build()
    result = model.solve(time_limit=600, deterministic=deterministic)
    assert result.algorithm_route.startswith("constrained-counts:")
    assert len(observed) == 1
    deadline, started, role1, now = observed[0]
    if deterministic:
        assert role1 is not None
        assert deadline == min(started + 600, role1)
    else:
        assert deadline <= now + 1


@pytest.mark.parametrize("damage", ["row", "objective", "domain", "semantics"])
def test_a_changed_source_cannot_publish_an_old_proof(monkeypatch, damage):
    model, variables, _, _ = build()
    search = constrained_counts._best_counts

    def mutate(*args):
        answer = search(*args)
        if damage == "row":
            # The old point remains feasible after weakening, which alone
            # cannot validate the global bound on this new feasible set.
            model._constraints[0].sense = "<="
        elif damage == "objective":
            model._objective.expression += variables[0, 0]
        elif damage == "domain":
            variables[0, 0].lb = 1
        else:
            model.parameter("new_parameter", value=1)
        return answer

    monkeypatch.setattr(constrained_counts, "_best_counts", mutate)
    assert (
        solve_constrained_counts(
            model, started=time.perf_counter(), deadline=time.perf_counter() + 10
        )
        is None
    )


def test_incomplete_count_enumeration_never_returns_its_best_partial_point():
    source = _Source([], time.perf_counter() + 20)
    n, groups = 32, 6
    profiles = [[Fraction(d) for d in range(1, n)] for _ in range(groups)]
    costs = [[Fraction(0)] * groups for _ in range(n)]
    # A true coupled row with a loose budget keeps every composition feasible.
    # Its complete count space exceeds the fixed 20,000-candidate allowance.
    with pytest.raises(_Unsupported, match="complete count search allowance"):
        constrained_counts._best_counts(
            source,
            [None] * n,
            profiles,
            costs,
            [("<=", list(map(Fraction, range(groups))), Fraction(-1000))],
        )


def test_uniform_unconstrained_case_is_owned_by_the_existing_grid_topic():
    model, _, _, _ = build()
    model._constraints = model._constraints[:5]
    # Remove item-varying unary terms and retain the complete pair objective.
    model._objective.expression = sum(
        (g + 1) * (j - i) * model._variables[i * 3 + g] * model._variables[j * 3 + g]
        for g in range(3)
        for i in range(5)
        for j in range(i + 1, 5)
    )
    assert (
        solve_constrained_counts(
            model, started=time.perf_counter(), deadline=time.perf_counter() + 10
        )
        is None
    )


def test_unconstrained_item_potentials_do_not_create_a_distinct_class():
    model, variables, _, _ = build()
    model._constraints = model._constraints[:5]
    model._objective.expression = sum(
        (3 * i + g) * variables[i, g] for i in range(5) for g in range(3)
    ) + sum(
        ((g + 1) * (j - i) + 1) * variables[i, g] * variables[j, g]
        for g in range(3)
        for i in range(5)
        for j in range(i + 1, 5)
    )
    assert (
        solve_constrained_counts(
            model, started=time.perf_counter(), deadline=time.perf_counter() + 10
        )
        is None
    )


def test_disabled_public_solve_does_not_import_feature():
    code = """
import sys
import discopt.modeling as dm
m=dm.Model(); x=m.continuous('x',lb=0,ub=1);m.minimize(-x)
assert m.solve(time_limit=60).objective == -1
assert 'discopt.solvers.constrained_counts' not in sys.modules
"""
    env = dict(os.environ, DISCOPT_CONSTRAINED_COUNTS="0")
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_invalid_explicit_engine_selection_is_still_rejected(monkeypatch):
    monkeypatch.setenv("DISCOPT_CONSTRAINED_COUNTS", "1")
    model, _, _, _ = build()
    with pytest.raises(ValueError, match="branching_rule"):
        model.solve(branching_rule="not-a-valid-rule", milp_backend="native")
    with pytest.raises(ValueError, match="milp_backend"):
        model.solve(milp_backend="unknown")


@pytest.mark.parametrize(
    "signed,maximize,negative_scale",
    [(False, False, False), (True, False, True), (True, True, False)],
)
def test_overlapping_interval_quotas_match_all_original_assignments(
    signed, maximize, negative_scale
):
    n, groups = 6, 4
    model, variables, costs, profiles = build(
        n, groups, signed=signed, maximize=maximize, reverse=True
    )
    model.subject_to(sum(variables[i, g] for i in range(n) for g in (0, 1)) <= 3)
    # An item-row potential and a negative interval scale are deliberately
    # included: this original row still means k1+k2>=2.
    scale = -3 if negative_scale else 2
    expression = sum(
        (i + scale * int(g in (1, 2))) * variables[i, g] for i in range(n) for g in range(groups)
    )
    rhs = sum(range(n)) + scale * 2
    model.subject_to(expression <= rhs if negative_scale else expression >= rhs)
    candidates = []
    for assignment in itertools.product(range(groups), repeat=n):
        counts = [assignment.count(g) for g in range(groups)]
        if counts[0] < 1 or counts[1] > n - 2 or sum(counts[:2]) > 3 or sum(counts[1:3]) < 2:
            continue
        value = 7 + sum(costs[i][assignment[i]] for i in range(n))
        value += sum(
            profiles[assignment[i]][j - i - 1]
            for i in range(n)
            for j in range(i + 1, n)
            if assignment[i] == assignment[j]
        )
        candidates.append(value)
    assert candidates
    result = solve_constrained_counts(
        model, started=time.perf_counter(), deadline=time.perf_counter() + 10
    )
    assert result is not None
    assert result.objective == result.bound == (-min(candidates) if maximize else min(candidates))
    assert result.solver_stats["constrained_counts/interval_dynamic_program"] == 1


def test_interval_start_identity_and_closing_checks_survive_state_merging():
    # Separate starts 1 and 2 must coexist through boundary 4; each is needed
    # at a different endpoint. Brute force over counts is an independent oracle.
    n, groups = 7, 6
    costs = [[Fraction(-i * g + g) for g in range(groups)] for i in range(n)]
    profiles = [[Fraction(d * d - 12 - g) for d in range(1, n)] for g in range(groups)]
    quotas = [
        ("==", list(map(Fraction, [0, 1, 1, 1, 0, 0])), Fraction(-3)),
        (">=", list(map(Fraction, [0, 0, 1, 1, 1, 0])), Fraction(-4)),
    ]
    source = _Source([], time.perf_counter() + 10)
    answer, _, method = constrained_counts._best_counts(source, [None] * n, profiles, costs, quotas)
    feasible = []
    for counts in itertools.product(range(n + 1), repeat=groups - 1):
        last = n - sum(counts)
        if last < 0:
            continue
        counts += (last,)
        if sum(counts[1:4]) != 3 or sum(counts[2:5]) < 4:
            continue
        assignment = [g for g, k in enumerate(counts) for _ in range(k)]
        value = sum(costs[i][g] for i, g in enumerate(assignment))
        value += sum(
            profiles[assignment[i]][j - i - 1]
            for i in range(n)
            for j in range(i + 1, n)
            if assignment[i] == assignment[j]
        )
        feasible.append((value, counts))
    assert method == "interval_dynamic_program" and answer == min(feasible)


@pytest.mark.parametrize("cap", ["states", "transitions"])
def test_interval_dp_exhaustion_never_publishes_a_partial_answer(monkeypatch, cap):
    monkeypatch.setattr(
        constrained_counts, "_MAX_COUNT_STATES" if cap == "states" else "_MAX_COUNT_TRANSITIONS", 1
    )
    model, variables, _, _ = build(n=6, groups=4)
    model.subject_to(sum(variables[i, g] for i in range(6) for g in (1, 2)) <= 4)
    assert (
        solve_constrained_counts(
            model, started=time.perf_counter(), deadline=time.perf_counter() + 10
        )
        is None
    )


def test_excess_open_starts_keep_the_complete_general_count_fallback():
    n, groups = 4, 8
    profiles = [[Fraction(d + 1) for d in range(1, n)] for _ in range(groups)]
    quotas = [
        ("<=", [Fraction(a <= g <= b) for g in range(groups)], Fraction(-n))
        for a, b in [(1, 4), (2, 5), (3, 6)]
    ]
    answer, _, method = constrained_counts._best_counts(
        _Source([], time.perf_counter() + 10),
        [None] * n,
        profiles,
        [[Fraction(0)] * groups for _ in range(n)],
        quotas,
    )
    assert method == "enumeration"
    assert answer is not None and sum(answer[1]) == n


def test_larger_interval_state_space_has_a_balanced_exact_reference():
    n, groups = 40, 8
    profile = [Fraction(d * d + 1) for d in range(1, n)]
    quotas = [
        ("<=", [Fraction(g < 4) for g in range(groups)], Fraction(-20)),
        (">=", [Fraction(1 <= g <= 6) for g in range(groups)], Fraction(-13)),
    ]
    answer, visited, method = constrained_counts._best_counts(
        _Source([], time.perf_counter() + 30),
        [None] * n,
        [profile] * groups,
        [[Fraction(0)] * groups for _ in range(n)],
        quotas,
    )
    # Common increasing marginal costs make the balanced vector globally
    # minimizing without any quota. It satisfies both quotas, so is still exact.
    expected = groups * sum((5 - d) * (d * d + 1) for d in range(1, 5))
    assert answer == (expected, (5,) * groups)
    assert method == "interval_dynamic_program" and visited < 5_000_000


@pytest.mark.parametrize("erasure", [False, True])
def test_unknown_unary_opcode_declines_even_under_zero(erasure):
    model, variables, _, _ = build()
    invalid = constrained_counts.UnaryOp("-", variables[0, 0])
    model._objective.expression += BinaryOp("*", Constant(0), invalid) if erasure else invalid
    assert (
        solve_constrained_counts(
            model, started=time.perf_counter(), deadline=time.perf_counter() + 10
        )
        is None
    )


def test_long_additive_source_chain_avoids_quadratic_partial_map_storage():
    model = dm.Model()
    variables = [model.binary(f"x{i}") for i in range(64)]
    expression = Constant(0)
    expected = {}
    for i, j in itertools.combinations(range(64), 2):
        expression = BinaryOp("+", expression, variables[i] * variables[j])
        expected[i, j] = Fraction(1)
    source = _Source(variables, time.perf_counter() + 10)
    assert source.polynomial(expression) == expected
    assert source.records < 20_000
    source.unchanged()


def test_count_cost_rational_growth_refuses_before_large_state_allocation():
    denominator_a, denominator_b = 2**500 - 1, 2**499 - 1
    costs = [
        [Fraction(1, denominator_a), Fraction(0)],
        [Fraction(1, denominator_b), Fraction(0)],
        [Fraction(0), Fraction(0)],
    ]
    with pytest.raises(_Unsupported, match="coefficient size"):
        constrained_counts._best_counts(
            _Source([], time.perf_counter() + 10),
            [None] * 3,
            [[Fraction(1), Fraction(2)]] * 2,
            costs,
            [],
        )


@pytest.mark.parametrize("hidden_by", ["cancellation", "zero_times_cancellation"])
def test_raw_additive_witness_growth_cannot_hide_below_cancellation(hidden_by):
    model, _, _, _ = build()
    hidden = Constant(1)
    for _ in range(1100):
        hidden = BinaryOp("+", hidden, hidden)
    cancelled = BinaryOp("-", hidden, hidden)
    if hidden_by == "zero_times_cancellation":
        cancelled = BinaryOp("*", Constant(0), cancelled)
    model._objective.expression += cancelled
    # Its exact expanded polynomial is zero, but its raw intermediate cannot
    # be transported to a finite binary64 expression evaluation.
    assert (
        solve_constrained_counts(
            model, started=time.perf_counter(), deadline=time.perf_counter() + 10
        )
        is None
    )


@pytest.mark.parametrize("entry", ["public", "direct"])
@pytest.mark.parametrize(
    "options",
    [
        {"warm_start": {}},
        {"nlp_bb": False},
        {"subnlp_options": {}},
        {"record_decomposition": True},
        {"cuts": "none"},
        {"subnlp_frequency": 21},
        {"initial_point": True},
        {"tuning": SolverTuning()},
        {"batch_size": 8},
        {"strategy": "depth_first"},
    ],
)
def test_named_option_requests_do_not_enter_the_optional_proof(monkeypatch, entry, options):
    monkeypatch.setenv("DISCOPT_CONSTRAINED_COUNTS", "1")

    def forbidden(*args, **kwargs):
        raise AssertionError("explicit options reached optional constrained-count proof")

    class ReachedOrdinaryRoute(Exception):
        pass

    def stop_ordinary(*args, **kwargs):
        raise ReachedOrdinaryRoute

    monkeypatch.setattr(constrained_counts, "solve_constrained_counts", forbidden)
    monkeypatch.setattr(solver_module, "_declared_box_tightening", stop_ordinary)
    model, _, _, _ = build()
    options = dict(options)
    if entry == "public" and "warm_start" in options:
        options["warm_start"] = constrained_counts.SolveResult(
            status="feasible", x={variable.name: 0.0 for variable in model._variables}
        )
    if "initial_point" in options:
        point = {
            variable.name: float(variable.name.endswith("_0")) for variable in model._variables
        }
        if entry == "public":
            options.pop("initial_point")
            options["initial_solution"] = {
                variable: point[variable.name] for variable in model._variables
            }
        else:
            options["initial_point"] = [point[variable.name] for variable in model._variables]
    with pytest.raises(ReachedOrdinaryRoute):
        if entry == "public":
            model.solve(time_limit=600, **options)
        else:
            solver_module.solve_model(model, time_limit=600, **options)
