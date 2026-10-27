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
        expression = SumOverExpression(Unvisitable([x] * 4097))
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
            root.terms = Unvisitable([model._variables[0]] * 4097)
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
    result = model.solve(time_limit=600, tuning=SolverTuning(deterministic=deterministic))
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
