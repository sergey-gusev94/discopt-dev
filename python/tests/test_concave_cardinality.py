"""Whole-source recognition, exact kinetic events, and route contracts."""

import math
import random
import time
from fractions import Fraction
from itertools import combinations

import pytest
from discopt import Model
from discopt.modeling.core import BinaryOp, Constant, SolveResult, UnaryOp
from discopt.solvers.concave_cardinality import (
    _RankOne,
    _Source,
    _sweep,
    solve_concave_cardinality,
)


def model_for(a=(3, -2, 5, 1), t=(1, -2, 3, 0), weight=1, counts=(2, 2), maximize=False):
    model = Model("concave_rank_one")
    x = [model.binary(f"v{i}") for i in range(len(a))]
    total = sum(x)
    if counts[0] == counts[1]:
        model.subject_to(total == counts[0])
    else:
        model.subject_to(total >= counts[0])
        model.subject_to(total <= counts[1])
    objective = (
        7
        + sum(ai * xi for ai, xi in zip(a, x))
        - weight * sum(ti * xi for ti, xi in zip(t, x)) ** 2
    )
    if maximize:
        model.maximize(-objective)
    else:
        model.minimize(objective)
    return model, x


def solve(model):
    started = time.perf_counter()
    return solve_concave_cardinality(model, started=started, deadline=started + 10)


def oracle(a, t, weight, counts):
    return min(
        7 + sum(a[i] for i in chosen) - weight * sum(t[i] for i in chosen) ** 2
        for k in range(counts[0], counts[1] + 1)
        for chosen in combinations(range(len(a)), k)
    )


def test_random_complete_models_match_binary_enumeration():
    rng = random.Random(2082691)
    for trial in range(45):
        n = rng.randrange(2, 9)
        a = [rng.randrange(-12, 13) / 2 for _ in range(n)]
        t = [rng.randrange(-4, 5) / 2 for _ in range(n)]
        t[0] = 1
        weight = rng.choice((0.5, 1, 2))
        lower = rng.randrange(n + 1)
        counts = (lower, rng.randrange(lower, n + 1))
        maximize = trial % 2 == 0
        model, _ = model_for(a, t, weight, counts, maximize)
        result = solve(model)
        expected = oracle(a, t, weight, counts) * (-1 if maximize else 1)
        assert result is not None and result.status == "optimal"
        assert result.objective == result.bound == expected
        assert result.bound_source == "exact_search" and result.bound_valid and result.gap_certified
        point = [int(result.x[v.name]) for v in model._variables]
        assert counts[0] <= sum(point) <= counts[1]
        actual = (
            7
            + sum(ai * xi for ai, xi in zip(a, point))
            - weight * sum(ti * xi for ti, xi in zip(t, point)) ** 2
        )
        assert actual == expected * (-1 if maximize else 1)


def slow_interval_oracle(a, t, weight, lower, upper):
    crossings = sorted(
        {(a[i] - a[j]) / (t[i] - t[j]) for i, j in combinations(range(len(a)), 2) if t[i] != t[j]}
    )
    samples = [Fraction(0)] if not crossings else [crossings[0] - 1, crossings[-1] + 1]
    samples += [(left + right) / 2 for left, right in zip(crossings, crossings[1:])]
    return min(
        sum(a[i] for i in order[:k]) - weight * sum(t[i] for i in order[:k]) ** 2
        for s in samples
        for order in [sorted(range(len(a)), key=lambda i: (a[i] - s * t[i], i))]
        for k in range(lower, upper + 1)
    )


@pytest.mark.parametrize(
    "a,t",
    [
        ([0, 0, 0, 0, 0, 0], [-3, -2, -1, 1, 2, 3]),
        ([0, 0, 4, 4, 8, 8], [-1, 1, -1, 1, -1, 1]),
        ([2, 2, 2, 2], [1, 1, 1, 1]),
        ([-2, -2, 0, 0, 2, 2], [-1, -1, 0, 0, 1, 1]),
    ],
)
def test_simultaneous_blocks_identical_lines_and_all_allowed_counts(a, t):
    a, t = tuple(map(Fraction, a)), tuple(map(Fraction, t))
    rank = _RankOne(a, t, Fraction(1), Fraction(0), 0, len(a), {}, (), 1)
    source = _Source([], time.perf_counter() + 10)
    point, optimum, _ = _sweep(rank, source)
    assert optimum == slow_interval_oracle(a, t, Fraction(1), 0, len(a))
    assert (
        optimum
        == sum(ai * xi for ai, xi in zip(a, point)) - sum(ti * xi for ti, xi in zip(t, point)) ** 2
    )


@pytest.mark.parametrize("count", [0, 4])
def test_count_endpoints_and_scaled_rows(count):
    model, x = model_for(counts=(count, count))
    model._constraints.clear()
    model.subject_to(-2 * sum(x) >= -2 * count)
    model.subject_to(0.5 * sum(x) >= 0.5 * count)
    result = solve(model)
    assert result is not None and result.objective == oracle(
        (3, -2, 5, 1), (1, -2, 3, 0), 1, (count, count)
    )


@pytest.mark.parametrize("kind", ["zero_product", "zero_power", "row"])
def test_hidden_source_domains_are_audited(kind):
    model, x = model_for()
    undefined = BinaryOp("/", Constant(1), x[0])
    hidden = (
        BinaryOp("**", undefined, Constant(0))
        if kind == "zero_power"
        else BinaryOp("*", Constant(0), undefined)
    )
    if kind == "row":
        model._constraints[0].body = BinaryOp("+", model._constraints[0].body, hidden)
    else:
        model.minimize(BinaryOp("+", model._objective.expression, hidden))
    assert solve(model) is None


@pytest.mark.parametrize(
    "kind",
    [
        "extra_row",
        "fixed",
        "continuous",
        "not_rank_one",
        "wrong_sign",
        "foreign",
        "nonrepresentable",
        "count_empty",
    ],
)
def test_unsupported_source_refuses(kind):
    from discopt.modeling.core import VarType

    model, x = model_for()
    if kind == "extra_row":
        model.subject_to(x[0] == 1)
    elif kind == "fixed":
        x[0].ub = 0
    elif kind == "continuous":
        x[0].var_type = VarType.CONTINUOUS
    elif kind == "not_rank_one":
        model.minimize(model._objective.expression + x[0] ** 2)
    elif kind == "wrong_sign":
        model.maximize(model._objective.expression)
    elif kind == "foreign":
        other = Model("other")
        model.minimize(model._objective.expression + other.binary("z"))
    elif kind == "nonrepresentable":
        model.minimize(model._objective.expression + 2**60)
    else:
        model.subject_to(sum(x) >= 3)
    assert solve(model) is None


def test_expired_and_shared_dag_preserve_model():
    model, _ = model_for()
    root = model._objective.expression
    for _ in range(30):
        root = BinaryOp("+", root, root)
    model.minimize(root)
    before = model._objective.expression
    started = time.perf_counter()
    assert solve_concave_cardinality(model, started=started, deadline=started - 1) is None
    assert model._objective.expression is before
    result = solve(model)
    assert result is not None and result.objective == 2**30 * oracle(
        (3, -2, 5, 1), (1, -2, 3, 0), 1, (2, 2)
    )


def test_budget_exhausted_during_sweep_publishes_nothing(monkeypatch):
    import discopt.solvers.concave_cardinality as cardinality

    model, _ = model_for(a=(0, -10, 0), t=(-1, 0, 1), counts=(1, 1))
    roots = (model._objective.expression, tuple(c.body for c in model._constraints))
    sweep = cardinality._sweep

    def exhaust(rank, source):
        monkeypatch.setattr(cardinality, "_MAX_WORK", source.work + 2)
        return sweep(rank, source)

    monkeypatch.setattr(cardinality, "_sweep", exhaust)
    assert solve(model) is None
    assert model._objective.expression is roots[0]
    assert all(c.body is root for c, root in zip(model._constraints, roots[1]))


def test_hidden_builder_rows_and_live_parameters_decline():
    import numpy as np

    model, x = model_for()
    model.add_linear_constraints(np.asarray([[1.0]]), x[0], "<=", np.asarray([0.0]))
    assert solve(model) is None
    model, _ = model_for()
    parameter = model.parameter("p", value=1.0)
    model.minimize(model._objective.expression + parameter)
    assert solve(model) is None


@pytest.mark.parametrize("hidden", ["none", "product", "power"])
def test_unsupported_unary_opcode_refuses_even_below_zero(hidden):
    model, x = model_for()
    invalid = UnaryOp("-", x[0])  # The evaluator's supported negation is 'neg'.
    if hidden == "product":
        invalid = BinaryOp("*", Constant(0), invalid)
    elif hidden == "power":
        invalid = BinaryOp("**", invalid, Constant(0))
    model.minimize(BinaryOp("+", model._objective.expression, invalid))
    assert solve(model) is None


def test_chord_attainment_and_complete_sweep_fallback():
    model, _ = model_for()
    result = solve(model)
    assert result is not None and result.objective == -1
    assert result.solver_stats["concave_cardinality/chord"] == 1
    model, _ = model_for(a=(0, -10, 0), t=(-1, 0, 1), counts=(1, 1))
    result = solve(model)
    assert result is not None and result.objective == -3
    assert result.solver_stats["concave_cardinality/chord"] == 0
    assert result.solver_stats["concave_cardinality/events"] == 3


def test_source_evaluation_caps_intermediate_rational_sums(monkeypatch):
    import discopt.solvers.concave_cardinality as cardinality

    monkeypatch.setattr(cardinality, "_MAX_BITS", 128)
    primes = [p for p in range(101, 400) if all(p % d for d in range(2, math.isqrt(p) + 1))][:35]
    model = Model("cancelled_coprime_costs")
    x = [model.binary(f"v{i}") for i in range(70)]
    coefficients = [BinaryOp("/", Constant(1), Constant(p)) for p in primes]
    # Registration/source order groups the two signs. Chord-score order groups
    # matching weights, so its prefix sums cancel each rational pair promptly.
    linear = sum(coefficients[i] * x[i] for i in range(35))
    linear -= sum(coefficients[i] * x[i + 35] for i in range(35))
    weight = sum((i + 1) * (x[i] + x[i + 35]) for i in range(35))
    model.subject_to(sum(x) == 70)
    model.minimize(linear - weight**2)
    source = _Source(model._variables, time.perf_counter() + 10)
    rank = cardinality._recognize(model, source)
    assert cardinality._chord(rank, source) is not None
    # The final exact objective is an integer, but source evaluation must refuse
    # before accumulating an oversized intermediate denominator and cancelling it.
    assert solve(model) is None


@pytest.mark.parametrize("constant", [2**120, -(2**120), 1e29, -1e29])
def test_public_sentinel_objective_range_declines(constant):
    model, x = model_for(a=(1, 1), t=(1, 1), counts=(1, 1))
    model.minimize(constant + sum(x) - sum(x) ** 2)
    assert solve(model) is None


def test_exact_objective_below_sentinel_keeps_certificate():
    model, x = model_for(a=(1, 1), t=(1, 1), counts=(1, 1))
    model.minimize(1e28 + sum(x) - sum(x) ** 2)
    result = solve(model)
    assert result is not None and result.objective == result.bound == 1e28
    assert result.bound_valid and result.gap_certified and result.bound_source == "exact_search"


def test_public_route_and_bound_provenance(monkeypatch):
    monkeypatch.setenv("DISCOPT_CONCAVE_CARDINALITY", "1")
    model, _ = model_for()
    result = model.solve(time_limit=60, deterministic=True, max_nodes=1)
    assert result.algorithm_route == "concave-cardinality: exact rank-one certificate"
    assert result.objective == result.bound == oracle((3, -2, 5, 1), (1, -2, 3, 0), 1, (2, 2))
    assert result.node_count == 0 and result.solver_stats["concave_cardinality/solved"] == 1
    assert (
        SolveResult(
            status="optimal", objective=0, bound=0, bound_source="exact_search"
        ).bound_source
        == "exact_search"
    )


@pytest.mark.parametrize(
    "options",
    [
        {"node_callback": lambda *a, **k: None},
        {"cut_callback": lambda *a, **k: None},
        {"incumbent_callback": lambda *a, **k: True},
        {"lazy_constraints": lambda *a, **k: []},
        {"nlp_bb": True},
        {"nlp_bb": False},
        {"presolve": False},
        {"nlp_solver": "ipopt"},
        {"initial_point": [0, 0, 1, 1]},
        {"pounce_options": {}},
        {"warm_start": {}},
    ],
)
def test_explicit_routes_and_callbacks_keep_ordinary_dispatch(monkeypatch, options):
    import discopt.solver as solver
    import discopt.solvers.concave_cardinality as cardinality

    monkeypatch.setenv("DISCOPT_CONCAVE_CARDINALITY", "1")

    def unexpected(*args, **kwargs):
        raise AssertionError("recognition must not run")

    def ordinary(*args, **kwargs):
        raise RuntimeError("ordinary path")

    monkeypatch.setattr(cardinality, "solve_concave_cardinality", unexpected)
    monkeypatch.setattr(solver, "_declared_box_tightening", ordinary)
    model, _ = model_for()
    with pytest.raises(RuntimeError, match="ordinary path"):
        solver.solve_model(model, time_limit=60, **options)


def test_off_switch_reads_no_model(monkeypatch):
    import discopt.solver as solver
    import discopt.solvers.concave_cardinality as cardinality

    monkeypatch.delenv("DISCOPT_CONCAVE_CARDINALITY", raising=False)
    monkeypatch.setattr(
        cardinality, "solve_concave_cardinality", lambda *a, **k: pytest.fail("off recognition")
    )
    monkeypatch.setattr(
        solver,
        "_declared_box_tightening",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ordinary path")),
    )
    model, _ = model_for()
    with pytest.raises(RuntimeError, match="ordinary path"):
        solver.solve_model(model, time_limit=60)
