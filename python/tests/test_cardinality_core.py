"""Exact count-slice proofs and original-source refusal contracts."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest
from discopt import Model
from discopt.solvers import cardinality_core as cc

pytestmark = pytest.mark.smoke


def _oracle(linear, pairs, constant, count):
    best = None
    for selected in itertools.combinations(range(len(linear)), count):
        point = tuple(int(i in selected) for i in range(len(linear)))
        value = (
            constant
            + sum(a * point[i] for i, a in enumerate(linear))
            + sum(a * point[i] * point[j] for (i, j), a in pairs.items())
        )
        best = value if best is None else min(best, value)
    return best


def test_random_complete_original_quadratic_oracle_all_cardinalities():
    rng = np.random.default_rng(2741)
    observations = 0
    for n in range(2, 10):
        for _ in range(5):
            linear = tuple(int(x) for x in rng.integers(-15, 16, size=n))
            pairs = {
                (i, j): int(rng.integers(-12, 13)) for i, j in itertools.combinations(range(n), 2)
            }
            constant = int(rng.integers(-20, 21))
            for count in range(n + 1):
                result = cc.minimize(linear, pairs, constant, count, cc.Budget())
                assert sum(result.assignment) == count
                assert result.value == _oracle(linear, pairs, constant, count)
                assert result.value == constant + sum(
                    a * result.assignment[i] for i, a in enumerate(linear)
                ) + sum(
                    a * result.assignment[i] * result.assignment[j] for (i, j), a in pairs.items()
                )
                observations += 1
    assert observations == 260


def test_nonprefix_signed_residual_cover_and_ties_at_120_columns():
    n = 120
    potential = [i % 7 - 3 for i in range(n)]
    linear = [-(n // 2 - 1) * p for p in potential]
    pairs = {(i, j): potential[i] + potential[j] for i, j in itertools.combinations(range(n), 2)}
    pairs[77, 119] -= 9
    pairs[22, 119] += 5
    result = cc.minimize(linear, pairs, 7, n // 2, cc.Budget())
    assert result.value == -2
    assert sum(result.assignment) == n // 2
    assert result.assignment[77] == result.assignment[119] == 1
    assert result.assignment[22] == 0
    assert len(result.cover) <= 2


def test_star_uses_its_minimum_core_instead_of_ten_redundant_vertices():
    result = cc.minimize([0] * 120, {(i, 119): -1 for i in range(119)}, 0, 60, cc.Budget())
    assert result.value == -59
    assert result.cover == (119,)
    assert result.assignment[119] == 1 and sum(result.assignment) == 60


def test_global_work_limit_counts_failed_proposals_and_cover_search():
    pairs = {(i, j): i * j + i for i, j in itertools.combinations(range(25), 2)}
    with pytest.raises(cc.Decline, match="work limit"):
        cc.minimize([0] * 25, pairs, 0, 12, cc.Budget(limit=500))
    with pytest.raises(cc.Decline, match="deadline"):
        cc.minimize([0] * 8, {}, 0, 3, cc.Budget(deadline=time.perf_counter() - 1))


def _model(*, n=8, count=3, carrier=False, maximize=False, vector=False):
    model = Model("cardinality_source")
    if vector:
        variables = model.binary("x", shape=(n,))
        x = [variables[i] for i in range(n)]
        cardinality = variables.sum()
    else:
        x = [model.binary(f"x{i}") for i in range(n)]
        cardinality = sum(x)
    model.subject_to(0.25 * cardinality == 0.25 * count)
    p = [i % 3 - 1 for i in range(n)]
    linear = [2 * (i % 4) - 3 for i in range(n)]
    q = {(i, j): 0.5 * (p[i] + p[j]) for i, j in itertools.combinations(range(n), 2)}
    q[1, n - 1] += 2
    expression = (
        7
        + sum(linear[i] * x[i] for i in range(n))
        + sum(a * x[i] * x[j] for (i, j), a in q.items())
    )
    if carrier:
        z = model.continuous("z")
        model.subject_to(expression - z <= 0)
        model.minimize(z)
    else:
        (model.maximize if maximize else model.minimize)(expression)
    return model, x, (linear, q, 7)


@pytest.mark.parametrize("carrier", [False, True])
@pytest.mark.parametrize("vector", [False, True])
def test_public_exact_option_activates_and_preserves_declared_point(monkeypatch, carrier, vector):
    monkeypatch.setenv("DISCOPT_CARDINALITY_CORE", "1")
    model, _, coefficients = _model(carrier=carrier, vector=vector)
    before = [(v.lb.copy(), v.ub.copy()) for v in model._variables]
    result = model.solve(time_limit=60)
    assert result.algorithm_route.startswith("cardinality-core:")
    assert result.status == "optimal" and result.gap_certified and result.bound_valid
    assert result.objective == result.bound == _oracle(*coefficients, 3)
    assert result.bound_source == "exact_search"
    for variable, (lb, ub) in zip(model._variables, before):
        np.testing.assert_array_equal(variable.lb, lb)
        np.testing.assert_array_equal(variable.ub, ub)


def test_maximization_and_matrix_objective_normalization(monkeypatch):
    monkeypatch.setenv("DISCOPT_CARDINALITY_CORE", "1")
    model = Model("matrix_max")
    x = model.binary("x", shape=(5,))
    matrix = np.array(
        [[0, 2, 4, 6, 8], [0, 0, 6, 8, 10], [0, 0, 0, 10, 12], [0, 0, 0, 0, 14], [0, 0, 0, 0, 0]]
    )
    model.subject_to(x.sum() == 2)
    model.maximize(x @ matrix @ x + np.array([0, -1, 2, -3, 4]) @ x + 7)
    result = model.solve(time_limit=60)
    assert result.algorithm_route.startswith("cardinality-core:")
    expected = max(
        matrix[i, j] + [0, -1, 2, -3, 4][i] + [0, -1, 2, -3, 4][j] + 7
        for i, j in itertools.combinations(range(5), 2)
    )
    assert result.objective == result.bound == expected


@pytest.mark.parametrize(
    "kind",
    [
        "extra_row",
        "logic",
        "fractional_bounds",
        "weighted_count",
        "builder_rows",
        "nonpolynomial",
        "near_carrier_bound",
    ],
)
def test_original_model_semantics_are_not_relaxed(kind):
    model, x, _ = _model(carrier=(kind == "near_carrier_bound"))
    if kind == "extra_row":
        model.subject_to(x[0] == 1)
    elif kind == "logic":
        model.either_or([[x[0] >= 1], [x[1] >= 1]], name="additional_logic")
    elif kind == "fractional_bounds":
        model._variables[0].lb = 0.1
    elif kind == "weighted_count":
        model._constraints[0].body = model._constraints[0].body + 0.25 * x[0]
    elif kind == "builder_rows":
        model.add_linear_constraints(np.array([[1.0]]), model._variables[0], "==", [1.0])
    elif kind == "nonpolynomial":
        from discopt.modeling import log

        model.minimize(model._objective.expression + 0.0 * log(x[0]))
    else:
        from discopt.solvers.cardinality_core import _capture

        source = _capture(model, cc.Budget())
        expected = _oracle(*_model()[2], 3)
        model._variables[-1].lb = expected + 1e-8
        assert source.auxiliary is not None
    started = time.perf_counter()
    assert cc.solve_cardinality_core(model, started=started, deadline=started + 2) is None


def test_zero_power_retains_original_unsupported_domain():
    from discopt.modeling import log

    model, x, _ = _model()
    model.minimize(model._objective.expression + log(x[0]) ** 0)
    started = time.perf_counter()
    assert cc.solve_cardinality_core(model, started=started, deadline=started + 2) is None


def test_option_off_does_not_import_or_recognize(monkeypatch):
    monkeypatch.delenv("DISCOPT_CARDINALITY_CORE", raising=False)
    model, _, _ = _model(n=3, count=1)
    called = []
    monkeypatch.setattr(cc, "solve_cardinality_core", lambda *a, **k: called.append(1))
    result = model.solve(time_limit=60)
    assert result.status == "optimal"
    assert called == []


def test_nonrepresentable_exact_objective_refuses_direct_publication():
    model, x, _ = _model(n=3, count=1)
    model.minimize(2**53 + sum(x))
    started = time.perf_counter()
    assert cc.solve_cardinality_core(model, started=started, deadline=started + 2) is None


@pytest.mark.parametrize("mutation", ["objective", "row", "bounds", "layout"])
def test_source_is_recaptured_after_the_optional_optimization(monkeypatch, mutation):
    model, x, _ = _model()
    original = cc.minimize

    def changing_source(*args, **kwargs):
        result = original(*args, **kwargs)
        if mutation == "objective":
            model.minimize(model._objective.expression + x[0])
        elif mutation == "row":
            model._constraints[0].body = model._constraints[0].body + 1
        elif mutation == "bounds":
            model._variables[0].lb = 1
        else:
            model._variables.reverse()
        return result

    monkeypatch.setattr(cc, "minimize", changing_source)
    started = time.perf_counter()
    assert cc.solve_cardinality_core(model, started=started, deadline=started + 2) is None


@pytest.mark.parametrize("option", ["initial_point", "warm_start", "tuning"])
def test_explicit_warm_start_and_tuning_contracts_keep_ordinary_route(monkeypatch, option):
    from discopt import SolverTuning
    from discopt.solver import solve_model

    monkeypatch.setenv("DISCOPT_CARDINALITY_CORE", "1")
    model, _, _ = _model(n=3, count=1)
    calls = []
    monkeypatch.setattr(cc, "solve_cardinality_core", lambda *a, **k: calls.append(1))
    settings = {
        "initial_point": np.array([1.0, 0.0, 0.0]),
        "warm_start": {},
        "tuning": SolverTuning(),
    }
    result = solve_model(model, time_limit=60, **{option: settings[option]})
    assert result.status == "optimal"
    assert not result.algorithm_route.startswith("cardinality-core:")
    assert calls == []
