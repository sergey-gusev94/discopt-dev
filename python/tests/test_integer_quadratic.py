"""Exact root enumeration must agree with exhaustive finite-domain optimization."""

import math
import random
import time
from fractions import Fraction
from itertools import product

import discopt.modeling as dm
import pytest
from discopt._relax.integer_quadratic import (
    _capture,
    _Decline,
    _evaluate,
    _feasible,
    _minimize,
    _Work,
    try_solve,
)


def _answer(model, **options):
    return try_solve(
        model,
        time_limit=10,
        gap_tolerance=options.get("relative", 1e-4),
        abs_gap_tolerance=options.get("absolute", 1e-6),
    )


def test_constrained_search_matches_exhaustive_domains():
    rng = random.Random(2047)
    completed = 0
    for dimension in (1, 2, 3):
        for _ in range(20):
            model = dm.Model()
            variables = [model.integer(f"x{i}", lb=-2, ub=2) for i in range(dimension)]
            # Integer Gram matrices plus identity are strictly positive definite.
            matrix = [[rng.randrange(-2, 3) for _ in variables] for _ in variables]
            expression = sum(x * x for x in variables)
            expression += sum(sum(a * x for a, x in zip(row, variables)) ** 2 for row in matrix)
            expression += sum(rng.randrange(-3, 4) * x for x in variables)
            if completed % 2:
                model.maximize(-expression + 0.25)
            else:
                model.minimize(expression + 0.25)
            model.subject_to(sum(variables) <= 1)
            model.subject_to(sum(variables) >= -1)
            model.subject_to(sum(x * x for x in variables) <= 5)
            work = _Work(time.perf_counter() + 20)
            _, bounds, polynomial, rows, sign = _capture(model, work)
            expected = min(
                _evaluate(polynomial, point, work)
                for point in product(range(-2, 3), repeat=dimension)
                if _feasible(rows, point, work)
            )
            try:
                value, point, _ = _minimize(polynomial, rows, bounds, work)
            except _Decline:
                # A bounded nearby seed is an admission condition, not a claim
                # of infeasibility. The solver falls back for these cases.
                continue
            completed += 1
            assert value == expected
            assert _feasible(rows, point, work)
            result = _answer(model)
            assert result is not None
            assert Fraction(result.bound) * sign <= value <= Fraction(result.objective) * sign
    assert completed >= 45


def test_constraints_change_the_unconstrained_integer_winner():
    model = dm.Model()
    x = model.integer("x", lb=-3, ub=3)
    y = model.integer("y", lb=-3, ub=3)
    model.minimize((x - 0.4) ** 2 + (y - 0.4) ** 2)
    model.subject_to(x + y == 1)
    result = _answer(model)
    assert result is not None
    assert float(result.x["x"]) + float(result.x["y"]) == 1
    assert result.objective == pytest.approx(0.52)


@pytest.mark.parametrize(
    "case",
    [
        "continuous",
        "array",
        "indefinite",
        "singular",
        "unbounded",
        "no_seed",
        "nonpolynomial",
        "hidden_domain",
    ],
)
def test_unsupported_models_decline_without_editing(case):
    model = dm.Model()
    if case == "continuous":
        x = model.continuous("x", lb=-2, ub=2)
    elif case == "array":
        x = model.integer("x", shape=(1,), lb=-2, ub=2)[0]
    else:
        x = model.integer("x", lb=-math.inf if case == "unbounded" else -2, ub=2)
    expression = x * x
    if case == "indefinite":
        expression = -expression
    elif case == "singular":
        expression = 0 * expression
    elif case == "nonpolynomial":
        expression = dm.exp(x)
    elif case == "hidden_domain":
        expression += 0 * dm.log(x)
    model.minimize(expression)
    if case == "no_seed":
        model.subject_to(x == 2)
    variables, rows, objective = (
        tuple(model._variables),
        tuple(model._constraints),
        model._objective,
    )
    assert _answer(model) is None
    assert tuple(id(v) for v in model._variables) == tuple(id(v) for v in variables)
    assert tuple(id(row) for row in model._constraints) == tuple(id(row) for row in rows)
    assert model._objective is objective


def test_builder_resident_rows_are_never_ignored():
    import numpy as np

    model = dm.Model()
    x = model.integer("x", shape=(1,), lb=-2, ub=2)
    model.minimize(x[0] ** 2)
    model.add_linear_constraints(np.array([[1.0]]), x, ">=", np.array([1.0]))
    assert _answer(model) is None


def test_quadratic_row_and_binary_domain_are_checked():
    model = dm.Model()
    x = model.binary("x")
    y = model.binary("y")
    model.minimize((x - 0.6) ** 2 + (y - 0.6) ** 2)
    model.subject_to(x * y == 0)
    result = _answer(model)
    assert result is not None
    assert float(result.x["x"]) * float(result.x["y"]) == 0
    assert result.objective == pytest.approx(0.52)


def test_nonrepresentable_objective_uses_outward_bounds_and_honors_zero_gap():
    model = dm.Model()
    x = model.integer("x", lb=3, ub=3)
    model.minimize((x - 0.1) ** 2)
    result = _answer(model)
    exact = (Fraction(3) - Fraction(0.1)) ** 2
    assert result is not None
    assert Fraction(result.bound) <= exact <= Fraction(result.objective)
    assert _answer(model, relative=0, absolute=0) is None


def test_operation_and_time_limits_publish_no_partial_proof():
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    model.minimize(x * x)
    with pytest.raises(_Decline):
        _capture(model, _Work(time.perf_counter() + 10, limit=1))
    assert try_solve(model, time_limit=0, gap_tolerance=1e-4, abs_gap_tolerance=1e-6) is None


def test_solve_entry_reads_the_exact_switch_and_preserves_explicit_routes(monkeypatch):
    from discopt.solver import solve_model

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize((x - 0.25) ** 2)
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "1")
    result = solve_model(model, time_limit=30, incumbent_time_extension=10)
    assert result.algorithm_route == "integer-quadratic"
    assert result.status == "optimal"
    assert result.solver_stats["integer_quadratic/closed"] == 1
    assert result.bound_source == "exact_search"
    assert result.termination == "exhausted"
    # An explicitly selected solver must reach its own dispatch (and validation),
    # even when the optional exact root method could solve this model.
    with pytest.raises(ValueError, match="Unknown solver"):
        solve_model(model, solver="unknown", time_limit=30)
    with pytest.raises(ValueError, match="milp_backend"):
        solve_model(model, milp_backend="invalid", time_limit=30)
    with pytest.raises(ValueError, match="branching_rule"):
        solve_model(model, branching_rule="invalid", time_limit=30)


def test_objective_sentinel_is_not_published_as_a_finite_certificate():
    import sys

    model = dm.Model()
    x = model.integer("x", lb=0, ub=1)
    model.minimize(x * x + 1e20)
    assert _answer(model) is None
    x.lb = x.ub = 1
    model.minimize(sys.float_info.max + x * x)
    assert _answer(model) is None


def test_explicit_tuning_does_not_call_the_root_shortcut(monkeypatch):
    import discopt._relax.integer_quadratic as method
    from discopt.solver import solve_model
    from discopt.solver_tuning import SolverTuning

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize((x - 0.25) ** 2)

    def unexpected(*args, **kwargs):
        raise AssertionError("explicit tuning must retain its owning route")

    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "1")
    monkeypatch.setattr(method, "try_solve", unexpected)
    result = solve_model(model, time_limit=30, tuning=SolverTuning())
    assert result.algorithm_route != "integer-quadratic"


def test_source_is_revalidated_before_publication(monkeypatch):
    import discopt._relax.integer_quadratic as method

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize((x - 0.25) ** 2)
    original = method._minimize

    def change_source(*args):
        result = original(*args)
        model.subject_to(x >= 1)
        return result

    monkeypatch.setattr(method, "_minimize", change_source)
    assert _answer(model) is None


def test_disabled_switch_does_not_import_the_feature(monkeypatch):
    import builtins

    from discopt.solver import solve_model

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize((x - 0.25) ** 2)
    monkeypatch.delenv("DISCOPT_INTEGER_QUADRATIC", raising=False)
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        assert name != "discopt._relax.integer_quadratic"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    result = solve_model(model, time_limit=30)
    assert result.algorithm_route != "integer-quadratic"
