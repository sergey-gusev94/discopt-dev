"""Finite image arithmetic, source domains, and original-result transport."""

import itertools
import math
import sys
import time
from decimal import Decimal, localcontext
from fractions import Fraction as Q

import discopt as dm
import numpy as np
import pytest
from discopt._relax.finite_log_images import (
    _candidate,
    _lift,
    _log_interval,
    _plan,
    _Refusal,
    _weighted_log,
    try_solve,
)
from discopt.modeling.core import BinaryOp, Constant, SolveResult


def source(*, offset=-1.5, weight=-3.0):
    m = dm.Model()
    x = m.integer("x", lb=0, ub=8)
    m.minimize(x + weight * dm.log(x + offset))
    return m, x


@pytest.mark.parametrize("value", [Q(1, 2**60), Q(1, 3), Q(1), Q(7, 3), Q(2**100)])
def test_log_encloses_higher_precision_value(value):
    lo, hi = _log_interval(value)
    with localcontext() as ctx:
        ctx.prec = 160
        reference = (Decimal(value.numerator) / Decimal(value.denominator)).ln()
    assert lo <= Q(reference) <= hi
    assert hi - lo < Q(1, 10**70)
    a, b = _weighted_log(value, Q(-3))
    assert a == -3 * hi and b == -3 * lo


def test_reachable_images_and_cost_underestimation():
    m, _ = source()
    plan = _plan(m)
    assert [i for i, _, _ in plan.tables[0].values] == list(range(2, 9))
    for _, argument, cost in plan.tables[0].values:
        lo, _ = _weighted_log(argument, Q(-3))
        assert Q(cost) <= lo


def test_fractional_source_scale_and_zero_weight_domain():
    m = dm.Model()
    x = m.integer("x", lb=0, ub=6)
    m.minimize(x + 0 * dm.log((x - 2) * 2.0**-60))
    table = _plan(m).tables[0]
    assert table.weight == 0
    assert [i for i, _, _ in table.values] == [3, 4, 5, 6]
    assert all(cost == 0 for _, _, cost in table.values)


def test_hidden_unsupported_or_undefined_operands_are_not_cancelled():
    m, x = source()
    for hidden in (dm.sin(x), BinaryOp("/", Constant(1), Constant(0))):
        m.minimize(x + 0 * hidden + dm.log(x - 1.5))
        with pytest.raises(_Refusal):
            _plan(m)
        m.minimize(x + hidden**0 + dm.log(x - 1.5))
        with pytest.raises(_Refusal):
            _plan(m)


def test_exact_affine_rows_and_original_incumbent_revalidation():
    m, x = source()
    m.subject_to(x >= 4)
    plan = _plan(m)
    with pytest.raises(_Refusal, match="original row"):
        _candidate(plan, {"x": np.array(3.0)})
    with pytest.raises(_Refusal, match="nonintegral"):
        _candidate(plan, {"x": np.array(4.1)})
    with pytest.raises(_Refusal, match="domain"):
        _candidate(_plan(source()[0]), {"x": np.array(0.0)})
    values, lo, hi = _candidate(plan, {"x": np.array(5.0)})
    assert values.keys() == {"x"}
    assert float(lo) == pytest.approx(5 - 3 * math.log(3.5))
    assert lo <= hi


def test_unsupported_models_refuse_and_leave_source_unchanged():
    m, x = source(offset=1)
    with pytest.raises(_Refusal, match="opportunity"):
        _plan(m)
    m.maximize(dm.log(x - 1.5))
    with pytest.raises(_Refusal, match="minimization"):
        _plan(m)
    m.minimize(dm.log(x - 1.5))
    m.subject_to(x**2 <= 9)
    with pytest.raises(_Refusal):
        _plan(m)
    assert len(m._variables) == 1 and len(m._constraints) == 1


def test_native_milp_uses_original_value_and_hides_selector_diagnostics(monkeypatch):
    monkeypatch.setenv("DISCOPT_FINITE_LOG_IMAGES", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    m, _ = source()
    result = m.solve(time_limit=60, max_nodes=100, deterministic=True)
    optimum = min(x - 3 * math.log(x - 1.5) for x in range(2, 9))
    assert result.status == "optimal"
    assert result.objective == pytest.approx(optimum, abs=1e-12)
    assert result.bound <= optimum + 1e-12
    assert result.gap_certified
    assert result.x.keys() == {"x"}
    assert result.solver_stats["finite_log_images/selectors"] == 7
    assert result.algorithm_route == "finite-log-image MILP (HiGHS)"
    assert result.constraint_duals is None and result.kkt is None
    assert len(m._variables) == 1 and len(m._constraints) == 0


def test_joint_affine_images_match_complete_enumeration(monkeypatch):
    monkeypatch.setenv("DISCOPT_FINITE_LOG_IMAGES", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    m = dm.Model()
    x = m.integer("x", lb=0, ub=4)
    y = m.integer("y", lb=0, ub=4)
    m.subject_to(x + 2 * y >= 5)
    m.minimize(2 * x + y - 4 * dm.log(x + y - 1.5) + dm.log(2 * x + y - 0.5))
    result = m.solve(time_limit=60, max_nodes=100, deterministic=True)
    expected = min(
        2 * a + b - 4 * math.log(a + b - 1.5) + math.log(2 * a + b - 0.5)
        for a, b in itertools.product(range(5), repeat=2)
        if a + 2 * b >= 5 and a + b > 1.5 and 2 * a + b > 0.5
    )
    assert result.status == "optimal"
    assert result.objective == pytest.approx(expected, abs=1e-12)
    assert result.bound <= expected + 1e-12


def test_transformed_optimum_is_not_original_gap_certificate(monkeypatch):
    import discopt.solver as solver

    m, _ = source()
    fake = SolveResult(
        status="optimal",
        objective=0,
        bound=0,
        x={"x": np.array(5.0)},
        bound_valid=True,
        bound_source="bnb_tree",
        gap_certified=True,
    )
    monkeypatch.setattr(solver, "_solve_milp_highs", lambda *a, **kw: fake)
    answer = try_solve(
        m,
        time_limit=60,
        max_nodes=100,
        gap_tolerance=1e-8,
        abs_gap_tolerance=0,
        t_start=time.perf_counter(),
    )
    assert answer.status == "feasible" and not answer.gap_certified
    assert answer.objective == pytest.approx(5 - 3 * math.log(3.5))


def test_feature_off_never_imports_its_implementation(monkeypatch):
    monkeypatch.setenv("DISCOPT_FINITE_LOG_IMAGES", "0")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    monkeypatch.setitem(sys.modules, "discopt._relax.finite_log_images", None)
    m = dm.Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize(x)
    result = m.solve(time_limit=60, max_nodes=100, deterministic=True)
    assert result.status == "optimal" and result.objective == 0


def test_selector_names_do_not_collide():
    m = dm.Model()
    x = m.integer("_log_image_0_0", lb=0, ub=8)
    m.minimize(x - 3 * dm.log(x - 1.5))
    lifted, _, _ = _lift(_plan(m))
    assert len({v.name for v in lifted._variables}) == len(lifted._variables)


def test_shared_affine_dag_is_recognized_without_unfolding():
    m = dm.Model()
    x = m.integer("x", lb=0, ub=8)
    expression = x
    for _ in range(80):
        expression = expression + expression
    m.minimize(expression - 3 * dm.log(expression - 1.5))
    plan = _plan(m)
    assert plan.linear[0] == 2**80
    assert len(plan.tables[0].values) == 8


def test_invalid_tree_option_is_still_rejected_when_enabled(monkeypatch):
    monkeypatch.setenv("DISCOPT_FINITE_LOG_IMAGES", "1")
    m, _ = source()
    with pytest.raises(ValueError, match="native MILP tree"):
        m.solve(branching_rule="does-not-exist")


@pytest.mark.parametrize("weight", [1e-8, 1e-12, 1e-20])
def test_tiny_objective_is_normalized_before_native_milp(monkeypatch, weight):
    monkeypatch.setenv("DISCOPT_FINITE_LOG_IMAGES", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    m = dm.Model()
    x = m.integer("x", lb=0, ub=8)
    m.minimize(-weight * dm.log(x - 1.5))
    result = m.solve(
        time_limit=60, max_nodes=100, deterministic=True, abs_gap_tolerance=0, gap_tolerance=1e-8
    )
    expected = -weight * math.log(6.5)
    assert result.status == "optimal"
    assert result.x["x"] == 8
    assert result.objective == pytest.approx(expected, rel=1e-14, abs=0)
    assert result.bound <= expected


def test_unsafe_objective_coefficient_range_refuses():
    m, x = source(weight=-1e-12)
    with pytest.raises(_Refusal, match="coefficient range"):
        _lift(_plan(m))


def test_objective_scale_and_constant_are_removed_from_published_bound(monkeypatch):
    import discopt.solver as solver

    m, x = source()
    m.minimize(x + 100 - 3 * dm.log(x - 1.5))
    plan = _plan(m)
    _, scale, offset = _lift(plan)
    fake = SolveResult(
        status="node_limit",
        bound=float(scale * (Q(101) - offset)),
        bound_valid=True,
        bound_source="bnb_tree",
    )
    monkeypatch.setattr(solver, "_solve_milp_highs", lambda *a, **kw: fake)
    answer = try_solve(
        m,
        time_limit=60,
        max_nodes=1,
        gap_tolerance=1e-8,
        abs_gap_tolerance=0,
        t_start=time.perf_counter(),
    )
    assert answer.status == "node_limit"
    assert answer.bound == 101
    assert answer.x is None
