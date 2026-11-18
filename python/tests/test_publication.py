"""The shared check a complete result passes before it is published as a proved optimum."""

import math
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solvers._publication import exact_optimum, start_points, starts_beat


def _model(sense="min"):
    m = dm.Model()
    x = m.binary("x", shape=(2,))
    (m.minimize if sense == "min" else m.maximize)(x[0] * x[1])
    return m


def _publish(m, bound, **options):
    options.setdefault("gap_tolerance", 1e-4)
    options.setdefault("abs_gap_tolerance", None)
    return exact_optimum(m, np.zeros(2), bound, **options)


def test_an_expression_whose_paths_explode_refuses_before_native_evaluation():
    from discopt.modeling.core import BinaryOp

    m = _model()
    objective = m._objective.expression
    for _ in range(25):
        objective = BinaryOp("+", objective, objective)
    m.minimize(objective)
    assert _publish(m, 0.0) is None


@pytest.mark.parametrize("sense", ["min", "max"])
def test_closing_gap_is_the_exact_min_of_tolerance_and_1e9(sense):
    sign = 1 if sense == "min" else -1
    m = _model(sense)
    inside = math.nextafter(1e-9, 0)
    assert _publish(m, -sign * inside) == (0.0, -sign * inside)
    # Binary64 1e-9 lies just above the exact cap.
    assert _publish(m, -sign * 1e-9) is None
    # A smaller caller tolerance is the cap.
    assert _publish(m, -sign * 5e-10, abs_gap_tolerance=1e-10) is None
    assert _publish(m, -sign * 5e-11, abs_gap_tolerance=1e-10) == (0.0, -sign * 5e-11)
    assert _publish(m, 0.0, abs_gap_tolerance=0.0) == (0.0, 0.0)


@pytest.mark.parametrize("sense", ["min", "max"])
def test_native_price_beyond_the_bound_moves_it_only_after_the_check(sense):
    sign = 1 if sense == "min" else -1
    m = _model(sense)
    # Native objective 0 lies past the bound: publish an ordered pair.
    assert _publish(m, sign * 5e-10) == (0.0, 0.0)
    assert _publish(m, sign * 2e-9) is None


def test_exact_value_and_outward_rounding_are_both_checked():
    m = _model()
    assert _publish(m, 0.0, exact=0) == (0.0, 0.0)
    # The bound must not lie above the proved value.
    assert _publish(m, 0.0, exact=-1e-12) is None
    # The witness must lie within the gap of the proved value too.
    assert _publish(m, -5e-10, exact=-2e-9) is None


def test_witness_must_pass_the_native_check():
    m = _model()
    assert (
        exact_optimum(m, np.array([0.5, 0.0]), 0.0, gap_tolerance=1e-4, abs_gap_tolerance=None)
        is None
    )
    assert (
        exact_optimum(m, np.zeros(2), math.inf, gap_tolerance=1e-4, abs_gap_tolerance=None) is None
    )


@pytest.mark.parametrize("sense", ["min", "max"])
def test_start_points_refuse_when_they_may_beat_the_bound(sense):
    sign = 1 if sense == "min" else -1
    m = dm.Model()
    x = m.binary("x", shape=(2,))
    (m.minimize if sense == "min" else m.maximize)(sign * (x[0] + x[1]))
    # A start point priced below the bound refuses, feasible or not.
    for start in (np.array([-1.0, 0.0]), np.array([0.0, -2e-9])):
        assert _publish(m, 0.0, starts=[start]) is None
    # So does one that cannot be priced.
    assert _publish(m, 0.0, starts=[np.zeros(3)]) is None
    assert _publish(m, 0.0, starts=[None]) is None
    assert _publish(m, 0.0, starts=[np.array([1.0, 1.0])]) == (0.0, 0.0)
    assert _publish(m, 0.0, starts=[np.array([-5e-10, 0.0])]) == (0.0, 0.0)


def test_paid_bounds_refuse_any_cheaper_start_point():
    m = dm.Model()
    x = m.binary("x", shape=(2,))
    m.minimize(x[0] + x[1])
    assert starts_beat(m, [np.array([0.0, -1e-12])], 0.0)
    assert not starts_beat(m, [np.array([0.0, 0.0])], 0.0)
    assert not starts_beat(m, [], 0.0)


def test_start_points_read_both_solve_inputs():
    point = np.zeros(2)
    assert start_points() == []
    assert start_points(point, {"x": point}) == [point, point]
    assert start_points(None, {"constraint_duals": None}) == []
    assert start_points(None, object()) == [None]


def test_boolean_exact_takes_the_callers_tolerance_and_start_points():
    from discopt.solvers.boolean_exact import try_solve_boolean

    m = dm.Model()
    x = m.binary("x", shape=(2,))
    m.minimize(x[0] * x[1] - x[0] - x[1])
    result = try_solve_boolean(m)
    assert result is not None and result.objective == result.bound == -1
    assert try_solve_boolean(m, starts=[np.array([2.0, 0.0])]) is None
    assert try_solve_boolean(m, starts=[np.array([1.0, 1.0])]) is not None


def test_boolean_exact_refuses_through_the_solver_with_a_cheaper_start():
    from discopt.solver import solve_model

    m = dm.Model()
    x = m.binary("x", shape=(2,))
    m.minimize(x[0] * x[1] - x[0] - x[1])
    result = solve_model(m, time_limit=20, initial_point=np.array([2.0, 0.0]))
    assert result.algorithm_route != "exact-boolean"


def test_reflection_rescue_refuses_a_witness_the_native_objective_reprices():
    from discopt.solvers import reflection_rescue as rr

    model = dm.Model()
    x = [model.binary(f"x{i}") for i in range(25)]
    energy = sum((2 * x[i] - 1) * (2 * x[i + 1] - 1) for i in range(24))
    energy -= (2 * x[0] - 1) * (2 * x[24] - 1)
    started = time.perf_counter()
    model.minimize(energy)
    assert rr.try_reflection_rescue(model, started=started, deadline=started + 30) is not None
    # Exact arithmetic cancels the offset; binary64 loses the energy in it.
    model.minimize((2**60 + (100 + energy)) - 2**60)
    started = time.perf_counter()
    assert rr.try_reflection_rescue(model, started=started, deadline=started + 30) is None
