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
    options.setdefault("stored", (0, 0))  # x[0] * x[1] at the zero point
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


@pytest.mark.parametrize("sense", ["min", "max"])
def test_stored_point_is_compared_exactly_with_the_final_bound(sense):
    from fractions import Fraction

    sign = 1 if sense == "min" else -1
    m = _model(sense)
    eps, tiny = Fraction(1, 10**9), Fraction(1, 10**20)
    half = Fraction(5e-10)
    # The native price 0 lies past the bound, which then moves onto it. A stored
    # objective within the gap of the given bound but not of the moved one refuses.
    bound = sign * 5e-10
    near = sign * (half + eps * 3 / 4)
    assert abs(near - Fraction(bound)) <= eps < abs(near)
    assert _publish(m, bound, stored=(near, near)) is None
    assert _publish(m, bound, stored=(sign * eps, sign * eps)) == (0.0, 0.0)
    # Without the move: within the gap on either side of the bound, and no further.
    bound = -sign * 5e-10
    assert _publish(m, bound, stored=(-sign * half, -sign * half)) == (0.0, bound)
    assert _publish(m, bound, stored=(sign * eps / 4, sign * eps / 4)) == (0.0, bound)
    for past in (-sign * half + (eps + tiny), -sign * half - (eps + tiny)):
        assert _publish(m, bound, stored=(past, past)) is None
        # An enclosure must lie wholly within the gap.
        assert _publish(m, bound, stored=sorted((-sign * half, past))) is None
    assert _publish(m, bound, stored=(1, 0)) is None


def test_exact_value_and_outward_rounding_are_both_checked():
    m = _model()
    assert _publish(m, 0.0, exact=0) == (0.0, 0.0)
    # The bound must not lie above the proved value.
    assert _publish(m, 0.0, exact=-1e-12) is None
    # The witness must lie within the gap of the proved value too.
    assert _publish(m, -5e-10, exact=-2e-9) is None


def test_witness_must_pass_the_native_check():
    m = _model()
    assert _publish(m, 0.0, stored=(0, 0)) == (0.0, 0.0)
    assert exact_optimum(
        m, np.array([0.5, 0.0]), 0.0, stored=(0, 0), gap_tolerance=1e-4, abs_gap_tolerance=None
    ) is None
    assert _publish(m, math.inf) is None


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


def test_sentinel_range_values_are_not_published():
    m = _model()
    m.minimize(1e19 + m._variables[0][0])
    assert _publish(m, 1e19) is None


def _square_model():
    m = dm.Model()
    x = m.integer("x", lb=0, ub=3)
    y = m.continuous("y", lb=0, ub=9)
    m.subject_to(y == x * x)
    m.minimize(y - 2 * x)
    return m, x, y


def test_the_models_last_solve_is_a_known_point():
    m, x, y = _square_model()
    first = m.solve(time_limit=20, threads=1)
    assert first.objective == pytest.approx(-1)
    assert str(first.algorithm_route).startswith("finite-fibers")
    # The same model, solved again: its saved point is priced too.
    again = m.solve(time_limit=20, threads=1)
    assert str(again.algorithm_route).startswith("finite-fibers")
    # A saved point priced below the optimum refuses the proved optimum.
    again.x = {"x": np.asarray(1.0), "y": np.asarray(0.9999995)}
    assert start_points(None, None, m)[0][1] == 0.9999995
    third = m.solve(time_limit=20, threads=1)
    assert not str(third.algorithm_route).startswith("finite-fibers")
    # A changed model has another fingerprint: the old point is ignored.
    x.ub = 2
    assert start_points(None, None, m) == []


def test_an_unreadable_last_solve_point_beats_any_bound():
    m, x, y = _square_model()
    first = m.solve(time_limit=20, threads=1)
    first.x = {"x": np.asarray(10**400), "y": np.asarray(0.0)}
    assert start_points(None, None, m) == [None]
    # Priced as NaN, the marker would pass a constant objective's bound.
    constant = dm.Model()
    constant.integer("z", lb=0, ub=3)
    constant.minimize(0 * constant._variables[0])
    assert starts_beat(constant, [None], 0.0)


def test_grid_counts_and_finite_fibers_take_start_points_through_the_solver():
    from discopt.solver import solve_model

    m, x, y = _square_model()
    cheap = np.array([1.0, 0.0])  # infeasible, priced -2 below the optimum -1
    assert str(solve_model(m, time_limit=20).algorithm_route).startswith("finite-fibers")
    result = solve_model(m, time_limit=20, initial_point=cheap)
    assert not str(result.algorithm_route).startswith("finite-fibers")


def test_the_callers_absolute_tolerance_reaches_boolean_exact(monkeypatch):
    from discopt.solver import solve_model
    from discopt.validation import feasibility

    m = dm.Model()
    x = m.binary("x", shape=(2,))
    m.minimize(x[0] * x[1])
    monkeypatch.setattr(
        feasibility,
        "verify_point",
        lambda *a, **k: feasibility.VerifyResult(ok=True, objective=5e-10, reason=""),
    )
    assert solve_model(m, time_limit=20).algorithm_route == "exact-boolean"
    result = solve_model(m, time_limit=20, abs_gap_tolerance=1e-10)
    assert result.algorithm_route != "exact-boolean"


def test_a_refusal_leaves_the_models_caches_as_they_were():
    m = dm.Model()
    z = m.binary("z")
    m.minimize(z)
    before = set(vars(m))
    assert (
        exact_optimum(
            m, np.zeros(1), 1.0, stored=(0, 0), gap_tolerance=1e-4, abs_gap_tolerance=None
        )
        is None
    )
    assert set(vars(m)) == before
    assert starts_beat(m, [np.array([-1.0])], 0.0)
    assert set(vars(m)) == before


def test_grid_counts_takes_start_points_through_the_solver(monkeypatch):
    import sys
    from pathlib import Path

    from discopt.solver import solve_model

    sys.path.insert(0, str(Path(__file__).parent))
    from test_grid_counts import assignment_grid

    # Binary aliases would transform this all-binary grid before the route under test.
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    m, _ = assignment_grid()
    first = solve_model(m, time_limit=20)
    assert str(first.algorithm_route).startswith("grid-counts")
    from discopt._tape_nlp_evaluator import make_evaluator

    witness = np.concatenate([np.ravel(first.x[v.name]) for v in m._variables])
    price = make_evaluator(m.clone()).evaluate_objective
    cheaper = None
    for j in range(len(witness)):
        for value in (-1.0, 2.0):
            start = witness.copy()
            start[j] = value
            if price(start) < first.objective - 1e-6:
                cheaper = start
                break
        if cheaper is not None:
            break
    assert cheaper is not None
    again = solve_model(m, time_limit=20, initial_point=cheaper)
    assert not str(again.algorithm_route).startswith("grid-counts")


def test_no_proved_optimum_is_published_inside_a_recentred_solve():
    from discopt.solvers._publication import recentred_inner

    m = _model()
    assert _publish(m, 0.0) == (0.0, 0.0)
    # Any model solved inside the twin's solve, the twin itself or one derived
    # from it, refuses; the mark ends with the twin's solve.
    with recentred_inner():
        assert _publish(m, 0.0) is None
    assert _publish(m, 0.0) == (0.0, 0.0)
    m._recentre_inner = True
    assert _publish(m, 0.0) is None


@pytest.mark.parametrize("integer_quadratic", ["1", "0"])
def test_a_recentred_solve_publishes_no_bound_above_the_original_price(
    monkeypatch, integer_quadratic
):
    from fractions import Fraction

    from discopt.solvers._publication import closing_epsilon
    from discopt.validation.feasibility import verify_point

    # On the twin, integer-quadratic (or, with it off, finite-fibers) proved the
    # twin's optimum 100.04, while the original model prices the same witness
    # 2.9e-8 lower.
    monkeypatch.setenv("DISCOPT_RECENTRE", "1")
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", integer_quadratic)
    c = 2.0**30
    m = dm.Model()
    x = m.integer("x", lb=c, ub=c + 3)
    m.minimize(64 * (0.1 * x - 0.1 * c - 0.075) ** 2 + 100)
    result = m.solve(time_limit=30)
    assert result.solver_stats["recentre/variables_moved"] >= 1
    assert not str(result.algorithm_route).startswith(("integer-quadratic", "finite-fibers"))
    assert result.status == "optimal" and result.bound_valid
    checked = verify_point(m, np.asarray([float(result.x["x"])]), with_objective=True)
    assert checked.ok
    excess = Fraction(float(result.bound)) - Fraction(float(checked.objective))
    assert excess <= closing_epsilon(None)
