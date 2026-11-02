"""Complete-cover and source-publication contracts for integer networks."""

import itertools
import random
import re
import time
from fractions import Fraction as F

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import SolverTuning
from discopt._relax.finite_energy_cover import _clearly_separated, solve_finite_energy_cover
from discopt.constants import SENTINEL_THRESHOLD
from discopt.modeling.core import Constant


def _table(rows=2, columns=2, *, budget=5, weights=None, lower=-2, upper=2):
    model = dm.Model()
    x = model.integer("x", shape=(rows, columns), lb=lower, ub=upper)
    for i in range(rows):
        model.subject_to(sum(x[i, j] for j in range(columns)) == 0)
    for j in range(columns):
        model.subject_to(sum(x[i, j] for i in range(rows)) == 0)
    weights = weights if weights is not None else [1] * (rows * columns)
    model.subject_to(
        sum(weights[i * columns + j] * x[i, j] ** 2 for i in range(rows) for j in range(columns))
        <= budget
    )
    model.minimize(
        -sum((i + 1) * (j + 1) * x[i, j] ** 2 for i in range(rows) for j in range(columns))
    )
    return model, x


def _proof(model):
    return solve_finite_energy_cover(model, time.perf_counter() + 10)


@pytest.mark.parametrize("size,alpha", [(10, 0.987421), (30, 0.995825)])
def test_unique_integer_minimum_fiber_for_ball_structure(size, alpha):
    model = dm.Model()
    x = model.integer("x", shape=size, lb=-1, ub=1)
    model.subject_to(sum(x[i] ** 2 - alpha * x[i] for i in range(size)) <= 0)
    model.minimize(-sum(x[i] for i in range(size)))
    proof = _proof(model)
    assert proof is not None and proof.objective == 0
    assert proof.method == "unique-energy-minimum"
    assert np.array_equal(proof.point, np.zeros(size))


@pytest.mark.parametrize("budget", [0, 0.49])
def test_unique_fiber_with_positive_resource_slack(budget):
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    model.subject_to(x**2 - 0.5 * x <= budget)
    model.minimize(-x)
    proof = _proof(model)
    assert proof is not None and proof.objective == 0


@pytest.mark.parametrize("alpha,budget", [(0.5, 0.5), (1.0, 0), (1 - 1e-7, 0)])
def test_gap_boundary_tied_minimum_and_sub_tolerance_gap_decline(alpha, budget):
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    model.subject_to(x**2 - alpha * x <= budget)
    model.minimize(-x)
    assert _proof(model) is None


def test_unique_fiber_uses_original_integer_bounds():
    model = dm.Model()
    x = model.integer("x", lb=2.2, ub=4.9)
    model.subject_to((x - 2) ** 2 <= 1)
    model.minimize(-x)
    proof = _proof(model)
    assert proof is not None and proof.objective == -3 and proof.point[0] == 3


def test_unique_fiber_on_unbounded_box_and_original_carrier():
    model = dm.Model()
    x = model.integer("x", lb=-np.inf, ub=np.inf)
    tau = model.continuous("tau", lb=-np.inf, ub=np.inf)
    model.subject_to((x - 5) ** 2 <= 0.25)
    model.subject_to(tau == 3 + x**2)
    model.minimize(2 * tau + 1)
    proof = _proof(model)
    assert proof is not None and proof.objective == 57
    assert np.array_equal(proof.point, [5, 28])


def test_unique_resource_point_must_satisfy_every_original_side_row():
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    model.subject_to(x**2 - 0.5 * x <= 0)
    model.subject_to(x >= 1)
    model.minimize(-x)
    assert _proof(model) is None


@pytest.mark.parametrize("size,slack", [(12, 0.5), (24, 0.75)])
def test_exact_midpoint_resource_forces_unique_original_integer_point(size, slack):
    model = dm.Model()
    x = model.integer("x", shape=size, lb=-2, ub=2)
    energy = sum(x[i] ** 2 for i in range(size))
    total = sum(x[i] for i in range(size))
    model.subject_to(energy + 2 * total <= slack)
    model.subject_to(-(energy - 2 * total) >= -slack)
    model.minimize(-energy)
    proof = _proof(model)
    assert proof is not None and proof.objective == 0
    assert proof.method == "midpoint-unique-energy-minimum"
    assert np.array_equal(proof.point, np.zeros(size))


def test_midpoint_resource_reuses_complete_network_cover():
    model = dm.Model()
    x = model.integer("x", shape=(2, 3), lb=-2, ub=2)
    for i in range(2):
        model.subject_to(sum(x[i, j] for j in range(3)) == 0)
    for j in range(3):
        model.subject_to(sum(x[i, j] for i in range(2)) == 0)
    energy = sum(x[i, j] ** 2 for i in range(2) for j in range(3))
    model.subject_to(energy + 2 * x[0, 0] <= 5)
    model.subject_to(energy - 2 * x[0, 0] <= 5)
    model.minimize(-sum((i + 1) * (j + 1) * x[i, j] ** 2 for i in range(2) for j in range(3)))
    proof = _proof(model)
    assert proof is not None and proof.objective == -15
    assert proof.method == "midpoint-implicit-separable"


def test_midpoint_cover_still_checks_every_original_row():
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    model.subject_to(x**2 + 2 * x <= 0.5)
    model.subject_to(x**2 - 2 * x <= 0.5)
    model.subject_to(x >= 1)
    model.minimize(-x)
    assert _proof(model) is None


def test_exact_midpoint_does_not_round_a_feasible_alternative_out():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=1)
    # Both original rows permit x=0 and x=1. Binary64 accumulation of their
    # average would incorrectly increase the alternative's exact activity.
    model.subject_to((2**54 + 4) * x**2 - 2**54 * x - 4 <= 0)
    model.subject_to(2 * x**2 - 2 * x <= 0)
    model.minimize(-x)
    assert _proof(model) is None


def test_objective_carrier_row_is_not_paired_as_an_original_resource():
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    tau = model.continuous("tau", lb=-np.inf, ub=np.inf)
    model.subject_to(x**2 + 2 * x <= 0.5)
    model.subject_to(tau >= x**2)
    model.minimize(tau - x)
    assert _proof(model) is None


def test_old_successful_single_resource_route_never_starts_pairing(monkeypatch):
    import discopt._relax.finite_energy_cover as cover

    def forbidden(*args):
        raise AssertionError("midpoint fallback ran after a complete old proof")

    monkeypatch.setattr(cover, "_midpoint_resource_minimum", forbidden)
    model = dm.Model()
    x = model.integer("x", lb=-1, ub=1)
    model.subject_to(x**2 - 0.5 * x <= 0)
    model.minimize(-x)
    assert _proof(model).objective == 0


def test_midpoint_public_entry_publishes_an_exact_original_optimum():
    model = dm.Model()
    x = model.integer("x", shape=12, lb=-2, ub=2)
    energy = sum(x[i] ** 2 for i in range(12))
    total = sum(x[i] for i in range(12))
    model.subject_to(energy + 2 * total <= 0.5)
    model.subject_to(energy - 2 * total <= 0.5)
    model.minimize(-energy)
    result = model.solve(
        time_limit=300, max_nodes=10, tuning=SolverTuning(finite_energy_cover=True)
    )
    assert result.status == "optimal" and result.objective == result.bound == 0
    assert result.node_count == 0 and result.gap_certified and result.bound_valid
    assert result.bound_source == "exact_search"
    assert result.algorithm_route == "exact finite energy cover: midpoint-unique-energy-minimum"


@pytest.mark.parametrize("opposite_row_position,admitted", [(32, True), (33, False)])
def test_midpoint_pair_attempt_boundary(opposite_row_position, admitted):
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    for _ in range(opposite_row_position):
        model.subject_to(x**2 + 2 * x <= 0.5)
    model.subject_to(x**2 - 2 * x <= 0.5)
    model.minimize(-(x**2))
    proof = _proof(model)
    if admitted:
        assert proof is not None and proof.objective == 0
        assert proof.method == "midpoint-unique-energy-minimum"
    else:
        assert proof is None


def test_midpoint_integer_gap_boundary_does_not_remove_feasible_alternatives():
    model = dm.Model()
    x = model.integer("x", shape=2, lb=-2, ub=2)
    energy = x[0] ** 2 + x[1] ** 2
    model.subject_to(energy + 2 * x[0] <= 1)
    model.subject_to(energy - 2 * x[0] <= 1)
    model.minimize(-energy)
    # Both original rows allow x=(0,+/-1), so their midpoint cannot justify
    # a singleton-origin certificate when its slack reaches the unit gap.
    assert _proof(model) is None


@pytest.mark.parametrize("exhaust", ["work", "deadline"])
def test_midpoint_fallback_cannot_reset_the_shared_allowance(monkeypatch, exhaust):
    import discopt._relax.finite_energy_cover as cover

    original_fallback = cover._midpoint_resource_minimum
    entered = []

    def exhausted(model, work):
        entered.append(True)
        if exhaust == "work":
            work.remaining = 0
        else:
            work.deadline = time.perf_counter() - 1
        return original_fallback(model, work)

    monkeypatch.setattr(cover, "_midpoint_resource_minimum", exhausted)
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    model.subject_to(x**2 + 2 * x <= 0.5)
    model.subject_to(x**2 - 2 * x <= 0.5)
    model.minimize(-(x**2))
    assert _proof(model) is None
    assert entered == [True]


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("a", [-2, 2])
@pytest.mark.parametrize("k", [-3, 3])
def test_pressure_compatible_carrier_and_integer_objective_remainder(maximize, a, k):
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    tau = model.continuous("tau", lb=-np.inf, ub=np.inf)
    model.subject_to((x - 1) ** 2 <= 0)
    row = a * tau + x**2 + 2
    rho = (-1 if maximize else 1) * k / a
    model.subject_to(row >= 0 if rho > 0 else row <= 0)
    objective = k * tau + x**2 + 2 * x
    (model.maximize if maximize else model.minimize)(objective)
    proof = _proof(model)
    assert proof is not None and proof.objective == 3 - 3 * k / a
    assert np.array_equal(proof.point, [1, -3 / a])


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("a", [-2, 2])
@pytest.mark.parametrize("k", [-3, 3])
def test_improving_unbounded_carrier_direction_declines(maximize, a, k):
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    tau = model.continuous("tau", lb=-np.inf, ub=np.inf)
    model.subject_to((x - 1) ** 2 <= 0)
    row = a * tau + x**2 + 2
    rho = (-1 if maximize else 1) * k / a
    model.subject_to(row <= 0 if rho > 0 else row >= 0)
    (model.maximize if maximize else model.minimize)(k * tau + x**2)
    assert _proof(model) is None


@pytest.mark.parametrize("case", ["bounded", "another-row", "nonlinear-objective"])
def test_nonfree_repeated_or_nonlinear_carrier_declines(case):
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    tau = model.continuous("tau", lb=-10 if case == "bounded" else -np.inf, ub=np.inf)
    model.subject_to(x**2 <= 0)
    model.subject_to(tau >= x**2)
    if case == "another-row":
        model.subject_to(tau <= 10)
    model.minimize(tau**2 if case == "nonlinear-objective" else tau + x)
    assert _proof(model) is None


def test_epigraph_carrier_with_original_linear_part_survives_nl_roundtrip(tmp_path):
    from discopt.modeling import from_nl

    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    tau = model.continuous("tau", lb=-np.inf, ub=np.inf)
    model.subject_to((x - 1) ** 2 <= 0)
    model.subject_to(tau >= x**2)
    model.minimize(tau + 2 * x)
    path = tmp_path / "epigraph.nl"
    model.to_nl(str(path))
    proof = _proof(from_nl(str(path)))
    assert proof is not None and proof.objective == 3


def test_negated_shared_polynomial_payload_consumes_the_proof_budget():
    model = dm.Model()
    x = model.integer("x", shape=24, lb=-1, ub=1)
    model.subject_to(sum(x[i] ** 2 - 0.5 * x[i] for i in range(24)) <= 0)
    objective = sum(x[i] for i in range(24)) ** 2
    for _ in range(1000):
        objective = -objective
    model.minimize(objective)
    assert _proof(model) is None


def test_reused_large_row_payload_consumes_derived_proof_budget():
    model = dm.Model()
    x = model.integer("x", shape=90, lb=-1, ub=1)
    repeated_row = sum(x[i] for i in range(90)) ** 2 <= 0
    for _ in range(100):
        model.subject_to(repeated_row)
    model.subject_to(sum(x[i] ** 2 - 0.5 * x[i] for i in range(90)) <= 0)
    model.minimize(-sum(x[i] for i in range(90)))
    assert _proof(model) is None


@pytest.mark.parametrize("mutation", ["body", "sense", "objective", "constant"])
def test_final_source_capture_detects_in_place_semantic_changes(mutation):
    from discopt._relax.finite_energy_cover import _Source, _Work

    model = dm.Model()
    x = model.integer("x", lb=-1, ub=1)
    coefficient = Constant(0.5)
    model.subject_to(x**2 - coefficient * x <= 0)
    model.minimize(x)
    source = _Source(model, _Work(time.perf_counter() + 10))
    if mutation == "body":
        model._constraints[0].body = x**2 - 1.5 * x
    elif mutation == "sense":
        model._constraints[0].sense = ">="
    elif mutation == "objective":
        model._objective.expression = -x
    else:
        coefficient.value = np.asarray(1.5)
    assert not source.unchanged(model)


@pytest.mark.parametrize("free_count", [0, 2])
def test_ineligible_continuous_layout_refuses_before_expression_capture(monkeypatch, free_count):
    import discopt._relax.finite_energy_cover as cover

    def forbidden(*args):
        raise AssertionError("out-of-scope type layout walked expression source")

    monkeypatch.setattr(cover._Source, "polynomial", forbidden)
    model = dm.Model()
    x = model.continuous(
        "x",
        shape=2 if free_count else (),
        lb=-np.inf if free_count else 0,
        ub=np.inf if free_count else 1,
    )
    model.minimize(x[0] if free_count else x)
    assert _proof(model) is None


def test_fixed_continuous_coordinate_and_one_free_carrier_remain_eligible():
    model = dm.Model()
    x = model.integer("x", lb=-1, ub=1)
    fixed = model.continuous("fixed", lb=0.5, ub=0.5)
    tau = model.continuous("tau", lb=-np.inf, ub=np.inf)
    model.subject_to(x**2 - 0.5 * x <= 0)
    model.subject_to(tau >= x**2)
    model.minimize(tau + fixed + x)
    proof = _proof(model)
    assert proof is not None and proof.objective == 0.5
    assert np.array_equal(proof.point, [0, 0.5, 0])


def test_stronger_four_cycle_amplitude_threshold():
    model, _ = _table(budget=15)
    proof = _proof(model)
    assert proof is not None
    assert proof.objective == -9
    assert np.array_equal(np.abs(proof.point), np.ones(4))
    # At the strict boundary, amplitude two is feasible and is outside the
    # unit-rectangle cover. It must return to the ordinary solver.
    model, _ = _table(budget=16)
    assert _proof(model) is None


def test_six_cycle_strict_boundary_and_sparse_center_only_case():
    def model_for(budget):
        model = dm.Model()
        x = model.integer("x", shape=6, lb=-2, ub=2)
        for a, b in [(0, 1), (2, 3), (4, 5), (0, 5), (1, 2), (3, 4)]:
            model.subject_to(x[a] + x[b] == 0)
        model.subject_to(sum(x[i] ** 2 for i in range(6)) <= budget)
        model.minimize(-sum(x[i] ** 2 for i in range(6)))
        return model

    assert _proof(model_for(5)).objective == 0
    assert _proof(model_for(6)) is None


def test_wide_separable_cover_uses_implicit_minimum():
    model, _ = _table(12, 12)
    proof = _proof(model)
    assert proof is not None and proof.objective == -529
    assert proof.method == "implicit-separable"
    assert np.count_nonzero(proof.point) == 4


def test_general_quadratic_sparse_increments_match_complete_enumeration():
    model, x = _table(3, 3, lower=-1, upper=1)
    model.minimize(3 * x[0, 0] * x[1, 1] - 7 * x[0, 2] * x[2, 0] + 2 * x[1, 0] ** 2 + x[2, 2])
    feasible = _balanced_points(3, 3, [1] * 9, 5)
    expected = min(3 * p[0] * p[4] - 7 * p[2] * p[6] + 2 * p[3] ** 2 + p[8] for p in feasible)
    proof = _proof(model)
    assert proof is not None and proof.objective == expected
    assert proof.method == "complete-rectangle-scan"


def test_weighted_implicit_prefix_minimum_against_all_integer_points():
    rng = random.Random(20261027)
    for _ in range(12):
        weights = [rng.randrange(1, 8) for _ in range(6)]
        budget = min(sum(sorted(weights)), 4 * sum(sorted(weights)[:4])) - 1
        model, x = _table(2, 3, weights=weights, budget=budget, lower=-1, upper=1)
        a = [rng.randrange(-4, 5) for _ in range(6)]
        b = [rng.randrange(-5, 6) for _ in range(6)]
        model.minimize(
            sum(
                a[i * 3 + j] * x[i, j] ** 2 + b[i * 3 + j] * x[i, j]
                for i in range(2)
                for j in range(3)
            )
        )
        expected = min(
            sum(ai * xi * xi + bi * xi for ai, bi, xi in zip(a, b, p))
            for p in _balanced_points(2, 3, weights, budget)
        )
        proof = _proof(model)
        assert proof is not None and proof.objective == expected


def _balanced_points(rows, columns, weights, budget):
    for free in itertools.product((-1, 0, 1), repeat=(rows - 1) * (columns - 1)):
        point = [[0] * columns for _ in range(rows)]
        for i in range(rows - 1):
            for j in range(columns - 1):
                point[i][j] = free[i * (columns - 1) + j]
            point[i][-1] = -sum(point[i][:-1])
        for j in range(columns):
            point[-1][j] = -sum(point[i][j] for i in range(rows - 1))
        flat = tuple(value for row in point for value in row)
        if (
            all(abs(value) <= 1 for value in flat)
            and sum(w * value**2 for w, value in zip(weights, flat)) <= budget
        ):
            yield flat


def test_original_side_row_rejects_relaxed_minimum():
    model, x = _table()
    model.minimize(x[0, 0])
    model.subject_to(x[0, 0] >= 0)
    proof = _proof(model)
    assert proof is not None and proof.objective == 0
    assert proof.method == "complete-rectangle-scan"


def test_tied_original_attainment_after_center_rejection():
    model, x = _table()
    model.minimize(0 * x[0, 0])
    model.subject_to(x[0, 0] >= 1)
    proof = _proof(model)
    assert proof is not None and proof.objective == 0 and proof.point[0] == 1


def test_maximization_and_exact_original_objective_carrier():
    model, x = _table()
    tau = model.continuous("tau", lb=-np.inf, ub=np.inf)
    model.subject_to(
        tau == sum((i + 1) * (j + 1) * x[i, j] ** 2 for i in range(2) for j in range(2))
    )
    model.maximize(2 * tau + 3)
    proof = _proof(model)
    assert proof is not None and proof.objective == 21
    assert proof.point[-1] == 9


def test_box_midpoint_with_verified_gradient_potentials():
    model = dm.Model()
    x = model.integer("x", shape=(2, 2), lb=-1, ub=3)
    for i in range(2):
        model.subject_to(sum(x[i, j] for j in range(2)) == 2)
    for j in range(2):
        model.subject_to(sum(x[i, j] for i in range(2)) == 2)
    # At the integer box midpoint one, this gradient is a row potential;
    # the unconstrained stationary point is fractional and cannot be used.
    model.subject_to(
        sum((x[i, j] - 1) ** 2 + (i + 1) * (x[i, j] - 1) for i in range(2) for j in range(2)) <= 5
    )
    model.minimize(x[0, 0])
    proof = _proof(model)
    assert proof is not None and proof.objective == 0


@pytest.mark.parametrize("hidden", [lambda x: 0 * dm.log(x), lambda x: (x - x) / (x - x)])
def test_hidden_undefined_source_operand_cannot_be_dropped(hidden):
    model, x = _table()
    model.subject_to(hidden(x[0, 0]) <= 0)
    assert _proof(model) is None


def test_builder_resident_side_rows_are_not_silently_ignored():
    model, x = _table()
    model.add_linear_constraints(np.array([[1, 0, 0, 0]]), x, "<=", np.array([-2]))
    assert _proof(model) is None


def test_parallel_edges_cannot_use_four_cycle_theorem():
    model = dm.Model()
    x = model.integer("x", shape=2, lb=-2, ub=2)
    model.subject_to(x[0] + x[1] == 0)
    model.subject_to(x[0] + x[1] == 0)
    model.subject_to(x[0] ** 2 + x[1] ** 2 <= 1)
    model.minimize(x[0])
    assert _proof(model) is None


def test_nonbipartite_balance_graph_declines():
    model = dm.Model()
    x = model.integer("x", shape=3, lb=-2, ub=2)
    for a, b in [(0, 1), (1, 2), (0, 2)]:
        model.subject_to(x[a] + x[b] == 0)
    model.subject_to(sum(x[i] ** 2 for i in range(3)) <= 1)
    model.minimize(x[0])
    assert _proof(model) is None


def test_binary_directed_triangle_uses_complete_chord_cover():
    model = dm.Model()
    x = model.binary("x", shape=3)
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        model.subject_to(x[a] - x[b] == 0)
    model.minimize(-sum(x[i] for i in range(3)))
    proof = _proof(model)
    assert proof is not None and proof.objective == -3
    assert proof.method == "binary-chord-cover"
    assert np.array_equal(proof.point, np.ones(3))


def test_weighted_parallel_binary_edges_are_checked_exactly():
    model = dm.Model()
    x = model.binary("x", shape=2)
    model.subject_to(x[0] + 2 * x[1] == 2)
    model.subject_to(-3 * x[0] - 6 * x[1] == -6)
    model.minimize(-x[0] - 4 * x[1])
    proof = _proof(model)
    assert proof is not None and proof.objective == -4
    assert np.array_equal(proof.point, [0, 1])


def test_binary_chord_cover_keeps_all_original_side_rows():
    model = dm.Model()
    x = model.binary("x", shape=3)
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        model.subject_to(x[a] - x[b] == 0)
    model.subject_to(x[0] <= 0)
    model.minimize(-sum(x[i] for i in range(3)))
    proof = _proof(model)
    assert proof is not None and proof.objective == 0


def test_binary_disconnected_components_keep_quadratic_interaction():
    model = dm.Model()
    x = model.binary("x", shape=6)
    for offset in (0, 3):
        for a, b in [(0, 1), (1, 2), (2, 0)]:
            model.subject_to(x[offset + a] - x[offset + b] == 0)
    model.minimize(x[0] + x[3] - 4 * x[0] * x[3])
    proof = _proof(model)
    assert proof is not None and proof.objective == -2
    assert np.array_equal(proof.point, np.ones(6))


def test_fixed_binary_flow_is_substituted_before_cycle_rank():
    model = dm.Model()
    x = model.binary("x", shape=4)
    x.lb = np.array([1, 0, 0, 0])
    model.subject_to(x[0] + x[1] == 1)
    model.subject_to(x[2] + x[3] == 1)
    model.subject_to(x[0] + x[2] == 1)
    model.subject_to(x[1] + x[3] == 1)
    model.minimize(x[1] + x[2] - x[3])
    proof = _proof(model)
    assert proof is not None and proof.objective == -1
    assert np.array_equal(proof.point, [1, 0, 0, 1])


def test_inconsistent_exact_row_scaling_declines():
    model = dm.Model()
    x = model.binary("x", shape=4)
    model.subject_to(x[0] + x[1] == 1)
    model.subject_to(x[2] + x[3] == 1)
    model.subject_to(x[0] + x[2] == 1)
    model.subject_to(x[1] + 2 * x[3] == 1)
    model.minimize(x[0])
    assert _proof(model) is None


def test_binary_large_cycle_rank_declines_before_enumeration():
    model = dm.Model()
    x = model.binary("x", shape=(5, 5))
    for i in range(5):
        model.subject_to(sum(x[i, j] for j in range(5)) == 1)
    for j in range(5):
        model.subject_to(sum(x[i, j] for i in range(5)) == 1)
    model.minimize(x[0, 0])
    assert _proof(model) is None


def test_exactly_unrepresentable_objective_declines_publication():
    model, x = _table()
    model.minimize(x[0, 0] / 3)
    assert _proof(model) is None


@pytest.mark.parametrize("offset", [SENTINEL_THRESHOLD, -SENTINEL_THRESHOLD, 1e30, -1e30])
def test_sentinel_scale_objective_declines_publication(offset):
    model = dm.Model()
    x = model.integer("x", lb=-1, ub=1)
    model.subject_to(x**2 - 0.5 * x <= 0)
    model.minimize(offset - x)
    assert _proof(model) is None


@pytest.mark.parametrize("sign", [-1, 1])
def test_objective_just_below_sentinel_threshold_remains_supported(sign):
    model = dm.Model()
    x = model.integer("x", lb=-1, ub=1)
    model.subject_to(x**2 - 0.5 * x <= 0)
    value = sign * np.nextafter(SENTINEL_THRESHOLD, 0)
    model.minimize(value)
    proof = _proof(model)
    assert proof is not None and proof.objective == value


def test_expired_deadline_and_arithmetic_limit_decline():
    model, x = _table()
    assert solve_finite_energy_cover(model, time.perf_counter() - 1) is None
    model.minimize(1e200 * x[0, 0])
    assert _proof(model) is None


def test_default_off_environment_and_positional_tuning_contract(monkeypatch):
    monkeypatch.delenv("DISCOPT_FINITE_ENERGY_COVER", raising=False)
    assert not SolverTuning().finite_energy_cover
    assert not SolverTuning(False).node_numerical_dual_bound
    monkeypatch.setenv("DISCOPT_FINITE_ENERGY_COVER", "1")
    assert SolverTuning().finite_energy_cover
    monkeypatch.setenv("DISCOPT_FINITE_ENERGY_COVER", "0")
    assert not SolverTuning().finite_energy_cover


def test_solver_publishes_exact_attainment_in_original_coordinates():
    model, _ = _table()
    result = model.solve(time_limit=300, tuning=SolverTuning(finite_energy_cover=True))
    assert result.status == "optimal" and result.objective == -9 and result.bound == -9
    assert result.gap == 0 and result.gap_certified and result.bound_valid
    assert result.bound_source == "exact_search" and result.node_count == 0
    assert result.termination == "exhausted"
    assert result.algorithm_route == "exact finite energy cover: implicit-separable"


def test_original_nl_roundtrip_keeps_exact_finite_cover(tmp_path):
    from discopt.modeling import from_nl

    model, _ = _table()
    path = tmp_path / "integer-network.nl"
    model.to_nl(str(path))
    imported = from_nl(str(path))
    proof = _proof(imported)
    assert proof is not None and proof.objective == -9
    assert proof.method == "implicit-separable"


@pytest.mark.parametrize(
    "enabled, options",
    [
        (False, {}),
        (True, {"solver": "bb"}),
        (True, {"presolve": False}),
        (True, {"milp_backend": "highs"}),
        (True, {"nlp_solver": "simplex"}),
        (True, {"nlp_bb": True}),
    ],
)
def test_disabled_or_explicit_route_does_not_inspect_network(monkeypatch, enabled, options):
    import discopt._relax.finite_energy_cover as network

    def forbidden(*args):
        raise AssertionError("optional proof inspected an excluded route")

    monkeypatch.setattr(network, "solve_finite_energy_cover", forbidden)
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize(x)
    result = model.solve(time_limit=30, tuning=SolverTuning(finite_energy_cover=enabled), **options)
    assert result.status == "optimal" and result.objective == 0


def _binary_cycle(extra_row, scale=1.0):
    """x1 = x2 = x3, written as a 3-cycle of equalities, so the binary chord route applies."""
    model = dm.Model()
    x = [model.binary(f"x{i}") for i in range(3)]
    model.subject_to(scale * x[0] - scale * x[1] == 0)
    model.subject_to(scale * x[1] - scale * x[2] == 0)
    model.subject_to(scale * x[2] - scale * x[0] == 0)
    if extra_row is not None:
        model.subject_to(extra_row(x))
    model.minimize(-x[0] * x[1])
    return model


def test_a_row_inside_the_solver_tolerance_refuses():
    """0.1 + 0.2 exceeds 0.3 by 2.8e-17 as stored, and the solver accepts x = (1, 1, 1)."""
    assert _proof(_binary_cycle(lambda x: 0.1 * x[0] + 0.2 * x[1] <= 0.3)) is None


def test_refusing_keeps_the_answer_the_ordinary_solve_gives():
    """The exact test alone reported 0 instead of -1."""
    model = _binary_cycle(lambda x: 0.1 * x[0] + 0.2 * x[1] <= 0.3)
    result = model.solve(time_limit=30, tuning=SolverTuning(finite_energy_cover=True))
    assert "finite energy cover" not in str(result.algorithm_route)
    assert result.objective == pytest.approx(-1.0, abs=1e-6)


def test_a_row_outside_the_grey_zone_still_decides():
    proof = _proof(_binary_cycle(lambda x: 0.25 * x[0] + 0.25 * x[1] <= 0.5))
    assert proof is not None and proof.objective == -1
    proof = _proof(_binary_cycle(lambda x: 0.25 * x[0] + 0.25 * x[1] <= 0.25))
    assert proof is not None and proof.objective == 0


def test_a_balance_row_is_used_only_if_every_nonzero_miss_is_clear():
    margin = F(1, 1000)
    # 0.1 * x + 0.1 * y misses only by multiples of the stored 0.1.
    assert _clearly_separated({(0,): F(0.1), (1,): F(0.1)}, margin)
    # 0.1 * x + 0.2 * y - 0.3 can miss by 2.8e-17, which the solver accepts.
    assert not _clearly_separated({(0,): F(0.1), (1,): F(0.2), (): -F(0.3)}, margin)
    assert _clearly_separated({(0,): F(1), (1,): F(-1), (): F(3)}, margin)
    assert not _clearly_separated({(0,): F(1), (1,): F(-1)}, None)  # unbounded


def _decimal_balance():
    """Each column is in two rows, so the chord route applies; x = (1, 1, 1) misses by 2.8e-17."""
    model = dm.Model()
    x = [model.binary(f"x{i}") for i in range(3)]
    row = 0.1 * x[0] + 0.2 * x[1] - 0.3 * x[2]
    model.subject_to(row == 0)
    model.subject_to(-row == 0)
    model.minimize(-x[0] * x[1])
    return model


def test_a_decimal_balance_row_keeps_the_chord_route_out():
    """The exact flow test alone excluded x = (1, 1, 1) and reported 0."""
    assert _proof(_decimal_balance()) is None


def test_a_decimal_balance_row_gives_the_ordinary_answer():
    result = _decimal_balance().solve(time_limit=30, tuning=SolverTuning(finite_energy_cover=True))
    assert "finite energy cover" not in str(result.algorithm_route)
    assert result.objective == pytest.approx(-1.0, abs=1e-6)


def test_a_balance_row_this_small_keeps_the_rectangle_route_out():
    """1e-5 * (x + y) == 0 accepts x + y == 1, which is no circulation around the center."""
    model = dm.Model()
    x = model.integer("x", shape=(2, 2), lb=-2, ub=2)
    for i in range(2):
        model.subject_to(1e-5 * x[i, 0] + 1e-5 * x[i, 1] == 0)
    for j in range(2):
        model.subject_to(1e-5 * x[0, j] + 1e-5 * x[1, j] == 0)
    model.subject_to(sum(x[i, j] ** 2 for i in range(2) for j in range(2)) <= 5)
    model.minimize(-sum((i + 1) * (j + 1) * x[i, j] ** 2 for i in range(2) for j in range(2)))
    assert _proof(model) is None


def _scaled_energy(weight, slack, ub=2):
    """x = (0, 0) meets weight * (x0**2 + x1**2) <= weight - slack; x = (1, 0) misses by slack."""
    model = dm.Model()
    x = [model.integer(f"x{i}", lb=-ub, ub=ub) for i in range(2)]
    model.subject_to(weight * x[0] ** 2 + weight * x[1] ** 2 <= weight - slack)
    model.minimize(-x[0] - x[1])
    return model


def test_a_flat_energy_margin_is_too_small_for_a_scaled_row():
    """The solver accepts x = (1, 0) at this scale, so x = (0, 0) is not forced."""
    assert _proof(_scaled_energy(1000.0, 0.05)) is None


def test_the_enlarged_budget_still_forces_a_point_clearly_alone():
    proof = _proof(_scaled_energy(1000.0, 500.0))
    assert proof is not None and proof.objective == 0


def test_a_cover_budget_inside_the_margin_refuses_the_rectangle():
    """The budget just reaches the four-cycles; the enlarged one reaches 4 * E4 too."""
    model, _ = _table(budget=16 - 1e-3)
    assert _proof(model) is None


def test_a_bound_just_past_an_integer_refuses():
    """0.3 / 0.1 is stored as 2.9999999999999996, whose exact floor is 2."""
    model = dm.Model()
    x = [model.integer(f"x{i}", lb=0, ub=0.3 / 0.1) for i in range(2)]
    model.subject_to(x[0] ** 2 + x[1] ** 2 <= 25)
    model.minimize(-x[0] - x[1])
    assert _proof(model) is None


def test_marker_line_reports_the_gate_once_per_solve(capfd):
    model = dm.Model()
    x = model.integer("x", shape=10, lb=-1, ub=1)
    model.subject_to(sum(x[i] ** 2 - 0.987421 * x[i] for i in range(10)) <= 0)
    model.minimize(-sum(x[i] for i in range(10)))
    result = model.solve(time_limit=10, tuning=SolverTuning(finite_energy_cover=True))
    assert "finite energy cover" in str(result.algorithm_route)
    lines = [ln for ln in capfd.readouterr().out.splitlines() if ln.startswith("[feature]")]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[feature\] name=finite-energy-cover applicable=1 acted=1 seconds=\d+\.\d+", lines[0]
    )


def test_marker_line_says_a_refused_model_is_not_applicable(capfd):
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    y = model.continuous("y", lb=0, ub=1)
    model.minimize(x * y)
    assert _proof(model) is None
    assert "name=finite-energy-cover applicable=0 acted=0 " in capfd.readouterr().out


def test_no_marker_line_with_the_switch_off(capfd):
    model = dm.Model()
    x = model.integer("x", lb=0, ub=3)
    model.minimize((x - 1) ** 2)
    model.solve(time_limit=10, tuning=SolverTuning(finite_energy_cover=False))
    assert "[feature]" not in capfd.readouterr().out
