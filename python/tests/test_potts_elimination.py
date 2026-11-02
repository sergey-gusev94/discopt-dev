"""Exact finite model results, independent exhaustive checks, and refusal edges."""

import itertools
import math
import random
import re
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import potts_elimination as pe


def _model(unary, edges, *, maximize=False, gauge=False):
    m = dm.Model()
    count, labels = len(unary), len(unary[0])
    x = m.binary("x", shape=(count, labels))
    for g in range(count):
        m.subject_to(dm.sum(x[g]) == 1)
    expression = sum(unary[g][a] * x[g, a] for g in range(count) for a in range(labels))
    for (g, h), weight in edges.items():
        for a in range(labels):
            for b in range(labels):
                # General row and column offsets remain a Potts interaction.
                coefficient = weight * int(a == b)
                if gauge:
                    coefficient += a - 2 * b
                expression += coefficient * x[g, a] * x[h, b]
    (m.maximize if maximize else m.minimize)(expression)
    return m, x


@pytest.mark.parametrize("labels", [2, 3, 4])
@pytest.mark.parametrize("maximize", [False, True])
def test_exact_result_matches_independent_exhaustive_optimization(labels, maximize):
    rng = random.Random(781 + labels)
    for trial in range(8):
        count = 5
        unary = [[rng.randrange(-4, 5) for _ in range(labels)] for _ in range(count)]
        edges = {
            (g, h): rng.randrange(-4, 5)
            for g in range(count)
            for h in range(g + 1, count)
            if rng.randrange(2)
        }
        model, _ = _model(unary, edges, maximize=maximize, gauge=bool(trial % 2))
        values = []
        for colors in itertools.product(range(labels), repeat=count):
            value = sum(unary[g][colors[g]] for g in range(count))
            value += sum(
                weight * int(colors[g] == colors[h])
                + (colors[g] - 2 * colors[h] if trial % 2 else 0)
                for (g, h), weight in edges.items()
            )
            values.append(value)
        expected = (max if maximize else min)(values)
        proof = pe.certify(model, deadline=math.inf)
        assert proof is not None
        assert proof.value == expected
        point = np.asarray(proof.point).reshape(count, labels)
        assert np.all(point.sum(axis=1) == 1)
        colors = point.argmax(axis=1)
        actual = sum(unary[g][colors[g]] for g in range(count))
        actual += sum(
            weight * int(colors[g] == colors[h])
            + (int(colors[g]) - 2 * int(colors[h]) if trial % 2 else 0)
            for (g, h), weight in edges.items()
        )
        assert actual == expected


def test_solver_route_publishes_original_point_and_exact_bound(monkeypatch):
    monkeypatch.setenv("DISCOPT_POTTS_ELIMINATION", "1")
    model, x = _model([[0, 1, -1], [2, -1, 3], [-2, 1, 1]], {(0, 1): -3, (1, 2): 4, (0, 2): -2})
    proof = pe.certify(model, deadline=math.inf)
    result = model.solve(time_limit=120, max_nodes=2, deterministic=True)
    assert result.status == "optimal"
    assert result.objective == result.bound == proof.value
    assert result.bound_valid and result.gap_certified and result.gap == 0
    assert result.bound_source == "exact_search"
    assert result.node_count == 0
    assert result.solver_stats["potts/activated"] == 1
    assert np.array_equal(result.value(x).ravel(), proof.point)


def test_fractional_gauge_and_boolean_powers_remain_exact():
    model, x = _model([[0, 0], [0, 0]], {(0, 1): -1})
    model.minimize((x[0, 0] ** 2 + x[0, 1]) / 2 - x[0, 1] * x[1, 1] / 4)
    proof = pe.certify(model, deadline=math.inf)
    assert proof is not None and proof.value == 0.25


def test_color_symmetry_solves_a_clique_beyond_the_labelled_state_cap():
    # Nine vertices and four colors: balanced color classes (3,2,2,2) give six
    # monochromatic edges, and convexity of k*(k-1)/2 proves this is the minimum.
    model = dm.Model()
    x = model.binary("x", shape=(9, 4))
    for g in range(9):
        model.subject_to(dm.sum(x[g]) == 1)
    model.minimize(
        sum(x[g, a] * x[h, a] for g in range(9) for h in range(g + 1, 9) for a in range(4))
    )
    proof = pe.certify(model, deadline=math.inf)
    assert proof is not None and proof.value == 6
    assert proof.stats["potts/color_symmetry"] == 1
    assert proof.stats["potts/max_width"] == 8
    assert 4 ** proof.stats["potts/max_width"] > 16_384


@pytest.mark.parametrize("labels", [2, 3, 4])
def test_signed_color_orbits_match_exhaustive_search(labels):
    rng = random.Random(99)
    for _ in range(5):
        edges = {
            (g, h): rng.randrange(-3, 4)
            for g in range(6)
            for h in range(g + 1, 6)
            if rng.randrange(2)
        }
        model, _ = _model([[0] * labels for _ in range(6)], edges)
        expected = min(
            sum(weight * int(colors[g] == colors[h]) for (g, h), weight in edges.items())
            for colors in itertools.product(range(labels), repeat=6)
        )
        proof = pe.certify(model, deadline=math.inf)
        assert proof is not None and proof.value == expected
        assert proof.stats["potts/color_symmetry"] == 1


@pytest.mark.parametrize("extra", ["row", "bound", "uncovered", "overlap", "nonpotts", "builder"])
def test_incomplete_or_incompatible_source_refuses(extra):
    model, x = _model([[0, 0, 0], [0, 0, 0]], {(0, 1): -1})
    if extra == "row":
        model.subject_to(x[0, 0] + x[1, 0] <= 1)
    elif extra == "bound":
        x.lb = np.array([[1, 0, 0], [0, 0, 0]])
    elif extra == "uncovered":
        model.binary("unused")
    elif extra == "overlap":
        model.subject_to(x[0, 0] + x[0, 1] == 1)
    elif extra == "nonpotts":
        model.minimize(x[0, 0] * x[1, 1])
    else:
        model.add_linear_constraints(np.eye(6), x, "<=", np.ones(6))
    assert pe.certify(model, deadline=math.inf) is None


@pytest.mark.parametrize("hidden", ["zero_log", "power_zero", "variable_division"])
def test_unsupported_domains_cannot_be_cancelled(hidden):
    model, x = _model([[0, 0], [0, 0]], {})
    if hidden == "zero_log":
        model.minimize(0 * dm.log(x[0, 0]))
    elif hidden == "power_zero":
        model.minimize(dm.log(x[0, 0]) ** 0)
    else:
        model.minimize(0 / x[0, 0])
    assert pe.certify(model, deadline=math.inf) is None


def test_source_revalidated_before_publication(monkeypatch):
    model, x = _model([[0, 0], [0, 0]], {(0, 1): -1})
    original = pe._symmetric_eliminate

    def mutate(*args):
        answer = original(*args)
        model.subject_to(x[0, 0] <= 0)
        return answer

    monkeypatch.setattr(pe, "_symmetric_eliminate", mutate)
    assert pe.certify(model, deadline=math.inf) is None


def test_unfinished_proof_and_dense_width_refuse():
    model, _ = _model(
        [[0, 0, 0] for _ in range(12)],
        {(g, h): (-1) ** (g + h) for g in range(12) for h in range(g + 1, 12)},
    )
    assert pe.certify(model, deadline=-math.inf) is None
    assert pe.certify(model, deadline=math.inf) is None


def test_unrepresentable_objective_is_not_published():
    model, x = _model([[0, 0], [0, 0]], {})
    model.minimize((x[0, 0] + x[0, 1]) / 3)
    assert pe.certify(model, deadline=math.inf) is None


@pytest.mark.parametrize("enabled", [False, True])
def test_switch_off_and_explicit_backend_do_not_enter_producer(monkeypatch, enabled):
    monkeypatch.setenv("DISCOPT_POTTS_ELIMINATION", "1" if enabled else "0")

    def forbidden(*args, **kwargs):
        pytest.fail("unrequested optional producer")

    monkeypatch.setattr(pe, "certify", forbidden)
    # The normal MILP route is inexpensive and independently verifies the point.
    model = dm.Model()
    x = model.binary("x", shape=2)
    model.subject_to(dm.sum(x) == 1)
    model.minimize(x[0] - x[1])
    options = {"milp_backend": "highs"} if enabled else {}
    result = model.solve(time_limit=120, deterministic=True, **options)
    assert result.status == "optimal" and result.objective == -1


def test_incumbent_callback_keeps_its_screening_route(monkeypatch):
    monkeypatch.setenv("DISCOPT_POTTS_ELIMINATION", "1")
    model, _ = _model([[0, 1], [1, 0]], {})
    calls = []

    def forbidden(*args, **kwargs):
        pytest.fail("the optional proof bypassed an incumbent callback")

    monkeypatch.setattr(pe, "certify", forbidden)
    result = model.solve(
        time_limit=120,
        deterministic=True,
        incumbent_callback=lambda ctx, owner, point: calls.append(1) or True,
    )
    assert calls and result.status == "optimal" and result.objective == 0


def test_invalid_branching_selector_still_raises_with_feature_on(monkeypatch):
    monkeypatch.setenv("DISCOPT_POTTS_ELIMINATION", "1")
    model, _ = _model([[0, 1], [1, 0]], {})
    with pytest.raises(ValueError, match="branching_rule|native MILP tree"):
        model.solve(branching_rule="invalid", time_limit=120)


def _marker_model():
    return _model([[0, 1], [1, 0], [2, 0]], {(0, 1): 1, (1, 2): -1})[0]


def test_marker_line_reports_the_gate_once_per_solve(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_POTTS_ELIMINATION", "1")
    result = _marker_model().solve(time_limit=10)
    assert result.bound_source == "exact_search"
    lines = [ln for ln in capfd.readouterr().out.splitlines() if ln.startswith("[feature]")]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[feature\] name=potts-elimination applicable=1 acted=1 seconds=\d+\.\d+", lines[0]
    )


def test_marker_line_says_a_refused_model_is_not_applicable(capfd):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    y = m.continuous("y", lb=0, ub=1)
    m.minimize(x * y)
    assert pe.certify(m, deadline=time.perf_counter() + 1) is None
    assert "name=potts-elimination applicable=0 acted=0 " in capfd.readouterr().out


def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.delenv("DISCOPT_POTTS_ELIMINATION", raising=False)
    _marker_model().solve(time_limit=10)
    assert "[feature]" not in capfd.readouterr().out
