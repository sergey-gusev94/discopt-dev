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
from discopt.validation.feasibility import verify_point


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
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    result = _marker_model().solve(time_limit=10)
    assert result.bound_source == "exact_search"
    marker = "[feature] name=potts-elimination "
    lines = [ln for ln in capfd.readouterr().out.splitlines() if ln.startswith(marker)]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[feature\] name=potts-elimination applicable=1 acted=1 seconds=\d+\.\d+", lines[0]
    )


def test_marker_line_says_a_refused_model_is_not_applicable(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    y = m.continuous("y", lb=0, ub=1)
    m.minimize(x * y)
    assert pe.certify(m, deadline=time.perf_counter() + 1) is None
    assert "name=potts-elimination applicable=0 acted=0 " in capfd.readouterr().out


def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_POTTS_ELIMINATION", "0")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    _marker_model().solve(time_limit=10)
    # Other features print their own lines; this one prints none.
    assert "name=potts-elimination" not in capfd.readouterr().out


def test_the_feature_is_on_by_default(monkeypatch):
    monkeypatch.delenv("DISCOPT_POTTS_ELIMINATION", raising=False)
    result = _marker_model().solve(time_limit=10)
    assert result.bound_source == "exact_search"
    assert result.solver_stats["potts/activated"] == 1


def test_no_marker_line_unless_the_harness_asks(monkeypatch, capfd):
    # stdout belongs to the caller, and ``--format json`` writes its document there.
    monkeypatch.setenv("DISCOPT_POTTS_ELIMINATION", "1")
    monkeypatch.delenv("DISCOPT_FEATURE_MARKERS", raising=False)
    result = _marker_model().solve(time_limit=10)
    assert result.bound_source == "exact_search"
    assert "[feature]" not in capfd.readouterr().out


def _torus_edges(shape, copies=1):
    """Edges of a periodic grid with the given side lengths, as disjoint copies."""
    size = math.prod(shape)
    edges = set()
    for copy in range(copies):
        for cell in itertools.product(*(range(n) for n in shape)):
            for axis in range(len(shape)):
                other = list(cell)
                other[axis] = (other[axis] + 1) % shape[axis]
                a = copy * size + int(np.ravel_multi_index(cell, shape))
                b = copy * size + int(np.ravel_multi_index(other, shape))
                if a != b:
                    edges.add((min(a, b), max(a, b)))
    return sorted(edges)


def _symmetric_model(count, labels, edges):
    """A Potts model with label-independent costs, written with few terms."""
    m = dm.Model()
    x = m.binary("x", shape=(count, labels))
    for g in range(count):
        m.subject_to(dm.sum(x[g]) == 1)
    m.minimize(sum(w * x[g, a] * x[h, a] for (g, h), w in edges.items() for a in range(labels)))
    return m


def _refusal_point(monkeypatch):
    """Record whether the order plan refused, which happens before any table."""
    original, refused = pe._symmetric_plan, []

    def plan(*args):
        try:
            return original(*args)
        except pe._Decline as refusal:
            refused.append(refusal.args)
            raise

    monkeypatch.setattr(pe, "_symmetric_plan", plan)
    return refused


@pytest.mark.parametrize("limit", ["patterns", "transitions"])
def test_fixed_limits_refuse_before_any_table(monkeypatch, limit):
    if limit == "patterns":
        # The first step of a 12-clique has width 11: 29525 patterns of 3 labels
        # exceed 16384, while its 88574 transitions are within 100000.
        count = 12
        edges = [(g, h) for g in range(count) for h in range(g + 1, count)]
    else:
        # Each 2x3x4 torus needs at most 9842 patterns per step and 59486
        # transitions, so two disjoint copies exceed only the 100000 transitions.
        count = 48
        edges = _torus_edges((2, 3, 4), copies=2)
    model = _symmetric_model(count, 3, {edge: 1 for edge in edges})
    refused = _refusal_point(monkeypatch)
    assert pe.certify(model, deadline=math.inf) is None
    assert len(refused) == 1
    if limit == "patterns":
        assert refused[0] == ("patterns", 0)
    else:
        assert refused[0][0] == "transitions"


def _independent_transitions(width, labels):
    """Count candidate transitions of one step by enumerating its patterns."""
    total = 0
    for colors in itertools.product(range(labels), repeat=width):
        if all(c <= max(colors[:i], default=-1) + 1 for i, c in enumerate(colors)):
            total += min(labels, len(set(colors)) + 1)
    return total


@pytest.mark.parametrize("labels", [2, 3, 4])
def test_order_plan_counts_match_the_reported_elimination(labels):
    rng = random.Random(1789 + labels)
    for _ in range(6):
        count = 8
        edges = {
            (g, h): rng.choice([-2, -1, 1, 2])
            for g in range(count)
            for h in range(g + 1, count)
            if rng.random() < 0.4
        }
        model, _ = _model([[0] * labels for _ in range(count)], edges)
        steps, transitions = pe._symmetric_plan(count, labels, list(edges), pe._Work(math.inf))
        assert transitions == sum(
            _independent_transitions(len(neighbors), labels) for _, neighbors in steps
        )
        proof = pe.certify(model, deadline=math.inf)
        assert proof is not None
        assert proof.stats["potts/transitions"] == transitions
        assert proof.stats["potts/max_width"] == max(len(neighbors) for _, neighbors in steps)


def test_torus_of_the_smallest_unsolved_graphpart_instances_solves():
    # The 2x3x4 torus is the graph of graphpart_3g-0234-0234. It has a proper
    # 3-coloring, (j + (i + k) mod 2) mod 3, so the minimum of the monochromatic
    # edge count is zero.
    edges = _torus_edges((2, 3, 4))
    model = _symmetric_model(24, 3, {edge: 1 for edge in edges})
    proof = pe.certify(model, deadline=math.inf)
    assert proof is not None and proof.value == 0
    assert proof.stats["potts/transitions"] == 59_486
    assert proof.stats["potts/max_width"] == 10
    # The total work charge of the elimination, the same as before the order plan.
    work = pe._Work(math.inf)
    pe._symmetric_eliminate([[0, 0, 0]] * 24, {edge: 1 for edge in edges}, work)
    assert work.operations == 86_308


def test_symmetric_kernel_keeps_the_first_minimum():
    # A unit-weight triangle with two labels: every coloring has one monochromatic
    # edge. Taking the first minimal color at each step gives [1, 0, 0]; taking the
    # last one would give [0, 1, 0].
    edges = {(0, 1): 1, (0, 2): 1, (1, 2): 1}
    cost, colors, _ = pe._symmetric_eliminate([[0, 0]] * 3, edges, pe._Work(math.inf))
    assert cost == 1
    assert colors == [1, 0, 0]


def _rounding_model():
    """Two groups of two labels; binary64 cannot represent 2**55 - 1 or 2**55 + 1."""
    m = dm.Model()
    x = m.binary("x", shape=(2, 2))
    for g in range(2):
        m.subject_to(dm.sum(x[g]) == 1)
    return m, x, 0.25 * (x[0, 0] * x[1, 0] + x[0, 1] * x[1, 1])


def test_witness_is_priced_by_the_native_evaluator(monkeypatch):
    # The exact optimum is 2**38 - 1, but Discopt's evaluator rounds (B - s) - B to 0,
    # so it prices every point at 2**38 or more. That optimum must not be published.
    monkeypatch.setenv("DISCOPT_POTTS_ELIMINATION", "1")
    big, offset = 2.0**55, 2.0**38
    model, x, ties = _rounding_model()
    model.minimize(offset + ((big - (x[0, 0] + x[0, 1])) - big) + ties)
    result = model.solve(time_limit=60)
    assert "potts/activated" not in result.solver_stats
    point = np.concatenate([np.asarray(result.x[v.name]).ravel() for v in model._variables])
    price = verify_point(model, point, with_objective=True).objective
    assert result.objective == price == offset
    assert result.bound <= price


def test_no_bound_above_a_known_start_point(monkeypatch):
    # The exact optimum is 2**38, but Discopt prices the start point at 2**38 - 1:
    # (B + 1) - B rounds to 0 there. A certified bound of 2**38 would cut it off.
    monkeypatch.setenv("DISCOPT_POTTS_ELIMINATION", "1")
    big, offset = 2.0**55, 2.0**38
    model, x, ties = _rounding_model()
    model.minimize(offset + (((big + x[0, 0]) - big) - x[0, 0]) + ties)
    start = {x: np.array([[1.0, 0.0], [0.0, 1.0]])}
    result = model.solve(time_limit=60, initial_solution=start)
    assert "potts/activated" not in result.solver_stats
    assert result.bound <= offset - 1


@pytest.mark.parametrize("costs", ["beyond_64_bits", "tied_minima"])
@pytest.mark.parametrize("labels", [2, 3, 4])
def test_symmetric_kernel_matches_exhaustive_search_for_wide_and_tied_costs(costs, labels):
    rng = random.Random(4242 + labels)
    count = 6
    for _ in range(4):
        edges = {}
        # The last group has no edge, so its elimination step has no factor.
        for g in range(count - 1):
            for h in range(g + 1, count - 1):
                if costs == "beyond_64_bits":
                    weight = rng.randrange(-9, 10) * 2**70 + rng.randrange(-9, 10) * 2**30
                else:
                    weight = rng.choice([-1, 0, 0, 1])
                if weight:
                    edges[(g, h)] = weight

        def value(colors):
            return sum(w * int(colors[g] == colors[h]) for (g, h), w in edges.items())

        expected = min(value(c) for c in itertools.product(range(labels), repeat=count))
        # The kernel itself, on exact integers. Costs this large cannot be published:
        # Discopt treats objective values of 1e19 or more as infinite.
        cost, colors, stats = pe._symmetric_eliminate(
            [[0] * labels for _ in range(count)], edges, pe._Work(math.inf)
        )
        assert stats["potts/color_symmetry"] == 1
        assert cost == expected and value(tuple(colors)) == expected
        if costs == "tied_minima":
            model, _ = _model([[0] * labels for _ in range(count)], edges)
            proof = pe.certify(model, deadline=math.inf)
            assert proof is not None and proof.value == proof.bound == expected
            point = np.asarray(proof.point).reshape(count, labels).argmax(axis=1)
            assert value(tuple(int(c) for c in point)) == expected


@pytest.mark.parametrize("late", [False, True])
def test_publication_check_counts_against_the_allowance(monkeypatch, late):
    # A fake clock that the publication check moves past the deadline when ``late``.
    from discopt.solvers import _publication

    now = [0.0]
    monkeypatch.setattr(pe, "_clock", lambda: now[0])
    original = _publication.exact_optimum

    def slow_check(*args, **kwargs):
        published = original(*args, **kwargs)
        if late:
            now[0] = 2.0
        return published

    monkeypatch.setattr(_publication, "exact_optimum", slow_check)
    model = _marker_model()
    before = set(vars(model))
    proof = pe.certify(model, deadline=1.0)
    if late:
        assert proof is None
        assert set(vars(model)) == before, "a late refusal keeps no evaluator caches"
    else:
        assert proof is not None


def test_start_points_are_read_only_for_a_finished_proof():
    calls = []

    def starts():
        calls.append(1)
        return []

    model = _marker_model()
    assert pe.certify(model, deadline=-math.inf, starts=starts) is None
    assert not calls
    assert pe.certify(model, deadline=math.inf, starts=starts) is not None
    assert calls == [1]
