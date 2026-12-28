"""Native exact certificates, raw-source checks and transactional refusals."""

import itertools
import time
from fractions import Fraction as Q

import discopt.modeling as dm

import numpy as np
import pytest
from discopt.solvers.boolean_levels import try_solve_levels


def layered(nlevels=8, *, double_first=False, scalar_objective=False):
    m = dm.Model()
    if scalar_objective:
        x = [m.binary(f"x{i}") for i in range(3 * nlevels)]
    else:
        x = m.binary("x", shape=(3 * nlevels,))
    # Three vertices per level, in permuted column order.
    labels = [(i * 7) % (3 * nlevels) for i in range(3 * nlevels)]
    terms = []
    for t in range(nlevels - 1):
        for i in range(3):
            for j in (i, (i + 1) % 3):
                u, v = labels[3 * t + i], labels[3 * (t + 1) + j]
                terms.append(x[u] + x[v] - 2 * x[u] * x[v])
    if double_first:
        terms.append(terms[0])
    body = sum(terms)
    if scalar_objective:
        m.maximize(body)
    else:
        z = m.continuous("z", lb=-np.inf, ub=np.inf)
        m.subject_to(z <= body)
        m.maximize(z)
    return m


def test_complete_native_result_and_original_witness():
    # This direct test exercises the new route, even though the legacy route
    # can solve this small model too. The value is checked independently.
    m = layered()
    before = list(m._constraints)
    activity = {}
    result = try_solve_levels(m, deadline=time.perf_counter() + 60, activity=activity)
    assert result is not None
    assert result.objective == result.bound == 42
    assert result.status == "optimal" and result.gap_certified and result.bound_valid
    assert result.node_count == 0 and result.solver_stats["boolean_exact/flip"] == 1
    assert list(m._constraints) == before


def test_dominant_edge_does_not_block_levels():
    # The doubled edge dominates at its first endpoint. With 540 bits the
    # inherited method exceeds its variable limit before any reduction.
    m = layered(180, double_first=True)
    deadline = time.perf_counter() + 60
    activity = {}
    assert try_solve_levels(m, deadline=deadline, activity=activity, max_action_seconds=0) is None
    assert activity["applicable"]
    result = try_solve_levels(m, deadline=deadline)
    assert result is not None and result.gap_certified and result.bound_valid
    # Alternating levels cut every edge, including the extra unit of weight.
    assert result.objective == result.bound == 6 * 179 + 1
    assert result.solver_stats["boolean_exact/flip"] == 1


def test_unfolded_square_payment_and_outside_bounds():
    # This route publishes only exact results. The payment formula belongs to
    # the proposed partial-bound path, not production code.
    def folding_allowance(diagonal, radii):
        return sum(abs(Q(c)) * r * (1 + r) for c, r in zip(diagonal, radii))

    rho = Q(1, 2**20)
    for point in (1 - rho, 1 + rho, -rho):
        raw = 1000 * point * point - 1000 * point
        payment = folding_allowance([1000], [rho])
        assert abs(raw) <= payment
    assert 1000 * (1 - rho) ** 2 - 1000 * (1 - rho) < 0
    assert folding_allowance([1000], [rho]) > 0  # folded linear coefficient is zero


def test_refusal_keeps_model_and_arguments():
    m = layered()
    rows = tuple(m._constraints)
    vars = tuple(m._variables)
    deadline = time.perf_counter() - 1
    activity = {}
    assert try_solve_levels(m, deadline=deadline, activity=activity) is None
    assert tuple(m._constraints) == rows and tuple(m._variables) == vars
    assert deadline < time.perf_counter()
    x = m._variables[0]
    m.subject_to(x[0] <= 0)
    assert try_solve_levels(m, deadline=time.perf_counter() + 60) is None


def test_failed_native_original_check_refuses(monkeypatch):
    import discopt.validation.feasibility as f

    monkeypatch.setattr(
        f, "verify_point", lambda *a, **k: f.VerifyResult(False, None, "test rejection")
    )
    assert try_solve_levels(layered(), deadline=time.perf_counter() + 60) is None


def test_kernel_flip_fields_and_input_boundaries():
    from discopt._rust import boolean_levels_solve

    for fields in ([0, 0, 0, 0], [2, -1, 3, 0]):
        edges = [(0, 1, 3), (1, 2, -2), (2, 3, 1)]
        order = [0, 1, 2, 3]
        expected = min(
            sum(h * (2 * b[i] - 1) for i, h in enumerate(fields))
            + sum(c * (2 * b[i] - 1) * (2 * b[j] - 1) for i, j, c in edges)
            for b in itertools.product((0, 1), repeat=4)
        )
        result = boolean_levels_solve(fields, edges, order, list(reversed(order)), 5)
        assert result is not None and result[0] == expected
        assert result[3] == (not any(fields))
    assert boolean_levels_solve([0, 0], [(0, 1, 1)], [0, 0], [1, 0], 1) is None
    assert boolean_levels_solve([0, 0], [(0, 1, 1)], [0, 1], [1, 0], 0) is None


def test_wide_original_order_is_a_comparison_not_an_allocation():
    result = try_solve_levels(layered(24), deadline=time.perf_counter() + 60)
    assert result is not None and result.objective == 138


def test_changed_source_after_native_work_refuses(monkeypatch):
    import discopt._rust as native

    original = native.boolean_levels_solve
    model = layered()

    def changed(*args):
        result = original(*args)
        if result is not None:
            zero = result[1].index(0)
            model.maximize(model._objective.expression + 1000 * model._variables[0][zero])
        return result

    monkeypatch.setattr(native, "boolean_levels_solve", changed)
    assert try_solve_levels(model, deadline=time.perf_counter() + 60) is None


def test_nonzero_field_without_legacy_reduction():
    m = layered()
    # A small field breaks complement symmetry without triggering dominance.
    row = m._constraints[0]
    x = m._variables[0]
    row.body = row.body - x[0] / 8
    result = try_solve_levels(m, deadline=time.perf_counter() + 60)
    assert result is not None
    assert result.objective == result.bound == 42.125
    assert result.solver_stats["boolean_exact/flip"] == 0


@pytest.mark.parametrize("change", ["sense", "builder_objective"])
def test_changed_objective_metadata_after_native_work_refuses(monkeypatch, change):
    import discopt._rust as native

    original = native.boolean_levels_solve
    model = layered()
    changed_metadata = []

    def changed(*args):
        result = original(*args)
        if result is not None:
            if change == "sense":
                # The same point remains feasible, but minimizing the free
                # carrier is now unbounded. A point check cannot catch this.
                model.minimize(model._objective.expression)
            else:
                x = model._variables[0]
                model.add_linear_objective(np.ones(x.size), x)
            changed_metadata.append(change)
        return result

    monkeypatch.setattr(native, "boolean_levels_solve", changed)
    assert try_solve_levels(model, deadline=time.perf_counter() + 60) is None
    assert changed_metadata == [change]


def test_public_level_marker_excludes_legacy_activity():
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = f"""
import sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
import discopt.modeling as dm
from test_boolean_levels import layered
m = dm.Model()
x = m.binary("x", shape=(3,))
m.minimize(x[0]*x[1]-x[0]-x[1]+2*x[2])
assert m.solve(time_limit=60, threads=1).algorithm_route == "exact-boolean"
r = layered(180).solve(time_limit=60, threads=1)
assert r.algorithm_route == "exact-boolean-levels"
assert r.objective == r.bound == 1074
"""
    env = dict(
        os.environ,
        DISCOPT_BOOLEAN_EXACT="1",
        DISCOPT_BOOLEAN_EXACT_LEVELS="1",
        DISCOPT_FEATURE_MARKERS="1",
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    lines = [s for s in run.stdout.splitlines() if s.startswith("[feature] name=boolean-levels ")]
    assert len(lines) == 2
    assert "applicable=0 acted=0 seconds=" in lines[0]
    assert "applicable=1 acted=1 seconds=" in lines[1]
