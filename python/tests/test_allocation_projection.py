"""Rotated-cone routing and source checks, including the norm's apex."""

from unittest.mock import Mock

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.rotated_cone import prepare
from discopt.solver import _check_constraint_feasibility, _infer_constraint_bounds, _make_evaluator


def model(scale=1, direction=1):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1e6)
    t = m.continuous("t", lb=0)
    z = m.binary("z")
    m.subject_to(
        direction * (scale * x * x - t * z) <= 0
        if direction == 1
        else direction * (scale * x * x - t * z) >= 0
    )
    m.minimize(t + z)
    return m, x, t, z


@pytest.mark.parametrize("scale", [0.25, 1, 4])
@pytest.mark.parametrize("direction", [-1, 1])
def test_exact_cone_and_caller_unchanged(scale, direction):
    m, x, t, z = model(scale, direction)
    row = m._constraints[0]
    n = prepare(m)
    assert n is not m and m._constraints[0] is row
    assert n._variables is m._variables and n._objective is m._objective
    from discopt._relax.convexity import classify_model

    assert classify_model(n)[0]
    ev = _make_evaluator(n)
    for values in [[0, 0, 0], [0.5, scale * 0.25, 1], [0.5, scale * 0.25 - 0.1, 1]]:
        got = ev.evaluate_constraints(np.array(values))[0]
        expected = scale * values[0] ** 2 - values[1] * values[2]
        assert (got <= 1e-12) == (expected <= 1e-12)


@pytest.mark.parametrize("arena", ["0", "1"])
def test_apex_has_finite_valid_norm_subgradient(monkeypatch, arena):
    monkeypatch.setenv("DISCOPT_ARENA_TAPE", arena)
    m, *_ = model()
    n = prepare(m)
    ev = _make_evaluator(n)
    zero = np.zeros(3)
    assert np.isfinite(ev.evaluate_constraints(zero)).all()
    jac = ev.evaluate_jacobian(zero)
    if hasattr(jac, "toarray"):
        jac = jac.toarray()
    assert np.isfinite(jac).all()
    # The norm part has subgradient zero, so the full row is -t-z at its apex.
    np.testing.assert_allclose(np.asarray(jac).reshape(-1), [0, -1, -1])


def test_source_guard_precedes_explicit_and_implicit_incumbents(monkeypatch):
    monkeypatch.setenv("DISCOPT_ROTATED_CONE_ORACLE", "1")
    m, *_ = model()
    n = prepare(m)
    guard = n._rotated_cone_source
    point = np.array([1e6, 1e12 - 1, 1.0])
    # Norm evaluation cancels to zero at this scale; source residual is exactly 1.
    ev = _make_evaluator(n)
    cl, cu = _infer_constraint_bounds(n, ev)
    assert abs(ev.evaluate_constraints(point)[0]) < 1e-4
    assert not _check_constraint_feasibility(ev, point, cl, cu)
    tree = Mock()
    wrapped = guard.wrap(tree, n)
    assert wrapped.inject_incumbent(point, 0) is False
    tree.inject_incumbent.assert_not_called()
    wrapped.import_results(np.array([0]), np.array([2.0]), point[None, :], np.array([True]))
    args, kwargs = tree.import_results.call_args
    assert np.isneginf(args[1][0]) and not args[3][0]
    assert args[4] is None and args[5] is None  # no region exclusion or infeasibility claim
    assert np.isnan(kwargs["point_values"][0])


def test_original_objective_is_used_before_injection():
    m, *_ = model()
    n = prepare(m)
    tree = Mock()
    wrapped = n._rotated_cone_source.wrap(tree, n)
    point = np.array([0.5, 0.25, 1.0])
    wrapped.inject_incumbent(point, -1e20)
    assert tree.inject_incumbent.call_args.args[1] == 1.25
    wrapped.import_results(np.array([0]), np.array([1.0]), point[None, :], np.array([True]))
    assert tree.import_results.call_args.kwargs["point_values"][0] == 1.25


@pytest.mark.parametrize(
    "bad", ["negative_factor", "remainder", "constant", "equality", "parameter", "objective"]
)
def test_structural_refusals(bad):
    m, x, t, z = model()
    if bad == "negative_factor":
        t.lb = -1
    elif bad == "remainder":
        m.subject_to(x * t >= 0.2)
    elif bad == "constant":
        m._constraints[0].body = m._constraints[0].body + 1e-30
    elif bad == "equality":
        m._constraints[0].sense = "=="
    elif bad == "parameter":
        p = m.parameter("a", 1.0)
        m._constraints[0].body = p * x * x - t * z
    else:
        m.minimize(x * x + t + z)
    assert prepare(m) is m


def test_deadline_and_sparse_work_refuse_without_mutation(monkeypatch):
    m, *_ = model()
    rows = m._constraints
    assert prepare(m, deadline=lambda: True) is m and m._constraints is rows
    import discopt._relax.rotated_cone as rc

    monkeypatch.setattr(rc, "_MAX_WORK", 1)
    assert prepare(m) is m and m._constraints is rows


def test_rounded_polynomial_coefficient_is_not_a_certificate():
    m, x, t, z = model()
    m._constraints[0].body = 1e16 * x * x - x * x - 1e16 * x * x + 0.5 * x * x - t * z
    assert prepare(m) is m  # exact negative square, not a cone


def test_small_cone_routes_and_checks_source(monkeypatch):
    monkeypatch.setenv("DISCOPT_ROTATED_CONE_ORACLE", "1")
    m, x, t, z = model()
    m.subject_to(x == 0.5)
    r = m.solve(time_limit=30, max_nodes=20, deterministic=True, threads=1)
    assert "rotated-cone" in r.algorithm_route
    assert r.x is not None and abs(r.objective - 1.25) < 1e-3
    point = np.array([float(np.asarray(r.x[v.name])) for v in [x, t, z]])
    assert point[0] ** 2 - point[1] * point[2] <= 1e-4
    assert r.bound is None or r.bound <= 1.25 + 1e-5


def test_large_valid_bound_still_checks_the_source():
    m, *_ = model()
    n = prepare(m)
    tree = Mock()
    wrapped = n._rotated_cone_source.wrap(tree, n)
    point = np.array([1e6, 1e12 - 1, 1.0])
    wrapped.import_results(np.array([0]), np.array([1e25]), point[None, :], np.array([True]))
    assert np.isneginf(tree.import_results.call_args.args[1][0])


def test_coefficient_overflow_and_symbolic_side_refuse():
    m, x, t, z = model()
    m._constraints[0].body = 1e308 * (1e308 * x * x) - t * z
    assert prepare(m) is m
    m, x, t, z = model()
    m._constraints[0].rhs = x
    assert prepare(m) is m


def test_nonfinite_source_rows_are_refused(monkeypatch):
    m, *_ = model()
    n = prepare(m)
    monkeypatch.setattr(
        n._rotated_cone_source.evaluator, "evaluate_constraints", lambda x: np.array([np.nan])
    )
    assert not n._rotated_cone_source.check(np.array([0.0, 0.0, 0.0]))


def test_huge_coefficient_product_stays_inside_bit_budget():
    m, x, t, z = model()
    expr = x
    for _ in range(100):
        expr = expr * 1e308
    m._constraints[0].body = expr * x - t * z
    assert prepare(m) is m


def test_recomputed_sentinel_objective_cannot_be_an_incumbent():
    m, x, t, z = model()
    m.minimize(1e30 * t + z)
    n = prepare(m)
    tree = Mock()
    wrapped = n._rotated_cone_source.wrap(tree, n)
    assert wrapped.inject_incumbent(np.array([0.0, 1.0, 1.0]), 0.0) is False
    tree.inject_incumbent.assert_not_called()
