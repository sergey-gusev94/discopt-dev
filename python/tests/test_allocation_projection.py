"""Rotated-cone routing and source checks, including the norm's apex."""

import logging
from unittest.mock import Mock

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.integer_quadratic import _libm_premise
from discopt._relax.rotated_cone import prepare
from discopt.modeling.core import SolveResult
from discopt.solver import _check_constraint_feasibility, _infer_constraint_bounds, _make_evaluator
from discopt.validation.feasibility import verify_point

requires_cone_platform = pytest.mark.skipif(
    not _libm_premise(), reason="requires the rotated-cone libm premise"
)


@pytest.fixture(autouse=True)
def feature_on(monkeypatch):
    monkeypatch.setenv("DISCOPT_ROTATED_CONE_ORACLE", "1")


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


def test_cone_refuses_without_the_libm_premise(monkeypatch):
    from discopt._relax import integer_quadratic

    monkeypatch.setattr(integer_quadratic, "_libm_premise", lambda: False)
    m, *_ = model()
    assert prepare(m) is m


@requires_cone_platform
def test_cone_refuses_in_a_twin_that_otherwise_matches():
    from discopt.modeling._recentre import recentre
    from discopt.solvers._publication import recentred_inner

    m, _, t, z = model()
    w = m.continuous("w", lb=1000, ub=1001)
    m.minimize(w + t + z)
    rc = recentre(m, ratio=100)
    assert rc is not None
    twin = rc.model
    assert prepare(twin) is not twin
    with recentred_inner():
        assert prepare(twin) is twin
    twin._recentre_inner = True
    assert prepare(twin) is twin


@requires_cone_platform
@pytest.mark.parametrize("scale", [0.25, 1, 4])
@pytest.mark.parametrize("direction", [-1, 1])
def test_exact_cone_and_caller_unchanged(scale, direction):
    m, x, t, z = model(scale, direction)
    row = m._constraints[0]
    n = prepare(m)
    assert n is not m and m._constraints[0] is row
    assert [v.name for v in n._variables] == [v.name for v in m._variables]
    from discopt._relax.convexity import classify_model

    assert classify_model(n)[0]
    ev = _make_evaluator(n)
    for values in [[0, 0, 0], [0.5, scale * 0.25, 1], [0.5, scale * 0.25 - 0.1, 1]]:
        got = ev.evaluate_constraints(np.array(values))[0]
        expected = scale * values[0] ** 2 - values[1] * values[2]
        assert (got <= 1e-12) == (expected <= 1e-12)


@requires_cone_platform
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


@requires_cone_platform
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


@requires_cone_platform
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


@requires_cone_platform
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


@requires_cone_platform
def test_deadline_and_sparse_work_refuse_without_mutation(monkeypatch):
    m, *_ = model()
    rows = m._constraints
    assert prepare(m, deadline=lambda: True) is m and m._constraints is rows
    import discopt._relax.rotated_cone as rc

    monkeypatch.setattr(rc, "_MAX_WORK", 1)
    assert prepare(m) is m and m._constraints is rows


@requires_cone_platform
def test_rounded_polynomial_coefficient_is_not_a_certificate():
    m, x, t, z = model()
    m._constraints[0].body = 1e16 * x * x - x * x - 1e16 * x * x + 0.5 * x * x - t * z
    assert prepare(m) is m  # exact negative square, not a cone


@requires_cone_platform
def test_small_cone_routes_and_checks_source(monkeypatch):
    from discopt.solvers import _publication

    monkeypatch.setenv("DISCOPT_ROTATED_CONE_ORACLE", "1")
    m, x, t, z = model()
    m.subject_to(x == 0.5)
    with pytest.raises(_publication.LiftedRowsRefused) as refusal:
        with _publication.require_unlifted_rows() as guard:
            m.solve(time_limit=30, max_nodes=20, deterministic=True, threads=1)
    assert refusal.value.guard is guard
    assert not _publication.is_lifted()

    r = m.solve(time_limit=30, max_nodes=20, deterministic=True, threads=1)
    assert "rotated-cone" in r.algorithm_route
    assert r.x is not None and abs(r.objective - 1.25) < 1e-3
    point = np.array([float(np.asarray(r.x[v.name])) for v in [x, t, z]])
    assert point[0] ** 2 - point[1] * point[2] <= 1e-4
    assert r.bound is None or r.bound <= 1.25 + 1e-5


@requires_cone_platform
def test_large_valid_bound_still_checks_the_source():
    m, *_ = model()
    n = prepare(m)
    tree = Mock()
    wrapped = n._rotated_cone_source.wrap(tree, n)
    point = np.array([1e6, 1e12 - 1, 1.0])
    wrapped.import_results(np.array([0]), np.array([1e25]), point[None, :], np.array([True]))
    assert np.isneginf(tree.import_results.call_args.args[1][0])


@requires_cone_platform
def test_coefficient_overflow_and_symbolic_side_refuse():
    m, x, t, z = model()
    m._constraints[0].body = 1e308 * (1e308 * x * x) - t * z
    assert prepare(m) is m
    m, x, t, z = model()
    m._constraints[0].rhs = x
    assert prepare(m) is m


@requires_cone_platform
def test_nonfinite_source_rows_are_refused(monkeypatch):
    m, *_ = model()
    n = prepare(m)
    monkeypatch.setattr(
        n._rotated_cone_source.evaluator, "evaluate_constraints", lambda x: np.array([np.nan])
    )
    assert not n._rotated_cone_source.check(np.array([0.0, 0.0, 0.0]))


@requires_cone_platform
def test_huge_coefficient_product_stays_inside_bit_budget():
    m, x, t, z = model()
    expr = x
    for _ in range(100):
        expr = expr * 1e308
    m._constraints[0].body = expr * x - t * z
    assert prepare(m) is m


@requires_cone_platform
def test_recomputed_sentinel_objective_cannot_be_an_incumbent():
    m, x, t, z = model()
    m.minimize(1e30 * t + z)
    n = prepare(m)
    tree = Mock()
    wrapped = n._rotated_cone_source.wrap(tree, n)
    assert wrapped.inject_incumbent(np.array([0.0, 1.0, 1.0]), 0.0) is False
    tree.inject_incumbent.assert_not_called()


@requires_cone_platform
@pytest.mark.parametrize("h", [1.0, 1e8])
def test_published_bound_support_covers_native_accepted_premises(h):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    t = m.continuous("t", lb=0)
    z = m.binary("z")
    m.subject_to(x * x - h * t * z <= 0)
    m.minimize(t + z)
    n = prepare(m)
    ev = _make_evaluator(n)
    oracle = ev._rotated_cone_bound_evaluator
    reference = np.array([0.5, 0.25 / h, 1.0])
    oracle.evaluate_constraints(reference)
    source = n._rotated_cone_source
    for point in [np.array([0.5, (0.25 - 0.9e-4) / h, 1.0]), np.array([0.0, -0.9e-6, 0.0])]:
        assert source.check(point, integer=True)
        cols, coefs, constant = next(iter(oracle._rows.values()))
        from fractions import Fraction as F

        stored = F(constant) + sum((F(c) * F(float(point[i])) for i, c in zip(cols, coefs)), F(0))
        assert stored <= 0
    # A raw exact-norm support at the second point magnifies the bound allowance.
    assert ev.evaluate_constraints(np.array([0.0, -0.9e-6, 0.0]))[0] > 1e-6


@requires_cone_platform
def test_unbounded_flow_uses_tolerance_certified_affine_link():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=float("inf"))
    t = m.continuous("t", lb=0)
    z = m.binary("z")
    m.subject_to(x <= 2 * z)
    m.subject_to(x * x <= t * z)
    m.minimize(t + z)
    n = prepare(m)
    assert n is not m
    point = np.array([2 * 0.9e-6 + 0.9e-4, 0.0, 0.9e-6])
    assert n._rotated_cone_source.check(point, integer=True)
    ev = _make_evaluator(n)
    oracle = ev._rotated_cone_bound_evaluator
    values = oracle.evaluate_constraints(point)
    assert np.all(values <= 0)


@requires_cone_platform
@pytest.mark.parametrize("flow", [1 - 5e-7, 1 + 5e-7])
def test_scaled_demand_link_and_cone_cover_verifier_point(flow):
    from discopt.solver import _extract_variable_info
    from discopt.solvers._root_presolve import tighten_root_bounds_with_fbbt
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.continuous("x", lb=0)
    t = m.continuous("t", lb=0)
    z = m.binary("z")
    scale = 1e6
    m.subject_to(scale * x == scale)
    m.subject_to(scale * x <= scale * z)
    m.subject_to(scale * x**2 <= scale * t * z)
    m.minimize(t + z)
    accepted = np.array([flow, flow**2 - 5e-7, 1.0])
    verdict = verify_point(m, accepted, with_objective=True)
    assert verdict.ok, verdict.reason

    n = prepare(m)
    assert n is not m
    assert not n._rotated_cone_source.check(accepted, integer=True)
    _, lo, hi, offsets, sizes = _extract_variable_info(n)
    assert hi[0] < 1.001
    lo, hi, infeasible, _ = tighten_root_bounds_with_fbbt(n, lo, hi, offsets, sizes)
    assert not infeasible
    assert np.all(lo <= accepted) and np.all(accepted <= hi)

    oracle = n._rotated_cone_bound_evaluator
    assert np.all(oracle.evaluate_constraints(accepted) <= 0)
    assert oracle.evaluate_objective(accepted) <= verdict.objective
    outside = accepted.copy()
    outside[1] -= 10
    assert oracle.evaluate_constraints(outside)[oracle.cones[0].row] > 0


@requires_cone_platform
def test_half_scale_flow_link_preserves_exact_feasible_point():
    from discopt.solver import _extract_variable_info
    from discopt.solvers._root_presolve import tighten_root_bounds_with_fbbt

    m = dm.Model()
    x = m.continuous("x", lb=0)
    t = m.continuous("t", lb=0)
    z = m.binary("z")
    m.subject_to(0.5 * x <= z)
    m.subject_to(x == 2)
    m.subject_to(x**2 <= t * z)
    m.minimize(t + z)

    n = prepare(m)
    assert n is not m
    _, lo, hi, offsets, sizes = _extract_variable_info(n)
    assert hi[0] >= 2
    lo, hi, infeasible, _ = tighten_root_bounds_with_fbbt(n, lo, hi, offsets, sizes)
    assert not infeasible
    point = np.array([2.0, 4.0, 1.0])
    assert np.all(lo <= point) and np.all(point <= hi)


@requires_cone_platform
def test_double_scale_flow_link_caps_the_flow():
    m, x, _, z = model()
    m.subject_to(2 * x <= z)
    n = prepare(m)
    assert n is not m
    assert float(n._variables[0].ub) < 0.501


@requires_cone_platform
def test_half_scale_flow_link_pays_the_closed_label_allowance():
    m, x, _, z = model()
    m.subject_to(0.5 * x <= z)
    n = prepare(m)
    assert n is not m
    assert n._rotated_cone_bound_evaluator.cones[0].off >= 2.2e-4


@requires_cone_platform
def test_verifier_relative_box_endpoint_is_in_the_outer_model():
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=100)
    t = m.continuous("t", lb=0)
    z = m.binary("z")
    m.subject_to(x**2 <= t * z)
    m.minimize(t + z)
    point = np.array([100.005, 10100.0, 1.0])
    assert verify_point(m, point).ok
    n = prepare(m)
    assert n is not m
    assert float(n._variables[0].ub) >= point[0]


@requires_cone_platform
def test_invalid_bound_import_and_none_result_abstain():
    m, *_ = model()
    n = prepare(m)
    tree = Mock()
    wrapped = n._rotated_cone_source.wrap(tree, n)
    wrapped.import_results(
        np.array([0, 1]), np.array([np.nan, np.inf]), np.zeros((2, 3)), np.ones(2, bool)
    )
    assert np.all(np.isneginf(tree.import_results.call_args.args[1]))
    from discopt.modeling.core import SolveResult

    r = SolveResult(status="unknown", objective=None, bound=None, x=None)
    assert n._rotated_cone_source.finalize(r, 1e-4, 1e-6).bound is None


@requires_cone_platform
def test_owned_safe_bound_does_not_require_kkt_or_finite_search_value(monkeypatch):
    from discopt.solver import _apply_convex_node_safe_bounds
    from discopt.solvers.convex_node_bound import SafeBoundBudget

    m, x, t, z = model()
    n = prepare(m)
    evaluator = _make_evaluator(n)
    cl, cu = _infer_constraint_bounds(n, evaluator)
    raw = np.array([-np.inf])
    points, proved, abstained, _ = _apply_convex_node_safe_bounds(
        evaluator,
        [np.array([0.0, 0.0, 0.0])],
        [np.array([1e6, np.inf, 1.0])],
        raw,
        np.array([[0.5, 0.25, 1.0]]),
        cl,
        cu,
        deadline=None,
        budget=SafeBoundBudget(),
    )
    assert proved == 1 and abstained == 0 and np.isfinite(raw[0])
    assert raw[0] <= 1.25
    assert np.isnan(points[0])


def test_node_lp_receives_the_paid_affine_objective_constant(monkeypatch):
    from discopt._relax.rotated_cone_bound import BoundOracle
    from discopt.solvers import convex_node_bound as bounds

    x = np.r_[1.0, np.full(4096, 2.0**-54)]
    objective = {(i,): 1.0 for i in range(x.size)}
    objective[()] = 0.375
    oracle = BoundOracle(None, (), (), 2.0**-60, objective)
    solve_lp = Mock(return_value=(None, None, "test LP capture"))
    monkeypatch.setattr(bounds, "_lp_dual", solve_lp)

    bounds.convex_node_safe_bound(
        oracle, x, np.zeros_like(x), np.full_like(x, np.inf), [], []
    )
    lp = solve_lp.call_args.args[0]
    assert lp.obj_const == np.nextafter(0.375, -np.inf)


@requires_cone_platform
def test_link_hull_support_pays_accepted_link_and_cone_errors():
    from fractions import Fraction as F

    m, x, t, z = model()
    m.subject_to(x <= 1024 * z)
    n = prepare(m)
    oracle = n._rotated_cone_bound_evaluator
    assert oracle.cones[0].off is not None
    for anchor in [np.array([0.0, 0.0, 0.0]), np.array([128.0, 32768.0, 0.5])]:
        oracle.evaluate_constraints(anchor)
        cols, coefs, constant = oracle._rows[0]
        for b in [0, 1]:
            zz = b + (0.9e-5 if b == 0 else -0.9e-5)
            xx = 1024 * zz + 0.9e-4 if b == 0 else 0.5
            tt = (xx**2 - (0.9e-4 if b else 0.0)) / zz
            point = np.array([xx, tt, zz])
            assert n._rotated_cone_source.check(point, integer=True)
            point[2] = b
            lhs = F(constant) + sum(F(a) * F(float(point[i])) for i, a in zip(cols, coefs))
            assert lhs <= 0


@requires_cone_platform
def test_length_one_vectors_refuse_without_changing_layout():
    m = dm.Model()
    x = m.continuous("x", shape=(1,), lb=0, ub=1e6)
    t = m.continuous("t", lb=0)
    z = m.binary("z")
    m.subject_to(x * x <= t * z)
    m.minimize(t + z)
    assert prepare(m) is m
    assert x.shape == (1,)


@requires_cone_platform
def test_markers_are_opt_in_and_do_not_pollute_default_cli_output(monkeypatch, capsys):
    monkeypatch.delenv("DISCOPT_FEATURE_MARKERS", raising=False)
    m, *_ = model()
    assert prepare(m) is not m
    assert capsys.readouterr().out == ""
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    assert prepare(m) is not m
    assert "[feature] name=allocationprojection applicable=1 acted=1" in capsys.readouterr().out


@requires_cone_platform
@pytest.mark.parametrize("price", [1.0, 10000.0])
def test_node_propagation_preserves_accepted_outer_point(monkeypatch, price):
    import discopt.solver as solver

    m, x, t, z = model()
    m.subject_to(x <= z)
    m.subject_to(x == 0.5)
    m.minimize(price * t + z)
    n = prepare(m)
    accepted = np.array([0.49991, 0.49991**2 - 0.00009, 1.0])
    assert n._rotated_cone_source.check(accepted, integer=True)
    accepted_obj = n._rotated_cone_source.evaluator.evaluate_objective(accepted)
    original = solver._apply_convex_node_safe_bounds

    def bounds(ev, lo, hi, *args, **kwargs):
        assert lo[0][0] <= accepted[0] <= hi[0][0]
        return original(ev, lo, hi, *args, **kwargs)

    monkeypatch.setattr(solver, "_apply_convex_node_safe_bounds", bounds)
    r = m.solve(time_limit=10, max_nodes=1, batch_size=1, deterministic=True)
    assert r.bound is None or r.bound <= accepted_obj


@pytest.mark.parametrize(
    "engine,module,entry",
    [
        ("benders", "discopt.decomposition.benders", "solve_benders"),
        ("lagrangian", "discopt.decomposition.lagrangian", "solve_lagrangian"),
    ],
)
def test_explicit_decomposition_dispatch(monkeypatch, engine, module, entry):
    import importlib

    m, x, t, z = model()
    m.subject_to(x >= 0.5)

    def reached(*args, **kwargs):
        raise RuntimeError("SELECTED_DECOMPOSITION")

    monkeypatch.setattr(importlib.import_module(module), entry, reached)
    with pytest.raises(RuntimeError, match="SELECTED_DECOMPOSITION"):
        m.solve(decomposition=engine, time_limit=10)


@requires_cone_platform
def test_cone_retry_and_polish_use_absolute_deadline(monkeypatch):
    import discopt.solver as solver
    import discopt.solvers.nlp_pounce as pounce
    from discopt.solvers import NLPResult, SolveStatus

    m, *_ = model()
    ev = _make_evaluator(prepare(m))
    now = [10.0]
    ev._rotated_cone_deadline = 11.0
    monkeypatch.setattr(solver.time, "perf_counter", lambda: now[0])
    calls = []

    def stalled(proxy, start, **kwargs):
        calls.append(kwargs["options"]["max_wall_time"])
        now[0] = 11.1
        return NLPResult(status=SolveStatus.ITERATION_LIMIT, x=start, objective=0.0)

    monkeypatch.setattr(pounce, "solve_nlp", stalled)
    solver._solve_node_nlp_pounce(
        ev, np.zeros(3), np.zeros(3), np.ones(3), [(0, 0)], {"max_wall_time": 30.0}, convex=True
    )
    assert calls == [1.0]


@pytest.mark.parametrize(
    "options", [{"presolve": False}, {"subnlp_frequency": 1}, {"pounce_options": {"max_iter": 1}}]
)
def test_spatial_options_decline_cone_route(monkeypatch, options):
    import discopt._relax.rotated_cone as cone

    m, x, t, z = model()

    def refused(*args, **kwargs):
        pytest.fail("cone route bypassed an explicit spatial option")

    monkeypatch.setattr(cone, "prepare", refused)
    m.solve(time_limit=0.1, max_nodes=1, **options)


@requires_cone_platform
def test_owned_callbacks_poll_the_clock_inside_a_native_iteration(monkeypatch):
    import discopt.solvers.nlp_pounce as backend

    m, *_ = model()
    ev = _make_evaluator(prepare(m))
    now = [1.0]
    ev._rotated_cone_deadline = 2.0
    monkeypatch.setattr(backend.time, "perf_counter", lambda: now[0])
    callbacks = backend._make_pounce_callbacks(ev)
    assert callbacks.intermediate(iter_count=0)
    assert np.isfinite(callbacks.objective(np.zeros(3)))
    now[0] = 2.1
    assert not callbacks.intermediate(iter_count=1)
    for method, args in [
        (callbacks.objective, (np.zeros(3),)),
        (callbacks.constraints, (np.zeros(3),)),
        (callbacks.hessian, (np.zeros(3), np.zeros(1), 1.0)),
    ]:
        with pytest.raises(TimeoutError, match="cone search deadline"):
            method(*args)


@requires_cone_platform
def test_owned_timeout_iterate_goes_to_bounding_without_another_start(monkeypatch):
    import discopt.solver as solver
    from discopt.solvers import NLPResult, SolveStatus

    m, *_ = model()
    ev = _make_evaluator(prepare(m))
    ev._rotated_cone_deadline = solver.time.perf_counter() + 10
    point = np.array([0.0, 0.0, 0.0])
    solve = Mock(return_value=NLPResult(status=SolveStatus.TIME_LIMIT, x=point, objective=0.0))
    monkeypatch.setattr(solver, "_solve_node_nlp", solve)
    result = solver._solve_root_node_multistart(
        ev,
        np.zeros(3),
        np.ones(3),
        None,
        {},
        "pounce",
        deadline=ev._rotated_cone_deadline,
        convex=True,
    )
    assert result.status == SolveStatus.TIME_LIMIT
    assert solve.call_count == 1


@requires_cone_platform
def test_callback_deadline_returns_a_finite_timeout_iterate(monkeypatch):
    import discopt.solvers.nlp_pounce as backend
    from discopt.solvers import SolveStatus

    m, *_ = model()
    ev = _make_evaluator(prepare(m))
    ev._rotated_cone_deadline = 2.0
    now = [1.0]
    monkeypatch.setattr(backend.time, "perf_counter", lambda: now[0])
    captured = []
    make = backend._make_pounce_callbacks

    def capture(evaluator):
        cb = make(evaluator)
        captured.append(cb)
        return cb

    def ignored_native_clock(*args, **kwargs):
        captured[0].objective(np.zeros(3))
        now[0] = 2.1
        captured[0].constraints(np.zeros(3))
        pytest.fail("expired derivative callback ran")

    monkeypatch.setattr(backend, "_make_pounce_callbacks", capture)
    monkeypatch.setattr(backend, "_run_solve", ignored_native_clock)
    result = backend.solve_nlp(ev, np.zeros(3), options={"max_wall_time": 1.0})
    assert result.status == SolveStatus.TIME_LIMIT
    assert np.isfinite(result.x).all()
    assert result.objective == 0.0


@requires_cone_platform
def test_intermediate_deadline_recovers_the_point_value(monkeypatch):
    import discopt.solvers.nlp_pounce as backend
    from discopt.solvers import SolveStatus

    m, *_ = model()
    ev = _make_evaluator(prepare(m))
    ev._rotated_cone_deadline = 2.0
    now = [1.0]
    monkeypatch.setattr(backend.time, "perf_counter", lambda: now[0])
    captured = []
    make = backend._make_pounce_callbacks

    def capture(evaluator):
        cb = make(evaluator)
        captured.append(cb)
        return cb

    def stopped(*args, **kwargs):
        now[0] = 2.1
        assert not captured[0].intermediate(iter_count=1)
        return np.zeros(3), {"status": 5, "obj_val": None}, None

    monkeypatch.setattr(backend, "_make_pounce_callbacks", capture)
    monkeypatch.setattr(backend, "_run_solve", stopped)
    result = backend.solve_nlp(ev, np.zeros(3))
    assert result.status == SolveStatus.TIME_LIMIT
    assert result.objective == 0.0


@requires_cone_platform
def test_cone_search_keeps_generic_primal_owners_out(monkeypatch):
    from discopt._relax import primal_heuristics as primal

    pump = Mock()
    dive = Mock()
    monkeypatch.setattr(primal, "feasibility_pump", pump)
    monkeypatch.setattr(primal, "fractional_diving", dive)
    m, x, t, z = model()
    m.subject_to(x <= z)
    m.subject_to(x == 0.5)
    r = m.solve(time_limit=2, max_nodes=1, batch_size=1)
    assert "rotated-cone" in r.algorithm_route
    pump.assert_not_called()
    dive.assert_not_called()


@requires_cone_platform
def test_bound_above_the_checked_incumbent_is_dropped_and_reported():
    from discopt.modeling.core import SolveResult

    m, *_ = model()
    n = prepare(m)
    source = n._rotated_cone_source
    point = np.zeros(sum(size for _, size in source.layout))
    source.remember(point, 0.0)
    # Within the ordinary gap allowance of the incumbent, but above it.
    crossed = SolveResult(status="optimal", objective=0.0, bound=5e-7, x=None)
    crossed._set_bound(5e-7, valid=True, source="bnb_tree")
    crossed.root_bound = -1.0
    crossed.root_gap = 1.0
    crossed = source.finalize(crossed, 1e-4, 1e-6)
    assert crossed.bound is None and not crossed.bound_valid and crossed.bound_source is None
    assert crossed.root_bound is None and crossed.root_gap is None
    assert crossed.status == "feasible" and crossed.termination == "source_bound_conflict"
    # A bound at the incumbent still closes.
    closed = source.finalize(SolveResult(status="optimal", objective=0.0, bound=0.0, x=None),
                             1e-4, 1e-6)
    assert closed.bound == 0.0 and closed.status == "optimal"


@requires_cone_platform
def test_a_known_point_below_the_bound_drops_it():
    from discopt.modeling.core import SolveResult

    m, *_ = model()
    n = prepare(m)
    source = n._rotated_cone_source
    point = np.zeros(sum(size for _, size in source.layout))
    source.remember(point, 0.0)
    result = SolveResult(status="optimal", objective=0.0, bound=0.0, x=None)
    result.root_bound = 0.0
    result.root_gap = 0.0
    # The model's last solve priced below the bound: t = -1 gives -1.
    known = [np.array([0.0, -1.0, 0.0])]
    result = source.finalize(result, 1e-4, 1e-6, model=m, known=known)
    assert result.bound is None and result.termination == "source_bound_conflict"
    assert result.root_bound is None and result.root_gap is None


@requires_cone_platform
def test_a_known_point_below_the_bound_drops_it_without_an_incumbent():
    from discopt.modeling.core import SolveResult

    m, *_ = model()
    source = prepare(m)._rotated_cone_source
    result = SolveResult(status="node_limit", bound=0.0, bound_valid=True, bound_source="bnb_tree")
    result.root_bound = 0.0
    result.root_gap = 1.0
    known = [np.array([0.0, -1.0, 0.0])]
    result = source.finalize(result, 1e-4, 1e-6, model=m, known=known)
    assert result.status == "node_limit" and result.x is None
    assert result.bound is None and not result.bound_valid and result.bound_source is None
    assert result.root_bound is None and result.root_gap is None
    assert result.gap is None and not result.gap_certified
    assert result.termination == "source_bound_conflict"


@requires_cone_platform
def test_a_held_incumbent_withdraws_the_root_bound_on_its_own():
    from discopt.modeling.core import SolveResult

    m, *_ = model()
    source = prepare(m)._rotated_cone_source
    source.remember(np.zeros(3), 0.0)
    result = SolveResult(status="optimal", bound=0.0, bound_valid=True)
    result.root_bound = 5e-7
    result.root_gap = 0.0

    result = source.finalize(result, 1e-4, 1e-6, model=m)

    assert result.bound == 0.0 and result.bound_valid and result.status == "optimal"
    assert result.root_bound is None and result.root_gap is None


@requires_cone_platform
def test_a_known_point_withdraws_the_root_bound_without_a_final_bound():
    from discopt.modeling.core import SolveResult

    m, *_ = model()
    source = prepare(m)._rotated_cone_source
    result = SolveResult(status="node_limit")
    result.root_bound = 0.0
    result.root_gap = 1.0

    result = source.finalize(result, 1e-4, 1e-6, model=m, known=[np.array([0.0, -1.0, 0.0])])

    assert result.bound is None and result.status == "node_limit"
    assert result.root_bound is None and result.root_gap is None


@requires_cone_platform
def test_cone_entry_checks_the_callers_initial_point(monkeypatch):
    import discopt.solver as solver
    from discopt.modeling.core import SolveResult

    m, *_ = model()
    search = Mock(return_value=SolveResult(status="node_limit", bound=0.0, bound_valid=True))
    monkeypatch.setattr(solver, "_solve_nlp_bb", search)

    result = solver.solve_model(m, initial_point=np.array([0.0, -1.0, 0.0]))

    assert search.call_args.args[0]._rotated_cone_source.best_x is None
    assert result.bound is None and result.termination == "source_bound_conflict"


@requires_cone_platform
@pytest.mark.parametrize("point", [np.zeros(3), np.array([1e6 + 1, (1e6 + 1)**2, 1])])
def test_a_known_feasible_point_vetoes_infeasibility(point):
    from discopt.modeling.core import SolveResult
    from discopt.validation.feasibility import verify_point

    m, *_ = model()
    source = prepare(m)._rotated_cone_source
    assert verify_point(m, point).ok
    result = SolveResult(status="infeasible")
    result.infeasibility_certificate = object()
    result.root_bound = 0.0
    result.root_gap = 0.0
    result = source.finalize(result, 1e-4, 1e-6, model=m, known=[point])
    assert result.status == "unknown" and result.x is None and not result.gap_certified
    assert result.infeasibility_certificate is None
    assert result.root_bound is None and result.root_gap is None
    assert result.termination == "source_infeasibility_conflict"


@requires_cone_platform
def test_an_unreadable_point_cannot_veto_infeasibility():
    from discopt.modeling.core import SolveResult

    m, *_ = model()
    source = prepare(m)._rotated_cone_source
    result = SolveResult(status="infeasible")
    result = source.finalize(result, 1e-4, 1e-6, model=m, known=[None, object(), np.zeros(2)])
    assert result.status == "infeasible" and result.gap_certified


@requires_cone_platform
def test_a_checked_incumbent_vetoes_infeasibility():
    from discopt.modeling.core import SolveResult

    m, *_ = model()
    source = prepare(m)._rotated_cone_source
    point = np.zeros(3)
    assert source.check(point, integer=True)
    source.remember(point, 0.0)
    result = source.finalize(SolveResult(status="infeasible"), 1e-4, 1e-6, model=m)
    assert result.status == "feasible" and result.x == {"x": 0.0, "t": 0.0, "z": 0.0}
    assert result.objective == 0.0 and not result.gap_certified
    assert result.termination == "source_infeasibility_conflict"


def _two_facility_model():
    m = dm.Model()
    x1 = m.continuous("x1", lb=0, ub=1)
    x2 = m.continuous("x2", lb=0, ub=1)
    t1 = m.continuous("t1", lb=0)
    t2 = m.continuous("t2", lb=0)
    z1 = m.binary("z1")
    z2 = m.binary("z2")
    m.subject_to(x1 * x1 - t1 * z1 <= 0)
    m.subject_to(x2 * x2 - t2 * z2 <= 0)
    m.subject_to(x1 - z1 <= 0)
    m.subject_to(x2 - z2 <= 0)
    m.subject_to(x1 + x2 - 1 == 0)
    m.minimize(t1 + t2 + 2 * z1 + 0.5 * z2)
    return m


def _point_with_flow_on_closed_facility(eps):
    return np.array([1 - eps, eps, (1 - eps) ** 2, eps, 1.0, eps])


def _exit_result(source, point, *, marked=False):
    values = {name: float(value) for (name, _), value in zip(source.layout, point)}
    result = SolveResult(status="feasible", objective=0.0, bound=2.0, x=values)
    if marked:
        result.solver_stats = {"nlpbb/integral_incumbent_unverified": 1.0}
    return result


@requires_cone_platform
def test_cone_guard_publishes_only_a_point_verify_point_accepts():
    m = _two_facility_model()
    source = prepare(m)._rotated_cone_source
    sliver = _point_with_flow_on_closed_facility(6e-6)
    clean = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    # Rounding z2 to zero violates the source link row x2 <= z2.
    assert source.check(sliver, integer=True)
    assert not verify_point(m, sliver).ok
    source.remember(sliver, float(source.evaluator.evaluate_objective(sliver)))

    mark = "nlpbb/integral_incumbent_unverified"
    result = source.finalize(_exit_result(source, clean), 1e-4, 1e-6, model=m)
    assert [result.x[v.name] for v in m._variables] == clean.tolist()
    assert result.objective == pytest.approx(3.0)
    assert mark not in result.solver_stats


@requires_cone_platform
@pytest.mark.parametrize("entry", ["dispatcher", "model", "batch"])
@pytest.mark.parametrize("repair", ["0", "1"])
def test_cone_dispatch_repairs_or_withdraws_a_refused_incumbent(monkeypatch, entry, repair):
    import discopt.solver as solver

    monkeypatch.setenv("DISCOPT_INCUMBENT_REPAIR", repair)
    m = _two_facility_model()
    sliver = _point_with_flow_on_closed_facility(6e-6)
    assert not verify_point(m, sliver).ok

    def stopped_tree(cone_model, time_limit, *args, **kwargs):
        source = cone_model._rotated_cone_source
        assert source.check(sliver, integer=True)
        result = _exit_result(source, sliver)
        result.wall_time = time_limit
        result.termination = "time_limit"
        result.root_bound = 2.0
        value = source.evaluator.evaluate_objective(sliver)
        result.root_gap = (value - result.root_bound) / value
        return result

    monkeypatch.setattr(solver, "_solve_nlp_bb", stopped_tree)
    if entry == "dispatcher":
        result = solver.solve_model(m, time_limit=20, threads=1)
    elif entry == "model":
        result = m.solve(time_limit=20, threads=1)
    else:
        result = dm.solve_batch([m], workers=1, time_limit=20, threads=1)[0]
    assert result.bound == result.root_bound == 2.0
    assert not result.gap_certified
    if repair == "1":
        assert result.status == "feasible"
        assert verify_point(m, [float(result.x[v.name]) for v in m._variables]).ok
        assert result.objective == pytest.approx(3.0)
        assert result.root_gap == pytest.approx(1.0 / 3.0, abs=1e-12)
    else:
        assert result.status == "time_limit"
        assert result.x is result.objective is result.gap is result.root_gap is None


@requires_cone_platform
def test_cone_guard_keeps_an_earlier_verified_point_when_exit_repair_fails():
    m = _two_facility_model()
    source = prepare(m)._rotated_cone_source
    sliver = _point_with_flow_on_closed_facility(6e-6)
    earlier = np.array([0.5, 0.5, 0.25, 0.25, 1.0, 1.0])
    for point in (earlier, sliver):
        assert source.check(point, integer=True)
        source.remember(point, float(source.evaluator.evaluate_objective(point)))

    exit_result = _exit_result(source, sliver, marked=True)
    exit_result.root_bound = 2.0
    exit_result.root_gap = (source.best_objective - 2.0) / source.best_objective
    exit_result.bound_duals_lower = {"x1": 0.0}
    exit_result.bound_duals_upper = {"x1": 0.0}
    result = source.finalize(exit_result, 1e-4, 1e-6, model=m)
    assert [result.x[v.name] for v in m._variables] == earlier.tolist()
    assert result.objective == pytest.approx(3.0)
    assert verify_point(m, earlier).ok
    assert "nlpbb/integral_incumbent_unverified" not in result.solver_stats
    assert result.root_bound == 2.0
    assert result.root_gap == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert result.bound_duals_lower is result.bound_duals_upper is None


@requires_cone_platform
@pytest.mark.parametrize("crossed", ["root", "final"])
def test_cone_guard_checks_both_bounds_against_the_cheaper_rounded_point(crossed):
    m = _two_facility_model()
    source = prepare(m)._rotated_cone_source
    point = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 6e-6])
    assert source.check(point, integer=True)
    value = source.evaluator.evaluate_objective(point)
    result = _exit_result(source, point)
    between = 0.5 * (3.0 + value)
    result.root_bound = between if crossed == "root" else 2.0
    if crossed == "final":
        result._set_bound(between, valid=True)

    result = source.finalize(result, 1e-4, 1e-6, model=m)
    assert result.objective == 3.0 < between < source.best_objective
    assert result.root_bound is result.root_gap is None
    if crossed == "final":
        assert result.bound is None
        assert result.termination == "source_bound_conflict"
    else:
        assert result.bound == 2.0


@requires_cone_platform
def test_cone_guard_publishes_a_point_rejected_only_by_the_search_rows():
    from discopt.solver import _nonlinear_point_excess

    m = _two_facility_model()
    search_model = prepare(m)
    source = search_model._rotated_cone_source
    point = _point_with_flow_on_closed_facility(9e-7)
    rounded = point.copy()
    rounded[5] = 0.0
    evaluator = _make_evaluator(search_model)
    cl, cu = _infer_constraint_bounds(search_model, evaluator)
    assert _nonlinear_point_excess(evaluator, rounded, cl, cu)[0] > 1e-6
    assert verify_point(m, rounded).ok

    result = source.finalize(_exit_result(source, point, marked=True), 1e-4, 1e-6, model=m)
    assert [result.x[v.name] for v in m._variables] == rounded.tolist()
    assert result.objective == pytest.approx(source.evaluator.evaluate_objective(rounded), abs=1e-10)
    assert "nlpbb/integral_incumbent_unverified" not in result.solver_stats


@requires_cone_platform
def test_cone_exit_refine_stays_in_the_search_box(monkeypatch):
    import discopt.solver as solver

    seen = []
    original = solver._solve_node_nlp_kkt

    def spy(evaluator, x0, lb, ub, *args, **kwargs):
        if getattr(evaluator, "_rotated_cone_source", None) is not None:
            search_lb, search_ub = evaluator.variable_bounds
            seen.append((lb.copy(), ub.copy(), np.asarray(search_lb), np.asarray(search_ub)))
        return original(evaluator, x0, lb, ub, *args, **kwargs)

    monkeypatch.setattr(solver, "_solve_node_nlp_kkt", spy)
    m = _two_facility_model()
    result = m.solve(time_limit=30, threads=1)
    assert result.objective == pytest.approx(1.5, abs=1e-5)
    assert seen, "the exit refine did not run on the cone route"
    for lb, ub, search_lb, search_ub in seen:
        assert np.all(lb >= search_lb) and np.all(ub <= search_ub)


@requires_cone_platform
def test_cone_exit_keeps_multipliers_until_public_repair_moves_the_point(caplog, monkeypatch):
    customers, facilities = range(15), range(5)
    rng = np.random.default_rng(1)
    cost = rng.uniform(1.0, 20.0, size=(len(customers), len(facilities)))
    fixed = rng.uniform(2.0, 12.0, size=len(facilities))
    m = dm.Model()
    x = [[m.continuous(f"x_{i}_{j}", lb=0, ub=1) for j in facilities] for i in customers]
    t = [[m.continuous(f"t_{i}_{j}", lb=0) for j in facilities] for i in customers]
    z = [m.binary(f"z_{j}") for j in facilities]
    for i in customers:
        for j in facilities:
            m.subject_to(x[i][j] * x[i][j] - t[i][j] * z[j] <= 0)
    for i in customers:
        for j in facilities:
            m.subject_to(x[i][j] - z[j] <= 0)
    for i in customers:
        m.subject_to(sum(x[i]) - 1 == 0)
    m.minimize(
        sum(float(cost[i, j]) * t[i][j] for i in customers for j in facilities)
        + sum(float(fixed[j]) * z[j] for j in facilities)
    )

    monkeypatch.setenv("DISCOPT_INCUMBENT_REPAIR", "0")
    with caplog.at_level(logging.WARNING, logger="discopt.solver"):
        result = m.solve(time_limit=30, threads=1)
    assert result.status in ("feasible", "optimal")
    assert result.bound_duals_lower is not None
    assert all("Duals withheld" not in record.getMessage() for record in caplog.records)
    monkeypatch.setenv("DISCOPT_INCUMBENT_REPAIR", "1")
    repaired = m.solve(time_limit=30, threads=1)
    assert repaired.solver_stats.get("certificate/incumbent_repaired")
    assert repaired.bound_duals_lower is repaired.bound_duals_upper is None


@requires_cone_platform
@pytest.mark.parametrize("entry", ["dispatcher", "model"])
def test_cone_exit_checks_bound_duals_against_bounds_wider_than_the_paid_caps(entry):
    from discopt.solver import _DECLARED_DUAL_CS_TOL, solve_model

    m = _two_facility_model()
    for flow in m._variables[:2]:
        flow.ub = 10.0
    result = (
        solve_model(m, time_limit=30, threads=1)
        if entry == "dispatcher"
        else m.solve(time_limit=30, threads=1)
    )
    assert result.x and result.objective == pytest.approx(1.5, abs=1e-6)
    assert verify_point(m, [float(result.x[v.name]) for v in m._variables]).ok
    for side, duals in (("lb", result.bound_duals_lower), ("ub", result.bound_duals_upper)):
        if duals is None:
            continue
        for v in m._variables[:4]:
            price = float(duals[v.name])
            bound = float(getattr(v, side))
            if np.isfinite(bound):
                assert abs(price * (float(result.x[v.name]) - bound)) <= _DECLARED_DUAL_CS_TOL
            else:
                assert price == 0.0
    if entry == "model":
        assert result.solver_stats.get("certificate/incumbent_repaired")
        root_gap = (result.objective - result.root_bound) / abs(result.objective)
        assert result.root_gap == pytest.approx(root_gap, abs=1e-12, rel=0.0)
