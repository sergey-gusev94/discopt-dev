"""Rotated-cone routing and source checks, including the norm's apex."""

from unittest.mock import Mock

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.rotated_cone import prepare
from discopt.solver import _check_constraint_feasibility, _infer_constraint_bounds, _make_evaluator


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
    lo, hi, infeasible, _ = tighten_root_bounds_with_fbbt(n, lo, hi, offsets, sizes)
    assert not infeasible
    assert np.all(lo <= accepted) and np.all(accepted <= hi)

    oracle = n._rotated_cone_bound_evaluator
    # At the proposed open-state tangent, both the demand and cone rows
    # would exclude this point with only the absolute band.
    anchor = np.array([flow, flow**2, 1.0])
    oracle.evaluate_constraints(anchor)
    assert np.all(oracle.evaluate_constraints(accepted) <= 0)
    assert oracle.evaluate_objective(accepted) <= verdict.objective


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


def test_length_one_vectors_refuse_without_changing_layout():
    m = dm.Model()
    x = m.continuous("x", shape=(1,), lb=0, ub=1e6)
    t = m.continuous("t", lb=0)
    z = m.binary("z")
    m.subject_to(x * x <= t * z)
    m.minimize(t + z)
    assert prepare(m) is m
    assert x.shape == (1,)


def test_markers_are_opt_in_and_do_not_pollute_default_cli_output(monkeypatch, capsys):
    monkeypatch.delenv("DISCOPT_FEATURE_MARKERS", raising=False)
    m, *_ = model()
    assert prepare(m) is not m
    assert capsys.readouterr().out == ""
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    assert prepare(m) is not m
    assert "[feature] name=allocationprojection applicable=1 acted=1" in capsys.readouterr().out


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
    crossed = source.finalize(crossed, 1e-4, 1e-6)
    assert crossed.bound is None and not crossed.bound_valid and crossed.bound_source is None
    assert crossed.status == "feasible" and crossed.termination == "source_bound_conflict"
    # A bound at the incumbent still closes.
    closed = source.finalize(SolveResult(status="optimal", objective=0.0, bound=0.0, x=None),
                             1e-4, 1e-6)
    assert closed.bound == 0.0 and closed.status == "optimal"


def test_a_known_point_below_the_bound_drops_it():
    from discopt.modeling.core import SolveResult

    m, *_ = model()
    n = prepare(m)
    source = n._rotated_cone_source
    point = np.zeros(sum(size for _, size in source.layout))
    source.remember(point, 0.0)
    result = SolveResult(status="optimal", objective=0.0, bound=0.0, x=None)
    # The model's last solve priced below the bound: t = -1 gives -1.
    known = [np.array([0.0, -1.0, 0.0])]
    result = source.finalize(result, 1e-4, 1e-6, model=m, known=known)
    assert result.bound is None and result.termination == "source_bound_conflict"
