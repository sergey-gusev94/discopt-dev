"""Continuous NLP attempts share the solve clock through native dispatch."""

import sys
from types import SimpleNamespace

import discopt.modeling as dm
import discopt.solver as solver
import numpy as np
import pytest
from discopt import _block_eval, _timing
from discopt.solvers import (
    NLPResult,
    PounceOptionError,
    SolveStatus,
    _pounce_report,
    nlp_ipopt,
    nlp_pounce,
)


@pytest.fixture
def clock(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(solver.time, "perf_counter", lambda: now[0])
    return now


def _model():
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=2)
    model.minimize(x**4)
    return model


def _assert_unstarted(result, elapsed):
    assert result.status == "time_limit"
    assert result.x is result.objective is result.last_iterate is None
    assert result.bound is result.gap is result.root_bound is result.root_gap is None
    assert not result.bound_valid and not result.gap_certified
    assert result.solve_report is result.kkt is None
    assert result.node_count == 0
    assert result.wall_time == result.root_time == elapsed
    assert result.jax_time + result.python_time == elapsed


def test_expired_pounce_route_skips_the_evaluator(clock, monkeypatch):
    def late(model):
        pytest.fail("built the NLP evaluator on entry with no budget")

    monkeypatch.setattr(solver, "_make_evaluator", late)
    clock[0] = 11.0
    result = solver._solve_pounce_route(
        _model(),
        time_limit=1.0,
        t_start=10.0,
        options=None,
        initial_point=None,
        warm_start=None,
        lazy_constraints=None,
        incumbent_callback=None,
        nlp_solver="pounce",
        ignored=[],
    )
    _assert_unstarted(result, 1.0)
    assert result.jax_time == 0.0 and result.algorithm_route == solver.POUNCE_ROUTE_NLP


def test_evaluator_spends_budget_before_tightening(clock, monkeypatch):
    build = solver._make_evaluator

    def slow(model):
        evaluator = build(model)
        clock[0] = 11.0
        return evaluator

    def late(*args):
        pytest.fail("started nonlinear tightening after evaluator construction spent the budget")

    monkeypatch.setattr(solver, "_make_evaluator", slow)
    monkeypatch.setattr(solver, "_apply_nonlinear_tightening_with_status", late)
    monkeypatch.setattr(solver, "_polar_current_deadline", lambda: 11.0)
    result = solver._solve_continuous(_model(), 2.0, None, 10.0, "ipopt")
    _assert_unstarted(result, 1.0)
    assert result.jax_time == 1.0


@pytest.mark.parametrize("backend", ["pounce", "ipopt"])
def test_spent_during_tightening_skips_the_backend(clock, monkeypatch, backend):
    def tighten(model, lb, ub):
        clock[0] = 11.03125
        return lb, ub, False

    def late(*args, **kwargs):
        pytest.fail("prepared a start or dispatched after tightening spent the budget")

    monkeypatch.setattr(solver, "_apply_nonlinear_tightening_with_status", tighten)
    monkeypatch.setattr("discopt.warm_start.prepare_warm_start", late)
    monkeypatch.setattr(nlp_pounce, "solve_nlp", late)
    monkeypatch.setattr(nlp_ipopt, "solve_nlp", late)
    raw = []
    result = solver._solve_continuous(
        _model(), 1.0, None, 10.0, backend, initial_point=np.array([1.0]), raw_status_out=raw
    )
    _assert_unstarted(result, 1.03125)
    assert raw == []


@pytest.mark.parametrize(
    "backend,version,limit_key",
    [
        ("pounce", None, "max_wall_time"),
        ("ipopt", (3, 14), "max_wall_time"),
        ("ipopt", (3, 13), "max_cpu_time"),
    ],
)
@pytest.mark.parametrize("left,wall_cap", [(0.0, 2.0), (0.03125, 2.0), (0.125, 0.0625)])
def test_native_launch_uses_the_remainder(
    clock, monkeypatch, backend, version, limit_key, left, wall_cap
):
    calls = []

    def wrap(model, evaluator):
        clock[0] += 0.5
        return evaluator

    class Problem:
        def __init__(self, **kwargs):
            self.opts = {}
            clock[0] += 0.25

        def add_option(self, key, value):
            if key == "print_level" and backend == "ipopt":
                clock[0] = 11.0 - left
            self.opts[key] = value

        def solve(self, start, **kwargs):
            calls.append(self.opts)
            clock[0] = 11.25
            return start, {"status": -5, "obj_val": 1.0}

    def report_setup(problem, start, **kwargs):
        clock[0] = 11.0 - left
        x, info = problem.solve(start, **kwargs)
        return x, info, {"statistics": {"iteration_count": 2}}

    monkeypatch.setattr(_block_eval, "maybe_wrap_evaluator", wrap)
    monkeypatch.setattr(_pounce_report, "solve_with_report", report_setup)
    if backend == "pounce":
        monkeypatch.setattr(pytest.importorskip("pounce"), "Problem", Problem)
    else:
        module = SimpleNamespace(Problem=Problem, IPOPT_VERSION=version)
        monkeypatch.setitem(sys.modules, "cyipopt", module)
    options = {"max_iter": 17, "max_wall_time": wall_cap}
    if limit_key == "max_cpu_time":
        options["max_cpu_time"] = 1.0
    original = dict(options)
    before = _timing.snapshot()
    result = solver._solve_continuous(
        _model(), 1.0, options, 10.0, backend, tighten_bounds=False
    )
    assert options == original
    if not left:
        assert not calls
        _assert_unstarted(result, 1.0)
        assert _timing.since(before)["pounce"] == 0.0
        return

    (sent,) = calls
    assert sent[limit_key] == min(left, wall_cap)
    assert sent["max_iter"] == 17
    # A solve launched in time may finish late with a usable point.
    assert result.status == "time_limit" and result.wall_time == 1.25
    assert result.objective == 1.0 and result.x["x"] == 1.0
    assert not result.gap_certified and result.bound is None
    if backend == "pounce":
        assert result.solve_report["statistics"]["iteration_count"] == 2
        assert _timing.since(before)["pounce"] == 0.25 + left


@pytest.mark.parametrize("expired", [False, True])
def test_pounce_refusal_keeps_the_error_without_a_retry(clock, monkeypatch, expired):
    # Two equalities outnumber the one free column. The midpoint satisfies
    # both, so screening the start would let it through as an incumbent.
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=2)
    model.minimize(x**4)
    model.subject_to(x == 1.0)
    model.subject_to(2.0 * x == 2.0)

    def unexpected(*args, **kwargs):
        pytest.fail("checked retry eligibility after expiry or screened the refused start")

    def refused(problem, start, **kwargs):
        if expired:
            clock[0] = 11.0
            monkeypatch.setattr(nlp_pounce, "_constant_row_retry", unexpected)
        return start, {"status": -10, "obj_val": 1.0}, {"statistics": {"iteration_count": 0}}

    problem = SimpleNamespace(add_option=lambda *args: None)
    monkeypatch.setattr(pytest.importorskip("pounce"), "Problem", lambda **kw: problem)
    monkeypatch.setattr(_pounce_report, "solve_with_report", refused)
    monkeypatch.setattr("discopt._relax.primal_heuristics.passes_false_primal_screen", unexpected)
    result = model.solve(solver="pounce", time_limit=1.0)
    assert result.status == "error" and "code -10 (Not_Enough_Degrees_Of_Freedom)" in result.error
    assert result.algorithm_route == solver.POUNCE_ROUTE_NLP
    assert result.wall_time == (1.0 if expired else 0.0)
    assert result.x is result.objective is result.bound is result.last_iterate is None
    assert result.solve_report["statistics"]["iteration_count"] == 0


def test_pounce_eligible_retry_expires_before_dispatch(clock, monkeypatch):
    model = dm.Model()
    x = model.continuous("x", lb=1, ub=1)
    y = model.continuous("y", lb=0, ub=2)
    model.minimize(y**4)
    model.subject_to(x == 1.0)
    model.subject_to(x + y == 2.0)

    def refused(problem, start, **kwargs):
        assert clock[0] < 11.0
        return start, {"status": -10}, {"statistics": {"iteration_count": 0}}

    reduce_rows = nlp_pounce._constant_row_retry

    def slow(*args):
        retry = reduce_rows(*args)
        assert retry is not None
        clock[0] = 11.0
        return retry

    problem = SimpleNamespace(add_option=lambda *args: None)
    monkeypatch.setattr(pytest.importorskip("pounce"), "Problem", lambda **kw: problem)
    monkeypatch.setattr(_pounce_report, "solve_with_report", refused)
    monkeypatch.setattr(nlp_pounce, "_constant_row_retry", slow)
    raw = []
    result = solver._solve_continuous(
        model, 1.0, None, 10.0, "pounce", tighten_bounds=False, raw_status_out=raw
    )
    assert raw == [-10] and result.status == "time_limit" and result.error is None
    assert result.wall_time == 1.0
    assert result.x is result.objective is result.bound is result.last_iterate is None
    assert result.solve_report["statistics"]["iteration_count"] == 0


@pytest.mark.parametrize(
    "after_rejection,cpu_cap,expected",
    [(10.875, 1.0, 0.125), (10.25, 0.125, 0.125), (10.25, None, 0.5), (11.0, None, None)],
)
def test_unknown_ipopt_version_falls_back_to_fresh_cpu_limit(
    clock, monkeypatch, after_rejection, cpu_cap, expected
):
    calls = []

    class Problem:
        def __init__(self, **kwargs):
            self.cpu = None

        def add_option(self, key, value):
            if key == "max_wall_time":
                assert value == 0.5
                clock[0] = after_rejection
                raise TypeError("unknown option")
            if key == "max_cpu_time":
                self.cpu = value

        def solve(self, start):
            calls.append(self.cpu)
            return start, {"status": -4, "obj_val": 1.0}

    monkeypatch.setitem(sys.modules, "cyipopt", SimpleNamespace(Problem=Problem))
    options = {"max_wall_time": 0.5}
    if cpu_cap is not None:
        options["max_cpu_time"] = cpu_cap
    result = solver._solve_continuous(_model(), 1.0, options, 10.0, "ipopt", tighten_bounds=False)
    if expected is None:
        assert not calls
        _assert_unstarted(result, 1.0)
    else:
        assert calls == [expected]


def test_ipopt_never_launches_without_an_accepted_limit(clock, monkeypatch):
    def reject(key, value):
        if key in ("max_wall_time", "max_cpu_time"):
            raise TypeError("unknown option")

    problem = SimpleNamespace(add_option=reject, solve=lambda start: pytest.fail("uncapped"))
    monkeypatch.setitem(sys.modules, "cyipopt", SimpleNamespace(Problem=lambda **kw: problem))
    with pytest.raises(ValueError, match="max_cpu_time"):
        solver._solve_continuous(_model(), 1.0, None, 10.0, "ipopt", tighten_bounds=False)


@pytest.mark.parametrize("backend", ["ipopt", "pounce"])
def test_unlimited_solve_needs_no_native_time_option(clock, monkeypatch, backend):
    def add_option(key, value):
        assert key not in ("max_wall_time", "max_cpu_time")

    problem = SimpleNamespace(
        add_option=add_option, solve=lambda x, **kw: (x, {"status": -1, "obj_val": 1.0})
    )
    if backend == "pounce":
        monkeypatch.setattr(pytest.importorskip("pounce"), "Problem", lambda **kw: problem)
    else:
        monkeypatch.setitem(sys.modules, "cyipopt", SimpleNamespace(Problem=lambda **kw: problem))
    result = solver._solve_continuous(_model(), np.inf, None, 10.0, backend, tighten_bounds=False)
    assert result.status == "iteration_limit" and result.x["x"] == 1.0


def test_uncapped_pounce_omits_wall_time_from_option_errors(clock, monkeypatch):
    def probe(key, value):
        assert key != "max_wall_time"
        return key == "max_iter", ""

    problem = SimpleNamespace(
        add_option=lambda *args: None, solve=lambda x, **kw: (x, {"status": -12})
    )
    monkeypatch.setattr(pytest.importorskip("pounce"), "Problem", lambda **kw: problem)
    monkeypatch.setattr(nlp_pounce, "_probe_one_option", probe)
    with pytest.raises(PounceOptionError, match="max_iter") as exc:
        solver._solve_continuous(
            _model(), np.inf, {"max_iter": -1}, 10.0, "pounce", tighten_bounds=False
        )
    assert "max_wall_time" not in str(exc.value)


@pytest.mark.parametrize("key", ["max_wall_time", "max_cpu_time"])
@pytest.mark.parametrize("value", [True, "1", None, np.nan, np.inf, 0.0, -1.0])
def test_invalid_time_cap_is_an_option_error(clock, monkeypatch, key, value):
    def unexpected(*args, **kwargs):
        pytest.fail("dispatched with an invalid time cap")

    monkeypatch.setattr(nlp_pounce, "solve_nlp", unexpected)
    monkeypatch.setattr(nlp_ipopt, "solve_nlp", unexpected)
    for backend, error in [("ipopt", ValueError), ("pounce", PounceOptionError)]:
        with pytest.raises(error, match=key):
            solver._solve_continuous(
                _model(), 1.0, {key: value}, 10.0, backend, tighten_bounds=False
            )


def test_spent_nonsmooth_solve_keeps_the_tightening_proof(clock, monkeypatch):
    model = dm.Model()
    x = model.continuous("x", lb=-2, ub=2)
    y = model.continuous("y", lb=-2, ub=2)
    model.minimize(abs(x - y))
    model.subject_to(x**2 + y**2 <= 1.0)
    model.subject_to(x + y >= 1.42)  # Above the maximum of sqrt(2) on the disc.

    def tighten(model, lb, ub):
        clock[0] = 11.0
        return lb, ub, True

    monkeypatch.setattr(solver, "_apply_nonlinear_tightening_with_status", tighten)
    result = solver.solve_model(model, time_limit=1.0, nlp_solver="pounce")
    assert result.convex_fast_path and result.status == "infeasible"
    assert result.termination == "presolve" and result.gap_certified
    assert result.x is result.objective is None


@pytest.mark.parametrize("checkpoints", ["0", "1"])
@pytest.mark.parametrize("route", ["convex", "classification", "pounce", "local"])
def test_spent_nlp_error_with_and_without_a_spatial_retry(
    clock, monkeypatch, caplog, route, checkpoints
):
    monkeypatch.setenv("DISCOPT_PRESOLVE_DEADLINE", checkpoints)
    model = dm.Model()
    x = model.continuous("x", lb=-5, ub=5)
    # An external function makes the default route local only, with no retry.
    exp = dm.external(np.exp, jac=np.exp, hess=np.exp) if route == "local" else dm.exp
    model.minimize(exp(x) - x)
    model.subject_to(x**2 <= 1.0)

    def classify(model):
        clock[0] = 11.0
        return False

    def late(*args, **kwargs):
        pytest.fail("started spatial search after the retry budget expired")

    def failed(*args, **kwargs):
        if route == "classification":
            monkeypatch.setattr(solver, "_model_contains_nonsmooth_node", classify)
        else:
            clock[0] = 11.0
        monkeypatch.setattr("discopt.solvers._root_presolve.tighten_root_bounds_with_fbbt", late)
        return NLPResult(
            status=SolveStatus.ERROR,
            raw_status=-2,
            x=np.array([2.0]),
            objective=np.exp(2.0) - 2.0,
            kkt={"primal_infeasibility_unscaled": 3.0},
            solve_report={"statistics": {"iteration_count": 3}},
        )

    monkeypatch.setattr(nlp_pounce, "solve_nlp", failed)
    selector = "pounce" if route == "pounce" else None
    result = solver.solve_model(model, time_limit=1.0, solver=selector, nlp_solver="pounce")
    assert result.x is result.objective is result.bound is None
    assert result.last_iterate["x"] == 2.0 and result.last_iterate_violation == 3.0
    assert result.solve_report["statistics"]["iteration_count"] == 3
    assert result.kkt["primal_infeasibility_unscaled"] == 3.0
    if route in ("convex", "classification"):
        assert result.status == "time_limit" and result.error is None
        assert result.wall_time == 1.0 and result.node_count == 0
        assert not result.gap_certified and not result.bound_valid
        assert "Restoration_Failed" in caplog.text
    else:
        assert result.status == "error" and "Restoration_Failed" in result.error


@pytest.mark.parametrize("point", [0.0, 2.0])
def test_spent_convex_retry_keeps_the_screened_result(clock, monkeypatch, point):
    model = dm.Model()
    x = model.continuous("x", lb=-5, ub=5)
    model.minimize(dm.exp(x) - x)
    model.subject_to(x**2 <= 1.0)

    def late(*args):
        pytest.fail("considered a spatial retry after the deadline")

    def limited(*args, **kwargs):
        clock[0] = 11.0
        monkeypatch.setattr(solver, "_model_contains_nonsmooth_node", late)
        return NLPResult(
            status=SolveStatus.ITERATION_LIMIT, x=np.array([point]), objective=np.exp(point) - point
        )

    monkeypatch.setattr(nlp_pounce, "solve_nlp", limited)
    result = solver.solve_model(model, time_limit=1.0, nlp_solver="pounce")
    assert result.convex_fast_path and result.status == "iteration_limit"
    assert not result.gap_certified and result.bound is None
    if point == 0.0:
        assert result.objective == 1.0 and result.x["x"] == 0.0
    else:
        assert result.x is result.objective is None
        assert result.last_iterate["x"] == point and result.last_iterate_violation == 3.0


@pytest.mark.parametrize("improved", [False, True])
def test_declared_box_refit_obeys_outer_deadline(clock, monkeypatch, improved):
    from discopt import _dual_recovery

    def solved(*args, **kwargs):
        clock[0] = 10.5
        # The upper multiplier is inadmissible at zero, whether zero came
        # from the backend or from the certificate's better feasible point.
        x = 2.0 if improved else 0.0
        return NLPResult(
            status=SolveStatus.OPTIMAL,
            x=np.array([x]),
            objective=x**4,
            bound_multipliers_upper=np.array([1.0]),
        )

    def late(*args, **kwargs):
        pytest.fail("started a dual refit past the outer deadline")

    monkeypatch.setattr(solver, "_polar_current_deadline", lambda: 10.5)
    monkeypatch.setattr(nlp_pounce, "solve_nlp", solved)
    monkeypatch.setattr(_dual_recovery, "lsq_linear", late)
    if improved:
        cert = solver._ConvexNLPCertificate(0.0, 0.0, 0.0, np.array([0.0]), 0.0)
        monkeypatch.setattr(solver, "_convex_nlp_certificate", lambda *a, **kw: cert)
    result = solver._solve_continuous(
        _model(), 1.0, None, 10.0, "pounce", tighten_bounds=False, certify_convex=improved
    )
    assert result.x["x"] == 0.0 and result.bound_duals_upper is None


def test_outer_deadline_spent_in_tightening_skips_block_setup(clock, monkeypatch):
    def tighten(model, lb, ub):
        clock[0] = 10.5
        return lb, ub, False

    def late(*args):
        pytest.fail("started block setup after the outer deadline")

    monkeypatch.setattr(solver, "_polar_current_deadline", lambda: 10.5)
    monkeypatch.setattr(solver, "_apply_nonlinear_tightening_with_status", tighten)
    monkeypatch.setattr(_block_eval, "maybe_wrap_evaluator", late)
    result = solver._solve_continuous(_model(), 1.0, None, 10.0, "pounce")
    _assert_unstarted(result, 0.5)


@pytest.mark.parametrize(
    "scaled_at,report_at,expected",
    [
        (None, None, None),  # the first solve exhausted the deadline
        (11.0, None, None),  # scaling spent the budget before backend setup
        (10.5, 11.0, None),  # report setup spent it before native dispatch
        (10.5, 10.875, 0.125),  # the remaining budget binds
        (10.5, 10.625, 0.25),  # the caller's cap binds
    ],
)
def test_midpath_continuation_shares_the_deadline(
    clock, monkeypatch, scaled_at, report_at, expected
):
    from discopt.solvers.oa import _RowEquilibratedEvaluator

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=2)
    model.minimize(x**4)
    model.subject_to(1e-6 * x**2 <= 2e-6)
    calls = []

    def scale(evaluator, x0, options):
        if not calls:
            return None
        assert scaled_at is not None
        clock[0] = scaled_at
        return _RowEquilibratedEvaluator(evaluator, np.array([1e6]))

    class Problem:
        def __init__(self, **kwargs):
            assert clock[0] < 11.0
            self.opts = {}

        def add_option(self, key, value):
            self.opts[key] = value

        def solve(self, start, **kwargs):
            calls.append(self.opts["max_wall_time"])
            if len(calls) == 1:
                clock[0] = 11.0 if scaled_at is None else 10.25
                return start, {
                    "status": 0,
                    "obj_val": 1.0,
                    "mult_g": np.array([1.0]),
                    "mu": 1e-4,
                    "final_unscaled_compl": 1e-4,
                }
            clock[0] += 0.0625
            return np.array([0.0]), {"status": 0, "obj_val": 0.0}

    def report_setup(problem, start, **kwargs):
        if calls:
            assert report_at is not None
            clock[0] = report_at
        point, info = problem.solve(start, **kwargs)
        return point, info, {"statistics": {"iteration_count": len(calls)}}

    monkeypatch.setattr(solver, "_pounce_row_equilibration", scale)
    monkeypatch.setattr(pytest.importorskip("pounce"), "Problem", Problem)
    monkeypatch.setattr(_pounce_report, "solve_with_report", report_setup)
    monkeypatch.setattr(solver, "_polar_current_deadline", lambda: 11.0)
    before = _timing.snapshot()
    result = solver._solve_pounce_route(
        model,
        time_limit=2.0,
        t_start=10.0,
        options={"max_wall_time": 0.25},
        initial_point=None,
        warm_start=None,
        lazy_constraints=None,
        incumbent_callback=None,
        nlp_solver="pounce",
        ignored=[],
    )
    assert result.wall_time == result.root_time == clock[0] - 10.0
    assert result.python_time + result.jax_time == result.wall_time
    assert result.bound is None and not result.gap_certified
    stats = result.solve_report["statistics"]
    if expected is None:
        assert calls == [0.25]
        assert result.status == "local_limit"
        assert result.x["x"] == 1.0 and result.objective == 1.0
        assert result.kkt["barrier_parameter"] == 1e-4
        assert stats["iteration_count"] == 1 and "attempts" not in stats
        assert _timing.since(before)["pounce"] == pytest.approx(1.0 if scaled_at is None else 0.25)
    else:
        assert calls == [0.25, expected]
        assert result.status == "local_optimal" and result.objective == 0.0
        assert stats["iteration_count"] == 2 and stats["total_iteration_count"] == 3
        assert _timing.since(before)["pounce"] == pytest.approx(0.3125)
