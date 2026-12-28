"""The first continuous NLP shares the solve clock through native dispatch."""

import sys
from types import SimpleNamespace

import discopt.modeling as dm
import discopt.solver as solver
import numpy as np
import pytest
from discopt import _block_eval, _timing
from discopt.solvers import _pounce_report, nlp_ipopt, nlp_pounce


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


@pytest.mark.parametrize("backend", ["pounce", "ipopt"])
def test_spent_during_tightening_skips_the_backend(clock, monkeypatch, backend):
    def tighten(model, lb, ub):
        clock[0] = 11.03125
        return lb, ub, False

    def late(*args, **kwargs):
        pytest.fail("started an NLP after tightening spent the budget")

    monkeypatch.setattr(solver, "_apply_nonlinear_tightening_with_status", tighten)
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
@pytest.mark.parametrize("left", [0.0, 0.03125])
def test_native_launch_uses_the_remainder(clock, monkeypatch, backend, version, limit_key, left):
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
    options = {"max_iter": 17, "max_wall_time": 2.0}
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
    assert sent[limit_key] == left
    assert sent["max_iter"] == 17
    # A solve launched in time may finish late with a usable point.
    assert result.status == "time_limit" and result.wall_time == 1.25
    assert result.objective == 1.0 and result.x["x"] == 1.0
    assert not result.gap_certified and result.bound is None
    if backend == "pounce":
        assert result.solve_report["statistics"]["iteration_count"] == 2
        assert _timing.since(before)["pounce"] == 0.25 + left


def test_pounce_refusal_keeps_its_report_when_the_retry_expires(clock, monkeypatch):
    def refused(problem, start, **kwargs):
        clock[0] = 11.0
        return start, {"status": -10}, {"statistics": {"iteration_count": 0}}

    def late(*args):
        pytest.fail("prepared a reduced-row retry after expiry")

    problem = SimpleNamespace(add_option=lambda *args: None)
    monkeypatch.setattr(pytest.importorskip("pounce"), "Problem", lambda **kw: problem)
    monkeypatch.setattr(_pounce_report, "solve_with_report", refused)
    monkeypatch.setattr(nlp_pounce, "_constant_row_retry", late)
    raw = []
    result = solver._solve_continuous(
        _model(), 1.0, None, 10.0, "pounce", tighten_bounds=False, raw_status_out=raw
    )
    assert raw == [-10] and result.status == "time_limit"
    assert result.wall_time == 1.0
    assert result.x is result.objective is result.bound is None
    assert result.solve_report["statistics"]["iteration_count"] == 0
