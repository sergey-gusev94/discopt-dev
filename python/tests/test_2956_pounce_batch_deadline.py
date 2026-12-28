"""The Python spatial and NLP-BB POUNCE waves share the solve deadline (#2956)."""

from types import SimpleNamespace

import discopt.solver as solver
import numpy as np
import pounce
import pytest
from discopt.solvers import NLPResult, SolveStatus, nlp_pounce


@pytest.fixture
def clock(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(solver.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(solver, "_os_threads_available", lambda: True)
    monkeypatch.setattr(solver, "_native_nlp_enabled", lambda _: False)
    monkeypatch.setattr(solver, "_qp_batch_pool_width", lambda: 2)
    monkeypatch.setattr(pounce, "Problem", lambda **kw: object())
    return now


def _batch(options, constraint_bounds=()):
    evaluator = SimpleNamespace(n_variables=1, n_constraints=0, timing_bucket="tape")
    excluded = np.zeros(2, dtype=bool)
    result = solver._solve_batch_pounce(
        evaluator,
        [[0.0], [2.0]],
        [[1.0], [3.0]],
        [7, 9],
        1,
        constraint_bounds,
        options,
        batch_psols=[[0.25], [2.75]],
        convex=True,
        excl_out=excluded,
    )
    assert not excluded.any()
    assert not result[3].any()
    return result


def _unstarted(result):
    ids, bounds, points, _, _ = result
    assert ids.tolist() == [7, 9]
    assert np.all(bounds == solver._INFEASIBILITY_SENTINEL)
    assert points.tolist() == [[0.25], [2.75]]


def test_preparation_can_consume_the_solve_budget(clock, monkeypatch):
    options = {"max_wall_time": 5.0, solver._POUNCE_BATCH_DEADLINE: 11.0}
    clock[0] = 11.0
    monkeypatch.setattr(pounce, "Problem", lambda **kw: pytest.fail("late problem"))
    monkeypatch.setattr(pounce, "solve_nlp_batch", lambda *a, **k: pytest.fail("late wave"))
    _unstarted(_batch(options))


def test_delayed_failure_skips_serial_fallback(clock, monkeypatch):
    def fail(*args, **kwargs):
        clock[0] = 11.0
        raise RuntimeError("batch failed")

    monkeypatch.setattr(pounce, "solve_nlp_batch", fail)
    monkeypatch.setattr(solver, "_solve_node_nlp_pounce", lambda *a, **k: pytest.fail("late retry"))
    _unstarted(_batch({"max_wall_time": 1.0}))


def test_serial_starts_and_polish_spend_one_grant(clock, monkeypatch):
    limits = []

    def fail(*args, options, **kwargs):
        limits.append(options["max_wall_time"])
        clock[0] += 0.25
        raise RuntimeError("batch failed")

    def retry(ev, start, options, **kwargs):
        limits.append(options["max_wall_time"])
        assert all(isinstance(key, str) for key in options)
        clock[0] += 0.25
        status = [SolveStatus.ERROR, SolveStatus.ITERATION_LIMIT, SolveStatus.OPTIMAL]
        return NLPResult(status=status[len(limits) - 2], x=start, objective=2.0)

    monkeypatch.setattr(pounce, "solve_nlp_batch", fail)
    monkeypatch.setattr(nlp_pounce, "solve_nlp", retry)
    options = {"max_wall_time": 4.0, solver._POUNCE_BATCH_DEADLINE: 11.0}
    _, bounds, points, _, trusted = _batch(options)
    assert limits == [1.0, 0.75, 0.5, 0.25]
    assert options["max_wall_time"] == 4.0
    assert bounds.tolist() == [2.0, solver._INFEASIBILITY_SENTINEL]
    assert points[1, 0] == 2.75
    assert trusted.all()


def test_expired_wave_cannot_polish_a_stall(clock, monkeypatch):
    def stall(*args, x0s, **kwargs):
        clock[0] = 11.0
        return [(x, {"status": -1, "obj_val": 1.0}) for x in x0s]

    monkeypatch.setattr(pounce, "solve_nlp_batch", stall)
    monkeypatch.setattr(
        solver, "_solve_node_nlp_pounce", lambda *a, **k: pytest.fail("late polish")
    )
    assert not _batch({"max_wall_time": 1.0})[-1].any()


@pytest.mark.parametrize("options", [{}, {"max_wall_time": None}, {"max_wall_time": 0.0}])
def test_no_budget_keeps_the_serial_stall_backstop(clock, monkeypatch, options):
    def fail(*args, **kwargs):
        clock[0] += 30.0
        raise RuntimeError("batch failed")

    limits = []

    def retry(ev, start, options, **kwargs):
        limits.append(options["max_wall_time"])
        return NLPResult(status=SolveStatus.OPTIMAL, x=start, objective=1.0)

    monkeypatch.setattr(pounce, "solve_nlp_batch", fail)
    monkeypatch.setattr(nlp_pounce, "solve_nlp", retry)
    assert _batch(options)[1].tolist() == [1.0, 1.0]
    assert limits == [30.0, 30.0]


def test_serial_problem_setup_is_charged(clock, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("batch failed")

    def problem(**kwargs):
        clock[0] += 0.25
        return SimpleNamespace(add_option=lambda *a: None)

    monkeypatch.setattr(pounce, "Problem", problem)
    monkeypatch.setattr(pounce, "solve_nlp_batch", fail)
    monkeypatch.setattr(nlp_pounce, "_run_solve", lambda *a: pytest.fail("late backend"))
    _unstarted(_batch({"max_wall_time": 0.75}))
    assert clock[0] == 10.75


def test_reduced_row_retry_gets_only_the_remainder(clock, monkeypatch):
    limits = []

    def fail(*args, **kwargs):
        raise RuntimeError("batch failed")

    def problem(**kwargs):
        clock[0] += 0.125
        opts = {}
        return SimpleNamespace(add_option=opts.__setitem__, opts=opts)

    def run(problem, start, *args):
        limits.append(problem.opts["max_wall_time"])
        clock[0] += 0.25
        status = -10 if len(limits) == 1 else 0
        return start, {"status": status, "obj_val": 2.0}, None

    monkeypatch.setattr(pounce, "Problem", problem)
    monkeypatch.setattr(pounce, "solve_nlp_batch", fail)
    monkeypatch.setattr(nlp_pounce, "_run_solve", run)
    monkeypatch.setattr(
        nlp_pounce, "_constant_row_retry", lambda *a: (np.array([], dtype=int), object())
    )
    result = _batch({"max_wall_time": 1.0})
    assert limits == [0.625, 0.25]
    assert result[1].tolist() == [2.0, solver._INFEASIBILITY_SENTINEL]


def test_expiry_during_construction_skips_remaining_problems(clock, monkeypatch):
    def problem(**kwargs):
        assert clock[0] < 11.0
        clock[0] = 11.0
        return object()

    monkeypatch.setattr(pounce, "Problem", problem)
    monkeypatch.setattr(pounce, "solve_nlp_batch", lambda *a, **k: pytest.fail("late wave"))
    _unstarted(_batch({"max_wall_time": 1.0}))
    assert clock[0] == 11.0


def test_expiry_during_row_reduction_skips_retry_construction(clock, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("batch failed")

    def problem(**kwargs):
        if clock[0] >= 11.0:
            pytest.fail("late retry construction")
        return SimpleNamespace(add_option=lambda *a: None)

    def reduce_rows(*args):
        clock[0] = 11.0
        return np.array([], dtype=int), object()

    monkeypatch.setattr(pounce, "Problem", problem)
    monkeypatch.setattr(pounce, "solve_nlp_batch", fail)
    monkeypatch.setattr(nlp_pounce, "_run_solve", lambda p, x, *a: (x, {"status": -10}, None))
    monkeypatch.setattr(nlp_pounce, "_constant_row_retry", reduce_rows)
    _unstarted(_batch({"max_wall_time": 1.0}))
    assert clock[0] == 11.0


def test_shared_bounds_are_charged_to_the_wave(clock, monkeypatch):
    class Bounds:
        def __iter__(self):
            clock[0] = 11.0
            return iter(())

    monkeypatch.setattr(pounce, "Problem", lambda **kw: pytest.fail("late problem"))
    _unstarted(_batch({"max_wall_time": 1.0}, Bounds()))
    assert clock[0] == 11.0
