"""Value/deadline interactions in production recovery and the native tree."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from discopt import _rust
from discopt import solver as S
from discopt.solver_tuning import SolverTuning, reset_current, set_current
from discopt.solvers import SolveStatus
from discopt.solvers import _deadline as D
from discopt.solvers import qp_pounce as QP


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(D.time, "perf_counter", lambda: now[0])
    return now


def node():
    return dict(
        node_lb=np.array([0.0, 0.0]),
        node_ub=np.array([3.0, 12.0]),
        c=np.array([0.0, -3.0]),
        obj_const=5.0,
        Q=np.diag([12.0, 0.0]),
        A_ub=np.array([[-4.0, 1.0]]),
        b_ub=np.array([0.0]),
        A_eq=None,
        b_eq=None,
    )


def backend(monkeypatch):
    import pounce

    monkeypatch.setattr(
        pounce,
        "solve_qp",
        lambda **kw: SimpleNamespace(status="optimal", x=np.array([1.0, 4.0]), obj=-999.0),
    )
    monkeypatch.setattr(
        QP,
        "solve_qp",
        lambda **kw: SimpleNamespace(
            status=SolveStatus.OPTIMAL, x=np.array([1.0, 4.0]), objective=-999.0
        ),
    )
    # Select the existing box floor, independently of a tangent LP result.
    monkeypatch.setattr(S, "_highs_lp_verifier_available", lambda: False)


def recover(structured):
    token = set_current(SolverTuning(structured_node_recovery=structured))
    try:
        return S._pounce_recover_node_bound(**node(), t_start=100.0, time_limit=1.0)
    finally:
        reset_current(token)


@pytest.mark.parametrize("structured", [True, False])
@pytest.mark.parametrize("prior", [True, False])
def test_recovery_to_native_tree_keeps_offset_primal_and_weak_dual_separate(
    monkeypatch, clock, structured, prior
):
    backend(monkeypatch)
    rec = recover(structured)
    assert rec.primal_value == -1.0
    assert rec.lower_bound == pytest.approx(-31.0)
    tree = _rust.PyTreeManager(2, [0.0, 0.0], [3.0, 12.0], [0], [2], "best_first")
    tree.initialize()
    if prior:
        tree.inject_incumbent(np.array([1.0, 4.0]), -1.0)
    ids = tree.export_batch(1)[2]
    tree.import_results(
        ids,
        np.array([rec.lower_bound]),
        np.array([rec.point]),
        np.array([True]),
        primal_values=np.array([rec.primal_value]),
    )
    tree.process_evaluated()
    stats = tree.stats()
    assert stats["incumbent_value"] == -1.0
    assert stats["global_lower_bound"] == pytest.approx(-31.0)
    assert stats["unresolved_floor"] == pytest.approx(-31.0)
    assert stats["gap"] > 0


@pytest.mark.parametrize("structured", [True, False])
@pytest.mark.parametrize("stage", ["rows", "objective"])
def test_expiry_during_added_point_check_revokes_recovery(monkeypatch, clock, structured, stage):
    backend(monkeypatch)
    active = [False]
    original = S._checked_recovery_point

    def check(*a, **kw):
        active[0] = True
        try:
            return original(*a, **kw)
        finally:
            active[0] = False

    name = "_matrix_solution_feasible" if stage == "rows" else "_matrix_operand"
    operation = getattr(S, name)

    def cost(*a, **kw):
        result = operation(*a, **kw)
        if active[0]:
            clock[0] = 102.0
        return result

    monkeypatch.setattr(S, "_checked_recovery_point", check)
    monkeypatch.setattr(S, name, cost)
    result = S._structured_node_recovery(**node(), deadline=101.0) if structured else recover(False)
    assert result is None


@pytest.mark.parametrize("consumer", [S._pounce_snap_incumbent, S._pounce_round_incumbent])
@pytest.mark.parametrize("stage", ["pin_check", "copy"])
def test_expiry_during_consumer_copy_or_exact_pin_check_revokes_primal(
    monkeypatch, clock, consumer, stage
):
    point = np.array([1.0, 4.0])
    monkeypatch.setattr(
        S, "_pounce_recover_node_bound", lambda *a, **kw: S._NodeRecovery(-31.0, point, -999.0)
    )
    if stage == "pin_check":
        original = S._matrix_solution_feasible

        def check(*a, **kw):
            result = original(*a, **kw)
            clock[0] += 2.0
            return result

        monkeypatch.setattr(S, "_matrix_solution_feasible", check)
    else:
        original = np.asarray

        class CopyCost(np.ndarray):
            def copy(self, *a, **kw):
                result = super().copy(*a, **kw)
                clock[0] += 2.0
                return result

        def asarray(x, *a, **kw):
            result = original(x, *a, **kw)
            return result.view(CopyCost) if x is point else result

        monkeypatch.setattr(np, "asarray", asarray)
    assert consumer(np.array([1.0, 4.0]), [0], [2], **node(), t_start=100.0, time_limit=1.0) is None


def test_structured_final_owned_point_copy_cannot_publish_after_expiry(monkeypatch, clock):
    backend(monkeypatch)
    original = np.asarray

    class CopyCost(np.ndarray):
        def copy(self, *a, **kw):
            result = super().copy(*a, **kw)
            clock[0] += 2.0
            return result

    def asarray(x, *a, **kw):
        result = original(x, *a, **kw)
        if isinstance(x, np.ndarray) and x.shape == (2,) and np.array_equal(x, [1.0, 4.0]):
            return result.view(CopyCost)
        return result

    monkeypatch.setattr(np, "asarray", asarray)
    assert S._structured_node_recovery(**node(), deadline=101.0) is None


@pytest.mark.parametrize("seed,late_call", [(None, 1), (0.0, 1), (0.0, 2)])
def test_native_late_lazy_accept_cannot_publish_new_primal_or_closure(seed, late_call):
    # Rust owns Instant: cross it with one bounded real callback. This asserts
    # evidence/status, never a latency ratio or a machine-speed threshold.
    calls = []

    def accept(x):
        calls.append(x.copy())
        if len(calls) == late_call:
            until = time.perf_counter() + 0.15
            while time.perf_counter() < until:
                pass
        return []

    result = _native_lazy(accept, seed=seed)
    assert len(calls) == late_call  # the expiry boundary was exercised
    assert result[3] == -np.inf
    if seed == 0.0 and late_call == 2:
        assert result[0] == "feasible" and result[2] == 0.0
        np.testing.assert_array_equal(result[1], [0.0])
    else:
        assert result[0] == "node_limit" and result[2] == np.inf


def _native_lazy(accept, *, seed=None, limit=0.1, debug=None):
    kwargs = {} if seed is None else {"initial_incumbent": np.array([seed])}
    return _rust.solve_milp_lazy_csc_py(
        np.array([-1.0, 0.0]),
        1,
        2,
        np.array([0, 1, 2], dtype=np.int64),
        np.array([0, 0], dtype=np.int64),
        np.array([1.0, 1.0]),
        np.array([1.0]),
        np.array([0.0, 0.0]),
        np.array([1.0, 1.0]),
        np.array([0], dtype=np.int64),
        1,
        accept,
        root_cuts=0,
        cut_rounds=0,
        gmi_cuts=False,
        heuristics=False,
        presolve=False,
        strong_branch=False,
        node_propagation=False,
        reduced_cost_fixing=False,
        time_limit_s=limit,
        debug_hook=debug,
        **kwargs,
    )


def test_native_expired_seed_starts_no_callback():
    calls = []
    result = _native_lazy(lambda x: calls.append(x.copy()) or [], seed=0.0, limit=0.0)
    assert calls == []
    assert result[0] == "node_limit" and result[2] == np.inf and result[3] == -np.inf


def test_native_timely_seed_survives_first_debug_callback_expiry():
    accepted = []
    checkpoints = []

    def accept(x):
        accepted.append(x.copy())
        return []

    def debug(state):
        checkpoints.append(state["checkpoint"])
        if state["checkpoint"] == "iter_start":
            until = time.perf_counter() + 0.15
            while time.perf_counter() < until:
                pass
        return "continue"

    result = _native_lazy(accept, seed=0.0, debug=debug)
    assert len(accepted) == 1 and "iter_start" in checkpoints
    assert result[0] == "feasible" and result[2] == 0.0 and result[3] == -np.inf
    np.testing.assert_array_equal(result[1], [0.0])
