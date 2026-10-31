"""Controlled deadline regressions through production matrix/native seams.

No Model MIQP activation or sleep-based latency/performance assertions.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from discopt import solver as S
from discopt.solvers import SolveStatus
from discopt.solvers import _deadline as D
from discopt.solvers import lp_milp_highs as H
from discopt.solvers import lp_pounce as L
from discopt.solvers import lp_simplex as LS
from discopt.solvers import qp_pounce as Q


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(D.time, "perf_counter", lambda: now[0])
    return now


def node():
    return dict(
        node_lb=np.array([0.0]),
        node_ub=np.array([3.0]),
        c=np.array([-2.0]),
        obj_const=0.0,
        A_ub=None,
        b_ub=None,
        A_eq=None,
        b_eq=None,
    )


def wave():
    return SimpleNamespace(
        Q=np.array([[1.0]]),
        c=np.array([-2.0]),
        obj_const=0.0,
        A_eq=np.empty((0, 1)),
        b_eq=np.empty(0),
        x_l=np.array([0.0]),
        x_u=np.array([3.0]),
    )


@pytest.mark.parametrize("module", [L, Q])
def test_multiphase_budget_and_full_elapsed(monkeypatch, clock, module):
    """Run real callback marshaling/core, instrument only backend Problem/simplex."""
    import pounce

    calls = []

    class Problem:
        def __init__(self, **kw):
            self.n = kw["n"]
            self.opts = {}

        def add_option(self, key, value):
            self.opts[key] = value

        def solve(self, x):
            calls.append(self.opts["max_wall_time"])
            clock[0] += 0.4 if len(calls) == 1 else 0.3
            return np.asarray(x), {"status": 2 if len(calls) == 1 else -1}

    def simplex(*args, **kw):
        calls.append(kw["time_limit"])
        clock[0] += 0.1
        return SimpleNamespace(status=SolveStatus.INFEASIBLE)

    monkeypatch.setattr(pounce, "Problem", Problem)
    from discopt.solvers import lp_simplex

    monkeypatch.setattr(lp_simplex, "solve_lp", simplex)
    kw = dict(
        c=np.ones(1),
        A_ub=np.ones((1, 1)),
        b_ub=np.zeros(1),
        bounds=[(0, 3)],
        time_limit=1.0,
        deadline=102.0,
    )
    result = module.solve_qp(Q=np.eye(1), **kw) if module is Q else module.solve_lp(**kw)
    assert calls == pytest.approx([1.0, 0.6, 0.3])
    assert result.status == SolveStatus.INFEASIBLE
    assert result.wall_time == pytest.approx(0.8)


@pytest.mark.parametrize("module", [L, Q])
def test_expiry_stops_phase1_and_zero_never_reaches_backend(monkeypatch, clock, module):
    import pounce

    calls = []

    class Problem:
        def __init__(self, **kw):
            self.opts = {}

        def add_option(self, k, v):
            self.opts[k] = v

        def solve(self, x):
            calls.append(self.opts["max_wall_time"])
            clock[0] += 0.2
            return x, {"status": 2}

    monkeypatch.setattr(pounce, "Problem", Problem)

    def run(**limits):
        kw = dict(c=np.ones(1), A_ub=np.ones((1, 1)), b_ub=np.zeros(1), **limits)
        return module.solve_qp(Q=np.eye(1), **kw) if module is Q else module.solve_lp(**kw)

    assert (
        run(time_limit=10, deadline=100.1, options={"max_wall_time": 0.5}).status
        == SolveStatus.TIME_LIMIT
    )
    assert calls == pytest.approx([0.1])
    assert run(time_limit=0).status == SolveStatus.TIME_LIMIT
    assert len(calls) == 1


def test_no_limit_and_stricter_child_option(monkeypatch, clock):
    import pounce

    seen = []

    class Problem:
        def __init__(self, **kw):
            self.opts = {}

        def add_option(self, k, v):
            self.opts[k] = v

        def solve(self, x):
            seen.append(self.opts.get("max_wall_time"))
            return np.array([0.0]), {"status": 0, "obj_val": 0.0}

    monkeypatch.setattr(pounce, "Problem", Problem)
    assert Q.solve_qp(np.eye(1), np.zeros(1)).status == SolveStatus.OPTIMAL
    assert (
        Q.solve_qp(np.eye(1), np.zeros(1), time_limit=10, options={"max_wall_time": 0.05}).status
        == SolveStatus.OPTIMAL
    )
    assert seen == [None, pytest.approx(0.05)]


def test_structured_recovery_preserves_earlier_deadline_and_declines_late_proof(monkeypatch, clock):
    import pounce

    calls = []

    def backend(**kw):
        calls.append(kw["time_limit"])
        clock[0] += 0.2
        return SimpleNamespace(status="primal_infeasible")

    monkeypatch.setattr(pounce, "solve_qp", backend)
    monkeypatch.setattr(
        S, "_linear_node_verified_empty", lambda *a, **k: pytest.fail("late verifier")
    )
    assert S._structured_node_recovery(**node(), time_limit=50, deadline=100.1) is None
    assert calls == pytest.approx([0.1])
    assert S._structured_node_recovery(**node(), time_limit=0) is None
    assert len(calls) == 1


def test_expired_serial_wave_starts_no_probe_or_qp(monkeypatch, clock):
    monkeypatch.setattr(S, "_os_threads_available", lambda: pytest.fail("expired probe"))
    monkeypatch.setattr(Q, "solve_qp", lambda **k: pytest.fail("expired QP"))
    result = S._pounce_qp_relaxation_nodes(wave(), [[0]], [[3]], 1, 99, 0.5)
    assert not result[0].any() and not result[1].any()
    assert np.isneginf(result[3]).all()


def test_serial_wave_has_no_positive_floor(monkeypatch, clock):
    import pounce

    monkeypatch.setattr(pounce, "solve_qp_batch", None)
    calls = []

    def backend(**kw):
        calls.append(kw["time_limit"])
        assert kw.get("deadline", 100.05) == pytest.approx(100.05)
        clock[0] += 0.1
        return SimpleNamespace(status=SolveStatus.INFEASIBLE)

    monkeypatch.setattr(Q, "solve_qp", backend)
    result = S._pounce_qp_relaxation_nodes(wave(), [[0], [0]], [[3], [3]], 1, 100, 0.05)
    assert calls == pytest.approx([0.05])
    assert not result[1].any()


def test_round_rungs_never_manufacture_time(monkeypatch, clock):
    calls = []

    def recover(*args, **kw):
        calls.append(args[8] + args[9])
        clock[0] = calls[-1] + 0.001
        return None

    monkeypatch.setattr(S, "_pounce_recover_node_bound", recover)
    kw = node()
    assert (
        S._pounce_round_incumbent(np.array([0.4]), [0], [1], **kw, t_start=100, time_limit=0.09)
        is None
    )
    assert calls and all(100 < d <= 100.09 for d in calls)
    calls.clear()
    clock[0] = 101
    assert (
        S._pounce_round_incumbent(np.array([0.4]), [0], [1], **kw, t_start=100, time_limit=0.09)
        is None
    )
    assert calls == []


def test_node_verifiers_share_budget_and_ignore_late_infeasibility(monkeypatch, clock):
    seen = []

    def backend(*a, **kw):
        seen.append(kw["deadline"])
        clock[0] += 0.2
        return SimpleNamespace(status=SolveStatus.INFEASIBLE)

    monkeypatch.setattr(S, "_highs_lp_verifier_available", lambda: True)
    monkeypatch.setattr(H, "solve_lp", backend)
    assert not S._linear_node_verified_empty(None, None, None, None, [0], [1], deadline=100.1)
    assert not S._linear_node_verified_empty(None, None, None, None, [0], [1], deadline=100.1)
    assert seen == [100.1]


def test_bounder_keeps_prior_box_bound_when_tangent_expires(monkeypatch, clock):
    def backend(*a, **kw):
        assert kw["deadline"] == 100.1
        clock[0] += 0.2
        return SimpleNamespace(status=SolveStatus.OPTIMAL, objective=999, x=np.array([1.0]))

    monkeypatch.setattr(S, "_highs_lp_verifier_available", lambda: True)
    monkeypatch.setattr(H, "solve_lp", backend)
    bound = S._convex_qp_node_lower_bound(
        None, [1], 0, None, None, None, None, [0], [3], [1], deadline=100.1
    )
    assert bound <= 0 and bound > -1e-10


def test_ray_highs_retry_receives_only_remainder(monkeypatch, clock):
    def backend(sf, *, time_limit, deadline):
        assert deadline == 100.1
        assert time_limit == pytest.approx(0.1)
        clock[0] += 0.2
        return np.array([-1.0])

    monkeypatch.setattr(H, "recession_ray", backend)
    assert not L._ray_verified_exactly_highs(
        np.ones(1),
        np.empty((0, 1)),
        np.empty(0),
        np.empty(0),
        np.array([-1]),
        np.array([1]),
        deadline=100.1,
    )


def test_probe_never_waits_independent_30_seconds(monkeypatch):
    seen = []

    class Thread:
        def __init__(self, *, target, daemon):
            self.target = target

        def start(self):
            self.target()

        def join(self, *, timeout):
            seen.append(timeout)

    S._os_threads_available.cache_clear()
    monkeypatch.setattr(S.threading, "Thread", Thread)
    try:
        assert S._os_threads_available()
        assert seen == []
    finally:
        S._os_threads_available.cache_clear()


def test_native_module_backend_success_and_safe_decline():
    """Real isolated compiled module, POUNCE and HiGHS, no guard replacement."""
    from discopt.solvers import lp_simplex

    rec = S._structured_node_recovery(**node(), Q=np.eye(1), time_limit=5)
    assert rec is not None and not rec.certified_infeasible
    assert rec.lower_bound == pytest.approx(-2.0, abs=1e-5)
    assert rec.primal_value == pytest.approx(-2.0, abs=1e-5)
    assert rec.point == pytest.approx([2.0], abs=1e-4)
    assert S._structured_node_recovery(**node(), Q=np.eye(1), time_limit=0) is None
    assert S._linear_node_verified_empty(np.array([[1.0]]), np.array([-1.0]), None, None, [0], [1])
    result = lp_simplex.solve_lp(np.array([-1.0]), bounds=[(0, 1)], time_limit=5)
    assert result.status == SolveStatus.OPTIMAL and result.objective == pytest.approx(-1)


def test_final_source_publication_expiry_is_sticky(monkeypatch):
    import discopt.modeling as dm
    from discopt._source_capture import Operation, operation

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    original = Operation.publish

    def expire_at_publication(self):
        self.repr.begin_exact(0.0)
        original(self)

    monkeypatch.setattr(Operation, "publish", expire_at_publication)
    result = m.solve(time_limit=5)
    assert result.status == "error" and not result.bound_valid
    assert m._last_solve_result is None
    monkeypatch.setattr(Operation, "publish", original)
    with pytest.raises(RuntimeError):
        with operation(m) as op:
            op.repr.begin_exact(0)
            with pytest.raises(RuntimeError):
                op.publish()
            with pytest.raises(Exception, match="exact-affine:"):
                op.remaining_time()


def test_successful_elapsed_includes_final_publication(monkeypatch, clock):
    import discopt.modeling as dm
    from discopt._source_capture import Operation

    original = Operation.publish

    def publish(self):
        original(self)
        clock[0] += 0.125

    monkeypatch.setattr(Operation, "publish", publish)
    m = dm.Model()
    m.minimize(1)
    result = m.solve(time_limit=5)
    assert result.status == "optimal"
    assert result.wall_time >= 0.125
    assert result.solver_stats["result_wall_time_stage"] == "after-final-source-publication"


def test_simplex_marshaling_cannot_restart_expired_budget(monkeypatch, clock):
    import discopt._rust as native
    from discopt.solvers import lp_simplex

    original = lp_simplex._sparse_rows

    def marshal(*a, **k):
        clock[0] += 0.1
        return original(*a, **k)

    monkeypatch.setattr(lp_simplex, "_sparse_rows", marshal)
    monkeypatch.setattr(native, "solve_lp_warm_csc_py", lambda *a, **k: pytest.fail("late simplex"))
    result = lp_simplex.solve_lp(np.ones(1), bounds=[(0, 1)], time_limit=0.05)
    assert result.status == SolveStatus.TIME_LIMIT


def test_highs_model_setup_cannot_restart_expired_budget(monkeypatch, clock):
    original = H._pass_model

    def marshal(*a, **k):
        result = original(*a, **k)
        clock[0] += 0.2
        return result

    monkeypatch.setattr(H, "_pass_model", marshal)
    result = H.solve_lp(np.ones(1), bounds=[(0, 1)], time_limit=0.1)
    assert result.status == SolveStatus.TIME_LIMIT and result.objective is None


def test_simplex_does_not_forward_zero_after_expiry_crossing(monkeypatch):
    import discopt._rust as native

    ticks = iter([100, 100, 100, 100, 101, 101, 101])
    monkeypatch.setattr(D.time, "perf_counter", lambda: next(ticks, 101))
    calls = []

    def backend(*a, **kw):
        calls.append(kw["time_limit_s"])
        return ("iter_limit", np.zeros(1), 0, 0, None, None, np.zeros(0), np.zeros(1))

    monkeypatch.setattr(native, "solve_lp_warm_csc_py", backend)
    result = LS.solve_lp(np.ones(1), bounds=[(0, 1)], time_limit=0.1)
    assert result.status == SolveStatus.TIME_LIMIT
    assert all(limit > 0 for limit in calls), f"Nonpositive native grants {calls}"


def test_simplex_does_not_publish_optimal_after_dual_assembly_expires(monkeypatch):
    import discopt._rust as native

    clock = [100.0]
    monkeypatch.setattr(D.time, "perf_counter", lambda: clock[0])
    original = np.isfinite

    def isfinite(*a, **kw):
        clock[0] = 102.0
        return original(*a, **kw)

    def backend(*a, **kw):
        monkeypatch.setattr(np, "isfinite", isfinite)
        return ("optimal", np.zeros(1), 0, 0, None, None, np.zeros(0), np.zeros(1))

    monkeypatch.setattr(native, "solve_lp_warm_csc_py", backend)
    result = LS.solve_lp(np.ones(1), bounds=[(0, 1)], time_limit=1)
    assert result.status == SolveStatus.TIME_LIMIT, (
        f"Late status {result.status}, wall_time {result.wall_time}"
    )


def test_phase1_does_not_publish_new_ns_proof_after_expiry(monkeypatch):
    import scipy.sparse as sp

    clock = [100.0]
    monkeypatch.setattr(D.time, "perf_counter", lambda: clock[0])
    original = H.fbbt_box

    def fbbt(*a, **kw):
        value = original(*a, **kw)
        clock[0] = 102
        return value

    monkeypatch.setattr(H, "fbbt_box", fbbt)
    monkeypatch.setattr(H, "ns_bound", lambda *a, **k: 10.0)
    sf = H.StdForm.from_arrays(
        np.ones(1), sp.csc_matrix([[1.0]]), np.array([2.0]), np.array([0.0]), np.array([1.0])
    )
    proof = H.phase1_infeasibility_proof(sf, time_limit=1)
    assert not proof[0], f"Late phase1 proof {proof}"


def test_expired_qp_setup_does_not_create_backend_problem(monkeypatch):
    import pounce

    clock = [100.0]
    monkeypatch.setattr(D.time, "perf_counter", lambda: clock[0])
    original = Q._stack_constraints

    def setup(*a, **kw):
        value = original(*a, **kw)
        clock[0] = 102
        return value

    monkeypatch.setattr(Q, "_stack_constraints", setup)
    monkeypatch.setattr(
        pounce,
        "Problem",
        lambda *a, **kw: pytest.fail("Constructed native Problem after owner expiry"),
    )
    result = Q.solve_qp(np.eye(1), np.ones(1), time_limit=1)
    assert result.status == SolveStatus.TIME_LIMIT


def test_structured_grant_uses_one_positive_sample(monkeypatch):
    import pounce

    reads = iter([100.0, 100.09, 100.1, 100.11])
    monkeypatch.setattr(D.time, "perf_counter", lambda: next(reads, 100.11))
    calls = []

    def backend(**kw):
        calls.append(kw["time_limit"])
        return SimpleNamespace(status="time_limit")

    monkeypatch.setattr(pounce, "solve_qp", backend)
    assert S._structured_node_recovery(**node(), deadline=100.1) is None
    assert calls == pytest.approx([0.01])
    assert all(limit > 0 for limit in calls)


def test_fixed_integer_reporting_declines_expired_owner(monkeypatch, clock):
    import discopt.modeling as dm
    from discopt.solvers import QPResult

    model = dm.Model()
    model.integer("x", lb=0, ub=3)
    calls = []

    def backend(**kw):
        calls.append(kw["time_limit"])
        assert kw["bounds"] == [(2.0, 2.0)]
        assert kw["deadline"] == 100.05
        clock[0] += 0.1
        return QPResult(status=SolveStatus.OPTIMAL, x=np.array([2.0]), objective=-2.0)

    monkeypatch.setattr(Q, "solve_qp", backend)
    monkeypatch.setattr(
        S, "_lp_qp_unpack_duals", lambda *a, **k: pytest.fail("late dual publication")
    )
    kw = dict(
        lp_data=wave(),
        x_flat=np.array([2.0]),
        n_orig=1,
        A_ub=None,
        b_ub=None,
        A_eq=None,
        b_eq=None,
        Q_orig=np.eye(1),
        time_limit=10,
        deadline=100.05,
    )
    assert S._mip_recover_relaxation_duals(model, **kw) == (None, None, None)
    assert calls == pytest.approx([0.05])
    assert S._mip_recover_relaxation_duals(model, **kw) == (None, None, None)
    assert len(calls) == 1


def test_final_contiguous_marshaling_precedes_final_native_budget_admission(monkeypatch):
    import discopt._rust as native

    now = [100.0]
    monkeypatch.setattr(D.time, "perf_counter", lambda: now[0])
    original = np.ascontiguousarray

    def marshal(*a, **kw):
        value = original(*a, **kw)
        now[0] = 102.0
        return value

    monkeypatch.setattr(np, "ascontiguousarray", marshal)
    calls = []

    def backend(*a, **kw):
        calls.append((now[0], kw["time_limit_s"]))
        return ("iter_limit", np.zeros(1), 0, 0, None, None, np.zeros(0), np.zeros(1))

    monkeypatch.setattr(native, "solve_lp_warm_csc_py", backend)
    result = LS.solve_lp(np.ones(1), bounds=[(0, 1)], time_limit=1)
    assert result.status == SolveStatus.TIME_LIMIT
    assert calls == [], (
        f"Native call admitted after final argument marshaling expired owner: {calls}"
    )


def test_qp_callback_preparation_precedes_backend_problem_admission(monkeypatch):
    import pounce
    import pytest
    from discopt.solvers import qp_pounce as Q

    now = [100.0]
    monkeypatch.setattr(D.time, "perf_counter", lambda: now[0])
    original = Q._QPCallbacks

    def callbacks(*a, **kw):
        value = original(*a, **kw)
        now[0] = 102.0
        return value

    monkeypatch.setattr(Q, "_QPCallbacks", callbacks)
    monkeypatch.setattr(
        pounce,
        "Problem",
        lambda *a, **kw: pytest.fail(
            "Started native Problem after callback preparation expired deadline"
        ),
    )
    result = Q.solve_qp(np.eye(1), np.ones(1), time_limit=1)
    assert result.status == SolveStatus.TIME_LIMIT


def test_lp_callback_preparation_precedes_backend_problem_admission(monkeypatch, clock):
    import pounce

    original = L._LPCallbacks

    def callbacks(*a, **kw):
        value = original(*a, **kw)
        clock[0] += 2
        return value

    monkeypatch.setattr(L, "_LPCallbacks", callbacks)
    monkeypatch.setattr(pounce, "Problem", lambda **kw: pytest.fail("expired LP construction"))
    assert L.solve_lp(np.ones(1), time_limit=1).status == SolveStatus.TIME_LIMIT
