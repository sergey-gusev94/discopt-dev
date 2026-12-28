"""The LP fallback must spend one grant across assembly and all LPs (#2316)."""

from types import SimpleNamespace

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import incremental_mccormick as inc
from discopt._relax import lp_spatial_bb as spatial
from discopt.solvers import SolveStatus, milp_simplex


def _model():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=5)
    y = model.integer("y", lb=0, ub=5)
    model.minimize(x + y)
    model.subject_to(x * y >= 4)
    return model


def test_all_node_lps_share_the_deadline(monkeypatch):
    # The pump spends the last of the live model grant. The tree must stop
    # with the root still on its frontier, even with time left on the caller cap.
    now = [10.0]
    limits = []
    monkeypatch.setattr(spatial.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(spatial, "_separate_node_cuts", lambda *a: [(np.zeros(a[4]), 1.0)])

    basis = object()

    def lp(c, *args, return_cert=False, deadline=None, time_limit=None, in_basis=None):
        limits.append((deadline - now[0], time_limit, in_basis is basis))
        now[0] += 0.25
        if return_cert:
            point = SimpleNamespace(status=SolveStatus.OPTIMAL, bound=0.0, x=np.zeros(len(c)))
            return point, basis, None
        return None, None

    monkeypatch.setattr(milp_simplex, "solve_lp_warm_std", lp)
    model = _model()
    model._solve_deadline = 11.0
    result = spatial.solve_lp_spatial_bb(model, time_limit=30.0, use_obbt=False, root_cut_rounds=1)
    assert result.status == "time_limit"
    assert result.objective is None and result.node_count == 0
    # Only the initial node LP had a per-LP limit before #2316.
    assert limits == [
        (1.0, 1.0, False),
        (0.75, None, True),  # warm cut
        (0.5, None, False),  # dive
        (0.25, None, False),  # pump
    ]


@pytest.mark.parametrize("elapsed", [0.98, 1.0])
def test_node_assembly_cannot_buy_more_time(monkeypatch, elapsed):
    now = [0.0]
    limits = []
    monkeypatch.setattr(spatial.time, "perf_counter", lambda: now[0])
    assemble = inc.IncrementalMcCormickLP.assemble

    def slow_assembly(*args, **kwargs):
        now[0] = elapsed
        return assemble(*args, **kwargs)

    def lp(*args, **kwargs):
        limits.append(kwargs["time_limit"])
        return None, None, None

    monkeypatch.setattr(inc.IncrementalMcCormickLP, "assemble", slow_assembly)
    monkeypatch.setattr(milp_simplex, "solve_lp_warm_std", lp)
    assert (
        spatial.solve_lp_spatial_bb(_model(), time_limit=2.0, deadline=1.0, use_obbt=False) is None
    )
    assert now[0] == elapsed
    assert limits == pytest.approx([0.02] if elapsed < 1.0 else [])


def test_simplex_conversion_and_refinement_use_the_same_grant(monkeypatch):
    import discopt._rust as backend
    import discopt.solver_tuning as tuning

    now = [0.0]
    limits = []
    monkeypatch.setattr(spatial.time, "perf_counter", lambda: now[0])
    tuning_with_refinement = tuning.SolverTuning(lp_iterative_refinement=True)
    monkeypatch.setattr(tuning, "current", lambda: tuning_with_refinement)
    marshal = milp_simplex._marshal_col_bounds

    def convert(*args):
        now[0] += 0.25
        return marshal(*args)

    def simplex(c, *args, time_limit_s):
        limits.append(time_limit_s)
        now[0] = 1.0
        return "iter_limit", np.zeros_like(c), 0.0, 0, None, None, None, None

    monkeypatch.setattr(milp_simplex, "_marshal_col_bounds", convert)
    monkeypatch.setattr(backend, "solve_lp_warm_csc_py", simplex)
    assert spatial.solve_lp_spatial_bb(_model(), time_limit=1.0, use_obbt=False) is None
    assert limits == [0.75]


@pytest.mark.parametrize("expire_in", ["node", "separator"])
def test_expiry_keeps_the_node_bound_without_more_cut_work(monkeypatch, expire_in):
    now = [0.0]
    monkeypatch.setattr(spatial.time, "perf_counter", lambda: now[0])
    calls = []
    assemble = inc.IncrementalMcCormickLP.assemble

    def assembly(*args, **kwargs):
        calls.append("assemble")
        return assemble(*args, **kwargs)

    def lp(c, *args, **kwargs):
        calls.append("node")
        if expire_in == "node":
            now[0] = 1.0
        point = SimpleNamespace(status=SolveStatus.OPTIMAL, bound=2.0, x=np.zeros(len(c)))
        return point, None, None

    def separate(*args):
        calls.append("separator")
        now[0] = 1.0
        return [(np.zeros(args[4]), 1.0)]

    monkeypatch.setattr(inc.IncrementalMcCormickLP, "assemble", assembly)
    monkeypatch.setattr(milp_simplex, "solve_lp_warm_std", lp)
    monkeypatch.setattr(spatial, "_separate_node_cuts", separate)
    model = _model()
    model._solve_deadline = 1.0
    result = spatial.solve_lp_spatial_bb(model, time_limit=30.0, use_obbt=False, root_cut_rounds=1)
    assert result.status == "time_limit" and result.bound == 2.0
    assert calls == ["assemble", "node"] + (["separator"] if expire_in == "separator" else [])


@pytest.mark.parametrize("deterministic", [False, True])
def test_distant_deadline_keeps_the_default_cold_basis(monkeypatch, deterministic):
    import discopt._rust as backend
    import discopt.solver_tuning as tuning
    from discopt._relax.term_classifier import classify_nonlinear_terms

    monkeypatch.setattr(spatial.time, "perf_counter", lambda: 10.0)
    config = tuning.SolverTuning(deterministic=deterministic, lp_cold_dual_start=False)
    monkeypatch.setattr(tuning, "current", lambda: config)
    starts = []

    def simplex(c, *args, time_limit_s, deadline_only=False):
        assert deadline_only
        starts.append((args[-2], args[-1], time_limit_s))
        return "iter_limit", np.zeros_like(c), 0.0, 0, None, None, None, None

    monkeypatch.setattr(backend, "solve_lp_warm_csc_py", simplex)
    model = _model()
    lp = inc.IncrementalMcCormickLP(model, classify_nonlinear_terms(model))
    assert lp.ok
    lp.solve(np.zeros(2), np.full(2, 5.0), deadline=110.0)
    assert len(starts) == 1
    status, basis, limit = starts[0]
    assert status is None and basis is None
    assert limit == 100.0


def test_native_unstable_pivot_under_an_outer_deadline(monkeypatch):
    """Replay the warm LP from the Rust #1008 test. Both paths solve it,
    so only the native counters distinguish recovery from cold fallback."""
    import json
    from pathlib import Path

    import discopt._rust as backend
    import scipy.sparse as sp

    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    monkeypatch.setenv("DISCOPT_LP_COLD_DUAL_START", "1")
    data = Path(__file__).resolve().parents[2] / "crates/discopt-core/src/lp/simplex/testdata"
    lp = json.loads((data / "bchoco06_unstable_pivot_lp.json").read_text())
    m, n = lp["m"], lp["n"]
    a = sp.csc_matrix((lp["vals"], lp["row_idx"], lp["col_ptr"]), shape=(m, n))
    bounds = list(zip(lp["l"][: n - m], lp["u"][: n - m]))
    basis = (lp["col_status"], lp["basic_vars"])

    def pivots(**kwargs):
        backend.profile_reset_py()
        milp_simplex.solve_lp_warm_std(lp["c"][: n - m], a[:, : n - m], lp["b"], bounds, **kwargs)
        counts = backend.profile_counters_py()
        return counts["DualUnstablePivotBails"], counts["DualUnstablePivotRecoveries"]

    end = spatial.time.perf_counter() + 60.0
    untimed = pivots(in_basis=basis)
    assert sum(untimed) == 1
    assert pivots(in_basis=basis, deadline=end) == untimed
    # The configured cold dual start reconstructs this same slack basis.
    assert pivots(deadline=end) == untimed
    assert pivots(in_basis=basis, deadline=end, time_limit=60.0) == (0, 1)


@pytest.mark.parametrize("limit, end", [(None, 1.0), (1.0, 10.0)])
def test_refinement_keeps_the_shorter_limit_and_pivot_policy(monkeypatch, limit, end):
    import discopt._rust as backend

    now = [0.0]
    calls = []
    monkeypatch.setattr(spatial.time, "perf_counter", lambda: now[0])
    monkeypatch.setenv("DISCOPT_LP_ITERATIVE_REFINEMENT", "1")

    def simplex(c, *args, time_limit_s, deadline_only=False):
        calls.append((time_limit_s, deadline_only))
        now[0] += 0.5
        return "numerical", np.zeros_like(c), 0.0, 0, None, None, None, None

    monkeypatch.setattr(backend, "solve_lp_warm_csc_py", simplex)
    milp_simplex.solve_lp_warm_std(
        np.ones(1), [[1.0]], [1.0], [(0, 1)], time_limit=limit, deadline=end
    )
    assert calls == [(1.0, limit is None), (0.5, limit is None)]


def test_cold_spatial_retry_cannot_restart_the_deadline(monkeypatch):
    from discopt._relax import milp_relaxation as mr
    from discopt.solvers import MILPResult, lp_backend

    now = [0.0]
    calls = []
    monkeypatch.setattr(spatial.time, "perf_counter", lambda: now[0])
    monkeypatch.setenv("DISCOPT_LP_WARM_DEADLINE", "0")
    # A coefficient spread between the two thresholds triggers a scaled
    # recheck only after the generic solver reports infeasibility.
    relax = mr.MilpRelaxationModel(np.ones(2), np.array([[1.0, 1e4]]), np.ones(1), [(0, 5)] * 2)
    monkeypatch.setattr(mr, "build_milp_relaxation", lambda *a, **kw: (relax, {}))

    def solve(**kwargs):
        calls.append(kwargs["time_limit"])
        now[0] = 1.0
        return MILPResult(status=SolveStatus.INFEASIBLE)

    monkeypatch.setattr(lp_backend, "get_milp_solver", lambda backend: solve)
    assert spatial._relax_bound(_model(), [], np.zeros(2), np.ones(2), deadline=1.0) is None
    assert calls == [1.0]
