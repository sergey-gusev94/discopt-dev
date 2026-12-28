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

    def lp(c, *args, return_cert=False, deadline=None, **kwargs):
        limits.append(deadline - now[0])
        now[0] += 0.25
        if return_cert:
            point = SimpleNamespace(status=SolveStatus.OPTIMAL, bound=0.0, x=np.zeros(len(c)))
            return point, None, None
        return None, None

    monkeypatch.setattr(milp_simplex, "solve_lp_warm_std", lp)
    model = _model()
    model._solve_deadline = 11.0
    result = spatial.solve_lp_spatial_bb(model, time_limit=30.0, use_obbt=False, root_cut_rounds=1)
    assert result.status == "time_limit"
    assert result.objective is None and result.node_count == 0
    assert limits == [1.0, 0.75, 0.5, 0.25]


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

    def simplex(c, *args, time_limit_s):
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
