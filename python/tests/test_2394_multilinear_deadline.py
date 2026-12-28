"""Deadline ownership for a multilinear rewrite and its root relaxation (#2394)."""

from types import SimpleNamespace
from unittest.mock import patch

import discopt.modeling as dm
import discopt.solver as solver
import pytest
from discopt._relax import incremental_mccormick, mccormick_lp, uniform_relax
from discopt._relax.incremental_mccormick import IncrementalMcCormickLP
from discopt._relax.mccormick_lp import MccormickLPRelaxer
from discopt._relax.milp_relaxation import MilpRelaxationModel, MilpRelaxationResult
from discopt._relax.model_utils import flat_variable_bounds
from discopt._relax.multilinear_split import split_multilinear_products


def _model():
    m = dm.Model()
    x, y, z = (m.continuous(n, lb=-1.0, ub=2.0) for n in "xyz")
    m.minimize(x * y * z + x + y - z)
    return m


def test_split_keeps_expired_solve_clocks(monkeypatch):
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC", "1")
    model = _model()
    model._solve_deadline = solver.time.perf_counter() - 1.0
    model._convexity_time_budget = 3.5
    split, _, _ = split_multilinear_products(model, *flat_variable_bounds(model))
    assert split is not model
    assert split._solve_deadline == model._solve_deadline
    assert split._convexity_time_budget == 3.5
    with patch.object(IncrementalMcCormickLP, "_full_build") as build:
        MccormickLPRelaxer(split)
    build.assert_not_called()


@pytest.mark.parametrize("outer, expected", [(None, 15.0), (12.0, 12.0), (20.0, 15.0)])
def test_root_structure_gets_the_earlier_deadline(monkeypatch, outer, expected):
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC", "1")
    monkeypatch.setattr(solver.time, "perf_counter", lambda: 10.0)
    model = _model()
    if outer is not None:
        model._solve_deadline = outer
    with (
        patch.object(MilpRelaxationModel, "solve", return_value=None),
        patch(
            "discopt._relax.incremental_mccormick.IncrementalMcCormickLP",
            return_value=SimpleNamespace(ok=False),
        ) as build,
        patch.object(
            MccormickLPRelaxer, "solve_at_node", return_value=SimpleNamespace(lower_bound=None)
        ),
    ):
        solver._root_relaxation_lower_bound(model, *flat_variable_bounds(model), 5.0)
    build.assert_called_once()
    assert build.call_args.kwargs["deadline"] == expected


def test_aborted_lift_probe_declines_without_caching():
    model = _model()
    model._solve_deadline = 40.0
    relaxer = MccormickLPRelaxer(model, build_incremental=False)
    model._solve_deadline = 42.0  # The first incumbent extended the solve.
    with patch.object(
        uniform_relax,
        "build_uniform_relaxation",
        side_effect=[
            uniform_relax.RelaxationBuildAborted(),
            SimpleNamespace(composite_multivar_specs=[]),
        ],
    ) as probe:
        assert relaxer._model_has_composite_lift() is True
        assert probe.call_args.kwargs["abort_deadline"] == 42.0
        assert relaxer._model_has_composite_lift() is False


@pytest.mark.parametrize("stage", ["setup", "probe", "aborted_probe", "fast_lp"])
def test_optional_tightening_stops_before_either_lp(monkeypatch, stage):
    model = _model()
    now = [10.0]
    model._solve_deadline = 11.0
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC", "1")
    monkeypatch.setattr(solver.time, "perf_counter", lambda: now[0])

    def probe(*args, **kwargs):
        if stage != "fast_lp":
            now[0] = kwargs["abort_deadline"]
        if stage == "aborted_probe":
            raise uniform_relax.RelaxationBuildAborted()
        return SimpleNamespace(composite_multivar_specs=[])

    def fast_lp(*args, **kwargs):
        if stage == "fast_lp":
            now[0] = kwargs["deadline"]
        return None

    def setup(*args, **kwargs):
        if stage == "setup":
            now[0] = kwargs["deadline"]
            return SimpleNamespace(ok=False)
        monkeypatch.setattr(uniform_relax, "build_uniform_relaxation", probe)
        return SimpleNamespace(ok=True)

    monkeypatch.setattr(incremental_mccormick, "IncrementalMcCormickLP", setup)
    plain = MilpRelaxationResult(status="optimal", bound=-12.0)
    with (
        patch.object(MilpRelaxationModel, "solve", return_value=plain) as solve,
        patch.object(MccormickLPRelaxer, "_try_incremental_node", side_effect=fast_lp) as fast,
        patch.object(mccormick_lp, "build_milp_relaxation") as cold,
    ):
        bound = solver._root_relaxation_lower_bound(model, *flat_variable_bounds(model), 5.0)
    assert now[0] == 11.0 and bound == -12.0
    solve.assert_called_once()
    assert fast.call_count == int(stage == "fast_lp")
    cold.assert_not_called()


@pytest.mark.parametrize("built_at", [10.75, 11.0])
def test_optional_cold_build_and_lp_share_the_fallback_grant(monkeypatch, built_at):
    model = _model()
    now = [10.0]
    monkeypatch.setattr(solver.time, "perf_counter", lambda: now[0])
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC", "0")
    build = mccormick_lp.build_milp_relaxation
    deadlines = []
    grants = []

    def cold(*args, **kwargs):
        deadlines.append(kwargs["abort_deadline"])
        result = build(*args, **kwargs)
        now[0] = built_at
        return result

    def solve(self, **kwargs):
        if "gap_tolerance" in kwargs:
            now[0] = 10.25
            return MilpRelaxationResult(status="optimal", bound=-12.0)
        grants.append(kwargs["time_limit"])
        return MilpRelaxationResult(status="numerical")

    monkeypatch.setattr(mccormick_lp, "build_milp_relaxation", cold)
    monkeypatch.setattr(MilpRelaxationModel, "solve", solve)
    assert solver._root_relaxation_lower_bound(model, *flat_variable_bounds(model), 1.0) == -12.0
    assert deadlines == [11.0]
    assert grants == ([0.25] if built_at < 11.0 else [])


@pytest.mark.parametrize("conversion", [0.015625, 0.03125])
def test_cold_simplex_cannot_spend_the_node_floor(monkeypatch, conversion):
    import discopt._rust as backend
    import numpy as np
    from discopt.solvers import milp_simplex

    model = _model()
    model._solve_deadline = 11.0
    now = [10.0]
    monkeypatch.setattr(solver.time, "perf_counter", lambda: now[0])
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC", "0")
    monkeypatch.setenv("DISCOPT_LP_WARMSTART", "1")
    original = MilpRelaxationModel.solve
    marshal = milp_simplex._marshal_col_bounds
    grants = []

    def solve(self, **kwargs):
        if "gap_tolerance" in kwargs:
            now[0] = 11.0 - 0.03125
            return MilpRelaxationResult(status="optimal", bound=-12.0)
        return original(self, **kwargs)

    def convert(*args):
        now[0] += conversion
        return marshal(*args)

    def simplex(c, *args, time_limit_s):
        grants.append(time_limit_s)
        now[0] = 11.0
        return "iter_limit", np.zeros_like(c), 0.0, 0, None, None, None, None

    monkeypatch.setattr(MilpRelaxationModel, "solve", solve)
    monkeypatch.setattr(milp_simplex, "_marshal_col_bounds", convert)
    monkeypatch.setattr(backend, "solve_lp_warm_csc_py", simplex)
    monkeypatch.setattr(
        "discopt.solvers.lp_backend.get_milp_solver", lambda **k: pytest.fail("late retry")
    )
    bound = solver._root_relaxation_lower_bound(model, *flat_variable_bounds(model), 5.0)
    assert now[0] == 11.0 and bound >= -12.0
    assert grants == ([0.015625] if conversion < 0.03125 else [])


def test_first_separated_candidate_keeps_its_grace(monkeypatch):
    model = _model()
    now = [10.0]
    monkeypatch.setattr(solver.time, "perf_counter", lambda: now[0])
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC", "0")

    def plain(*args, **kwargs):
        now[0] = 11.0
        return MilpRelaxationResult(status="time_limit")

    with (
        patch.object(MilpRelaxationModel, "solve", plain),
        patch.object(
            MccormickLPRelaxer, "solve_at_node", return_value=SimpleNamespace(lower_bound=-12.0)
        ) as node,
    ):
        bound = solver._root_relaxation_lower_bound(model, *flat_variable_bounds(model), 1.0)
    assert bound == -12.0
    assert node.call_args.kwargs.get("abort_deadline") is None
    assert node.call_args.kwargs.get("round_deadline") is None
    assert node.call_args.kwargs["time_limit"] == solver._role2_budget(1.0)
