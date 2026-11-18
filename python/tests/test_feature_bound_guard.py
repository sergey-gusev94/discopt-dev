"""The strict final check of feature bounds against the final incumbent of a solve."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling.core import SolveResult
from discopt.solvers import _publication


def _model(sense="min"):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    (m.minimize if sense == "min" else m.maximize)(x)
    return m


@pytest.mark.parametrize("sense", ["min", "max"])
def test_a_feature_bound_past_the_final_incumbent_withdraws_the_certificate(sense):
    sign = 1 if sense == "min" else -1
    m = _model(sense)
    result = SolveResult(status="optimal", objective=sign * 1.0, bound=sign * 1.0, x=None)
    # Any amount past the incumbent: no slack.
    past = np.nextafter(1.0, 2.0)
    crossed = _publication.withhold_crossed_feature_bounds(
        m, result, [("ok", sign * 0.5), ("bad", sign * past)]
    )
    assert crossed == ["bad"]
    assert result.bound is None and not result.bound_valid and result.bound_source is None
    assert result.status == "feasible" and not result.gap_certified
    assert result.solver_stats["certificate/feature_bound_crossing"] == "bad"
    kept = SolveResult(status="optimal", objective=sign * 1.0, bound=sign * 1.0, x=None)
    assert _publication.withhold_crossed_feature_bounds(m, kept, [("ok", sign * 1.0)]) == []
    assert kept.bound == sign * 1.0 and kept.status == "optimal"


def test_the_outermost_solve_compares_a_bound_a_feature_installed_inside(monkeypatch):
    import discopt.solver as solver

    m = _model()
    original = solver.solve_model

    def solve_model(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        # A feature installs a floor above what a later step finds.
        _publication.record_feature_bound("stub-feature", 0.5)
        return result

    monkeypatch.setattr(solver, "solve_model", solve_model)
    result = m.solve(time_limit=10, threads=1)
    assert result.objective == pytest.approx(0.0, abs=1e-9)
    assert result.solver_stats["certificate/feature_bound_crossing"] == "stub-feature"
    assert result.bound is None and result.status == "feasible"
    # Outside a solve nothing is recorded, and an ordinary solve is unchanged.
    _publication.record_feature_bound("stub-feature", 0.5)
    monkeypatch.setattr(solver, "solve_model", original)
    plain = m.solve(time_limit=10, threads=1)
    assert "certificate/feature_bound_crossing" not in (plain.solver_stats or {})
    assert plain.status == "optimal"
