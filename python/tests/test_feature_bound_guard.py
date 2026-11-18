"""The strict final check of feature bounds against the final incumbent of a solve."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling.core import SolveResult
from discopt.solvers import _publication


def _model(sense="min", lb=0.0):
    m = dm.Model()
    x = m.continuous("x", lb=lb, ub=lb + 1)
    (m.minimize if sense == "min" else m.maximize)(x)
    return m


@pytest.fixture
def record():
    _publication.open_feature_bounds()
    yield
    _publication.close_feature_bounds()


@pytest.mark.parametrize("sense", ["min", "max"])
def test_a_crossing_feature_bound_withdraws_what_rests_on_it(record, sense):
    sign = 1 if sense == "min" else -1
    m = _model(sense)
    past = sign * np.nextafter(1.0, 2.0)
    _publication.record_feature_bound("bad", past, m)
    _publication.record_feature_bound("ok", sign * 0.5, m)
    result = SolveResult(status="optimal", objective=sign * 1.0, bound=past, x=None)
    result.root_bound = past
    assert _publication.check_feature_bounds(m, result) == ["bad"]
    assert result.bound is None and not result.bound_valid and result.bound_source is None
    assert result.root_bound is None and result.status == "feasible"
    assert result.solver_stats["certificate/feature_bound_crossing"] == "bad"
    # An independent bound below the crossing value stays; the crossing is reported.
    kept = SolveResult(status="optimal", objective=sign * 1.0, bound=sign * 1.0, x=None)
    assert _publication.check_feature_bounds(m, kept) == ["bad"]
    assert kept.bound == sign * 1.0 and kept.status == "optimal"


def test_records_of_another_problem_are_not_compared(record):
    m, other = _model(), _model(lb=5.0)
    _publication.record_feature_bound("elsewhere", 5.0, other)
    result = SolveResult(status="optimal", objective=0.0, bound=0.0, x=None)
    assert _publication.check_feature_bounds(m, result) == []
    assert result.bound == 0.0


def test_the_checked_price_replaces_a_stale_reported_objective(record):
    m = _model(lb=1.0)
    stale = float(np.nextafter(1.0, 2.0))
    _publication.record_feature_bound("floor", stale, m)
    # The reported objective equals the floor; the native price at x = 1 is 1.
    result = SolveResult(status="optimal", objective=stale, bound=stale, x={"x": np.array(1.0)})
    assert _publication.check_feature_bounds(m, result) == ["floor"]
    assert result.bound is None


def test_a_record_outside_a_solve_is_dropped():
    _publication.close_feature_bounds()
    _publication.record_feature_bound("outside", 1.0, _model())
    assert _publication._feature_bounds().get() is None


def test_the_outermost_solve_checks_a_bound_installed_inside(monkeypatch):
    import discopt.solver as solver

    m = _model()
    original = solver.solve_model

    def solve_model(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        # A feature installs a floor above what a later step finds.
        _publication.record_feature_bound("stub-feature", 0.5, m)
        result._set_bound(0.5, valid=True, source="root_relaxation")
        return result

    monkeypatch.setattr(solver, "solve_model", solve_model)
    result = m.solve(time_limit=10, threads=1)
    assert result.objective == pytest.approx(0.0, abs=1e-9)
    assert result.solver_stats["certificate/feature_bound_crossing"] == "stub-feature"
    assert result.bound is None and result.status == "feasible"
    assert _publication._feature_bounds().get() is None
    monkeypatch.setattr(solver, "solve_model", original)
    plain = m.solve(time_limit=10, threads=1)
    assert "certificate/feature_bound_crossing" not in (plain.solver_stats or {})
    assert plain.status == "optimal"


def test_a_bound_a_finish_hook_installs_after_the_body_is_checked(monkeypatch):
    from discopt import _dissection_layouts_entry as entry

    m = _model()
    finish = entry.finish

    def late(model, result):
        result = finish(model, result)
        # The hook a dissection-layouts floor uses, after Model.solve's body.
        result._set_bound(0.5, valid=True, source="root_relaxation")
        _publication.record_feature_bound("late-hook", 0.5, model)
        return result

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setattr(entry, "finish", late)
    result = m.solve(time_limit=10, threads=1)
    assert result.solver_stats["certificate/feature_bound_crossing"] == "late-hook"
    assert result.bound is None and result.status == "feasible"


def test_a_failed_solve_closes_the_record():
    m = _model()
    with pytest.raises(ValueError):
        m.solve(time_limit=float("nan"))
    assert _publication._feature_bounds().get() is None
