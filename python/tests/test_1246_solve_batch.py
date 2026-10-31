"""Local batch dispatch and explicit refusal of copied-source certificates."""

import discopt.modeling as dm
import pytest
from discopt._certified_views import SourceRefusal
from discopt._source_capture import operation
from discopt.modeling.core import SolveResult

pytestmark = [pytest.mark.smoke]


def _model(name):
    model = dm.Model(name)
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x)
    return model


def test_serial_results_keep_order_and_the_original_local_objects(monkeypatch):
    models = [_model("first"), _model("second")]
    results = [
        SolveResult(status="feasible", bound_valid=False, gap_certified=False) for _ in models
    ]
    calls = []

    def solve(model, **kwargs):
        calls.append((model, kwargs))
        return results[models.index(model)]

    monkeypatch.setattr(dm.Model, "solve", solve)
    assert dm.solve_batch(iter(models), workers=1, time_limit=3) == results
    assert calls == [(models[0], {"time_limit": 3}), (models[1], {"time_limit": 3})]


def test_serial_failure_does_not_abort_later_models_or_certify_an_error(monkeypatch):
    models = [_model("broken"), _model("healthy")]
    healthy = SolveResult(status="feasible", bound_valid=False, gap_certified=False)

    def solve(model, **kwargs):
        if model is models[0]:
            raise ValueError("deliberate failure")
        return healthy

    monkeypatch.setattr(dm.Model, "solve", solve)
    results = dm.solve_batch(models)
    assert results[0].status == "error" and "deliberate failure" in results[0].error
    assert not results[0].bound_valid and not results[0].gap_certified
    assert results[0].bound is None and results[0].x is None
    assert results[1] is healthy


def test_parallel_refuses_before_serialization_or_solve_and_latches(monkeypatch):
    models = [_model("first"), _model("second")]

    def never(*args, **kwargs):
        raise AssertionError("unqualified parallel branch reached source or backend work")

    monkeypatch.setattr(dm, "dumps", never)
    monkeypatch.setattr(dm.Model, "solve", never)
    with pytest.raises(SourceRefusal):
        dm.solve_batch(models, workers=2)
    with pytest.raises(SourceRefusal):
        with operation(models[0]) as op:
            with pytest.raises(SourceRefusal):
                dm.solve_batch(models, workers=2)
            op.publish()
    assert float(models[0]._variables[0].lb) == 0.0


def test_singleton_keeps_the_local_route_when_workers_are_requested(monkeypatch):
    model = _model("single")
    result = SolveResult(status="feasible", bound_valid=False, gap_certified=False)
    calls = []

    def solve(local, **kwargs):
        calls.append(local)
        return result

    monkeypatch.setattr(dm.Model, "solve", solve)
    assert dm.solve_batch([model], workers=4) == [result]
    assert calls == [model]


def test_batch_argument_and_stream_validation():
    model = _model("input")
    with pytest.raises(ValueError, match="positive int"):
        dm.solve_batch([model], workers=0)
    with pytest.raises(TypeError, match="expected a Model"):
        dm.solve_batch([model, "not a model"])
    with pytest.raises(ValueError, match="stream=True"):
        dm.solve_batch([model], stream=True)


def test_empty_batch_has_no_worker_or_solve():
    assert dm.solve_batch([], workers=4) == []
