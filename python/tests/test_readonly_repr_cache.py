"""Representations share proof work within an operation and recapture afterward."""

import discopt.modeling as dm
import pytest
from discopt._repr_cache import readonly_model_repr
from discopt._source_capture import operation


def _model():
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=4)
    y = model.continuous("y", lb=0, ub=3)
    model.subject_to(x + y <= 3)
    model.minimize(x + 2 * y)
    return model


def test_standalone_calls_recapture_current_source(monkeypatch):
    from discopt import _rust

    real = _rust.model_to_repr
    captures = []

    def capture(*args, **kwargs):
        captures.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_rust, "model_to_repr", capture)
    model = _model()
    first = readonly_model_repr(model)
    model._constraints[0].rhs = 4.0
    second = readonly_model_repr(model)
    assert first is not second
    assert len(captures) == 2
    assert not first.exact_row(0, [4.0, 3.0])
    assert second.exact_row(0, [4.0, 3.0])


def test_same_operation_uses_one_capture_and_remaining_work(monkeypatch):
    from discopt import _rust

    real = _rust.model_to_repr
    captures = []

    def capture(*args, **kwargs):
        captures.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_rust, "model_to_repr", capture)
    model = _model()
    with operation(model) as op:
        first = readonly_model_repr(model)
        second = readonly_model_repr(model)
        assert first is second is op.repr
        assert len(captures) == 1
        before = first.exact_status()["ops"]
        other_wrapper = real(model)
        other_wrapper.exact_row_view(0)
        assert first.exact_status()["ops"] > before
        assert op.capture_count == 1


def test_array_parameter_and_builder_layouts_cannot_use_a_cache_fallback():
    from discopt import _rust

    model = _model()
    model.parameter("p", value=1.0)
    with pytest.raises(RuntimeError, match="Source"):
        readonly_model_repr(model)
    array = dm.Model()
    x = array.continuous("x", shape=(2,), lb=0, ub=1)
    array.minimize(dm.sum(x))
    with pytest.raises(RuntimeError, match="Source"):
        readonly_model_repr(array)
    with pytest.raises(RuntimeError, match="Source"):
        _rust.model_to_repr(_model(), _rust.PyModelBuilder())
