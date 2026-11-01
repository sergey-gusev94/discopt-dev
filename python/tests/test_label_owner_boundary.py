import pytest
import discopt._source_capture as capture
import discopt.modeling.core as core
from test_label_publication_regressions import tiny_model, stage_two_results

@pytest.mark.parametrize("loss", ["population", "owner"])
def test_label_original_owner_population_cannot_disappear(monkeypatch, loss):
    model, _ = tiny_model()
    clock = capture.time.perf_counter
    retained = []
    def hook():
        op = capture._active_operation()
        if op is not None and op._label_results and not retained:
            result = op._label_results[0][0]
            retained.append(result)
            a = next(iter(result.x.values()))
            a[...] = 1. - float(a)
            if loss == "population":
                op._label_results = []
                op._label_owned_results = ()
            else:
                capture._ACTIVE.set(None)
        return clock()
    monkeypatch.setattr(capture.time, "perf_counter", hook)
    result = model.solve(time_limit=20, threads=1)
    assert retained and retained[0] is result
    assert result.x is result.objective is result.bound is result.root_bound is None
    assert not result.gap_certified and model._last_solve_result is None

@pytest.mark.parametrize("change", ["bound", "point"])
def test_label_current_namespace_association(monkeypatch, change):
    model, _ = tiny_model()
    lookup = capture._active_operation
    validate = core.SolveResult._validate_exact_label
    phase = []; held = []
    def mark():
        op = lookup()
        if op is not None and op._label_results:
            phase.append(True)
        return op
    def after(result, op, proof):
        answer = validate(result, op, proof)
        if phase and not held:
            old = result.__dict__
            replacement = old.copy()
            if change == "bound":
                replacement["bound"] = 123.
            else:
                replacement["x"] = {k: a.copy() for k, a in old["x"].items()}
                a = next(iter(replacement["x"].values()))
                a[...] = 1. - float(a)
            held.append((result, old, replacement))
            object.__setattr__(result, "__dict__", replacement)
        return answer
    monkeypatch.setattr(capture, "_active_operation", mark)
    monkeypatch.setattr(core.SolveResult, "_validate_exact_label", after)
    result = model.solve(time_limit=20, threads=1)
    assert held and held[0][0] is result
    assert result.x is result.objective is result.bound is result.root_bound is None
    assert not result.gap_certified and model._last_solve_result is None

def test_label_later_validator_cannot_detach_earlier_namespace(monkeypatch):
    model, _ = tiny_model()
    lookup = capture._active_operation
    validate = core.SolveResult._validate_exact_label
    phase = []; changed = []; results = []
    def mark():
        op = lookup()
        if op is not None and op._label_results: phase.append(True)
        return op
    def after(result, op, proof):
        answer = validate(result, op, proof)
        if phase and result is results[-1] and not changed:
            d = results[0].__dict__.copy()
            d["bound"] = 123.
            object.__setattr__(results[0], "__dict__", d)
            changed.append(True)
        return answer
    monkeypatch.setattr(capture, "_active_operation", mark)
    monkeypatch.setattr(core.SolveResult, "_validate_exact_label", after)
    with pytest.raises((RuntimeError, ValueError)):
        with capture.operation(model, 20) as op:
            results = stage_two_results(op)
    assert changed
    assert all(r.x is r.objective is r.bound is r.root_bound is None and not r.gap_certified for r in results)
    assert model._last_solve_result is None

@pytest.mark.parametrize("change", ["namespace", "model", "representation"])
def test_label_current_owner_association(monkeypatch, change):
    model, _ = tiny_model()
    other, _ = tiny_model()
    lookup = capture._active_operation
    validate = core.SolveResult._validate_exact_label
    phase = []; changed = []
    def mark():
        op = lookup()
        if op is not None and op._label_results: phase.append(True)
        return op
    def after(result, op, proof):
        answer = validate(result, op, proof)
        if phase and not changed:
            changed.append(result)
            if change == "namespace":
                object.__setattr__(op, "__dict__", op.__dict__.copy())
            elif change == "model":
                op.model = other
            else:
                op.repr = object()
        return answer
    monkeypatch.setattr(capture, "_active_operation", mark)
    monkeypatch.setattr(core.SolveResult, "_validate_exact_label", after)
    result = model.solve(time_limit=20, threads=1)
    assert changed and changed[0] is result
    assert result.x is result.objective is result.bound is result.root_bound is None
    assert not result.gap_certified and model._last_solve_result is None
