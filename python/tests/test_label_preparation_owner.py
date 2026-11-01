"""Reviewer A constructed challenge; preserve native proof and real methods."""
import gc
import json
import pytest
import discopt._source_capture as capture
from test_label_publication_regressions import tiny_model, stage_two_results

@pytest.mark.parametrize("attribute", ["isenabled", "disable"])
def test_label_preparation_exception_withdraws_original_population(monkeypatch, attribute):
    model, variables = tiny_model()
    results = []
    events = []
    original_class = type(gc)
    class GcModule(original_class):
        def __getattribute__(self, name):
            if name == attribute:
                op = capture._active_operation()
                if op is not None and len(op._label_results) == 2 and not events:
                    events.append(name)
                    # Change only current public state and the live population.
                    # Keep the real proof, owner, model source and implementations.
                    first = next(iter(results[0].x.values()))
                    first[...] = 1.0 - float(first)
                    op._label_results = []
                    op._label_owned_results = ()
                    raise RuntimeError("exact-affine: Source during GC preparation")
            return super().__getattribute__(name)
    with pytest.raises(RuntimeError, match="Source during GC preparation"):
        with capture.operation(model, 20) as op:
            results = stage_two_results(op)
            monkeypatch.setattr(gc, "__class__", GcModule)
    observed = {
        "attribute": attribute, "events": events, "cache_none": model._last_solve_result is None,
        "results": [
            {"status": r.status, "objective": r.objective, "bound": r.bound,
             "root_bound": r.root_bound, "bound_valid": r.bound_valid,
             "gap_certified": r.gap_certified, "tuple_complete": r._exact_label_tuple_complete(),
             "point": None if r.x is None else [float(a) for a in r.x.values()]}
            for r in results
        ],
        "current_population": len(op._label_owned_results),
        "owner_failure": op._failure,
        "source_unchanged": all(float(v.lb) == 0.0 and float(v.ub) == 1.0 for v in variables),
    }
    print("REVIEW_PREPARATION=" + json.dumps(observed, sort_keys=True))
    assert events == [attribute] and len(results) == 2
    assert all(
        r.x is r.objective is r.bound is r.root_bound is None and not r.gap_certified
        for r in results
    ), observed
    assert model._last_solve_result is None
