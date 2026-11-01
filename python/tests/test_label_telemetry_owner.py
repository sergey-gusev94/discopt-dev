"""Source-review reproducer authored AFTER slot50; deliberately NOT EXECUTED.

This preserves the exact original validator and native proof. It gives the
post-construction statistics replacement a bounded destructor, at the same
validator-wrapper threat boundary as the authorized regression tests.
"""
import discopt._source_capture as capture
import discopt.modeling.core as core
from test_label_publication_regressions import tiny_model

def test_label_prepublication_telemetry_cannot_erase_original_population(monkeypatch):
    model, _ = tiny_model()
    real = core.SolveResult._validate_exact_label
    calls = []
    held = []
    class OldStats(dict):
        def __del__(self):
            op = capture._active_operation()
            if op is not None and op._label_results and not held:
                result = op._label_results[0][0]
                held.append(result)
                a = next(iter(result.x.values()))
                a[...] = 1.0 - float(a)
                op._label_results = []
                op._label_owned_results = ()
    def after(result, op, proof):
        answer = real(result, op, proof)
        # __post_init__ invokes the real validator twice. The factory's earlier
        # proof.validate is native and is not this Python method.
        calls.append(result)
        if len(calls) == 2:
            result.solver_stats = OldStats(result.solver_stats)
        return answer
    monkeypatch.setattr(core.SolveResult, '_validate_exact_label', after)
    result = model.solve(time_limit=20, threads=1)
    assert held and held[0] is result
    # Fail-closed contract. Static control-flow predicts these assertions fail;
    # no execution result is claimed for this retained fixture.
    assert result.x is result.objective is result.bound is result.root_bound is None
    assert not result.gap_certified
    assert model._last_solve_result is None
