"""Real-extension regressions for final publication hooks."""
import sys
import hashlib
from pathlib import Path
import types
import pytest
import numpy as np
import discopt.modeling as dm
import discopt.modeling.core as core
from discopt._source_capture import _active_operation
from discopt import _rust as native
print("REVIEW_RUNTIME", {"python":sys.executable,"core":core.__file__,"DSO":native.__file__,"DSO_sha256":hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()})

def tiny_model():
    m = dm.Model()
    x = [m.integer(f"x{j}", lb=0, ub=1) for j in range(9)]
    for i in range(3):
        m.subject_to(x[3*i]+x[3*i+1]+x[3*i+2] == 1)
    expr = 0*x[0]
    for a,b,w in ((0,1,-2),(1,2,3)):
        for k in range(3):
            expr = expr + w*x[3*a+k]*x[3*b+k]
    m.minimize(expr)
    return m,x

@pytest.mark.parametrize("change", ["point", "closure", "wall_destructor"])
def test_native_capture_hook_cannot_invalidate_publication(monkeypatch, change):
    m,x=tiny_model()
    fired=[]
    class Mutator:
        def __del__(self):
            fired.append("destructor")
            x[0].ub=0
    original_class=type(core)
    class HookModule(original_class):
        def __getattribute__(self,name):
            # This hook must run before the final result/source checks.
            if name == "Model":
                op=_active_operation()
                if op is not None and op._label_results and not fired:
                    fired.append("hook")
                    result=op._label_results[0][0]
                    if change == "point":
                        value=next(iter(result.x.values()))
                        value[...] = 1.-float(value)
                    elif change == "closure":
                        result.root_bound=None
                    else:
                        result.wall_time=Mutator()
            return super().__getattribute__(name)
    monkeypatch.setattr(core,"__class__",HookModule)
    result=m.solve(time_limit=20,threads=1)
    print({"change":change,"events":fired,"status":result.status,
        "objective":result.objective,"bound":result.bound,"root_bound":result.root_bound,
        "cache_committed":m._last_solve_result is result,
        "point":None if result.x is None else [float(v) for v in result.x.values()],
        "source_first_ub":float(x[0].ub),"error":result.error})
    assert fired
    assert result.status != "optimal", "mutation during native capture escaped final publication"
    assert not result.gap_certified
    assert m._last_solve_result is None


def test_remaining_capture_edges_refuse_before_root_proof_storage():
    from discopt._source_capture import operation
    from discopt.modeling.core import SumOverExpression
    m=dm.Model();x=[m.integer(f'x{j}',lb=0,ub=1) for j in range(9)]
    for j in range(0,9,3):m.subject_to(x[j]+x[j+1]+x[j+2]==1)
    m.minimize(SumOverExpression([-x[c]*x[3+c] for c in range(3)]*425))
    phase='capture'
    with pytest.raises(RuntimeError,match='Budget'):
        with operation(m,20) as op:
            rep=op.repr
            assert rep.exact_affine(rep.objective_id()) is None
            assert rep.exact_diagonal() is None
            assert all(rep.exact_affine(r) is not None for r in rep.constraint_ids())
            phase='inventory'
            for _ in range(45):assert rep._label_inventory() is not None
            op.prepare_exact_label();phase='root'
            rep.exact_label_root(op._scope_depth)
            pytest.fail('numeric proof storage admitted without final capture edges')
    assert phase=='root'
    assert rep.exact_status()['refusal']=='Budget'


def test_total_wall_time_includes_native_preparation(monkeypatch):
    import time
    import discopt._source_capture as capture
    lookup=capture._active_operation;calls=[]
    def delayed_lookup():
        op=lookup()
        if op is not None and op._label_results:
            time.sleep(.05);calls.append(True)
        return op
    monkeypatch.setattr(capture,'_active_operation',delayed_lookup)
    m,_=tiny_model();r=m.solve(time_limit=20,threads=1)
    assert r.status=='optimal',r.error
    assert len(calls)==1 and r.wall_time>=.05
    assert r._exact_label_tuple_complete()


def test_publication_validator_frame_bounds():
    from discopt._source_capture import Operation
    for method in (core.SolveResult._validate_exact_label,core.SolveResult._exact_label_point,
                   core.SolveResult._exact_label_tuple_complete,core.SolveResult._withdraw_exact_label,
                   Operation.remaining_time):
        assert method.__code__.co_stacksize<=64
        assert method.__code__.co_nlocals<=32
