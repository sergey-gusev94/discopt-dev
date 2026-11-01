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


@pytest.mark.parametrize('field,value', [('bound',1.),('root_bound',1.),('gap_certified',False)])
def test_late_clock_tuple_change_cannot_publish_closure(monkeypatch,field,value):
    import discopt._source_capture as capture
    m,_=tiny_model();clock=capture.time.perf_counter;changed=[]
    def hook():
        op=capture._active_operation()
        if op and op._label_results and not changed:
            setattr(op._label_results[0][0],field,value);changed.append(True)
        return clock()
    monkeypatch.setattr(capture.time,'perf_counter',hook)
    r=m.solve(time_limit=20,threads=1)
    assert changed and (r.status!='optimal' or r._exact_label_tuple_complete())
    assert not r.gap_certified


def stage_two_results(op):
    import time
    op.prepare_exact_label();proof=op.repr.exact_label_root(op._scope_depth)
    value,point=proof.export(op.repr);results=[]
    for _ in range(2):
        start=time.perf_counter()
        r=core.SolveResult._from_exact_label_root(op,proof,value,point,start)
        op.stage_exact_label(r,proof,start);results.append(r)
    return results


def test_multiple_result_success_commits_only_final_candidate():
    from discopt._source_capture import operation
    m,_=tiny_model()
    with operation(m,20) as op:
        results=stage_two_results(op)
        assert m._last_solve_result is None
    assert m._last_solve_result is results[-1]
    assert all(r._exact_label_tuple_complete() for r in results)


def test_later_native_validator_cannot_change_earlier_candidate(monkeypatch):
    import discopt._source_capture as capture
    m,_=tiny_model();phase=[];changed=[]
    with pytest.raises(RuntimeError,match='Source'):
        with capture.operation(m,20) as op:
            results=stage_two_results(op)
            lookup=capture._active_operation
            validate=core.SolveResult._validate_exact_label
            def mark_native():
                active=lookup()
                if active is op and active._label_results:phase.append(True)
                return active
            def later(self,owner,proof):
                result=validate(self,owner,proof)
                if phase and self is results[-1] and not changed:
                    results[0].bound=1.;changed.append(True)
                return result
            monkeypatch.setattr(capture,'_active_operation',mark_native)
            monkeypatch.setattr(core.SolveResult,'_validate_exact_label',later)
    assert changed
    assert all(r.x is r.objective is r.bound is None for r in results)
    assert m._last_solve_result is None


def test_post_clock_validation_time_is_included(monkeypatch):
 import time
 import discopt._source_capture as capture
 clock=capture.time.perf_counter;validate=core.SolveResult._validate_exact_label
 seen=[];delays=[]
 def anchor():
  op=capture._active_operation()
  if op and op._label_results:seen.append(True)
  return clock()
 def delayed(self,op,proof):
  result=validate(self,op,proof)
  if seen and not delays:
   time.sleep(.05);delays.append(True)
  return result
 monkeypatch.setattr(capture.time,"perf_counter",anchor)
 monkeypatch.setattr(core.SolveResult,"_validate_exact_label",delayed)
 m,_=tiny_model();r=m.solve(time_limit=20,threads=1)
 assert r.status=="optimal",r.error
 assert len(delays)==1
 assert r.wall_time>=.05, r.wall_time
