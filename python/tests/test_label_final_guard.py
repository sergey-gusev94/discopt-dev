"""Fresh closure-review constructed models only; no NL/corpus operations."""
import json
import pytest
import discopt.modeling as dm
import discopt.modeling.core as core
import discopt._source_capture as capture

def model():
    m=dm.Model()
    x=[m.integer(f'x{j}',lb=0,ub=1) for j in range(9)]
    for j in range(0,9,3): m.subject_to(x[j]+x[j+1]+x[j+2]==1)
    m.minimize(core.SumOverExpression([-x[c]*x[3+c] for c in range(3)]))
    return m

def test_final_image_checks_reject_replaced_key_before_lookup_hooks(monkeypatch):
    """A same-value replacement key must not turn final native lookup into Python."""
    m=model()
    validate=core.SolveResult._validate_exact_label
    lookup=capture._active_operation
    native_phase=[];events=[];candidates=[]
    def mark_native():
        op=lookup()
        if op and op._label_results: native_phase.append(True)
        return op
    class HookKey(str):
        __hash__=str.__hash__
        def __eq__(self,other):
            if str.__eq__(self,other):
                events.append('key equality')
                # The image loop has already checked this earlier dictionary slot.
                candidates[0].bound=123.
                return True
            return False
    def after_validation(self,op,proof):
        result=validate(self,op,proof)
        if native_phase and not candidates:
            candidates.append(self)
            d=object.__getattribute__(self,'__dict__')
            value=d.pop('wall_time')
            d[HookKey('wall_time')]=value
            events.append('same-value key replacement')
        return result
    monkeypatch.setattr(capture,'_active_operation',mark_native)
    monkeypatch.setattr(core.SolveResult,'_validate_exact_label',after_validation)
    r=m.solve(time_limit=20,threads=1)
    observed={k:getattr(r,k) for k in ('status','objective','bound','root_bound','gap','bound_valid','gap_certified','error')}
    observed.update(events=events,cached=m._last_solve_result is r,tuple_complete=r._exact_label_tuple_complete(),
                    nonexact_result_keys=[str(k) for k in r.__dict__ if type(k) is not str])
    print('FINAL_KEY_IMAGE='+json.dumps(observed,sort_keys=True))
    assert candidates and events
    assert not (r.status=='optimal' and r.gap_certified and r.bound!=r.objective), observed
    assert m._last_solve_result is None, observed
    assert r.x is r.objective is r.bound is r.root_bound is None
    assert all(type(key) is str for key in r.__dict__)
    assert 'key equality' not in events


"""Reviewer B closure tests: constructed inputs only, no NL load."""
import json
import pytest
import discopt.modeling.core as core
import discopt._source_capture as capture
from test_label_publication_regressions import tiny_model, stage_two_results


def test_label_native_import_cannot_drop_staged_candidate(monkeypatch):
    m, _ = tiny_model()
    events=[];held=[]
    original_class=type(core)
    class HookModule(original_class):
        def __getattribute__(self,name):
            if name=='Model':
                op=capture._active_operation()
                if op is not None and op._label_results and not events:
                    result=op._label_results[0][0]
                    held.append(result)
                    a=next(iter(result.x.values()))
                    a[...] = 1.-float(a)
                    op._label_results.clear()
                    events.append('public point changed; stage list cleared during prepared Model lookup')
            return super().__getattribute__(name)
    monkeypatch.setattr(core,'__class__',HookModule)
    r=m.solve(time_limit=20,threads=1)
    print('STAGE_DROP='+json.dumps({'events':events,'same_object':bool(held and r is held[0]),
       'status':r.status,'objective':r.objective,'bound':r.bound,'root_bound':r.root_bound,
       'gap_certified':r.gap_certified,'tuple_complete':r._exact_label_tuple_complete(),
       'point':None if r.x is None else [float(a) for a in r.x.values()],
       'cache_committed':m._last_solve_result is r,'error':r.error}))
    assert events
    assert not r.gap_certified, 'stage removal bypassed final original-point validation'


def test_label_native_stage_identity_failure_withdraws_removed_object(monkeypatch):
    m,x=tiny_model();phase=[];events=[];results=[]
    with pytest.raises(RuntimeError,match='Source'):
        with capture.operation(m,20) as op:
            results=stage_two_results(op)
            lookup=capture._active_operation
            validate=core.SolveResult._validate_exact_label
            def mark_native():
                active=lookup()
                if active is op and op._label_results:phase.append(True)
                return active
            def later(self,owner,proof):
                outcome=validate(self,owner,proof)
                if phase and self is results[-1] and not events:
                    op._label_results.pop(0)
                    # Make the removed result infeasible for the current original.
                    selected=next(j for j,a in enumerate(results[0].x.values()) if float(a)==1.)
                    x[selected].ub=0.
                    events.append('earlier stage removed; original source changed')
                return outcome
            monkeypatch.setattr(capture,'_active_operation',mark_native)
            monkeypatch.setattr(core.SolveResult,'_validate_exact_label',later)
    print('STAGE_WITHDRAW='+json.dumps({'events':events,'results':[{
       'status':r.status,'objective':r.objective,'bound':r.bound,'gap_certified':r.gap_certified,
       'has_point':r.x is not None} for r in results],'cache_none':m._last_solve_result is None}))
    assert events
    assert all(r.x is r.objective is r.bound is None for r in results), 'removed staged result escaped whole-operation withdrawal'


@pytest.mark.parametrize('field', ['_label_results', '_label_owned_results', 'both'])
def test_rebound_stage_population_is_retained_for_withdrawal(monkeypatch,field):
    m,_=tiny_model();events=[];held=[]
    original=type(core)
    class HookModule(original):
        def __getattribute__(self,name):
            if name=='Model':
                op=capture._active_operation()
                if op and op._label_results and not events:
                    r=op._label_results[0][0];held.append(r)
                    if field in ('_label_results','both'):op._label_results=[]
                    if field in ('_label_owned_results','both'):op._label_owned_results=()
                    events.append(True)
            return super().__getattribute__(name)
    monkeypatch.setattr(core,'__class__',HookModule)
    r=m.solve(time_limit=20,threads=1)
    assert events and held[0] is r
    assert r.status=='error' and not r.gap_certified
    assert r.x is r.objective is r.bound is r.root_bound is None
    assert m._last_solve_result is None
