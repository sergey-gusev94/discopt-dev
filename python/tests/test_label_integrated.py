"""Current real-extension/result/Operation regressions; constructed models only."""
import dataclasses
import gc
import sys
import pytest
import numpy as np
import discopt.modeling as dm
from discopt import _rust as native
from discopt._source_capture import operation, Operation
from discopt._certified_views import SourceRefusal
from discopt.modeling.core import SolveResult
from test_label_root_proof import model


def assert_closed(r, value=-2):
    assert r.status == 'optimal', r.error
    assert r.objective == r.bound == r.root_bound == value
    assert r.bound_source == 'exact_label' and r.bound_valid and r.gap_certified
    assert r.gap == r.root_gap == 0 and r.termination == 'gap'
    assert r.node_count == r.mip_count == 0 and 0 <= r.root_time <= r.wall_time
    assert r.constraint_duals is r.kkt is r.solve_report is None
    assert r._exact_label_tuple_complete()


def test_ordinary_real_type_exact_objective_and_approximate_bypass(monkeypatch):
    m, _ = model()
    import discopt._certified_solve as dispatch
    def forbidden(*args): raise AssertionError('approximate result route entered')
    monkeypatch.setattr(dispatch, '_flat_result', forbidden)
    r = m.solve(time_limit=20, threads=1)
    assert_closed(r)
    assert m._last_solve_result is r
    assert len(r.x) == 9 and all(type(v) is np.ndarray and v.shape == () for v in r.x.values())


@pytest.mark.parametrize('field,value', [('bound',None),('bound_valid',False),('root_bound',None),
    ('root_gap',None),('gap_certified',False),('termination',None),('node_count',1),('root_time',None),
    ('mip_count',1),('gap',None),('bound_source',None),('status','feasible'),
    ('wall_time',None),('constraint_duals',{}),('bound_duals_lower',{}),
    ('bound_duals_upper',{}),('kkt',{}),('solve_report',{}),('pounce_qp_iterate',{}),
    ('infeasibility_certificate',{}),('convex_fast_path',True),('nlp_bb',True),
    ('error','normalized loss'),('algorithm_route','withdrawn')])
def test_whole_tuple_normalization_withdrawal(monkeypatch, field, value):
    original = SolveResult.__post_init__
    def normalized(self, proof=None):
        original(self, proof)
        if proof is not None: setattr(self, field, value)
    monkeypatch.setattr(SolveResult, '__post_init__', normalized)
    m, _ = model(); r = m.solve(time_limit=20, threads=1)
    assert r.status == 'feasible', r.error
    assert r.objective == -2 and r.x is not None
    assert r.bound is r.root_bound is r.root_gap is r.root_time is r.gap is None
    assert not r.bound_valid and not r.gap_certified and r.bound_source is r.termination is None


def test_raw_tags_setters_and_replace_cannot_install():
    with pytest.raises(ValueError): SolveResult(bound_source='exact_label', status='optimal')
    m, _ = model(); r=m.solve(time_limit=20,threads=1); assert_closed(r)
    with pytest.raises(ValueError): dataclasses.replace(r)
    with pytest.raises(ValueError): r._set_bound(-2, valid=True, source='exact_label')
    assert not r.bound_valid and r.root_bound is None and r.status == 'error'


def test_nested_commit_and_enclosing_exception_same_object():
    m, _ = model()
    with pytest.raises(ValueError, match='outer'):
        with operation(m,20):
            r=m.solve(time_limit=20,threads=1);assert_closed(r)
            assert m._last_solve_result is None
            raise ValueError('outer')
    assert r.status=='error' and r.x is r.objective is r.bound is None
    assert m._last_solve_result is None


def test_nested_success_and_mutation_after_intermediate_publication():
    m,x=model()
    with pytest.raises(SourceRefusal):
        with operation(m,20):
            r=m.solve(time_limit=20,threads=1);assert_closed(r)
            x[0].ub=0
    assert r.x is r.objective is r.bound is None and m._last_solve_result is None


def test_late_new_scope_fails_closed_before_publication():
    m,_=model()
    with pytest.raises(SourceRefusal,match='additional publication scope'):
        with operation(m,20):
            r=m.solve(time_limit=20,threads=1)
            with operation(m,20): pass
    assert r.x is r.objective is r.bound is None and m._last_solve_result is None


def test_multiple_results_same_owner_all_withdraw():
    import time
    m,_=model()
    with pytest.raises(ValueError):
        with operation(m,20) as op:
            op.prepare_exact_label();p=op.repr.exact_label_root(op._scope_depth)
            value,point=p.export(op.repr)
            results=[]
            for _ in range(2):
                r=SolveResult._from_exact_label_root(op,p,value,point,time.perf_counter())
                op.stage_exact_label(r,p,time.perf_counter());results.append(r)
            op.publish()
            raise ValueError('outer')
    assert all(r.x is r.objective is r.bound is None for r in results)
    assert m._last_solve_result is None


def test_actual_expiry_withdraws_staged_result():
    m,_=model()
    with pytest.raises(RuntimeError,match='Budget'):
        with operation(m,20) as op:
            r=m.solve(time_limit=20,threads=1)
            op.repr.begin_exact(0)
    assert r.x is r.objective is r.bound is None
    assert m._last_solve_result is None


def test_prepublication_destructor_mutation_is_caught(monkeypatch):
    m,x=model();original=Operation._publish_labels
    class Mutator:
        def __del__(self): x[0].ub=0
    def publish(op, *, final):
        op._label_results[0][0].wall_time=Mutator()
        return original(op,final=final)
    monkeypatch.setattr(Operation,'_publish_labels',publish)
    r=m.solve(time_limit=20,threads=1)
    assert r.status=='error' and r.x is r.objective is r.bound is None
    assert m._last_solve_result is None


def test_pinned_python_numpy_capacity_bounds():
    assert sys.maxsize == 2**63-1
    assert sys.getsizeof(np.asarray(1.,dtype=np.float64)) <= 256
    assert len(dataclasses.fields(SolveResult)) <= 160
    assert sys.getsizeof(SolveResult(status='error')) + sys.getsizeof(SolveResult(status='error').__dict__) <= 160*128
    for n in (0,1,9,48,256):
        assert sys.getsizeof([0.]*n) <= 64 + 16*n
        assert sys.getsizeof({str(j):None for j in range(n)}) <= 256 + 128*n
    assert sys.getsizeof(1.) <= 32
    for text in ('x'*256,'\U0001f600'*64):
        assert sys.getsizeof(text) <= 128+4*len(text.encode('utf8'))


def test_unchanged_constructed_affine_and_diagonal_routes():
    m=dm.Model();x=m.continuous('x',lb=0,ub=1);m.minimize(2*x)
    r=m.solve(time_limit=20,threads=1)
    assert r.status=='optimal' and r.objective==0 and r.bound_source!='exact_label'
    m=dm.Model();x=m.continuous('x',lb=0,ub=1);m.minimize(x*x-x)
    r=m.solve(time_limit=20,threads=1)
    assert r.status=='optimal' and abs(r.objective+.25)<1e-12 and r.bound_source!='exact_label'


def test_late_public_point_mutation_during_clock_is_rechecked(monkeypatch):
    import discopt._source_capture as capture
    m,_=model();real_clock=capture.time.perf_counter
    def clock():
        op=capture._active_operation()
        if op and op._label_results:
            r=op._label_results[0][0]
            if r.x is not None:
                v=next(iter(r.x.values()))
                v[...] = 1. - float(v)
        return real_clock()
    monkeypatch.setattr(capture.time,'perf_counter',clock)
    r=m.solve(time_limit=20,threads=1)
    assert r.status=='error' and r.x is r.objective is r.bound is None
    assert m._last_solve_result is None


def test_scope_cost_metadata_cannot_understate_actual_enclosing_scopes():
    m,_=model()
    with pytest.raises(RuntimeError,match='Source'):
        with operation(m,20) as op:
            with operation(m,20):
                op.repr.exact_label_root(1)
    assert op.repr.exact_status()['refusal']=='Source'


def test_caller_final_flag_cannot_commit_inside_existing_nested_scope():
    m,_=model()
    with pytest.raises(RuntimeError,match='Source'):
        with operation(m,20) as op:
            with operation(m,20):
                r=m.solve(time_limit=20,threads=1);assert_closed(r)
                op.publish(final=True)
    assert r.x is r.objective is r.bound is None and m._last_solve_result is None
