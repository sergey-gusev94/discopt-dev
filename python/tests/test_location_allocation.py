"""Observable certificate, refusal and source-preservation contracts."""
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from fractions import Fraction as Q
from types import SimpleNamespace

import numpy as np
import pytest
import discopt.modeling as dm
from discopt._relax import location_allocation as la


def example(*, single=True, summed=False, points=(0., .1, .7), weights=(.3, 2.1, .8)):
    m = dm.Model()
    k = 2
    y = [m.continuous(f'y{i}', lb=0, ub=1) for i in range(k)]
    b = [[m.binary(f'b{c}_{j}') if single else m.continuous(f'b{c}_{j}', lb=0, ub=1)
          for j in range(k)] for c in range(len(points))]
    vs, ts, ds, os_ = [], [], [], []
    for c, (a, weight) in enumerate(zip(points, weights)):
        m.subject_to(sum(b[c]) == 1)
        cc, tt, dd = [], [], []
        for j in range(k):
            t = m.continuous(f't{c}_{j}', lb=0, ub=1)
            d = m.continuous(f'd{c}_{j}', lb=0, ub=1)
            m.subject_to(t >= y[j]-a)
            m.subject_to(t >= a-y[j])
            m.subject_to(d == t)
            tt.append(t); dd.append(d)
            if not summed:
                o = m.continuous(f'o{c}_{j}', lb=0, ub=10)
                m.subject_to(o >= weight*b[c][j]*d);cc.append(o)
        v = m.continuous(f'v{c}', lb=0, ub=10)
        if summed:
            o = m.continuous(f'o{c}', lb=0, ub=10)
            m.subject_to(o >= sum(weight*b[c][j]*dd[j] for j in range(k)));cc=[o]
        for o in cc:m.subject_to(v >= o)
        vs.append(v);ts.append(tt);ds.append(dd);os_.append(cc)
    for j in range(k):m.subject_to(sum(b[c][j] for c in range(len(points))) <= len(points))
    m.minimize(sum(vs))
    return m, (y,b,ts,ds,os_,vs)


def recognize(m):
    w=la.Work(30)
    d=la.capture(m,w)
    return la.Structure(d,w)


def test_float_minimum_with_inexact_products_and_exact_oracle():
    m,_=example()
    s=recognize(m);s.work.stage(50_000_000)
    capacity,error=s.allowance();base,member,loads,allowed=la.floor(s,capacity)
    s.work.stage(500_000_000)
    minimum,winner=la.partition_search(s,member,loads,allowed,capacity)
    x,value=s.witness(*winner)
    assert Q(minimum) <= value
    assert 0 <= value-Q(minimum) <= Q(1,10**12)
    assert any(Q(float(a*b)) != Q(a)*Q(b) for a,b in [(.3,.1),(2.1,.7)])
    from discopt.validation.feasibility import verify_point
    native=verify_point(m,x,with_objective=True)
    assert native.ok
    assert la.precision_certificate(minimum,value,native.objective,None,1e-6,1e-4) <= float(value)


def test_zero_base_weight_refuses_paid_weight_certificate():
    m,_=example()
    s=recognize(m)
    z=m.binary('scenario')
    for c in range(s.n):
        w=m.continuous(f'weight{c}',lb=0,ub=1)
        m.subject_to(w >= z)
        for b in s.b[c]:
            cr,o,*_=s.costs[b]
            delta=s.distance[c,s.cols[b][1]][0]
            m._constraints[cr]=s.data.variables[o] >= float(s.gamma[c])*w*s.data.variables[b]*s.data.variables[delta]
    m.subject_to(z >= 1)
    s=recognize(m)
    with pytest.raises(la.Refuse,match='weight floor'):
        s.allowance()


def test_non_nearest_arithmetic_refuses_without_changing_mode():
    import ctypes
    lib=ctypes.CDLL(None)
    if not hasattr(lib,'fegetround') or not sys.platform.startswith('linux'):
        pytest.skip('native fenv unavailable')
    before=lib.fegetround()
    try:
        assert lib.fesetround(0x400)==0  # FE_DOWNWARD on the benchmark x86_64 platform.
        with pytest.raises(la.Refuse,match='arithmetic mode'):
            la.Work()
        assert lib.fegetround()==0x400
    finally:
        lib.fesetround(before)


def test_incumbent_below_enclosure_refuses():
    with pytest.raises(la.Refuse,match='incumbent'):
        la.precision_certificate(1.,Q(1),1.,.9999,1e-6,1e-4)
    m,_=example()
    # Keep a prior accepted value below the exact minimum but above the paid
    # floor. The complete integration must retain progress without completion.
    m._last_solve_result=SimpleNamespace(objective=.03-2.**-26)
    state=la._Call(m,(),{'time_limit':60.},__import__('inspect').signature(dm.Model.solve))
    try:
        la._prepare(state)
        assert state.result is None and state.bound <= m._last_solve_result.objective
        assert 'incumbent' in state.reason
    finally:state.exit()


def test_binary_summed_costs_refuse_and_continuous_sum_is_admitted():
    with pytest.raises(la.Refuse,match='cost encoding'):
        recognize(example(single=True,summed=True)[0])
    assert not recognize(example(single=False,summed=True)[0]).single


@pytest.mark.parametrize('mutation', ['link','distance','demand','coordinate','bound'])
def test_gate_requires_complete_consistent_roles(mutation):
    m,refs=example()
    y,b,t,d,o,v=refs
    if mutation=='link':m._constraints.pop(next(i for i,c in enumerate(m._constraints) if str(v[0]) in str(c.body) and str(o[0][0]) in str(c.body)))
    elif mutation=='distance':m._constraints.pop(next(i for i,c in enumerate(m._constraints) if c.sense=='==' and str(d[0][0]) in str(c.body)))
    elif mutation=='demand':m._constraints[-1]=2*b[0][1]+b[1][1]+b[2][1]<=3
    elif mutation=='coordinate':m._constraints[5]=t[0][1]>=y[1]-.02
    else:y[1].ub=np.asarray(.8)
    with pytest.raises(la.Refuse):recognize(m)


def test_paid_bound_covers_native_near_tolerance_point():
    m,refs=example(points=(0.,.5,1.),weights=(1.,1.,1.))
    s=recognize(m);s.work.stage(50_000_000);capacity,error=s.allowance()
    floor,member,loads,allowed=la.floor(s,capacity);s.work.stage(500_000_000)
    bound,winner=la.partition_search(s,member,loads,allowed,capacity);point,value=s.witness(*winner)
    index={id(v):j for j,v in enumerate(m._variables)}
    y,b,t,d,o,v=refs
    # Spend a representable fraction of the absolute row tolerance, only where
    # the active distance is positive. Source checks must still accept it.
    r=2.**-23
    for c in range(3):
        for j in range(2):
            if point[index[id(b[c][j])]]==1 and point[index[id(d[c][j])]]>.01:
                for x in (t[c][j],d[c][j],o[c][j],v[c]):point[index[id(x)]]-=r
    from discopt.validation.feasibility import verify_point
    verdict=verify_point(m,point,with_objective=True)
    assert verdict.ok
    assert floor-float(error) <= verdict.objective < float(value)


def test_refusal_preserves_arguments_budgets_and_source(monkeypatch):
    m,_=example();before=list(m._constraints)
    state=la._Call(m,(),{'time_limit':17.,'initial_solution':{}},__import__('inspect').signature(dm.Model.solve))
    try:
        la._prepare(state)
        assert state.bound is None and state.result is None
        assert state.kwargs=={'time_limit':17.,'initial_solution':{}}
        assert all(a is b for a,b in zip(before,m._constraints))
    finally:state.exit()


def test_availability_is_a_startup_snapshot():
    env=dict(os.environ,DISCOPT_LOCATION_ALLOCATION='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    code="import os,discopt.modeling.core as c; os.environ['DISCOPT_LOCATION_ALLOCATION']='1'; assert not c._LOCATION_ALLOCATION_AVAILABLE; assert 'discopt._relax.location_allocation' not in __import__('sys').modules"
    subprocess.run([sys.executable,'-c',code],env=env,check=True,capture_output=True,text=True,timeout=30)


@pytest.mark.parametrize('mode',['api','environment','ambient'])
def test_deterministic_mode_refuses_without_spending_route_budget(mode,monkeypatch):
    from discopt.solver_tuning import SolverTuning,set_current,reset_current
    m,_=example()
    options={'time_limit':17.}
    token=None
    if mode=='api':options['deterministic']=True
    elif mode=='environment':monkeypatch.setenv('DISCOPT_DETERMINISTIC','1')
    else:token=set_current(SolverTuning(deterministic=True))
    state=la._Call(m,(),dict(options),__import__('inspect').signature(dm.Model.solve))
    before=list(m._constraints)
    try:
        la._prepare(state)
        assert state.result is None and state.bound is None and state.elapsed==0
        assert state.kwargs==options
        assert all(a is b for a,b in zip(before,m._constraints))
    finally:
        state.exit()
        if token is not None:reset_current(token)


def test_refusal_marker_reports_measured_time(capsys,monkeypatch):
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS','1')
    m=dm.Model()
    x=m.continuous('x',lb=0,ub=1)
    m.subject_to(x>=0)
    m.minimize(x)
    result=m.solve(time_limit=10,threads=1)
    assert result.status=='optimal'
    import re
    markers=re.findall(r'^\[feature\] name=location-allocation applicable=0 acted=0 seconds=([0-9.]+)$',capsys.readouterr().err,re.M)
    assert markers and max(map(float,markers))>0


def test_invalid_host_bound_is_replaced_by_certified_floor():
    m,_=example()
    state=la._Call(m,(),{},__import__('inspect').signature(dm.Model.solve))
    try:
        state.bound=.01
        state.model_data=la.capture(m,la.Work(30))
        state.result=dm.SolveResult(status='time_limit',bound=100.,bound_valid=False)
        result=state.finish()
        assert result.bound==.01 and result.bound_valid
        assert result.root_bound==.01
    finally:state.exit()


def test_exact_witness_precedes_initial_solution_clamping(monkeypatch):
    m,_=example()
    state=la._Call(m,(),{'time_limit':60},__import__('inspect').signature(dm.Model.solve))
    import discopt.warm_start as warm
    monkeypatch.setattr(warm,'validate_initial_solution',lambda *a,**k:pytest.fail('clamping entered'))
    try:
        la._prepare(state)
        assert state.result is not None
        assert state.result.status=='optimal'
        assert 'objective-comparison precision' in state.result.algorithm_route
    finally:state.exit()


@pytest.mark.parametrize('route',['worker','inline'])
@pytest.mark.parametrize('flag',['0','1'])
def test_refusal_active_frames_equal_frozen_baseline(route,flag,tmp_path):
    if sys.implementation.name!='cpython' or sys.version_info[:2]!=(3,12):pytest.skip('CPython 3.12 pinned contract')
    root=Path(__file__).parent
    expected=json.loads((root/'location_allocation_frame_layout.json').read_text())
    env={k:v for k,v in os.environ.items() if not k.startswith('DISCOPT_')}
    env.update(DISCOPT_LOCATION_ALLOCATION=flag,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1')
    output=tmp_path/'frames.json'
    subprocess.run([sys.executable,str(root/'_location_allocation_frame_probe.py'),route,str(output)],env=env,check=True,capture_output=True,text=True,timeout=90)
    actual=json.loads(output.read_text())
    for row in actual:
        if row['name']=='<module>':row['file']='<driver>'
        elif row['file'].endswith('/threading.py'):row['file']='stdlib/threading.py'
    assert actual==expected['worker' if route=='worker' else 'inline_off']
