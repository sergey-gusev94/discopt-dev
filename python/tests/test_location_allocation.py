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


def test_incumbent_guard_uses_comparison_epsilon_instead_of_feasibility_tolerance():
    from discopt.validation.feasibility import ABS_TOL
    incumbent = 1.-1e-7
    assert 1.-ABS_TOL < incumbent < 1.-1e-9
    with pytest.raises(la.Refuse, match='incumbent'):
        la.precision_certificate(1., Q(1), 1., incumbent, 1e-6, 1e-4)


def test_large_objective_offset_does_not_turn_absolute_precision_into_relative_precision():
    value = 2.**50+10.
    lower = math.nextafter(value, -math.inf)
    assert value-lower > 1e-9
    with pytest.raises(la.Refuse, match='objective enclosure'):
        la.precision_certificate(lower, Q(value), value, None, 1e-6, 1e-4)


@pytest.mark.parametrize('kind', ['cover', 'implication'])
def test_scenario_band_uses_the_captured_row_envelope(kind):
    m, _ = example()
    s = recognize(m)
    z = m.binary('scenario')
    other = m.binary('implied_scenario')
    for c in range(s.n):
        w = m.continuous(f'weight{c}', lb=1, ub=2)
        m.subject_to(w-z == 1)
        for b in s.b[c]:
            cr, o, *_ = s.costs[b]
            delta = s.distance[c, s.cols[b][1]][0]
            m._constraints[cr] = s.data.variables[o] >= float(s.gamma[c])*w*s.data.variables[b]*s.data.variables[delta]
    huge = 2.**50
    m.subject_to(((z+huge)-huge >= 1) if kind == 'cover' else z >= 1)
    m.subject_to((((other-z)+huge)-huge >= 0) if kind == 'implication' else other >= z)
    s = recognize(m)
    with pytest.raises(la.Refuse, match='scenario band'):
        s.allowance()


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


@pytest.mark.skipif(not la.AVAILABLE, reason='requires feature availability at import')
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


@pytest.mark.parametrize('import_seconds', [.25, 2.])
def test_marker_excludes_shared_import_but_entry_deadline_counts_it(monkeypatch, capsys, import_seconds):
    import builtins
    from discopt.modeling.core import _PREWORK, _SOLVE_DEPTH
    m, _ = example()
    depth = _SOLVE_DEPTH.get()
    clock, imports, deadlines = [100.], [], []
    monkeypatch.setattr(la, 'AVAILABLE', True)
    monkeypatch.setenv(la.FLAG, '1')
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS', '1')
    monkeypatch.setattr(_PREWORK, 'seconds', .125, raising=False)
    monkeypatch.setattr(la.time, 'perf_counter', lambda: clock[0])
    original_import = builtins.__import__
    def imported(name, *args, **kwargs):
        if name == 'discopt.validation.feasibility' and not imports:
            clock[0] += import_seconds
            imports.append(name)
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', imported)
    def capture(model, work):
        assert model is m
        deadlines.append(work.deadline)
        clock[0] += .003
        raise la.Refuse('test refusal')
    monkeypatch.setattr(la, 'capture', capture)
    def solve(model, time_limit=20., threads=1, gap_tolerance=1e-4):
        pass
    ordinary = dm.SolveResult(status='time_limit')
    monkeypatch.setattr(la, 'AVAILABLE', True)
    result, args, kwargs = la.step(m, solve, (), {'time_limit':20., 'threads':1})
    assert result is None and args == () and kwargs == {'time_limit':20., 'threads':1}
    assert _PREWORK.seconds == .125
    assert la.finish(m, ordinary) is ordinary
    assert _SOLVE_DEPTH.get() == depth
    assert imports == ['discopt.validation.feasibility']
    assert deadlines == ([101.8] if import_seconds < 1.8 else [])
    text = capsys.readouterr().err
    marker = next(line for line in text.splitlines()
                  if line.startswith('[feature] name=location-allocation'))
    assert 'applicable=0 acted=0' in marker
    assert float(marker.rsplit('seconds=', 1)[1]) == pytest.approx(.003 if deadlines else 0.)
    assert f"stop={'test refusal' if deadlines else 'deadline'}" in text


def test_invalid_host_bound_is_replaced_by_certified_floor():
    m,_=example()
    state=la._Call(m,(),{'time_limit':60.},__import__('inspect').signature(dm.Model.solve))
    try:
        la._prepare(state)
        assert state.result is not None
        state.exact = False
        state.bound = .01
        state.result.bound = None
        state.result.bound_valid = False
        assert state.finish().bound == .01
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


@pytest.mark.skipif(not la.AVAILABLE, reason='requires feature availability at import')
def test_rational_coordinates_enclose_the_exact_optimum_through_public_solve():
    """Nearby rational sums must be differenced before rounding to binary64."""
    m = dm.Model()
    gamma, ulp = 2.**50, 2.**-52
    offsets = (.375*ulp, .625*ulp, 2*ulp)
    y = [m.continuous(f'y{k}', lb=1, ub=2) for k in range(2)]
    b = [[m.binary(f'b{c}_{k}') for k in range(2)] for c in range(3)]
    vs = []
    for c, offset in enumerate(offsets):
        m.subject_to(sum(b[c]) == 1)
        v = m.continuous(f'v{c}', lb=0, ub=gamma)
        vs.append(v)
        for k in range(2):
            t = m.continuous(f't{c}_{k}', lb=0, ub=1)
            d = m.continuous(f'd{c}_{k}', lb=0, ub=1)
            o = m.continuous(f'o{c}_{k}', lb=0, ub=gamma)
            # Keep the unit constant and the offset separate in the stored rows.
            m.subject_to(t >= y[k]-1.-offset)
            m.subject_to(t >= (1.-y[k])+offset)
            m.subject_to(d == t)
            m.subject_to(o >= gamma*b[c][k]*d)
            m.subject_to(v >= o)
    for k in range(2):
        m.subject_to(sum(b[c][k] for c in range(3)) <= 3)
    m.minimize(sum(vs))
    s = recognize(m)
    assert any(Q(float(a[0])) != a[0] for a in s.a)
    # Three customers and two facilities: the closest pair determines the optimum.
    optimum = min(abs(Q(a)-Q(b))*Q(gamma)
                  for i, a in enumerate(offsets) for b in offsets[i+1:])
    assert optimum == Q(1, 16)
    s.work.stage(50_000_000)
    capacity, _ = s.allowance()
    _, member, loads, allowed = la.floor(s, capacity)
    s.work.stage(500_000_000)
    lower, _ = la.partition_search(s, member, loads, allowed, capacity)
    assert 0 <= optimum-Q(lower) <= Q(1, 10**14)

    # Independent optimum at the exact first and third customer locations.
    ids = {v.name: j for j, v in enumerate(m._variables)}
    point = [Q(0)]*len(ids)
    locations = (Q(1)+Q(offsets[0]), Q(1)+Q(offsets[2]))
    for k in range(2):
        point[ids[f'y{k}']] = locations[k]
    for c, offset in enumerate(offsets):
        for k in range(2):
            active = int(k == (0 if c < 2 else 1))
            distance = abs(locations[k]-(Q(1)+Q(offset)))
            point[ids[f'b{c}_{k}']] = Q(active)
            point[ids[f't{c}_{k}']] = distance
            point[ids[f'd{c}_{k}']] = distance
            point[ids[f'o{c}_{k}']] = Q(gamma)*active*distance
        point[ids[f'v{c}']] = max(point[ids[f'o{c}_{k}']] for k in range(2))
    for row in s.data.rows:
        activity = sum(co*math.prod(point[v] for v in mon) for mon, co in row.terms.items())
        assert activity == row.rhs if row.eq else activity >= row.rhs
    assert all(l <= value <= u for value, l, u in zip(point, s.data.lower, s.data.upper))
    assert sum(point[ids[f'v{c}']] for c in range(3)) == optimum
    from discopt.validation.feasibility import verify_point
    verdict = verify_point(m, np.array(list(map(float, point))), with_objective=True)
    assert verdict.ok and Q(verdict.objective) == optimum
    result = m.solve(time_limit=5., threads=1)
    assert result.status != 'error'
    assert result.bound is None or Q(result.bound) <= optimum
    assert not (result.status == 'optimal' and result.objective > float(optimum)+1e-9)


@pytest.mark.parametrize('kind', ['missing-axis', 'duplicate-axis', 'different-customer-axes'])
@pytest.mark.skipif(not la.AVAILABLE, reason='requires feature availability at import')
def test_incomplete_coordinate_incidence_refuses_and_public_solve_falls_back(kind, capsys, monkeypatch):
    m, (y, b, ts, ds, os_, vs) = example(points=(0., .5, 1.), weights=(1., 1., 1.))
    s = recognize(m)
    if kind == 'different-customer-axes':
        m = dm.Model()
        allocations = [m.binary(f'b{c}') for c in range(2)]
        vs = []
        for c, point in enumerate((1., 3.)):
            y = m.continuous(f'y{c}', lb=0, ub=5)
            t = m.continuous(f't{c}', lb=0, ub=10)
            d = m.continuous(f'd{c}', lb=0, ub=10)
            o = m.continuous(f'o{c}', lb=0, ub=10)
            v = m.continuous(f'v{c}', lb=0, ub=10)
            vs.append(v)
            m.subject_to(allocations[c] == 1)
            m.subject_to(t-y >= -point)
            m.subject_to(t+y >= point)
            m.subject_to(d-t == 0)
            m.subject_to(o-2*allocations[c]*d >= 0)
            m.subject_to(v-o >= 0)
        m.subject_to(-allocations[0]-allocations[1] >= -2)
        m.minimize(sum(vs))
    else:
        for k in range(2):
            axis = y[k] if kind == 'duplicate-axis' else m.continuous(f'extra_y{k}', lb=0, ub=1)
            t = m.continuous(f'extra_t{k}', lb=0, ub=1)
            m.subject_to(t >= axis)
            m.subject_to(t >= -axis)
            m._constraints[s.distance[0, k][1]] = ds[0][k] == ts[0][k]+t
    reason = 'duplicate coordinate role' if kind == 'duplicate-axis' else 'coordinate incidence'
    with pytest.raises(la.Refuse, match=reason):
        recognize(m)
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS', '1')
    from discopt.modeling.core import _SOLVE_DEPTH
    depth = _SOLVE_DEPTH.get()
    result = m.solve(time_limit=5., threads=1)
    assert _SOLVE_DEPTH.get() == depth
    optimum = 0. if kind == 'different-customer-axes' else .5
    assert result.status == 'optimal' and abs(result.objective-optimum) < 1e-6
    assert 'location-allocation/lower' not in (result.solver_stats or {})
    markers = capsys.readouterr().err
    assert '[feature] name=location-allocation applicable=0 acted=0' in markers
    assert f'[location-allocation] stop={reason}' in markers and 'internal-error' not in markers


@pytest.mark.skipif(not la.AVAILABLE, reason='requires feature availability at import')
def test_unexpected_preparation_error_refuses_and_restores_context_arguments_and_budget(monkeypatch, capsys):
    from discopt.modeling.core import _SOLVE_DEPTH, _PREWORK
    m, _ = example()
    depth = _SOLVE_DEPTH.get()
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS', '1')
    monkeypatch.setattr(_PREWORK, 'seconds', .125, raising=False)
    def fail(state):
        state.args, state.kwargs = (), {'time_limit': 0.}
        state.bound = 100.
        _PREWORK.seconds = 100.
        raise RuntimeError('unexpected preparation failure')
    ordinary = dm.SolveResult(status='time_limit')
    monkeypatch.setattr(la, '_prepare', fail)
    monkeypatch.setattr(la, 'AVAILABLE', True)
    monkeypatch.setenv(la.FLAG, '1')
    def solve(model, time_limit=5., threads=1):
        pass
    result, args, kwargs = la.step(m, solve, (), {'time_limit':5., 'threads':1})
    assert result is None and args == () and kwargs == {'time_limit':5., 'threads':1}
    assert _PREWORK.seconds == .125 and _SOLVE_DEPTH.get() == depth
    assert la.finish(m, ordinary) is ordinary
    assert not hasattr(m, '_location_allocation_pending_cache')
    assert '[location-allocation] stop=internal-error' in capsys.readouterr().err


def test_paid_route_solves_the_source_model_without_an_added_row():
    m, _ = example(single=False, summed=True)
    before = tuple(m._constraints)
    state = la._Call(m, (), {'time_limit': 60.}, __import__('inspect').signature(dm.Model.solve))
    try:
        la._prepare(state)
        assert state.bound is not None and state.result is None
        assert state.args[0] is m and tuple(m._constraints) == before
    finally:
        state.exit()


@pytest.mark.parametrize('failure', ['source', 'below-floor', 'exception'])
def test_post_solve_check_failure_returns_the_ordinary_result(failure, monkeypatch):
    from discopt.validation import feasibility
    m, _ = example()
    state = la._Call(m, (), {}, __import__('inspect').signature(dm.Model.solve))
    ordinary = dm.SolveResult(status='time_limit', objective=0., bound=-1.,
                              x={v.name: np.asarray(0.) for v in m._variables})
    state.result, state.bound = ordinary, .01
    state.model_data = la.capture(m, la.Work(30))
    before = dict(vars(ordinary))
    def check(*args, **kwargs):
        if failure == 'exception':
            raise ValueError('post-solve error')
        return SimpleNamespace(ok=failure != 'source')
    monkeypatch.setattr(feasibility, 'verify_point', check)
    try:
        assert state.finish() is ordinary and vars(ordinary) == before
        assert state.bound is None and state.reason.startswith('post-solve-')
    finally:
        state.exit()


@pytest.mark.parametrize('route',['worker','inline'])
def test_refusal_active_frames_equal_current_main_off(route,tmp_path):
    if sys.implementation.name!='cpython' or sys.version_info[:2]!=(3,12):
        pytest.skip('CPython 3.12 pinned contract')
    root=Path(__file__).parent
    captured=[]
    for flag in ('0','1'):
        env={k:v for k,v in os.environ.items() if not k.startswith('DISCOPT_')}
        env.update(DISCOPT_LOCATION_ALLOCATION=flag,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1')
        output=tmp_path/f'frames-{flag}.json'
        subprocess.run([sys.executable,str(root/'_location_allocation_frame_probe.py'),route,str(output)],
                       env=env,check=True,capture_output=True,text=True,timeout=90)
        actual=json.loads(output.read_text())
        for row in actual:
            if row['name']=='<module>':row['file']='<driver>'
            elif row['file'].endswith('/threading.py'):row['file']='stdlib/threading.py'
        captured.append(actual)
    assert captured[0] == captured[1]


def completed_point(m):
    s = recognize(m)
    s.work.stage(50_000_000)
    cap, error = s.allowance()
    raw, members, loads, allowed = la.floor(s, cap)
    s.work.stage(500_000_000)
    bound, winner = la.partition_search(s, members, loads, allowed, cap)
    point, value = s.witness(*winner)
    return point, value, la.down(Q(bound)-error)


def test_tree_absolute_row_route_is_covered_by_paid_bound():
    from discopt.solvers._publication import _model_evaluator
    from discopt.validation.feasibility import verify_point
    m, refs = example(points=(0., .5, 1.), weights=(.01, .01, .01))
    for v in refs[-1] + [o for row in refs[-2] for o in row]:
        v.ub = np.asarray(.1)
    point, value, paid = completed_point(m)
    assert abs(float(value)-.005) < 1e-15
    # A link-row shortfall accepted by the tree's absolute 1e-4 test but
    # rejected by the original verifier. Unit-scaled boxes defeat the old
    # verifier-only envelope; the paid floor must still cover this point.
    objectives = {id(v) for v in refs[-1]}
    index = next(j for j,v in enumerate(m._variables)
                 if id(v) in objectives and point[j] > .001)
    point[index] -= 9e-5
    evaluator = _model_evaluator(m)
    residuals = np.asarray(evaluator.evaluate_constraints(point)).ravel()
    violations = []
    for start, stop, con in evaluator.constraint_row_map():
        g = residuals[start:stop]
        violations.extend(abs(g) if con.sense == '==' else
                          np.maximum(g if con.sense == '<=' else -g, 0.))
    assert max(violations) <= 1e-4 + 1e-12
    assert not verify_point(m, point, with_objective=True, evaluator=evaluator).ok
    objective = evaluator.evaluate_objective(point)
    assert paid <= objective < float(value)-8e-5


def test_exact_completion_uses_shared_publication_and_native_known_points(monkeypatch):
    from discopt._evaluator_cache import solution_state_fingerprint
    from discopt.solvers import _publication
    m, _ = example()
    point, value, _ = completed_point(m)
    # A stored point's native objective contradicts its stale reported value.
    # The old scalar guard missed it. The shared helper must reprice the point.
    s = recognize(m)
    objective_column = next(j for j in s.data.objective if point[j] > .001)
    point[objective_column] -= 5e-7
    previous = dm.SolveResult(status='optimal', objective=float(value),
        x={v.name:np.asarray(point[j]) for j,v in enumerate(m._variables)})
    previous._problem_fingerprint = solution_state_fingerprint(m)
    m._last_solve_result = previous
    original = _publication.exact_optimum
    calls=[]
    def checked(*args, **kwargs):
        calls.append(kwargs['starts'])
        return original(*args, **kwargs)
    monkeypatch.setattr(_publication, 'exact_optimum', checked)
    state=la._Call(m,(),{'time_limit':60.},__import__('inspect').signature(dm.Model.solve))
    try:
        la._prepare(state)
        assert calls and len(calls[0]) == 1
        assert state.result is None and not state.exact
        assert 'publication' in state.reason
    finally:state.exit()


@pytest.mark.parametrize('missing', ['x','objective'])
def test_final_only_bound_is_withheld_without_a_returned_point(missing):
    m, _ = example()
    point, value, paid = completed_point(m)
    result=dm.SolveResult(status='time_limit',objective=float(value),bound=-1.,bound_valid=True,
        x={v.name:np.asarray(point[j]) for j,v in enumerate(m._variables)})
    setattr(result, missing, None)
    before=dict(vars(result))
    state=la._Call(m,(),{},__import__('inspect').signature(dm.Model.solve))
    state.result, state.bound=result,paid
    try:
        assert state.finish() is result and vars(result)==before
        assert state.bound is None and state.reason=='post-solve-no-point'
    finally:state.exit()


def test_final_guard_refuses_even_a_one_ulp_objective_crossing(monkeypatch):
    from discopt.validation import feasibility
    m, _ = example()
    point, value, paid = completed_point(m)
    result=dm.SolveResult(status='time_limit',objective=math.nextafter(paid,-math.inf),bound=-1.,
        x={v.name:np.asarray(point[j]) for j,v in enumerate(m._variables)})
    before=dict(vars(result))
    state=la._Call(m,(),{},__import__('inspect').signature(dm.Model.solve))
    state.result,state.bound=result,paid
    # A deliberately generous objective error must not excuse a crossing.
    state.model_data=SimpleNamespace(objective_error=1.)
    monkeypatch.setattr(feasibility,'verify_point',lambda *a,**kw:SimpleNamespace(ok=True,objective=paid))
    try:
        assert state.finish() is result and vars(result)==before
        assert state.bound is None and state.reason=='post-solve-incumbent-below-floor'
    finally:state.exit()


def test_owner_exception_discards_preparation_without_leaking_depth(monkeypatch):
    from discopt.modeling.core import _SOLVE_DEPTH
    m, _ = example()
    monkeypatch.setattr(la, 'AVAILABLE', True)
    monkeypatch.setenv(la.FLAG, '1')
    monkeypatch.setattr(la,'_prepare',lambda state:None)
    def solve(model,time_limit=5.):
        pass
    depth=_SOLVE_DEPTH.get()
    la.step(m,solve,(),{'time_limit':5.})
    assert hasattr(m,'_location_allocation_pending_cache') and _SOLVE_DEPTH.get()==depth
    try:
        raise RuntimeError('ordinary failure')
    except RuntimeError:
        la.abort(m)
    assert not hasattr(m,'_location_allocation_pending_cache') and _SOLVE_DEPTH.get()==depth


def test_pending_preparation_is_not_copied_into_cloned_models(monkeypatch):
    import copy
    import pickle
    m, _ = example()
    monkeypatch.setattr(la, 'AVAILABLE', True)
    monkeypatch.setenv(la.FLAG, '1')
    monkeypatch.setattr(la, '_prepare', lambda state:None)
    def solve(model,time_limit=5.):
        pass
    la.step(m,solve,(),{'time_limit':5.})
    state=m._location_allocation_pending_cache
    assert not hasattr(state, 'depth')
    for clone in (copy.deepcopy(m), m.clone(), pickle.loads(pickle.dumps(m))):
        assert not hasattr(clone, '_location_allocation_pending_cache')
        assert len(clone._variables)==len(m._variables)
    assert m._location_allocation_pending_cache is state
    assert la.finish(m, dm.SolveResult(status='time_limit')).status=='time_limit'
    assert not hasattr(m, '_location_allocation_pending_cache')


@pytest.mark.skipif(not la.AVAILABLE, reason='requires startup availability')
def test_successful_public_solve_inside_handled_exception_is_published(capsys,monkeypatch):
    m, _ = example()
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS','1')
    try:
        raise ValueError('already handled by the caller')
    except ValueError:
        result=m.solve(time_limit=60.,threads=1)
    assert result.status=='optimal'
    assert 'objective-comparison precision' in result.algorithm_route
    assert not hasattr(m,'_location_allocation_pending_cache')
    text=capsys.readouterr().err
    assert '[feature] name=location-allocation applicable=1 acted=1' in text
    assert 'ordinary solve raised' not in text


@pytest.mark.parametrize('positional_time', [False, True])
def test_paid_preparation_changes_only_time_in_the_callers_argument_form(positional_time):
    m, _ = example(single=False, summed=True)
    args = (60.,) if positional_time else ()
    kwargs = {'threads':1} if positional_time else {'threads':1,'time_limit':60.}
    state=la._Call(m,args,kwargs,__import__('inspect').signature(dm.Model.solve))
    try:
        la._prepare(state)
        assert state.bound is not None and state.result is None
        assert state.args[0] is m
        assert set(state.kwargs)==set(kwargs)
        assert state.kwargs['threads']==1
        assert len(state.args)==1+len(args)
        remaining = state.args[1] if positional_time else state.kwargs['time_limit']
        assert 0 < remaining <= 60.
    finally:state.exit()


@pytest.mark.skipif(not la.AVAILABLE, reason='requires startup availability')
def test_public_owner_failure_discards_pending_state_and_restores_depth():
    from discopt.modeling.core import _SOLVE_DEPTH
    m=dm.Model()
    x=m.continuous('x',lb=0,ub=1)
    m.subject_to(x>=0)
    depth=_SOLVE_DEPTH.get()
    with pytest.raises(ValueError,match='objective'):
        m.solve(time_limit=5.,threads=1)
    assert _SOLVE_DEPTH.get()==depth
    assert not hasattr(m,'_location_allocation_pending_cache')
