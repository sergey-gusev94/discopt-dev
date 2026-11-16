"""Paid station bounds, exact pricing and baseline frame/refusal contracts."""
from fractions import Fraction as Q
import itertools
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from discopt.modeling.core import Model
from discopt._relax import shared_service_models as feature
from discopt._relax import shared_service_entry as entry
from discopt._rust import service_price

pytestmark = pytest.mark.unit


def active_solve(fn, monkeypatch, enabled=True):
    from discopt import _solve_features
    from discopt.modeling import core
    monkeypatch.setattr(core, '_station_entry', entry, raising=False)
    monkeypatch.setattr(_solve_features, 'enabled', lambda switch: enabled and switch == _solve_features.STATION)
    monkeypatch.setattr(_solve_features, 'AVAILABLE', {switch: False for switch in _solve_features.AVAILABLE})
    monkeypatch.setattr(core._dissection_layouts_entry, 'AVAILABLE', False)
    monkeypatch.setattr(core, '_ONEHOT_TRANSPORT_ENABLED', False)
    return core._solve_leaves_model_unchanged(fn)


def station(opening=2, conditional=False, scale=1., integral=None, leak=False):
    model = Model('station-contract')
    s = (model.integer if integral=='service' else model.continuous)('s', lb=0)
    ts = [(model.integer if integral=='load' and k==0 else model.continuous)(f't{k}', lb=0, ub=2 if integral=='load' and k==0 else 1) for k in range(2)]
    ys = [model.binary(f'y{k}') for k in range(2)]
    z = model.binary('z')
    model.subject_to(scale*(z+(ys[1] if leak else 0)-1) == 0)
    model.subject_to(ys[0]+ys[1] <= 1)
    model.subject_to(z-4*ts[0]-8*ts[1] == 0)
    for t, y in zip(ts, ys):
        model.subject_to(t-y <= 0)
        model.subject_to(s*t+t-s*y <= 0 if conditional else t-s/(1+s) <= 0)
    model.minimize(s+opening*ys[0]+(2*opening+1)*ys[1])
    return model


@pytest.mark.parametrize('conditional', [False, True])
@pytest.mark.parametrize('multiple', [False, True])
def test_item_rows_cannot_include_mode_selectors(conditional, multiple):
    from discopt.validation.feasibility import check_constraints, check_variable_bounds
    from discopt._tape_nlp_evaluator import make_evaluator
    if not multiple:
        m = station(1, conditional, leak=True)
        s, t0, t1, y0, y1, z = m._variables
        m.minimize(s+y0+1.25*y1)
        values = {y1.name: 1.}
    else:
        m = Model('assignment-selector-leak')
        s = [m.continuous(f's{j}', lb=0) for j in range(3)]
        t = [[m.continuous(f't{j}_{k}', lb=0, ub=1) for k in range(2)] for j in range(3)]
        y = [[m.binary(f'y{j}_{k}') for k in range(2)] for j in range(3)]
        z = [[m.binary(f'z{i}_{j}') for j in range(3)] for i in range(4)]
        for i in range(4):
            m.subject_to(sum(z[i])+(y[0][1] if i == 0 else 0) == 1)
        for j in range(3):
            m.subject_to(sum(y[j]) <= 1)
            m.subject_to(sum((i+1)*z[i][j] for i in range(4))-8*t[j][0]-12*t[j][1] <= 0)
            for k in range(2):
                m.subject_to(t[j][k]-y[j][k] <= 0)
                m.subject_to(s[j]*t[j][k]+t[j][k]-s[j]*y[j][k] <= 0 if conditional
                             else t[j][k]-s[j]/(1+s[j]) <= 0)
        m.minimize(sum(s)+sum(((15 if (j, k) == (0, 1) else (3, 4.5)[k])+.1*j)*y[j][k]
                             for j in range(3) for k in range(2))+
                   sum(((20 if i == 0 else 1)+.01*j)*z[i][j] for i in range(4) for j in range(3)))
        values = {'s0': 3., 't0_1': .75, 'y0_1': 1., **{f'z{i}_0': 1. for i in range(1, 4)}}
    x = np.array([values.get(v.name, 0.) for v in m._variables])
    assert check_variable_bounds(m, x).ok
    assert check_constraints(m, x, evaluator=make_evaluator(m)).ok
    before = tuple(m._constraints)
    with pytest.raises(feature.Refuse, match='assignment row identity'):
        feature.capture(m)
    assert feature.prepare(m) is None
    assert tuple(m._constraints) == before


def test_paid_floor_preserves_ordinary_absolute_row_acceptance(monkeypatch):
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solver import _check_constraint_feasibility
    from discopt.validation.feasibility import check_variable_bounds
    # These untrusted prices expose the exact one-item-per-station bound
    # without depending on a global LP scheduler left by unrelated tests.
    def prices(stations, n, chosen, end, nodes, counter=None, work=None):
        return [Q(1, 2)]*n, {}, nodes
    monkeypatch.setattr(feature, 'numerical_prices', prices)
    m = Model('ordinary-row-tolerance')
    n = 4
    s = [m.continuous(f's{j}', lb=0) for j in range(n)]
    t = [[m.continuous(f't{j}_{k}', lb=0, ub=1) for k in range(2)] for j in range(n)]
    y = [[m.binary(f'y{j}_{k}') for k in range(2)] for j in range(n)]
    z = [[m.binary(f'z{i}_{j}') for j in range(n)] for i in range(n)]
    for i in range(n):
        m.subject_to(sum(z[i]) == 1)
    for j in range(n):
        m.subject_to(sum(y[j]) <= 1)
        m.subject_to(sum(z[i][j] for i in range(n))-4*t[j][0]-4*t[j][1] == 0)
        for k in range(2):
            m.subject_to(t[j][k]-y[j][k] <= 0)
            m.subject_to(s[j]*t[j][k]+t[j][k]-s[j] <= 0)
    m.minimize(sum(s)-sum(.1*a[0]+.09*a[1] for a in y))
    x = np.array([1/3-9e-5]*n+[v for _ in range(n) for v in (.25, 0.)]+
                 [v for _ in range(n) for v in (1., 0.)]+[float(i == j) for i in range(n) for j in range(n)])
    def accepted():
        cl = [0. if getattr(c.sense, 'value', c.sense) in ('==', '>=') else -1e20 for c in m._constraints]
        cu = [0. if getattr(c.sense, 'value', c.sense) in ('==', '<=') else 1e20 for c in m._constraints]
        return _check_constraint_feasibility(make_evaluator(m), x, cl, cu)
    assert check_variable_bounds(m, x).ok and accepted()
    row = feature.prepare(m)
    assert row is not None
    m._constraints.append(row)
    assert accepted()


def test_native_float_proposals_have_no_certification_role():
    # Independently enumerate the minimum of three rational supports. Their
    # integer tree bound remains valid on every interrupted frontier.
    d = [2, 3, 5, 7]
    supports = [(Q(1, 3), [Q(-3, 7), Q(1, 5), Q(-2), Q(4)]),
                (Q(-4), [Q(2), Q(-1), Q(1), Q(3, 2)]),
                (Q(0), [Q(-1), Q(0), Q(-1), Q(0)])]
    raw = [feature.integer_support(a, terms) for a, terms in supports]
    values = []
    for bits in itertools.product((0, 1), repeat=4):
        if sum(x*y for x, y in zip(bits, d)) < 12:
            values.append(max(a+sum(x*y for x, y in zip(bits, terms)) for a, terms in supports))
    exact = min(values)
    for budget in (0, 1, 5, 10000):
        num, den, nodes, complete = service_price(list(map(str, d)), '12', raw, 1., budget)
        lower = Q(int(num), int(den))
        assert lower <= exact
        if complete:
            assert lower == exact
    num, den, _, complete = service_price(list(map(str, d)), '12', raw, 0., 10000)
    assert Q(int(num), int(den)) <= exact
    assert not complete  # zero deadline is checked at the root, before pruning


def test_paid_leaf_oracle_matches_independent_subsets():
    mode = feature.Mode(0, 1, Q(12), Q(-2), Q(1), Q(1), Q(1), Q(1), (), (), R=Q(1,2))
    st = feature.Station(0, Q(3), Q(0), float('inf'), list(range(4)),
                         list(map(Q, [2,3,5,7])), list(map(Q,[1,2,1,3])), [mode], (), (),
                         ds=Q(1,100), omega=Q(3,10))
    pi = list(map(Q, [3,4,5,6]))
    expected = st.F*(st.lo-st.ds)-st.omega
    for bits in itertools.product((0,1), repeat=4):
        D=sum(x*y for x,y in zip(bits,st.d))
        shifted=max(Q(0),D-mode.R)
        if shifted >= mode.K*mode.alpha:
            continue
        service=max(st.lo-st.ds, mode.c*shifted/(mode.K*mode.alpha-shifted)-st.ds)
        value=mode.b-st.omega+st.F*service+sum(x*(a-p) for x,a,p in zip(bits,st.a,pi))
        expected=min(expected,value)
    value,nodes,complete=feature.paid_price(st,pi,{},time.perf_counter()+2,0)
    assert complete and value == expected


def test_recognizes_both_forms_and_preserves_cheaper_near_integral_fibers(monkeypatch):
    from discopt.validation.feasibility import check_constraints, check_variable_bounds
    from discopt._tape_nlp_evaluator import make_evaluator
    for conditional in (False, True):
        for opening in (2**20, 2**30):
            # Prices are untrusted proposals, so this tolerance-contract
            # unit does not depend on HiGHS's process-global thread state
            # left by unrelated tests. Exact pricing must qualify even an
            # arbitrary price near the winning configuration's cost.
            def prices(stations, n, chosen, end, nodes, counter=None, work=None):
                return [Q(opening)+Q(1, 3)], {}, nodes
            monkeypatch.setattr(feature, 'numerical_prices', prices)
            m = station(opening, conditional)
            before = list(m._constraints)
            row = feature.prepare(m)
            assert row is not None
            assert all(a is b for a, b in zip(before, m._constraints))
            # Plain rows permit the exact recourse at a near-integral y. The
            # conditional row is loosened by raising s slightly; both savings
            # remain far larger than native roundoff.
            y = 1-2**-21
            s = 1/3 if not conditional else .25/(y-.25)
            x = np.array([s, .25, 0., y, 0., 1.])
            assert check_variable_bounds(m, x).ok
            assert check_constraints(m, x, evaluator=make_evaluator(m)).ok
            m._constraints.append(row)
            assert check_constraints(m, x, evaluator=make_evaluator(m)).ok
            exact = Q(opening)+Q(1, 3)
            actual = Q(float(s))+Q(opening)*Q(y)
            assert exact-actual > (Q(49, 100) if opening == 2**20 else Q(511))


def test_small_assignment_scale_and_extra_coupling_refuse():
    m = station(scale=1e-9)
    assert feature.prepare(m) is None
    m = station()
    m.subject_to(m._variables[0] <= 5)
    assert feature.prepare(m) is None


def test_refusal_leaves_arguments_budget_and_model_untouched(monkeypatch):
    import discopt.modeling.core as core
    calls = []
    def solve(model, time_limit=17., gap_tolerance=0.):
        calls.append((time_limit, gap_tolerance, tuple(model._constraints)))
        return SimpleNamespace()
    monkeypatch.setattr(feature, 'prepare', lambda *a: None)
    baseline = active_solve(solve, monkeypatch, enabled=False)
    active = active_solve(solve, monkeypatch)
    m = station()
    rows = tuple(m._constraints)
    active(m, 19., gap_tolerance=0.)
    assert calls == [(19., 0., rows)]
    assert tuple(m._constraints) == rows
    for attr in ('co_nlocals', 'co_cellvars', 'co_stacksize'):
        assert getattr(active.__code__, attr) == getattr(baseline.__code__, attr)


def test_retained_action_charges_once_and_restores_rows(monkeypatch):
    import discopt.modeling.core as core
    m = station()
    rows = tuple(m._constraints)
    added = m._variables[0] >= 0
    def solve(model, time_limit=17.):
        assert len(model._constraints) == len(rows)+1
        assert time_limit < 19.
        return SimpleNamespace()
    monkeypatch.setattr(feature, 'prepare', lambda *a: added)
    active_solve(solve, monkeypatch)(m, time_limit=19.)
    assert tuple(m._constraints) == rows


@pytest.mark.parametrize('expanded', [False, True])
@pytest.mark.parametrize('outcome', ['ordinary', 'complete', 'error'])
def test_main_dispatcher_keeps_conditioned_lifecycle(monkeypatch, expanded, outcome):
    from discopt import _solve_features
    from discopt.modeling import core
    from discopt._relax import shared_service
    m = station()
    rows = tuple(m._constraints)
    retained = m._variables[0] >= 0
    result = SimpleNamespace()
    seen, sessions = [], set()
    clock = [100.]
    monkeypatch.setattr(time, 'perf_counter', lambda: clock[0])
    def station_step(model, seconds):
        clock[0] += .25
        seen.append('station')
        return retained
    def parent_step(model):
        assert len(model._constraints) == len(rows)+1
        clock[0] += .5
        seen.append('parent')
        return [retained]
    def conditioned_step(model, fn, args, kwargs):
        assert len(model._constraints) == len(rows)+1+int(expanded)
        assert model not in sessions
        sessions.add(model)
        seen.append('conditioned')
        return (result if outcome == 'complete' else None), args, kwargs
    def conditioned_finish(model, finished):
        assert model in sessions
        sessions.remove(model)
        assert finished is (None if outcome == 'error' else result)
        assert len(model._constraints) == len(rows)+1+int(expanded)
        seen.append('finish')
    def solve(model, time_limit=17.):
        assert time_limit == 19.-.25-(.5 if expanded else 0.)
        assert len(model._constraints) == len(rows)+1+int(expanded)
        seen.append('solve')
        if outcome == 'error':
            raise RuntimeError('ordinary solve failed')
        return result
    monkeypatch.setattr(feature, 'prepare', station_step)
    monkeypatch.setattr(shared_service, 'prepare', parent_step)
    monkeypatch.setattr(core, '_station_entry', entry, raising=False)
    monkeypatch.setattr(core, '_ONEHOT_TRANSPORT_ENABLED', True)
    monkeypatch.setattr(core, '_onehot_transport_step', conditioned_step)
    monkeypatch.setattr(core, '_onehot_transport_finish', conditioned_finish)
    monkeypatch.setattr(core._dissection_layouts_entry, 'AVAILABLE', False)
    monkeypatch.setattr(_solve_features, 'OWNERSHIP_INSTALLED', expanded)
    monkeypatch.setattr(_solve_features, 'AVAILABLE', {switch: False for switch in _solve_features.AVAILABLE})
    monkeypatch.setattr(_solve_features, 'enabled', lambda switch: switch in (_solve_features.STATION, _solve_features.SHARED_SERVICE))
    wrapped = core._solve_leaves_model_unchanged(solve)
    if outcome == 'error':
        with pytest.raises(RuntimeError, match='ordinary solve failed'):
            wrapped(m, time_limit=19.)
    else:
        assert wrapped(m, time_limit=19.) is result
    assert seen == (['station']+(['parent'] if expanded else [])+['conditioned']+
                    ([] if outcome == 'complete' else ['solve'])+['finish'])
    assert not sessions and tuple(m._constraints) == rows


def test_import_time_snapshot_and_baseline_entry_fingerprints(monkeypatch):
    script = '''
import json, os
from discopt.modeling.core import Model
from discopt.solver import solve_model

def shape(f):
 out=[]
 while True:
  c=f.__code__;out.append([c.co_nlocals,len(c.co_cellvars),len(c.co_freevars),c.co_stacksize])
  if not hasattr(f,'__wrapped__'):return out
  f=f.__wrapped__
print(json.dumps([shape(Model.solve),shape(solve_model)]))
'''
    switches = ('DISCOPT_SHARED_SERVICE_PERSPECTIVE', 'DISCOPT_TRIM_LOSS_CELLS',
                'DISCOPT_NUCLEAR_ROOT_BOUNDS', 'DISCOPT_CHORDAL_SHOR', 'DISCOPT_FRUSTRATED_CYCLES',
                'DISCOPT_COMPOSITE_ENVELOPES', 'DISCOPT_FRACTIONAL_HOMOGENIZATION', 'DISCOPT_DISSECTION_LAYOUTS',
                'DISCOPT_ONEHOT_TRANSPORT_FLOOR')
    for defaults in (True, False):
        values = []
        for state in ('0', '1'):
            env = dict(os.environ, DISCOPT_SHARED_SERVICE_MODELS=state)
            if not defaults:
                env.update({name: '0' for name in switches})
            result = subprocess.run([sys.executable, '-c', script], text=True, capture_output=True, env=env, check=True)
            values.append(json.loads(result.stdout.strip().splitlines()[-1]))
        assert values[0] == values[1]
        if not defaults and sys.version_info[:2] == (3, 12):
            assert values[0] == [
                [[4,0,1,5],[6,0,1,7],[144,20,0,12]],
                [[6,0,1,7],[7,0,2,6],[2,0,1,5],[33,0,1,7],
                 [8,5,1,8],[5,0,1,5],[3,0,1,6],[3,0,1,5],
                 [8,0,1,5],[10,0,2,9],[3,0,1,5],[995,58,0,22]]]
    # This test deliberately changes availability after import: dispatch keeps
    # the original optional-backend snapshot, rather than probing each solve.
    saved=entry.AVAILABLE
    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_MODELS', '0')
    assert entry.AVAILABLE is saved


def test_backend_failure_refuses_and_original_rows_survive(monkeypatch):
    m=station()
    rows=tuple(m._constraints)
    def fail(*args):
        raise RuntimeError('private backend failed')
    monkeypatch.setattr(feature,'capture',fail)
    assert feature.prepare(m) is None
    assert tuple(m._constraints)==rows


def test_switch_does_not_import_optional_backends_before_timed_preparation():
    script = """
import builtins, sys
seen = []
original = builtins.__import__
def traced(name, *args, **kwargs):
    caller = sys._getframe(1).f_globals.get('__name__', '')
    if name in ('scipy.optimize', 'scipy.sparse', 'discopt._rust') and caller in (
        'discopt._relax.shared_service_entry', 'discopt._relax.shared_service_models'):
        seen.append(name)
    return original(name, *args, **kwargs)
builtins.__import__ = traced
import discopt
from discopt._relax import shared_service_models
assert seen == [], seen
"""
    disabled = {name: '0' for name in (
        'DISCOPT_SHARED_SERVICE_PERSPECTIVE', 'DISCOPT_TRIM_LOSS_CELLS',
        'DISCOPT_NUCLEAR_ROOT_BOUNDS', 'DISCOPT_CHORDAL_SHOR', 'DISCOPT_FRUSTRATED_CYCLES',
        'DISCOPT_COMPOSITE_ENVELOPES', 'DISCOPT_FRACTIONAL_HOMOGENIZATION', 'DISCOPT_DISSECTION_LAYOUTS',
                'DISCOPT_ONEHOT_TRANSPORT_FLOOR')}
    for state in ('0', '1'):
        subprocess.run([sys.executable, '-c', script], env=dict(os.environ, **disabled,
                       DISCOPT_SHARED_SERVICE_MODELS=state), check=True, capture_output=True, text=True)


def test_availability_is_snapshotted_before_later_imports():
    script="""
import sys
import discopt
sys.modules['scipy.optimize']=None
from discopt._relax import shared_service_entry as entry
assert not entry.AVAILABLE
sys.modules.pop('scipy.optimize')
import scipy.optimize
assert not entry.AVAILABLE
"""
    subprocess.run([sys.executable,'-c',script],env=dict(os.environ,DISCOPT_SHARED_SERVICE_MODELS='0'),check=True,capture_output=True,text=True)


def test_nested_models_do_not_reopen_feature_budget(monkeypatch):
    import discopt.modeling.core as core
    outer,inner=station(),station()
    seen=[]
    def refuse(model,*args):
        seen.append(model)
        return None
    def solve(model,time_limit=17.):
        if model is outer:
            active(inner,time_limit=17.)
        return SimpleNamespace()
    monkeypatch.setattr(feature,'prepare',refuse)
    active=active_solve(solve,monkeypatch)
    active(outer,time_limit=19.)
    assert seen == [outer]


def test_objective_service_cancellation_must_qualify_or_refuse():
    m=station()
    s,t0,t1,y0,y1,z=m._variables
    m.minimize((1e20*s+s)-1e20*s+2*y0+5*y1)
    assert feature.prepare(m) is None


def test_bypassed_incumbent_verification_refuses_without_preparation(monkeypatch):
    import discopt.modeling.core as core
    m=station()
    def fail(*args):
        raise AssertionError('unsupported route must not prepare')
    def solve(model,time_limit=17.,verify_incumbent=True):
        assert time_limit == 19. and verify_incumbent is False
        return SimpleNamespace()
    monkeypatch.setattr(feature,'prepare',fail)
    active=active_solve(solve,monkeypatch)
    active(m,time_limit=19.,verify_incumbent=False)


def test_pruned_frontiers_still_check_the_node_budget():
    raw=[('0','1',['0']*4)]
    num,den,nodes,complete=service_price(['1']*4,'10',raw,1.,5)
    assert Q(int(num),int(den)) == 0
    assert nodes > 5 and not complete


def test_cancelled_utilization_objective_refuses():
    m=station()
    s,t0,t1,y0,y1,z=m._variables
    m.minimize(s+2*y0+5*y1+1e10*t0-1e10*t0)
    assert feature.prepare(m) is None


@pytest.mark.parametrize('role',['service','load'])
def test_integral_recourse_is_outside_the_recognized_class(role):
    assert feature.prepare(station(integral=role)) is None


def test_setup_budget_precedes_lp_allocation(monkeypatch):
    stations, items, _, _ = feature.capture(station())
    chosen=feature.greedy(stations,len(items))
    monkeypatch.setattr(feature, '_csc_matrix', lambda *a,**k: pytest.fail('LP allocation after exhausted budget'))
    with pytest.raises(feature.Refuse,match='setup budget'):
        feature.numerical_prices(stations,len(items),chosen,time.perf_counter()+5,0,work=feature.SetupWork(time.perf_counter()+5,0))


def test_expiry_during_support_setup_stops_before_later_supports_and_native_work(monkeypatch):
    m = feature.Mode(0, 1, Q(20), Q(2), Q(1), Q(1), Q(1), Q(1), (), (), R=Q(1, 100))
    st = feature.Station(0, Q(3), Q(0), float('inf'), list(range(4)),
                         [Q(1)]*4, [Q(0)]*4, [m], (), ())
    clock, calls = [0.], []
    original = feature.integer_support
    def support(*args):
        assert not calls, 'a later support was reached after expiry'
        answer = original(*args)
        calls.append(1)
        clock[0] = .1
        return answer
    monkeypatch.setattr(feature.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(feature, 'integer_support', support)
    monkeypatch.setattr(feature, '_price', lambda *a: pytest.fail('native work after setup expiry'))
    with pytest.raises(feature.Refuse, match='deadline'):
        feature.paid_price(st, [Q(10)]*4, {}, .05, 0, work=feature.SetupWork(.05))
    assert calls == [1]


def test_proposal_lp_iterations_share_the_setup_budget(monkeypatch):
    stations, items, _, _ = feature.capture(station())
    chosen = feature.greedy(stations, len(items))
    work = feature.SetupWork(time.perf_counter()+5, 10000)
    calls = []
    def lp(*args, **kwargs):
        iterations = kwargs['options']['maxiter']
        assert 0 < iterations == work.limit-work.used
        calls.append(iterations)
        return SimpleNamespace(nit=iterations, success=False)
    monkeypatch.setattr(feature, '_linprog', lp)
    monkeypatch.setattr(feature, '_propose', lambda *a: pytest.fail('pricing after exhausted LP work'))
    with pytest.raises(feature.Refuse, match='LP iteration budget'):
        feature.numerical_prices(stations, len(items), chosen, work.end, 0, work=work)
    assert len(calls) == 1 and work.used == work.limit


def test_owner_and_preparation_share_two_second_cap(monkeypatch):
    import discopt.modeling.core as core
    observed = []
    def capture(model, work):
        observed.append(work.end-time.perf_counter())
        raise feature.Refuse('test refusal')
    monkeypatch.setattr(feature, 'capture', capture)
    monkeypatch.setattr(feature.time, 'perf_counter', lambda: 0.)
    for seconds in (19., .25):
        assert feature.prepare(station(), seconds) is None
    assert observed == [2., .25]
    seen = []
    monkeypatch.setattr(feature, 'prepare', lambda model, seconds, *args: seen.append(seconds))
    def solve(model, time_limit=17.):
        return SimpleNamespace(seconds=time_limit)
    active = active_solve(solve, monkeypatch)
    assert active(station(), time_limit=19.).seconds == 19.
    assert active(station(), time_limit=.25).seconds == .25
    assert seen == [2., .25]


def test_discovery_deadline_and_missing_incidence_refuse():
    m=station()
    with pytest.raises(feature.Refuse,match='deadline'):
        feature.capture(m,feature.SetupWork(time.perf_counter()-1))
    foreign=Model('foreign').continuous('foreign')
    m.subject_to(foreign <= 1)
    assert feature.prepare(m) is None


def test_marker_excludes_shared_import_but_deadline_counts_it(monkeypatch, capsys):
    import builtins
    observed, imports = [], []
    clock = [100.]
    m = station()
    monkeypatch.setattr(feature.time, 'perf_counter', lambda: clock[0])
    original_import = builtins.__import__
    def imported(name, *args, **kwargs):
        if name == 'discopt._relax.shared_service_models':
            clock[0] += .25
            imports.append(name)
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', imported)
    def capture(model, work):
        observed.append(work.end)
        clock[0] += .003
        raise feature.Refuse('test refusal')
    monkeypatch.setattr(feature, 'capture', capture)
    def solve(model, time_limit=19.):
        return time_limit
    assert active_solve(solve, monkeypatch)(m, time_limit=19.) == 19.
    assert imports == ['discopt._relax.shared_service_models']
    assert observed == [102.]
    marker = next(line for line in capsys.readouterr().err.splitlines()
                  if line.startswith('[feature] name=shared-service-models'))
    assert float(marker.rsplit('seconds=', 1)[1]) == pytest.approx(.003)
