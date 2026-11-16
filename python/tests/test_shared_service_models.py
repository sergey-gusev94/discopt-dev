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


def station(opening=2, conditional=False, scale=1., integral=None):
    model = Model('station-contract')
    s = (model.integer if integral=='service' else model.continuous)('s', lb=0)
    ts = [(model.integer if integral=='load' and k==0 else model.continuous)(f't{k}', lb=0, ub=2 if integral=='load' and k==0 else 1) for k in range(2)]
    ys = [model.binary(f'y{k}') for k in range(2)]
    z = model.binary('z')
    model.subject_to(scale*(z-1) == 0)
    model.subject_to(ys[0]+ys[1] <= 1)
    model.subject_to(z-4*ts[0]-8*ts[1] == 0)
    for t, y in zip(ts, ys):
        model.subject_to(t-y <= 0)
        model.subject_to(s*t+t-s*y <= 0 if conditional else t-s/(1+s) <= 0)
    model.minimize(s+opening*ys[0]+(2*opening+1)*ys[1])
    return model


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
    monkeypatch.setattr(core, '_SHARED_SERVICE_MODELS_ENABLED', False)
    baseline = core._solve_leaves_model_unchanged(solve)
    active = entry.enabled_solve(solve, baseline)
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
    monkeypatch.setattr(core, '_SHARED_SERVICE_MODELS_ENABLED', False)
    baseline = core._solve_leaves_model_unchanged(solve)
    entry.enabled_solve(solve, baseline)(m, time_limit=19.)
    assert tuple(m._constraints) == rows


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
    values=[]
    for state in ('0', '1'):
        env=dict(os.environ, DISCOPT_SHARED_SERVICE_MODELS=state)
        p=subprocess.run([sys.executable,'-c',script],text=True,capture_output=True,env=env,check=True)
        values.append(json.loads(p.stdout.strip().splitlines()[-1]))
    assert values[0] == values[1]
    if sys.version_info[:2] == (3, 12):
        # Pinned baseline a624e0f2, not just the candidate's own off path.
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
    monkeypatch.setattr(core,'_SHARED_SERVICE_MODELS_ENABLED',False)
    active=entry.enabled_solve(solve,core._solve_leaves_model_unchanged(solve))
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
    monkeypatch.setattr(core,'_SHARED_SERVICE_MODELS_ENABLED',False)
    active=entry.enabled_solve(solve,core._solve_leaves_model_unchanged(solve))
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


def test_discovery_deadline_and_missing_incidence_refuse():
    m=station()
    with pytest.raises(feature.Refuse,match='deadline'):
        feature.capture(m,feature.SetupWork(time.perf_counter()-1))
    foreign=Model('foreign').continuous('foreign')
    m.subject_to(foreign <= 1)
    assert feature.prepare(m) is None
