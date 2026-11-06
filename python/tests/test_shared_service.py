"""Contracts of the exclusive shared-service separator."""
import math
from fractions import Fraction as Q
import numpy as np
import pytest
from discopt import Model
from discopt._relax.shared_service import Mode, coefficients, discover, prepare, reference


def model(form=4, *, mismatch=False, packing=True, link=True, c=2.0, alpha=3.0):
    m=Model();s=m.continuous('service',lb=0)
    t=[m.continuous(f'load{i}',lb=0,ub=1) for i in range(2)]
    y=[m.binary(f'mode{i}') for i in range(2)]
    extra=m.binary('other') if mismatch else None
    for i in range(2):
        z=extra if mismatch and i==0 else y[i]
        if link:m.subject_to(t[i]<=y[i])
        if form==1:m.subject_to(t[i]<=alpha*s/(c+s))
        elif form==2:m.subject_to(s*t[i]+c*t[i]-alpha*s<=0)
        elif form==3:m.subject_to(s*t[i]+c*t[i]-alpha*s*z<=0)
        else:m.subject_to(s*t[i]+c*t[i]*z-alpha*s*z<=0)
    if packing:m.subject_to(sum(y)<=1)
    m.subject_to(sum(t)>=0.5)
    m.minimize(s)
    return m,s,t,y


@pytest.mark.parametrize('form',[1,2,3,4])
def test_forms_and_heterogeneous_parameters(form):
    m,*_=model(form)
    groups,_=discover(m)
    assert len(groups)==1
    assert [(p.c,p.alpha) for p in groups[0]]==[(Q(2),Q(3))]*2
    rows=prepare(m,seconds=2)
    assert 8<=len(rows)<=128


@pytest.mark.parametrize('which',['mismatch','packing','link'])
def test_missing_or_different_premise_refuses(which):
    kw={which:False} if which!='mismatch' else {'mismatch':True}
    m,*_=model(**kw)
    assert not discover(m)[0]
    # In the mismatch counterexample, the conditional indicator is off while
    # the off-link indicator is on. A k=1 row would exclude a feasible load.
    if which=='mismatch':
        s,t,y,z=0,Q(9,10),1,0
        assert s*t+2*t*z-3*s*z==0 and t<=y and s<t*Q(2,3)


def test_reference_clamp_at_and_beyond_asymptote():
    assert reference(1,1,1)==128
    assert reference(2,1,1)==128
    assert reference(-1,1,1)==1
    assert reference(1,0,1)==1
    assert reference(math.nan,1,1)==1
    assert reference(0.5,1,1)==2


def test_final_merged_coefficients_weaken_exact_cut():
    # Independent anchors, signed k, repeated load column: merge in rationals.
    group=(Mode(0,1,2,Q(7,3),Q(11,5)),Mode(0,1,3,Q(2,7),Q(4,3)))
    for anchors in ([128,128],[-2.5,0],[1.25,3.125]):
        row=coefficients(group,anchors)
        exact_a=sum(p.c/p.alpha*Q(float(k))**2 for p,k in zip(group,anchors))
        assert Q(row[1])<=exact_a
        for p,k in zip(group,anchors):assert Q(row[p.indicator])<=-p.c*(Q(float(k))-1)**2
        assert row[0]==-1


def test_exact_cancellation_is_not_float_cancellation():
    m,s,t,y=model()
    # This is NOT an exclusivity proof. Stored contributions sum to 1 exactly;
    # evaluating left to right in binary64 can lose that constant.
    m._constraints[-2]=sum(y)-((1e16+sum(t)*0+1)-1e16)<=1
    assert not discover(m)[0]


def test_solve_owner_restores_on_exception_and_rederives(monkeypatch):
    from discopt.modeling.core import _solve_leaves_model_unchanged
    m,*_=model(); before=list(m._constraints)
    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE','1')
    seen=[]
    @_solve_leaves_model_unchanged
    def attempt(model,time_limit=10):
        seen.append(len(model._constraints));raise ValueError('intentional')
    with pytest.raises(ValueError,match='intentional'):attempt(m)
    assert seen[-1]>len(before) and m._constraints==before
    # Relaxing the packing premise must not reuse a cached plan.
    m._constraints.pop(-2)
    with pytest.raises(ValueError):attempt(m)
    assert seen[-1]==len(m._constraints)


def test_disabled_owner_does_not_discover(monkeypatch):
    from discopt.modeling.core import _solve_leaves_model_unchanged
    import discopt._relax.shared_service as ss
    monkeypatch.delenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE',raising=False)
    monkeypatch.setattr(ss,'prepare',lambda *a,**kw: pytest.fail('off path called prepare'))
    @_solve_leaves_model_unchanged
    def identity(m):return m
    m=Model();assert identity(m) is m


def test_refinement_accepts_long_affine_objective():
    m,s,*_=model()
    extra=[m.binary(f'irrelevant{i}') for i in range(140)]
    m.minimize(s+sum(0.1*v for v in extra))
    # Another LP may already have initialized HiGHS's global worker pool.
    from scipy.optimize import linprog
    assert linprog([1.0],bounds=[(0,1)],method='highs').success
    assert len(prepare(m,seconds=2))>8


@pytest.mark.parametrize('form',[1,4])
def test_enabled_solve_returns_correct_answer(form,monkeypatch):
    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE','1')
    m,*_=model(form)
    before=list(m._constraints)
    result=m.solve(time_limit=30,threads=1,deterministic=True,max_nodes=100)
    assert result.objective==pytest.approx(0.4,abs=1e-4)
    assert result.bound is None or result.bound<=0.4001
    assert m._constraints==before


@pytest.mark.parametrize('limit',[0,-1,math.nan])
def test_empty_or_invalid_time_budget_is_not_replaced(limit,monkeypatch):
    from discopt.modeling.core import _solve_leaves_model_unchanged
    import discopt._relax.shared_service as ss
    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE','1')
    monkeypatch.setattr(ss,'prepare',lambda *a,**kw: pytest.fail('no positive budget'))
    @_solve_leaves_model_unchanged
    def capture(m,time_limit=10):return time_limit
    result=capture(Model(),time_limit=limit)
    assert math.isnan(result) if math.isnan(limit) else result==limit



def test_nonfinite_reference_point_keeps_only_valid_seeds(monkeypatch):
    from types import SimpleNamespace
    import scipy.optimize
    m,*_=model()
    monkeypatch.setattr(scipy.optimize,'linprog',lambda *a,**kw: SimpleNamespace(success=True,x=np.full(len(m._variables),np.nan)))
    assert len(prepare(m,seconds=2))==8



def test_discovery_budget_discards_the_whole_plan():
    m,*_=model()
    # Reused source expressions still cost visits: no partial certified group
    # may survive after later rows exhaust the fixed discovery budget.
    con=m._constraints[0]
    m._constraints.extend([con]*30000)
    assert not discover(m)[0]



def test_nonmatching_owner_forwards_budget_exactly(monkeypatch):
    from discopt.modeling.core import _solve_leaves_model_unchanged
    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE','1')
    @_solve_leaves_model_unchanged
    def capture(m,time_limit=10):return time_limit
    assert capture(Model(),time_limit=12.0)==12.0
