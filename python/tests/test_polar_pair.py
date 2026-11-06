"""Polar pair validity and the exported-row numerical contract."""
import math
from fractions import Fraction as F
import numpy as np
import pytest
from discopt._relax.polar_pair import direction, certified_row, supports, ACTIVE


def test_unbounded_square_cleanup_witness_is_refused():
    a,b,c=F(1,2**21),F(0),1-F(1,2**40)
    assert a*a+b*b+c*c<1
    proposal={0:2*a,1:2*b,2:c-1,3:-c-1}
    assert certified_row(proposal) is None
    point=[F(2**22),F(0),F(2**44),F(1)]
    assert sum(proposal[i]*point[i] for i in proposal)<0
    assert F(1,2**20)*point[0]-2*point[3]==2


@pytest.mark.parametrize('n',[2,3])
def test_directions_certify_stored_dyadics(n):
    for values in [(1e300,-1e300,1e-300)[:n],(3,4,-5)[:n],(0,0,1)[:n]]:
        d=direction(values)
        if any(values):
            assert d is not None and sum(v*v for v in d)<=1
            assert all(F(float(v))==v for v in d)
        else:
            assert d is None


def test_rotated_supports_allow_signed_and_zero_factors():
    specs=[(0,1,1,2,None,3)]
    cuts=supports(specs,np.array([2.,3.,1.,1.]))
    assert cuts
    for xi,xj in [(-2,3),(2,-3),(-2,-3),(0,5),(1e6,1e-6)]:
        for phi in [-3.,0.,.2,2.]:
            p=xi*xj*math.cos(phi);q=xi*xj*math.sin(phi)
            point=[p,q,xi*xi,xj*xj]
            for row,rhs in cuts:
                assert sum(v*point[i] for i,v in row.items())<=rhs+1e-9*max(1,xi*xi,xj*xj)


@pytest.mark.parametrize('sign',[-1,1])
def test_one_scale_support(sign):
    cuts=supports([(0,1,1,2,sign,None)],np.array([3.,4.,sign*2.]))
    assert cuts
    for phi in [-2.,0.,.7]:
        x=sign*2;point=[x*math.cos(phi),x*math.sin(phi),x]
        assert all(sum(v*point[i] for i,v in row.items())<=rhs+1e-12 for row,rhs in cuts)


def test_scoped_trig_uses_safe_range(monkeypatch):
    from discopt._relax.convexity import interval as iv
    monkeypatch.setenv('DISCOPT_POLAR_PAIR_CONES','1')
    token=ACTIVE.set(True)
    try:
        for fn in (iv.sin,iv.cos):
            out=fn(iv.Interval(np.array(1e16),np.array(1e16)))
            assert out.lo==-1 and out.hi==1
    finally:
        ACTIVE.reset(token)


def test_native_build_sharing_and_cones(monkeypatch):
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax.uniform_relax import build_uniform_relaxation
    m=Model('polar')
    x=m.continuous('x',lb=.9,ub=1.1);y=m.continuous('y',lb=.9,ub=1.1)
    a=m.continuous('a',lb=-.26,ub=.26)
    p=x*y*dm.cos(a);q=x*y*dm.sin(a)
    m.subject_to(p+q>=0)
    m.subject_to(x*y*dm.cos(-a)-x*y*dm.sin(-a)>=0)
    m.minimize(p+q)
    monkeypatch.setenv('DISCOPT_POLAR_PAIR_CONES','1');monkeypatch.setenv('DISCOPT_POLAR_SHARING','1')
    rel=build_uniform_relaxation(m)
    assert rel.model._polar_specs


def test_disabled_build_does_not_run_polar_gate(monkeypatch):
    from discopt._relax import polar_pair as pp
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax.uniform_relax import build_uniform_relaxation
    for k in ('DISCOPT_POLAR_PAIR_CONES','DISCOPT_POLAR_SHARING','DISCOPT_POLAR_ANGLE_BOUNDS'):
        monkeypatch.delenv(k,raising=False)
    monkeypatch.setattr(pp,'prefilter',lambda m: (_ for _ in ()).throw(AssertionError('off scanned')))
    m=Model();x=m.continuous('x',lb=0,ub=1);m.minimize(x*x)
    assert build_uniform_relaxation(m).n_orig==1


def test_symmetric_angle_chord_and_source_rows_preserved(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation
    m=Model();x=m.continuous('x',lb=.9,ub=1.1);y=m.continuous('y',lb=.9,ub=1.1)
    a=m.continuous('a',lb=-2,ub=2);b=m.continuous('b',lb=-2,ub=2)
    m.subject_to(a-b<=.26);m.subject_to(a-b>=-.26)
    m.subject_to(x*y*dm.sin(a-b)>=-.1);m.minimize(x*y*dm.cos(a-b))
    original=(tuple(m._variables),tuple(m._constraints),m._objective)
    monkeypatch.setenv('DISCOPT_POLAR_PAIR_CONES','1');monkeypatch.setenv('DISCOPT_POLAR_ANGLE_BOUNDS','1')
    rel=build_uniform_relaxation(m)
    assert original==(tuple(m._variables),tuple(m._constraints),m._objective)
    res=rel.model.solve(backend='simplex',time_limit=5)
    assert res.bound is not None and .75<float(res.bound)<.9*.9*math.cos(.26)+1e-5


def test_sign_crossing_one_scale_refuses(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation
    m=Model();x=m.continuous('x',lb=-1,ub=1);a=m.continuous('a',lb=-2,ub=2)
    m.minimize(x*dm.cos(a));m.subject_to(x*dm.sin(a)>=-.5)
    monkeypatch.setenv('DISCOPT_POLAR_PAIR_CONES','1')
    assert not build_uniform_relaxation(m).model._polar_specs


@pytest.mark.parametrize("binary_kind",["binary","integer"])
def test_factored_switch_exposure_has_both_native_pair_classes(monkeypatch,binary_kind):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation
    m=Model();x=m.continuous('x',lb=.9,ub=1.1);y=m.continuous('y',lb=.9,ub=1.1)
    z=m.binary('z') if binary_kind=='binary' else m.integer('z',lb=0,ub=1)
    a=m.continuous('a',lb=-.26,ub=.26)
    m.minimize(z*(x*x-x*y*dm.cos(a)))
    m.subject_to(z*(y*y+x*y*dm.sin(a))>=-.1)
    monkeypatch.setenv('DISCOPT_POLAR_PAIR_CONES','1')
    monkeypatch.setenv('DISCOPT_POLAR_PAIR_PERSPECTIVE','1')
    rel=build_uniform_relaxation(m)
    specs=rel.model._polar_specs
    assert len(specs)>=2 and rel.model._polar_counts["perspective"]>0
    assert len(m._variables)==4 and len(m._constraints)==1


def test_factored_one_scale_is_recognized_before_preprocessing(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation
    m=Model();r=m.continuous('r',lb=.1,ub=2)
    a=m.continuous('a',lb=-.2,ub=.2);b=m.continuous('b',lb=-.2,ub=.2)
    # The mixed nontrigonometric term must remain in the additive identity.
    m.minimize(r*(dm.cos(a)+dm.cos(b)))
    m.subject_to(r*(dm.sin(a)+dm.sin(b)+a)>=-.1)
    monkeypatch.setenv('DISCOPT_POLAR_PAIR_CONES','1')
    rel=build_uniform_relaxation(m)
    assert rel.model._polar_counts['base']==2


def test_refused_outer_solve_cannot_activate_on_inherited_bounds(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation
    from discopt._relax.polar_pair import scoped
    monkeypatch.setenv('DISCOPT_POLAR_PAIR_CONES','1')
    outer=Model();x=outer.continuous('x',lb=0,ub=1);outer.minimize(x)
    inner=Model();r=inner.continuous('r',lb=0,ub=1);a=inner.continuous('a',lb=-1,ub=1)
    inner.minimize(r*dm.cos(a));inner.subject_to(r*dm.sin(a)>=0)
    @scoped
    def solve_model(model):
        return build_uniform_relaxation(inner)
    assert not solve_model(outer).model._polar_specs


def test_canonicalization_budget_refuses_before_preprocessing(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax import canonical_expr as ce
    from discopt._relax.polar_pair import scoped,ACTIVE
    m=Model();x=m.continuous('x',lb=0,ub=1);a=m.continuous('a',lb=0,ub=1)
    m.minimize(x*dm.cos(a));m.subject_to(x*dm.sin(a)>=0)
    monkeypatch.setenv('DISCOPT_POLAR_PAIR_CONES','1')
    def exhausted(*args,**kwargs):raise ce.RelaxationBuildAborted('budget')
    monkeypatch.setattr(ce,'canonicalize',exhausted)
    @scoped
    def solve_model(model):return ACTIVE.get()
    assert solve_model(m) is False


def test_angle_transfer_never_widens_an_existing_argument_box(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.model_utils import flat_variable_bounds
    from discopt._relax.uniform_relax import _Builder
    from discopt._relax.polar_pair import prepare,ACTIVE
    m=Model();r=m.continuous('r',lb=1,ub=2);a=m.continuous('a',lb=-.1,ub=.1)
    m.minimize(r*dm.cos(a));m.subject_to(r*dm.sin(a)>=-.2)
    m.subject_to(a>=-.26);m.subject_to(a<=.26)
    lb,ub=flat_variable_bounds(m);ctx=_Builder(m,lb,ub)
    dag=ctx._analysis.dag
    arg=next(n.children[0] for n in dag.nodes if n.kind=='call' and n.payload=='cos')
    old=ctx.bounds(arg)
    monkeypatch.setenv('DISCOPT_POLAR_ANGLE_BOUNDS','1')
    token=ACTIVE.set(True)
    try:prepare(ctx,dag)
    finally:ACTIVE.reset(token)
    assert ctx.bounds(arg)==old
