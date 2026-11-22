"""Contracts of the exclusive shared-service separator."""
import math
from fractions import Fraction as Q
from types import SimpleNamespace
import numpy as np
import pytest
from discopt import Model
from discopt._relax.shared_service import Mode, coefficients, discover, prepare, reference


def shared_service_markers(capsys):
    return [
        line.split()[2:]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[feature] name=shared-service-perspective ")
    ]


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
    rows=prepare(m,rounds=16)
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
        exact_a=sum(p.c/p.alpha*Q(float(k))**2/2 for p,k in zip(group,anchors))
        assert Q(row[1])<=exact_a
        for p,k in zip(group,anchors):assert Q(row[p.indicator])<=-p.c*(Q(float(k))-1)**2/2
        assert row[0]==-0.5


def test_exact_cancellation_is_not_float_cancellation():
    m,s,t,y=model()
    # This is NOT an exclusivity proof. Stored contributions sum to 1 exactly;
    # evaluating left to right in binary64 can lose that constant.
    m._constraints[-2]=sum(y)-((1e16+sum(t)*0+1)-1e16)<=1
    assert not discover(m)[0]


@pytest.mark.parametrize("integer_role", ["load", "service"])
def test_integer_capacity_columns_refuse(integer_role):
    from discopt.validation.feasibility import verify_point

    m = Model()
    service_type = m.integer if integer_role == "service" else m.continuous
    load_type = m.integer if integer_role == "load" else m.continuous
    s = service_type("service", lb=0, ub=5)
    loads = [load_type(f"t{i}", lb=0, ub=2) for i in range(2)]
    modes = [m.binary(f"y{i}") for i in range(2)]
    for t, y in zip(loads, modes):
        m.subject_to(2**30 * t <= y)
        m.subject_to(2**20 * (s*t + t - s) <= 0)
    m.subject_to(sum(modes) <= 1)
    m.minimize(s)
    if integer_role == "load":
        # These stored loads violate the links. The verifier checks the rows
        # with both rounded to zero, while the cuts must cover the stored point.
        assert verify_point(m, np.array([0, 9e-6, 9e-6, 0, 0])).ok
    assert not discover(m)[0]
    assert not prepare(m)


@pytest.mark.parametrize("ratio", ["100", "invalid"])
def test_preparation_refuses_before_recentring(monkeypatch, capsys, ratio):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_RECENTRE", "1")
    monkeypatch.setenv("DISCOPT_RECENTRE_RATIO", ratio)
    m, *_ = model(2)
    m.continuous("offset", lb=1000, ub=1001)
    rows = prepare(m)
    assert rows.matched and not rows
    assert [line[:2] for line in shared_service_markers(capsys)] == [
        ["applicable=1", "acted=0"]
    ]
    monkeypatch.setenv("DISCOPT_RECENTRE", "0")
    assert prepare(m)


def test_preparation_refuses_inside_recentred_twin(monkeypatch):
    from discopt.solvers import _publication

    monkeypatch.setenv("DISCOPT_RECENTRE", "0")
    with _publication.recentred_inner():
        rows = prepare(model(2)[0])
    assert rows.matched and not rows


@pytest.mark.parametrize("forwarded", [False, True])
def test_explicit_solver_skips_preparation(monkeypatch, forwarded):
    from discopt.modeling.core import _solve_leaves_model_unchanged

    monkeypatch.setenv("DISCOPT_SHARED_SERVICE_PERSPECTIVE", "1")
    m, *_ = model(2)
    row_count = len(m._constraints)

    def capture(model, solver):
        assert len(model._constraints) == row_count
        return solver

    if forwarded:
        def run(model, **kwargs):
            return capture(model, kwargs["solver"])
    else:
        run = capture
    assert _solve_leaves_model_unchanged(run)(m, solver="scip") == "scip"


def test_bound_margin_covers_matrix_tolerance_at_zero():
    from discopt._relax.shared_service_tolerance import bound_margin
    from discopt.solver import _matrix_solution_feasible

    x = -(1e-6 + 5e-16)
    assert _matrix_solution_feasible([x], None, None, None, None, [(0, 1)])
    assert Q(-x) <= bound_margin(0)


def test_certified_load_box_covers_matrix_link_with_unbounded_load():
    from discopt._relax.shared_service import _discover
    from discopt._relax.shared_service_tolerance import qualify
    from discopt.solver import _matrix_solution_feasible

    m, _, loads, _ = model(2)
    for t in loads:
        t.ub = math.inf
    (group,), _, (capacities, links, packs) = _discover(m)
    errors, _, _ = qualify(m, group, capacities, links, packs[group])
    y = 1 + 1e-5
    t = y + 1e-6 + 1e-9 * y
    assert _matrix_solution_feasible([t, y], [[1, -1]], [0], None, None, None)
    assert Q(t) <= errors[group[0]][3]


@pytest.mark.parametrize("obstruction", ["float environment", "foreign column"])
def test_qualification_refuses_uncovered_premise(monkeypatch, obstruction):
    from discopt._relax.shared_service import _discover
    from discopt._relax import shared_service_tolerance as certificate

    m, _, loads, modes = model(2)
    if obstruction == "float environment":
        monkeypatch.setattr(certificate, "standard_float_environment", lambda: False)
    else:
        extra = m.continuous("extra", lb=0, ub=1)
        m._constraints[0] = loads[0] + extra - extra <= modes[0]
    (group,), _, (capacities, links, packs) = _discover(m)
    with pytest.raises(certificate.Refuse):
        certificate.qualify(m, group, capacities, links, packs[group])


def test_matrix_allowance_keeps_cancelling_coefficient_contributions():
    from discopt._relax.shared_service_tolerance import affine_magnitude, matrix_allowance

    m, _, (t, _), (y, _) = model(2)
    columns = {id(v): j for j, v in enumerate(m._variables)}
    count = [0]
    magnitude = affine_magnitude((2**20 * t + t - 2**20 * t <= y).body, columns, count)
    tcol, ycol = columns[id(t)], columns[id(y)]
    assert magnitude[tcol] == 2**21 + 1
    _, weights = matrix_allowance(magnitude, count[0])
    assert weights[tcol] > 2**20 * weights[ycol]


def test_literal_allowance_covers_exit_term_sum():
    from discopt._relax.shared_service_tolerance import Interval, expression, tolerance
    from discopt.solver import _nonlinear_point_excess
    from discopt._tape_nlp_evaluator import try_build

    m, *_ = model(2, c=1, alpha=1)
    con = m._constraints[1]
    columns = {id(v): j for j, v in enumerate(m._variables)}
    x = np.array([1e4, (1e4 + 1e-5) / 10001, 0, 1, 0])
    box = {j: Interval(Q(float(v)), Q(float(v))) for j, v in enumerate(x)}
    evaluator = try_build(m)
    lo, hi = np.full(len(m._constraints), -np.inf), np.zeros(len(m._constraints))
    assert _nonlinear_point_excess(evaluator, x, lo, hi, n_rows=2)[0] <= 1e-6
    residual = (Q(x[0]) + 1)*Q(x[1]) - Q(x[0])
    assert Q(1e-6) < residual <= tolerance(expression(con.body, columns, box), box)


def test_solve_owner_restores_on_exception_and_rederives(monkeypatch):
    from discopt.modeling.core import _solve_leaves_model_unchanged
    m,*_=model(); before=list(m._constraints)
    monkeypatch.delenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE',raising=False)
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
    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE','0')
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
    assert len(prepare(m,rounds=16))>8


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
    assert len(prepare(m,rounds=16))==8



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


@pytest.mark.parametrize('case',['off','packing','capacity','scaled-capacity'])
def test_source_tolerance_points_survive_actual_verifier(case):
    from discopt.validation.feasibility import verify_point
    m=Model();s=m.continuous('service',lb=0)
    t=[m.continuous(f't{i}',lb=0,ub=1) for i in range(2)]
    y=[m.binary(f'y{i}') for i in range(2)]
    for i in range(2):
        m.subject_to(t[i]<=y[i])
        scale=0.001 if case=='scaled-capacity' else 1.0
        m.subject_to(scale*(s*t[i]+t[i]*y[i]-s*y[i])<=0)
    scale=1e-13 if case=='packing' else 1.0
    m.subject_to(scale*sum(y)<=scale);m.minimize(s)
    point={'off':[0,1e-7,0,0,0],'packing':[1,.5,.5,1,1],
           'capacity':[127-0.0001,127/128,0,1,0],
           'scaled-capacity':[127-0.0001,127/128,0,1,0]}[case]
    point=np.asarray(point,dtype=float)
    assert verify_point(m,point).ok
    rows=prepare(m,rounds=1)
    if case=='packing':assert not rows
    else:assert rows
    m._constraints.extend(rows)
    assert verify_point(m,point).ok


def _tree_points(case):
    if case=='off':return [0,9e-5,0,0,0]
    if case=='capacity':return [0,9e-5,0,1,0]
    # Box, integrality and row allowances together: service below zero,
    # unrounded indicators, and loads 9.9e-5 above their links.
    s,y=-9e-7,(9e-6,9e-6) if case=='off-extreme' else (1-9e-6,9e-6)
    t=[y[0]+9.9e-5,y[1]+9.9e-5]
    if case=='capacity-extreme':t[0]=(9.9e-5+s*y[0])/(s+y[0])
    return [s,*t,*y]


@pytest.mark.parametrize('case',['off','capacity','off-extreme','capacity-extreme','packing'])
def test_source_points_the_tree_row_check_accepts_survive(case,monkeypatch):
    """The tree accepts an absolute 1e-4 row violation, unrounded; the verifier does not.

    off: the link t0 <= y0 is violated by 9e-5 with y0 = 0. capacity: the
    capacity row is violated by 9e-5 with y0 = 1. The extreme cases add the
    box and integrality allowances. packing: at scale 1e-5 the absolute
    allowance admits two selectors, so the separator must refuse.
    """
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solver import _check_constraint_feasibility
    from discopt.validation.feasibility import verify_point
    m=Model();s=m.continuous('service',lb=0)
    t=[m.continuous(f't{i}',lb=0,ub=1) for i in range(2)]
    y=[m.binary(f'y{i}') for i in range(2)]
    for i in range(2):
        m.subject_to(t[i]<=y[i])
        m.subject_to(s*t[i]+t[i]*y[i]-s*y[i]<=0)
    scale=1e-5 if case=='packing' else 1.0
    m.subject_to(scale*sum(y)<=scale);m.minimize(s)
    rows=prepare(m,rounds=16)
    n=len(m._constraints)
    if case=='packing':
        # Without row gradients the tree drops its distance cap and keeps the
        # absolute test alone; then it accepts two selectors.
        import discopt.validation.feasibility as feasibility
        def unavailable(*args,**kwargs):raise RuntimeError('no gradients')
        monkeypatch.setattr(feasibility,'screen_jacobian',unavailable)
        point=np.asarray([0,0,0,1,1],dtype=float)
        assert _check_constraint_feasibility(make_evaluator(m),point,[-1e20]*n,[0.0]*n)
        assert not rows
        return
    point=np.asarray(_tree_points(case),dtype=float)
    assert not verify_point(m,point).ok
    assert _check_constraint_feasibility(make_evaluator(m),point,[-1e20]*n,[0.0]*n)
    assert rows
    m._constraints.extend(rows)
    assert np.all(make_evaluator(m).evaluate_constraints(point)[n:]<0)


def test_link_constants_that_can_pass_through_subnormals_refuse():
    # Natively exact with gradual underflow; an evaluator that flushes
    # subnormals to zero accepts t0 = 2**50 with y0 = 0.
    m=Model();s=m.continuous('service',lb=0)
    t=[m.continuous(f't{i}',lb=0,ub=math.inf) for i in range(2)]
    y=[m.binary(f'y{i}') for i in range(2)]
    m.subject_to((((t[0]*2.0**-550)*2.0**-540)*2.0**550)*2.0**540<=y[0])
    m.subject_to(t[1]<=y[1])
    m.subject_to(y[0]+y[1]<=1)
    for i,alpha in enumerate((2.0**50,1.0)):
        m.subject_to(s*t[i]+t[i]*y[i]-alpha*s*y[i]<=0)
    m.minimize(s)
    assert not prepare(m,rounds=1)


def test_packing_with_subnormal_operands_keeps_flushed_points():
    from discopt._tape_nlp_evaluator import make_evaluator
    m,s,t,y=model(4,c=1.0,alpha=1.0)
    # Exactly y0 + y1 <= 1; flushing 2**-1030 to zero makes it 0 <= 2**-10.
    m._constraints[-2]=((2.0**1020)*(y[0]+y[1]))*2.0**-1030<=2.0**-10
    rows=prepare(m,rounds=16)
    point=np.asarray([.5,.33,.33,1,1],dtype=float)
    n=len(m._constraints)
    m._constraints.extend(rows)
    assert np.all(make_evaluator(m).evaluate_constraints(point)[n:]<=0)


def test_packing_premise_pays_any_summation_order():
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.modeling.core import Constant
    m,s,t,y=model(4,c=1.0,alpha=1.0)
    # Exactly y0 + y1 + 1 <= 2; summed left to right, M absorbs the sixteen 2**-4.
    M=Constant(2.0**50)
    S=sum((Constant(2.0**-4) for _ in range(15)),Constant(2.0**-4))
    m._constraints[-2]=M+(S-M)+(y[0]+y[1])<=2
    rows=prepare(m,rounds=16)
    point=np.asarray([.5,.33,.33,1,1],dtype=float)
    n=len(m._constraints)
    m._constraints.extend(rows)
    assert np.all(make_evaluator(m).evaluate_constraints(point)[n:]<=0)


def test_derivative_enclosure_pays_any_summation_order():
    from discopt._relax.shared_service_tolerance import Interval, expression
    m=Model();y0=m.binary('y0');y1=m.binary('y1')
    M,d=2.0**40,15/131072
    R=-M*y0
    for _ in range(40):R=R-d*y0
    jet=expression(M*y0+R+(40*d)*y0+(y0+y1),{id(y0):0,id(y1):1},
                   {0:Interval(Q(0),Q(1)),1:Interval(Q(0),Q(1))})
    # CPU JAX returns this derivative at y0 = 1; the exact one is 1.
    assert jet.grad[0].lo<=1.00457763671875<=jet.grad[0].hi


def test_constant_chains_that_fold_out_of_range_refuse():
    # Each constant is in range, but the tape folds the run into one
    # coefficient, 0.99*2**-1075, which rounds to zero.
    m,s,t,y=model(4,c=1.0,alpha=1.0)
    x=m.continuous('x',lb=2.0**1023,ub=2.0**1023)
    term=x
    for _ in range(10):term=term*2.0**-100
    term=term*(0.99*2.0**-75)
    m._constraints[-2]=2.0**-14*(y[0]+y[1])+term<=2.2069e-5
    assert not prepare(m,rounds=1)
    # The same run separated by negations, and a constant-expression factor.
    term=x*(0.99*2.0**-75)
    for _ in range(10):term=2.0**-100*(-term)
    m._constraints[-2]=2.0**-14*(y[0]+y[1])+term<=2.2069e-5
    assert not prepare(m,rounds=1)
    from discopt.modeling.core import Constant
    folded=Constant(2.0**-100)+Constant(0.0)
    assert type(folded) is not Constant
    m._constraints[-2]=2.0**-14*(y[0]+y[1])+x*folded<=2.2069e-5
    assert not prepare(m,rounds=1)
    # A run folded through sums: c*(t + 0*y0), eleven times.
    term=x
    for _ in range(11):term=2.0**-100*(term+0.0*y[0])
    m._constraints[-2]=2.0**-14*(y[0]+y[1])+term<=2.2069e-5
    assert not prepare(m,rounds=1)


def test_jax_evaluator_refuses(monkeypatch):
    # The JAX evaluator flushes subnormals and orders derivative products
    # differently from the enclosed evaluation.
    m,*_=model()
    assert prepare(m,rounds=1)
    monkeypatch.setenv('DISCOPT_NLP_EVAL','jax')
    m,*_=model()
    assert not prepare(m,rounds=1)


def test_refuses_two_selection_packing_and_negative_bounds():
    m,s,t,y=model();m._constraints[-2]=sum(y)<=2
    assert not discover(m)[0]
    for column in ('service','load0'):
        m,s,t,y=model();(s if column=='service' else t[0]).lb=-1
        assert not discover(m)[0]


def test_none_budget_and_signature_default(monkeypatch):
    from discopt.modeling.core import _solve_leaves_model_unchanged
    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE','1')
    @_solve_leaves_model_unchanged
    def capture(m,time_limit=7):return time_limit
    assert capture(Model(),time_limit=None) is None
    assert capture(Model())==7


def test_reference_work_is_deterministic(monkeypatch):
    import discopt._relax.shared_service as ss
    m,*_=model();first=prepare(m)
    monkeypatch.setattr(ss.time,'perf_counter',lambda:1e9)
    second=prepare(m)
    parser=ss.Parser(m)
    assert [parser.expression(c.body) for c in first]==[parser.expression(c.body) for c in second]


@pytest.mark.parametrize('kind',['affine','unsupported-nonlinear'])
def test_cheap_shape_gate_avoids_exact_parsing(kind,monkeypatch):
    import discopt._relax.shared_service as ss
    m=Model();y=[m.binary(f'y{i}') for i in range(2)]
    x=[m.continuous(f'x{i}',lb=0,ub=1) for i in range(5)]
    m.subject_to(sum(y)<=1)
    m.subject_to(sum(x)<=1 if kind=='affine' else x[0]*x[1]+sum(x[2:])<=1)
    monkeypatch.setattr(ss.Parser,'expression',lambda *a,**kw:pytest.fail('unnecessary exact parsing'))
    assert not discover(m)[0]


def test_wrong_capacity_does_not_parse_affine_premises(monkeypatch):
    import discopt._relax.shared_service as ss
    m=Model();y=[m.binary(f'y{i}') for i in range(2)]
    x=m.continuous('x',lb=0,ub=1);t=m.continuous('t',lb=0,ub=1)
    linear=sum(y)<=1;m.subject_to(linear);m.subject_to(x*x+t<=1)
    original=ss.Parser.expression
    def checked(self,expr,*args):
        assert expr is not linear.body
        return original(self,expr,*args)
    monkeypatch.setattr(ss.Parser,'expression',checked)
    assert not discover(m)[0]


def test_off_links_bound_declared_unbounded_loads():
    m,s,t,y=model()
    for v in t:v.ub=math.inf
    assert prepare(m,rounds=1)


def test_unbounded_service_does_not_overflow_added_rows():
    from discopt.validation.feasibility import verify_point
    m=Model();s=m.continuous('s',lb=0,ub=math.inf)
    t=[m.continuous(f't{i}',lb=0,ub=math.inf) for i in range(2)]
    y=[m.binary(f'y{i}') for i in range(2)]
    for i in range(2):
        m.subject_to(t[i]<=y[i]);m.subject_to(t[i]<=s/(1+s))
    m.subject_to(sum(y)<=1);m.minimize(s)
    x=np.asarray([np.finfo(float).max,0.,0.,0.,0.])
    assert verify_point(m,x).ok
    rows=prepare(m,rounds=1);assert rows
    m._constraints.extend(rows)
    assert verify_point(m,x).ok


def test_nonmatching_gate_does_not_import_certificate(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,'discopt._relax.shared_service_tolerance',None)
    assert not prepare(Model())


def test_interval_steps_remain_outward_short_dyadics():
    from discopt._relax.shared_service_tolerance import Interval
    exact=Q(1,3);box=Interval(exact,exact)
    for _ in range(100):
        box=(box+Interval(Q(1,7),Q(1,7)))*Interval(Q(1000,1001),Q(1000,1001))
        exact=(exact+Q(1,7))*Q(1000,1001)
        assert box.lo<=exact<=box.hi
        for endpoint in (box.lo,box.hi):
            assert endpoint==Q(float(endpoint))
            assert Q(endpoint).numerator.bit_length()<128
            assert Q(endpoint).denominator.bit_length()<128
    reciprocal=box.inv()
    assert reciprocal.lo<=1/exact<=reciprocal.hi


def test_array_power_prefilter_refuses_without_exact_parsing(monkeypatch):
    import discopt._relax.shared_service as ss
    m=Model();m.binary('y0');m.binary('y1');x=m.continuous('x',lb=0,ub=1)
    m.subject_to(x**np.array([2.,3.])<=np.array([1.,1.]))
    monkeypatch.setattr(ss.Parser,'expression',lambda *a,**kw:pytest.fail('nonscalar row parsed'))
    assert not discover(m)[0]


def test_matching_refusal_preserves_the_owner_budget(monkeypatch):
    from discopt.modeling import core
    from discopt._relax import shared_service as ss
    # Isolate the separator clock: patching time.perf_counter globally also
    # consumes ticks in other default-on proof gates.
    monkeypatch.setattr(core, '_TRIM_LOSS_CELLS', False)
    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE','1')
    monkeypatch.setattr(ss,'prepare',lambda m:ss.PreparedRows(matched=True))
    ticks=iter([10.,12.]);monkeypatch.setattr(core, '_time', SimpleNamespace(perf_counter=lambda:next(ticks)))
    @core._solve_leaves_model_unchanged
    def capture(m,time_limit=7):return time_limit
    assert capture(Model())==7


def test_actual_matching_refusal_reports_matched():
    m,*_=model();m._constraints[-2]=1e-13*m._constraints[-2].body<=0
    rows=prepare(m,rounds=1)
    assert not rows and rows.matched


def test_reference_lp_iterations_share_one_budget(monkeypatch):
    from types import SimpleNamespace
    import scipy.optimize
    m,*_=model();calls=[]
    def oracle(*args,**kwargs):
        calls.append(kwargs['options']['maxiter'])
        return SimpleNamespace(success=len(calls)==1,nit=650 if len(calls)==1 else 350,
                               x=np.asarray([0.,.25,.25,.5,.5]))
    monkeypatch.setattr(scipy.optimize,'linprog',oracle)
    assert len(prepare(m))>8
    assert calls==[1000,350]


@pytest.mark.parametrize('matched', [False, True])
@pytest.mark.parametrize('positional', [False, True])
def test_refused_owner_preserves_the_original_call(monkeypatch, matched, positional):
    import functools

    from discopt._relax import shared_service as ss
    from discopt.modeling.core import _solve_leaves_model_unchanged

    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE', '1')
    monkeypatch.setattr(ss, 'prepare', lambda m: ss.PreparedRows(matched=matched))
    seen = []

    def signature(m, time_limit=10, *, option=None):
        pass

    @functools.wraps(signature)
    def capture(*args, **kwargs):
        seen.append((args, kwargs))

    capture = _solve_leaves_model_unchanged(capture)
    m = Model()
    option = object()
    args = (m, 12) if positional else (m,)
    kwargs = {'option': option} if positional else {'time_limit': 12, 'option': option}
    capture(*args, **kwargs)
    assert seen == [(args, kwargs)]


@pytest.mark.parametrize('switch', ['0', '1'])
@pytest.mark.parametrize('entry', ['model', 'solver'])
def test_matching_model_keeps_reserved_highs_option_validation(monkeypatch, switch, entry):
    import discopt.solver as solver

    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE', switch)
    m, *_ = model()
    before = list(m._constraints)
    with pytest.raises(ValueError, match='cannot be set'):
        if entry == 'model':
            m.solve(time_limit=10, highs_options={'time_limit': 1})
        else:
            solver.solve_model(m, time_limit=10, highs_options={'time_limit': 1})
    assert m._constraints == before


@pytest.mark.parametrize('positional', [False, True])
def test_accepted_owner_deducts_preparation_and_preserves_other_arguments(monkeypatch, positional):
    import functools

    from discopt._relax import shared_service as ss
    from discopt.modeling import core

    # Isolate the separator clock: patching time.perf_counter globally also
    # consumes ticks in other default-on proof gates.
    monkeypatch.setattr(core, '_TRIM_LOSS_CELLS', False)
    monkeypatch.setenv('DISCOPT_SHARED_SERVICE_PERSPECTIVE', '1')
    m = Model()
    x = m.continuous('x', lb=0, ub=2)
    row = x <= 1
    monkeypatch.setattr(ss, 'prepare', lambda m: ss.PreparedRows([row], matched=True))
    ticks = iter([100.0, 102.0])
    monkeypatch.setattr(core, '_time', SimpleNamespace(perf_counter=lambda: next(ticks)))
    seen = []

    def signature(m, time_limit=10, extra=None, *, option=None):
        pass

    @functools.wraps(signature)
    def capture(*args, **kwargs):
        assert m._constraints == [row]
        seen.append((args, kwargs))

    capture = core._solve_leaves_model_unchanged(capture)
    extra, option = object(), object()
    if positional:
        capture(m, 12, extra, option=option)
        assert seen == [((m, 10.0, extra), {'option': option})]
    else:
        capture(m, time_limit=12, extra=extra, option=option)
        assert seen == [((m,), {'time_limit': 10.0, 'extra': extra, 'option': option})]
    assert m._constraints == []


def test_stack_capacity_guard_survives_python_optimization():
    import subprocess
    import sys

    code = '''
from discopt.modeling import core
original = core._functools.wraps

def larger_frame(fn):
    decorate = original(fn)
    def apply(wrapper):
        wrapper = decorate(wrapper)
        wrapper.__code__ = wrapper.__code__.replace(co_stacksize=9)
        return wrapper
    return apply

core._functools.wraps = larger_frame
try:
    core._solve_leaves_model_unchanged(lambda model: None)
except RuntimeError as error:
    if "pinned stack capacity" not in str(error):
        raise
else:
    raise RuntimeError("optimized Python removed the stack-capacity guard")
'''
    subprocess.run([sys.executable, '-O', '-c', code], check=True, timeout=30)


def test_rewrite_retries_after_restoring_rows_and_bounds(monkeypatch, capsys):
    from discopt.modeling.core import SolveResult, _counts_solve_depth, _solve_leaves_model_unchanged
    from discopt._rust import PyTreeManager
    from discopt.solvers import _publication

    monkeypatch.setenv("DISCOPT_SHARED_SERVICE_PERSPECTIVE", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m, _, loads, _ = model(1)
    source_rows = tuple(m._constraints)
    calls = []

    @_counts_solve_depth
    @_solve_leaves_model_unchanged
    def run(model, time_limit=10):
        calls.append(time_limit)
        rewritten = Model()
        if len(calls) == 1:
            assert len(model._constraints) > len(source_rows)
            # Mimic root propagation after the added rows enter presolve.
            loads[0].ub = 0.8
            route = _publication.open_solve_route()
            try:
                tree = PyTreeManager(1, [0.0], [1.0], [], [], "best_first")
                tree.initialize()
                seed = _publication.seed_feature_bound("discarded-seed", model, tree, 1.0, starts=[])
                assert seed is not None
                _publication.observe_price(0.5)
                _publication.apply_lift(model, rewritten)
            finally:
                _publication.close_solve_route(route)
            pytest.fail("the augmented solve adopted a rewrite")
        assert all(a is b for a, b in zip(model._constraints, source_rows, strict=True))
        assert float(loads[0].ub) == 1.0
        assert _publication.apply_lift(model, rewritten) is rewritten
        result = SolveResult(status="feasible", objective=2.0, bound=0.5)
        result.root_bound = 0.25
        return result

    result = run(m)
    assert result.bound is None and result.root_bound is None
    assert result.solver_stats["certificate/feature_bound_crossing"] == "discarded-seed"
    first, retry = calls
    assert 0 < retry <= first < 10
    markers = shared_service_markers(capsys)
    assert [line[:2] for line in markers] == [["applicable=1", "acted=0"]] * 2
    assert all(float(line[2].split("=")[1]) > 0 for line in markers)

    ordinary = _solve_leaves_model_unchanged(lambda model: SimpleNamespace())
    ordinary(m)
    installed, completed = shared_service_markers(capsys)
    assert installed[:2] == ["applicable=1", "acted=0"]
    assert completed == ["applicable=1", "acted=1", "seconds=0.000000"]


def test_preparation_refuses_inside_adopted_rewrite():
    from discopt.solvers import _publication

    m, *_ = model(1)
    token = _publication.open_solve_route()
    try:
        _publication.apply_lift(Model(), m)
        rows = prepare(m)
        assert rows.matched and not rows
    finally:
        _publication.close_solve_route(token)


@pytest.mark.parametrize("route", ["model", "direct", "denominator"])
def test_real_rewrite_retries_source(monkeypatch, capsys, route):
    from discopt._relax import factorable_reform, soc_rewrite
    from discopt.solver import solve_model

    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")

    def source():
        if route == "denominator":
            m, s, _, _ = model(1)
            s.ub = 4
            x = m.continuous("x", lb=0, ub=2)
            d = m.continuous("d", lb=1, ub=2)
            m.subject_to(x**2 / d >= 0.5)
            m.minimize(s + x + 2*d)
        else:
            m, s, loads, _ = model(2, c=1, alpha=1)
            for i, t in enumerate(loads):
                m._constraints[2*i + 1] = 0.25*(s + t)**2 + 1 <= 0.25*(s - t + 2)**2
        return m

    proposals = []
    if route == "denominator":
        rewrite = factorable_reform.factorable_reformulate

        def observe(model, **kwargs):
            candidate = rewrite(model, **kwargs)
            if candidate is not model:
                proposals.append(len(model._constraints))
            return candidate

        monkeypatch.setattr(factorable_reform, "factorable_reformulate", observe)
    else:
        rewrite = soc_rewrite.rewrite_squared_soc_rows

        def observe(model, **kwargs):
            candidate, rows = rewrite(model, **kwargs)
            if rows:
                proposals.append(len(model._constraints))
            return candidate, rows

        monkeypatch.setattr(soc_rewrite, "rewrite_squared_soc_rows", observe)

    def solve(switch):
        monkeypatch.setenv("DISCOPT_SHARED_SERVICE_PERSPECTIVE", switch)
        m = source()
        rows = tuple(m._constraints)
        solve = solve_model if route == "direct" else Model.solve
        result = solve(m, time_limit=30, threads=1, deterministic=True, max_nodes=2)
        assert all(a is b for a, b in zip(m._constraints, rows, strict=True))
        return len(rows), (result.status, result.objective, result.bound, result.root_bound, result.node_count)

    source_count, off = solve("0")
    assert proposals == [source_count]
    proposals.clear()
    assert not shared_service_markers(capsys)
    _, on = solve("1")
    assert len(proposals) == 2 and proposals[0] > proposals[1] == source_count
    assert on == off
    markers = shared_service_markers(capsys)
    assert sum(line[0] == "applicable=1" for line in markers) == 2
    assert all(line[1] == "acted=0" for line in markers)
