"""Observable structural and certificate contracts of frustrated cycles."""
from fractions import Fraction as F
import itertools
import math
import re

import pytest
import discopt.modeling as dm
from discopt._relax.frustrated_cycles import Acceptance, Refusal, acceptance_endpoint, capture, certify


def triangle(*, continuous=False, maximize=False):
    m = dm.Model()
    x = [m.continuous(f'x{i}', lb=0, ub=1) if continuous else m.binary(f'x{i}') for i in range(3)]
    objective = sum(x) - x[0]*x[1] - x[1]*x[2] - x[0]*x[2]
    # Max-cut triangle: max sum x - sum products, upper bound one.
    if maximize:
        m.maximize(objective)
    else:
        m.minimize(-objective)
    return m


@pytest.mark.parametrize('continuous,maximize', list(itertools.product([False, True], repeat=2)))
def test_full_box_bound_and_lattice(continuous, maximize):
    data = capture(triangle(continuous=continuous, maximize=maximize))
    # Three product atoms have odd sign parity; no anchor field remains.
    assert len(data.atoms) == 3
    assert data.constant == F(-3, 2)
    bound, support = certify(data, [([0, 1, 2], .5)])
    assert bound == -1
    assert support == [(0, 1, 2)]
    for x in itertools.product([F(0), F(1, 3), F(1, 2), F(1)], repeat=3):
        value = -sum(x) + x[0]*x[1] + x[1]*x[2] + x[0]*x[2]
        assert value >= bound


def test_interrupted_overloaded_proposal_is_scaled_not_trusted():
    data = capture(triangle())
    bound, _ = certify(data, [([0, 1, 2], 8.), ([0, 1, 2], 16.)])
    assert bound == -1
    empty, support = certify(data, [])
    assert empty == -1  # full-box lattice rounds the termwise -1.5
    assert support == []


@pytest.mark.parametrize('support', [
    [([0, 1], .5)], [([0, 1, 5], .5)], [([0, 1, 2], -.5)],
    [([0, 1, 2], math.inf)], [([False, 1, 2], .5)],
])
def test_corrupted_support_refuses(support):
    with pytest.raises(Refusal):
        certify(capture(triangle()), support)


def test_side_rows_only_gate_the_predictor_not_cycle_validity():
    m = triangle(continuous=True)
    m.subject_to(m._variables[0] + m._variables[1] <= 1)
    assert capture(m).constant == F(-3, 2)
    m.subject_to(m._variables[0] + m._variables[1] <= .9)
    with pytest.raises(Refusal, match='half-point'):
        capture(m)


def test_continuous_square_refuses_and_fixed_values_are_substituted():
    m = triangle(continuous=True)
    m.minimize(m._objective.expression + m._variables[0]**2)
    with pytest.raises(Refusal, match='non-multiaffine'):
        capture(m)
    m = triangle()
    fixed = m.continuous('fixed', lb=2, ub=2)
    m.minimize(m._objective.expression + 3*fixed)
    data = capture(m)
    assert data.constant == F(9, 2)
    assert certify(data, [([0,1,2], .5)])[0] == 5


@pytest.mark.parametrize('a,c,sense', [(2.,3.,'>='),(-2.,3.,'<='),(2.,-3.,'<='),(-2.,-3.,'>=')])
def test_carrier_orientation_scaling_and_offset(a,c,sense):
    m = triangle()
    expression = m._objective.expression
    z = m.continuous('z', lb=-math.inf, ub=math.inf)
    # c*z >= expression for minimization, all four coefficient orientations.
    body = a*z-a/c*expression
    m.subject_to(body >= 0 if sense == '>=' else body <= 0)
    m.minimize(c*z + 7)
    data = capture(m)
    assert data.carrier is not None
    # 2/3 is stored in binary64; do not silently round its normalization to one.
    expected = F(7) - F(abs(c))/F(abs(a))*F(abs(a/c))
    assert certify(data, [([0,1,2], .5)])[0] == expected


def test_negated_carrier_keeps_the_same_exact_normalization():
    m = triangle()
    expression = m._objective.expression
    z = m.continuous('z', lb=-math.inf, ub=math.inf)
    m.subject_to(-2*z+2*expression <= 0)
    m.minimize(z)
    data = capture(m)
    assert data.multiplier == F(-1,2)
    assert certify(data, [([0,1,2], .5)])[0] == -1


def test_compiled_search_has_hard_budgets_and_exactly_checkable_output():
    from discopt._rust import frustrated_cycle_pack
    data = capture(triangle())
    graph = [(u,v,float(c),odd) for u,v,c,odd in data.atoms]
    short, long, wedges, scans, finished = frustrated_cycle_pack(3,graph,10_000,1_000,1_000)
    assert wedges <= 1_000 and scans <= 10_000 and finished
    assert certify(data,short)[0] == certify(data,long)[0] == -1
    short, long, wedges, scans, finished = frustrated_cycle_pack(3,graph,0,0,0)
    assert (short,long,wedges,scans,finished) == ([],[],0,0,False)


def test_compiled_oracle_rows_are_valid_at_every_binary_corner():
    from discopt._rust import frustrated_cycle_separate
    # A five-cycle reached through a zero-cost bridge tests odd-part extraction.
    graph = [(0,1,1.,False),(1,2,1.,False),(2,3,1.,False),
             (3,4,1.,False),(4,5,1.,False),(1,5,1.,False)]
    values = [0.,0.,0.,0.,0.,1.]
    rows, scans = frustrated_cycle_separate(6,graph,values,1_000,100,32)
    assert rows and scans <= 1_000
    for row in rows:
        assert len(row) == 5 and sum(odd for _,odd in row) % 2 == 1
        assert sum(1-values[e] if odd else values[e] for e,odd in row) < 1
        for x in itertools.product([0,1],repeat=6):
            t = [x[u]+x[v]-2*x[u]*x[v] for u,v,_,_ in graph]
            assert sum(1-t[e] if odd else t[e] for e,odd in row) >= 1


@pytest.mark.parametrize('edges', [[(0,0,1.,True)],[(0,3,1.,True)],
                                  [(0,1,-1.,True)],[(0,1,1.,True),(1,0,1.,False)]])
def test_compiled_search_refuses_invalid_graphs(edges):
    from discopt._rust import frustrated_cycle_pack
    with pytest.raises(ValueError):
        frustrated_cycle_pack(3,edges,100,100,100)


def test_accepted_product_tolerance_corner_pays_the_lifted_objective():
    data = capture(triangle())
    eps = F(1,1_000_000)
    x = [1-eps,eps,eps]
    lifted = {(0,1):-eps,(0,2):-eps,(1,2):-eps}
    for (i,j), y in lifted.items():
        # The native AND checks and the resultant's accepted bound excursion.
        assert -eps <= y <= 1+eps
        assert y <= min(1,x[i],x[j])+eps
        assert y >= x[i]+x[j]-1-eps
    objective = -sum(x)+sum(lifted.values())
    assert objective < -1  # This point really exercises the acceptance payment.
    allowance = Acceptance([F(0)]*3, product={m:abs(y-x[m[0]]*x[m[1]]) for m,y in lifted.items()})
    assert F(acceptance_endpoint(data,F(-1),allowance)) <= objective


def test_relative_carrier_residual_at_large_side_is_not_absolute_tolerance():
    m = triangle()
    expression = m._objective.expression
    z = m.continuous('z',lb=-math.inf,ub=math.inf)
    side = F(100_000_000)
    m.subject_to(z-expression >= float(side))
    m.minimize(z)
    data = capture(m)
    eps = F(1,1_000_000)
    accepted_objective = side-1-99
    activity = accepted_objective+1
    assert (side-activity)/max(1,abs(side),abs(activity)) <= eps
    allowance = Acceptance([F(0)]*4,carrier_absolute=eps*side/(1-eps))
    assert F(acceptance_endpoint(data,side-1,allowance)) <= accepted_objective


def test_raw_binary_square_pricing_uses_original_projection_polynomial():
    m = triangle()
    m.minimize(m._objective.expression-3*m._variables[0]**2)
    data = capture(m)
    assert data.original_polynomial[(0,0)] == -3
    assert (0,0) not in data.polynomial
    eps = F(1,1_000_000)
    x = [1+eps,F(1),F(0)]
    original_objective = -sum(x)+x[0]*x[1]+x[1]*x[2]+x[0]*x[2]-3*x[0]*x[0]
    allowance = Acceptance([eps,F(0),F(0)],original_pricing=True)
    assert F(acceptance_endpoint(data,F(-4),allowance)) <= original_objective


def test_endpoint_pays_the_quadratic_excursion_of_an_independent_binary():
    import numpy as np
    from discopt._relax.frustrated_cycles import _evaluate
    from discopt.validation.feasibility import verify_point
    m=triangle();y=m.binary('independent')
    m.minimize(m._objective.expression-3*y**2)
    data=capture(m);bound,_=certify(data,[])
    point=np.array([1.,0.,0.,1.+9e-7])
    assert verify_point(m,point,with_objective=True).ok and bound==F(-4)
    delta=F(point[-1])-1
    # The other coordinates are exact. No unrelated payment may hide delta^2.
    allowance=Acceptance([F(0),F(0),F(0),delta],original_pricing=True)
    price=_evaluate(data.original_polynomial,list(map(F,point)))
    assert price==bound-6*delta-3*delta**2
    assert F(acceptance_endpoint(data,bound,allowance))<=price


def test_endpoint_inverts_a_tight_relative_carrier_residual():
    import numpy as np
    from discopt.validation.feasibility import verify_point
    m=triangle();q=m._objective.expression
    z=m.continuous('carrier',lb=-math.inf,ub=math.inf)
    m.subject_to(z-q>=0);m.minimize(z)
    data=capture(m);bound,_=certify(data,[])
    point=np.array([1.,0.,0.,-1.-9e-7])
    assert verify_point(m,point,with_objective=True).ok and bound==F(-1)
    price=F(point[-1]);residual=bound-price
    # Exact binary coordinates and zero absolute error isolate relative inversion.
    allowance=Acceptance([F(0)]*4,carrier_relative=residual/abs(price))
    assert F(acceptance_endpoint(data,bound,allowance))<=price


def test_incomplete_or_uninvertible_acceptance_refuses():
    data = capture(triangle())
    with pytest.raises(Refusal,match='coordinate'):
        acceptance_endpoint(data,F(-1),Acceptance([]))
    with pytest.raises(Refusal,match='inversion'):
        acceptance_endpoint(data,F(-1),Acceptance([F(0)]*3,objective_relative=F(9,10)))


def test_fortet_acceptance_and_missing_native_premise():
    from discopt._relax.binary_multilinear_reform import reformulate_binary_multilinear
    from discopt._relax.frustrated_cycles import _fortet, native_allowance
    m=triangle()
    data=capture(m)
    linear=reformulate_binary_multilinear(m)
    assert linear is not m
    product,_,deviations=_fortet(data,linear)
    assert len(product)==3
    allowance,_=native_allowance(data,linear,product=deviations)
    floor=acceptance_endpoint(data,F(-1),allowance)
    assert -1.1<floor<-1
    linear._constraints.pop()
    with pytest.raises(Refusal,match='premise'):
        _fortet(data,linear)


def test_stored_ast_magnitude_keeps_cancelled_intermediates():
    from discopt._relax.frustrated_cycles import native_allowance
    m=triangle()
    m.minimize(m._objective.expression+2.**60-2.**60)
    data=capture(m)
    allowance,_=native_allowance(data,m,raw=True)
    assert allowance.objective_absolute>100


def test_rejected_preparation_leaves_no_model_state():
    from discopt._relax.frustrated_cycles import prepare
    m=dm.Model()
    x=m.continuous('x',lb=-1,ub=1)
    m.minimize(x*x)
    before=set(vars(m))
    remaining=prepare(m,10,True)
    from discopt.modeling.core import SolveResult
    from discopt._relax.frustrated_cycles import finish
    # A temporary model-owned refusal ticket prevents the worker from retrying.
    finish(m,SolveResult(status="time_limit",gap_certified=False),raw=True)
    assert set(vars(m))==before
    assert 9<remaining<=10


def test_fixed_substitution_does_not_publish_without_native_witness():
    from discopt._relax.frustrated_cycles import native_allowance
    m=triangle()
    fixed=m.continuous('fixed',lb=0,ub=0)
    m.minimize(m._objective.expression+2.**60*fixed)
    data=capture(m)
    # Mathematical substitution is exact on the declared box. Native bound
    # tolerance permits a small excursion, amplified by the original cost.
    with pytest.raises(Refusal,match='substitution acceptance witness'):
        native_allowance(data,m,raw=True)


def test_platform_and_outward_conversion_contract():
    from discopt._relax.frustrated_cycles import _platform, _down
    _platform()
    for exact in [F(1,3),-F(1,3),F(1,2**1075),-F(1,2**1075),F(2**60)+1]:
        assert F(_down(exact))<=exact


def test_scaled_intermediate_underflow_is_paid():
    from discopt._relax.frustrated_cycles import native_allowance
    m=triangle()
    x=m._variables[0]
    m.minimize(m._objective.expression+((float.fromhex('0x0.0000000000001p-1022')*x)*.5)*2.**1000)
    data=capture(m)
    allowance,_=native_allowance(data,m,raw=True)
    assert allowance.objective_absolute>=F(1,2**75)


def test_source_power_refuses_without_a_platform_libm_assumption():
    from discopt._relax.frustrated_cycles import native_allowance
    m=triangle()
    m.minimize(m._objective.expression-m._variables[0]**2)
    with pytest.raises(Refusal,match='primitive arithmetic witness'):
        native_allowance(capture(m),m,raw=True)


def test_native_standard_form_is_a_proof_premise(monkeypatch):
    import discopt.solver as solver
    from discopt._relax.binary_multilinear_reform import reformulate_binary_multilinear
    from discopt._relax.frustrated_cycles import _fortet
    m=triangle(); data=capture(m); linear=reformulate_binary_multilinear(m)
    ordinary=solver._highs_std_form
    def changed(model):
        lp,n,sf=ordinary(model)
        sf.c[0]+=1
        return lp,n,sf
    monkeypatch.setattr(solver,'_highs_std_form',changed)
    with pytest.raises(Refusal,match='matrix price'):
        _fortet(data,linear)


def test_prepare_refuses_unlowered_foreign_variables_and_clock_injection(monkeypatch):
    from discopt._relax.frustrated_cycles import prepare
    import time
    m=triangle(); other=dm.Model(); y=other.binary('foreign')
    m.minimize(m._objective.expression+y)
    assert prepare(m,10)<=10
    assert not hasattr(m,'_frustrated_cycles')
    m=triangle()
    monkeypatch.setattr(time,'perf_counter',lambda: 123.)
    assert prepare(m,10)==10
    assert not hasattr(m,'_frustrated_cycles')


def test_fallback_tree_never_uses_an_adopted_models_seed():
    from discopt._relax.frustrated_cycles import seed
    m=triangle(); data=capture(m); data.acceptance_bound=-1.; data.native_certified=True
    m._frustrated_cycles=data
    class Tree:
        def seed_root_bound(self,value):
            pytest.fail('unverified fallback tree was seeded')
    seed(Tree(),m)


def test_source_snapshot_survives_bounds_tightening():
    from discopt._relax.frustrated_cycles import native_allowance
    m=triangle(); data=capture(m)
    before,_=native_allowance(data,m,raw=True)
    m._variables[0].lb=1
    after,_=native_allowance(data,m,raw=True)
    assert before==after


def test_preparation_is_in_the_existing_prework_metric():
    from discopt._relax.frustrated_cycles import prepare,prework_seconds
    m=triangle()
    left=prepare(m,10,True);data=m._frustrated_cycles
    # The exit reserve is held back from the solve but is not prework.
    assert prework_seconds(m,0.)==data.prepare_seconds>0
    assert prework_seconds(m,2.)==2.
    assert left==pytest.approx(10-data.prepare_seconds-data.reserve,abs=4*math.ulp(10.),rel=0)


@pytest.mark.parametrize('limit,delay',[(10.,0.),(.12,.02)])
def test_reserve_is_what_preparation_left_of_its_share(limit,delay,monkeypatch):
    import time
    from discopt._relax import frustrated_cycles as fc
    ordinary=fc.capture
    def slow_capture(*args,**kwargs):
        time.sleep(delay);return ordinary(*args,**kwargs)
    monkeypatch.setattr(fc,'capture',slow_capture)
    m=triangle();left=fc.prepare(m,limit,True);data=m._frustrated_cycles
    share=min(fc.EXIT_RESERVE,limit/12)
    assert data.reserve==max(0.,share-data.prepare_seconds)
    # Preparation and the reserve together keep the share, or what preparation spent.
    assert left==pytest.approx(limit-max(share,data.prepare_seconds),abs=8*math.ulp(limit),rel=0)
    assert (data.reserve==0.)==(delay>0)


def test_unrepresentable_native_endpoint_refuses():
    data=capture(triangle())
    with pytest.raises(Refusal,match='overflow'):
        acceptance_endpoint(data,F(-10**1000),Acceptance([F(0)]*3))


@pytest.mark.parametrize('negate',[False,True])
def test_native_fortet_tolerance_corner_is_accepted_and_paid(negate):
    import numpy as np
    from discopt.modeling.core import Constraint
    from discopt._relax.binary_multilinear_reform import reformulate_binary_multilinear
    from discopt._relax.frustrated_cycles import _fortet,native_allowance,_Reader,Budget,_evaluate
    from discopt.solver import _highs_std_form
    from discopt.solvers.lp_milp_highs import complete_seed,feasibility_problem
    from discopt.validation.feasibility import verify_point
    m=triangle(); data=capture(m); linear=reformulate_binary_multilinear(m)
    if negate:
        row=linear._constraints[0]
        linear._constraints[0]=Constraint(-row.body,{'<=':'>=','>=':'<=','==':'=='}[row.sense],0.)
    product,_,deviations=_fortet(data,linear)
    _,n,sf=_highs_std_form(linear)
    eps=9e-7;point=np.zeros(n);point[:3]=[1-eps,eps,eps]
    for col in product.values():point[col]=-eps
    complete=complete_seed(sf,point,n)
    assert complete is not None
    assert feasibility_problem(complete,sf,False) is None
    # The original verifier checks the integral realization as its own route.
    assert verify_point(linear,point,with_objective=True).ok
    reader=_Reader(linear,Budget())
    price=_evaluate(reader.expand(linear._objective.expression),[F(v) for v in point])
    assert price<-1
    native,_=native_allowance(data,linear,product=deviations)
    assert F(acceptance_endpoint(data,F(-1),native))<=price


def test_refused_coordinate_precheck_preserves_budget(monkeypatch):
    import numpy as np
    import time
    from discopt._relax.frustrated_cycles import prepare,prework_seconds
    m=dm.Model();x=m.continuous('x',lb=0,ub=1);m.minimize(x*x)
    ordinary=np.count_nonzero
    def slow_count(value):
        time.sleep(.02)
        return ordinary(value)
    monkeypatch.setattr(np,'count_nonzero',slow_count)
    left=prepare(m,1.,True)
    assert left == 1.
    assert prework_seconds(m,0.) == 0.
    assert not hasattr(m,'_frustrated_cycles')


def test_coordinate_budget_refuses_before_building_a_million_references():
    m=triangle();m.continuous('unused',shape=(1_000_001,),lb=0,ub=1)
    with pytest.raises(Refusal,match='coordinate visit budget'):
        capture(m)


def test_lazy_preparation_import_is_charged(monkeypatch):
    import builtins
    import time
    from discopt._relax import frustrated_cycles_entry as entry
    from discopt._relax.frustrated_cycles import prework_seconds
    m=triangle()
    ordinary=builtins.__import__
    def slow_import(name,*args,**kwargs):
        if name=='discopt._relax.frustrated_cycles':
            time.sleep(.02)
        return ordinary(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',slow_import)
    left=entry.prepare(m,1.,True)
    if entry.enabled():
        spent=prework_seconds(m,0.)
        assert spent>=.02
        assert left==pytest.approx(1-max(1/12,spent),abs=4*math.ulp(1.),rel=0)
        assert hasattr(m,'_frustrated_cycles')
    else:
        assert left == 1. and prework_seconds(m,0.) == 0.
        assert not hasattr(m,'_frustrated_cycles')


def test_refused_gate_reports_its_measured_cost(monkeypatch,capsys):
    import re
    from discopt._relax.frustrated_cycles import prepare
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS','1')
    m=dm.Model();x=m.continuous('x',lb=0,ub=1);m.minimize(x*x)
    left=prepare(m,1.,True)
    match=re.fullmatch(r'\[feature\] name=frustrated-cycles applicable=0 acted=0 seconds=([0-9.]+)\n'
                       r'\[frustrated-cycles\] refused: fewer than two unit coordinates\n',capsys.readouterr().out)
    assert match is not None
    assert left == 1.
    assert 0 <= float(match[1]) <= 1.
    assert not hasattr(m,'_frustrated_cycles')


@pytest.mark.parametrize('previous,objective',[(None,0.),(-2.,0.),(None,None)])
def test_finish_composes_a_bound_through_the_real_result_api(previous,objective):
    from discopt.modeling.core import SolveResult
    from discopt._relax.frustrated_cycles import finish,prepare
    m=triangle();prepare(m,10.,True)
    result=SolveResult(status='feasible' if objective is not None else 'time_limit',objective=objective,
        x={v.name:0. for v in m._variables} if objective is not None else None,
        bound=previous,bound_valid=previous is not None,
        bound_source='bnb_tree' if previous is not None else None,gap_certified=False)
    assert finish(m,result,raw=True) is result
    assert -2.<result.bound<=-1.
    assert result.bound_valid and result.bound_source=='root_relaxation'


@pytest.mark.parametrize('status,previous',[('feasible',-1.),('infeasible',None)])
def test_finish_does_not_claim_an_unused_bound_action(status,previous,capsys):
    from discopt.modeling.core import SolveResult
    from discopt._relax.frustrated_cycles import finish,prepare
    m=triangle();prepare(m,10.,True)
    result=SolveResult(status=status,bound=previous,bound_valid=previous is not None,
        bound_source='bnb_tree' if previous is not None else None,gap_certified=False)
    finish(m,result,raw=True)
    assert result.bound==previous
    assert 'applicable=1 acted=0 seconds=' in capsys.readouterr().out


@pytest.mark.parametrize("weak_certificate",[False,True])
def test_native_root_cuts_keep_the_lp_objective_and_bound_the_added_matrix(weak_certificate):
    from discopt._relax.binary_multilinear_reform import reformulate_binary_multilinear
    from discopt._relax.frustrated_cycles import pack,adopt,seed
    m=dm.Model();x=[m.binary(f'x{i}') for i in range(7)]
    m.maximize(sum(x[i]+x[j]-2*x[i]*x[j] for i in range(7) for j in range(i)))
    data=capture(m);pack(data)
    if weak_certificate:
        triangle_edges=[i for i,(u,v,_,_) in enumerate(data.atoms) if u<3 and v<3]
        data.bound,_=certify(data,[(triangle_edges,1.)])
    from discopt._relax.frustrated_cycles import native_allowance, acceptance_endpoint
    data.raw_allowance,data.raw_eta=native_allowance(data,m,raw=True)
    data.raw_floor=acceptance_endpoint(data,data.bound,data.raw_allowance)
    m._frustrated_cycles=data
    linear=reformulate_binary_multilinear(m);before=len(linear._constraints)
    original_rows=tuple(linear._constraints)
    adopt(m,linear,30.)
    assert data.native_certified
    # The uncut Fortet LP has value 21, although the full-box certificate
    # is already below 20. Keeping it at 21 preserves its search gradient.
    assert data.root_metrics['initial_bound']==pytest.approx(21.,abs=1e-5)
    assert data.acceptance_bound>-21
    assert data.rows==len(linear._constraints)-before<=2*max(1,before//20)
    if weak_certificate:
        assert data.rows>0 and data.root_metrics['kept']
    else:
        assert data.root_metrics['proposed_rows']>0
        assert data.rows==0 and tuple(linear._constraints)==original_rows
    assert data.root_metrics['lp_calls']<=3
    assert data.root_metrics['final_bound']<=21.+1e-5
    class Tree:
        def seed_root_bound(self,value):self.value=value
    tree=Tree();seed(tree,linear)
    assert tree.value==data.acceptance_bound and data.seeded


@pytest.mark.parametrize("refuse", [False, True])
def test_an_unused_native_certificate_is_not_an_action(capsys, monkeypatch, refuse):
    from discopt.modeling.core import SolveResult
    from discopt._relax.frustrated_cycles import prepare,finish
    m=triangle();prepare(m,10.,True)
    m._frustrated_cycles.native_certified=True
    if refuse:
        from discopt._relax import frustrated_cycles as fc
        def refuse_allowance(*args, **kwargs):
            raise fc.Refusal('deliberate final allowance refusal')
        m._frustrated_cycles.raw_allowance=None
    result=SolveResult(status='optimal',objective=-1.,x={v.name:0. for v in m._variables},
        bound=-1.,bound_valid=True,bound_source='bnb_tree',gap_certified=True)
    finish(m,result,raw=True)
    assert 'acted=0' in capsys.readouterr().out


@pytest.fixture(autouse=True)
def explicit_feature_markers(monkeypatch):
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS','1')


@pytest.mark.parametrize('kind',['even_cycle','odd_path'])
def test_certificate_parity_and_degree_are_independent(kind):
    data=capture(triangle())
    if kind=='even_cycle':
        u,v,c,_=data.atoms[0];data.atoms[0]=(u,v,c,False);support=[0,1,2]
    else:
        u,v,c,_=data.atoms[1];data.atoms[1]=(u,v,c,False);support=[0,1]
    with pytest.raises(Refusal,match='support'):
        certify(data,[(support,.1)])


@pytest.mark.parametrize('mask',[[(0,True),(1,True),(2,False)],[(0,True),(1,False)]])
def test_row_checks_parity_and_incidence_separately(mask):
    from discopt._relax.frustrated_cycles import _row
    data=capture(triangle());products={tuple(sorted(a[:2])):3+i for i,a in enumerate(data.atoms)}
    with pytest.raises(Refusal,match='parity or incidence'):
        _row(data,mask,products,{m:F(0) for m in products},[F(0)]*3)


@pytest.mark.parametrize('negated',[False,True])
def test_stored_cycle_row_at_an_accepted_fortet_point(negated):
    import numpy as np
    from discopt.modeling.core import Constraint
    from discopt._relax.binary_multilinear_reform import reformulate_binary_multilinear
    from discopt._relax.frustrated_cycles import _fortet,_row,native_allowance
    from discopt.validation.feasibility import verify_point
    m=triangle();data=capture(m);linear=reformulate_binary_multilinear(m)
    if negated:
        linear._constraints[:]=[Constraint(-r.body,{'>=':'<=','<=':'>=','==':'=='}[r.sense],0.) for r in linear._constraints]
    product,deviation,_=_fortet(data,linear);_,eta=native_allowance(data,linear)
    e=9e-7;point=np.zeros(6);point[:3]=[1-e,e,e]
    for k in product.values():point[k]=-e
    assert verify_point(linear,point,with_objective=True).ok
    for bits in [1,2,4,7]:
        mask=[(i,bool(bits>>i&1)) for i in range(3)]
        co,side=_row(data,mask,product,deviation,eta)
        # Constraint bodies have rhs zero, just like retained production rows.
        from discopt._relax.frustrated_cycles import _Reader,Budget
        refs=_Reader(linear,Budget()).references
        stored=Constraint(sum(v*refs[i] for i,v in co.items())-side,">=",0.)
        poly=_Reader(linear,Budget()).expand(stored.body)
        from discopt._relax.frustrated_cycles import _evaluate
        assert _evaluate(poly,[F(v) for v in point])>=0


def test_anchor_payment_on_a_tolerance_accepted_continuous_point():
    from discopt._relax.frustrated_cycles import _row
    from discopt.validation.feasibility import verify_point
    import numpy as np
    m=triangle(continuous=True);data=capture(m);e=F(9,10**7);point=[-e,F(1,2),F(0)]
    assert verify_point(m,np.array(list(map(float,point))),with_objective=True).ok
    # The product-edge disagreement is exactly 1/2 before and after clipping.
    # Its required movement payment is zero; only the anchor moves by e.
    assert point[0]+point[1]-2*point[0]*point[1]==F(1,2)
    data.atoms=[(0,1,F(1),True),(0,3,F(1),False),(1,3,F(1),False)]
    co,side=_row(data,[(0,True),(1,False),(2,False)],{(0,1):3},{(0,1):F(0)},[e,F(0),F(0)])
    extended=point+[point[0]*point[1]]
    assert sum(F(c)*extended[i] for i,c in co.items())>=F(side)


def test_raw_coordinate_allowance_covers_an_accepted_bound_excursion():
    import numpy as np
    from discopt.validation.feasibility import verify_point
    from discopt._relax.frustrated_cycles import native_allowance
    m=triangle();data=capture(m);point=np.array([1+9e-7,0.,0.])
    assert verify_point(m,point,with_objective=True).ok
    allowance,eta=native_allowance(data,m,raw=True)
    assert F(point[0])-1<=eta[0]
    assert F(acceptance_endpoint(data,F(-1),allowance))<=-F(point[0])


def carrier_model():
    m=triangle();q=m._objective.expression;z=m.continuous('z',lb=-math.inf,ub=math.inf)
    m.subject_to(z-q-1>=0);m.minimize(z);return m


def test_native_carrier_residual_and_endpoint_payment():
    import numpy as np
    from discopt.validation.feasibility import verify_point,FEASIBLE_DISTANCE_TOL
    from discopt._relax.frustrated_cycles import native_allowance,_evaluate
    m=carrier_model();data=capture(m);e=9e-7
    point=np.array([1.,0.,0.,-e]);assert verify_point(m,point,with_objective=True).ok
    allowance,_=native_allowance(data,m,raw=True)
    residual=-_evaluate(data.carrier[3],[F(v) for v in point])
    assert residual<=allowance.carrier_absolute+allowance.carrier_relative*abs(F(point[3]))
    # Coordinates are exact; isolate the carrier premise at this witness.
    allowance.coordinate=[F(0)]*4
    assert F(acceptance_endpoint(data,F(0),allowance))<=F(point[3])


def test_wrong_carrier_orientation_refuses():
    m=triangle();q=m._objective.expression;z=m.continuous('z',lb=-math.inf,ub=math.inf)
    m.subject_to(z-q<=0);m.minimize(z)
    with pytest.raises(Refusal,match='carrier'):capture(m)


def test_nonunit_product_coordinate_refuses():
    m=triangle(continuous=True);m._variables[0].ub=2
    with pytest.raises(Refusal,match='unit'):capture(m)


def test_nonbinary_fortet_provenance_refuses():
    from discopt._relax.binary_multilinear_reform import reformulate_binary_multilinear
    from discopt._relax.frustrated_cycles import _fortet
    m=triangle();data=capture(m);linear=reformulate_binary_multilinear(m);data.binary[0]=False
    with pytest.raises(Refusal,match='nonbinary'):_fortet(data,linear)


@pytest.mark.parametrize('bounds',[(-1.,1.),(0.,2.)])
def test_fortet_auxiliary_boxes_are_checked(bounds):
    from discopt._relax.binary_multilinear_reform import reformulate_binary_multilinear
    from discopt._relax.frustrated_cycles import _fortet
    m=triangle();data=capture(m);linear=reformulate_binary_multilinear(m)
    linear._variables[-1].lb,linear._variables[-1].ub=bounds
    with pytest.raises(Refusal,match='auxiliary box'):_fortet(data,linear)


def test_boolean_product_allowance_covers_native_distance_acceptance(monkeypatch):
    import numpy as np
    from discopt.validation.feasibility import verify_point,FEASIBLE_DISTANCE_TOL
    from discopt._relax.binary_multilinear_reform import reformulate_binary_multilinear
    from discopt._relax.frustrated_cycles import _fortet
    m=triangle();data=capture(m);linear=reformulate_binary_multilinear(m)
    from discopt._relax import frustrated_cycles as fc
    ordinary=fc.native_allowance
    def exact_operands(*args,**kwargs):
        allowance,eta=ordinary(*args,**kwargs)
        # A tight witness for the exact factors in this accepted-point slice
        # isolates the resultant/row component from coordinate overpayment.
        eta[:3]=[F(0)]*3
        return allowance,eta
    monkeypatch.setattr(fc,'native_allowance',exact_operands)
    product,row_deviation,deviation=_fortet(data,linear)
    point=np.ones(6)
    for k in product.values():point[k]-=9e-7
    assert verify_point(linear,point,with_objective=True).ok
    for mono,k in product.items():
        actual=abs(F(point[k])-1)
        assert actual<=deviation[mono]
        assert 2*actual<=row_deviation[mono]


def test_native_matrix_row_identity_refuses_a_changed_rhs(monkeypatch):
    from discopt._relax.binary_multilinear_reform import reformulate_binary_multilinear
    from discopt._relax.frustrated_cycles import _fortet
    import discopt.solver as solver
    m=triangle();data=capture(m);linear=reformulate_binary_multilinear(m);ordinary=solver._highs_std_form
    def changed(model):
        lp,n,sf=ordinary(model);sf.b[0]+=.5;return lp,n,sf
    monkeypatch.setattr(solver,'_highs_std_form',changed)
    with pytest.raises(Refusal,match='matrix rows'):_fortet(data,linear)


def test_droppable_native_coefficient_refuses_even_when_rows_match(monkeypatch):
    import numpy as np
    from scipy.sparse import csr_matrix
    from types import SimpleNamespace
    import discopt.solver as solver
    from discopt._relax.frustrated_cycles import _standard_form,_Reader,Budget
    m=dm.Model();x=m.binary('x');m.minimize(0*x);m.subject_to(1e-13*x<=1)
    reader=_Reader(m,Budget());row=reader.expand(m._constraints[0].body)
    sf=SimpleNamespace(m=1,obj_const=0.,c=np.zeros(2),int_idx=[0],A=csr_matrix([[1e-13,1.]]),b=np.ones(1),xl=np.zeros(2),xu=np.array([1.,math.inf]))
    monkeypatch.setattr(solver,'_highs_std_form',lambda model:(None,1,sf))
    with pytest.raises(Refusal,match='droppable'):_standard_form(None,m,reader,[row],{})


def test_scaled_underflow_isolated_from_unrelated_rounding_payments():
    from discopt._relax.frustrated_cycles import _magnitudes,_Reader,Budget,_gamma
    m=triangle();x=m._variables[0];tiny=math.ulp(0.)
    expr=((tiny*x)*.5)*2.**1000
    a,b,n,da,db=_magnitudes(_Reader(m,Budget()),expr,[F(0)]*3)
    exact=F(tiny)/2*F(2)**1000
    evaluated=F((tiny*.5)*2.**1000)
    assert abs(exact-evaluated)<=_gamma(2*n+8)*a+da


def test_source_point_integrality_is_checked():
    from types import SimpleNamespace
    from discopt._relax.frustrated_cycles import _source_point,native_allowance
    m=triangle();data=capture(m);allowance,_=native_allowance(data,m,raw=True)
    result=SimpleNamespace(x={'x0':.5,'x1':0.,'x2':0.},objective=-.5)
    with pytest.raises(Refusal,match='integrality'):_source_point(data,result,allowance)


def built(m):
    """Prepare and build the whole certificate, as an open exit would."""
    from discopt._relax import frustrated_cycles as fc
    fc.prepare(m,10.,True);data=m._frustrated_cycles
    fc._exit_certificate(data,math.inf)
    return data


def test_final_publication_margin_is_required(capsys):
    from discopt._relax.frustrated_cycles import finish
    from discopt.modeling.core import SolveResult
    m=triangle();data=built(m);data.raw_floor=float(data.half)
    result=SolveResult(status='time_limit',bound=None,gap_certified=False)
    finish(m,result,True);assert result.bound is None
    assert '[frustrated-cycles] refused: acceptance allowance erases the publication margin' in capsys.readouterr().out


def test_finished_state_is_removed_before_a_refused_new_solve():
    from discopt._relax.frustrated_cycles import prepare
    m=triangle();data=capture(m);data.finalized=True;m._frustrated_cycles=data
    m.minimize(m._variables[0]**3)
    prepare(m,10.)
    assert not hasattr(m,'_frustrated_cycles')


def test_uniform_row_is_paid_at_an_accepted_original_point():
    from types import SimpleNamespace
    import numpy as np
    from discopt._relax.frustrated_cycles import prepare,uniform_rows
    from discopt.validation.feasibility import verify_point
    m=triangle();prepare(m,10.,True);data=m._frustrated_cycles
    product={tuple(sorted(a[:2])):3+i for i,a in enumerate(data.atoms)}
    ctx=SimpleNamespace(n_orig=3,bilinear_map=product,rows=[],nonenvelope_rows=[])
    ctx.add_row=lambda co,rhs:ctx.rows.append((co,rhs))
    uniform_rows(ctx,m);assert ctx.rows
    e=9e-7;point=[F(1+e),F(e),F(e)]
    assert verify_point(m,np.array(list(map(float,point))),with_objective=True).ok
    extended=point+[F(0)]*3
    for (i,j),k in product.items():extended[k]=point[i]*point[j]
    for co,rhs in ctx.rows:assert sum(F(v)*extended[i] for i,v in co.items())<=F(rhs)


@pytest.mark.parametrize('outer',[False,True])
def test_nested_worker_solve_preserves_its_owner(outer,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from discopt._relax import frustrated_cycles as fc
    from discopt.solver import solve_model
    from discopt.modeling.core import SolveResult
    m=triangle();ordinary=fc.capture;calls=[]
    def capture_once(*args,**kwargs):calls.append(1);return ordinary(*args,**kwargs)
    monkeypatch.setattr(fc,'capture',capture_once)
    fc.prepare(m,10.,outer);data=m._frustrated_cycles
    m.subject_to(m._variables[0]<=0)  # Not a valid half-point predictor anymore.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(solve_model,m,time_limit=1.,threads=1,max_nodes=1,deterministic=True).result()
    assert len(calls)==1 and m._frustrated_cycles is data and not data.finalized
    result=SolveResult(status='time_limit',bound=None,gap_certified=False)
    fc.finish(m,result,outer)
    assert data.finalized and data.raw_floor is not None and result.bound==data.raw_floor
    assert not hasattr(m,'_frustrated_cycles_session')


def test_nested_preparation_keeps_the_limit_unchanged():
    from discopt._relax.frustrated_cycles import prepare,finish
    from discopt.modeling.core import SolveResult
    m=triangle();prepare(m,10.,True);data=m._frustrated_cycles
    assert prepare(m,.12345)==.12345
    finish(m,SolveResult(status='time_limit',gap_certified=False))
    assert not data.finalized
    finish(m,SolveResult(status='time_limit',gap_certified=False),True)


@pytest.mark.parametrize('outer',[False,True])
@pytest.mark.parametrize('worker',[False,True])
def test_caught_nested_validation_error_restores_the_prepared_owner(outer,worker,capsys):
    from concurrent.futures import ThreadPoolExecutor
    from discopt._relax import frustrated_cycles as fc
    from discopt.modeling.core import SolveResult
    from discopt.solver import solve_model
    m=triangle();fc.prepare(m,10.,outer);data=m._frustrated_cycles
    before=list(m._frustrated_cycles_session.calls)
    def nested():
        return solve_model(m,time_limit=1.,threads=1,pounce_scaling='invalid')
    with pytest.raises(ValueError,match='pounce_scaling'):
        if worker:
            with ThreadPoolExecutor(max_workers=1) as pool:pool.submit(nested).result()
        else:nested()
    assert m._frustrated_cycles is data and not data.finalized
    assert m._frustrated_cycles_session.calls==before
    assert not hasattr(m,'_frustrated_cycles_entries')
    result=SolveResult(status='time_limit',gap_certified=False)
    fc.finish(m,result,outer)
    assert result.bound==data.raw_floor and data.finalized
    assert not hasattr(m,'_frustrated_cycles_session')
    markers=[s for s in capsys.readouterr().out.splitlines() if s.startswith('[feature] name=frustrated-cycles ')]
    assert len(markers)==1 and 'applicable=1 acted=1' in markers[0]


@pytest.mark.parametrize('outer',[False,True])
@pytest.mark.parametrize('worker',[False,True])
def test_caught_nested_runtime_error_still_publishes_from_the_real_owner(outer,worker,monkeypatch,capsys):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from discopt._relax import frustrated_cycles_entry as entry
    import discopt.solver as solver
    from discopt.modeling.core import SolveResult
    # Both solve entries share this switch, which is cached at import time.
    monkeypatch.setattr(entry,'ENABLED',True)
    m=triangle();inside=Event();caught=[]
    def ordinary_result(model,started):
        if inside.is_set():raise RuntimeError('nested backend failed')
        inside.set()
        try:
            with pytest.raises(RuntimeError,match='nested backend failed'):
                if worker:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        pool.submit(solver.solve_model,model,time_limit=1.,threads=1).result()
                else:solver.solve_model(model,time_limit=1.,threads=1)
            caught.append(True)
        finally:inside.clear()
        return SolveResult(status='time_limit',bound=-2.,bound_valid=True,
                           bound_source='bnb_tree',gap_certified=False)
    monkeypatch.setattr(solver,'_constant_objective_result',ordinary_result)
    options=dict(time_limit=10.,threads=1,deterministic=True,max_nodes=1)
    result=m.solve(**options) if outer else solver.solve_model(m,**options)
    assert caught==[True]
    if entry.enabled():
        assert result.bound==m._frustrated_cycles.raw_floor
        assert m._frustrated_cycles.finalized
    else:
        assert result.bound == -2.
        assert not hasattr(m,'_frustrated_cycles')
    assert not hasattr(m,'_frustrated_cycles_session')
    assert not hasattr(m,'_frustrated_cycles_entries')
    markers=[s for s in capsys.readouterr().out.splitlines() if s.startswith('[feature] name=frustrated-cycles ')]
    if entry.enabled():
        assert len(markers)==1 and 'applicable=1 acted=1' in markers[0]
    else:
        assert markers == []


def test_allowance_is_built_once_on_need_and_finish_respects_deadline(monkeypatch,capsys):
    from types import SimpleNamespace
    from discopt._relax import frustrated_cycles as fc
    from discopt.modeling.core import SolveResult
    m=triangle();ordinary=fc.native_allowance;calls=[]
    def counted(*args,**kwargs):calls.append(kwargs.get('raw',False));return ordinary(*args,**kwargs)
    monkeypatch.setattr(fc,'native_allowance',counted)
    fc.prepare(m,10.,True);data=m._frustrated_cycles;assert calls==[]
    ctx=SimpleNamespace(n_orig=3,bilinear_map={},rows=[])
    monkeypatch.setattr(fc,'_row',lambda *a:pytest.fail('no mapped support should be built'))
    # Without product columns no row exists, so the certificate is not needed yet.
    fc.uniform_rows(ctx,m);assert calls==[] and data.raw_floor is None
    monkeypatch.undo();monkeypatch.setenv('DISCOPT_FEATURE_MARKERS','1')
    monkeypatch.setattr(fc,'native_allowance',counted)
    product={tuple(sorted(a[:2])):3+i for i,a in enumerate(data.atoms)}
    ctx=SimpleNamespace(n_orig=3,bilinear_map=product,rows=[],nonenvelope_rows=[])
    ctx.add_row=lambda co,rhs:ctx.rows.append((co,rhs))
    fc.uniform_rows(ctx,m);assert calls==[True] and ctx.rows and data.raw_floor is not None
    data.deadline=0.;data.reserve=0.
    monkeypatch.setattr(fc,'_source_point',lambda *a:pytest.fail('late exact repricing'))
    result=SolveResult(status='time_limit',objective=0.,bound=None,gap_certified=False)
    fc.finish(m,result,True)
    assert calls==[True] and result.bound==data.raw_floor and data.scans==0
    assert '[frustrated-cycles] refused: long search skipped: no time left' in capsys.readouterr().out


def test_unexpected_preparation_exception_is_a_refusal(monkeypatch,caplog):
    import logging
    from discopt._relax import frustrated_cycles as fc
    m=triangle();monkeypatch.setattr(fc,'capture',lambda *a,**kw:1/0)
    with caplog.at_level(logging.DEBUG,logger=fc.__name__):
        assert 0<fc.prepare(m,1.,True)<=1 and not hasattr(m,'_frustrated_cycles')
    assert 'ZeroDivisionError' in caplog.text and 'division by zero' in caplog.text


def test_all_feature_output_obeys_the_marker_switch(monkeypatch,capsys):
    from discopt._relax.frustrated_cycles import prepare,finish
    from discopt.modeling.core import SolveResult
    monkeypatch.delenv('DISCOPT_FEATURE_MARKERS',raising=False)
    m=triangle();prepare(m,10.,True)
    finish(m,SolveResult(status='time_limit',gap_certified=False),True)
    assert capsys.readouterr().out==''


def test_owner_exception_releases_the_prepared_session():
    from discopt._relax import frustrated_cycles as fc
    m=triangle()
    with pytest.raises(TypeError):
        m.solve(unknown_frustrated_cycle_option=True)
    assert not hasattr(m,'_frustrated_cycles_session')
    old=getattr(m,'_frustrated_cycles',None)
    fc.prepare(m,10.,True)
    assert m._frustrated_cycles is not old


def test_a_checked_certificate_contradiction_stays_fail_loud():
    from discopt._relax.frustrated_cycles import finish
    from discopt.modeling.core import SolveResult
    m=triangle();built(m).raw_floor=.5
    result=SolveResult(status='feasible',objective=0.,x={v.name:0. for v in m._variables},gap_certified=False)
    with pytest.raises(AssertionError,match='source-priced incumbent'):
        finish(m,result,True)


@pytest.mark.parametrize('sense', ['<=', '>=', '=='])
def test_canonical_screen_refuses_before_expansion(monkeypatch, sense):
    import discopt._relax.frustrated_cycles as fc
    from discopt.modeling.core import Constraint
    m = triangle()
    x = m._variables[0]
    body = x - (F(1, 4) if sense != '>=' else F(3, 4))
    # Exercise all stored orientations. subject_to normalizes >= into <=.
    m._constraints.append(Constraint(body, sense, 0.))
    def unexpected(*args, **kwargs):
        pytest.fail('screened model reached polynomial expansion')
    monkeypatch.setattr(fc, 'capture', unexpected)
    fc.prepare(m, 60)
    assert not hasattr(m, '_frustrated_cycles')


def test_canonical_screen_exact_arithmetic_and_shared_nodes():
    from discopt._relax.frustrated_cycles import _screen
    m = triangle()
    x, y = m._variables[:2]
    # Stored binary64 cancellation has an exact value of zero at half.
    m.subject_to((2**60*x + y - 2**60*x - .5) == 0)
    _screen(m)
    m.subject_to(-x + y >= 0)
    _screen(m)
    m.subject_to(x + y - 1 - 2**-52 >= 0)
    with pytest.raises(Refusal, match='canonical half-point'):
        _screen(m)


def test_canonical_screen_unknown_rows_do_not_supply_a_certificate():
    from discopt._relax.frustrated_cycles import _screen
    m = triangle()
    x, y = m._variables[:2]
    z = m.continuous('nonunit', lb=0, ub=2)
    fixed = m.continuous('fixed', lb=2, ub=2)
    m.subject_to(x*y >= 1)  # Nonaffine: leave it to capture.
    m.subject_to(x + z >= 2)  # Unknown nonunit coordinate.
    m.subject_to((fixed*x)/2 - .5 == 0)
    _screen(m)
    with pytest.raises(Refusal):
        capture(m)


def test_canonical_screen_is_an_extra_predictor_for_linear_coordinates():
    from discopt._relax.frustrated_cycles import _screen
    m = triangle()
    y = m.continuous('linear', lb=0, ub=1)
    m.minimize(m._objective.expression + y)
    m.subject_to(y <= 0)
    capture(m)  # The full predictor puts this nonproduct coordinate at zero.
    with pytest.raises(Refusal, match='canonical half-point'):
        _screen(m)


def test_canonical_screen_has_a_deterministic_visit_budget():
    from discopt._relax.frustrated_cycles import _screen
    m = triangle()
    x = m._variables[0]
    # Unique nodes exceed the traversal budget without polynomial expansion.
    expr = x
    for _ in range(100_001):
        expr = expr + 0
    m.subject_to(expr >= 0)
    with pytest.raises(Refusal, match='canonical screen visit budget'):
        _screen(m)


def test_canonical_screen_obeys_the_preparation_deadline():
    from discopt._relax.frustrated_cycles import _screen
    m = triangle()
    m.subject_to(m._variables[0] >= 0)
    with pytest.raises(Refusal, match='canonical screen deadline'):
        _screen(m, deadline=0)


def test_canonical_screen_reserves_shared_sum_work_before_allocation():
    from discopt._relax.frustrated_cycles import _screen
    from discopt.modeling.core import Constraint, SumOverExpression
    m = triangle()
    class SharedTerms(list):
        def __reversed__(self):
            pytest.fail('oversized shared sum was scheduled before its budget check')
    terms = SharedTerms([m._variables[0]] * 500_001)
    m._constraints.append(Constraint(SumOverExpression(terms), '>=', 0.))
    with pytest.raises(Refusal, match='canonical screen work budget'):
        _screen(m)


def test_canonical_screen_counts_cached_references():
    from discopt._relax.frustrated_cycles import _screen
    from discopt.modeling.core import Constraint
    m = triangle()
    row = Constraint(m._variables[0], '>=', 0.)
    m._constraints = [row] * 500_001
    with pytest.raises(Refusal, match='canonical screen work budget'):
        _screen(m)


def test_canonical_screen_checks_a_deadline_during_cached_references(monkeypatch):
    from discopt._relax import frustrated_cycles as fc
    from discopt.modeling.core import Constraint
    m = triangle()
    m._constraints = [Constraint(m._variables[0], '>=', 0.)] * 2000
    ticks = iter([0., 2.])
    monkeypatch.setattr(fc.time, 'perf_counter', lambda: next(ticks, 2.))
    with pytest.raises(Refusal, match='canonical screen deadline'):
        fc._screen(m, deadline=1.)


def test_canonical_screen_checks_the_deadline_during_sum_accumulation(monkeypatch):
    from discopt._relax import frustrated_cycles as fc
    from discopt.modeling.core import Constraint, SumOverExpression
    m = triangle()
    m._constraints.append(Constraint(SumOverExpression([m._variables[0]] * 5000), '>=', 0.))
    checked = fc._checked
    additions = 0
    def accumulating(value):
        nonlocal additions
        additions += 1
        return checked(value)
    monkeypatch.setattr(fc, '_checked', accumulating)
    monkeypatch.setattr(fc.time, 'perf_counter', lambda: 2. if additions >= 100 else 0.)
    with pytest.raises(Refusal, match='canonical screen deadline'):
        fc._screen(m, deadline=1.)
    assert 100 <= additions < 1124


def test_canonical_screen_checks_intermediate_sum_bits_before_cancellation():
    from discopt._relax.frustrated_cycles import _screen
    from discopt.modeling.core import Constant, Constraint, SumOverExpression
    m = triangle()
    big = Constant(float(2**1023))
    tiny = Constant(1.)
    for _ in range(4):
        tiny = tiny / big
    m._constraints.append(Constraint(SumOverExpression([tiny, big, -big]), '>=', 0.))
    with pytest.raises(Refusal, match='coefficient bit budget'):
        _screen(m)


def test_canonical_screen_checks_deadline_before_scheduling_shared_terms(monkeypatch):
    from discopt._relax import frustrated_cycles as fc
    from discopt.modeling.core import Constraint, SumOverExpression
    m = triangle()
    class SharedTerms(list):
        def __reversed__(self):
            pytest.fail('shared sum was allocated after its deadline')
    m._constraints.append(Constraint(SumOverExpression(SharedTerms([m._variables[0]] * 3000)), '>=', 0.))
    ticks = iter([0., 2.])
    monkeypatch.setattr(fc.time, 'perf_counter', lambda: next(ticks, 2.))
    with pytest.raises(Refusal, match='canonical screen deadline'):
        fc._screen(m, deadline=1.)


def five_cycle():
    # Max-cut on a chordless five-cycle: short packing proves -19/4, only the
    # long search finds the five-cycle and proves the optimum -4.
    m=dm.Model(); x=[m.binary(f'x{i}') for i in range(5)]; w=[1,1,1,1,.75]
    m.minimize(-sum(w[i]*(x[i]+x[(i+1)%5]-2*x[i]*x[(i+1)%5]) for i in range(5)))
    return m


def test_certificate_waits_for_an_exit_that_did_not_close():
    from discopt.modeling.core import SolveResult
    from discopt._relax.frustrated_cycles import finish,prepare
    m=five_cycle();left=prepare(m,10.,True);data=m._frustrated_cycles
    # Preparation is the gate and capture only.
    assert data.long_pending and data.bound is None and data.raw_allowance is None and data.raw_floor is None
    assert left==pytest.approx(10-10/12,abs=8*math.ulp(10.),rel=0)
    result=SolveResult(status='time_limit',bound=None,gap_certified=False)
    finish(m,result,raw=True)
    # The short packing proves only -19/4; the long search proves -4.
    assert not data.long_pending and data.scans>0 and data.bound==-4
    assert -4.75<data.raw_floor<=-4 and result.bound==data.raw_floor


def test_closed_exit_builds_no_certificate(capsys,monkeypatch):
    from discopt.modeling.core import SolveResult
    from discopt._relax import frustrated_cycles as fc
    m=five_cycle();fc.prepare(m,10.,True);data=m._frustrated_cycles
    for name in ('pack','pack_long','native_allowance','acceptance_endpoint'):
        monkeypatch.setattr(fc,name,lambda *a,**k:pytest.fail('certificate work at a closed exit'))
    point={v.name:float(i in (1,3)) for i,v in enumerate(m._variables)}
    result=SolveResult(status='optimal',objective=-4.,x=point,bound=-4.,bound_valid=True,gap_certified=True)
    fc.finish(m,result,raw=True)
    assert data.finalized and data.bound is None and data.scans==0 and result.bound==-4.
    out=capsys.readouterr().out
    assert out.startswith('[feature] name=frustrated-cycles applicable=1 acted=0 seconds=') and out.count('\n')==1


def test_exit_stage_runs_its_reserve_after_a_late_ordinary_exit(monkeypatch):
    import time
    import discopt._rust as rust
    from discopt.modeling.core import SolveResult
    from discopt._relax.frustrated_cycles import finish,prepare
    m=five_cycle();prepare(m,10.,True);data=m._frustrated_cycles
    # The ordinary solve ended a second after the deadline.
    data.deadline=time.perf_counter()-1.;data.reserve=.5
    ordinary=rust.frustrated_cycle_pack;budgets=[]
    def recorded(*args):
        budgets.append(args[5] if len(args)>5 else None);return ordinary(*args)
    monkeypatch.setattr(rust,'frustrated_cycle_pack',recorded)
    result=SolveResult(status='time_limit',bound=None,gap_certified=False)
    finish(m,result,raw=True)
    # The short packing has no wall budget; the long search gets the reserve.
    assert len(budgets)==2 and budgets[0] is None and 0<budgets[1]<=.9*.5
    assert data.scans>0 and data.bound==-4 and result.bound==data.raw_floor


def test_short_floor_is_published_when_the_long_search_is_cut(monkeypatch,capsys):
    import time
    import discopt._rust as rust
    from discopt.modeling.core import SolveResult
    from discopt._relax.frustrated_cycles import finish,prepare
    m=triangle();prepare(m,10.,True);data=m._frustrated_cycles
    data.deadline=0.;data.reserve=.05
    ordinary=rust.frustrated_cycle_pack
    def slow(n,graph,arcs,wedges,incidence,seconds=math.inf):
        if math.isinf(seconds):return ordinary(n,graph,arcs,wedges,incidence)
        # A search that used up its budget and was stopped by it.
        time.sleep(seconds);return ordinary(n,graph,arcs,wedges,incidence,0.)
    monkeypatch.setattr(rust,'frustrated_cycle_pack',slow)
    result=SolveResult(status='time_limit',bound=None,gap_certified=False)
    finish(m,result,raw=True)
    assert data.bound==-1 and result.bound==data.raw_floor and -1.1<result.bound<-1
    out=capsys.readouterr().out
    assert 'applicable=1 acted=1' in out
    assert re.search(r'^\[frustrated-cycles\] refused: long search cut at \d+ arcs$',out,re.M)


def test_compiled_long_search_obeys_its_wall_budget():
    from discopt._rust import frustrated_cycle_pack
    from discopt._relax.frustrated_cycles import _capacities
    data=capture(five_cycle())
    n,graph=_capacities(data)
    unbounded=frustrated_cycle_pack(n,graph,10_000,0,1_000)
    assert unbounded[1] and unbounded==frustrated_cycle_pack(n,graph,10_000,0,1_000,math.inf)
    short,long,_,_,finished=frustrated_cycle_pack(n,graph,10_000,0,1_000,0.)
    assert len(long)<=1 and not finished


def test_check_expiring_inside_a_long_support_keeps_the_checked_prefix(monkeypatch):
    from discopt._relax import frustrated_cycles as fc
    data=capture(triangle())
    # 1501 times around the triangle: 4503 edges, even degrees, odd parity.
    proposals=[([0,1,2],.5),([0,1,2]*1501,.5)]
    assert fc._check(data,proposals)==(-1,[(0,1,2)],True)
    polls=[]
    def clock():
        polls.append(1);return 0. if len(polls)==1 else 2.
    monkeypatch.setattr(fc.time,'perf_counter',clock)
    # Polls at edges 0 and 4096; the second is inside the long support.
    assert fc._check(data,proposals,1.)==(-1,[(0,1,2)],False) and len(polls)==2


def test_changed_native_objective_refuses_before_the_native_allowance(monkeypatch):
    from discopt._relax import frustrated_cycles as fc
    from discopt._relax.binary_multilinear_reform import reformulate_binary_multilinear
    m=triangle();data=capture(m)
    linear=reformulate_binary_multilinear(m)
    linear.minimize(linear._objective.expression+linear._variables[0])
    monkeypatch.setattr(fc,'native_allowance',lambda *a,**kw:pytest.fail('allowance before the price identity'))
    with pytest.raises(Refusal,match='does not match'):
        fc._fortet(data,linear)


def test_precheck_refuses_before_the_lazy_import(monkeypatch,capsys):
    import builtins
    from discopt._relax import frustrated_cycles_entry as entry
    monkeypatch.setattr(entry,'enabled',lambda:True)
    m=dm.Model();x=m.continuous('x',lb=0,ub=1);y=m.continuous('y',lb=0,ub=2);m.minimize(x*y)
    ordinary=builtins.__import__
    imported=[]
    def recorded(name,*args,**kwargs):
        imported.append(name);return ordinary(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',recorded)
    assert entry.prepare(m,5.,True)==5.
    monkeypatch.setattr(builtins,'__import__',ordinary)
    assert 'discopt._relax.frustrated_cycles' not in imported
    out=capsys.readouterr().out.splitlines()
    assert out[0].startswith('[feature] name=frustrated-cycles applicable=0 acted=0 seconds=')
    assert out[1:]==['[frustrated-cycles] refused: fewer than two unit coordinates']


@pytest.mark.parametrize('bounds,units',[
    ([(0,1),(0,2)],1),([(0,1),(0.,1.)],2),([(0,1),(0,math.inf)],1),([(0,1),(1,1)],1),
    ([(0,1),(-0.,1)],2),
])
def test_precheck_scalar_fast_path_counts_unit_boxes(bounds,units):
    import numpy as np
    from discopt._relax import frustrated_cycles_entry as entry
    m=dm.Model()
    for i,(lo,hi) in enumerate(bounds):
        m.continuous(f'x{i}',lb=lo,ub=hi)
    assert all(type(v.lb) is np.ndarray and v.lb.ndim==0 for v in m._variables)
    expected=None if units>=2 else 'fewer than two unit coordinates'
    assert entry.precheck(m,math.inf)==expected
    # The general path counts a unit vector by its size.
    m=dm.Model();m.continuous('v',shape=(2,),lb=0,ub=1)
    assert entry.precheck(m,math.inf) is None
