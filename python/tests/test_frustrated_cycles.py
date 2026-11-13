"""Observable structural and certificate contracts of frustrated cycles."""
from fractions import Fraction as F
import itertools
import math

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
    left=prepare(m,10,True)
    assert prework_seconds(m,0.)==pytest.approx(10-left,abs=math.ulp(10.),rel=0)
    assert prework_seconds(m,2.)==2.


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


def test_refused_coordinate_precheck_is_charged(monkeypatch):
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
    assert left<.99
    assert prework_seconds(m,0.)==pytest.approx(1-left,abs=math.ulp(1.),rel=0)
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
    m=dm.Model();x=m.continuous('x',lb=0,ub=1);m.minimize(x*x)
    ordinary=builtins.__import__
    def slow_import(name,*args,**kwargs):
        if name=='discopt._relax.frustrated_cycles':
            time.sleep(.02)
        return ordinary(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',slow_import)
    left=entry.prepare(m,1.,True)
    assert left<.99
    assert prework_seconds(m,0.)==pytest.approx(1-left,abs=math.ulp(1.),rel=0)
    assert not hasattr(m,'_frustrated_cycles')


def test_refused_gate_reports_its_measured_cost(monkeypatch,capsys):
    import re
    from discopt._relax.frustrated_cycles import prepare
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS','1')
    m=dm.Model();x=m.continuous('x',lb=0,ub=1);m.minimize(x*x)
    left=prepare(m,1.,True)
    match=re.fullmatch(r'\[feature\] name=frustrated-cycles applicable=0 acted=0 seconds=([0-9.]+)\n',capsys.readouterr().out)
    assert match is not None
    assert 0<=float(match[1])<=1-left+1e-9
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
        monkeypatch.setattr(fc, 'native_allowance', refuse_allowance)
    result=SolveResult(status='optimal',objective=-1.,x={v.name:0. for v in m._variables},
        bound=-1.,bound_valid=True,bound_source='bnb_tree',gap_certified=True)
    finish(m,result,raw=True)
    assert 'acted=0' in capsys.readouterr().out
