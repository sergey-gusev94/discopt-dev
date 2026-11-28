"""Observable validity, graph ownership and bounded root work contracts."""
from fractions import Fraction as F
import math
from types import SimpleNamespace
import numpy as np
import pytest
import scipy.sparse as sp
import discopt.modeling as dm
from discopt._relax import shared_scalar as ss
from discopt._relax.milp_relaxation import MilpRelaxationModel, MilpRelaxationResult
from discopt._relax.uniform_relax import build_uniform_relaxation


def model(coefficient=1.):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    v = m.continuous("v", lb=0, ub=1)
    t = m.continuous("t", lb=0, ub=1)
    m.subject_to(v == (coefficient*x)**2)
    m.subject_to(t == (coefficient*x)**3)
    m.minimize(t-v)
    return m


@pytest.mark.parametrize("l,u", [(0,1),(-3,-1),(-2,3),(1,1+2**-20),(-1e6,2e6),(2,math.inf),(-math.inf,-1)])
def test_export_preserves_graph(l,u):
    g = ss.Block(0,1,2,1.,0.,l,u,l,u)
    for upper in [False,True]:
        if not math.isfinite(u if upper else l):
            continue
        for a,b in [(0.,1.),(.375,-.625),(1.,0.)]:
            row = ss.support(g,upper,a,b)
            if row is None:  # numerical-range refusal is permitted
                continue
            c,rhs = row
            for k in range(33):
                x = F(l)+k if not math.isfinite(u) else F(u)-k if not math.isfinite(l) else F(l)+(F(u)-F(l))*F(k,32)
                assert sum(F(v)*x**(j+1) for j,v in c.items()) >= F(rhs)


def test_singular_inconsistent_third_moment():
    # Every consistent single atom has PSD localizers; either perturbation
    # violates at least one of them, including s=0 and negative s.
    for l,u in [(-3,-1),(-2,3),(0,1)]:
        for s in [F(l), F(l+u,2), F(u)]:
            for error in [F(0),F(1,16),F(-1,16)]:
                x,v,t=s,s*s,s**3+error
                determinants=[(x-l)*(t-l*v)-(v-l*x)**2,
                              (u-x)*(u*v-t)-(u*x-v)**2]
                diagonals=[x-l,t-l*v,u-x,u*v-t]
                if not error:
                    assert min(determinants+diagonals)>=0
                else:
                    assert min(determinants+diagonals)<0


def test_scaled_argument_has_its_own_coordinates(monkeypatch):
    monkeypatch.setenv(ss.FLAG,"1")
    r=build_uniform_relaxation(model(2.))
    groups=r.model._shared_scalar_blocks
    assert groups
    assert groups[0].coefficient==2.
    assert groups[0].upper==2.
    g=groups[0]
    row=ss.support(g,True,.375,-.625)
    assert row is not None
    c,rhs=row
    for x in [F(k,16) for k in range(17)]:
        vals={g.base:x,g.square:(2*x)**2,g.cube:(2*x)**3}
        assert sum(F(v)*vals[k] for k,v in c.items())>=F(rhs)


def test_bound_improves_and_stays_below_true_optimum(monkeypatch):
    monkeypatch.setenv(ss.FLAG,"1")
    r=build_uniform_relaxation(model())
    before=r.model.solve(backend="simplex")
    after,rows,stats=ss.strengthen(r.model,r.model._shared_scalar_blocks,initial=before)
    assert rows and stats["batches"]>0
    assert after.bound>before.bound+1e-3
    assert after.bound<=-4/27+1e-10
    assert stats["retained"]<=ss.MAX_ROWS
    assert stats["lpwork"]<=max(1000,0)


def test_stagnation_stops_without_objective_progress(monkeypatch):
    import discopt.solvers.milp_simplex as simplex
    from discopt.solvers import SolveStatus
    g=ss.Block(0,1,2,1.,0.,0.,1.,0.,1.)
    milp=MilpRelaxationModel(np.zeros(3),None,None,[(0.,1.)]*3,integrality=None)
    initial=MilpRelaxationResult(status="optimal",objective=0.,bound=0.,safe_bound=0.,x=np.array([.5,.25,.25]))
    calls=[]
    def solve(*args,**kw):
        calls.append(kw["max_iter"])
        kw["work"]["iterations"]=1
        x=np.array([.5+.02*len(calls),.25,.25])
        result=SimpleNamespace(status=SolveStatus.OPTIMAL,x=x,objective=0.,bound=0.)
        return result,None,SimpleNamespace(safe_bound=0.)
    monkeypatch.setattr(simplex,"solve_lp_warm_std",solve)
    _,_,stats=ss.strengthen(milp,[g],initial=initial)
    assert len(calls)==3
    assert stats["stop"]=="stagnation"
    assert stats["batches"]==3


def test_inconclusive_reoptimization_restores_rows(monkeypatch):
    import discopt.solvers.milp_simplex as simplex
    g=ss.Block(0,1,2,1.,0.,0.,1.,0.,1.)
    A=sp.csr_matrix([[1.,0.,0.]])
    milp=MilpRelaxationModel(np.zeros(3),A,np.array([1.]),[(0.,1.)]*3,integrality=None)
    initial=MilpRelaxationResult(status="optimal",objective=0.,bound=-1.,x=np.array([.5,.25,.25]))
    def solve(*args,**kw):
        kw["work"]["iterations"]=1000
        return None,None,None
    monkeypatch.setattr(simplex,"solve_lp_warm_std",solve)
    result,rows,stats=ss.strengthen(milp,[g],initial=initial)
    assert result is initial and not rows
    assert (milp._A_ub!=A).nnz==0
    assert stats["stop"]=="inconclusive_lp"


def test_native_transfer_uses_real_root_rows(monkeypatch):
    from discopt._relax.spatial_producer import build_spatial_kernel_spec
    monkeypatch.setenv(ss.FLAG,"0")
    base=build_spatial_kernel_spec(model())
    monkeypatch.setenv(ss.FLAG,"1")
    shared=[]
    cand=build_spatial_kernel_spec(model(),out_shared_scalar=shared)
    ss.attach_native(cand,shared[-1])
    assert base is not None and cand is not None
    nbase=len(base["fixed_rhs"])
    assert len(cand["fixed_rhs"])>nbase
    for k in range(17):
        x=F(k,16)
        vals=[F(0)]*cand["n_cols"]
        vals[0],vals[1],vals[2]=x,x*x,x**3
        for kind,i,j,w,p in zip(cand["term_kind"],cand["term_i"],cand["term_j"],cand["term_out"],cand["term_p"]):
            assert kind==1
            vals[w]=vals[i]**int(p)
        for r in range(nbase,len(cand["fixed_rhs"])):
            lo,hi=cand["fixed_row_ptr"][r:r+2]
            lhs=sum(F(float(a))*vals[int(j)] for a,j in zip(cand["fixed_coeffs"][lo:hi],cand["fixed_cols"][lo:hi]))
            assert lhs<=F(float(cand["fixed_rhs"][r]))


def test_disabled_build_has_no_feature_metadata(monkeypatch):
    monkeypatch.setenv(ss.FLAG,"0")
    assert not hasattr(build_uniform_relaxation(model()).model,"_shared_scalar_blocks")


def test_no_structure_solve_marker(monkeypatch,capsys):
    monkeypatch.setenv(ss.FLAG,"1")
    m=dm.Model();x=m.continuous("x",lb=0,ub=1);m.minimize(x)
    m.solve(time_limit=2,threads=1)
    out=capsys.readouterr().err
    assert out.count("[feature] name=sharedscalar")==1
    assert "applicable=0 acted=0" in out


def test_returned_point_passes_original_amplified_row(monkeypatch,capsys):
    from discopt.validation.feasibility import verify_point
    monkeypatch.setenv(ss.FLAG,"1")
    m=dm.Model()
    x=m.continuous("x",lb=0,ub=1)
    v=m.continuous("v",lb=0,ub=1)
    w=m.continuous("w",lb=-1e5,ub=0)
    m.subject_to(v==x**2)
    m.subject_to(1e5*x**3+w==0)
    m.minimize(-v-1e-5*w)
    result=m.solve(time_limit=5,threads=1,deterministic=True,max_nodes=8)
    assert "acted=1" in capsys.readouterr().err
    assert result.x is not None
    assert result.bound is None or result.bound<=-4/27+1e-6
    point=np.array([result.x["x"],result.x["v"],result.x["w"]])
    # Checked source bodies are unchanged; an auxiliary residual cannot replace
    # the original amplified row. Use the original evaluator's own row contract.
    assert len(m._constraints)==2
    assert verify_point(m,point).ok
    assert abs(point[1]-point[0]**2) <= 1e-6
    assert abs(point[2]+1e5*point[0]**3) <= 1e-6
    assert not verify_point(m,np.array([0.,0.,-0.01])).ok


def test_extreme_affine_argument_refuses_unrepresentable_row():
    groups=ss.discover({},[(1,0,1e-308,1e308,2),(2,0,1e-308,1e308,3)],[(0.,1.)])
    assert len(groups)==1
    assert ss.support(groups[0],True,1.,0.) is None
    # Both argument endpoints overflow: refuse recognition, not an exception.
    assert not ss.discover({},[(1,0,1e308,0.,2),(2,0,1e308,0.,3)],[(1e308,1.1e308)])


def test_invalid_objective_declines_before_lp(monkeypatch):
    import discopt.solvers.milp_simplex as simplex
    g=ss.Block(0,1,2,1.,0.,0.,1.,0.,1.)
    m=MilpRelaxationModel(np.zeros(3),None,None,[(0.,1.)]*3,objective_bound_valid=False)
    initial=MilpRelaxationResult(status="optimal",x=np.array([.5,.25,.25]))
    monkeypatch.setattr(simplex,"solve_lp_warm_std",lambda *a,**k: pytest.fail("invalid objective must not be solved"))
    for seed in [None, initial]:
        r,rows,stats=ss.strengthen(m,[g],initial=seed)
        assert r is seed and not rows and stats["stop"]=="objective_bound_invalid"


def test_wide_objective_solve_does_not_crash(monkeypatch):
    monkeypatch.setenv(ss.FLAG,"1")
    m=dm.Model();x=m.continuous("x",lb=0,ub=1e4);y=m.continuous("y",lb=-1e13,ub=1e13)
    m.subject_to(y>=x**3-1e4*x**2);m.minimize(y)
    r=m.solve(time_limit=10,threads=1,deterministic=True,max_nodes=1)
    assert r.status!="error"
    if r.bound is not None: assert r.bound<=-4e12/27+1e-3


def test_switch_on_identity_without_pairs_on_cold_python_tree(monkeypatch):
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL","0")
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","0")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS","0")
    from discopt._relax.mccormick_lp import MccormickLPRelaxer
    original=MccormickLPRelaxer.solve_at_node
    captures=[]
    def spy(self,*args,**kwargs):
        if kwargs.get("out_cuts") is not None: captures.append(True)
        return original(self,*args,**kwargs)
    monkeypatch.setattr(MccormickLPRelaxer,"solve_at_node",spy)
    import discopt._relax.mccormick_lp as mc
    monkeypatch.setattr(mc,"column_identities",lambda *a,**k: pytest.fail("pair-free solve must not build pool identities"))
    def solve(flag):
        monkeypatch.setenv(ss.FLAG,flag)
        m=dm.Model();x=m.continuous("x",lb=-2,ub=2);y=m.continuous("y",lb=-2,ub=2)
        m.subject_to(x+y>=1);m.minimize(x*y)
        r=m.solve(time_limit=30,threads=1,deterministic=True,max_nodes=20)
        return r.status,r.objective,r.bound,r.node_count
    assert solve("0")==solve("1")
    assert not captures


@pytest.mark.parametrize("a,b",[(2.,0.),(2.,1.)])
@pytest.mark.parametrize("capture",[False,True])
def test_affine_python_feature_pool_replays_only_its_rows(monkeypatch,a,b,capture):
    from discopt._relax.mccormick_lp import MccormickLPRelaxer,column_identities,_remap_pool_rows
    monkeypatch.setenv(ss.FLAG,"1");monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","0")
    m=dm.Model();x=m.continuous("x",lb=0,ub=1);v=m.continuous("v",lb=0,ub=9);t=m.continuous("t",lb=-8,ub=27)
    m.subject_to(v==(a*x+b)**2);m.subject_to(t==(a*x+b)**3);m.minimize(t-v)
    relaxer=MccormickLPRelaxer(m);relaxer.set_shared_scalar_root([0,0,-8],[1,9,27])
    chunks=[] if capture else None
    relaxer.solve_at_node([0,0,-8],[1,9,27],time_limit=20,out_cuts=chunks)
    assert relaxer._shared_scalar_pool is not None
    A,rhs,ids=relaxer._shared_scalar_pool
    r=build_uniform_relaxation(m)
    vm={"monomial":r.monomial_map,"affine_power":r.affine_power_atom_specs}
    newids=column_identities(vm,len(r.model._c),3,affine_powers=True)
    replay,sides,kept,skipped=_remap_pool_rows(A.toarray(),rhs,ids,newids,len(newids))
    assert kept==A.shape[0]>0 and skipped==0
    absent=tuple(("orig",k) if k<3 else ("opaque",k) for k in range(len(newids)))
    assert _remap_pool_rows(A.toarray(),rhs,ids,absent,len(absent))[2]==0
    # Fresh compatible node LPs inherit only the feature's private chunk.
    child=relaxer.solve_at_node([.25,0,-8],[.75,9,27],time_limit=20,inherited_cuts=chunks[0] if chunks else None)
    assert child.status!="error"


def test_negative_scale_and_binary_exclusion():
    groups=ss.discover({},[(1,0,-2.,1.,2),(2,0,-2.,1.,3)],[(0.,1.)])
    assert len(groups)==1 and groups[0].lower==-1 and groups[0].upper==1
    assert not ss.discover({(0,2):1,(0,3):2},[],[(0.,1.)],binary=[0])
    g=groups[0]
    for upper in [False,True]:
        c,rhs=ss.support(g,upper,.375,-.625)
        for k in range(17):
            x=F(k,16);s=1-2*x
            vals={0:x,1:s*s,2:s**3}
            assert sum(F(v)*vals[j] for j,v in c.items())>=F(rhs)


def test_probe_discovery_does_not_report_applicability(monkeypatch):
    monkeypatch.setenv(ss.FLAG,"1")
    with ss.scope():
        build_uniform_relaxation(model())
        assert ss._scope.get()["applicable"]==0


def test_reoptimization_reuses_basis_and_observed_lp_iterations(monkeypatch):
    import discopt.solvers.milp_simplex as simplex
    r=build_uniform_relaxation(model());m=r.model
    initial=m.solve(backend="simplex")
    assert m._warm_basis is not None
    m._shared_scalar_lp_iterations=2345
    seen=[]
    def solve(*args,**kw):
        seen.append(kw)
        kw["work"]["iterations"]=2345
        return None,None,None
    monkeypatch.setattr(simplex,"solve_lp_warm_std",solve)
    ss.strengthen(m,ss.discover(r.monomial_map,[],m._bounds),initial=initial)
    assert seen and seen[0]["in_basis"] is m._warm_basis
    assert seen[0]["max_iter"]==2345


def test_native_replay_into_tighter_real_root(monkeypatch):
    from discopt._relax.spatial_producer import build_spatial_kernel_spec
    monkeypatch.setenv(ss.FLAG,"1")
    first=[];root=build_spatial_kernel_spec(model(),out_shared_scalar=first)
    rows=[];ss.attach_native(root,first[-1],out_rows=rows)
    assert rows
    second=[];target=build_spatial_kernel_spec(model(),bounds=(np.array([.25,0,0]),np.array([.75,1,1])),out_shared_scalar=second)
    n=len(target["fixed_rhs"])
    ss.inherit_native(target,second[-1],rows[0])
    assert len(target["fixed_rhs"])>n
    for x in [F(1,4),F(1,2),F(3,4)]:
        vals=[F(0)]*target["n_cols"];vals[:3]=[x,x*x,x**3]
        for i,w,p in zip(target["term_i"],target["term_out"],target["term_p"]): vals[w]=vals[i]**int(p)
        for j in range(n,len(target["fixed_rhs"])):
            lo,hi=target["fixed_row_ptr"][j:j+2]
            assert sum(F(float(a))*vals[int(k)] for a,k in zip(target["fixed_coeffs"][lo:hi],target["fixed_cols"][lo:hi]))<=F(float(target["fixed_rhs"][j]))


def test_native_without_cuts_keeps_fixed_arrays_and_skips_identities(monkeypatch):
    import discopt._relax.mccormick_lp as mc
    from discopt._relax.spatial_producer import build_spatial_kernel_spec
    monkeypatch.setenv(ss.FLAG,"1")
    monkeypatch.setattr(mc,"column_identities",lambda *a,**k: pytest.fail("no-cut native gate must not build identities"))
    m=dm.Model();x=m.continuous("x",lb=0,ub=1);y=m.continuous("y",lb=0,ub=1)
    m.minimize(x*y)
    bundles=[];spec=build_spatial_kernel_spec(m,out_shared_scalar=bundles)
    assert not bundles  # no retained LP model when the structural gate fails
    bundles=[];spec=build_spatial_kernel_spec(model(),out_shared_scalar=bundles)
    bundles[-1][1]._objective_bound_valid=False
    fields=["fixed_row_ptr","fixed_cols","fixed_coeffs","fixed_rhs"]
    arrays=[spec[k] for k in fields]
    stats=ss.attach_native(spec,bundles[-1])
    assert stats["rows"]==0
    assert all(spec[k] is a for k,a in zip(fields,arrays))


def _wide_objective_model():
    # y's box floor (-1e11) is below the objective-floor cap, so an LP on the
    # declared box has no valid objective bound; on y in [-1, 1] it has one.
    m=dm.Model()
    x=m.continuous("x",lb=0,ub=1);v=m.continuous("v",lb=0,ub=1);t=m.continuous("t",lb=0,ub=1)
    y=m.continuous("y",lb=-1e17,ub=1e17)
    m.subject_to(v==x**2);m.subject_to(t==x**3);m.subject_to(y>=x-1)
    m.minimize(t-v+1e-6*y)
    return m


def test_invalid_probe_does_not_spend_the_root_attempt(monkeypatch):
    from discopt._relax.mccormick_lp import MccormickLPRelaxer
    monkeypatch.setenv(ss.FLAG,"1");monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","0")
    stops=[]
    original=ss.strengthen
    def spy(*a,**k):
        out=original(*a,**k);stops.append(out[2]["stop"]);return out
    monkeypatch.setattr(ss,"strengthen",spy)
    relaxer=MccormickLPRelaxer(_wide_objective_model())
    wide=([0,0,0,-1e17],[1,1,1,1e17]);tight=([0,0,0,-1],[1,1,1,1])
    relaxer.set_shared_scalar_root(*wide)
    relaxer.solve_at_node(*wide,time_limit=20)
    assert stops==["objective_bound_invalid"]
    assert not relaxer._shared_scalar_done and relaxer._shared_scalar_pool is None
    # The root node's tightened box is named next; the attempt runs there.
    relaxer.set_shared_scalar_root(*tight,node=True)
    relaxer.solve_at_node(*tight,time_limit=20)
    assert len(stops)==2 and stops[1]!="objective_bound_invalid"
    assert relaxer._shared_scalar_done and relaxer._shared_scalar_pool is not None
    # At most one attempt: neither the root box again nor a child box separates.
    relaxer.solve_at_node(*tight,time_limit=20)
    relaxer.solve_at_node([.25,0,0,-1],[.75,1,1,1],time_limit=20)
    assert len(stops)==2


def test_rows_are_not_replayed_outside_their_base_domain(monkeypatch):
    import discopt._relax.mccormick_lp as mc
    monkeypatch.setenv(ss.FLAG,"1");monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","0")
    relaxer=mc.MccormickLPRelaxer(model())
    root=([0,0,0],[.5,1,1])
    relaxer.set_shared_scalar_root(*root)
    relaxer.solve_at_node(*root,time_limit=20)
    assert relaxer._shared_scalar_pool is not None
    replays=[]
    original=mc._remap_pool_rows
    monkeypatch.setattr(mc,"_remap_pool_rows",lambda *a,**k: replays.append(1) or original(*a,**k))
    relaxer.solve_at_node([0,0,0],[1,1,1],time_limit=20)  # x leaves [0, .5]
    assert not replays
    relaxer.solve_at_node([.1,0,0],[.4,1,1],time_limit=20)
    assert replays


def test_solver_attempts_at_root_node_after_refused_probe(monkeypatch,capsys):
    from discopt._relax.mccormick_lp import MccormickLPRelaxer
    monkeypatch.setenv(ss.FLAG,"1")
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL","0")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS","0")
    roots=[];calls=[]
    register=MccormickLPRelaxer.set_shared_scalar_root
    def record_root(self,lb,ub,**kw):
        roots.append((tuple(lb),tuple(ub)));return register(self,lb,ub,**kw)
    monkeypatch.setattr(MccormickLPRelaxer,"set_shared_scalar_root",record_root)
    original=ss.strengthen
    def first_refused(milp,*a,**k):
        # The first root LP stands for a probe solved before root tightening
        # finished: its objective bound is invalid.
        calls.append(roots[-1])
        if len(calls)>1:
            return original(milp,*a,**k)
        valid=milp._objective_bound_valid
        milp._objective_bound_valid=False
        try:
            return original(milp,*a,**k)
        finally:
            milp._objective_bound_valid=valid
    monkeypatch.setattr(ss,"strengthen",first_refused)
    model().solve(time_limit=30,threads=1,deterministic=True,max_nodes=8)
    err=capsys.readouterr().err
    assert "stop=objective_bound_invalid" in err
    assert "applicable=1 acted=1" in err
    # The probe box and then the root node's box are named; the second attempt
    # runs on the root node's box.
    assert len(roots)==2 and len(calls)==2 and calls[1]==roots[1]


def test_rows_captured_by_the_ordinary_pool_stay_in_their_domain(monkeypatch):
    from discopt._relax.mccormick_lp import MccormickLPRelaxer
    monkeypatch.setenv(ss.FLAG,"1");monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","0")
    m=dm.Model()
    x=m.continuous("x",lb=0,ub=1);v=m.continuous("v",lb=0,ub=1);t=m.continuous("t",lb=0,ub=1)
    m.subject_to(v==x**2);m.subject_to(t==x**3);m.minimize(.6*v-t)
    relaxer=MccormickLPRelaxer(m)
    root=([0,0,0],[.5,1,1])
    relaxer.set_shared_scalar_root(*root)
    chunks=[]
    relaxer.solve_at_node(*root,time_limit=20,out_cuts=chunks)
    assert relaxer._shared_scalar_pool is not None
    # On x in [0, 1] the point x = 1 has objective -0.4; rows separated for
    # x <= 0.5 must not reach this box through the ordinary pool.
    r=relaxer.solve_at_node([0,0,0],[1,1,1],time_limit=20,inherited_cuts=chunks[0] if chunks else None)
    assert r.lower_bound is not None and r.lower_bound<=-.4+1e-7


def test_pending_attempt_is_not_skipped_by_the_incremental_path(monkeypatch,capsys):
    monkeypatch.setenv(ss.FLAG,"1")
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","1")
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL","0")
    monkeypatch.setenv("DISCOPT_ROOT_LP_PROBE_TIGHT","0")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS","0")
    # y is declared free, so the probe on the declared box has no valid
    # objective bound; root tightening gives y its rows' bounds [-1, 1].
    m=dm.Model()
    x=m.continuous("x",lb=0,ub=1);y=m.continuous("y",lb=-math.inf,ub=math.inf)
    m.subject_to(y>=-1);m.subject_to(y<=1)
    m.minimize(x**3-x**2+1e-3*y)
    r=m.solve(time_limit=30,threads=1,deterministic=True,max_nodes=1)
    err=capsys.readouterr().err
    assert "stop=objective_bound_invalid" in err
    assert "applicable=1 acted=1" in err
    assert r.bound is not None and r.bound<=-4/27-1e-3+1e-6


def test_pair_free_probe_keeps_the_incremental_path(monkeypatch):
    import discopt._relax.mccormick_lp as mc
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","1")
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL","0")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS","0")
    builds=[]
    original=mc.build_milp_relaxation
    monkeypatch.setattr(mc,"build_milp_relaxation",lambda *a,**k: builds.append(1) or original(*a,**k))
    def solve(flag):
        monkeypatch.setenv(ss.FLAG,flag)
        builds.clear()
        m=dm.Model();x=m.continuous("x",lb=0,ub=1);y=m.continuous("y",lb=0,ub=1)
        m.subject_to(x+2*y==1);m.minimize(x**2+y**2-3*x*y)
        r=m.solve(time_limit=30,threads=1,deterministic=True,max_nodes=20)
        return (r.status,r.objective,r.bound,r.node_count,r.root_bound),len(builds)
    off,on=solve("0"),solve("1")
    assert off[1]>0
    assert on==off


def test_refusal_at_the_root_node_spends_the_attempt(monkeypatch):
    from discopt._relax.mccormick_lp import MccormickLPRelaxer
    monkeypatch.setenv(ss.FLAG,"1");monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","0")
    stops=[]
    original=ss.strengthen
    def spy(*a,**k):
        out=original(*a,**k);stops.append(out[2]["stop"]);return out
    monkeypatch.setattr(ss,"strengthen",spy)
    relaxer=MccormickLPRelaxer(_wide_objective_model())
    wide=([0,0,0,-1e17],[1,1,1,1e17])
    relaxer.set_shared_scalar_root(*wide)
    relaxer.solve_at_node(*wide,time_limit=20)
    assert relaxer._shared_scalar_retry and not relaxer._shared_scalar_done
    # The root node's box is still invalid: the second refusal ends the attempt.
    relaxer.set_shared_scalar_root(*wide,node=True)
    relaxer.solve_at_node(*wide,time_limit=20)
    assert stops==["objective_bound_invalid"]*2
    assert relaxer._shared_scalar_done and not relaxer._shared_scalar_retry
    relaxer.solve_at_node(*wide,time_limit=20)
    assert len(stops)==2


def test_retry_without_rows_leaves_the_incremental_solve_unchanged(monkeypatch,capsys):
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","1")
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL","0")
    monkeypatch.setenv("DISCOPT_ROOT_LP_PROBE_TIGHT","0")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS","0")
    def solve(flag):
        monkeypatch.setenv(ss.FLAG,flag)
        m=dm.Model()
        x=m.continuous("x",lb=0,ub=1);y=m.continuous("y",lb=-math.inf,ub=math.inf)
        m.subject_to(y>=-1);m.subject_to(y<=1)
        m.minimize(x**2-x**3+1e-3*y)
        r=m.solve(time_limit=30,threads=1,deterministic=True,max_nodes=20)
        return r.status,r.objective,r.bound,r.node_count,r.root_bound
    off=solve("0")
    capsys.readouterr()
    on=solve("1")
    err=capsys.readouterr().err
    # The retry runs and keeps no row, so the solve is the switch-off solve.
    assert err.count("stop=objective_bound_invalid")==1 and "retained=0" in err
    assert "applicable=1 acted=0" in err
    assert on==off


def test_pending_retry_is_reserved_for_the_root_node(monkeypatch):
    from discopt._relax.mccormick_lp import MccormickLPRelaxer
    monkeypatch.setenv(ss.FLAG,"1");monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","0")
    stops=[]
    original=ss.strengthen
    def spy(*a,**k):
        out=original(*a,**k);stops.append(out[2]["stop"]);return out
    monkeypatch.setattr(ss,"strengthen",spy)
    relaxer=MccormickLPRelaxer(_wide_objective_model())
    wide=([0,0,0,-1e17],[1,1,1,1e17]);tight=([0,0,0,-1],[1,1,1,1])
    relaxer.set_shared_scalar_root(*wide)
    relaxer.solve_at_node(*wide,time_limit=20)
    # A root cut-pool capture on the probe box does not take the retry.
    relaxer.solve_at_node(*wide,time_limit=20,out_cuts=[])
    assert stops==["objective_bound_invalid"]
    relaxer.set_shared_scalar_root(*tight,node=True)
    relaxer.solve_at_node(*tight,time_limit=20)
    assert len(stops)==2 and relaxer._shared_scalar_pool is not None


def test_no_kept_row_returns_the_callers_result(monkeypatch):
    import discopt.solvers.milp_simplex as simplex
    from discopt.solvers import SolveStatus
    g=ss.Block(0,1,2,1.,0.,0.,1.,0.,1.)
    # An integral relaxation: strengthen re-solves it as an LP, whose point lies
    # on the graph, so no row separates and the caller's MILP result stands.
    milp=MilpRelaxationModel(np.zeros(3),None,None,[(0.,1.)]*3,integrality=np.array([0,0,0]))
    initial=MilpRelaxationResult(status="optimal",objective=1.,bound=1.,safe_bound=1.,x=np.array([.5,.25,.125]))
    def solve(*args,**kw):
        kw["work"]["iterations"]=1
        result=SimpleNamespace(status=SolveStatus.OPTIMAL,x=np.array([.5,.25,.125]),objective=0.,bound=0.)
        return result,None,SimpleNamespace(safe_bound=0.)
    monkeypatch.setattr(simplex,"solve_lp_warm_std",solve)
    result,rows,stats=ss.strengthen(milp,[g],initial=initial)
    assert not rows and stats["stop"]=="no_cuts"
    assert result is initial


def _python_tree_declared_probe(monkeypatch):
    monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","1")
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL","0")
    monkeypatch.setenv("DISCOPT_ROOT_LP_PROBE_TIGHT","0")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS","0")


def test_refusal_during_pool_capture_leaves_the_root_node_solve_unchanged(monkeypatch,capsys):
    _python_tree_declared_probe(monkeypatch)
    def solve(flag):
        monkeypatch.setenv(ss.FLAG,flag)
        m=dm.Model()
        x=m.continuous("x",lb=0,ub=1);u=m.continuous("u",lb=0,ub=1);v=m.continuous("v",lb=0,ub=1)
        y=m.continuous("y",lb=-math.inf,ub=math.inf)
        m.subject_to(y>=-1);m.subject_to(y<=1)
        m.minimize(x**3+x**2+u*v+1e-3*y)
        r=m.solve(time_limit=30,threads=1,deterministic=True,max_nodes=20)
        return r.status,r.objective,r.bound,r.node_count,r.root_bound
    off=solve("0")
    capsys.readouterr()
    on=solve("1")
    err=capsys.readouterr().err
    assert "stop=objective_bound_invalid" in err and "applicable=1 acted=0" in err
    assert on==off


def test_refusals_stop_at_the_root_node(monkeypatch,capsys):
    _python_tree_declared_probe(monkeypatch)
    monkeypatch.setenv(ss.FLAG,"1")
    m=dm.Model()
    x=m.continuous("x",lb=0,ub=1)
    y=m.continuous("y",lb=-math.inf,ub=math.inf);z=m.continuous("z",lb=-math.inf,ub=math.inf)
    m.subject_to(y>=z)
    m.minimize(x**3-x**2+1e-3*y-1e-3*z)
    m.solve(time_limit=30,threads=1,deterministic=True,max_nodes=20)
    err=capsys.readouterr().err
    # The probe refuses and leaves a retry; the root-pool capture on the probe
    # box does not take it; the root node refuses and spends it.
    assert err.count("[sharedscalar]")==2
    assert err.count("stop=objective_bound_invalid")==2
    assert "applicable=1 acted=0" in err


def _incremental_retry(monkeypatch, flag, cubic_sign, before_root=None, **root_kw):
    """Probe refusal (declared box, free y), then the root node's tightened box.

    Returns the root node's (status, lower bound) and the marker seconds.
    """
    import discopt._relax.mccormick_lp as mc
    monkeypatch.setenv(ss.FLAG,flag);monkeypatch.setenv("DISCOPT_INCREMENTAL_MC","1")
    m=dm.Model()
    x=m.continuous("x",lb=0,ub=1);y=m.continuous("y",lb=-math.inf,ub=math.inf)
    m.subject_to(y>=-1);m.subject_to(y<=1)
    m.minimize(cubic_sign*(x**3-x**2)+1e-3*y)
    with ss.scope():
        relaxer=mc.MccormickLPRelaxer(m)
        probe=([0,-math.inf],[1,math.inf]);root=([0,-1],[1,1])
        relaxer.set_shared_scalar_root(*probe)
        relaxer.solve_at_node(*probe,time_limit=30,out_cuts=[])
        assert flag=="0" or relaxer._shared_scalar_retry
        relaxer.set_shared_scalar_root(*root,node=True)
        if before_root: before_root()
        r=relaxer.solve_at_node(*root,**{"time_limit":30,**root_kw})
        return (r.status,r.lower_bound),ss._scope.get()["seconds"]


def test_failed_retry_build_keeps_the_incremental_result(monkeypatch):
    import discopt._relax.mccormick_lp as mc
    def fail():
        def boom(*a,**k): raise MemoryError("injected")
        monkeypatch.setattr(mc,"build_milp_relaxation",boom)
    off,_=_incremental_retry(monkeypatch,"0",-1)
    monkeypatch.undo()
    on,_=_incremental_retry(monkeypatch,"1",-1,before_root=fail)
    assert on==off and off[0]=="optimal"


def test_retry_respects_the_enclosing_solve_deadline(monkeypatch):
    import time
    off,_=_incremental_retry(monkeypatch,"0",1,solve_deadline=time.perf_counter()-1)
    on,_=_incremental_retry(monkeypatch,"1",1,solve_deadline=time.perf_counter()-1)
    assert on==off
    # With budget left, the same retry keeps rows and tightens the bound.
    kept,_=_incremental_retry(monkeypatch,"1",1)
    assert kept[1]>off[1]+1e-3


def test_retry_build_is_charged_to_the_feature(monkeypatch):
    import time
    import discopt._relax.mccormick_lp as mc
    def slow():
        original=mc.build_milp_relaxation
        def build(*a,**k):
            time.sleep(.3);return original(*a,**k)
        monkeypatch.setattr(mc,"build_milp_relaxation",build)
    _,seconds=_incremental_retry(monkeypatch,"1",-1,before_root=slow)
    assert seconds>=.3


def test_rows_undone_after_a_failed_lp_do_not_count_as_acted(monkeypatch):
    import discopt.solvers.milp_simplex as simplex
    g=ss.Block(0,1,2,1.,0.,0.,1.,0.,1.)
    milp=MilpRelaxationModel(np.zeros(3),None,None,[(0.,1.)]*3,integrality=None)
    initial=MilpRelaxationResult(status="optimal",objective=0.,bound=-1.,x=np.array([.5,.25,.25]))
    def solve(*args,**kw):
        kw["work"]["iterations"]=1
        return None,None,None
    monkeypatch.setattr(simplex,"solve_lp_warm_std",solve)
    with ss.scope():
        result,rows,stats=ss.strengthen(milp,[g],initial=initial)
        state=ss._scope.get()
        assert stats["rows"]>0 and stats["retained"]==0 and not rows
        assert state["applicable"]==1 and state["acted"]==0


def test_retry_declines_a_lift_the_cold_path_declines(monkeypatch):
    import discopt._relax.mccormick_lp as mc
    original=mc._lp_lift_too_large
    built=[]
    def too_large():
        # Only a lift built after this point (the retry's own) is too large.
        build=mc.build_milp_relaxation
        monkeypatch.setattr(mc,"build_milp_relaxation",lambda *a,**k: built.append(1) or build(*a,**k))
        monkeypatch.setattr(mc,"_lp_lift_too_large",lambda *a: bool(built) or original(*a))
        monkeypatch.setattr(mc.MccormickLPRelaxer,"_shared_scalar_attempt",
                            lambda *a,**k: pytest.fail("a declined lift must not be separated"))
    off,_=_incremental_retry(monkeypatch,"0",1)
    monkeypatch.undo()
    on,_=_incremental_retry(monkeypatch,"1",1,before_root=too_large)
    # Without the guard the same retry keeps rows and tightens the bound.
    assert built and on==off


def test_retry_does_not_build_without_budget(monkeypatch):
    import discopt._relax.mccormick_lp as mc
    builds=[]
    def count():
        original=mc.build_milp_relaxation
        monkeypatch.setattr(mc,"build_milp_relaxation",lambda *a,**k: builds.append(1) or original(*a,**k))
    off,_=_incremental_retry(monkeypatch,"0",1,time_limit=0)
    monkeypatch.undo()
    on,_=_incremental_retry(monkeypatch,"1",1,before_root=count,time_limit=0)
    assert on==off and not builds


def test_retry_starts_no_lp_after_its_build_crosses_the_solve_deadline(monkeypatch):
    import time
    import discopt._relax.mccormick_lp as mc
    import discopt.solvers.milp_simplex as simplex
    end=[None]
    def slow_build_then_no_lp():
        original=mc.build_milp_relaxation
        def build(*a,**k):
            out=original(*a,**k)
            while time.perf_counter()<end[0]: time.sleep(.01)
            return out
        monkeypatch.setattr(mc,"build_milp_relaxation",build)
        lp=simplex.solve_lp_warm_std
        def no_retry_lp(*a,**k):
            assert sys._getframe(1).f_globals.get("__name__")!=ss.__name__, "retry LP after the deadline"
            return lp(*a,**k)
        monkeypatch.setattr(simplex,"solve_lp_warm_std",no_retry_lp)
    import sys
    end[0]=time.perf_counter()+3600
    off,_=_incremental_retry(monkeypatch,"0",1,solve_deadline=end[0])
    monkeypatch.undo()
    end[0]=time.perf_counter()+1.5
    on,_=_incremental_retry(monkeypatch,"1",1,before_root=slow_build_then_no_lp,solve_deadline=end[0])
    assert on==off


def test_failure_inside_the_retry_keeps_the_incremental_result(monkeypatch):
    import sys
    import discopt.solvers.milp_simplex as simplex
    def failing_retry_lp():
        lp=simplex.solve_lp_warm_std
        def fail(*a,**k):
            if sys._getframe(1).f_globals.get("__name__")==ss.__name__:
                raise MemoryError("injected")
            return lp(*a,**k)
        monkeypatch.setattr(simplex,"solve_lp_warm_std",fail)
    off,_=_incremental_retry(monkeypatch,"0",1)
    monkeypatch.undo()
    on,_=_incremental_retry(monkeypatch,"1",1,before_root=failing_retry_lp)
    assert on==off and off[0]=="optimal"


def test_cold_solve_after_kept_rows_never_weakens_the_node(monkeypatch):
    import discopt._relax.mccormick_lp as mc
    calls=[]
    def cold_fails():
        # The retry's own build succeeds; the node's cold solve that follows
        # cannot build and has no bound.
        build=mc.build_milp_relaxation
        def second_fails(*a,**k):
            calls.append(1)
            if len(calls)>1: raise MemoryError("injected")
            return build(*a,**k)
        monkeypatch.setattr(mc,"build_milp_relaxation",second_fails)
    off,_=_incremental_retry(monkeypatch,"0",1)
    monkeypatch.undo()
    on,_=_incremental_retry(monkeypatch,"1",1,before_root=cold_fails)
    assert len(calls)==2 and on==off
    monkeypatch.undo()
    kept,_=_incremental_retry(monkeypatch,"1",1)
    assert kept[1]>off[1]+1e-3
