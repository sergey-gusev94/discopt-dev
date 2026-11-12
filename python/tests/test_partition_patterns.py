"""Exhaustive contracts of the private exact pool and cover proof."""
from fractions import Fraction as Q
from itertools import combinations
import random

import pytest
from discopt._rust import PartitionPool
from discopt.solvers.partition_patterns import pair_representation, Refusal


def group(pool, n, *, objective=None, rows=(), fixed=0):
    objective = objective or (0,[0]*n,[[0]*n for _ in range(n)])
    pool.group([1<<i for i in range(n)],fixed,0,objective,list(rows),True)


def test_conditioned_fixed_one_keeps_both_row_sides():
    # x=1 conditions 10y-9xy to y. In particular y=1 is feasible.
    pool=PartitionPool(2,5)
    q=[[0,-9],[-9,0]]
    group(pool,2,fixed=1,rows=[(0,-5,[0,10],q,0,0),(0,0,[0,-10],[[0,9],[9,0]],0,0)])
    assert {m for _,m,_ in pool.winners(list(range(pool.summary()[0])))} == {1,3}


def test_ambiguous_final_row_refuses_entire_proof():
    pool=PartitionPool(1,5)
    group(pool,1,rows=[(0,0,[1],[[0]],1,3)])
    assert not pool.summary()[3]
    with pytest.raises(ValueError,match='ambiguous final'):
        pool.prove([])


def test_publication_only_ambiguity_does_not_remove_exact_finish():
    pool=PartitionPool(1,5)
    # Add a feasible zero-cost singleton, and exclude a separate pattern group.
    group(pool,1)
    group(pool,1,rows=[(0,0,[2],[[0]],1,3)])
    assert pool.summary()[3:5] == (True,False)
    complete,bound,winner,_=pool.prove([])
    assert complete and bound==0 and len(winner)==1


def test_another_row_certifies_exclusion():
    pool=PartitionPool(1,5)
    group(pool,1,rows=[(0,0,[1],[[0]],2,2),(0,0,[4],[[0]],1,1)])
    assert pool.summary()[3:5] == (True,True)


def test_random_pools_equal_exhaustive_subsets():
    rng=random.Random(21041)
    for _ in range(35):
        n=5
        a=[rng.randrange(-7,8) for _ in range(n)]
        q=[[0]*n for _ in range(n)]
        for i,j in combinations(range(n),2):
            q[i][j]=q[j][i]=rng.randrange(-4,5)
        constant=rng.randrange(-5,2)
        pool=PartitionPool(n,5)
        group(pool,n,rows=[(0,constant,a,q,0,0)])
        expected={mask for mask in range(1,1<<n) if constant+sum(a[i] for i in range(n) if mask>>i&1)+sum(q[i][j] for i,j in combinations(range(n),2) if mask>>i&1 and mask>>j&1)<=0}
        actual={mask for _,mask,_ in pool.winners(list(range(pool.summary()[0])))}
        assert actual==expected


def test_proof_and_arbitrary_multiplier_correction_equal_exhaustive_covers():
    pool=PartitionPool(4,5)
    objective=(0,[-4,2,-3,1],[[0,1,2,-1],[1,0,-3,2],[2,-3,0,4],[-1,2,4,0]])
    group(pool,4,objective=objective)
    columns=pool.winners(list(range(pool.summary()[0])))
    def optimum(mask):
        if not mask:return 0
        e=(mask&-mask).bit_length()-1
        return min(c+optimum(mask^cover) for cover,_,c in columns if cover>>e&1 and cover&mask==cover)
    oracle=optimum(15)
    for pi in ([0]*4,[11,-6,3,-9],[-1,-1,-1,-1]):
        complete,bound,winner,_=pool.prove([pi])
        assert complete and bound==oracle*65536
        assert sum(columns[i][2] for i in winner)==oracle


def test_triangle_certificate_and_missing_orientation():
    n=5
    edges=list(combinations(range(n),2)); index={e:i for i,e in enumerate(edges)}
    rows=[]
    for a,b,c in combinations(range(n),3):
        triple=[index[a,b],index[a,c],index[b,c]]
        for positive in triple:
            rows.append({(v,):Q(1 if v==positive else -1) for v in triple})
    recognized=pair_representation(len(edges),rows)
    assert recognized[0]==5
    assert len(recognized[3])==len(rows)
    with pytest.raises(Refusal):
        pair_representation(len(edges),rows[:-1])
    with pytest.raises(Refusal):
        pair_representation(len(edges),[{m:2*c for m,c in p.items()} for p in rows])


def triangle_model(*, carrier_coefficient=4, row_coefficient=1):
    import discopt.modeling as dm
    m=dm.Model()
    x=[m.binary('x'+str(i)) for i in range(3)]
    t=m.continuous('t',lb=-float('inf'),ub=float('inf'))
    for i in range(3):
        m.subject_to(x[i] <= sum(x[j] for j in range(3) if j!=i))
    m.subject_to(row_coefficient*t >= 1+x[0])
    m.minimize(carrier_coefficient*t+3*x[0])
    return m


def test_nonunit_epigraph_coefficient_and_full_objective():
    from discopt.solvers.partition_patterns import attempt
    r=attempt(triangle_model(carrier_coefficient=4,row_coefficient=2),10)
    assert r.status=='optimal' and r.objective==r.bound==2
    assert r.x['t']==.5


def test_nonrepresentable_carrier_lift_refuses_before_result():
    from discopt.solvers.partition_patterns import attempt
    with pytest.raises(Refusal,match='nonrepresentable carrier'):
        attempt(triangle_model(carrier_coefficient=3,row_coefficient=3),10)


def test_checked_native_arithmetic_refuses_overflow():
    pool=PartitionPool(1,5)
    with pytest.raises(ValueError,match='overflow'):
        group(pool,1,objective=(2**127-1,[1],[[0]]))
    pool=PartitionPool(1,5)
    group(pool,1)
    with pytest.raises(ValueError,match='overflow'):
        pool.prove([[-2**127]])


def test_relabelled_pair_certificates_including_small_line_graph_ambiguity():
    rng=random.Random(712)
    for n in (3,4,5,6):
        edges=list(combinations(range(n),2))
        labels=list(range(len(edges)));rng.shuffle(labels)
        index=dict(zip(edges,labels))
        rows=[]
        for a,b,c in combinations(range(n),3):
            triple=[index[a,b],index[a,c],index[b,c]]
            for positive in triple:
                rows.append({(v,):Q(1 if v==positive else -1) for v in triple})
        rng.shuffle(rows)
        assert pair_representation(len(edges),rows)[0]==n
        # Complementing the separation encoding changes the triangle constant.
        complemented=[{**{m:-c for m,c in p.items()},():Q(-1)} for p in rows]
        with pytest.raises(Refusal):
            pair_representation(len(edges),complemented)


def test_strict_margin_on_coarse_row_grid_keeps_a_clear_unit_exclusion():
    from discopt.solvers.partition_patterns import attempt
    m=triangle_model()
    m.subject_to(m._variables[0] >= 1)
    r=attempt(m,10)
    assert r.status=='optimal' and r.objective==r.bound==11
    assert r.x['x0']==1


def test_cubic_part_cost_is_included_in_certificate():
    pool=PartitionPool(3,5)
    group(pool,3)
    pool.add_cubic_costs(0,[(7,-10)])
    complete,bound,winner,_=pool.prove([])
    assert complete and bound==-10*65536
    assert pool.winners(winner)==[(7,7,-10)]


def test_unfinished_proof_exports_only_a_bound():
    pool=PartitionPool(4,5)
    group(pool,4,objective=(0,[1,2,3,4],[[0]*4 for _ in range(4)]))
    complete,bound,winner,_=pool.prove([[7,-3,9,0]],0)
    assert not complete and not winner and bound<=10*65536


def test_duplicate_triangle_rows_preserve_recognition():
    n=5;edges=list(combinations(range(n),2));index={e:i for i,e in enumerate(edges)}
    rows=[]
    for a,b,c in combinations(range(n),3):
        triple=[index[a,b],index[a,c],index[b,c]]
        for positive in triple:rows.append({(v,):Q(1 if v==positive else -1) for v in triple})
    rows.extend([dict(p) for p in rows[:4]])
    assert len(pair_representation(len(edges),rows)[3])==len(rows)


def test_bound_transport_checks_alias_objective_and_preserves_offset():
    import discopt.modeling as dm
    from discopt.solvers.partition_patterns import attempt,BoundCertificate,transported_bound
    m=dm.Model();x=[m.binary('x'+str(i)) for i in range(3)]
    for i in range(3):m.subject_to(x[i]<=sum(x[j] for j in range(3) if j!=i))
    m.subject_to(x[1]==x[2]);m.minimize(7+2*x[1]+3*x[2])
    cert=attempt(m,20,search_limit=0)
    assert isinstance(cert,BoundCertificate) and cert.exact<=7
    clone=m.clone();clone.minimize(7+5*clone._variables[1])
    safe=transported_bound(clone,cert)
    assert safe<=7
    clone.minimize(7+4*clone._variables[1])
    with pytest.raises(Refusal,match='objective mapping'):transported_bound(clone,cert)


def test_rejected_gate_preserves_entry_frames_in_both_switch_modes():
    import json,os,subprocess,sys
    script=r'''
import json
from discopt.modeling import Model
from discopt.solver import solve_model
m=Model();x=m.continuous('x',lb=0,ub=3);m.minimize((x-2)**2)
def chain(fn):
    out=[]
    while True:
        out.append((fn.__code__.co_qualname,fn.__code__.co_nlocals,fn.__code__.co_stacksize))
        if not hasattr(fn,'__wrapped__'):return out
        fn=fn.__wrapped__
r=m.solve(time_limit=20,threads=1)
print(json.dumps({'frames':chain(solve_model),'status':r.status,'objective':r.objective,'nodes':r.node_count}))
'''
    records=[]
    for switch in ('0','1'):
        env={**os.environ,'DISCOPT_PARTITION_PATTERNS':switch,'DISCOPT_FEATURE_MARKERS':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','RAYON_NUM_THREADS':'1'}
        run=subprocess.run([sys.executable,'-c',script],env=env,capture_output=True,text=True,check=True,timeout=40)
        records.append(json.loads(run.stdout.splitlines()[-1]))
        if switch=='1':assert 'applicable=0 acted=0 seconds=' in run.stdout
    assert records[0]==records[1]
    assert all('partition' not in name for name,_,_ in records[1]['frames'])


def test_bound_reaches_inner_root_and_leaves_no_certificate_on_model(monkeypatch):
    import discopt.modeling as dm
    import discopt.solver as solver
    import discopt.solvers.partition_patterns as feature
    if not solver._PARTITION_PATTERNS:pytest.skip('requires the import-time feature switch')
    monkeypatch.setattr(feature,'_SEARCH_LIMIT',0)
    m=dm.Model();x=[m.binary('x'+str(i)) for i in range(3)]
    m.subject_to(sum(x)==1);m.minimize(x[0]+2*x[1]+3*x[2])
    r=m.solve(time_limit=20,threads=1,milp_backend='native',max_nodes=10)
    assert r.status=='optimal' and r.objective==1
    assert r.solver_stats['partitionpatterns/root_seeds']>=1
    assert '_partition_pattern_certificate' not in m.__dict__
    assert feature._ACTIVE_REQUEST.get() is None


def test_completed_failed_targets_survive_interruption_without_a_point():
    pool=PartitionPool(3,5)
    q=[[0,-20,-20],[-20,0,-20],[-20,-20,0]]
    group(pool,3,objective=(0,[10,10,10],q),rows=[(0,-2,[1,1,1],[[0]*3 for _ in range(3)],0,0)])
    complete,bound,winner,_=pool.prove([],12)
    assert not complete and 0<bound<=10*65536 and not winner
    assert pool.bound_from_target()


def test_maximizing_carrier_uses_a_virtual_sign_change():
    import discopt.modeling as dm
    from discopt.solvers.partition_patterns import attempt
    m=dm.Model();x=[m.binary('s'+str(i)) for i in range(3)];t=m.continuous('t',lb=-float('inf'),ub=float('inf'))
    for i in range(3):m.subject_to(x[i]<=sum(x[j] for j in range(3) if j!=i))
    m.subject_to(2*t<=1+x[0]);m.maximize(4*t+3*x[0]+7)
    r=attempt(m,10)
    assert r.status=='optimal' and r.objective==r.bound==14
    assert r.x['t']==1 and r.x['s0']==1


@pytest.mark.parametrize('name,optimum',[('sonet25v5',7025720),('sonet25v6',-30820)])
def test_original_complete_proofs(name,optimum):
    import os
    from pathlib import Path
    from discopt.modeling import from_nl
    from discopt.solvers.partition_patterns import attempt
    nlroot=os.environ.get('MINLPLIB_NL_DIR')
    if not nlroot or not (Path(nlroot)/(name+'.nl')).exists():
        pytest.skip('set MINLPLIB_NL_DIR for the original-model regression')
    result=attempt(from_nl(str(Path(nlroot)/(name+'.nl'))),60)
    assert result.status=='optimal' and result.objective==result.bound==optimum
    assert result.bound_valid and result.gap_certified


def test_main_alias_recursion_preserves_consumed_root_bound(monkeypatch):
    import discopt.modeling as dm
    import discopt.solver as solver
    import discopt.solvers.partition_patterns as feature
    if not solver._PARTITION_PATTERNS or not hasattr(solver,'_binary_aliases_requested'):
        pytest.skip('requires the feature and main binary-alias integration')
    monkeypatch.setattr(feature,'_SEARCH_LIMIT',0)
    # The explicit backend keyword disables aliases. Select the actual native
    # backend through its default resolver to exercise alias recursion and a real tree.
    monkeypatch.setattr(solver,'_lp_milp_backend',lambda:'native')
    monkeypatch.setenv('DISCOPT_INTEGER_QUADRATIC','0')
    monkeypatch.setenv('DISCOPT_BOOLEAN_EXACT','0')
    m=dm.Model();x=[m.binary('x'+str(i)) for i in range(3)]
    for i in range(3):m.subject_to(x[i]<=sum(x[j] for j in range(3) if j!=i))
    m.subject_to(x[1]==x[2]);m.minimize(7+2*x[1]+3*x[2])
    result=m.solve(time_limit=20,threads=1,max_nodes=10)
    assert result.status=='optimal' and result.objective==7 and result.bound<=7
    assert result.solver_stats['binary_aliases/activated']==1
    assert result.solver_stats['partitionpatterns/root_seeds']>=1
    assert feature._ACTIVE_REQUEST.get() is None
    assert '_partition_pattern_certificate' not in m.__dict__
