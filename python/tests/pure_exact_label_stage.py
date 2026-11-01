"""PURE PYTHON doubles only. These are not native proof qualification tests.

Loads the actual proposed Operation/dispatch modules and SolveResult class AST.
Never imports Discopt, NumPy, SciPy, a solver DSO, or invokes Model.solve.
"""
from __future__ import annotations

import ast
from dataclasses import InitVar, dataclass, field
import importlib.abc
import math
from pathlib import Path
import sys
import time
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]/'discopt'

class Scalar:
    def __init__(self, v, dtype=None):
        self.v = float(v)
        self.dtype = 'float64'
        self.shape = ()
    def __float__(self):
        return self.v

np = types.ModuleType('numpy')
np.ndarray = Scalar
np.float64 = 'float64'
np.dtype = lambda dtype: dtype
np.asarray = Scalar
np.isfinite = math.isfinite

class SourceRefusal(RuntimeError):
    pass

class ModelDouble:
    def __init__(self):
        self.version = 0
        self._last_solve_result = None
        self.rep = RepDouble(self)

class RepDouble:
    """Explicit test protocol, with no native mathematical authority."""
    n_vars = 3
    n_constraints = 1
    objective_sense = 'minimize'
    def __init__(self, model):
        self.model = model
        self.version = model.version
        self.expired = False
        self.ops = self.payload = self.publications = 0
        self.proof = ProofDouble(self)
        self.on_status = None
        self.on_publish = None
        self.decline = False
        self.strong = None
    def source_content(self): return b'explicit-pure-test-source'
    def source_objects(self): return []
    def remaining_time(self):
        if self.expired:
            raise RuntimeError('exact-affine:Budget:test-double expiry')
        if self.strong:
            raise RuntimeError('exact-affine:'+self.strong)
        return 1000.0
    def begin_exact(self, limit):
        if limit == 0:
            self.expired = True
        self.remaining_time()
    def reserve_exact_work(self, ops, payload):
        self.remaining_time()
        self.ops += ops
        self.payload += payload
    def source_matches(self, model):
        self.remaining_time()
        self.publications += 1
        if self.on_publish:
            self.on_publish()
        return model is self.model and model.version == self.version
    def exact_status(self):
        if self.on_status:
            self.on_status()
        return {'ops':self.ops,'payload':self.payload,'test_double_only':True}
    def var_names(self): return ['x0','x1','x2']
    def var_types(self): return ['binary']*3
    def var_lb(self,j): return [0.0]
    def var_ub(self,j): return [1.0]
    def objective_id(self): return 0
    def constraint_ids(self): return [1]
    def exact_affine(self, root): return None if root == 0 else (0.0,[(0,1.0)])
    def exact_diagonal(self): return None
    def exact_row_view(self,row): return (1.0,[(0,1.0),(1,1.0),(2,1.0)])
    def exact_label_root(self):
        self.remaining_time()
        return None if self.decline else self.proof
    def checked_value(self,*args):
        raise AssertionError('approximate objective route must not execute')

class ProofDouble:
    """Pretends to be the exact opaque type only inside this pure harness."""
    def __init__(self,rep):
        self.rep = rep
        self.value = -13.0
        self.point = [1.0,0.0,0.0]
        self.validations = 0
        self.on_validate = None
    def export(self,rep):
        rep.remaining_time()
        assert rep is self.rep
        return self.value, self.point.copy()
    def validate(self,rep,point,objective):
        rep.remaining_time()
        self.validations += 1
        if self.on_validate:
            self.on_validate()
        if rep is not self.rep or point != self.point or objective != self.value:
            raise RuntimeError('exact-affine:Source:test-double identity/scalar/point mismatch')
        return True

class NoSolverImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('discopt','scipy','numpy')):
            raise AssertionError('unprovided solver/array import: '+fullname)

sys.meta_path.insert(0, NoSolverImports())
sys.modules['numpy'] = np
for name in ['discopt','discopt.modeling']:
    module = types.ModuleType(name)
    module.__path__ = []
    sys.modules[name] = module
views = types.ModuleType('discopt._certified_views')
views.SourceRefusal = SourceRefusal
sys.modules[views.__name__] = views
rust = types.ModuleType('discopt._rust')
rust.PyLabelRootProof = ProofDouble
rust.model_to_repr = lambda model, unused, remaining: model.rep
sys.modules[rust.__name__] = rust

def load(name,path):
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(path.read_text(),str(path),'exec'),module.__dict__)
    return module

capture = load('discopt._source_capture',ROOT/'_source_capture.py')
source = ast.parse((ROOT/'modeling/core.py').read_text())
nodes = [node for node in source.body if (
    isinstance(node,ast.ClassDef) and node.name == 'SolveResult'
) or (
    isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in
        ('BOUND_SOURCES','_NON_GAP_CERTIFICATE_STATUSES') for t in node.targets)
)]
core = types.ModuleType('discopt.modeling.core')
sys.modules[core.__name__] = core
core.__dict__.update(dataclass=dataclass,field=field,InitVar=InitVar,np=np,math=math,
                     _time=time,_SENTINEL_THRESHOLD=1e29,
                     _is_local_status=lambda s:s.startswith('local_'))
tree = ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+nodes,type_ignores=[])
exec(compile(ast.fix_missing_locations(tree),str(ROOT/'modeling/core.py'),'exec'),core.__dict__)
Result = core.SolveResult
dispatch = load('discopt._certified_solve',ROOT/'_certified_solve.py')

def signature(model, time_limit=20, **kwargs):
    raise AssertionError('signature-only function must not execute')

def run_dispatch(model):
    return dispatch.solve_entry(signature,model,(),{})

class StageTests(unittest.TestCase):
    def assert_withdrawn(self,result,primal=False):
        for name in ('bound','bound_source','root_bound','root_gap','root_time','gap','termination'):
            self.assertIsNone(getattr(result,name),name)
        self.assertIs(result.bound_valid,False)
        self.assertIs(result.gap_certified,False)
        self.assertEqual(result.status,'feasible' if primal else 'error')
        if not primal:
            self.assertIsNone(result.x)
            self.assertIsNone(result.objective)
        self.assertFalse(result.solver_stats.get('global_bound_qualified',False))

    def candidate(self,op):
        op.prepare_exact_label()
        proof=op.repr.proof
        value,point=proof.export(op.repr)
        return Result._from_exact_label_root(op,proof,value,point,time.perf_counter())

    def test_bare_and_fake_proof_rejected(self):
        with self.assertRaises(ValueError):
            Result(status='optimal',bound_source='exact_label')
        m=ModelDouble()
        with capture.operation(m) as op:
            for token in [True,{},'exact_label',object()]:
                with self.subTest(token=type(token).__name__),self.assertRaises(ValueError):
                    Result(status='optimal',bound_source='exact_label',_model=m,_exact_label_proof=token)

    def test_foreign_proof_rejected(self):
        m=ModelDouble();foreign=ModelDouble().rep.proof
        with capture.operation(m) as op:
            op.prepare_exact_label()
            with self.assertRaisesRegex(RuntimeError,'identity'):
                Result._from_exact_label_root(op,foreign,-13.0,[1.0,0.0,0.0],time.perf_counter())

    def test_factory_complete_and_no_persisted_proof(self):
        m=ModelDouble()
        with capture.operation(m) as op:
            result=self.candidate(op)
            self.assertTrue(result._exact_label_tuple_complete())
            self.assertNotIn('_exact_label_proof',result.__dict__)
            self.assertIsNone(result.constraint_duals)
            self.assertIsNone(result.kkt)
            self.assertEqual((result.node_count,result.mip_count),(0,0))

    def test_factory_requires_prior_same_owner_public_reservation(self):
        m=ModelDouble()
        with capture.operation(m) as op:
            with self.assertRaises(ValueError):
                Result._from_exact_label_root(op,m.rep.proof,-13.0,[1.0,0.0,0.0],time.perf_counter())

    def test_set_bound_cannot_install_and_withdraws_existing_tuple(self):
        m=ModelDouble()
        with capture.operation(m) as op:
            result=self.candidate(op)
            with self.assertRaises(ValueError):
                result._set_bound(-13.0,valid=True,source='exact_label')
            self.assert_withdrawn(result)
        plain=Result(status='feasible',gap_certified=False)
        with self.assertRaises(ValueError):
            plain._set_bound(-13.0,valid=True,source='exact_label')

    def test_each_missing_tuple_member_only_withdraws(self):
        changes={'bound':None,'root_bound':None,'bound_valid':False,'gap_certified':False,
                 'gap':None,'root_gap':None,'root_time':None,'status':'feasible',
                 'termination':None,'objective':None,'x':None,'wall_time':float('nan')}
        for name,value in changes.items():
            with self.subTest(field=name):
                m=ModelDouble()
                with capture.operation(m) as op:
                    result=self.candidate(op)
                    setattr(result,name,value)
                    # Exercise the actual ordinary constructor normalizer again
                    # while the test-only proof still has its current owner.
                    result.__post_init__(m.rep.proof)
                    self.assert_withdrawn(result,primal=name not in ('objective','x'))

    def test_both_sentinel_signs_withdraw_without_restoration(self):
        for value in [1e29,-1e29]:
            m=ModelDouble();m.rep.proof.value=value
            with capture.operation(m) as op:
                result=self.candidate(op)
                self.assert_withdrawn(result,primal=True)

    def test_mutated_public_point_or_scalar_refuses(self):
        for kind in ['point','scalar']:
            m=ModelDouble()
            with capture.operation(m) as op:
                result=self.candidate(op)
                if kind == 'point': result.x['x0']=Scalar(0.0)
                else: result.objective=-12.0
                with self.assertRaisesRegex(RuntimeError,'mismatch'):
                    result._validate_exact_label(op,m.rep.proof)

    def test_ordinary_dispatch_preserves_native_scalar_and_no_numeric_helpers(self):
        m=ModelDouble()
        with patch.object(dispatch,'_numerical_search',side_effect=AssertionError('numeric search')),\
             patch.object(dispatch,'_flat_result',side_effect=AssertionError('flat approximate')):
            result=run_dispatch(m)
        self.assertEqual(result.objective,-13.0)
        self.assertEqual(result.objective,result.bound)
        self.assertEqual(result.root_bound,result.objective)
        self.assertEqual(result.gap,0.0)
        self.assertTrue(result.gap_certified)
        self.assertIs(m._last_solve_result,result)
        self.assertGreater(m.rep.payload,0)
        self.assertGreater(m.rep.proof.validations,2)
        self.assertLessEqual(result.root_time,result.wall_time)

    def test_nested_cache_is_pending_until_outer_exit(self):
        m=ModelDouble()
        with capture.operation(m) as op:
            result=run_dispatch(m)
            self.assertTrue(result.gap_certified)
            self.assertIsNone(m._last_solve_result)
            self.assertEqual(op._scope_depth,1)
            self.assertEqual(m.rep.publications,1)
        self.assertIs(m._last_solve_result,result)
        self.assertEqual(m.rep.publications,2)
        self.assertEqual(result.solver_stats['publication_capture_count'],2)

    def test_later_outer_mutation_withdraws_same_returned_object(self):
        m=ModelDouble()
        with self.assertRaises(SourceRefusal):
            with capture.operation(m):
                result=run_dispatch(m)
                m.version+=1
        self.assert_withdrawn(result)
        self.assertIsNone(m._last_solve_result)

    def test_outer_unrelated_exception_clears_same_label_snapshot(self):
        m=ModelDouble()
        with self.assertRaisesRegex(LookupError,'outer'):
            with capture.operation(m):
                result=run_dispatch(m)
                raise LookupError('outer')
        self.assert_withdrawn(result)
        self.assertIsNone(m._last_solve_result)

    def test_outer_failure_time_includes_later_cleanup(self):
        m=ModelDouble()
        with self.assertRaisesRegex(LookupError,'outer'):
            with capture.operation(m):
                result=run_dispatch(m)
                published_time=result.wall_time
                later=time.perf_counter()+5.0
                with patch.object(capture.time,'perf_counter',return_value=later):
                    capture.current_operation(m).latch_failure('late outer failure')
                    self.assertGreaterEqual(result.wall_time,published_time+5.0)
                raise LookupError('outer')
        # A second latch measures the real clock; capture the delayed cleanup
        # observation separately, without claiming scheduler/native timing.
        self.assert_withdrawn(result)
        self.assertIsNone(m._last_solve_result)

    def test_expiry_and_nested_shortest_deadline_withdraw(self):
        for nested in [False,True]:
            m=ModelDouble()
            with self.assertRaises(RuntimeError):
                with capture.operation(m):
                    result=run_dispatch(m)
                    if nested:
                        with capture.operation(m,0): pass
                    else: m.rep.expired=True
            self.assert_withdrawn(result)
            self.assertIsNone(m._last_solve_result)

    def test_mutation_during_late_stats_allocation_is_recaptured(self):
        m=ModelDouble()
        m.rep.on_status=lambda:setattr(m,'version',m.version+1)
        result=run_dispatch(m)
        self.assert_withdrawn(result)
        self.assertIsNone(m._last_solve_result)

    def test_strong_refusal_does_not_fall_back(self):
        for reason in ['Source','Arithmetic','Export','Budget']:
            with self.subTest(reason=reason):
                m=ModelDouble()
                original=m.rep.exact_label_root
                def refuse():
                    m.rep.strong=reason+':test-double'
                    return original()
                m.rep.exact_label_root=refuse
                with patch.object(dispatch,'_numerical_search',side_effect=AssertionError('fallback')):
                    result=run_dispatch(m)
                self.assert_withdrawn(result)
                self.assertIn('exact_source',result.solver_stats)
                self.assertIn(reason,result.solver_stats['source_refusal'])

    def test_strict_export_surface_rejects_coercions(self):
        for objective,point in [(True,[1.0,0.0,0.0]),(-13,[1.0,0.0,0.0]),
                                (float('nan'),[1.0,0.0,0.0]),(-13.0,(1.0,0.0,0.0)),
                                (-13.0,[True,0.0,0.0]),(-13.0,[1.0,0.0])]:
            m=ModelDouble()
            with capture.operation(m) as op:
                op.prepare_exact_label()
                with self.assertRaises(ValueError):
                    Result._from_exact_label_root(op,m.rep.proof,objective,point,time.perf_counter())

    def test_duck_proof_from_dispatch_cannot_certify(self):
        m=ModelDouble()
        m.rep.proof=types.SimpleNamespace(export=lambda rep:(-13.0,[1.0,0.0,0.0]),
                                         validate=lambda *args:True)
        result=run_dispatch(m)
        self.assert_withdrawn(result)
        self.assertIsNone(m._last_solve_result)

    def test_public_point_conversion_hook_is_never_called(self):
        m=ModelDouble()
        class Coercible:
            def __float__(self): raise AssertionError('foreign point conversion')
        with capture.operation(m) as op:
            result=self.candidate(op)
            result.x['x0']=Coercible()
            self.assertFalse(result._validate_exact_label(op,m.rep.proof))
            self.assert_withdrawn(result)

    def test_normalization_loss_survives_as_feasible_without_claim_restoration(self):
        m=ModelDouble();m.rep.proof.value=1e29
        result=run_dispatch(m)
        self.assert_withdrawn(result,primal=True)
        self.assertIs(m._last_solve_result,result)
        self.assertIsNone(result.solver_stats['certificate_scope'])
        self.assertTrue(result.solver_stats['source_point_checked'])

    def test_late_public_tuple_loss_and_public_point_mutation(self):
        for change in ['bound','point']:
            m=ModelDouble()
            try:
                with capture.operation(m):
                    result=run_dispatch(m)
                    if change == 'bound': result.root_bound=None
                    else: result.x['x0']=Scalar(0.0)
            except RuntimeError:
                self.assertEqual(change,'point')
            self.assert_withdrawn(result,primal=change=='bound')
            self.assertIs(m._last_solve_result,result if change=='bound' else None)

    def test_multiple_staged_results_all_withdraw_on_outer_failure(self):
        m=ModelDouble()
        with self.assertRaises(SourceRefusal):
            with capture.operation(m):
                first=run_dispatch(m)
                second=run_dispatch(m)
                self.assertIsNone(m._last_solve_result)
                m.version+=1
        self.assert_withdrawn(first)
        self.assert_withdrawn(second)
        self.assertIsNone(m._last_solve_result)

    def test_expiry_after_final_cache_assignment_clears_result_and_cache(self):
        m=ModelDouble()
        original=m.rep.remaining_time
        def expire_after_commit():
            if m._last_solve_result is not None: m.rep.expired=True
            return original()
        m.rep.remaining_time=expire_after_commit
        result=run_dispatch(m)
        self.assert_withdrawn(result)
        self.assertIsNone(m._last_solve_result)

    def test_owner_replacement_clears_pending_result(self):
        m=ModelDouble()
        with self.assertRaises(SourceRefusal):
            with capture.operation(m):
                result=run_dispatch(m)
                with capture.operation(ModelDouble()): pass
        self.assert_withdrawn(result)
        self.assertIsNone(m._last_solve_result)

    def test_callback_and_thread_guards_precede_label_attempt(self):
        for kwargs in [{'threads':2},{'node_callback':lambda:None}]:
            m=ModelDouble()
            with patch.object(m.rep,'exact_label_root',side_effect=AssertionError('early proof')):
                result=dispatch.solve_entry(signature,m,(),kwargs)
            self.assertFalse(result.gap_certified)
            self.assertEqual(result.status,'error')

    def test_no_label_scope_keeps_existing_recapture_behavior(self):
        m=ModelDouble()
        with capture.operation(m):
            with capture.operation(m): pass
            self.assertEqual(m.rep.publications,1)
        self.assertEqual(m.rep.publications,2)
        self.assertEqual(m.rep.payload,0)

    def test_structural_decline_continues_same_owner(self):
        m=ModelDouble();m.rep.decline=True
        def numerical(model,op,opts):
            self.assertIs(capture.current_operation(model),op)
            self.assertGreater(op.repr.payload,0)
            return Result(status='error',gap_certified=False,bound_valid=False)
        with patch.object(dispatch,'_numerical_search',side_effect=numerical) as search:
            result=run_dispatch(m)
        self.assertEqual(search.call_count,1)
        self.assertFalse(result.gap_certified)

    def test_existing_non_label_normalization_and_setter(self):
        result=Result(status='optimal',objective=2.0,bound=2.0,bound_source='exact_affine')
        self.assertTrue(result.bound_valid)
        self.assertTrue(result.gap_certified)
        result._set_bound(1.0,valid=True,source='lp_dual')
        self.assertEqual(result.bound_source,'lp_dual')
        self.assertEqual(result.bound,1.0)
        sentinel=Result(status='optimal',objective=2.0,bound=1e30)
        self.assertIsNone(sentinel.bound)
        self.assertFalse(sentinel.bound_valid)

if __name__ == '__main__':
    unittest.main(verbosity=2)
