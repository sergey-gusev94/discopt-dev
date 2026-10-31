"""Regressions at the public source/view, callback and consequence boundaries."""

import copy
import pickle

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._source_capture import operation


def test_direct_native_output_refuses_expiry_during_numpy_initialization(monkeypatch):
    import importlib
    from types import ModuleType

    from discopt._rust import parse_nl_string

    # Fresh raw native ingestion avoids initializing NumPy's Rust C API before
    # the output stage. This test must run in a fresh process to exercise it.
    source = "\n".join(
        [
            "g3 1 1 0",
            " 2 1 1 0 0",
            " 0 0",
            " 0 0 0",
            " 0 0 0",
            " 0 0 0 1",
            " 0 0",
            " 2 2",
            " 0 0",
            " 0 0 0 0 0",
            "O0 0",
            "n0",
            "C0",
            "n0",
            "r",
            "1 10",
            "b",
            "0 0 100",
            "0 0 100",
            "k1",
            "1",
            "J0 2",
            "0 1",
            "1 1",
            "G0 2",
            "0 2",
            "1 3",
            "",
        ]
    )
    rep = parse_nl_string(source)
    rep.begin_exact(60.0)
    module = importlib.import_module("numpy._core.multiarray")
    original_class = module.__class__
    fired = False

    class ExpireDuringOutput(original_class):
        def __getattribute__(self, name):
            nonlocal fired
            value = ModuleType.__getattribute__(self, name)
            if name == "_ARRAY_API" and not fired:
                fired = True
                try:
                    rep.begin_exact(0.0)
                except RuntimeError:
                    pass
            return value

    monkeypatch.setattr(module, "__class__", ExpireDuringOutput)
    refusal = None
    try:
        rep.fbbt(0, 0.0)
    except RuntimeError as exc:
        refusal = str(exc)
    if not fired:
        pytest.skip("NumPy C API was initialized before this test; fresh-process control required")
    assert refusal is not None and "Budget" in refusal
    with pytest.raises(RuntimeError, match="Budget"):
        rep.begin_exact(60.0)
    monkeypatch.setattr(module, "__class__", original_class)
    unchanged = parse_nl_string(source)
    unchanged.begin_exact(60.0)
    lower, upper = unchanged.fbbt(0, 0.0)
    assert lower.tolist() == [0.0, 0.0] and upper.tolist() == [100.0, 100.0]


def cancellation_model(equality=True):
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=10)
    y = model.continuous("y", lb=0, ub=10)
    shared = float(2**53) * x
    row = (((shared + x) - shared) - x) + x + y
    model.subject_to(row == 3 if equality else row >= 3)
    model.minimize(x + 2 * y + 7)
    return model


def test_row_only_verdict_requires_finite_source_width_even_without_rows():
    from discopt.validation.feasibility import check_constraints

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x)
    assert check_constraints(model, np.asarray([0.5])).ok
    for point in ([], [0.0, 1.0], [np.nan], [np.inf]):
        assert not check_constraints(model, np.asarray(point)).ok


def test_nested_row_verdict_rechecks_source_and_latches_caught_refusal():
    from discopt._certified_views import SourceRefusal
    from discopt.modeling.core import Constraint
    from discopt.validation.feasibility import check_constraints

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x)
    row = Constraint(x, "<=", 1.0)
    model._constraints.append(row)
    with operation(model):
        assert check_constraints(model, np.asarray([0.5])).ok
    with pytest.raises(SourceRefusal):
        with operation(model):
            row.rhs = 0.0
            verdict = check_constraints(model, np.asarray([0.5]))
            assert not verdict.ok and "source changed" in verdict.reason


def test_nested_row_free_verdict_keeps_native_expiry():
    from discopt.validation.feasibility import check_constraints

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x)
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model) as op:
            try:
                op.repr.begin_exact(0.0)
            except RuntimeError:
                pass
            assert not check_constraints(model, np.asarray([0.5])).ok


def test_every_nested_successful_view_boundary_validates_publication():
    from discopt._certified_views import SourceRefusal

    model = cancellation_model()
    with pytest.raises(SourceRefusal):
        with operation(model):
            with operation(model):
                model._variables[0].ub = 9.0


def test_solve_result_assembly_remains_inside_operation(monkeypatch):
    """One owning API call with a result stub; no numerical backend or Model.solve."""
    import sys

    import discopt._certified_solve as solve
    from discopt._source_capture import current_operation
    from discopt.modeling.core import SolveResult

    model = dm.Model()
    x = model.continuous("x", lb=1, ub=1)
    model.minimize(x)
    deliveries = []

    def numerical_result(model, op):
        deliveries.append(op)
        return SolveResult(
            status="optimal",
            objective=1.0,
            bound=1.0,
            x={"x": np.asarray(1.0)},
            bound_valid=True,
            gap_certified=True,
        )

    def signature(model, time_limit=60.0):
        pass

    mutated = []

    def change_during_assembly(frame, event, arg):
        if (
            event == "c_return"
            and getattr(arg, "__name__", None) == "var_lb"
            and frame.f_code.co_name == "solve_entry"
            and frame.f_locals.get("result") is not None
            and not mutated
        ):
            mutated.append(current_operation(model) is not None)
            x.lb = 0.0

    monkeypatch.setattr(solve, "_solve_affine_lp", numerical_result)
    sys.setprofile(change_during_assembly)
    try:
        result = solve.solve_entry(signature, model, (), {})
    finally:
        sys.setprofile(None)
    assert len(deliveries) == 1 and mutated == [True]
    assert result.status == "error" and result.x is None and result.objective is None
    assert result.bound is None and not result.bound_valid and not result.gap_certified
    assert model._last_solve_result is None


def test_native_numpy_initialization_precedes_source_snapshot(monkeypatch):
    """Select in a fresh process to exercise the one-time NumPy C-API import."""
    import importlib
    from types import ModuleType

    from discopt._rust import model_to_repr

    model = dm.Model()
    x = model.continuous("x", lb=1, ub=1)
    model.minimize(x)
    module = importlib.import_module("numpy._core.multiarray")
    original_class = module.__class__
    fired = False

    class ChangeDuringInitialization(original_class):
        def __getattribute__(self, name):
            nonlocal fired
            value = ModuleType.__getattribute__(self, name)
            if name == "_ARRAY_API" and not fired:
                fired = True
                x.lb = 0.0
            return value

    monkeypatch.setattr(module, "__class__", ChangeDuringInitialization)
    rep = model_to_repr(model)
    if not fired:
        pytest.skip("NumPy C API initialized earlier; select this test in a fresh process")
    assert rep.var_lb(0) == [0.0] and float(x.lb) == 0.0
    assert rep.source_matches(model)


def test_scalar_buffer_accepts_an_in_bounds_offset_in_immutable_bytes():
    from discopt.modeling.core import Constant

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    coefficient = Constant(2.0)
    coefficient._value = np.frombuffer(np.asarray([7.0, 2.0]).tobytes(), dtype=np.float64)[
        1:
    ].reshape(())
    model.minimize(coefficient * x)
    with operation(model) as op:
        assert op.repr.exact_affine(op.repr.objective_id()) == (0.0, [(0, 2.0)])


def test_unified_differentiable_owner_refuses_before_classification(monkeypatch):
    import importlib

    from discopt._certified_views import SourceRefusal

    module = importlib.import_module("discopt._relax.differentiable_solve")

    def unexpected(*args, **kwargs):
        pytest.fail("a suspended owner classified or delivered a solve")

    monkeypatch.setattr(module, "classify_problem", unexpected, raising=False)
    monkeypatch.setattr(module, "_lp_forward", unexpected)
    model = cancellation_model()
    for method in ("auto", "lp"):
        with pytest.raises(SourceRefusal):
            module.differentiable_solve(model, method=method)
    with pytest.raises(SourceRefusal):
        module._solve_objective(model, module.ProblemClass.LP)
    with pytest.raises(SourceRefusal):
        with operation(model):
            with pytest.raises(SourceRefusal):
                module.differentiable_solve(model)


def test_model_gradient_family_refuses_before_live_compilation(monkeypatch):
    import importlib
    import sys
    from types import ModuleType

    from discopt._certified_views import SourceRefusal

    # Isolate the optional import dependency. No JAX numerical behavior is
    # exercised: each owner must refuse before compilation or a solve.
    name = "discopt._relax.differentiable"
    original_module = sys.modules.get(name)
    if original_module is None:
        import discopt._optional_jax as optional

        fake = ModuleType("jax")
        fake.numpy = np
        monkeypatch.setitem(sys.modules, "jax", fake)
        monkeypatch.setitem(sys.modules, "jax.numpy", np)
        monkeypatch.setattr(optional, "_available", True)
    module = importlib.import_module(name)

    def unexpected(*args, **kwargs):
        pytest.fail("a suspended gradient owner reached live compilation")

    monkeypatch.setattr(module, "_compile_parametric_objective", unexpected)
    monkeypatch.setattr(module, "_dispatch_nlp_solve", unexpected)
    model = cancellation_model()
    calls = (
        lambda: module.differentiable_solve(model),
        lambda: module.differentiable_solve_l3(model),
        lambda: module._make_jax_differentiable_solve(model),
        lambda: module._compute_sensitivity_at_solution(model, {}),
        lambda: module._differentiable_solve_integer(
            model, nlp_solver="pounce", solver_options=None
        ),
        lambda: module._perturbation_gradient(model, np.asarray([]), None),
        lambda: module.implicit_differentiate(model, None, None, None, [], []),
    )
    try:
        for call in calls:
            with pytest.raises(SourceRefusal):
                call()
    finally:
        if original_module is None:
            sys.modules.pop(name, None)


def test_equality_views_both_tapes_and_original_point():
    import pounce
    from discopt._arena_tape import try_build_arena_tape
    from discopt._nl_expr_compiler import compile_to_nl_expr
    from discopt.validation.feasibility import verify_point

    model = cancellation_model()
    point = np.asarray([3.0, 0.0])
    with operation(model) as op:
        view = op.repr.exact_affine(op.repr.constraint_ids()[0])
        assert dict(view[1]) == {0: 1.0, 1: 1.0}
        arena = try_build_arena_tape(model, pounce.NlExpr)[1][0]
        python = compile_to_nl_expr(model._constraints[0].body, model)
        for row in (arena, python):
            # subject_to stores row-rhs, so the admitted row is x+y-3.
            assert row.eval(point.tolist()) == 0.0
            assert np.array_equal(row.gradient(point.tolist()), [1.0, 1.0])
        assert verify_point(model, point, with_objective=True).objective == 10.0
        assert not verify_point(model, np.asarray([2.0, 0.0])).ok


def test_replacement_mutation_repeat_copy_and_pickle():
    from discopt.modeling.core import Constant

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=10)
    c = Constant(1.0)
    model.minimize(c * x)
    with operation(model) as op:
        assert op.repr.exact_affine(op.repr.objective_id())[1] == [(0, 1.0)]
    with pytest.raises(ValueError):
        c.value[...] = 2.0
    with pytest.raises(ValueError):
        c.value.flags.writeable = True
    c.value = 2.0
    with operation(model) as op:
        assert op.repr.exact_affine(op.repr.objective_id())[1] == [(0, 2.0)]
    for other in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        with operation(other) as op:
            assert op.repr.exact_affine(op.repr.objective_id())[1] == [(0, 2.0)]


def test_detached_callback_and_changed_publication():
    from discopt._certified_views import SourceRefusal
    from discopt._point_eval import compile_point_fn
    from discopt.modeling.core import Constant

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=10)
    c = Constant(1.0)
    model.minimize(c * x)
    fn = compile_point_fn(model._objective.expression, model)
    c.value = 2.0
    assert float(fn(np.asarray([3.0]))) == 3.0
    with pytest.raises(SourceRefusal):
        with operation(model) as op:
            c.value = 4.0
            op.publish()


def test_source_row_contradiction_through_adapter():
    from discopt.modeling.core import Constant, Constraint

    for with_variable in (False, True):
        model = dm.Model()
        if with_variable:
            model.continuous("unrelated", lb=0, ub=1)
        model.minimize(Constant(0.0))
        model._constraints.append(Constraint(Constant(0.0), ">=", float(2**-100)))
        with operation(model) as op:
            _, stats = op.repr.presolve(passes=["implied_bounds"])
            assert stats["source_row_contradiction"] == 0
            assert not op.repr.exact_row(0, [0.0] * op.repr.n_vars)


def test_shared_deadline_and_private_domains():
    model = cancellation_model()
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model) as op:
            before = op.repr.exact_status()
            first = op.repr.in_tree_presolve([3.0, 0.0], [3.0, 0.0])
            second = op.repr.in_tree_presolve([0.0, 0.0], [10.0, 10.0])
            assert not first["infeasible"] and not second["infeasible"]
            assert op.repr.var_lb(0) == [0.0]
            after = op.repr.exact_status()
            assert after != before
            op.repr.begin_exact(0.0)
            with pytest.raises(RuntimeError, match="Budget"):
                op.repr.exact_affine(op.repr.objective_id())
            with pytest.raises(RuntimeError, match="Budget"):
                op.repr.canonical_repr()


def test_stronger_refusal_cannot_select_old_extractor():
    from discopt._relax.problem_classifier import extract_lp_data
    from discopt.modeling.core import Constant

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(Constant(1.0) / Constant(3.0) * x)
    with pytest.raises(RuntimeError, match="Export"):
        extract_lp_data(model)


def test_python_refusal_latches_and_native_fallback_keeps_deadline():
    from discopt._certified_views import SourceRefusal, suspend
    from discopt._rust import model_to_repr

    model = cancellation_model()
    with pytest.raises(SourceRefusal):
        with operation(model) as op:
            try:
                suspend("unqualified affine consumer")
            except SourceRefusal:
                pass
            op.publish()
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model) as op:
            op.repr.begin_exact(0.0)
            model_to_repr(model, None, 60.0)


def test_native_capture_does_not_invoke_source_attribute_callbacks(monkeypatch):
    from discopt._rust import model_to_repr
    from discopt.modeling.core import Variable

    model = cancellation_model()
    original = Variable.__getattribute__
    reads = []

    def getter(self, name):
        reads.append(name)
        return original(self, name)

    with monkeypatch.context() as patch:
        patch.setattr(Variable, "__getattribute__", getter)
        rep = model_to_repr(model)
    assert reads == []
    assert rep.exact_row(0, [3.0, 0.0])


def test_unsafe_buffer_and_foreign_column_refuse_capture():
    from discopt._rust import model_to_repr
    from discopt.modeling.core import Constant

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    c = Constant(1.0)
    model.minimize(c * x)
    c._value = np.asarray(1.0)  # bypass the supported immutable setter
    with pytest.raises(RuntimeError, match="Source"):
        model_to_repr(model)
    foreign = dm.Model()
    y = foreign.continuous("y", lb=0, ub=1)
    model.minimize(y)
    with pytest.raises(RuntimeError, match="Source"):
        model_to_repr(model)


def test_early_publication_does_not_skip_exit_validation():
    from discopt._certified_views import SourceRefusal
    from discopt.modeling.core import Constant

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    c = Constant(1.0)
    model.minimize(c * x)
    with pytest.raises(SourceRefusal):
        with operation(model) as op:
            op.publish()
            c.value = 2.0


def test_private_representation_cannot_publish_as_original_domain():
    model = cancellation_model()
    with pytest.raises(RuntimeError):
        with operation(model) as op:
            op.repr.tighten_var_bounds(0, [0.0], [1.0])
            op.publish()
    with operation(model) as op:
        assert op.repr.var_ub(0) == [10.0]
        assert op.repr.exact_row(0, [3.0, 0.0])


def test_full_evaluators_keep_detached_rows_bounds_and_derivatives():
    from discopt._affine_evaluator import AffineEvaluator
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    model = cancellation_model()
    tape = TapeNLPEvaluator(model)
    affine = AffineEvaluator.try_build(model)
    model._variables[0].ub = 1.0
    model._constraints[0].rhs = 2.0
    for evaluator in (tape, affine):
        assert evaluator.variable_bounds[1].tolist() == [10.0, 10.0]
        assert evaluator.evaluate_objective(np.asarray([3.0, 0.0])) == 10.0
        assert evaluator.evaluate_constraints(np.asarray([3.0, 0.0])).tolist() == [0.0]
        assert evaluator.constraint_row_map()[0][2].rhs == 0.0
        assert np.array_equal(evaluator.evaluate_jacobian(np.asarray([3.0, 0.0])), [[1.0, 1.0]])


def test_direct_compatibility_and_raw_root_refusals_survive_retry():
    model = cancellation_model()
    with pytest.raises(RuntimeError):
        with operation(model) as op:
            with pytest.raises(RuntimeError, match="Budget"):
                op.repr.objective_quadratic_form(max_terms=0)
            with pytest.raises(RuntimeError, match="Budget"):
                op.repr.exact_affine(op.repr.objective_id())
    with pytest.raises(RuntimeError):
        with operation(model) as op:
            canonical = op.canonical
            with pytest.raises(RuntimeError, match="Source"):
                canonical.exact_affine(canonical.objective_id())
            with pytest.raises(RuntimeError, match="Source"):
                op.repr.exact_affine(op.repr.objective_id())


def test_exact_tightening_is_private_and_carries_row_attribution():
    from discopt.tightening import fbbt_box

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=10)
    model.subject_to(x <= 3.0)
    model.minimize(x)
    result = fbbt_box(model)
    assert result.ub.tolist() == [3.0]
    assert result.input_ub == (10.0,) and result.source_sha256
    assert float(x.ub) == 10.0


def test_canonical_zero_row_keeps_slot_and_zero_affine_hessian():
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    model = cancellation_model()
    x = model._variables[0]
    shared = float(2**53) * x
    model.subject_to(((shared + x) - shared) - x == 0.0, name="identity")
    evaluator = TapeNLPEvaluator(model)
    point = np.asarray([3.0, 0.0])
    assert evaluator.n_constraints == 2
    assert evaluator.constraint_row_map()[1][2].source_row == 1
    assert np.array_equal(evaluator.evaluate_jacobian(point), [[1.0, 1.0], [0.0, 0.0]])
    assert np.array_equal(evaluator.evaluate_hessian(point), np.zeros((2, 2)))


def test_original_empty_domain_is_not_an_unrelated_source_row():
    from discopt._relax.presolve_pipeline import run_root_presolve

    model = dm.Model()
    model.continuous("x", lb=1.0, ub=0.0)
    model.minimize(0.0)
    with operation(model) as op:
        _, stats = run_root_presolve(op.repr)
        assert stats["domain_contradiction"]
        assert stats["source_row_contradiction"] is None


def test_semantic_guard_and_ambiguous_default_box_refuse_before_consequences():
    from discopt._rust import model_to_repr

    model = cancellation_model()
    model._ro_sign_preconditions = [object()]
    with pytest.raises(RuntimeError, match="Source"):
        model_to_repr(model)
    model = dm.Model()
    model.continuous("x", lb=-1e20, ub=-2e20)
    model.minimize(0.0)
    with pytest.raises(RuntimeError, match="SourceRefusal"):
        model_to_repr(model)


def test_type_and_objective_sense_use_enum_member_identity():
    from discopt._rust import model_to_repr
    from discopt.modeling.core import ObjectiveSense, VarType

    model = dm.Model()
    x = model.binary("x")
    model.minimize(x)
    old_type = VarType.BINARY._value_
    old_sense = ObjectiveSense.MINIMIZE._value_
    try:
        VarType.BINARY._value_ = "continuous"
        ObjectiveSense.MINIMIZE._value_ = "maximize"
        rep = model_to_repr(model)
        assert rep.var_types() == ["binary"]
        assert rep.objective_sense == "minimize"
    finally:
        VarType.BINARY._value_ = old_type
        ObjectiveSense.MINIMIZE._value_ = old_sense


def test_immutable_non_native_and_unaligned_buffers_refuse_before_reading():
    from discopt._rust import model_to_repr
    from discopt.modeling.core import Constant

    model = dm.Model()
    c = Constant(1.0)
    model.minimize(c)
    c._value = np.frombuffer(np.asarray(1.0, dtype=">f8").tobytes(), dtype=">f8").reshape(())
    with pytest.raises(RuntimeError, match="Source"):
        model_to_repr(model)
    c._value = np.frombuffer(b"x" + np.asarray(1.0).tobytes(), dtype=np.float64, offset=1).reshape(
        ()
    )
    with pytest.raises(RuntimeError, match="Source"):
        model_to_repr(model)


def test_model_copy_drops_cached_certificate_reference():
    from discopt.modeling.core import SolveResult

    model = cancellation_model()
    result = SolveResult(
        status="feasible",
        x={"x": np.asarray(3.0), "y": np.asarray(0.0)},
        objective=10.0,
        gap_certified=False,
    )
    result._model = model
    model._last_solve_result = result
    for other in (copy.copy(model), copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert getattr(other, "_last_solve_result", None) is None


def test_arena_off_uses_canonical_python_tape(monkeypatch):
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    monkeypatch.setenv("DISCOPT_ARENA_TAPE", "0")
    evaluator = TapeNLPEvaluator(cancellation_model())
    point = np.asarray([3.0, 0.0])
    assert evaluator.evaluate_constraints(point).tolist() == [0.0]
    assert np.array_equal(evaluator.evaluate_jacobian(point), [[1.0, 1.0]])


def test_source_name_limit_counts_utf8_bytes_before_owned_copies():
    from discopt._rust import model_to_repr

    model = cancellation_model()
    model._variables[0].name = "é" * 256
    with pytest.raises(RuntimeError, match="Budget"):
        model_to_repr(model)


def test_binary_membership_follows_type_with_wider_stored_bounds():
    from discopt.modeling.core import VarType
    from discopt.validation.feasibility import verify_point

    model = dm.Model()
    x = model.continuous("x", lb=0.0, ub=4.0)
    x.var_type = VarType.BINARY
    model.minimize(-x)
    assert not verify_point(model, np.asarray([2.0])).ok
    assert verify_point(model, np.asarray([1.0])).ok
    assert float(x.lb) == 0.0 and float(x.ub) == 4.0


def test_public_verifier_rejects_undefined_nonlinear_objectives():
    from discopt.validation.feasibility import verify_point

    model = dm.Model()
    x = model.continuous("x", lb=-1.0, ub=1.0)
    model.minimize(1.0 / x)
    bad = verify_point(model, np.asarray([0.0]), with_objective=True)
    assert not bad.ok and bad.objective is None
    assert verify_point(model, np.asarray([1.0]), with_objective=True).objective == 1.0
    model.minimize(dm.log(x))
    assert not verify_point(model, np.asarray([-1.0]), with_objective=True).ok
    assert verify_point(model, np.asarray([1.0]), with_objective=True).objective == 0.0


def test_checked_objective_rejects_masked_undefined_children():
    from discopt.modeling.core import BinaryOp, Constant, FunctionCall
    from discopt.validation.feasibility import verify_point

    model = dm.Model()
    x = model.continuous("x", lb=-1.0, ub=1.0)
    expressions = [
        (dm.sign(dm.log(x)), -1.0),
        (dm.maximum(dm.sqrt(x), 0.0), -1.0),
    ]
    for expression, invalid in expressions:
        model.minimize(expression)
        result = verify_point(model, np.asarray([invalid]), with_objective=True)
        assert not result.ok and result.objective is None
        assert verify_point(model, np.asarray([1.0]), with_objective=True).ok
    model.minimize(BinaryOp("**", BinaryOp("/", Constant(1.0), x), Constant(0.0)))
    assert not verify_point(model, np.asarray([0.0]), with_objective=True).ok
    # A nonaffine base has no qualified nonzero proof for exponent zero.
    assert not verify_point(model, np.asarray([1.0]), with_objective=True).ok
    model.minimize(BinaryOp("**", x, Constant(0.0)))
    assert not verify_point(model, np.asarray([0.0]), with_objective=True).ok
    assert verify_point(model, np.asarray([1.0]), with_objective=True).objective == 1.0
    # All original arguments matter, including a non-leading maximum operand.
    model.minimize(FunctionCall("max", x, Constant(1.0), Constant(2.0)))
    assert verify_point(model, np.asarray([0.0]), with_objective=True).objective == 2.0


def test_checked_objective_uses_exact_affine_partial_function_argument():
    from discopt.validation.feasibility import verify_point

    model = dm.Model()
    x = model.continuous("x", lb=-1.0, ub=1.0)
    y = model.continuous("y", lb=1.0, ub=1.0)
    model.minimize(dm.sqrt(x + y - 1.0))
    bad = verify_point(model, np.asarray([-float(2**-54), 1.0]), with_objective=True)
    assert not bad.ok and bad.objective is None
    good = verify_point(model, np.asarray([float(2**-54), 1.0]), with_objective=True)
    assert good.ok and good.objective == float(2**-27)
    assert verify_point(model, np.asarray([0.0, 1.0]), with_objective=True).objective == 0.0


def test_sparse_affine_owner_and_restriction_cache_cannot_round_or_fallback():
    from discopt._certified_views import SourceRefusal
    from discopt._relax.function_domains import affine_domain_rows
    from discopt._relax.problem_classifier import _extract_linear_coefficients_sparse

    model = dm.Model()
    x = model.continuous("x", lb=-10.0, ub=10.0)
    y = model.continuous("y", lb=-10.0, ub=10.0)
    z = model.continuous("z", lb=-10.0, ub=10.0)
    large = float(2**53) * x
    arg = (large + x) - large + y + z
    model.minimize(dm.log(arg))
    terms, constant = _extract_linear_coefficients_sparse(arg, model, 3)
    assert terms == {0: 1.0, 1: 1.0, 2: 1.0} and constant == 0.0
    model._function_domain_rows = ((id(model._objective), 0), [({1: 1.0}, 0.0, 0.0)])
    with pytest.raises(SourceRefusal):
        with operation(model) as op:
            with pytest.raises(SourceRefusal):
                affine_domain_rows(model)
            op.publish()


def test_quadratic_and_perspective_owners_refuse_before_old_collectors():
    from discopt._certified_views import SourceRefusal
    from discopt._relax.perspective import find_candidates
    from discopt._relax.problem_classifier import (
        _extract_quadratic_terms,
        _tape_quadratic_coefficients,
    )

    model = cancellation_model()
    for call in (
        lambda: _extract_quadratic_terms(model._objective.expression, model, 2),
        lambda: _tape_quadratic_coefficients(None, 2, None),
        lambda: find_candidates(model),
    ):
        with pytest.raises(SourceRefusal):
            with operation(model) as op:
                with pytest.raises(SourceRefusal):
                    call()
                op.publish()


def test_dual_metadata_uses_detached_named_unnamed_and_zero_row_slots():
    from discopt._affine_evaluator import AffineEvaluator
    from discopt._dual_recovery import row_metadata
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    model = cancellation_model()
    x = model._variables[0]
    model.subject_to(x <= 4.0, name="cap")
    model.subject_to(x - x == 0.0)
    for evaluator in (AffineEvaluator.try_build(model), TapeNLPEvaluator(model)):
        senses, sides, labels = row_metadata(evaluator)
        assert senses.tolist() == ["==", "<=", "=="]
        assert sides.tolist() == [0.0, 0.0, 0.0]
        assert labels == ["row[0]", "cap", "row[2]"]


def _native_linear_source(rhs="10"):
    return (
        "\n".join(
            [
                "g3 1 1 0",
                "2 1 1 0 0",
                "0 0",
                "0 0 0",
                "0 0 0",
                "0 0 0 1",
                "0 0",
                "2 2",
                "0 0",
                "0 0 0 0 0",
                "O0 0",
                "n0",
                "C0",
                "n0",
                "r",
                f"1 {rhs}",
                "b",
                "0 0 100",
                "0 0 100",
                "k1",
                "1",
                "J0 2",
                "0 1",
                "1 1",
                "G0 2",
                "0 2",
                "1 3",
            ]
        )
        + "\n"
    )


def test_direct_initial_deadline_precedes_native_admission_and_stays_refused():
    from discopt._rust import parse_nl_string

    # Valid stored linear NL with an RHS outside bounded rational admission.
    text = _native_linear_source("1e200")
    expired = parse_nl_string(text)
    with pytest.raises(RuntimeError, match="Budget"):
        expired.begin_exact(0.0)
    with pytest.raises(RuntimeError, match="Budget"):
        expired.begin_exact(10.0)
    fresh = parse_nl_string(text)
    with pytest.raises(RuntimeError, match="Arithmetic"):
        fresh.begin_exact()


def test_direct_conversion_refusal_latches_before_layout_fallback():
    from discopt._certified_views import SourceRefusal
    from discopt._rust import PyModelBuilder, model_to_repr

    model = cancellation_model()
    with pytest.raises(SourceRefusal):
        with operation(model) as op:
            with pytest.raises(RuntimeError, match="Source"):
                model_to_repr(model, PyModelBuilder())
            op.publish()


def test_direct_decomposition_and_global_entries_suspend_before_backend():
    from discopt._certified_views import SourceRefusal
    from discopt._relax.convexity.signomial_global import solve_signomial_global
    from discopt._relax.lp_spatial_bb import solve_lp_spatial_bb
    from discopt._relax.spatial_producer import solve_with_native_kernel
    from discopt.decomposition import solve_benders, solve_gbd, solve_lagrangian
    from discopt.gp import solve_gp, solve_gp_minlp
    from discopt.solvers.amp import solve_amp

    model = cancellation_model()
    for fn, extra in (
        (solve_benders, {}),
        (solve_gbd, {}),
        (solve_lagrangian, {}),
        (solve_signomial_global, {}),
        (solve_lp_spatial_bb, {}),
        (solve_with_native_kernel, {"bounds": None}),
        (solve_gp, {}),
        (solve_gp_minlp, {}),
        (solve_amp, {}),
    ):
        with pytest.raises(SourceRefusal):
            fn(model, **extra)


def test_gdp_class_and_stochastic_solve_entries_refuse_before_source_access():
    from discopt._certified_views import SourceRefusal
    from discopt.gdp.algorithms.base import GDPAlgorithm
    from discopt.gdp.algorithms.ldsda import LDSDA
    from discopt.gdp.algorithms.loa import LOA
    from discopt.stochastic.lshaped import solve_lshaped

    for cls in (GDPAlgorithm, LOA, LDSDA):
        with pytest.raises(SourceRefusal):
            cls.run(object.__new__(cls))
    with pytest.raises(SourceRefusal):
        solve_lshaped(
            cancellation_model(), first_stage_vars=None, scenarios=None, recourse_builder=None
        )


def test_pass_input_is_bounded_before_conversion_and_suspended_data_is_not_read():

    class NeverRead:
        def __iter__(self):
            raise AssertionError("suspended reduced-cost input was copied")

    model = cancellation_model()
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model) as op:
            with pytest.raises(RuntimeError, match="Budget"):
                op.repr.presolve(passes=["simplify"] * 1_000_000, max_iterations=0)
            assert op.repr.exact_status()["refusal"] == "Budget"
    with pytest.raises(RuntimeError, match="Source"):
        with operation(model) as op:
            with pytest.raises(RuntimeError, match="Source"):
                op.repr.presolve(
                    passes=["reduced_cost_fixing"],
                    reduced_cost_info={"reduced_costs": NeverRead()},
                )
            op.publish()
    with operation(model) as op:
        _, stats = op.repr.presolve(passes=("simplify",), max_iterations=0)
        assert stats["iterations"] == 0


def test_structural_tape_exports_spend_one_budget_and_refuse_atomically():
    model = cancellation_model()
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model) as op:
            canonical = op.canonical
            before = op.repr.exact_status()
            first = canonical.tape_program()
            assert len(first) == 6
            after = op.repr.exact_status()
            assert after["ops"] > before["ops"] and after["payload"] > before["payload"]
            with pytest.raises(RuntimeError, match="Budget"):
                for _ in range(100_000):
                    canonical.tape_program()
            with pytest.raises(RuntimeError, match="Budget"):
                op.repr.exact_row_view(0)
    with pytest.raises(RuntimeError, match="Source"):
        with operation(model) as op:
            with pytest.raises(RuntimeError, match="Source"):
                op.canonical.tape_program_expanded()
            op.publish()


def test_pwl_and_recentring_result_owners_refuse_stale_bound_transfer():
    from discopt._certified_views import SourceRefusal
    from discopt.modeling._recentre import solve_recentred

    model = dm.Model()
    x = model.continuous("x", lb=1.0, ub=1.0)
    model.minimize(x)
    transformed = dm.nonlinear_to_pwl(model)
    with pytest.raises(SourceRefusal):
        transformed.solve(polish=False)
    x.lb = 0.0
    with pytest.raises(SourceRefusal):
        transformed.solve(polish=False)
    with pytest.raises(SourceRefusal):
        with operation(model) as op:
            with pytest.raises(SourceRefusal):
                transformed.solve(polish=False)
            op.publish()
    with pytest.raises(SourceRefusal):
        solve_recentred(model, None, {})


def test_root_wrapper_preserves_private_input_domain_statistics():
    from discopt._relax.presolve_pipeline import run_root_presolve
    from discopt._rust import model_to_repr

    model = cancellation_model()
    with operation(model) as op:
        child = model_to_repr(model)
        child.tighten_var_bounds(0, [0.0], [1.0])
        _, stats = run_root_presolve(child)
        assert stats["domain_scope"] == "private_source_descendant"
        assert stats["input_domain_lb"] == [0.0, 0.0]
        assert stats["input_domain_ub"] == [1.0, 10.0]
        assert op.repr.var_ub(0) == [10.0]


def test_proof_vectors_precheck_width_and_never_call_user_coercions():
    calls = []

    class CoercionBomb:
        def __float__(self):
            calls.append("float")
            raise AssertionError("proof conversion called user code")

        def __iter__(self):
            calls.append("iter")
            raise AssertionError("proof conversion called user code")

        def __len__(self):
            calls.append("len")
            raise AssertionError("proof conversion called user code")

    model = cancellation_model()
    big = [0.0] * 2_000_000
    for action in (
        lambda rep: rep.exact_row(0, big),
        lambda rep: rep.exact_value(rep.objective_id(), CoercionBomb()),
        lambda rep: rep.exact_row(0, [CoercionBomb(), 0.0]),
        lambda rep: rep.in_tree_presolve(big, [10.0, 10.0]),
        lambda rep: rep.tighten_var_bounds(0, big, [1.0]),
    ):
        with pytest.raises(RuntimeError, match="Source"):
            with operation(model) as op:
                with pytest.raises(RuntimeError, match="Source"):
                    action(op.repr)
                op.publish()
    assert calls == []


def test_proof_vectors_require_immutable_native_layout_and_exact_integer_values():
    model = cancellation_model()
    frozen = np.frombuffer(np.asarray([3.0, 0.0]).tobytes(), dtype=np.float64)
    with operation(model) as op:
        assert op.repr.exact_row(0, frozen)
        assert op.repr.exact_row(0, (3, 0))
        assert op.repr.exact_value(op.repr.objective_id(), frozen) == 10.0
        lo = np.frombuffer(np.asarray([0.0, 0.0]).tobytes(), dtype=np.float64)
        hi = np.frombuffer(np.asarray([10.0, 10.0]).tobytes(), dtype=np.float64)
        assert not op.repr.in_tree_presolve(lo, hi)["infeasible"]
    writable = np.asarray([3.0, 0.0])
    flag_only = writable.copy()
    flag_only.flags.writeable = False
    strided = np.lib.stride_tricks.as_strided(frozen[:1], shape=(2,), strides=(8,))
    for point in (writable, flag_only, strided):
        with pytest.raises(RuntimeError, match="Source"):
            with operation(model) as op:
                op.repr.exact_row(0, point)
    with pytest.raises(RuntimeError, match="Export"):
        with operation(model) as op:
            op.repr.exact_row(0, [2**53 + 1, 0.0])


def test_owned_metadata_exports_consume_budget_without_starting_raw_proof():
    from discopt._rust import parse_nl_string

    raw = parse_nl_string(_native_linear_source("1e200"))
    assert len(raw.var_names()) == 2
    assert raw.source_objects() == []
    status = raw.exact_status()
    assert not status["owner_attached"] and status["refusal"] is None and status["ops"] == 0
    with pytest.raises(RuntimeError, match="Arithmetic"):
        raw.begin_exact()
    assert raw.exact_status()["refusal"] == "Arithmetic"
    with pytest.raises(RuntimeError, match="Arithmetic"):
        raw.var_names()
    model = cancellation_model()
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model) as op:
            before = op.repr.exact_status()
            assert before["owner_attached"]
            assert op.repr.var_names() == ["x", "y"]
            assert op.repr.var_lb(0) == [0.0]
            assert op.repr.constraint_ids()
            after = op.repr.exact_status()
            assert after["ops"] > before["ops"] and after["payload"] > before["payload"]
            with pytest.raises(RuntimeError, match="Budget"):
                for _ in range(2_000_000):
                    op.repr.var_names()
            op.publish()


def test_raw_parsed_domain_mutation_attaches_original_owner_before_tightening():
    from discopt._rust import parse_nl_string

    raw = parse_nl_string(_native_linear_source())
    raw.tighten_var_bounds(0, [0.0], [1.0])
    _, stats = raw.presolve(passes=[], max_iterations=0)
    assert stats["domain_scope"] == "private_source_descendant"
    assert stats["input_domain_ub"] == [1.0, 100.0]


def test_raw_structural_diagnostics_cannot_enter_attached_source_operation():
    model = cancellation_model()
    for method in ("scaling_diagnostics", "classify_nonlinear_terms", "detect_symmetries"):
        with pytest.raises(RuntimeError, match="Source"):
            with operation(model) as op:
                with pytest.raises(RuntimeError, match="Source"):
                    getattr(op.repr, method)()
                assert op.repr.exact_status()["refusal"] == "Source"
                op.publish()


def test_standalone_lp_extractors_share_capture_and_validate_publication(monkeypatch):
    from discopt import _rust
    from discopt._relax import problem_classifier as classifier

    native = _rust.model_to_repr
    captures = []

    def counted(*args, **kwargs):
        captures.append(args[0])
        return native(*args, **kwargs)

    monkeypatch.setattr(_rust, "model_to_repr", counted)
    for extract in (classifier.extract_lp_data, classifier.extract_lp_data_algebraic):
        model = cancellation_model()
        captures.clear()
        data = extract(model)
        assert captures == [model]
        assert data.c[:2].tolist() == [1.0, 2.0] and data.obj_const == 7.0
        captures.clear()
        with operation(model) as op:
            before = op.repr.exact_status()["ops"]
            extract(model)
            extract(model)
            assert captures == [model]
            assert op.repr.exact_status()["ops"] > before

    materialise = classifier._materialise_A
    for extract in (classifier.extract_lp_data, classifier.extract_lp_data_algebraic):
        model = cancellation_model()
        x = model._variables[0]

        def mutate(*args, **kwargs):
            result = materialise(*args, **kwargs)
            model.minimize(-x)
            x.ub = 2.0
            return result

        monkeypatch.setattr(classifier, "_materialise_A", mutate)
        with pytest.raises(RuntimeError, match="source changed"):
            extract(model)


def test_operation_deadline_query_observes_nested_and_direct_shortening():
    model = cancellation_model()
    with operation(model, 60.0) as op:
        first = op.remaining_time()
        assert 0.0 < first <= 60.0
        with operation(model, 120.0) as same:
            assert same is op and same.remaining_time() <= first
        op.repr.begin_exact(1.0)
        short = op.remaining_time()
        assert 0.0 < short <= 1.0
        op.repr.begin_exact(120.0)
        assert op.remaining_time() <= short


def test_integer_product_callers_cannot_restart_implied_integer_inference():
    from discopt._certified_views import SourceRefusal
    from discopt._relax import integer_product_reform as products
    from discopt.modeling.core import Constraint, VarType

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model._constraints.append(Constraint(x, "==", 0.5))
    model.minimize(x)
    for fn in (
        products.has_nonconvex_integer_bilinear,
        products.has_reformulation_work,
        products.reformulate_integer_bilinear,
        products.has_integer_multilinear_reformulation_work,
        products.reformulate_integer_multilinear,
    ):
        with pytest.raises(SourceRefusal):
            with operation(model) as op:
                with pytest.raises(SourceRefusal):
                    fn(model)
                assert x.var_type is VarType.CONTINUOUS
                op.publish()
