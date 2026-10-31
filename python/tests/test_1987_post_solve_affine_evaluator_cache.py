"""Affine numerical callbacks are canonical and detached; no cross-call cache."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._affine_evaluator import AffineEvaluator, post_solve_evaluator
from discopt._relax.affine_array import affine_of
from discopt._source_capture import operation

pytestmark = pytest.mark.smoke


def test_new_callback_observes_replacement_without_changing_old_callback():
    from discopt.modeling.core import Constant

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=10)
    scale = Constant(1.0)
    model.minimize(scale * x)
    old = post_solve_evaluator(model)
    scale.value = 2.0
    fresh = post_solve_evaluator(model)
    assert fresh is not old
    assert old.evaluate_objective(np.asarray([3.0])) == 3.0
    assert fresh.evaluate_objective(np.asarray([3.0])) == 6.0


def test_tiny_nonzero_map_and_shared_memo_keep_original_columns():
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    y = model.continuous("y", lb=-(2**54), ub=-(2**54))
    model.subject_to(x + float(2**-54) * y == 0)
    model.minimize(x)
    with operation(model):
        memo = {}
        first = affine_of(model._constraints[0].body, model._flat_var_offset, 2, memo=memo)
        second = affine_of(model._constraints[0].body, model._flat_var_offset, 2, memo=memo)
        assert np.array_equal(first.M.toarray(), [[1.0, float(2**-54)]])
        assert np.array_equal(first.M.toarray(), second.M.toarray())
        evaluator = AffineEvaluator.try_build(model)
        assert np.array_equal(
            evaluator.evaluate_jacobian(np.asarray([1.0, -(2**54)])), first.M.toarray()
        )


def test_unsupported_parameter_does_not_select_a_cached_evaluator():
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    p = model.parameter("p", value=1.0)
    model.minimize(p * x)
    with pytest.raises(RuntimeError, match="Source"):
        AffineEvaluator.try_build(model)


def test_decline_does_not_persist_after_row_replacement():
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=2)
    model.minimize(x)
    model.subject_to(x * x <= 1.0)
    assert AffineEvaluator.try_build(model) is None
    model._constraints.clear()
    model.subject_to(x <= 1.0)
    assert AffineEvaluator.try_build(model) is not None
