"""A fixed box is the zero-definition case of unique primal reconstruction."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from discopt import SolverTuning, solver_tuning
from discopt._relax import primal_heuristics as ph
from discopt._relax.functional_repair import try_repair
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling.core import Model
from discopt.solvers import nlp_ipopt, nlp_pounce

pytestmark = pytest.mark.smoke


@contextmanager
def _enabled():
    token = solver_tuning.set_current(SolverTuning(functional_repair=True))
    try:
        yield
    finally:
        solver_tuning.reset_current(token)


def _fixed_model(*, maximize=False):
    model = Model("singleton_reconstruction")
    integer = model.integer("integer", lb=0, ub=4)
    fixed = model.continuous("fixed", lb=2, ub=2)
    model.subject_to(integer * fixed >= 2)
    objective = integer**2 + 3 * fixed
    (model.maximize if maximize else model.minimize)(objective)
    return model


@pytest.mark.parametrize("backend", [nlp_pounce._BUILTIN_SOLVE_NLP, nlp_ipopt._BUILTIN_SOLVE_NLP])
@pytest.mark.parametrize("maximize", [False, True])
def test_singleton_reconstruction_skips_both_builtin_optimizers(monkeypatch, backend, maximize):
    calls = []

    def unexpected_optimizer(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("a fixed box does not need an NLP optimizer")

    monkeypatch.setattr(nlp_pounce, "_run_solve", unexpected_optimizer)
    monkeypatch.setitem(sys.modules, "cyipopt", SimpleNamespace(Problem=unexpected_optimizer))
    model = _fixed_model(maximize=maximize)
    before = [(v.lb.copy(), v.ub.copy()) for v in model._variables]
    assert not hasattr(model, "_functional_repair_plan")
    with _enabled():
        result = ph.subnlp(model, np.array([1.2, -99.0]), backend=backend)
    assert result is not None
    assert calls == []
    np.testing.assert_array_equal(result[0], [1.0, 2.0])
    assert result[1] == (-7.0 if maximize else 7.0)
    for variable, (lb, ub) in zip(model._variables, before):
        np.testing.assert_array_equal(variable.lb, lb)
        np.testing.assert_array_equal(variable.ub, ub)


def test_fixed_vector_variables_and_all_constraint_rows_are_checked():
    model = Model("fixed_vector")
    integer = model.integer("integer", shape=(2,), lb=[1, 1], ub=[1, 1])
    fixed = model.continuous("fixed", shape=(2,), lb=[2, 4], ub=[2, 4])
    model.minimize((integer * fixed).sum())
    model.subject_to(integer * fixed >= np.array([2.0, 4.0]))
    point = np.array([1.0, 1.0, 2.0, 4.0])
    evaluator = make_evaluator(model)
    result = try_repair(
        model,
        point,
        nlp_pounce._BUILTIN_SOLVE_NLP,
        evaluator,
        ph._get_integer_mask(model),
        1e-5,
        1e-6,
    )
    assert result is not None
    np.testing.assert_array_equal(result[0], point)
    assert result[1] == 6.0
    # Rebuild the evaluator after editing the second component, so this tests
    # verification of every row rather than evaluator cache invalidation.
    model.subject_to(integer * fixed >= np.array([2.0, 8.0]))
    assert (
        try_repair(
            model,
            point,
            nlp_pounce._BUILTIN_SOLVE_NLP,
            make_evaluator(model),
            ph._get_integer_mask(model),
            1e-5,
            1e-6,
        )
        is None
    )


def test_singleton_verifier_includes_declared_logic():
    model = Model("singleton_declared_logic")
    integer = model.binary("integer")
    integer.lb = integer.ub = 0
    model.minimize(integer**2)
    model.either_or([[integer >= 1], [integer >= 1]], name="requires_one")
    assert (
        try_repair(
            model,
            np.array([0.0]),
            nlp_pounce._BUILTIN_SOLVE_NLP,
            make_evaluator(model),
            ph._get_integer_mask(model),
            1e-5,
            1e-6,
        )
        is None
    )


def test_continuous_only_singleton_does_not_require_an_integer_mask():
    model = Model("continuous_singleton")
    fixed = model.continuous("fixed", lb=2, ub=2)
    model.minimize(fixed**2)
    with _enabled():
        result = ph.subnlp(model, np.array([-99.0]), backend=nlp_pounce._BUILTIN_SOLVE_NLP)
    assert result is not None
    np.testing.assert_array_equal(result[0], [2.0])
    assert result[1] == 4.0


def test_independent_free_continuous_coordinate_is_not_a_singleton():
    model = _fixed_model()
    variable = model._variables[1]
    variable.lb = np.array(1.0)
    variable.ub = np.array(3.0)
    integer = model._variables[0]
    integer.lb = integer.ub = 1
    assert (
        try_repair(
            model,
            np.array([1.0, 2.0]),
            nlp_pounce._BUILTIN_SOLVE_NLP,
            make_evaluator(model),
            ph._get_integer_mask(model),
            1e-5,
            1e-6,
        )
        is None
    )


def test_near_integer_singleton_does_not_change_the_point_being_verified():
    model = Model("near_integer_singleton")
    integer = model.integer("integer", lb=1.0 + 1e-8, ub=1.0 + 1e-8)
    # A constant objective makes objective agreement unable to hide a mismatch
    # between the fixed point and the verifier's snapped integer realization.
    model.minimize(0.0 * integer)
    point = np.array([1.0 + 1e-8])
    mask = ph._get_integer_mask(model)
    assert ph._is_integer_feasible(point, mask)
    assert (
        try_repair(
            model,
            point,
            nlp_pounce._BUILTIN_SOLVE_NLP,
            make_evaluator(model),
            mask,
            1e-5,
            1e-6,
        )
        is None
    )
