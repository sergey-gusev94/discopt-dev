"""Singleton primal repairs verify a point without changing backend contracts."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from discopt import SolverTuning, solver_tuning
from discopt._relax import primal_heuristics as ph
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling.core import Model
from discopt.solvers import NLPResult, SolveStatus, nlp_ipopt, nlp_pounce

pytestmark = pytest.mark.smoke


@contextmanager
def _tuning(enabled):
    token = solver_tuning.set_current(SolverTuning(singleton_repair=enabled))
    try:
        yield
    finally:
        solver_tuning.reset_current(token)


def _model(*, continuous_bounds=(2.0, 2.0), maximize=False):
    model = Model("singleton_repair")
    z = model.integer("z", lb=0, ub=4)
    x = model.continuous("x", lb=continuous_bounds[0], ub=continuous_bounds[1])
    model.subject_to(z * x >= 2)
    objective = z**2 + 3 * x
    if maximize:
        model.maximize(objective)
    else:
        model.minimize(objective)
    return model


def _forbid_native_solve(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("a fully fixed built-in repair entered the NLP backend")

    monkeypatch.setattr(nlp_pounce, "_run_solve", fail)
    # cyipopt is optional. Its adapter must be bypassed before constructing a
    # problem, including in an environment in which cyipopt is unavailable.
    monkeypatch.setitem(sys.modules, "cyipopt", SimpleNamespace(Problem=fail))


@pytest.mark.parametrize("backend", [nlp_pounce.solve_nlp, nlp_ipopt.solve_nlp])
@pytest.mark.parametrize("maximize", [False, True])
def test_fixed_continuous_repair_returns_verified_point(monkeypatch, backend, maximize):
    _forbid_native_solve(monkeypatch)
    model = _model(maximize=maximize)
    before = [(v.lb.copy(), v.ub.copy()) for v in model._variables]
    with _tuning(True):
        repaired = ph.subnlp(model, np.array([1.2, -99.0]), backend=backend)
    assert repaired is not None
    np.testing.assert_array_equal(repaired[0], [1.0, 2.0])
    assert repaired[1] == (-7.0 if maximize else 7.0)
    for variable, (lb, ub) in zip(model._variables, before):
        np.testing.assert_array_equal(variable.lb, lb)
        np.testing.assert_array_equal(variable.ub, ub)


def test_vector_bounds_and_constraint_rows_are_all_verified(monkeypatch):
    _forbid_native_solve(monkeypatch)
    model = Model("vector_singleton")
    z = model.integer("z", shape=(2,), lb=0, ub=3)
    x = model.continuous("x", shape=(2,), lb=[2.0, 4.0], ub=[2.0, 4.0])
    model.minimize((z * x).sum())
    model.subject_to(z * x >= np.array([2.0, 8.0]))
    with _tuning(True):
        good = ph.subnlp(model, np.array([1.2, 2.2, 9.0, 9.0]), backend=nlp_pounce.solve_nlp)
        bad = ph.subnlp(model, np.array([1.2, 1.2, 9.0, 9.0]), backend=nlp_pounce.solve_nlp)
    assert good is not None
    np.testing.assert_array_equal(good[0], [1.0, 2.0, 2.0, 4.0])
    assert good[1] == 10.0
    assert bad is None, "a violated nonfirst row must reject the repair"


def test_nonintegral_clipped_box_is_not_an_incumbent(monkeypatch):
    _forbid_native_solve(monkeypatch)
    model = Model("empty_integer_box")
    z = model.integer("z", lb=0.2, ub=0.8)
    model.minimize(z**2)
    with _tuning(True):
        repaired = ph.subnlp(model, np.array([0.4]), backend=nlp_pounce.solve_nlp)
    assert repaired is None
    np.testing.assert_array_equal(model._variables[0].lb, 0.2)
    np.testing.assert_array_equal(model._variables[0].ub, 0.8)


def test_nonfinite_objective_rejects_singleton(monkeypatch):
    _forbid_native_solve(monkeypatch)
    model = _model()
    evaluator = make_evaluator(model)
    monkeypatch.setattr(evaluator, "evaluate_objective", lambda point: float("nan"))
    with _tuning(True):
        repaired = ph.subnlp(
            model, np.array([1.2, 2.0]), backend=nlp_pounce.solve_nlp, evaluator=evaluator
        )
    assert repaired is None


def test_original_verifier_checks_declared_logic(monkeypatch):
    _forbid_native_solve(monkeypatch)
    model = Model("singleton_logic")
    z = model.binary("z")
    model.minimize(z**2)
    model.either_or([[z >= 1], [z >= 1]], name="requires_one")
    with _tuning(True):
        repaired = ph.subnlp(model, np.array([0.1]), backend=nlp_pounce.solve_nlp)
    assert repaired is None, "algebraic row checks alone omit declared logic"


def test_free_continuous_coordinate_uses_backend(monkeypatch):
    model = _model(continuous_bounds=(1.0, 3.0))
    calls = []

    def native_solve(problem, x0, warm_start, solve_report=False):
        calls.append(np.asarray(x0).copy())
        return np.array([1.0, 2.0]), {"status": 0, "obj_val": 7.0}, None

    monkeypatch.setattr(nlp_pounce, "_run_solve", native_solve)
    with _tuning(True):
        repaired = ph.subnlp(model, np.array([1.2, 2.0]), backend=nlp_pounce.solve_nlp)
    assert calls, "a free continuous coordinate still requires optimization"
    assert repaired is not None


@pytest.mark.parametrize("replace_public", [False, True])
def test_custom_and_replaced_backends_keep_invocation_contract(monkeypatch, replace_public):
    model = _model()
    calls = []

    def custom(evaluator, x0, options=None):
        calls.append((x0.copy(), options))
        raise RuntimeError("custom backend failure")

    if replace_public:
        monkeypatch.setattr(nlp_pounce, "solve_nlp", custom)
    with _tuning(True):
        repaired = ph.subnlp(
            model, np.array([1.2, 2.0]), backend=None if replace_public else custom
        )
    assert repaired is None
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], [1.0, 2.0])
    np.testing.assert_array_equal(model._variables[0].lb, 0.0)
    np.testing.assert_array_equal(model._variables[0].ub, 4.0)


def test_default_off_and_explicit_tuning_override(monkeypatch):
    monkeypatch.delenv("DISCOPT_SINGLETON_REPAIR", raising=False)
    assert SolverTuning().singleton_repair is False
    monkeypatch.setenv("DISCOPT_SINGLETON_REPAIR", "1")
    assert SolverTuning().singleton_repair is True
    model = _model()
    calls = []

    def forbidden_shortcut(*args, **kwargs):
        pytest.fail("the off path inspected singleton-repair data")

    def custom(evaluator, x0, options=None):
        calls.append(1)
        return NLPResult(status=SolveStatus.OPTIMAL, x=np.array([1.0, 2.0]), objective=7.0)

    monkeypatch.setattr(ph, "_singleton_repair_result", forbidden_shortcut)
    with _tuning(False):
        assert ph.subnlp(model, np.array([1.2, 2.0]), backend=custom) is not None
    assert calls == [1]


def test_pump_uses_same_singleton_shortcut(monkeypatch):
    _forbid_native_solve(monkeypatch)
    model = _model()
    with _tuning(True):
        repaired = ph.feasibility_pump(
            model, np.array([1.2, 2.0]), max_rounds=1, backend=nlp_pounce.solve_nlp
        )
    assert repaired is not None
    np.testing.assert_array_equal(repaired, [1.0, 2.0])


def test_failed_singleton_pump_does_not_optimize_a_feasibility_projection(monkeypatch):
    _forbid_native_solve(monkeypatch)
    model = _model()

    def forbidden_projection(*args, **kwargs):
        pytest.fail("the rejected singleton has no free coordinate to repair")

    monkeypatch.setattr(ph, "_repair_to_feasible", forbidden_projection)
    with _tuning(True):
        repaired = ph.feasibility_pump(
            model, np.array([0.1, 2.0]), max_rounds=1, backend=nlp_pounce.solve_nlp
        )
    assert repaired is None
