"""Observable primal completion and opt-out contracts."""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import SolverTuning
from discopt._relax.factorable_reform import factorable_reformulate
from discopt._relax.primal_heuristics import subnlp
from discopt.solvers import nlp_pounce
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.smoke


def _model(*, nested=False):
    m = dm.Model("functional")
    x = m.integer("x", lb=1, ub=3)
    y = m.integer("y", lb=1, ub=3)
    expression = x * x * y
    m.minimize(expression**0.5 if nested else expression)
    return m


@pytest.mark.parametrize("nested", [False, True])
def test_completion_replaces_nlp_and_restores_every_bound(monkeypatch, nested):
    monkeypatch.setenv("DISCOPT_FUNCTIONAL_REPAIR", "1")
    source = _model(nested=nested)
    lifted = factorable_reformulate(source)
    before = [(v.lb.copy(), v.ub.copy()) for v in lifted._variables]
    calls = []

    def fail_if_solved(*args, **kwargs):
        calls.append(1)
        raise AssertionError("a functional repair needs no NLP")

    monkeypatch.setattr(nlp_pounce, "_run_solve", fail_if_solved)
    n = sum(v.size for v in lifted._variables)
    point = np.zeros(n)
    point[:2] = [1.6, 2.2]
    result = subnlp(lifted, point, backend=nlp_pounce.solve_nlp)
    assert result is not None and not calls
    x, objective = result
    assert x[:2].tolist() == [2.0, 2.0]
    assert objective == pytest.approx(np.sqrt(8.0) if nested else 8.0)
    assert verify_point(lifted, x).ok
    assert verify_point(source, x[:2]).ok
    for variable, (lb, ub) in zip(lifted._variables, before):
        np.testing.assert_array_equal(variable.lb, lb)
        np.testing.assert_array_equal(variable.ub, ub)


def test_unset_switch_records_nothing_and_calls_backend(monkeypatch):
    monkeypatch.delenv("DISCOPT_FUNCTIONAL_REPAIR", raising=False)
    assert SolverTuning().functional_repair is False
    lifted = factorable_reformulate(_model())
    assert not hasattr(lifted, "_functional_repair_plan")
    calls = []

    def backend(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("ordinary backend remains called")

    monkeypatch.setattr(nlp_pounce, "_run_solve", backend)
    assert subnlp(lifted, np.array([2.0, 2.0, 0.0]), backend=nlp_pounce.solve_nlp) is None
    assert calls == [1]


def test_explicit_zero_disables_existing_plan(monkeypatch):
    monkeypatch.setenv("DISCOPT_FUNCTIONAL_REPAIR", "1")
    lifted = factorable_reformulate(_model())
    assert hasattr(lifted, "_functional_repair_plan")
    monkeypatch.setenv("DISCOPT_FUNCTIONAL_REPAIR", "0")
    calls = []

    def backend(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("explicit opt-out")

    monkeypatch.setattr(nlp_pounce, "_run_solve", backend)
    assert subnlp(lifted, np.array([2.0, 2.0, 0.0]), backend=nlp_pounce.solve_nlp) is None
    assert calls == [1]


def test_typed_switch_overrides_environment(monkeypatch):
    from discopt.solver_tuning import reset_current, set_current

    monkeypatch.setenv("DISCOPT_FUNCTIONAL_REPAIR", "1")
    token = set_current(SolverTuning(functional_repair=False))
    try:
        lifted = factorable_reformulate(_model())
    finally:
        reset_current(token)
    assert not hasattr(lifted, "_functional_repair_plan")


def test_existing_positional_tuning_argument_keeps_its_meaning(monkeypatch):
    monkeypatch.delenv("DISCOPT_FUNCTIONAL_REPAIR", raising=False)
    tuning = SolverTuning(False)
    assert tuning.node_numerical_dual_bound is False
    assert tuning.functional_repair is False


def test_shared_dag_structure_can_be_revalidated_without_expanding_paths():
    from discopt._relax.functional_repair import _inspect

    model = dm.Model("shared")
    x = model.integer("x", lb=0, ub=1)
    expression = x
    for _ in range(60):
        expression = dm.core.BinaryOp("+", expression, expression)
    first = _inspect(expression)
    assert _inspect(expression) == first
    expression.right = dm.core.Constant(0.0)
    assert _inspect(expression) != first


def test_cyclic_definition_is_refused():
    from discopt._relax.functional_repair import _inspect

    model = dm.Model("cycle")
    x = model.integer("x", lb=0, ub=1)
    expression = dm.core.BinaryOp("+", x, dm.core.Constant(1.0))
    expression.right = expression
    with pytest.raises(ValueError, match="cyclic"):
        _inspect(expression)


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("invalid", [{"nlp_options": 3}, {"time_budget": "invalid"}])
def test_completion_preserves_existing_option_validation_and_bound_restoration(
    monkeypatch, enabled, invalid
):
    monkeypatch.setenv("DISCOPT_FUNCTIONAL_REPAIR", enabled)
    model = dm.Model("invalid_options")
    x = model.integer("x", lb=0, ub=3)
    model.minimize(x**2)
    before = x.lb.copy(), x.ub.copy()
    with pytest.raises(TypeError):
        subnlp(model, np.array([1.1]), backend=nlp_pounce._BUILTIN_SOLVE_NLP, **invalid)
    np.testing.assert_array_equal(x.lb, before[0])
    np.testing.assert_array_equal(x.ub, before[1])
