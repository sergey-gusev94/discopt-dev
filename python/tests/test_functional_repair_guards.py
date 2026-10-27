"""Adversarial contracts for primal-only functional auxiliary completion."""

from __future__ import annotations

import functools

import discopt.modeling as dm
import discopt.solvers.nlp_pounce as pounce_backend
import numpy as np
import pytest
from discopt._relax.factorable_reform import factorable_reformulate
from discopt._relax.functional_repair import try_repair
from discopt._relax.primal_heuristics import _get_integer_mask, subnlp
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.solvers import NLPResult, SolveStatus


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setenv("DISCOPT_FUNCTIONAL_REPAIR", "1")


def _model(*, maximize=False, parameter=False, free_continuous=False):
    source = dm.Model("functional-guard")
    x = source.integer("x", lb=1, ub=3)
    y = source.integer("y", lb=1, ub=2)
    expr = x * x * y
    if parameter:
        p = source.parameter("coefficient", value=1.0)
        expr = p * expr
    if free_continuous:
        z = source.continuous("z", lb=0, ub=1)
        expr = expr + z
    (source.maximize if maximize else source.minimize)(expr)
    lifted = factorable_reformulate(source)
    assert lifted is not source
    return source, lifted


def _initial(model):
    x = np.zeros(sum(v.size for v in model._variables))
    x[:2] = (2.1, 1.1)
    return x


def _completion(model, x=None):
    """Exercise the helper inside the same integer-fixing contract as subnlp."""
    if x is None:
        x = _initial(model)
    integer_mask = _get_integer_mask(model)
    with model.saved_bounds():
        offset = 0
        for variable in model._variables:
            stop = offset + variable.size
            if np.all(integer_mask[offset:stop]):
                fixed = np.round(x[offset:stop]).reshape(variable.lb.shape)
                variable.lb = fixed.copy()
                variable.ub = fixed.copy()
            offset = stop
        return try_repair(
            model,
            x,
            pounce_backend._BUILTIN_SOLVE_NLP,
            make_evaluator(model),
            integer_mask,
            1e-5,
            1e-6,
        )


@pytest.mark.parametrize("kind", ["custom", "wrapped", "publicly_replaced"])
def test_custom_backend_call_is_preserved(monkeypatch, kind):
    _, lifted = _model()
    calls = []

    def custom(evaluator, x0, **kwargs):
        calls.append((np.asarray(x0).copy(), kwargs))
        return NLPResult(status=SolveStatus.ERROR, x=None, objective=None)

    if kind == "wrapped":
        backend = functools.wraps(pounce_backend._BUILTIN_SOLVE_NLP)(custom)
    elif kind == "publicly_replaced":
        monkeypatch.setattr(pounce_backend, "solve_nlp", custom)
        backend = None
    else:
        backend = custom
    assert subnlp(lifted, _initial(lifted), backend=backend) is None
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0][:2], [2.0, 1.0])
    assert "options" in calls[0][1]


@pytest.mark.parametrize("mutation", ["removed", "body", "sense", "rhs", "in_place"])
def test_changed_defining_relation_refuses_completion(mutation):
    _, lifted = _model()
    definition = lifted._functional_repair_plan.definitions[0]
    row = definition.row
    if mutation == "removed":
        lifted._constraints = [c for c in lifted._constraints if c is not row]
    elif mutation == "body":
        row.body = row.body + 1.0
    elif mutation == "sense":
        row.sense = "<="
    elif mutation == "rhs":
        row.rhs = 1.0
    else:
        row.body.right = dm.core.Constant(0.0)
    assert _completion(lifted) is None


@pytest.mark.parametrize("mutation", ["reordered", "appended", "source_reordered"])
def test_changed_variable_layout_refuses_completion(mutation):
    source, lifted = _model()
    if mutation == "reordered":
        lifted._variables = list(reversed(lifted._variables))
    elif mutation == "source_reordered":
        source._variables = list(reversed(source._variables))
    else:
        lifted.continuous("unrecorded", lb=0, ub=0)
    assert _completion(lifted) is None


def test_live_parameter_value_is_used():
    source, lifted = _model(parameter=True)
    first = _completion(lifted)
    assert first is not None and first[1] == 4.0
    source._parameters[0].value = 2.5
    second = _completion(lifted)
    assert second is not None and second[1] == 10.0


def test_independent_free_continuous_coordinate_prevents_recording():
    _, lifted = _model(free_continuous=True)
    assert not hasattr(lifted, "_functional_repair_plan")
    assert _completion(lifted) is None


def test_additional_constraint_rejects_completed_point():
    _, lifted = _model()
    x = lifted._variables[0]
    lifted.subject_to(x >= 3)
    assert _completion(lifted) is None


def test_source_objective_disagreement_refuses_completion():
    source, lifted = _model()
    source.minimize(source._objective.expression + 1)
    assert _completion(lifted) is None


def test_nonfinite_objective_refuses_completion():
    source, lifted = _model(parameter=True)
    source._parameters[0].value = np.inf
    assert _completion(lifted) is None


def test_maximization_returns_normalized_objective():
    _, lifted = _model(maximize=True)
    result = _completion(lifted)
    assert result is not None
    np.testing.assert_array_equal(result[0], [2.0, 1.0, 4.0])
    assert result[1] == -4.0


def test_definition_overflow_refuses_completion():
    _, lifted = _model()
    initial = _initial(lifted)
    initial[0] = 1e200
    with np.errstate(over="ignore", invalid="ignore"):
        assert _completion(lifted, initial) is None
