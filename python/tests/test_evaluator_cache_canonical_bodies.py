"""A body canonicalized in place must not keep its old cached evaluator (#2090)."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._evaluator_cache import evaluator_fingerprint
from discopt._tape_nlp_evaluator import TapeNLPEvaluator, make_evaluator
from discopt.validation.feasibility import verify_point


def _cancelling_model():
    # Exactly (x - 2)**2. In binary64 2**53 + 1 rounds to 2**53, so the written form
    # reads x = 1 as -2; solve-time canonicalization replaces it by the exact form.
    big = 2.0**53
    m = dm.Model("canonical_cache")
    x = m.integer("x", lb=0, ub=4)
    m.minimize((x - 2) ** 2 + 2 * ((big + x) - big - x))
    return m


@pytest.fixture(autouse=True)
def _tape_backend(monkeypatch):
    # The written forms below are read by the tape; the JAX evaluator rounds them
    # differently, so the pre-solve values are those of the tape.
    monkeypatch.delenv("DISCOPT_NLP_EVAL", raising=False)


@pytest.mark.unit
def test_verify_point_after_solve_evaluates_the_canonical_objective():
    m = _cancelling_model()
    written = m._objective.expression
    # Evaluating before the solve caches a tape of the written form.
    assert verify_point(m, np.array([1.0]), with_objective=True).objective == -2
    m.solve(time_limit=30)
    assert m._objective.expression is not written, "the solve must canonicalize"
    after = verify_point(m, np.array([1.0]), with_objective=True).objective
    fresh = TapeNLPEvaluator(m).evaluate_objective(np.array([1.0]))
    assert after == fresh == 1


@pytest.mark.unit
def test_a_body_replaced_in_place_rebuilds_the_evaluator():
    m = dm.Model("body_swap")
    x = m.continuous("x", lb=0, ub=4)
    m.subject_to(x <= 1)
    m.minimize(x)
    before = make_evaluator(m)
    fp = evaluator_fingerprint(m)
    point = np.array([2.0])
    assert before.evaluate_constraints(point)[0] == pytest.approx(1)  # x - 1
    row = m._constraints[0]
    row.body = x - 3  # a different body on the same holder
    assert evaluator_fingerprint(m) != fp
    assert make_evaluator(m).evaluate_constraints(point)[0] == pytest.approx(-1)
    m._objective.expression = 5 * x
    assert make_evaluator(m).evaluate_objective(point) == pytest.approx(10)


@pytest.mark.unit
def test_a_canonical_model_keeps_its_evaluator_across_solves():
    m = _cancelling_model()
    m._canonicalize_like_terms()
    first = make_evaluator(m)
    m._canonicalize_like_terms()  # what every later solve does: no rewrite
    assert make_evaluator(m) is first


@pytest.mark.unit
def test_a_nested_row_body_is_part_of_the_key():
    m = dm.Model("nested")
    x = m.continuous("x", lb=0, ub=4)
    z = m.binary("z")
    m.if_then(z, [x >= 1])
    m.minimize(x)
    fp = evaluator_fingerprint(m)
    inner = next(c for c in m._constraints if hasattr(c, "constraint")).constraint
    inner = inner[0] if isinstance(inner, (list, tuple)) else inner
    inner.body = inner.body + 0
    assert evaluator_fingerprint(m) != fp
