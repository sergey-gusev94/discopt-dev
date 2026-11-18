"""Checks a complete-result feature runs before it publishes.

A feature that proves the optimum of the stored model may publish its bound
without paying the solver's tolerance allowances only as a proved optimum
(the numerical-safety rules, "Optimum within objective-comparison precision").
:func:`exact_optimum` runs the checks that rule asks of the result:

* the witness passes the native check of the original model, with its objective
  (``verify_point(..., with_objective=True)``);
* the native objective ``v`` of the witness and the published bound ``m`` satisfy
  ``|v - m| <= min(abs_gap_tolerance, 1e-9)``, compared exactly;
* no start point the caller supplied lies more than that below ``m`` (above it,
  for a maximization);
* the published pair passes the solver's gap test.

The features run before any search, so the only possible incumbents are the
caller's start points (``initial_point``, and the point in ``warm_start``). A
start point is treated as a possible incumbent whether or not it is feasible,
so no acceptance route needs to be named: it is priced natively at the point
as given and at its integer rounding, and the attempt refuses if either value
beats the bound, or if the point cannot be priced.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

#: The exception's cap on the closing gap, in objective units.
CLOSING_CAP = Fraction(1, 10**9)


#: Largest objective-plus-row tree, counted with every shared subexpression
#: repeated, that the native check is asked to evaluate.
TREE_LIMIT = 1 << 20


def _children(e):
    from discopt.modeling.core import (
        BinaryOp,
        FunctionCall,
        IndexExpression,
        MatMulExpression,
        SumExpression,
        SumOverExpression,
        UnaryOp,
    )

    if isinstance(e, (BinaryOp, MatMulExpression)):
        return (e.left, e.right)
    if isinstance(e, UnaryOp):
        return (e.operand,)
    if isinstance(e, FunctionCall):
        return tuple(e.args)
    if isinstance(e, SumExpression):
        return (e.operand,)
    if isinstance(e, SumOverExpression):
        return tuple(e.terms)
    if isinstance(e, IndexExpression):
        return (e.base,)
    return getattr(e, "args", None) or ()


def _within_tree_limit(model) -> bool:
    """Whether the stored expressions, with shared nodes repeated, fit :data:`TREE_LIMIT`.

    The count is linear in the distinct nodes, so a DAG whose paths explode is
    refused before native evaluation can expand it.
    """
    roots = [model._objective.expression]
    roots += [c.body for c in model._constraints if getattr(c, "body", None) is not None]
    sizes: dict[int, int] = {}
    total = 0
    for root in roots:
        stack = [(root, False)]
        while stack:
            e, done = stack.pop()
            key = id(e)
            if key in sizes:
                continue
            children = _children(e)
            if not done:
                stack.append((e, True))
                stack.extend((c, False) for c in children if id(c) not in sizes)
                continue
            sizes[key] = min(TREE_LIMIT + 1, 1 + sum(sizes[id(c)] for c in children))
        total += sizes[id(root)]
        if total > TREE_LIMIT:
            return False
    return True


def closing_epsilon(abs_gap_tolerance) -> Fraction:
    """``min(abs_gap_tolerance, 1e-9)`` exactly, from the caller's tolerance.

    ``None`` is the solver's default absolute gap tolerance.
    """
    from discopt.solver import _resolve_abs_gap_tolerance

    return min(Fraction(_resolve_abs_gap_tolerance(abs_gap_tolerance)), CLOSING_CAP)


def start_points(initial_point=None, warm_start=None) -> list:
    """The start points a solve was given: possible incumbents before any search."""
    points = []
    if initial_point is not None:
        points.append(initial_point)
    if isinstance(warm_start, dict):
        if warm_start.get("x") is not None:
            points.append(warm_start["x"])
    elif warm_start is not None:
        # A form this module cannot read may still carry a point.
        points.append(None)
    return points


def _start_beats(model, point, bound, epsilon, maximize, evaluator) -> bool:
    """Whether ``point`` may price below ``bound - epsilon`` (above, if maximizing).

    ``bound`` and ``epsilon`` are exact.
    """
    try:
        from discopt.validation.feasibility import snap_integers

        if evaluator is None:
            from discopt._tape_nlp_evaluator import make_evaluator

            evaluator = make_evaluator(model)
        x = np.asarray(point, dtype=np.float64).ravel()
        values = [evaluator.evaluate_objective(x)]
        values.append(evaluator.evaluate_objective(snap_integers(model, x)))
    except Exception:  # noqa: BLE001 - an unpriced point may be an incumbent
        return True
    for value in values:
        value = float(value)
        if not math.isfinite(value):
            return True
        # ``evaluate_objective`` minimizes the negation of a maximization.
        difference = Fraction(-value if maximize else value) - bound
        if difference > epsilon if maximize else difference < -epsilon:
            return True
    return False


def starts_beat(model, starts, bound, *, evaluator=None) -> bool:
    """Whether a start point may price below a paid ``bound`` (above, if maximizing).

    A paid bound is refused when it exceeds any incumbent, so a start point
    that cannot be priced counts as beating it.
    """
    from discopt.modeling.core import ObjectiveSense

    maximize = model._objective.sense == ObjectiveSense.MAXIMIZE
    return any(
        _start_beats(model, p, Fraction(float(bound)), Fraction(0), maximize, evaluator)
        for p in starts
    )


def exact_optimum(
    model,
    x,
    bound,
    *,
    gap_tolerance,
    abs_gap_tolerance,
    exact=None,
    starts=(),
    evaluator=None,
):
    """Return ``(objective, bound)`` to publish as a proved optimum, or None.

    ``x`` is the stored witness, flat over ``model._variables``. ``bound`` is the
    binary64 bound in model units, already rounded outward from the proved value
    (down for a minimization, up for a maximization). ``exact`` is the proved
    value itself, in model units, when it differs from ``bound``: the witness
    must then lie within the closing gap of both, and start points are compared
    with ``exact``. The returned objective is
    the witness's native objective; the returned bound is ``bound``, moved onto
    the objective when native pricing lies a few units in the last place on its
    far side, so the pair is ordered. ``evaluator`` is the native evaluator of
    ``model`` to use; None selects the default one.
    """
    from discopt.modeling.core import ObjectiveSense
    from discopt.validation.feasibility import verify_point

    bound = float(bound)
    if not math.isfinite(bound):
        return None
    epsilon = closing_epsilon(abs_gap_tolerance)
    if not _within_tree_limit(model):
        return None
    check = verify_point(
        model, np.asarray(x, dtype=np.float64), with_objective=True, evaluator=evaluator
    )
    if not check.ok or check.objective is None or not math.isfinite(check.objective):
        return None
    objective = float(check.objective)
    maximize = model._objective.sense == ObjectiveSense.MAXIMIZE
    reference = Fraction(bound) if exact is None else Fraction(exact)
    if Fraction(bound) < reference if maximize else Fraction(bound) > reference:
        return None  # not rounded outward
    if any(abs(Fraction(objective) - end) > epsilon for end in (Fraction(bound), reference)):
        return None
    if any(_start_beats(model, p, reference, epsilon, maximize, evaluator) for p in starts):
        return None
    published = max(bound, objective) if maximize else min(bound, objective)
    from discopt.solver import _gap_values_converged, _resolve_abs_gap_tolerance

    upper, lower = (published, objective) if maximize else (objective, published)
    if not _gap_values_converged(
        upper, lower, float(gap_tolerance), _resolve_abs_gap_tolerance(abs_gap_tolerance)
    ):
        return None
    return objective, published
