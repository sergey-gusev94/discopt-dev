"""Exact recomputation of affine rows whose like terms cancel (#2090).

Adding like terms in binary64 can change a coefficient without bound:
``2**53 * x + x - 2**53 * x`` has coefficient 1 and sums to 0 in floats. The row is
not only collected wrongly. Pointwise evaluation and derivatives round the same
way, so every consumer (presolve, the LP route, the NLP tape, the feasibility check)
sees a different row from the one written, and a solve can certify the wrong model.
No single collector can fix that, so the row itself is replaced.

A row is replaced only when a running float sum differs materially from the
correctly rounded exact sum (:func:`math.fsum`). All other rows keep their expression
object, so ordinary models solve exactly as before. In a replaced row, only the sums
that differ materially take their exact value. The others keep their running value,
so rounding noise never becomes a coefficient.

Not covered, and unchanged by this module, so these rows give the same result as if
it did not exist:

* an error below ``2**-40`` relative to the larger of the row's largest coefficient
  and 1, such as ``1e13 * y + ((t + x) - t) - x == 1e13``;
* a row with any nonlinear term, or one with a :class:`Parameter`;
* vector-valued rows, and rows past ``_PARTS_MAX_VISITS`` node visits;
* a ``dm.sum`` that broadcasts its operands, as in ``dm.sum(x + 1)``, including one
  that also cancels, as in ``dm.sum(t + x - t + 1)``;
* rows inside an indicator or a disjunction;
* :meth:`Model.to_nl` and other readers of a model that has not been solved;
* rounding in a product of constants, as in ``(1 + e) * ((1 - e) * x)``: each
  contribution is summed exactly, but is itself a rounded product.
"""

from __future__ import annotations

import bisect
import logging
import math
from typing import Optional

import numpy as np

from discopt._relax.problem_classifier import (
    _extract_linear_coefficients_sparse,
    _NotLinearError,
)
from discopt.modeling.core import (
    _MODEL_INIT_CACHES,
    Constant,
    Constraint,
    Expression,
    Model,
    SumOverExpression,
    _is_model_cache,
)

logger = logging.getLogger(__name__)

_CONSTANT = -1

#: Disagreement above this, relative to the row's scale, is cancellation. Without
#: cancellation a running sum of k terms is off by at most about ``k * 2**-53``, so a
#: long ordinary row is left alone. The threshold is far below any solver feasibility
#: tolerance. The scale is the largest exact coefficient, floored at 1: relative to
#: itself, a coefficient that is only rounding noise would always look cancelled, and
#: ``5.55e-17 * x <= 0`` from ``x/3 + x/3 + x/3 - x >= 0`` makes ``x >= 1`` infeasible.
#: The constant is left out, because a large right-hand side says nothing about how
#: much a wrong coefficient moves the row: ``-x + y == 1e13`` is not ``y == 1e13``.
_CANCELLATION_TOL = 2.0**-40


def _slot_expression(model: Model, offsets: list[int], slot: int) -> Expression:
    k = bisect.bisect_right(offsets, slot) - 1
    var = model._variables[k]
    if var.size == 1:
        return var
    return var[np.unravel_index(slot - offsets[k], var.shape)]


def _exact_affine_body(model: Model, expr: Expression, n: int) -> Optional[Expression]:
    """``expr`` as an exact canonical sum, or ``None`` if it needs no replacing."""
    parts: dict[int, list[float]] = {}
    try:
        terms, const = _extract_linear_coefficients_sparse(expr, model, n, parts=parts)
        exact = {key: math.fsum(values) for key, values in parts.items()}
    except (_NotLinearError, ArithmeticError, RecursionError, ValueError, TypeError, IndexError):
        # This check must never fail a solve. A row it cannot read stays as written:
        # a deep product overflows the stack, and fsum refuses inf - inf.
        return None

    largest = max((abs(exact.get(slot, value)) for slot, value in terms.items()), default=0.0)

    def cancelled(key: int) -> bool:
        running = const if key == _CONSTANT else terms[key]
        return abs(running - exact[key]) > _CANCELLATION_TOL * max(abs(exact[key]), largest, 1.0)

    flagged = {key for key in parts if cancelled(key)}
    if not flagged:
        return None

    offsets = [model._flat_var_offset(var) for var in model._variables]
    body: list[Expression] = []
    for slot in sorted(terms):
        coefficient = exact[slot] if slot in flagged else terms[slot]
        if coefficient != 0.0:
            body.append(Constant(coefficient) * _slot_expression(model, offsets, slot))
    constant = exact[_CONSTANT] if _CONSTANT in flagged else const
    if constant != 0.0 or not body:
        body.append(Constant(constant))
    return SumOverExpression(body) if len(body) > 1 else body[0]


def rewrite_cancelled_affine_rows(model: Model) -> int:
    """Replace, in place, the affine rows and objective that cancel in floats.

    Returns how many were replaced. Solving again finds nothing to do, because a
    replaced row touches each slot once. The row objects stay the same, so anything
    keyed on them still holds, except the caches built from the old bodies:
    ``evaluator_fingerprint`` identifies rows, not bodies, so those are dropped here.
    """
    n = sum(var.size for var in model._variables)
    replaced = 0
    for row in model._constraints:
        if type(row) is Constraint:
            body = _exact_affine_body(model, row.body, n)
            if body is not None:
                row.body = body
                replaced += 1
    objective = model._objective
    if objective is not None:
        body = _exact_affine_body(model, objective.expression, n)
        if body is not None:
            objective.expression = body
            replaced += 1
    if replaced:
        # A .nl source still holds the rows as written, so the native NLP route
        # must not read it.
        model.__dict__.pop("_source_nl_path", None)
        model.__dict__.pop("_source_nl_sha256", None)
        for key in list(model.__dict__):
            if _is_model_cache(key) and key not in _MODEL_INIT_CACHES:
                del model.__dict__[key]
        logger.warning(
            "%d affine row(s) lose accuracy to cancellation in floating point; "
            "using their exact coefficients.",
            replaced,
        )
    return replaced
