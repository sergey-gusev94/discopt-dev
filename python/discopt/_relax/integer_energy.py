"""Exact infeasibility certificates from integer quadratic constraint rows.

For each cross coefficient d_ij, subtract the nonnegative square
|d_ij|/2 * (x_i + sign(d_ij)*x_j)**2.  If every remaining diagonal
coefficient is nonnegative, the residual separates into convex univariate
quadratics.  Their exact integer minima give a valid lower bound on the row.
A positive lower bound contradicts a row whose upper bound is zero.

The parser reads the original scalar expression DAG with rational arithmetic.
Unsupported expressions and fixed work limits decline without changing the
model. In particular, it never cancels an unsupported function under zero.

The exact test reads stored binary64 values, while the solver accepts points
within a tolerance. A row therefore proves infeasibility only if it misses every
integer point by more than a margin that covers the solver's tolerances there.
A positive lower bound inside that margin refuses: the row proves nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    IndexExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

_MAX_VARIABLES = 4096
_MAX_ROWS = 2048
_MAX_TERMS = 8192
_MAX_WORK = 100_000
_MAX_BITS = 256
#: The solver accepts a row violated by at most the larger of an absolute 1e-4
#: (``_check_constraint_feasibility``) and 1e-6 of the row's scale at the snapped
#: integer point (``verify_point``). The margin bounds that larger value by the sum
#: ``_ABSOLUTE + _RELATIVE * (1 + |constant| + |J x|)``. integer-quadratic uses
#: ``1e-4 * max(1, |rhs|, |J x|)`` instead, which is looser than either and would
#: refuse the rows this proof is for: ``ball_mk4_10`` misses by 1 where |J x| ~ 7500.
_ABSOLUTE_TOLERANCE = Fraction(1, 10_000)
_RELATIVE_TOLERANCE = Fraction(1, 1_000_000)
#: Distance from an integer at which the solver counts a coordinate as integral.
_INTEGRALITY_TOLERANCE = Fraction(1, 100_000)
#: Doubling covers floating-point rounding in the solver's own evaluation.
_MARGIN_FACTOR = 2
#: ``verify_point`` accepts a coordinate within ``1e-6 + 1e-4*|bound|`` of a bound.
_BOUND_ABSOLUTE = Fraction(1, 1_000_000)
_BOUND_RELATIVE = Fraction(1, 10_000)


def _integer_box(lower: float, upper: float) -> tuple:
    """The integers the solver may accept in ``[lower, upper]``, widened by its
    bound tolerance with the safety factor. Infinite ends stay infinite."""

    def widened(bound: float, direction: int):
        if not math.isfinite(bound):
            return bound
        exact = Fraction(bound)
        allowance = _MARGIN_FACTOR * (_BOUND_ABSOLUTE + _BOUND_RELATIVE * abs(exact))
        moved = exact + direction * allowance
        return math.floor(moved) if direction > 0 else math.ceil(moved)

    return widened(lower, -1), widened(upper, 1)


class _Decline(Exception):
    """An unsupported source expression or an exhausted exact-work allowance."""


@dataclass
class _Budget:
    remaining: int = _MAX_WORK

    def spend(self, count: int = 1) -> None:
        self.remaining -= count
        if self.remaining < 0:
            raise _Decline


def _checked(value: Fraction) -> Fraction:
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > _MAX_BITS:
        raise _Decline
    return value


def _number(value) -> Fraction:
    if np.ndim(value) != 0:
        raise _Decline
    number = float(value)
    if not math.isfinite(number):
        raise _Decline
    return _checked(Fraction(number))


def _add(left: dict, right: dict, budget: _Budget, sign: int = 1) -> dict:
    budget.spend(len(left) + len(right))
    result = left.copy()
    for monomial, coefficient in right.items():
        value = _checked(result.get(monomial, Fraction(0)) + sign * coefficient)
        if value:
            result[monomial] = value
        else:
            result.pop(monomial, None)
    if len(result) > _MAX_TERMS:
        raise _Decline
    return result


def _multiply(left: dict, right: dict, budget: _Budget) -> dict:
    budget.spend(len(left) * len(right))
    result = {}
    for lhs, a in left.items():
        for rhs, b in right.items():
            monomial = tuple(sorted(lhs + rhs))
            if len(monomial) > 2:
                raise _Decline
            value = _checked(result.get(monomial, Fraction(0)) + _checked(a * b))
            if value:
                result[monomial] = value
            else:
                result.pop(monomial, None)
    if len(result) > _MAX_TERMS:
        raise _Decline
    return result


def _polynomial(root, columns: dict, budget: _Budget) -> tuple[dict, dict]:
    """Expand a scalar degree-at-most-two DAG without recursive Python calls.

    Returns the exact polynomial and a magnitude polynomial, expanded with
    absolute values and no cancellation. At ``|x|`` the latter bounds every
    intermediate value of the solver's floating-point evaluation, such as the
    ``1e16`` in ``(q + 1e16) - 1e16``.
    """
    values = {}
    stack = [(root, False)]
    while stack:
        node, ready = stack.pop()
        key = id(node)
        if key in values:
            continue
        budget.spend()
        if isinstance(node, Variable):
            if node.shape != () or id(node) not in columns:
                raise _Decline
            single = {(columns[id(node)][0],): Fraction(1)}
            values[key] = (single, single)
            continue
        if type(node) is Constant:
            value = _number(node.value)
            values[key] = ({(): value}, {(): abs(value)}) if value else ({}, {})
            continue
        if type(node) is IndexExpression:
            base = node.base
            if not isinstance(base, Variable) or id(base) not in columns:
                raise _Decline
            index = node.index if isinstance(node.index, tuple) else (node.index,)
            if not all(
                isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))
                for i in index
            ):
                raise _Decline
            if len(index) != len(base.shape):
                raise _Decline
            # Negative indices have the normal Python meaning; slices and
            # broadcasting refuse rather than guessing a scalar identity.
            adjusted = tuple(int(i) + n if i < 0 else int(i) for i, n in zip(index, base.shape))
            if any(i < 0 or i >= n for i, n in zip(adjusted, base.shape)):
                raise _Decline
            offset = int(np.ravel_multi_index(adjusted, base.shape))
            single = {(columns[id(base)][0] + offset,): Fraction(1)}
            values[key] = (single, single)
            continue
        if type(node) is BinaryOp:
            children = (node.left, node.right)
        elif type(node) is UnaryOp and node.op == "neg":
            children = (node.operand,)
        elif type(node) is SumOverExpression:
            budget.spend(len(node.terms))
            children = tuple(node.terms)
        else:
            raise _Decline
        if not ready:
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(children) if id(child) not in values)
            continue
        if type(node) is UnaryOp:
            exact, size = values[id(node.operand)]
            values[key] = ({m: -v for m, v in exact.items()}, size)
        elif type(node) is SumOverExpression:
            result, magnitude = {}, {}
            for child in children:
                result = _add(result, values[id(child)][0], budget)
                magnitude = _add(magnitude, values[id(child)][1], budget)
            values[key] = (result, magnitude)
        else:
            (left, left_size), (right, right_size) = values[id(node.left)], values[id(node.right)]
            if node.op in ("+", "-"):
                result = _add(left, right, budget, 1 if node.op == "+" else -1)
                magnitude = _add(left_size, right_size, budget)
            elif node.op == "*":
                result = _multiply(left, right, budget)
                magnitude = _multiply(left_size, right_size, budget)
            elif node.op == "/" and len(right) == 1 and () in right:
                divisor = right[()]
                if not divisor:
                    raise _Decline
                budget.spend(2 * len(left))
                result = {m: _checked(v / divisor) for m, v in left.items()}
                magnitude = {m: _checked(v / abs(divisor)) for m, v in left_size.items()}
            elif node.op == "**" and right == {(): Fraction(2)}:
                result = _multiply(left, left, budget)
                magnitude = _multiply(left_size, left_size, budget)
            elif node.op == "**" and right == {(): Fraction(1)}:
                result, magnitude = left, left_size
            else:
                # In particular x**0 is not simplified: its input could have
                # a source-domain restriction even when the result is constant.
                raise _Decline
            values[key] = (result, magnitude)
    return values[id(root)]


def _integer_minimum(a: Fraction, b: Fraction, lower, upper) -> Fraction:
    """Minimum of a*t**2+b*t over the nonempty integer box, a >= 0."""
    if math.isnan(lower) or math.isnan(upper) or lower > upper:
        raise _Decline
    lo = math.ceil(lower) if math.isfinite(lower) else None
    hi = math.floor(upper) if math.isfinite(upper) else None
    if (lo is not None and hi is not None and lo > hi) or lower == math.inf or upper == -math.inf:
        raise _Decline
    if a < 0:
        raise _Decline
    if not a:
        if not b:
            return Fraction(0)
        endpoint = lo if b > 0 else hi
        if endpoint is None:
            raise _Decline
        return _checked(b * endpoint)
    center = _checked(-b / (2 * a))
    floor = center.numerator // center.denominator
    choices = (floor, floor + 1)

    def clamp(t):
        return (
            max(lo, t)
            if lo is not None and t < lo
            else min(hi, t)
            if hi is not None and t > hi
            else t
        )

    return min(_checked(a * clamp(t) ** 2 + b * clamp(t)) for t in choices)


def _lower_bound(polynomial: dict, domains: list, sign: int = 1) -> Fraction:
    diagonal = {}
    linear = {}
    constant = _checked(sign * polynomial.get((), Fraction(0)))
    for monomial, raw in polynomial.items():
        coefficient = sign * raw
        if len(monomial) == 1:
            linear[monomial[0]] = coefficient
        elif len(monomial) == 2:
            i, j = monomial
            if i == j:
                diagonal[i] = _checked(diagonal.get(i, Fraction(0)) + coefficient)
            else:
                weight = _checked(abs(coefficient) / 2)
                diagonal[i] = _checked(diagonal.get(i, Fraction(0)) - weight)
                diagonal[j] = _checked(diagonal.get(j, Fraction(0)) - weight)
    for i in diagonal.keys() | linear.keys():
        kind, lo, hi = domains[i]
        if kind not in (VarType.INTEGER, VarType.BINARY):
            raise _Decline
        # An integer just outside a bound may still be one the solver accepts.
        lo, hi = _integer_box(lo, hi)
        constant = _checked(
            constant
            + _integer_minimum(diagonal.get(i, Fraction(0)), linear.get(i, Fraction(0)), lo, hi)
        )
    return constant


def _margin(polynomial: dict, domains: list) -> dict:
    """A separable quadratic ``m0 + sum m_i x_i**2`` that bounds, at every point x,
    the solver's tolerance on the row plus how far the row moves for coordinates
    within the integrality tolerance of x.

    ``polynomial`` is the row's magnitude polynomial, so it bounds every term and
    intermediate value of the solver's evaluation. The tolerance is at most
    ``1e-4 + 1e-6 * (1 + |constant| + sum deg*|term(x)|)``. Floating-point rounding
    within the work cap is far below the ``1e-6`` share, and the factor 2 covers it.
    The row moves by ``|c| * eps`` for a linear term and by
    ``|c| * (eps*(|x_i|+|x_j|) + eps**2)`` for a product. Then
    ``2|x_i x_j| <= x_i**2 + x_j**2``, and ``|x_i| <= (x_i**2 + 1)/2``. A bounded
    variable with no square in the row uses the larger end of its widened integer
    box instead, which keeps its remainder linear. The result is returned as a
    polynomial to subtract from the row.
    """
    tolerance, eps = _RELATIVE_TOLERANCE, _INTEGRALITY_TOLERANCE
    out = {(): _ABSOLUTE_TOLERANCE + tolerance * (1 + abs(polynomial.get((), Fraction(0))))}

    def add(key, value):
        out[key] = _checked(out.get(key, Fraction(0)) + value)

    def absolute(i, weight):
        lo, hi = _integer_box(domains[i][1], domains[i][2])
        if (i, i) not in polynomial and math.isfinite(lo) and math.isfinite(hi):
            add((), weight * max(abs(lo), abs(hi)))
        else:  # weight * |x_i| <= weight * (x_i**2 + 1) / 2
            add((i, i), weight / 2)
            add((), weight / 2)

    for monomial, coefficient in polynomial.items():
        c = abs(coefficient)
        if len(monomial) == 1:
            absolute(monomial[0], tolerance * c)
            add((), c * eps)
        elif len(monomial) == 2:
            i, j = monomial
            add((i, i), tolerance * c)
            add((j, j), tolerance * c)
            absolute(i, c * eps)
            absolute(j, c * eps)
            add((), c * eps * eps)
    return {key: _checked(_MARGIN_FACTOR * value) for key, value in out.items()}


def find_infeasible_integer_energy_row(
    model, admitted: list | None = None
) -> tuple[int, Fraction] | None:
    """Return a row and an exact lower bound that clearly exceeds the margin, or decline.

    Only ordinary globally imposed scalar constraint rows are inspected. The
    objective and other constraints need no recognition: an impossible row
    already makes their intersection empty. Source coefficients are the exact
    values stored by the original binary64 expression graph. Only rows with a
    quadratic term are used. ``admitted`` gets an entry for the first such row
    whose lower bound could be computed.
    """
    if len(model._constraints) > _MAX_ROWS:
        return None
    columns = {}
    domains = []
    for variable in model._variables:
        if len(domains) + variable.size > _MAX_VARIABLES:
            return None
        columns[id(variable)] = (len(domains), variable)
        domains.extend(
            (variable.var_type, float(lo), float(hi))
            for lo, hi in zip(np.ravel(variable.lb), np.ravel(variable.ub))
        )
    budget = _Budget()
    for index, row in enumerate(model._constraints):
        if type(row) is not Constraint or row.rhs != 0 or row.sense not in ("<=", ">=", "=="):
            continue
        try:
            polynomial, magnitude = _polynomial(row.body, columns, budget)
        except _Decline:
            if budget.remaining < 0:
                return None
            continue
        if not any(len(m) == 2 for m in polynomial):
            continue
        signs = (1, -1) if row.sense == "==" else (1,) if row.sense == "<=" else (-1,)
        for sign in signs:
            try:
                lower = _lower_bound(polynomial, domains, sign)
                if admitted is not None and not admitted:
                    admitted.append(True)
                if lower <= 0:
                    continue
                # Subtract the margin, so the bound must hold with room to spare.
                adjusted = {m: _checked(sign * v) for m, v in polynomial.items()}
                budget.spend(len(polynomial))
                for monomial, value in _margin(magnitude, domains).items():
                    adjusted[monomial] = _checked(adjusted.get(monomial, Fraction(0)) - value)
                if _lower_bound(adjusted, domains) > 0:
                    return index, lower
            except _Decline:
                continue
    return None
