"""Exact infeasibility certificates from integer quadratic constraint rows.

For each cross coefficient d_ij, subtract the nonnegative square
|d_ij|/2 * (x_i + sign(d_ij)*x_j)**2.  If every remaining diagonal
coefficient is nonnegative, the residual separates into convex univariate
quadratics.  Their exact integer minima give a valid lower bound on the row.
A positive lower bound contradicts a row whose upper bound is zero.

The parser reads the original scalar expression DAG with rational arithmetic.
Unsupported expressions and fixed work limits decline without changing the
model. In particular, it never cancels an unsupported function under zero.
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
# Exact infeasibility is stronger than the ordinary numerical row contract.
# Leave contradictions within the usual absolute feasibility tolerance to the
# ordinary solver, and keep scanning later rows for a larger contradiction.
_MIN_MARGIN = Fraction(1e-6)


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


def _polynomial(root, columns: dict, budget: _Budget) -> dict:
    """Expand a scalar degree-at-most-two DAG without recursive Python calls."""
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
            values[key] = {(columns[id(node)][0],): Fraction(1)}
            continue
        if type(node) is Constant:
            value = _number(node.value)
            values[key] = {(): value} if value else {}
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
            values[key] = {(columns[id(base)][0] + offset,): Fraction(1)}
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
            values[key] = {m: -v for m, v in values[id(node.operand)].items()}
        elif type(node) is SumOverExpression:
            result = {}
            for child in children:
                result = _add(result, values[id(child)], budget)
            values[key] = result
        else:
            left, right = values[id(node.left)], values[id(node.right)]
            if node.op in ("+", "-"):
                result = _add(left, right, budget, 1 if node.op == "+" else -1)
            elif node.op == "*":
                result = _multiply(left, right, budget)
            elif node.op == "/" and len(right) == 1 and () in right:
                divisor = right[()]
                if not divisor:
                    raise _Decline
                budget.spend(len(left))
                result = {m: _checked(v / divisor) for m, v in left.items()}
            elif node.op == "**" and right == {(): Fraction(2)}:
                result = _multiply(left, left, budget)
            elif node.op == "**" and right == {(): Fraction(1)}:
                result = left
            else:
                # In particular x**0 is not simplified: its input could have
                # a source-domain restriction even when the result is constant.
                raise _Decline
            values[key] = result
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
        constant = _checked(
            constant
            + _integer_minimum(diagonal.get(i, Fraction(0)), linear.get(i, Fraction(0)), lo, hi)
        )
    return constant


def find_infeasible_integer_energy_row(model) -> tuple[int, Fraction] | None:
    """Return an exact row lower bound greater than 1e-6, or decline.

    Only ordinary globally imposed scalar constraint rows are inspected. The
    objective and other constraints need no recognition: an impossible row
    already makes their intersection empty. Source coefficients are the exact
    values stored by the original binary64 expression graph.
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
            polynomial = _polynomial(row.body, columns, budget)
        except _Decline:
            if budget.remaining < 0:
                return None
            continue
        signs = (1, -1) if row.sense == "==" else (1,) if row.sense == "<=" else (-1,)
        for sign in signs:
            try:
                lower = _lower_bound(polynomial, domains, sign)
            except _Decline:
                continue
            if lower > _MIN_MARGIN:
                return index, lower
    return None
