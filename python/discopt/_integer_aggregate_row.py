"""Exact integer intervals implied by a rank-one quadratic constraint row.

This optional presolver adds affine consequences and retains every source row.
It never supplies an objective bound, incumbent, or standalone solve result.
"""

from __future__ import annotations

import contextvars
import inspect
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce

import numpy as np

from discopt._flat_index import flat_index_in_shape
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    IndexExpression,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

_MAX_VARIABLES = 128
_MAX_TERMS = 10_000
_MAX_BITS = 2048
_MAX_WORK = 1_000_000
_MAX_DEPTH = 64
_EXACT_DOUBLE_INTEGER = 1 << 53
_ACTIVE = contextvars.ContextVar("discopt_integer_aggregate_row_active", default=frozenset())


class _Refusal(Exception):
    pass


class _Budget:
    def __init__(self, deadline=None):
        self.work = 0
        self.deadline = deadline

    def charge(self, count=1):
        self.work += count
        if self.work > _MAX_WORK or (
            self.deadline is not None and time.perf_counter() >= self.deadline
        ):
            raise _Refusal()

    def number(self, value):
        self.charge()
        if isinstance(value, Fraction):
            result = value
        elif isinstance(value, int):
            result = Fraction(value)
        else:
            value = float(value)
            if not math.isfinite(value):
                raise _Refusal()
            result = Fraction(value)
        if max(abs(result.numerator).bit_length(), result.denominator.bit_length()) > _MAX_BITS:
            raise _Refusal()
        return result

    def integer(self, value):
        self.number(value)
        return value


@dataclass(frozen=True)
class _Cut:
    # Coordinates retain the original variable and its flat element.
    coordinates: tuple
    weights: tuple[int, ...]
    lower: int
    upper: int


def _combine(target, key, value, budget):
    value = budget.number(target.get(key, Fraction(0)) + value)
    if value:
        target[key] = value
    else:
        target.pop(key, None)
    if len(target) > _MAX_TERMS:
        raise _Refusal()


def _product(left, right, budget):
    result = {}
    for lkey, lvalue in left.items():
        for rkey, rvalue in right.items():
            budget.charge()
            key = tuple(sorted(lkey + rkey))
            if len(key) > 2:
                raise _Refusal()
            _combine(result, key, budget.number(lvalue * rvalue), budget)
    return result


class _Capture:
    def __init__(self, variables, budget):
        self.variables = variables
        self.coordinates = {}
        self.budget = budget

    def coordinate(self, var, flat):
        entry = self.variables.get(id(var))
        if (
            entry is None
            or entry[1] is not var
            or var.var_type not in (VarType.BINARY, VarType.INTEGER)
        ):
            raise _Refusal()
        key = (entry[0], flat)
        self.coordinates[key] = (var, flat)
        if len(self.coordinates) > _MAX_VARIABLES:
            raise _Refusal()
        return {(key,): Fraction(1)}

    def polynomial(self, expr, depth=0):
        self.budget.charge()
        if depth > _MAX_DEPTH:
            raise _Refusal()
        if type(expr) is Constant:
            if expr.value.size != 1:
                raise _Refusal()
            return {(): self.budget.number(expr.value.flat[0])}
        if type(expr) is Variable:
            if expr.size != 1:
                raise _Refusal()
            return self.coordinate(expr, 0)
        if type(expr) is IndexExpression:
            if type(expr.base) is not Variable:
                raise _Refusal()
            flat = flat_index_in_shape(expr.index, tuple(expr.base.shape or ()))
            if flat is None:
                raise _Refusal()
            return self.coordinate(expr.base, flat)
        if type(expr) is UnaryOp and expr.op == "neg":
            child = self.polynomial(expr.operand, depth + 1)
            return {key: self.budget.number(-value) for key, value in child.items()}
        if type(expr) is SumOverExpression:
            result = {}
            for child in expr.terms:
                for key, value in self.polynomial(child, depth + 1).items():
                    _combine(result, key, value, self.budget)
            return result
        if type(expr) is SumExpression:
            # A whole integer variable array has an unambiguous scalar sum.
            if type(expr.operand) is Variable and expr.axis is None:
                result = {}
                for flat in range(expr.operand.size):
                    self.budget.charge()
                    result.update(self.coordinate(expr.operand, flat))
                return result
            if expr.axis is None and getattr(expr.operand, "_shape", None) in ((), (1,)):
                return self.polynomial(expr.operand, depth + 1)
            raise _Refusal()
        if type(expr) is not BinaryOp or expr.op not in ("+", "-", "*", "**"):
            raise _Refusal()
        # Both children are parsed before cancellation or an exponent zero.
        left = self.polynomial(expr.left, depth + 1)
        right = self.polynomial(expr.right, depth + 1)
        if expr.op in ("+", "-"):
            result = dict(left)
            sign = 1 if expr.op == "+" else -1
            for key, value in right.items():
                _combine(result, key, self.budget.number(sign * value), self.budget)
            return result
        if expr.op == "*":
            return _product(left, right, self.budget)
        if any(key for key in right):
            raise _Refusal()
        exponent = right.get((), Fraction(0))
        if exponent.denominator != 1 or exponent not in (0, 1, 2):
            raise _Refusal()
        result = {(): Fraction(1)}
        for _ in range(int(exponent)):
            result = _product(result, left, self.budget)
        return result


def _lcm(left, right, budget):
    return budget.integer(left // math.gcd(left, right) * right)


def _recognize(polynomial, coordinates, budget):
    keys = sorted({coordinate for term in polynomial for coordinate in term})
    if not keys or len(keys) > _MAX_VARIABLES:
        raise _Refusal()
    diagonal = {key: polynomial.get((key, key), Fraction(0)) for key in keys}
    pivot = next((key for key in keys if diagonal[key] > 0), None)
    if pivot is None:
        raise _Refusal()
    alpha = diagonal[pivot]

    def matrix(i, j):
        budget.charge()
        if i == j:
            return diagonal[i]
        return budget.number(polynomial.get(tuple(sorted((i, j))), Fraction(0)) / 2)

    ratios = {key: budget.number(matrix(pivot, key) / alpha) for key in keys}
    linear = polynomial.get((pivot,), Fraction(0))
    for i in keys:
        if polynomial.get((i,), Fraction(0)) != budget.number(linear * ratios[i]):
            raise _Refusal()
        for j in keys:
            if matrix(i, j) != budget.number(alpha * ratios[i] * ratios[j]):
                raise _Refusal()
    denominator = 1
    for value in ratios.values():
        denominator = _lcm(denominator, value.denominator, budget)
    weights = [budget.integer(int(ratios[key] * denominator)) for key in keys]
    divisor = reduce(math.gcd, (abs(weight) for weight in weights))
    weights = [weight // divisor for weight in weights]
    scale = Fraction(divisor, denominator)
    abc = [
        budget.number(alpha * scale * scale),
        budget.number(linear * scale),
        polynomial.get((), Fraction(0)),
    ]
    common = 1
    for value in abc:
        common = _lcm(common, value.denominator, budget)
    a, b, c = [budget.integer(int(value * common)) for value in abc]
    discriminant = budget.integer(b * b - 4 * a * c)
    if discriminant < 0:
        lower, upper = 1, 0
    else:
        root = math.isqrt(discriminant)
        # ceil(n/d) = -floor(-n/d), for positive denominator d.
        lower = -((b + root) // (2 * a))
        upper = (-b + root) // (2 * a)
    if any(abs(value) > _EXACT_DOUBLE_INTEGER for value in (*weights, lower, upper)):
        raise _Refusal()
    return _Cut(tuple(coordinates[key] for key in keys), tuple(weights), lower, upper)


def derive_rows(model, *, deadline=None):
    """Return affine cuts and bounded-recognition telemetry without mutation."""
    budget = _Budget(deadline)
    cuts = []
    stats = {"integer_aggregate_row/scanned": 0, "integer_aggregate_row/refused": 0}
    try:
        variables = {}
        for index, variable in enumerate(model._variables):
            budget.charge()
            variables[id(variable)] = (index, variable)
        for row in model._constraints:
            budget.charge()
            stats["integer_aggregate_row/scanned"] += 1
            if type(row) is not Constraint or row.sense not in ("<=", ">=", "==") or row.rhs != 0:
                stats["integer_aggregate_row/refused"] += 1
                continue
            try:
                capture = _Capture(variables, budget)
                polynomial = capture.polynomial(row.body)
                # Convex upper side; concave lower side. An equality can supply
                # either necessary sublevel side, while the equality is kept.
                signs = (1, -1) if row.sense == "==" else ((1,) if row.sense == "<=" else (-1,))
                before = len(cuts)
                for sign in signs:
                    signed = {key: budget.number(sign * value) for key, value in polynomial.items()}
                    try:
                        cut = _recognize(signed, capture.coordinates, budget)
                    except _Refusal:
                        continue
                    cuts.append(cut)
                if len(cuts) == before:
                    stats["integer_aggregate_row/refused"] += 1
            except _Refusal:
                stats["integer_aggregate_row/refused"] += 1
    except _Refusal:
        pass
    stats["integer_aggregate_row/work"] = budget.work
    stats["integer_aggregate_row/cuts"] = len(cuts)
    return cuts, stats


def _expression(cut):
    expression = Constant(0.0)
    for (var, flat), weight in zip(cut.coordinates, cut.weights):
        if weight:
            coordinate = var if var.size == 1 else var[np.unravel_index(flat, var.shape)]
            expression = expression + float(weight) * coordinate
    return expression


def solve_with_rows(fn, args, kwargs, *, started=None):
    """Apply implied rows inside solve_model's existing model ownership scope."""
    signature = inspect.signature(fn)
    bound = signature.bind(*args, **kwargs)
    request = dict(bound.arguments)
    for name, parameter in signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            request.update(bound.arguments.get(name, {}))
    model = bound.arguments.get("model", bound.arguments.get("self"))
    active = _ACTIVE.get()
    if (
        id(model) in active
        or request.get("sensitivity", False)
        or request.get("warm_start") is not None
        or request.get("presolve", True) is False
    ):
        return fn(*args, **kwargs)
    limit = bound.arguments.get("time_limit", 3600.0)
    if not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit < 0:
        return fn(*args, **kwargs)  # the owning validator reports invalid options
    started = time.perf_counter() if started is None else started
    cuts, stats = derive_rows(model, deadline=started + limit)
    applied = 0
    for cut in cuts:
        if time.perf_counter() >= started + limit:
            break
        if cut.lower > cut.upper:
            model._constraints.append(Constraint(Constant(1.0), "<=", name=None))
        else:
            expression = _expression(cut)
            if time.perf_counter() >= started + limit:
                break
            model._constraints.append(expression >= float(cut.lower))
            model._constraints.append(expression <= float(cut.upper))
        applied += 1
    stats["integer_aggregate_row/cuts"] = applied
    elapsed = time.perf_counter() - started
    bound.arguments["time_limit"] = max(0.0, limit - elapsed)
    token = _ACTIVE.set(active | {id(model)})
    try:
        if kwargs.get("highs_options") is not None and "highs_options" not in bound.kwargs:
            # The inner HiGHS scope reads this option by keyword. Keep a caller's
            # keyword when binding would otherwise turn it into a positional arg.
            forwarded = inspect.BoundArguments(signature, dict(bound.arguments))
            options = forwarded.arguments.pop("highs_options")
            result = fn(*forwarded.args, highs_options=options, **forwarded.kwargs)
        else:
            result = fn(*bound.args, **bound.kwargs)
    finally:
        _ACTIVE.reset(token)
    if result.wall_time:
        result.wall_time += elapsed
        result.python_time += elapsed
    else:
        result.wall_time = time.perf_counter() - started
        result.python_time = max(0.0, result.wall_time - result.rust_time)
    result.solver_stats = {**(result.solver_stats or {}), **stats}
    if applied:
        # Added rows have no original-row diagnostic attribution. Native global
        # bounds remain valid because every added row is an exact implication.
        for field in (
            "constraint_duals",
            "bound_duals_lower",
            "bound_duals_upper",
            "kkt",
            "infeasibility_certificate",
            "solve_report",
            "pounce_qp_iterate",
        ):
            if hasattr(result, field):
                setattr(result, field, None)
        result.solver_stats["integer_aggregate_row/diagnostics_withheld"] = 1
    return result
