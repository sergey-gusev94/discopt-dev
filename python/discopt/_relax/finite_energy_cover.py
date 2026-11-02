"""Exact finite covers for integer energy and binary balance models.

Unique coordinate minima and a strict alternative-energy gap can force one
integer point. Otherwise a low-energy circulation on a simple bipartite graph
can leave only the center and signed unit four-cycles. A complementary binary
route enumerates small cycle-rank balance flows through non-tree edge choices.

An integer circulation on a simple bipartite graph has either zero support,
one four-cycle with integer amplitude, or at least six support edges. An exact
diagonal energy budget below min(E6, 4*E4) therefore leaves only the center and
signed unit four-cycles. A separable objective admits an implicit exact minimum
using two distinct-column prefix minima. General quadratics use sparse cycle
increments and a bounded complete scan.

Only exact original scalar quadratic source is accepted. No partial scan or
unverified relaxed minimizer supplies an optimization certificate.

The exact tests read stored binary64 values, while the solver accepts points
within a tolerance, so ``0.1 + 0.2 <= 0.3`` is false here and true there. Every
test of a point has three outcomes. Satisfied exactly: the point may be
accepted. Violated by more than a margin that covers the solver's tolerances:
the point may be excluded. Anything in between: the whole attempt refuses and
changes nothing. A cover is built, and its thresholds are checked, with the
energy budget enlarged by that margin, and a balance row is used only if every
nonzero miss at an integer point clearly exceeds the margin.
"""

from __future__ import annotations

import bisect
import math
import time
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations

import numpy as np

from discopt.constants import SENTINEL_THRESHOLD
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    IndexExpression,
    ObjectiveSense,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

_MAX_VARIABLES = 256
_MAX_ROWS = 128
_MAX_TERMS = 4096
_MAX_OPERATIONS = 200_000
_MAX_BITS = 256
_MAX_EXPLICIT_POINTS = 2048
_MAX_BINARY_CHORDS = 8
_MAX_MIDPOINT_PAIRS = 32
#: Share of ``max(1, |rhs|, max|J x|)`` that ``_check_constraint_feasibility`` accepts.
_POINT_TOLERANCE = F(1, 10_000)
#: Distance from an integer at which the solver counts a coordinate as integral.
_INTEGRALITY_TOLERANCE = F(1, 100_000)
#: Doubling covers floating-point rounding in the solver's own evaluation.
_MARGIN_FACTOR = 2
#: A bound missed by at most this could still be rounded onto an integer: the
#: solver rounds an integer column's bounds with an absolute tolerance of 1e-5.
_BOUND_MARGIN = _MARGIN_FACTOR * (_POINT_TOLERANCE + _INTEGRALITY_TOLERANCE)


class _Decline(Exception):
    """The exact source or proof does not fit this finite-cover route."""


class _Refuse(Exception):
    """A point is inside the solver's tolerance, so no route may finish the attempt."""


@dataclass
class _Work:
    deadline: float
    remaining: int = _MAX_OPERATIONS
    calls: int = 0

    def charge(self, amount: int = 1) -> None:
        self.remaining -= amount
        self.calls += 1
        if self.remaining < 0 or self.calls % 32 == 0 and time.perf_counter() >= self.deadline:
            raise _Decline

    def finish(self) -> None:
        if self.remaining < 0 or time.perf_counter() >= self.deadline:
            raise _Decline


def _exact(value) -> F:
    if np.ndim(value) != 0:
        raise _Decline
    number = float(value)
    if not math.isfinite(number):
        raise _Decline
    return _check(F(number))


def _check(value: F) -> F:
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > _MAX_BITS:
        raise _Decline
    return value


def _checked_sum(values, work: _Work) -> F:
    total = F(0)
    for value in values:
        work.charge()
        total = _check(total + value)
    return total


def _sum_polys(left: dict, right: dict, work: _Work, factor: F = F(1)) -> dict:
    work.charge(len(left) + len(right))
    result = left.copy()
    for monomial, value in right.items():
        updated = _check(result.get(monomial, F(0)) + _check(factor * value))
        if updated:
            result[monomial] = updated
        else:
            result.pop(monomial, None)
    if len(result) > _MAX_TERMS:
        raise _Decline
    return result


def _product(left: dict, right: dict, work: _Work) -> dict:
    work.charge(len(left) * len(right))
    result = {}
    for first, a in left.items():
        for second, b in right.items():
            monomial = tuple(sorted(first + second))
            if len(monomial) > 2:
                raise _Decline
            value = _check(result.get(monomial, F(0)) + _check(a * b))
            if value:
                result[monomial] = value
            else:
                result.pop(monomial, None)
    if len(result) > _MAX_TERMS:
        raise _Decline
    return result


class _Source:
    """One bounded, memoized exact capture of every original source root."""

    def __init__(self, model, work: _Work):
        if (
            len(model._constraints) > _MAX_ROWS
            or len(model._variables) > _MAX_VARIABLES
            or model._objective is None
        ):
            raise _Decline
        if any(
            getattr(model, name, None)
            for name in (
                "_builder_linear_blocks",
                "_builder_linear_objective",
                "_builder_quadratic_objective",
                "_complementarities",
                "_atan2_preconditions",
                "_piecewise_domains",
                "_ro_sign_preconditions",
                "_gdp_factory_disjunctions",
                "_gdp_factory_disjuncts",
            )
        ):
            raise _Decline
        self.work = work
        self.columns = {}
        self.bounds = []
        self.types = []
        self.memo = {}
        self.variables = tuple(model._variables)
        self.constraints = tuple(model._constraints)
        self.objective = model._objective
        for variable in self.variables:
            work.charge(variable.size)
            offset = len(self.bounds)
            if offset + variable.size > _MAX_VARIABLES:
                raise _Decline
            self.columns[id(variable)] = offset
            self.bounds.extend(
                (float(lower), float(upper))
                for lower, upper in zip(np.ravel(variable.lb), np.ravel(variable.ub))
            )
            self.types.extend([variable.var_type] * variable.size)
        # Every route needs integer independent coordinates. Refuse impossible
        # type/domain layouts before walking any expression DAG, while keeping
        # exactly fixed continuous coordinates and one free objective carrier.
        continuous = [
            i
            for i, (kind, (lower, upper)) in enumerate(zip(self.types, self.bounds))
            if kind not in (VarType.INTEGER, VarType.BINARY)
            and not (lower == upper and math.isfinite(lower))
        ]
        if len(continuous) > 1 or (
            continuous and self.bounds[continuous[0]] != (-math.inf, math.inf)
        ):
            raise _Decline
        self.obj = self.polynomial(self.objective.expression)
        self.rows = []
        for row in self.constraints:
            if type(row) is not Constraint or row.rhs != 0 or row.sense not in ("<=", ">=", "=="):
                raise _Decline
            self.rows.append((self.polynomial(row.body), row.sense))
        self.minimize = self.objective.sense == ObjectiveSense.MINIMIZE
        if self.objective.sense not in (ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE):
            raise _Decline

    def polynomial(self, root) -> dict:
        stack = [(root, False)]
        while stack:
            node, ready = stack.pop()
            key = id(node)
            if key in self.memo:
                continue
            self.work.charge()
            if isinstance(node, Variable):
                if node.shape != () or key not in self.columns:
                    raise _Decline
                self.memo[key] = {(self.columns[key],): F(1)}
                continue
            if type(node) is Constant:
                value = _exact(node.value)
                self.memo[key] = {(): value} if value else {}
                continue
            if type(node) is IndexExpression:
                variable = node.base
                if not isinstance(variable, Variable) or id(variable) not in self.columns:
                    raise _Decline
                index = node.index if isinstance(node.index, tuple) else (node.index,)
                if len(index) != len(variable.shape) or any(
                    not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
                    for i in index
                ):
                    raise _Decline
                index = tuple(
                    int(i) + size if i < 0 else int(i) for i, size in zip(index, variable.shape)
                )
                if any(i < 0 or i >= size for i, size in zip(index, variable.shape)):
                    raise _Decline
                column = self.columns[id(variable)] + int(
                    np.ravel_multi_index(index, variable.shape)
                )
                self.memo[key] = {(column,): F(1)}
                continue
            if type(node) is BinaryOp:
                children = (node.left, node.right)
            elif type(node) is UnaryOp and node.op == "neg":
                children = (node.operand,)
            elif type(node) is SumOverExpression:
                self.work.charge(len(node.terms))
                children = tuple(node.terms)
            else:
                raise _Decline
            if not ready:
                stack.append((node, True))
                stack.extend(
                    (child, False) for child in reversed(children) if id(child) not in self.memo
                )
                continue
            if type(node) is UnaryOp:
                self.work.charge(len(self.memo[id(node.operand)]))
                result = {m: -v for m, v in self.memo[id(node.operand)].items()}
            elif type(node) is SumOverExpression:
                result = {}
                for child in children:
                    result = _sum_polys(result, self.memo[id(child)], self.work)
            else:
                left = self.memo[id(node.left)]
                right = self.memo[id(node.right)]
                if node.op in ("+", "-"):
                    result = _sum_polys(left, right, self.work, F(1 if node.op == "+" else -1))
                elif node.op == "*":
                    result = _product(left, right, self.work)
                elif node.op == "/" and len(right) == 1 and () in right:
                    divisor = right[()]
                    self.work.charge(len(left))
                    result = {m: _check(v / divisor) for m, v in left.items()}
                elif node.op == "**" and right == {(): F(2)}:
                    result = _product(left, left, self.work)
                elif node.op == "**" and right == {(): F(1)}:
                    result = left
                elif node.op == "**" and not right:
                    # Both children have already been parsed, so no undefined
                    # source operand can disappear behind this zero power.
                    result = {(): F(1)}
                else:
                    raise _Decline
            self.memo[key] = result
        return self.memo[id(root)]

    def unchanged(self, model) -> bool:
        """Recheck every current source semantic within the same proof budget."""
        fresh = _Source(model, self.work)
        self.work.charge(
            len(self.bounds)
            + len(self.obj)
            + len(self.rows)
            + sum(len(poly) for poly, _ in self.rows)
        )
        return (
            tuple(map(id, model._variables)) == tuple(map(id, self.variables))
            and self.bounds == fresh.bounds
            and self.types == fresh.types
            and self.obj == fresh.obj
            and self.rows == fresh.rows
            and self.minimize == fresh.minimize
        )


def _evaluate(poly: dict, point: dict, work: _Work) -> F:
    work.charge(len(poly))
    value = F(0)
    for monomial, coefficient in poly.items():
        term = coefficient
        for column in monomial:
            term = _check(term * point[column])
        value = _check(value + term)
    return value


def _margin(poly: dict, magnitudes: dict, work: _Work) -> F | None:
    """A larger violation means the solver rejects the point too; None if unbounded.

    ``magnitudes`` holds the largest ``|x_i|`` being judged, for every column. The
    margin covers the solver's scaled tolerance there, and how far the row can move
    for a coordinate within the integrality tolerance.
    """
    work.charge(len(poly))
    largest = F(1)
    jacobian_times_point = moved = F(0)
    for monomial, coefficient in poly.items():
        term = near = abs(coefficient)
        for column in monomial:
            magnitude = magnitudes.get(column)
            if magnitude is None:
                return None
            term *= magnitude
            near *= magnitude + _INTEGRALITY_TOLERANCE
        if monomial:
            jacobian_times_point += len(monomial) * term
        else:
            largest = max(largest, term)
        moved += near - term
    return _MARGIN_FACTOR * (_POINT_TOLERANCE * max(largest, jacobian_times_point) + moved)


@dataclass(frozen=True)
class _RowMargin:
    """What a row's margin can be, away from any one point.

    ``box`` bounds it over the whole box, None if the box is unbounded. For a row
    separable in the active columns, it is also at most
    ``base + sum(quadratic[i] * x_i**2 + linear[i] * |x_i|)``, so its growth can be
    charged to the same coordinates as the row's own growth. ``base`` is None otherwise.
    """

    box: F | None
    base: F | None = None
    quadratic: dict | None = None
    linear: dict | None = None

    def at(self, point: dict) -> F:
        return self.base + sum(
            self.quadratic.get(i, F(0)) * value * value + self.linear.get(i, F(0)) * abs(value)
            for i, value in point.items()
        )


def _row_margin(poly: dict, fixed: dict, magnitudes: dict, work: _Work) -> _RowMargin:
    work.charge(len(poly))
    box = _margin(poly, magnitudes, work)
    scale = F(1)
    fixed_jacobian = F(0)
    base = F(0)
    quadratic: dict = {}
    linear: dict = {}
    for monomial, coefficient in poly.items():
        magnitude = abs(coefficient)
        near = abs(coefficient)
        free = []
        for column in monomial:
            if column in fixed:
                magnitude *= abs(fixed[column])
                near *= abs(fixed[column]) + _INTEGRALITY_TOLERANCE
            else:
                free.append(column)
        if not free:
            if monomial:
                fixed_jacobian += len(monomial) * magnitude
            else:
                scale = max(scale, magnitude)
            base += _MARGIN_FACTOR * (near - magnitude)
        elif len(free) == 1:
            i = free[0]
            linear[i] = linear.get(i, F(0)) + _MARGIN_FACTOR * (
                _POINT_TOLERANCE * len(monomial) * magnitude + near - magnitude
            )
            base += _MARGIN_FACTOR * _INTEGRALITY_TOLERANCE * near
        elif len(free) == 2 and free[0] == free[1]:
            i = free[0]
            quadratic[i] = (
                quadratic.get(i, F(0)) + _MARGIN_FACTOR * _POINT_TOLERANCE * 2 * magnitude
            )
            linear[i] = (
                linear.get(i, F(0)) + _MARGIN_FACTOR * 2 * _INTEGRALITY_TOLERANCE * magnitude
            )
            base += _MARGIN_FACTOR * _INTEGRALITY_TOLERANCE**2 * magnitude
        else:
            return _RowMargin(box)
    base += _MARGIN_FACTOR * _POINT_TOLERANCE * max(scale, fixed_jacobian)
    return _RowMargin(box, base, quadratic, linear)


def _mean_margin(first: _RowMargin, second: _RowMargin) -> _RowMargin:
    """A point accepted on both rows is within the mean of their margins on their mean."""

    def mean(left, right):
        return {i: (left.get(i, F(0)) + right.get(i, F(0))) / 2 for i in left.keys() | right.keys()}

    return _RowMargin(
        None,
        (first.base + second.base) / 2,
        mean(first.quadratic, second.quadratic),
        mean(first.linear, second.linear),
    )


def _common_divisor(poly: dict) -> F:
    """At an integer point, the row's value is a multiple of this."""
    scale = math.lcm(*(coefficient.denominator for coefficient in poly.values()))
    return F(
        math.gcd(*(int(coefficient * scale) for coefficient in poly.values())),
        scale,
    )


def _clearly_separated(poly: dict, margin: F | None) -> bool:
    """Every integer point either satisfies this equality exactly or clearly misses it."""
    return margin is not None and _common_divisor(poly) > margin


def _substitute_fixed(poly: dict, fixed: dict, work: _Work) -> dict:
    work.charge(len(poly))
    result = {}
    for monomial, coefficient in poly.items():
        retained = []
        for column in monomial:
            if column in fixed:
                coefficient = _check(coefficient * fixed[column])
            else:
                retained.append(column)
        key = tuple(retained)
        value = _check(result.get(key, F(0)) + coefficient)
        if value:
            result[key] = value
        else:
            result.pop(key, None)
    return result


@dataclass
class _Model:
    source: _Source
    objective: dict
    rows: list
    active: list
    fixed: dict
    carrier: tuple | None

    def original_point(self, active_point: dict, work: _Work) -> dict:
        point = {**self.fixed, **active_point}
        if self.carrier is not None:
            column, coefficient, remainder = self.carrier
            point[column] = _check(-_evaluate(remainder, point, work) / coefficient)
        return point


def _prepare(source: _Source, work: _Work) -> _Model:
    fixed = {}
    active = []
    continuous = []
    for i, (kind, (lower, upper)) in enumerate(zip(source.types, source.bounds)):
        if math.isnan(lower) or math.isnan(upper) or lower > upper:
            raise _Decline
        if kind == VarType.BINARY and (lower < 0 or upper > 1):
            raise _Decline
        if lower == upper and math.isfinite(lower):
            fixed[i] = _exact(lower)
            if kind in (VarType.INTEGER, VarType.BINARY) and fixed[i].denominator != 1:
                raise _Decline
        elif kind in (VarType.INTEGER, VarType.BINARY):
            lo = math.ceil(lower) if math.isfinite(lower) else None
            hi = math.floor(upper) if math.isfinite(upper) else None
            # An integer just outside a bound may still be one the solver accepts.
            if (lo is not None and F(lower) - (lo - 1) <= _BOUND_MARGIN) or (
                hi is not None and (hi + 1) - F(upper) <= _BOUND_MARGIN
            ):
                raise _Refuse
            if lo is not None and hi is not None and lo == hi:
                fixed[i] = _check(F(lo))
            else:
                active.append(i)
        else:
            continuous.append(i)
    objective = _substitute_fixed(source.obj, fixed, work)
    magnitudes = {
        i: abs(fixed[i]) if i in fixed else F(max(abs(lower), abs(upper)))
        for i, (lower, upper) in enumerate(source.bounds)
        if i in fixed or (math.isfinite(lower) and math.isfinite(upper))
    }
    rows = [
        (_substitute_fixed(poly, fixed, work), sense, _row_margin(poly, fixed, magnitudes, work))
        for poly, sense in source.rows
    ]
    carrier = None
    if continuous:
        column = continuous[0]
        if not objective.get((column,)) or any(
            column in monomial and monomial != (column,) for monomial in objective
        ):
            raise _Decline
        appearances = [
            index for index, (poly, _, _) in enumerate(rows) if any(column in m for m in poly)
        ]
        if len(appearances) != 1:
            raise _Decline
        index = appearances[0]
        poly, sense, _ = rows[index]
        if not poly.get((column,)) or any(column in m and m != (column,) for m in poly):
            raise _Decline
        coefficient = poly[(column,)]
        ratio = _check((1 if source.minimize else -1) * objective[(column,)] / coefficient)
        if sense != "==" and not (sense == "<=" and ratio < 0 or sense == ">=" and ratio > 0):
            raise _Decline
        remainder = {m: value for m, value in poly.items() if m != (column,)}
        objective = _sum_polys(
            {m: value for m, value in objective.items() if m != (column,)},
            remainder,
            work,
            _check(-objective[(column,)] / coefficient),
        )
        carrier = (column, coefficient, remainder)
        rows = [row for j, row in enumerate(rows) if j != index]
    if not active:
        raise _Decline
    sign = F(1 if source.minimize else -1)
    objective = {m: _check(sign * value) for m, value in objective.items()}
    return _Model(source, objective, rows, active, fixed, carrier)


def _integer_minimum_and_gap(a: F, b: F, lower: float, upper: float, work: _Work):
    """Unique bounded integer minimum of a*t**2+b*t, and its alternative gap."""
    work.charge(12)
    if a <= 0 or math.isnan(lower) or math.isnan(upper):
        raise _Decline
    lo = math.ceil(lower) if math.isfinite(lower) else None
    hi = math.floor(upper) if math.isfinite(upper) else None
    if lower == math.inf or upper == -math.inf or lo is not None and hi is not None and lo > hi:
        raise _Decline
    vertex = _check(-b / (2 * a))
    floor = vertex.numerator // vertex.denominator

    def clamp(t):
        if lo is not None:
            t = max(t, lo)
        if hi is not None:
            t = min(t, hi)
        return t

    def value(t):
        integer = _check(F(t))
        return _check(a * integer * integer + b * integer)

    candidates = {clamp(floor), clamp(floor + 1)}
    ordered = sorted((value(t), t) for t in candidates)
    minimum, point = ordered[0]
    if len(ordered) == 2 and ordered[1][0] == minimum:
        raise _Decline
    alternatives = [
        _check(value(t) - minimum)
        for t in (point - 1, point + 1)
        if (lo is None or t >= lo) and (hi is None or t <= hi)
    ]
    gap = min(alternatives) if alternatives else None
    if gap is not None and gap <= 0:
        raise _Decline
    return F(point), minimum, gap


def _clear_gap(a: F, b: F, quadratic: F, linear: F, point: F, bounds, work: _Work) -> F | None:
    """The smallest rise of a*t**2+b*t away from ``point``, less the margin's growth at t."""
    work.charge(16)
    curvature = a - quadratic
    if curvature <= 0:
        raise _Decline
    lower, upper = bounds
    lo = math.ceil(lower) if math.isfinite(lower) else None
    hi = math.floor(upper) if math.isfinite(upper) else None

    def clamp(t):
        if lo is not None:
            t = max(t, lo)
        if hi is not None:
            t = min(t, hi)
        return t

    # Both sides of zero are convex, so each one's minimum is next to its vertex, at
    # the edge of its range, or, if that is ``point`` itself, next to ``point``.
    candidates = {clamp(0), point - 1, point + 1}
    for slope in (b - linear, b + linear):
        vertex = _check(-slope / (2 * curvature))
        floor = vertex.numerator // vertex.denominator
        candidates.update((clamp(floor), clamp(floor + 1)))
    base = a * point * point + b * point
    gaps = [
        _check(a * t * t + b * t - quadratic * t * t - linear * abs(t) - base)
        for t in candidates
        if t != point and (lo is None or t >= lo) and (hi is None or t <= hi)
    ]
    return min(gaps) if gaps else None


def _unique_energy_minimum(model: _Model, work: _Work, energy_rows=None):
    """The zero-deviation cover from a strict integer alternative-energy gap."""
    for raw, sense, margin in model.rows if energy_rows is None else energy_rows:
        if margin.base is None:
            continue
        orientations = (1, -1) if sense == "==" else (1,) if sense == "<=" else (-1,)
        for orientation in orientations:
            work.charge(len(raw) + len(model.active))
            q = {m: orientation * value for m, value in raw.items()}
            if any(len(m) == 2 and m[0] != m[1] for m in q):
                continue
            if any(q.get((i, i), F(0)) <= 0 for i in model.active):
                continue
            try:
                minima = {
                    i: _integer_minimum_and_gap(
                        q[(i, i)], q.get((i,), F(0)), *model.source.bounds[i], work
                    )
                    for i in model.active
                }
            except _Decline:
                work.finish()
                continue
            point = {i: value[0] for i, value in minima.items()}
            minimum = _evaluate(q, point, work)
            if minimum > 0:
                continue
            # Away from the point, every moved coordinate raises the row by more than
            # it raises the margin, so the point is forced if the smallest such rise
            # exceeds the budget the point leaves, enlarged by its margin.
            try:
                gaps = [
                    _clear_gap(
                        q[(i, i)],
                        q.get((i,), F(0)),
                        margin.quadratic.get(i, F(0)),
                        margin.linear.get(i, F(0)),
                        point[i],
                        model.source.bounds[i],
                        work,
                    )
                    for i in model.active
                ]
            except _Decline:
                work.finish()
                continue
            budget = _check(-minimum + margin.at(point))
            if all(gap is None or budget < gap for gap in gaps):
                if _feasible(model, point, work):
                    return point, _evaluate(model.objective, point, work)
    raise _Decline


@dataclass
class _Graph:
    balances: list
    edge: dict
    neighbors: dict
    first: list
    second: list


def _balance_graph(model: _Model, work: _Work) -> _Graph:
    balances = []
    incidence = {i: [] for i in model.active}
    for poly, sense, margin in model.rows:
        if sense != "==" or any(len(m) > 1 for m in poly):
            continue
        linear = {m[0]: coefficient for m, coefficient in poly.items() if len(m) == 1}
        if not linear:
            continue
        coefficient = next(iter(linear.values()))
        if any(value != coefficient for value in linear.values()):
            continue
        if not _clearly_separated(poly, margin.box):
            raise _Decline
        vertex = len(balances)
        rhs = _check(-poly.get((), F(0)) / coefficient)
        balances.append((linear.keys(), rhs))
        for column in linear:
            if column not in incidence:
                raise _Decline
            incidence[column].append(vertex)
    if len(balances) < 2 or any(len(vertices) != 2 for vertices in incidence.values()):
        raise _Decline
    neighbors = {i: {} for i in range(len(balances))}
    edge = {}
    for column, (u, v) in incidence.items():
        work.charge()
        if u == v or v in neighbors[u]:
            raise _Decline
        neighbors[u][v] = column
        neighbors[v][u] = column
    color = {}
    for start in neighbors:
        if start in color:
            continue
        color[start] = 0
        stack = [start]
        while stack:
            u = stack.pop()
            for v in neighbors[u]:
                if v in color:
                    if color[v] == color[u]:
                        raise _Decline
                else:
                    color[v] = 1 - color[u]
                    stack.append(v)
    first = [v for v in neighbors if color[v] == 0]
    second = [v for v in neighbors if color[v] == 1]
    if len(first) > len(second):
        first, second = second, first
    for u in first:
        for v, column in neighbors[u].items():
            edge[column] = (u, v)
    return _Graph(balances, edge, neighbors, first, second)


def _in_bounds(source: _Source, point: dict) -> bool:
    return all(source.bounds[i][0] <= value <= source.bounds[i][1] for i, value in point.items())


def _has_potentials(graph: _Graph, values: dict, work: _Work) -> bool:
    potential = {}
    for start in graph.neighbors:
        if start in potential:
            continue
        potential[start] = F(0)
        stack = [start]
        while stack:
            u = stack.pop()
            for v, column in graph.neighbors[u].items():
                work.charge()
                proposed = _check(values[column] - potential[u])
                if v in potential:
                    if potential[v] != proposed:
                        return False
                else:
                    potential[v] = proposed
                    stack.append(v)
    return True


def _energy_center(model: _Model, graph: _Graph, work: _Work, energy_rows=None):
    for raw, sense, margin in model.rows if energy_rows is None else energy_rows:
        if margin.base is None:
            continue
        orientations = (1, -1) if sense == "==" else (1,) if sense == "<=" else (-1,)
        for orientation in orientations:
            work.charge(len(raw) + len(model.active))
            q = {m: orientation * value for m, value in raw.items()}
            if any(len(m) == 2 and m[0] != m[1] for m in q):
                continue
            weights = {i: q.get((i, i), F(0)) for i in model.active}
            if any(w <= 0 for w in weights.values()):
                continue
            centers = []
            stationary = {i: _check(-q.get((i,), F(0)) / (2 * weights[i])) for i in model.active}
            if all(value.denominator == 1 for value in stationary.values()):
                centers.append(stationary)
            if all(math.isfinite(bound) for i in model.active for bound in model.source.bounds[i]):
                midpoint = {
                    i: _check(
                        F(
                            (
                                math.ceil(model.source.bounds[i][0])
                                + math.floor(model.source.bounds[i][1])
                            )
                            // 2
                        )
                    )
                    for i in model.active
                }
                if midpoint not in centers:
                    centers.append(midpoint)
            for center in centers:
                if not _in_bounds(model.source, center):
                    continue
                if any(
                    _checked_sum((center[i] for i in columns), work) != rhs
                    for columns, rhs in graph.balances
                ):
                    continue
                gradient = {
                    i: _check(2 * weights[i] * center[i] + q.get((i,), F(0))) for i in model.active
                }
                if not _has_potentials(graph, gradient, work):
                    continue
                budget = -_evaluate(q, center, work)
                if budget < 0:
                    continue
                # The cover must hold every point the solver accepts, so the budget
                # it is built with is the one its thresholds are checked with. At an
                # integer move h, the margin grows by at most this share of h_i**2.
                budget = _check(budget + margin.at(center))
                effective = {
                    i: _check(
                        weights[i]
                        - margin.quadratic.get(i, F(0)) * (2 * abs(center[i]) + 1)
                        - margin.linear.get(i, F(0))
                    )
                    for i in model.active
                }
                if any(w <= 0 for w in effective.values()):
                    continue
                sorted_weights = sorted(effective.values())
                e4 = _checked_sum(sorted_weights[:4], work) if len(effective) >= 4 else None
                e6 = _checked_sum(sorted_weights[:6], work) if len(effective) >= 6 else None
                if (e4 is None or budget < 4 * e4) and (e6 is None or budget < e6):
                    return center, effective, budget
    raise _Decline


def _gradient(poly: dict, center: dict, work: _Work) -> dict:
    gradient = {i: poly.get((i,), F(0)) for i in center}
    work.charge(len(poly))
    for monomial, coefficient in poly.items():
        if len(monomial) == 2:
            i, j = monomial
            gradient[i] = _check(gradient[i] + coefficient * center[j])
            gradient[j] = _check(gradient[j] + coefficient * center[i])
    return gradient


def _change(poly: dict, gradient: dict, direction: dict, work: _Work) -> F:
    work.charge(14)
    value = F(0)
    for i, step in direction.items():
        value = _check(value + gradient[i] * step + poly.get((i, i), F(0)) * step * step)
    for i, j in combinations(sorted(direction), 2):
        value = _check(value + poly.get((i, j), F(0)) * direction[i] * direction[j])
    return value


def _rectangles(graph: _Graph):
    for u, v in combinations(graph.first, 2):
        common = sorted(graph.neighbors[u].keys() & graph.neighbors[v].keys())
        yield u, v, common


def _direction(graph: _Graph, u: int, v: int, k: int, ell: int) -> dict:
    return {
        graph.neighbors[u][k]: 1,
        graph.neighbors[v][k]: -1,
        graph.neighbors[u][ell]: -1,
        graph.neighbors[v][ell]: 1,
    }


def _point(center: dict, direction: dict, work: _Work) -> dict:
    work.charge(len(center))
    return {i: _check(value + direction.get(i, 0)) for i, value in center.items()}


def _feasible(model: _Model, point: dict, work: _Work) -> bool:
    """True if the point holds exactly, False if clearly not; otherwise refuse."""
    original = model.original_point(point, work)
    undecided = False
    for i, value in original.items():
        for bound, direction in zip(model.source.bounds[i], (1, -1)):
            if not math.isfinite(bound):
                continue
            miss = direction * (F(bound) - value)
            if miss > 0:
                if miss > _BOUND_MARGIN * max(1, abs(F(bound))):
                    return False
                undecided = True
    magnitudes = {i: abs(value) for i, value in original.items()}
    for poly, sense in model.source.rows:
        value = _evaluate(poly, original, work)
        violation = value if sense == "<=" else -value if sense == ">=" else abs(value)
        if violation <= 0:
            continue
        if violation > _margin(poly, magnitudes, work):
            return False
        undecided = True
    if undecided:
        raise _Refuse
    return True


def _implicit_minimum(
    model: _Model, graph: _Graph, center: dict, weights: dict, budget: F, work: _Work
):
    if any(len(m) == 2 and m[0] != m[1] for m in model.objective):
        raise _Decline
    base = _evaluate(model.objective, center, work)
    gradient = _gradient(model.objective, center, work)
    delta = {}
    for i in center:
        a = model.objective.get((i, i), F(0))
        lower, upper = model.source.bounds[i]
        for sign in (1, -1):
            if lower <= center[i] + sign <= upper:
                delta[i, sign] = _check(a + sign * gradient[i])
    best = base
    selected = {}
    for u, v, common in _rectangles(graph):
        left = []
        right = []
        for column in common:
            work.charge()
            i, j = graph.neighbors[u][column], graph.neighbors[v][column]
            energy = _check(weights[i] + weights[j])
            if (i, 1) in delta and (j, -1) in delta:
                left.append((column, energy, _check(delta[i, 1] + delta[j, -1])))
            if (i, -1) in delta and (j, 1) in delta:
                right.append((energy, _check(delta[i, -1] + delta[j, 1]), column))
        right.sort()
        energies = [item[0] for item in right]
        prefix = []
        cheapest = []
        for energy, value, column in right:
            work.charge()
            cheapest = sorted(cheapest + [(value, column)])[:2]
            prefix.append(tuple(cheapest))
        for column, energy, value in left:
            work.charge()
            end = bisect.bisect_right(energies, budget - energy) - 1
            if end < 0:
                continue
            candidate = next((item for item in prefix[end] if item[1] != column), None)
            if candidate is not None:
                objective = _check(base + value + candidate[0])
                if objective < best:
                    best = objective
                    selected = _direction(graph, u, v, column, candidate[1])
    return _point(center, selected, work), best


def _explicit_minimum(
    model: _Model,
    graph: _Graph,
    center: dict,
    weights: dict,
    budget: F,
    work: _Work,
    relaxed_lower: F | None = None,
):
    base = _evaluate(model.objective, center, work)
    gradient = _gradient(model.objective, center, work)
    best_point = center if _feasible(model, center, work) else None
    best = base if best_point is not None else None
    visited = 1
    if best is not None and best == relaxed_lower:
        return best_point, best, visited
    for u, v, common in _rectangles(graph):
        for k, ell in combinations(common, 2):
            direction = _direction(graph, u, v, k, ell)
            work.charge()
            if _checked_sum((weights[i] for i in direction), work) > budget:
                continue
            for sign in (1, -1):
                visited += 1
                if visited > _MAX_EXPLICIT_POINTS:
                    raise _Decline
                move = {i: sign * step for i, step in direction.items()}
                point = _point(center, move, work)
                if not _in_bounds(model.source, point):
                    continue
                value = _check(base + _change(model.objective, gradient, move, work))
                if (best is None or value < best) and _feasible(model, point, work):
                    best_point, best = point, value
                    if best == relaxed_lower:
                        return best_point, best, visited
    if best_point is None:
        raise _Decline
    return best_point, best, visited


def _binary_chord_minimum(model: _Model, work: _Work):
    """Enumerate every binary balance flow through its non-tree edge choices.

    Exact signed row scaling recognizes a directed incidence matrix with a
    positive fixed amount on each binary edge. The graph may be nonbipartite
    and may have parallel edges; this route does not use the rectangle theorem.
    """
    for i in model.active:
        lower, upper = model.source.bounds[i]
        if (
            not math.isfinite(lower)
            or not math.isfinite(upper)
            or math.ceil(lower) != 0
            or math.floor(upper) != 1
        ):
            raise _Decline
    rows = []
    incidences = {i: [] for i in model.active}
    for poly, sense, margin in model.rows:
        if sense != "==" or any(len(m) > 1 for m in poly):
            continue
        coefficients = {m[0]: coefficient for m, coefficient in poly.items() if len(m) == 1}
        if not coefficients:
            continue
        if not _clearly_separated(poly, margin.box):
            raise _Decline
        row = len(rows)
        rows.append((coefficients, -poly.get((), F(0))))
        for column, coefficient in coefficients.items():
            if column not in incidences:
                raise _Decline
            incidences[column].append((row, coefficient))
    if not rows or any(len(pair) != 2 for pair in incidences.values()):
        raise _Decline
    adjacent = [[] for _ in rows]
    for column, ((u, a), (v, b)) in incidences.items():
        adjacent[u].append((v, column, a, b))
        adjacent[v].append((u, column, b, a))
    scales = {}
    signs = {}
    for start in range(len(rows)):
        if start in scales:
            continue
        scales[start] = F(1)
        signs[start] = 1
        stack = [start]
        while stack:
            u = stack.pop()
            for v, _, a, b in adjacent[u]:
                work.charge()
                scale = _check(scales[u] * abs(a) / abs(b))
                sign = -signs[u] * (1 if a > 0 else -1) * (1 if b > 0 else -1)
                if v in scales:
                    if scales[v] != scale or signs[v] != sign:
                        raise _Decline
                else:
                    scales[v], signs[v] = scale, sign
                    stack.append(v)
    rhs = [_check(signs[u] * scales[u] * value) for u, (_, value) in enumerate(rows)]
    edges = {}
    parent = list(range(len(rows)))

    def root(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    tree = []
    chords = []
    for column, ((u, a), (v, b)) in incidences.items():
        first = _check(signs[u] * scales[u] * a)
        second = _check(signs[v] * scales[v] * b)
        if first != -second or not first:
            raise _Decline
        direction = 1 if first > 0 else -1
        edges[column] = (u, v, direction, -direction, abs(first))
        ru, rv = root(u), root(v)
        if ru != rv:
            parent[ru] = rv
            tree.append(column)
        else:
            chords.append(column)
    if len(chords) > _MAX_BINARY_CHORDS:
        raise _Decline
    tree_adjacent = [set() for _ in rows]
    for column in tree:
        u, v, _, _, _ = edges[column]
        tree_adjacent[u].add(column)
        tree_adjacent[v].add(column)
    best = None
    best_point = None
    for mask in range(1 << len(chords)):
        work.charge(len(edges) + len(rows))
        residual = rhs.copy()
        remaining = [items.copy() for items in tree_adjacent]
        point = {}
        for k, column in enumerate(chords):
            value = (mask >> k) & 1
            point[column] = F(value)
            u, v, su, sv, amount = edges[column]
            residual[u] = _check(residual[u] - su * amount * value)
            residual[v] = _check(residual[v] - sv * amount * value)
        leaves = [u for u, items in enumerate(remaining) if len(items) <= 1]
        valid = True
        while leaves and valid:
            u = leaves.pop()
            if not remaining[u]:
                continue
            column = next(iter(remaining[u]))
            a, b, sa, sb, amount = edges[column]
            v, su, sv = (b, sa, sb) if u == a else (a, sb, sa)
            flow = su * residual[u]
            if flow not in (0, amount):
                valid = False
                continue
            point[column] = F(0 if flow == 0 else 1)
            residual[u] = F(0)
            residual[v] = _check(residual[v] - sv * flow)
            remaining[u].remove(column)
            remaining[v].remove(column)
            if len(remaining[v]) == 1:
                leaves.append(v)
        if not valid or any(residual) or len(point) != len(model.active):
            continue
        value = _evaluate(model.objective, point, work)
        if (best is None or value < best) and _feasible(model, point, work):
            best, best_point = value, point
    if best_point is None:
        raise _Decline
    return best_point, best


@dataclass(frozen=True)
class FiniteEnergyProof:
    """An exactly attained complete-cover optimum in the original coordinates."""

    point: np.ndarray
    objective: float
    method: str
    operations: int


def _rectangle_minimum(model: _Model, graph: _Graph, work: _Work, energy_rows=None):
    center, weights, budget = _energy_center(model, graph, work, energy_rows)
    relaxed_lower = None
    try:
        point, value = _implicit_minimum(model, graph, center, weights, budget, work)
        relaxed_lower = value
        if not _feasible(model, point, work):
            raise _Decline
        return point, value, "implicit-separable"
    except _Decline:
        work.finish()
        point, value, _ = _explicit_minimum(
            model, graph, center, weights, budget, work, relaxed_lower
        )
        return point, value, "complete-rectangle-scan"


def _single_resource_minimum(model: _Model, work: _Work):
    try:
        point, value = _unique_energy_minimum(model, work)
        return point, value, "unique-energy-minimum"
    except _Decline:
        work.finish()
        try:
            point, value = _binary_chord_minimum(model, work)
            return point, value, "binary-chord-cover"
        except _Decline:
            work.finish()
            return _rectangle_minimum(model, _balance_graph(model, work), work)


def _midpoint_resource_minimum(model: _Model, work: _Work):
    """Try at most 32 exact means of eligible original resource pairs.

    Each oriented source row is a necessary inequality q<=0. Its exact mean
    with another such row is also necessary. The existing finite-cover tests
    must establish completeness anew; averaging creates no other authority.
    Derived rows are never inserted into the original model or paired again.
    """
    resources = []
    for raw, sense, margin in model.rows:
        if margin.base is None:
            continue
        orientations = (1, -1) if sense == "==" else (1,) if sense == "<=" else (-1,)
        for sign in orientations:
            work.charge(len(raw) + len(model.active))
            if any(len(m) == 2 and m[0] != m[1] for m in raw) or any(
                sign * raw.get((i, i), F(0)) <= 0 for i in model.active
            ):
                continue
            resources.append((raw, sign, margin))
    graph = None
    graph_checked = False
    for pair_index, (first, second) in enumerate(combinations(resources, 2)):
        if pair_index == _MAX_MIDPOINT_PAIRS:
            break
        work.charge()
        first_row, first_sign, first_margin = first
        second_row, second_sign, second_margin = second
        mean = _sum_polys({}, first_row, work, F(first_sign, 2))
        mean = _sum_polys(mean, second_row, work, F(second_sign, 2))
        energy_rows = ((mean, "<=", _mean_margin(first_margin, second_margin)),)
        try:
            point, value = _unique_energy_minimum(model, work, energy_rows)
            return point, value, "midpoint-unique-energy-minimum"
        except _Decline:
            work.finish()
        if not graph_checked:
            graph_checked = True
            try:
                graph = _balance_graph(model, work)
            except _Decline:
                work.finish()
        if graph is not None:
            try:
                point, value, method = _rectangle_minimum(model, graph, work, energy_rows)
                return point, value, "midpoint-" + method
            except _Decline:
                work.finish()
    raise _Decline


def solve_finite_energy_cover(model, deadline: float) -> FiniteEnergyProof | None:
    """Return a verified finite-cover optimum, or leave the ordinary solve alone.

    Prints the feature's marker line: applicable means the source was captured and
    prepared, acted means a proof is returned.
    """
    started = time.perf_counter()
    admitted: list[bool] = []
    proof = None
    try:
        proof = _solve_finite_energy_cover(model, deadline, admitted)
        return proof
    finally:
        print(
            f"[feature] name=finite-energy-cover applicable={int(bool(admitted))} "
            f"acted={int(proof is not None)} seconds={time.perf_counter() - started:.6f}",
            flush=True,
        )


def _solve_finite_energy_cover(model, deadline, admitted):
    """The attempt itself. Appends to ``admitted`` once the source is prepared."""
    work = _Work(deadline)
    try:
        work.finish()
        source = _Source(model, work)
        prepared = _prepare(source, work)
        admitted.append(True)
        try:
            point, value, method = _single_resource_minimum(prepared, work)
        except _Decline:
            work.finish()
            point, value, method = _midpoint_resource_minimum(prepared, work)
        original = prepared.original_point(point, work)
        exact_objective = value if source.minimize else -value
        result = np.asarray([float(original[i]) for i in range(len(source.bounds))])
        objective = float(exact_objective)
        if (
            not math.isfinite(objective)
            or abs(objective) >= SENTINEL_THRESHOLD
            or F(objective) != exact_objective
        ):
            raise _Decline
        if any(not math.isfinite(v) or F(float(v)) != original[i] for i, v in enumerate(result)):
            raise _Decline
        if _evaluate(source.obj, original, work) != exact_objective or not source.unchanged(model):
            raise _Decline
        work.finish()
        return FiniteEnergyProof(result, objective, method, _MAX_OPERATIONS - work.remaining)
    except (_Decline, _Refuse):
        return None
