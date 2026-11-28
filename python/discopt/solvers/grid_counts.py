"""Exact count optimization for complete assignment cliques on a common grid.

This is a bounded, optional presolver. Unsupported syntax, additional model
semantics, and an exhausted budget all decline without modifying the model.
See ``docs/dev/grid-counts.md`` for the recognition contract and proof.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

import numpy as np

from discopt._feature_markers import feature_marker
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Model,
    ObjectiveSense,
    SolveResult,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

_MAX_VARIABLES = 512
_MAX_ITEMS = 128
_MAX_TERMS = 10_000
_MAX_WORK = 200_000
_MAX_COEFFICIENT_BITS = 512


class _Decline(Exception):
    """The model or the work needed is outside the optional presolver's scope."""


class _Quadratic:
    """Parse exact scalar quadratics after auditing *every* operand's domain.

    Additive chains are flattened iteratively. Only product factors recurse,
    with a fixed depth bound, so a large sparse NL sum does not grow the Python
    call stack or retain a polynomial for every partial sum.
    """

    def __init__(self, variables: list[Variable], deadline: float):
        self.index = {id(v): i for i, v in enumerate(variables)}
        self.deadline = deadline
        self.work = 0
        self.audited: set[int] = set()
        self.parsed: dict[int, dict[tuple[int, ...], Fraction]] = {}

    def poll(self, amount: int = 1) -> None:
        self.work += amount
        if self.work > _MAX_WORK or time.perf_counter() >= self.deadline:
            raise _Decline("recognition budget")

    @staticmethod
    def number(expr: Constant) -> Fraction:
        if expr.value.shape != ():
            raise _Decline("scalar constants required")
        value = float(expr.value)
        if not math.isfinite(value):
            raise _Decline("finite constants required")
        result = Fraction(value)
        if result.numerator.bit_length() + result.denominator.bit_length() > _MAX_COEFFICIENT_BITS:
            raise _Decline("coefficient size")
        return result

    def audit(self, root) -> None:
        # A syntactically zero multiplier or exponent must not erase a domain
        # restriction such as 0 * (1/x). Both operands are always visited here.
        pending = [(root, False)]
        visiting: set[int] = set()
        while pending:
            self.poll()
            expr, ready = pending.pop()
            key = id(expr)
            if key in self.audited:
                continue
            if ready:
                visiting.remove(key)
                self.audited.add(key)
                continue
            if key in visiting:
                raise _Decline("cyclic expression")
            if tuple(getattr(expr, "shape", ())) != ():
                raise _Decline("scalar expressions required")
            if type(expr) is Constant:
                self.number(expr)
                self.audited.add(key)
                continue
            if type(expr) is Variable:
                if key not in self.index:
                    raise _Decline("foreign variable")
                self.audited.add(key)
                continue
            if type(expr) is BinaryOp:
                if expr.op not in ("+", "-", "*", "/", "**"):
                    raise _Decline("polynomial operators required")
                if expr.op == "/":
                    if type(expr.right) is not Constant or not self.number(expr.right):
                        raise _Decline("nonzero constant denominator required")
                if expr.op == "**":
                    if type(expr.right) is not Constant or self.number(expr.right) not in (0, 1, 2):
                        raise _Decline("quadratic integer powers required")
                children = (expr.left, expr.right)
            elif type(expr) is UnaryOp and expr.op in ("neg", "-"):
                children = (expr.operand,)
            elif type(expr) is SumOverExpression:
                children = expr.terms
            else:
                raise _Decline("unsupported expression")
            if (
                len(children) > _MAX_WORK - self.work
                or len(pending) + len(children) + 1 > _MAX_WORK
            ):
                raise _Decline("expression fanout")
            visiting.add(key)
            pending.append((expr, True))
            pending.extend((child, False) for child in reversed(children))

    def _additive_children(self, expr):
        """Edges that only distribute a scalar weight; ``None`` marks a factor."""
        if type(expr) is UnaryOp:
            return ((expr.operand, -1),)
        if type(expr) is SumOverExpression:
            if len(expr.terms) > _MAX_WORK - self.work:
                raise _Decline("expression fanout")
            return tuple((child, 1) for child in expr.terms)
        if type(expr) is not BinaryOp:
            return None
        if expr.op in ("+", "-"):
            return ((expr.left, 1), (expr.right, 1 if expr.op == "+" else -1))
        if expr.op == "/":
            return ((expr.left, 1 / self.number(expr.right)),)
        if expr.op == "*" and type(expr.left) is Constant:
            return ((expr.right, self.number(expr.left)),)
        if expr.op == "*" and type(expr.right) is Constant:
            return ((expr.left, self.number(expr.right)),)
        if expr.op == "**" and self.number(expr.right) == 1:
            return ((expr.left, 1),)
        return None

    def parse(self, root, depth: int = 0) -> dict[tuple[int, ...], Fraction]:
        if id(root) in self.parsed:
            return self.parsed[id(root)]
        self.audit(root)
        if depth > 16:
            raise _Decline("factor nesting")
        terms: dict[tuple[int, ...], Fraction] = {}

        def add(key: tuple[int, ...], value: Fraction) -> None:
            self.poll()
            value += terms.get(key, 0)
            if value:
                if (
                    value.numerator.bit_length() + value.denominator.bit_length()
                    > _MAX_COEFFICIENT_BITS
                ):
                    raise _Decline("coefficient size")
                terms[key] = value
            else:
                terms.pop(key, None)
            if len(terms) > _MAX_TERMS:
                raise _Decline("polynomial size")

        # Reverse postorder puts every additive parent before its children.
        # Accumulating the weights from *all* parents before expanding a shared
        # child avoids exponentially revisiting a DAG such as e <- e + e.
        pending = [(root, False)]
        seen: set[int] = set()
        order = []
        edges = {}
        while pending:
            self.poll()
            expr, ready = pending.pop()
            if ready:
                order.append(expr)
            elif id(expr) not in seen:
                seen.add(id(expr))
                children = self._additive_children(expr)
                edges[id(expr)] = children
                if children is not None and len(pending) + len(children) + 1 > _MAX_WORK:
                    raise _Decline("expression fanout")
                pending.append((expr, True))
                if children is not None:
                    pending.extend((child, False) for child, _ in reversed(children))
        weights = {id(root): Fraction(1)}
        for expr in reversed(order):
            self.poll()
            scale = weights.pop(id(expr), Fraction(0))
            if not scale:
                continue
            children = edges[id(expr)]
            if children is not None:
                for child, coefficient in children:
                    # This edge was already charged while scheduling the DAG.
                    # Keep the wall deadline live without charging it twice.
                    self.poll(0)
                    combined = weights.get(id(child), Fraction(0)) + scale * coefficient
                    if (
                        combined.numerator.bit_length() + combined.denominator.bit_length()
                        > _MAX_COEFFICIENT_BITS
                    ):
                        raise _Decline("coefficient size")
                    weights[id(child)] = combined
            elif type(expr) is Constant:
                add((), scale * self.number(expr))
            elif type(expr) is Variable:
                add((self.index[id(expr)],), scale)
            elif expr.op == "**" and self.number(expr.right) == 0:
                add((), scale)
            else:
                left = self.parse(expr.left, depth + 1)
                right = left if expr.op == "**" else self.parse(expr.right, depth + 1)
                if len(left) * len(right) > _MAX_TERMS:
                    raise _Decline("polynomial product size")
                for first, a in left.items():
                    for second, b in right.items():
                        key = tuple(sorted(first + second))
                        if len(key) > 2:
                            raise _Decline("quadratic degree required")
                        add(key, scale * a * b)
        self.parsed[id(root)] = terms
        return terms


@dataclass(frozen=True)
class _Grid:
    rows: tuple[tuple[int, ...], ...]
    groups: tuple[tuple[int, ...], ...]
    order: tuple[int, ...]
    a: tuple[Fraction, ...]
    b: tuple[Fraction, ...]
    c: tuple[Fraction, ...]
    objective: dict[tuple[int, ...], Fraction]

    def marginal(self, group: int, count: int) -> Fraction:
        return self.c[group] + self.a[group] * (count * (count + 1) // 2) + self.b[group] * count

    def value(self, counts: list[int]) -> Fraction:
        return self.objective.get((), Fraction(0)) + sum(
            self.c[g] * k + self.a[g] * ((k**3 - k) // 6) + self.b[g] * (k * (k - 1) // 2)
            for g, k in enumerate(counts)
        )


def _recognize(model: Model, parser: _Quadratic) -> _Grid:
    variables = model._variables
    if type(model) is not Model or not 4 <= len(variables) <= _MAX_VARIABLES:
        raise _Decline("model size")
    if model._objective is None or model._objective.sense is not ObjectiveSense.MINIMIZE:
        raise _Decline("minimization required")
    if getattr(model._objective, "_is_placeholder", False):
        raise _Decline("placeholder objective")
    if getattr(model, "_builder", None) is not None:
        raise _Decline("builder model")
    for attr in (
        "_builder_linear_blocks",
        "_builder_linear_objective",
        "_builder_quadratic_objective",
        "_complementarities",
        "_gdp_factory_disjunctions",
        "_gdp_factory_disjuncts",
        "_atan2_preconditions",
        "_piecewise_domains",
        "_ro_sign_preconditions",
    ):
        if getattr(model, attr, None):
            raise _Decline("additional model semantics")
    if not 2 <= len(model._constraints) <= _MAX_ITEMS:
        raise _Decline("assignment row count")
    for var in variables:
        if (
            type(var) is not Variable
            or var.model is not model
            or var.shape != ()
            or var.var_type not in (VarType.BINARY, VarType.INTEGER)
            or float(var.lb) != 0.0
            or float(var.ub) != 1.0
        ):
            raise _Decline("full scalar binary domains required")
    if len({var.name for var in variables}) != len(variables):
        raise _Decline("distinct variable names required")

    rows = []
    membership: dict[int, int] = {}
    for constraint in model._constraints:
        if type(constraint) is not Constraint or constraint.sense != "==" or constraint.rhs != 0.0:
            raise _Decline("assignment equalities required")
        polynomial = parser.parse(constraint.body)
        coefficients = {key[0]: value for key, value in polynomial.items() if len(key) == 1}
        if any(len(key) > 1 for key in polynomial) or len(coefficients) < 2:
            raise _Decline("unweighted linear assignment required")
        values = set(coefficients.values())
        if len(values) != 1 or polynomial.get((), 0) != -next(iter(values)):
            raise _Decline("exactly one choice required")
        row = tuple(sorted(coefficients))
        for column in row:
            if column in membership:
                raise _Decline("overlapping assignment rows")
            membership[column] = len(rows)
        rows.append(row)
    if len(membership) != len(variables) or len({len(row) for row in rows}) != 1:
        raise _Decline("complete assignment partition required")

    polynomial = parser.parse(model._objective.expression)
    linear: dict[int, Fraction] = {}
    pair: dict[tuple[int, int], Fraction] = {}
    adjacency: list[set[int]] = [set() for _ in variables]
    for key, value in polynomial.items():
        if len(key) == 1 or len(key) == 2 and key[0] == key[1]:
            linear[key[0]] = linear.get(key[0], 0) + value
        elif len(key) == 2:
            if value <= 0:
                raise _Decline("positive pair weights required")
            pair[key] = value
            i, j = key
            adjacency[i].add(j)
            adjacency[j].add(i)

    n = len(rows)
    remaining = set(range(len(variables)))
    groups = []
    while remaining:
        parser.poll()
        component: set[int] = set()
        pending = [min(remaining)]
        while pending:
            column = pending.pop()
            if column not in component:
                component.add(column)
                pending.extend(adjacency[column] - component)
        remaining.difference_update(component)
        if len(component) != n or any(len(adjacency[v]) != n - 1 for v in component):
            raise _Decline("complete group clique required")
        by_row = {membership[v]: v for v in component}
        if len(by_row) != n:
            raise _Decline("one group choice per assignment required")
        groups.append(tuple(by_row[r] for r in range(n)))
    if len(groups) != len(rows[0]):
        raise _Decline("group count")

    parameters = []
    order = None
    for group in groups:
        parser.poll()
        weights = {
            (i, j): pair[tuple(sorted((group[i], group[j])))] for i, j in combinations(range(n), 2)
        }
        lo, hi = min(weights.values()), max(weights.values())
        a = (hi - lo) / (n - 2) if n > 2 else Fraction(0)
        b = lo - a if n > 2 else lo
        costs = {linear.get(column, Fraction(0)) for column in group}
        if b < 0 or len(costs) != 1:
            raise _Decline("nonnegative grid and uniform group cost required")
        parameters.append((a, b, next(iter(costs))))
        if order is None and a:
            endpoint = next(i for (i, j), value in weights.items() if value == hi)
            order = (
                endpoint,
                *sorted(
                    (r for r in range(n) if r != endpoint),
                    key=lambda r: pair[tuple(sorted((group[endpoint], group[r])))],
                ),
            )
    if order is None:
        order = tuple(range(n))
    position = {r: i for i, r in enumerate(order)}
    for group, (a, b, _) in zip(groups, parameters):
        for i, j in combinations(range(n), 2):
            parser.poll()
            if pair[tuple(sorted((group[i], group[j])))] != a * abs(position[i] - position[j]) + b:
                raise _Decline("common uniform grid required")
    return _Grid(
        tuple(rows),
        tuple(groups),
        tuple(order),
        tuple(p[0] for p in parameters),
        tuple(p[1] for p in parameters),
        tuple(p[2] for p in parameters),
        polynomial,
    )


def solve_grid_counts(
    model: Model,
    *,
    started: float,
    deadline: float,
    gap_tolerance: float = 1e-4,
    abs_gap_tolerance: float | None = None,
    starts=(),
) -> SolveResult | None:
    """Return a checked exact optimum, or decline without modifying ``model``.

    The caller's gap tolerances and start points decide publication as a
    proved optimum (:func:`discopt.solvers._publication.exact_optimum`).
    Prints the feature's marker line: applicable means the model was recognized,
    acted means a checked result is returned.
    """
    gate_started = time.perf_counter()
    recognized: list[bool] = []
    result = None
    try:
        result = _solve_grid_counts(
            model, started, deadline, recognized, gap_tolerance, abs_gap_tolerance, starts
        )
        return result
    finally:
        feature_marker(
            "grid-counts",
            applicable=recognized,
            acted=result is not None,
            seconds=time.perf_counter() - gate_started,
        )


def _solve_grid_counts(
    model: Model,
    started: float,
    deadline: float,
    recognized: list[bool],
    gap_tolerance: float,
    abs_gap_tolerance: float | None,
    starts,
) -> SolveResult | None:
    """The attempt itself. Appends to ``recognized`` once the grid is recognized."""
    # The enabled path is also cheap on unrelated large models: do not allocate
    # a variable-index map until the fixed dimensions admit recognition.
    if (
        type(model) is not Model
        or not 4 <= len(model._variables) <= _MAX_VARIABLES
        or not 2 <= len(model._constraints) <= _MAX_ITEMS
    ):
        return None
    parser = _Quadratic(model._variables, deadline)
    try:
        grid = _recognize(model, parser)
        recognized.append(True)
        counts = [0] * len(grid.groups)
        queue = [(grid.marginal(g, 0), g) for g in range(len(counts))]
        heapq.heapify(queue)
        for _ in grid.rows:
            parser.poll()
            _, group = heapq.heappop(queue)
            counts[group] += 1
            heapq.heappush(queue, (grid.marginal(group, counts[group]), group))
        point = [0] * len(model._variables)
        cursor = 0
        for group, count in enumerate(counts):
            for row in grid.order[cursor : cursor + count]:
                point[grid.groups[group][row]] = 1
            cursor += count

        # Independently check optimal counts, exact source feasibility, and
        # attainment of the derived lower bound before publishing a certificate.
        if max(grid.marginal(g, k - 1) for g, k in enumerate(counts) if k) > min(
            grid.marginal(g, k) for g, k in enumerate(counts)
        ):
            raise RuntimeError("grid count optimality check failed")
        if any(sum(point[i] for i in row) != 1 for row in grid.rows):
            raise RuntimeError("grid assignment reconstruction failed")
        exact = sum(
            value * math.prod(point[i] for i in key) for key, value in grid.objective.items()
        )
        if exact != grid.value(counts):
            raise RuntimeError("grid objective attainment check failed")
        value = float(exact)
        # A direct result has one floating objective and bound. Restrict this
        # publication route to exactly representable optima, rather than silently
        # round the two certificate endpoints in the same direction.
        if not math.isfinite(value) or Fraction(value) != exact:
            raise _Decline("objective is not exactly representable")
        from discopt.solvers._gap import reported_gap
        from discopt.solvers._publication import exact_optimum

        published = exact_optimum(
            model,
            [float(v) for v in point],
            value,
            stored=(exact, exact),  # a 0/1 point, stored exactly
            gap_tolerance=gap_tolerance,
            abs_gap_tolerance=abs_gap_tolerance,
            starts=starts,
        )
        if published is None:
            raise _Decline("publication as a proved optimum")
        objective, bound = published
        parser.poll()
        wall = time.perf_counter() - started
        return SolveResult(
            status="optimal",
            objective=objective,
            bound=bound,
            gap=reported_gap(objective, bound),
            x={
                var.name: np.asarray(point[i], dtype=float)
                for i, var in enumerate(model._variables)
            },
            wall_time=wall,
            python_time=wall,
            node_count=0,
            bound_valid=True,
            gap_certified=True,
            bound_source="exact_search",
            termination="exhausted",
            algorithm_route="grid-counts: exact assignment clique proof",
            solver_stats={
                "grid_counts/solved": 1,
                "grid_counts/items": len(grid.rows),
                "grid_counts/groups": len(grid.groups),
            },
        )
    except _Decline:
        return None
