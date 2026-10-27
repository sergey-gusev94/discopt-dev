"""Optional exact assignment flow for uniform nonnegative pair-cost cliques.

The input is recognized from its complete scalar source. No model is changed,
no partial result has certificate authority, and an independently checked price
certificate is required before returning an attaining original-model point.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

import numpy as np

from discopt.constants import SENTINEL_THRESHOLD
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
_MAX_ITEMS = 100
_MAX_GROUPS = 64
_MAX_TERMS = 10_000
_MAX_PENDING = 50_000
_MAX_WORK = 2_000_000
_MAX_BITS = 512


class _Refusal(Exception):
    """The bounded optional method cannot prove this complete model."""


@dataclass
class _Work:
    deadline: float
    used: int = 0

    def check(self, units: int = 1) -> None:
        self.used += units
        if self.used > _MAX_WORK or time.perf_counter() >= self.deadline:
            raise _Refusal("optional work limit")

    def rational(self, value: Fraction | int) -> None:
        self.check()
        numerator, denominator = (value.numerator, value.denominator)
        if max(abs(numerator).bit_length(), denominator.bit_length()) > _MAX_BITS:
            raise _Refusal("rational size limit")


class _Polynomial:
    """Fresh bounded scalar-quadratic extraction, including zero-factor domains."""

    def __init__(self, variables, work: _Work):
        self.columns = {id(var): i for i, var in enumerate(variables)}
        self.work = work
        self.completed = set()
        self.cache = {}

    def number(self, node) -> Fraction:
        if type(node) is not Constant or node.value.shape != ():
            raise _Refusal("literal scalar constant required")
        value = float(node.value)
        if not math.isfinite(value):
            raise _Refusal("finite literal required")
        exact = Fraction(value)
        self.work.rational(exact)
        return exact

    def children(self, node):
        kind = type(node)
        if kind is Constant:
            self.number(node)
            return ()
        if kind is Variable:
            if id(node) not in self.columns or node.shape != ():
                raise _Refusal("owned scalar variable required")
            return ()
        if kind is UnaryOp and node.op == "neg":
            return (node.operand,)
        if kind is SumOverExpression:
            if len(node.terms) > _MAX_PENDING:
                raise _Refusal("source fanout limit")
            return node.terms
        if kind is BinaryOp:
            if node.op in ("+", "-", "*"):
                return (node.left, node.right)
            if node.op == "/" and self.number(node.right):
                return (node.left, node.right)
            if node.op == "**" and self.number(node.right) in (0, 1, 2):
                return (node.left, node.right)
        raise _Refusal("scalar polynomial syntax required")

    def audit(self, root):
        active = set()
        pending = [(root, False)]
        while pending:
            self.work.check()
            node, ready = pending.pop()
            key = id(node)
            if key in self.completed:
                continue
            if ready:
                active.remove(key)
                self.completed.add(key)
                continue
            if key in active:
                raise _Refusal("cyclic source")
            children = self.children(node)
            self.work.check(len(children))
            if len(pending) + len(children) + 1 > _MAX_PENDING:
                raise _Refusal("source storage limit")
            active.add(key)
            pending.append((node, True))
            pending.extend((child, False) for child in reversed(children))

    def linear_edges(self, node):
        if type(node) is UnaryOp:
            return ((node.operand, Fraction(-1)),)
        if type(node) is SumOverExpression:
            return tuple((child, Fraction(1)) for child in node.terms)
        if type(node) is not BinaryOp:
            return None
        if node.op in ("+", "-"):
            return ((node.left, Fraction(1)), (node.right, Fraction(1 if node.op == "+" else -1)))
        if node.op == "*" and type(node.left) is Constant:
            return ((node.right, self.number(node.left)),)
        if node.op == "*" and type(node.right) is Constant:
            return ((node.left, self.number(node.right)),)
        if node.op == "/":
            return ((node.left, 1 / self.number(node.right)),)
        if node.op == "**" and self.number(node.right) == 1:
            return ((node.left, Fraction(1)),)
        return None

    def extract(self, root, depth=0):
        if id(root) in self.cache:
            return self.cache[id(root)]
        if depth > 16:
            raise _Refusal("nested factor limit")
        self.audit(root)
        # Accumulate additive scales in topological order, rather than visit
        # all paths to a shared child or retain every growing sum polynomial.
        pending = [(root, False)]
        seen, order, edges = set(), [], {}
        while pending:
            self.work.check()
            node, ready = pending.pop()
            if ready:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                children = self.linear_edges(node)
                edges[id(node)] = children
                count = len(children) if children is not None else 0
                self.work.check(count)
                if len(pending) + count + 1 > _MAX_PENDING:
                    raise _Refusal("additive storage limit")
                pending.append((node, True))
                if children is not None:
                    pending.extend((child, False) for child, _ in reversed(children))
        weights = {id(root): Fraction(1)}
        result = {}

        def add(key, coefficient):
            self.work.check()
            coefficient += result.get(key, 0)
            self.work.rational(coefficient)
            if coefficient:
                result[key] = coefficient
            else:
                result.pop(key, None)
            if len(result) > _MAX_TERMS:
                raise _Refusal("quadratic term limit")

        for node in reversed(order):
            self.work.check()
            scale = weights.pop(id(node), Fraction(0))
            if not scale:
                continue
            children = edges[id(node)]
            if children is not None:
                for child, coefficient in children:
                    combined = weights.get(id(child), 0) + scale * coefficient
                    self.work.rational(combined)
                    weights[id(child)] = combined
            elif type(node) is Constant:
                add((), scale * self.number(node))
            elif type(node) is Variable:
                add((self.columns[id(node)],), scale)
            elif node.op == "**" and self.number(node.right) == 0:
                add((), scale)
            else:
                first = self.extract(node.left, depth + 1)
                second = first if node.op == "**" else self.extract(node.right, depth + 1)
                if len(first) * len(second) > _MAX_TERMS:
                    raise _Refusal("quadratic product limit")
                for left, a in first.items():
                    for right, b in second.items():
                        key = tuple(sorted(left + right))
                        if len(key) > 2:
                            raise _Refusal("quadratic objective required")
                        add(key, scale * a * b)
        self.cache[id(root)] = result
        return result


@dataclass(frozen=True)
class _Assignment:
    rows: tuple[tuple[int, ...], ...]
    columns: tuple[dict[int, int], ...]
    costs: tuple[dict[int, Fraction], ...]
    curvature: tuple[Fraction, ...]
    polynomial: dict


def _recognize(model: Model, work: _Work) -> _Assignment:
    if type(model) is not Model or model._objective is None:
        raise _Refusal("ordinary complete model required")
    if model._objective.sense is not ObjectiveSense.MINIMIZE:
        raise _Refusal("minimization required")
    if (
        not 4 <= len(model._variables) <= _MAX_VARIABLES
        or not 2 <= len(model._constraints) <= _MAX_ITEMS
    ):
        raise _Refusal("model dimension limit")
    if model._builder is not None or getattr(model._objective, "_is_placeholder", False):
        raise _Refusal("opaque source")
    for name in (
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
        if getattr(model, name, None) is not None:
            value = getattr(model, name)
            if name in ("_builder_linear_objective", "_builder_quadratic_objective") or len(value):
                raise _Refusal("additional model semantics")
    variables = model._variables
    if len({var.name for var in variables}) != len(variables):
        raise _Refusal("distinct names required")
    for var in variables:
        work.check()
        if (
            type(var) is not Variable
            or var.shape != ()
            or var.model is not model
            or var.var_type not in (VarType.BINARY, VarType.INTEGER)
            or float(var.lb) != 0
            or float(var.ub) != 1
        ):
            raise _Refusal("full scalar Boolean domains required")
    parser = _Polynomial(variables, work)
    rows, membership = [], {}
    for constraint in model._constraints:
        if type(constraint) is not Constraint or constraint.sense != "==" or constraint.rhs != 0:
            raise _Refusal("only assignment equalities supported")
        terms = parser.extract(constraint.body)
        linear = {key[0]: value for key, value in terms.items() if len(key) == 1}
        coefficients = set(linear.values())
        if any(len(key) > 1 for key in terms) or len(coefficients) != 1:
            raise _Refusal("unweighted assignment equality required")
        if terms.get((), 0) != -next(iter(coefficients)):
            raise _Refusal("exactly one selection required")
        row = tuple(sorted(linear))
        for column in row:
            if column in membership:
                raise _Refusal("disjoint assignment rows required")
            membership[column] = len(rows)
        rows.append(row)
    if len(membership) != len(variables):
        raise _Refusal("complete variable partition required")
    polynomial = parser.extract(model._objective.expression)
    unary, pair = {}, {}
    adjacency = [set() for _ in variables]
    for key, value in polynomial.items():
        work.check()
        if len(key) == 1 or len(key) == 2 and key[0] == key[1]:
            unary[key[0]] = unary.get(key[0], 0) + value
        elif len(key) == 2:
            if value <= 0:
                raise _Refusal("nonnegative clique costs required")
            i, j = key
            pair[key] = value
            adjacency[i].add(j)
            adjacency[j].add(i)
    if not pair:
        raise _Refusal("nonlinear pair structure required")
    remaining = set(range(len(variables)))
    costs, columns, curvature = [{} for _ in rows], [{} for _ in rows], []
    while remaining:
        component, pending = set(), [min(remaining)]
        while pending:
            work.check()
            column = pending.pop()
            if column not in component:
                component.add(column)
                pending.extend(adjacency[column] - component)
        remaining.difference_update(component)
        group = len(curvature)
        if group >= _MAX_GROUPS:
            raise _Refusal("group limit")
        if len({membership[column] for column in component}) != len(component):
            raise _Refusal("one choice per item and group required")
        coefficient = None
        for i, j in combinations(sorted(component), 2):
            work.check()
            value = pair.get((i, j))
            if value is None or coefficient is not None and value != coefficient:
                raise _Refusal("complete uniform group clique required")
            coefficient = value
        curvature.append(coefficient if coefficient is not None else Fraction(0))
        for column in component:
            item = membership[column]
            costs[item][group] = unary.get(column, Fraction(0))
            columns[item][group] = column
    return _Assignment(tuple(rows), tuple(columns), tuple(costs), tuple(curvature), polynomial)


@dataclass
class _Arc:
    target: int
    reverse: int
    residual: int
    cost: Fraction


def _flow(costs, curvature, work: _Work):
    """Successive shortest integral augmentations with exact reduced costs."""
    n, groups = len(costs), len(curvature)
    source, sink = n + groups, n + groups + 1
    graph: list[list[_Arc]] = [[] for _ in range(sink + 1)]

    def arc(u, v, cost):
        work.check()
        forward = len(graph[u])
        reverse = len(graph[v])
        graph[u].append(_Arc(v, reverse, 1, cost))
        graph[v].append(_Arc(u, forward, 0, -cost))
        return forward

    choices = []
    for item, allowed in enumerate(costs):
        arc(source, item, Fraction(0))
        choices.append(
            {group: arc(item, n + group, cost) for group, cost in sorted(allowed.items())}
        )
    capacities = [sum(group in row for row in costs) for group in range(groups)]
    for group, capacity in enumerate(capacities):
        for k in range(capacity):
            cost = curvature[group] * k
            work.rational(cost)
            arc(n + group, sink, cost)
    # Initial residual graph is acyclic. These prices make every forward
    # residual reduced cost nonnegative, even when unary costs are negative.
    potential = [Fraction(0)] * len(graph)
    for group in range(groups):
        potential[n + group] = min(Fraction(0), *(row[group] for row in costs if group in row))
    potential[sink] = min(potential[n : n + groups])
    for _ in range(n):
        distance = [None] * len(graph)
        predecessor = [None] * len(graph)
        distance[source] = Fraction(0)
        queue = [(Fraction(0), source)]
        while queue:
            work.check()
            value, u = heapq.heappop(queue)
            if value != distance[u]:
                continue
            for index, edge in enumerate(graph[u]):
                work.check()
                if not edge.residual:
                    continue
                reduced = edge.cost + potential[u] - potential[edge.target]
                work.rational(reduced)
                if reduced < 0:
                    raise RuntimeError("negative residual reduced cost")
                candidate = value + reduced
                work.rational(candidate)
                if distance[edge.target] is None or candidate < distance[edge.target]:
                    distance[edge.target] = candidate
                    predecessor[edge.target] = (u, index)
                    heapq.heappush(queue, (candidate, edge.target))
        if distance[sink] is None:
            raise _Refusal("no full flow")
        largest = max(value for value in distance if value is not None)
        for vertex, value in enumerate(distance):
            potential[vertex] += largest if value is None else value
            work.rational(potential[vertex])
        vertex = sink
        while vertex != source:
            work.check()
            previous, index = predecessor[vertex]
            edge = graph[previous][index]
            edge.residual -= 1
            graph[vertex][edge.reverse].residual += 1
            vertex = previous
    assignment = []
    for item, allowed in enumerate(choices):
        selected = [group for group, edge in allowed.items() if graph[item][edge].residual == 0]
        if len(selected) != 1:
            raise RuntimeError("invalid flow reconstruction")
        assignment.append(selected[0])
    prices = [potential[sink] - potential[n + g] for g in range(groups)]
    for price in prices:
        work.rational(price)
    return assignment, prices


def _check_prices(costs, curvature, assignment, prices, work: _Work):
    """An independent finite-sum lower bound and exact attainment check."""
    if len(assignment) != len(costs) or len(prices) != len(curvature):
        raise RuntimeError("price certificate dimensions disagree")
    counts = [0] * len(curvature)
    value = Fraction(0)
    for row, selected in zip(costs, assignment):
        work.check(len(row))
        if selected not in row:
            raise RuntimeError("flow selected an absent choice")
        score = row[selected] + prices[selected]
        work.rational(score)
        for group, cost in row.items():
            alternative = cost + prices[group]
            work.rational(alternative)
            if score > alternative:
                raise RuntimeError("item price certificate failed")
        counts[selected] += 1
        value += row[selected]
        work.rational(value)
    for group, count in enumerate(counts):
        work.check()
        capacity = sum(group in row for row in costs)
        previous = curvature[group] * (count - 1)
        following = curvature[group] * count
        work.rational(previous)
        work.rational(following)
        if count and previous > prices[group]:
            raise RuntimeError("removal price certificate failed")
        if count < capacity and prices[group] > following:
            raise RuntimeError("addition price certificate failed")
        value += curvature[group] * (count * (count - 1) // 2)
        work.rational(value)
    return value, counts


def try_assignment_flow(model: Model, *, deadline: float) -> SolveResult | None:
    """Return a proved original-model optimum or decline without changing it."""
    started = time.perf_counter()
    if (
        type(model) is not Model
        or not 4 <= len(model._variables) <= _MAX_VARIABLES
        or not 2 <= len(model._constraints) <= _MAX_ITEMS
        or started >= deadline
    ):
        return None
    work = _Work(deadline)
    try:
        data = _recognize(model, work)
        assignment, prices = _flow(data.costs, data.curvature, work)
        value, counts = _check_prices(data.costs, data.curvature, assignment, prices, work)
        point = [0] * len(model._variables)
        for item, group in enumerate(assignment):
            point[data.columns[item][group]] = 1
        if any(sum(point[column] for column in row) != 1 for row in data.rows):
            raise RuntimeError("original assignment feasibility failed")
        actual = Fraction(0)
        for key, coefficient in data.polynomial.items():
            work.check()
            actual += coefficient * math.prod(point[column] for column in key)
            work.rational(actual)
        if actual != value + data.polynomial.get((), 0):
            raise RuntimeError("original objective does not attain the flow bound")
        objective = float(actual)
        if (
            not math.isfinite(objective)
            or Fraction(objective) != actual
            or abs(objective) >= SENTINEL_THRESHOLD
        ):
            raise _Refusal("exact representable objective required")
        work.check()
        elapsed = time.perf_counter() - started
        return SolveResult(
            status="optimal",
            objective=objective,
            bound=objective,
            gap=0.0,
            x={
                var.name: np.asarray(point[i], dtype=float)
                for i, var in enumerate(model._variables)
            },
            wall_time=elapsed,
            python_time=elapsed,
            node_count=0,
            gap_certified=True,
            bound_valid=True,
            bound_source="exact_search",
            algorithm_route="assignment-flow: exact clique count prices",
            termination="exhausted",
            solver_stats={
                "assignment_flow/solved": 1,
                "assignment_flow/items": len(data.rows),
                "assignment_flow/groups": len(data.curvature),
                "assignment_flow/work": work.used,
            },
        )
    except _Refusal:
        return None
