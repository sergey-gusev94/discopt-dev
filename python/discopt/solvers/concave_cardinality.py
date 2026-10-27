"""Bounded exact optimization of a concave rank-one binary cardinality model.

Only a complete source model is admitted. No transformed relaxation, numerical
quadratic fit, or partially explored sweep can authorize a solver result.
"""

from __future__ import annotations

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

_MAX_N = 70
_MAX_ROWS = 8
_MAX_TERMS = 5_000
_MAX_WORK = 1_000_000
_MAX_BITS = 256


class _Decline(Exception):
    pass


class _Source:
    """Exact degree-two source parser with a complete, memoized domain audit."""

    def __init__(self, variables, deadline):
        self.indices = {id(v): i for i, v in enumerate(variables)}
        self.deadline = deadline
        self.work = 0
        self.audited = set()
        self.cache = {}

    def tick(self, count=1):
        self.work += count
        if self.work > _MAX_WORK or time.perf_counter() >= self.deadline:
            raise _Decline("work or time budget")

    def checked(self, value):
        if value.numerator.bit_length() + value.denominator.bit_length() > _MAX_BITS:
            raise _Decline("rational size")
        return value

    def literal(self, node):
        if type(node) is not Constant or node.value.shape != ():
            raise _Decline("scalar literal required")
        value = float(node.value)
        if not math.isfinite(value):
            raise _Decline("finite literal required")
        return self.checked(Fraction(value))

    def audit(self, root):
        stack = [(root, False)]
        active = set()
        while stack:
            self.tick()
            node, ready = stack.pop()
            ident = id(node)
            if ident in self.audited:
                continue
            if ready:
                active.remove(ident)
                self.audited.add(ident)
                continue
            if ident in active or tuple(getattr(node, "shape", ())) != ():
                raise _Decline("cyclic or nonscalar source")
            if type(node) is Constant:
                self.literal(node)
                self.audited.add(ident)
                continue
            if type(node) is Variable:
                if ident not in self.indices:
                    raise _Decline("unregistered variable")
                self.audited.add(ident)
                continue
            if type(node) is BinaryOp and node.op in ("+", "-", "*", "/", "**"):
                if node.op == "/" and not self.literal(node.right):
                    raise _Decline("zero denominator")
                if node.op == "**" and self.literal(node.right) not in (0, 1, 2):
                    raise _Decline("unsupported power")
                children = (node.left, node.right)
            elif type(node) is UnaryOp and node.op == "neg":
                children = (node.operand,)
            elif type(node) is SumOverExpression:
                children = node.terms
            else:
                raise _Decline("unsupported source operator")
            if len(children) + len(stack) + 1 > _MAX_WORK - self.work:
                raise _Decline("source fanout")
            active.add(ident)
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(children))

    def edges(self, node):
        if type(node) is SumOverExpression:
            return tuple((child, Fraction(1)) for child in node.terms)
        if type(node) is UnaryOp:
            return ((node.operand, Fraction(-1)),)
        if type(node) is not BinaryOp:
            return None
        if node.op in ("+", "-"):
            return ((node.left, Fraction(1)), (node.right, Fraction(1 if node.op == "+" else -1)))
        if node.op == "/":
            return ((node.left, 1 / self.literal(node.right)),)
        if node.op == "*":
            if type(node.left) is Constant:
                return ((node.right, self.literal(node.left)),)
            if type(node.right) is Constant:
                return ((node.left, self.literal(node.right)),)
        if node.op == "**" and self.literal(node.right) == 1:
            return ((node.left, Fraction(1)),)
        return None

    def polynomial(self, root, depth=0):
        if id(root) in self.cache:
            return self.cache[id(root)]
        if depth > 16:
            raise _Decline("factor depth")
        self.audit(root)
        # Topological additive propagation counts a shared subexpression once,
        # even for a doubling DAG. Products recurse only into their factors.
        stack = [(root, False)]
        seen, order, outgoing = set(), [], {}
        while stack:
            self.tick()
            node, ready = stack.pop()
            ident = id(node)
            if ready:
                order.append(node)
            elif ident not in seen:
                seen.add(ident)
                edges = self.edges(node)
                outgoing[ident] = edges
                if edges is not None and len(stack) + len(edges) + 1 > _MAX_WORK - self.work:
                    raise _Decline("source fanout")
                stack.append((node, True))
                if edges is not None:
                    stack.extend((child, False) for child, _ in reversed(edges))
        weights = {id(root): Fraction(1)}
        result = {}

        def accumulate(monomial, value):
            self.tick()
            value = self.checked(result.get(monomial, Fraction(0)) + value)
            if value:
                result[monomial] = value
            else:
                result.pop(monomial, None)
            if len(result) > _MAX_TERMS:
                raise _Decline("polynomial size")

        for node in reversed(order):
            self.tick()
            scale = weights.pop(id(node), Fraction(0))
            if not scale:
                continue  # The full domain was already audited, including zeros.
            edges = outgoing[id(node)]
            if edges is not None:
                for child, coefficient in edges:
                    self.tick()
                    weights[id(child)] = self.checked(
                        weights.get(id(child), Fraction(0)) + scale * coefficient
                    )
            elif type(node) is Constant:
                accumulate((), scale * self.literal(node))
            elif type(node) is Variable:
                accumulate((self.indices[id(node)],), scale)
            elif node.op == "**" and self.literal(node.right) == 0:
                accumulate((), scale)
            else:
                left = self.polynomial(node.left, depth + 1)
                right = left if node.op == "**" else self.polynomial(node.right, depth + 1)
                if len(left) * len(right) > _MAX_TERMS:
                    raise _Decline("product size")
                for first, a in left.items():
                    for second, b in right.items():
                        monomial = tuple(sorted(first + second))
                        if len(monomial) > 2:
                            raise _Decline("degree exceeds two")
                        accumulate(monomial, scale * a * b)
        self.cache[id(root)] = result
        return result


@dataclass(frozen=True)
class _RankOne:
    a: tuple[Fraction, ...]
    t: tuple[Fraction, ...]
    weight: Fraction
    constant: Fraction
    lower: int
    upper: int
    objective: dict
    rows: tuple
    sign: int


def _recognize(model, source):
    variables = model._variables
    if model._objective is None or getattr(model._objective, "_is_placeholder", False):
        raise _Decline("source objective required")
    if getattr(model, "_builder", None) is not None:
        raise _Decline("builder representation")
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
        if getattr(model, name, None):
            raise _Decline("additional model semantics")
    for variable in variables:
        if (
            type(variable) is not Variable
            or variable.model is not model
            or variable.shape != ()
            or variable.var_type not in (VarType.BINARY, VarType.INTEGER)
            or float(variable.lb) != 0
            or float(variable.ub) != 1
        ):
            raise _Decline("full scalar Boolean domains required")
    if len({id(v) for v in variables}) != len(variables) or len({v.name for v in variables}) != len(
        variables
    ):
        raise _Decline("distinct variables required")
    lower, upper, rows = 0, len(variables), []
    for row in model._constraints:
        if type(row) is not Constraint or row.sense not in ("<=", ">=", "==") or row.rhs != 0:
            raise _Decline("plain normalized cardinality rows required")
        polynomial = source.polynomial(row.body)
        coefficient = polynomial.get((0,), 0)
        if (
            not coefficient
            or any(polynomial.get((i,), 0) != coefficient for i in range(len(variables)))
            or any(len(key) > 1 for key in polynomial)
        ):
            raise _Decline("full unweighted cardinality required")
        target = -polynomial.get((), 0) / coefficient
        sense = row.sense
        if coefficient < 0:
            sense = {"<=": ">=", ">=": "<=", "==": "=="}[sense]
        if sense in (">=", "=="):
            lower = max(lower, math.ceil(target))
        if sense in ("<=", "=="):
            upper = min(upper, math.floor(target))
        rows.append((polynomial, row.sense))
    if lower > upper:
        raise _Decline("empty count interval")
    if model._objective.sense not in (ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE):
        raise _Decline("objective sense")
    sign = 1 if model._objective.sense is ObjectiveSense.MINIMIZE else -1
    original = source.polynomial(model._objective.expression)
    polynomial = {key: sign * value for key, value in original.items()}
    n = len(variables)
    pivot = next((i for i in range(n) if polynomial.get((i, i), 0) < 0), None)
    if pivot is None:
        raise _Decline("negative rank-one quadratic required")
    weight = -polynomial[(pivot, pivot)]
    t = tuple(
        Fraction(1)
        if i == pivot
        else source.checked(-polynomial.get(tuple(sorted((pivot, i))), 0) / (2 * weight))
        for i in range(n)
    )
    for i in range(n):
        for j in range(i, n):
            source.tick()
            if polynomial.get((i, j), 0) != -weight * t[i] * t[j] * (1 if i == j else 2):
                raise _Decline("quadratic is not negative rank one")
    return _RankOne(
        tuple(polynomial.get((i,), Fraction(0)) for i in range(n)),
        t,
        weight,
        polynomial.get((), Fraction(0)),
        lower,
        upper,
        original,
        tuple(rows),
        sign,
    )


def _sweep(rank, source):
    """Complete exact kinetic sweep; return one attaining Boolean witness."""
    a, t, n = rank.a, rank.t, len(rank.a)
    events = {}
    for i, j in combinations(range(n), 2):
        source.tick()
        if t[i] != t[j]:
            event = source.checked((a[i] - a[j]) / (t[i] - t[j]))
            events.setdefault(event, []).append((i, j))
    order = sorted(range(n), key=lambda i: (t[i], a[i], i))
    position = [0] * n
    for slot, i in enumerate(order):
        position[i] = slot
    costs, weights = [Fraction(0)], [Fraction(0)]
    for i in order:
        costs.append(source.checked(costs[-1] + a[i]))
        weights.append(source.checked(weights[-1] + t[i]))
    best, best_event, best_count = None, None, None

    def consider(k, event):
        nonlocal best, best_event, best_count
        source.tick()
        if rank.lower <= k <= rank.upper:
            value = source.checked(rank.constant + costs[k] - rank.weight * weights[k] ** 2)
            if best is None or value < best:
                best, best_event, best_count = value, event, k

    for k in range(rank.lower, rank.upper + 1):
        consider(k, None)
    for event in sorted(events):
        source.tick()
        adjacency = {}
        for i, j in events[event]:
            adjacency.setdefault(i, []).append(j)
            adjacency.setdefault(j, []).append(i)
        remaining, changed = set(adjacency), set()
        while remaining:
            component, stack = set(), [next(iter(remaining))]
            while stack:
                source.tick()
                i = stack.pop()
                if i not in component:
                    component.add(i)
                    stack.extend(adjacency[i])
            remaining.difference_update(component)
            slots = sorted(position[i] for i in component)
            if slots[-1] - slots[0] + 1 != len(component):
                raise RuntimeError("noncontiguous kinetic event")
            reference = next(iter(component))
            for i in component:
                source.tick()
                if a[i] - a[reference] != event * (t[i] - t[reference]):
                    raise RuntimeError("unequal kinetic event scores")
            replacement = sorted(component, key=lambda i: (-t[i], i))
            for slot, i in zip(slots, replacement):
                order[slot], position[i] = i, slot
            for slot in slots:
                source.tick()
                i = order[slot]
                costs[slot + 1] = source.checked(costs[slot] + a[i])
                weights[slot + 1] = source.checked(weights[slot] + t[i])
                changed.add(slot + 1)
        # All simultaneous blocks are applied before evaluating the next open
        # interval. Persistent identical lines keep a deterministic tie order.
        for k in sorted(changed):
            consider(k, event)
    if best_event is None:
        witness_order = sorted(range(n), key=lambda i: (t[i], a[i], i))
    else:
        witness_order = sorted(range(n), key=lambda i: (a[i] - best_event * t[i], -t[i], i))
    point = [0] * n
    for i in witness_order[:best_count]:
        point[i] = 1
    return point, best, len(events)


def _chord(rank, source):
    """An attained linear chord gives an optional cheap exact certificate."""
    n = len(rank.a)
    extrema = []
    for reverse in (False, True):
        prefixes = [Fraction(0)]
        for value in sorted(rank.t, reverse=reverse):
            source.tick()
            prefixes.append(source.checked(prefixes[-1] + value))
        allowed = prefixes[rank.lower : rank.upper + 1]
        extrema.append(max(allowed) if reverse else min(allowed))
    lower, upper = extrema
    slope = source.checked(rank.weight * (lower + upper))
    scores = tuple(source.checked(a - slope * t) for a, t in zip(rank.a, rank.t))
    constant = source.checked(rank.constant + rank.weight * lower * upper)
    best = None
    candidates = []
    # Among tied score minimizers, the two tie orders give the smallest and
    # largest possible weight at each count. They include any endpoint attainer.
    for direction in (1, -1):
        order = sorted(range(n), key=lambda i: (scores[i], direction * rank.t[i], i))
        cost, weight = Fraction(0), Fraction(0)
        for k in range(n + 1):
            source.tick()
            if rank.lower <= k <= rank.upper:
                value = source.checked(constant + cost)
                if best is None or value < best:
                    best = value
                    candidates = []
                if value == best and weight in (lower, upper):
                    candidates.append((order, k))
            if k < n:
                cost = source.checked(cost + scores[order[k]])
                weight = source.checked(weight + rank.t[order[k]])
    if candidates:
        order, count = candidates[0]
        point = [0] * n
        for i in order[:count]:
            point[i] = 1
        return point, best
    return None


def solve_concave_cardinality(model, *, started, deadline):
    """Return a complete exact result, or decline without modifying the model."""
    if (
        type(model) is not Model
        or not 1 <= len(model._variables) <= _MAX_N
        or not 1 <= len(model._constraints) <= _MAX_ROWS
    ):
        return None
    source = _Source(model._variables, deadline)
    try:
        rank = _recognize(model, source)
        chord = _chord(rank, source)
        if chord is None:
            point, optimum, events = _sweep(rank, source)
        else:
            (point, optimum), events = chord, 0

        def evaluate(polynomial):
            value = Fraction(0)
            for key, coefficient in polynomial.items():
                source.tick()
                value = source.checked(value + coefficient * math.prod(point[i] for i in key))
            return value

        for polynomial, sense in rank.rows:
            value = evaluate(polynomial)
            if (
                (sense == "==" and value != 0)
                or (sense == "<=" and value > 0)
                or (sense == ">=" and value < 0)
            ):
                raise RuntimeError("source cardinality witness failed")
        exact = evaluate(rank.objective)
        if rank.sign * exact != optimum:
            raise RuntimeError("source objective witness failed")
        value = float(exact)
        if not math.isfinite(value) or abs(value) >= SENTINEL_THRESHOLD or Fraction(value) != exact:
            raise _Decline("objective outside publication range or representation")
        source.tick()
        elapsed = time.perf_counter() - started
        return SolveResult(
            status="optimal",
            objective=value,
            bound=value,
            gap=0.0,
            x={v.name: np.asarray(point[i], dtype=float) for i, v in enumerate(model._variables)},
            wall_time=elapsed,
            python_time=elapsed,
            node_count=0,
            bound_valid=True,
            gap_certified=True,
            bound_source="exact_search",
            termination="exhausted",
            algorithm_route="concave-cardinality: exact rank-one certificate",
            solver_stats={
                "concave_cardinality/solved": 1,
                "concave_cardinality/events": events,
                "concave_cardinality/work": source.work,
                "concave_cardinality/chord": int(chord is not None),
            },
        )
    except _Decline:
        return None
