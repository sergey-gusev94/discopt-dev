"""Exact bounded count search for ordered assignment cliques.

Nondecreasing pair-distance costs and Monge item costs have a common optimum
made of consecutive group blocks. Affine count quotas are then checked in a
small exact count search. Unsupported sources decline without model mutation.
The derivation and deliberate recognition limits are in docs/dev/constrained-counts.md.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction as Q
from itertools import combinations

import numpy as np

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
from discopt.solvers._gap import BOUND_INF

_ADDITIONAL_SEMANTICS = (
    "_parameters",
    "_builder",
    "_builder_linear_blocks",
    "_builder_linear_objective",
    "_builder_quadratic_objective",
    "_complementarities",
    "_gdp_factory_disjunctions",
    "_gdp_factory_disjuncts",
    "_atan2_preconditions",
    "_piecewise_domains",
    "_ro_sign_preconditions",
)
_MAX_SUM_FANOUT = 4096


class _Unsupported(Exception):
    pass


class _Source:
    """One solve's exact scalar polynomial reader and bounded work account."""

    def __init__(self, variables, deadline):
        self.columns = {id(v): i for i, v in enumerate(variables)}
        self.deadline = deadline
        self.work = 0
        self.records = 0
        self.cache = {}
        self.nodes = {}

    @staticmethod
    def signature(node):
        kind = type(node)
        if kind is SumOverExpression and len(node.terms) > _MAX_SUM_FANOUT:
            raise _Unsupported("source fanout allowance")
        shape = getattr(node, "shape", None)
        if kind is Constant:
            return kind, shape, float(node.value)
        if kind is Variable:
            return (
                kind,
                shape,
                id(node.model),
                node.name,
                node.var_type,
                float(node.lb),
                float(node.ub),
            )
        if kind is BinaryOp:
            return kind, shape, node.op, id(node.left), id(node.right)
        if kind is UnaryOp:
            return kind, shape, node.op, id(node.operand)
        return kind, shape, tuple(id(child) for child in node.terms)

    def unchanged(self):
        for node, signature in self.nodes.values():
            self.tick()
            if self.signature(node) != signature:
                raise _Unsupported("source changed during proof")

    def tick(self, amount=1):
        self.work += amount
        if self.work > 1_000_000 or time.perf_counter() >= self.deadline:
            raise _Unsupported("source/search allowance")

    def rational(self, value):
        self.tick()
        value = Q(value)
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 512:
            raise _Unsupported("coefficient size")
        return value

    def constant(self, expr):
        if type(expr) is not Constant or expr.value.shape != ():
            raise _Unsupported("scalar constant required")
        value = float(expr.value)
        if not math.isfinite(value):
            raise _Unsupported("finite constant required")
        return self.rational(value)

    def polynomial(self, root):
        # Parse every operand before combining it: 0*(1/x), an unsupported
        # function raised to zero, and cancellation retain their domain guards.
        stack = [(root, False)]
        active = set()
        while stack:
            self.tick()
            node, ready = stack.pop()
            key = id(node)
            if key in self.cache:
                continue
            if not ready:
                if key in active:
                    raise _Unsupported("cyclic source")
                if getattr(node, "shape", None) != ():
                    raise _Unsupported("scalar expressions required")
                if type(node) is Constant:
                    result = {(): self.constant(node)}
                elif type(node) is Variable:
                    if key not in self.columns:
                        raise _Unsupported("foreign variable")
                    result = {(self.columns[key],): Q(1)}
                else:
                    if type(node) is BinaryOp and node.op in ("+", "-", "*", "/", "**"):
                        children = (node.left, node.right)
                        if node.op == "/" and not self.constant(node.right):
                            raise _Unsupported("zero denominator")
                        if node.op == "**" and self.constant(node.right) not in (0, 1, 2):
                            raise _Unsupported("quadratic powers required")
                    elif type(node) is UnaryOp and node.op in ("neg", "-"):
                        children = (node.operand,)
                    elif type(node) is SumOverExpression:
                        children = node.terms
                    else:
                        raise _Unsupported("polynomial syntax required")
                    if len(children) > _MAX_SUM_FANOUT:
                        raise _Unsupported("source fanout allowance")
                    active.add(key)
                    self.nodes[key] = (node, self.signature(node))
                    stack.append((node, True))
                    stack.extend((child, False) for child in reversed(children))
                    continue
            else:
                active.remove(key)
                if self.signature(node) != self.nodes[key][1]:
                    raise _Unsupported("source changed during reading")
                if type(node) is SumOverExpression:
                    parts = [(self.cache[id(c)], Q(1)) for c in node.terms]
                elif type(node) is UnaryOp:
                    parts = [(self.cache[id(node.operand)], Q(-1))]
                else:
                    left = self.cache[id(node.left)]
                    right = self.cache[id(node.right)]
                    if node.op in ("+", "-"):
                        parts = [(left, Q(1)), (right, Q(1 if node.op == "+" else -1))]
                    elif node.op == "/":
                        parts = [(left, 1 / self.constant(node.right))]
                    elif node.op == "**":
                        exponent = self.constant(node.right)
                        if exponent == 0:
                            parts = [({(): Q(1)}, Q(1))]
                        elif exponent == 1:
                            parts = [(left, Q(1))]
                        else:
                            parts = [(self.multiply(left, left), Q(1))]
                    else:
                        parts = [(self.multiply(left, right), Q(1))]
                result = {}
                for part, scale in parts:
                    for monomial, coefficient in part.items():
                        result[monomial] = self.rational(
                            result.get(monomial, Q(0)) + coefficient * scale
                        )
            result = {m: c for m, c in result.items() if c}
            self.records += len(result)
            if len(result) > 4096 or self.records > 400_000:
                raise _Unsupported("polynomial storage allowance")
            self.cache[key] = result
            self.nodes.setdefault(key, (node, self.signature(node)))
        return self.cache[id(root)]

    def multiply(self, left, right):
        result = {}
        for a, ca in left.items():
            for b, cb in right.items():
                self.tick()
                if len(a) + len(b) > 2:
                    raise _Unsupported("quadratic source required")
                key = tuple(sorted(a + b))
                result[key] = self.rational(result.get(key, Q(0)) + ca * cb)
                if len(result) > 4096:
                    raise _Unsupported("quadratic expansion allowance")
        return result


def _recognize(model, source):
    variables = model._variables
    if model._objective is None or getattr(model._objective, "_is_placeholder", False):
        raise _Unsupported("explicit objective required")
    if model._objective.sense not in (ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE):
        raise _Unsupported("objective sense")
    # The source contract includes all semantics, not only ordinary rows.
    for name in _ADDITIONAL_SEMANTICS:
        if getattr(model, name, None):
            raise _Unsupported("additional model semantics")
    for v in variables:
        if (
            type(v) is not Variable
            or v.model is not model
            or v.shape != ()
            or v.var_type not in (VarType.BINARY, VarType.INTEGER)
            or float(v.lb) != 0
            or float(v.ub) != 1
        ):
            raise _Unsupported("full scalar binary domains required")
    if len({v.name for v in variables}) != len(variables):
        raise _Unsupported("distinct output names required")
    sign = 1 if model._objective.sense is ObjectiveSense.MINIMIZE else -1
    original = source.polynomial(model._objective.expression)
    objective = {m: sign * c for m, c in original.items()}
    linear = [Q(0)] * len(variables)
    edges = {}
    neighbors = [set() for _ in variables]
    for monomial, value in objective.items():
        if len(monomial) == 1 or len(monomial) == 2 and monomial[0] == monomial[1]:
            linear[monomial[0]] += value  # x^2=x on the verified binary domain.
        elif len(monomial) == 2:
            i, j = monomial
            edges[i, j] = value
            neighbors[i].add(j)
            neighbors[j].add(i)

    # Nonzero pair components identify the choice groups before interpreting
    # rows, so a count quota cannot be mistaken for an item assignment row.
    groups = []
    unseen = set(range(len(variables)))
    while unseen:
        pending = [min(unseen)]
        component = set()
        while pending:
            source.tick()
            v = pending.pop()
            if v not in component:
                component.add(v)
                pending.extend(neighbors[v] - component)
        unseen.difference_update(component)
        if not 3 <= len(component) <= 32 or any(
            len(neighbors[v]) != len(component) - 1 for v in component
        ):
            raise _Unsupported("complete nonzero group cliques required")
        groups.append(tuple(sorted(component)))
    n = len(groups[0])
    gcount = len(groups)
    if not 2 <= gcount <= 6 or any(len(group) != n for group in groups):
        raise _Unsupported("equal group dimensions")
    owner = {column: g for g, group in enumerate(groups) for column in group}
    parsed_rows = []
    items = []
    covered = set()
    extras = []
    for row in model._constraints:
        source.tick()
        if type(row) is not Constraint or row.rhs != 0 or row.sense not in ("==", "<=", ">="):
            raise _Unsupported("ordinary normalized rows required")
        poly = source.polynomial(row.body)
        if any(len(m) > 1 for m in poly):
            raise _Unsupported("affine rows required")
        parsed_rows.append((row.sense, poly))
        cols = [m[0] for m in poly if m]
        weights = {poly[(v,)] for v in cols}
        assignment = (
            row.sense == "=="
            and len(cols) == gcount
            and len(weights) == 1
            and poly.get((), Q(0)) == -next(iter(weights))
            and len({owner[v] for v in cols}) == gcount
        )
        if assignment:
            if covered.intersection(cols):
                raise _Unsupported("assignment partition required")
            covered.update(cols)
            items.append(tuple(next(v for v in cols if owner[v] == g) for g in range(gcount)))
        else:
            extras.append((row.sense, poly))
    if len(items) != n or len(covered) != len(variables):
        raise _Unsupported("full item assignment partition required")

    def edge(i, j, g):
        return edges[tuple(sorted((items[i][g], items[j][g])))]

    # At least one strictly increasing group profile identifies an ordering.
    # Tied/zero profiles are not guessed; every recovered distance is checked.
    order = None
    for g in range(gcount):
        source.tick()
        _, a, b = max((edge(i, j, g), i, j) for i, j in combinations(range(n), 2))
        candidate = (a, *sorted((i for i in range(n) if i != a), key=lambda i: edge(a, i, g)))
        distances = [edge(candidate[0], candidate[d], g) for d in range(1, n)]
        if all(distances[d] < distances[d + 1] for d in range(n - 2)) and all(
            edge(candidate[i], candidate[j], g) == distances[j - i - 1]
            for i, j in combinations(range(n), 2)
        ):
            order = candidate
            break
    if order is None:
        raise _Unsupported("identifiable ordered profile required")
    items = [items[i] for i in order]
    profiles = []
    for g in range(gcount):
        profile = [edges[tuple(sorted((items[0][g], items[d][g])))] for d in range(1, n)]
        if any(profile[d] > profile[d + 1] for d in range(n - 2)):
            raise _Unsupported("nondecreasing pair profiles required")
        for i, j in combinations(range(n), 2):
            source.tick()
            if edges[tuple(sorted((items[i][g], items[j][g])))] != profile[j - i - 1]:
                raise _Unsupported("common Toeplitz order required")
        profiles.append(profile)

    # Monge order, if it exists, sorts endpoint differences descending. Ties
    # have identical increments under any valid order; adjacent tests suffice.
    group_order = sorted(range(gcount), key=lambda g: linear[items[0][g]] - linear[items[-1][g]])
    items = [tuple(row[g] for g in group_order) for row in items]
    profiles = [profiles[g] for g in group_order]
    costs = [[linear[v] for v in row] for row in items]
    for i in range(n - 1):
        for g in range(gcount - 1):
            source.tick()
            if costs[i][g] + costs[i + 1][g + 1] > costs[i][g + 1] + costs[i + 1][g]:
                raise _Unsupported("Monge item costs required")

    quotas = []
    nontrivial = any(costs[i][g] != costs[0][g] for i in range(1, n) for g in range(gcount))
    for sense, poly in extras:
        group_weights = [poly.get((items[0][g],), Q(0)) for g in range(gcount)]
        potential = [poly.get((items[i][0],), Q(0)) - group_weights[0] for i in range(n)]
        if any(
            poly.get((items[i][g],), Q(0)) != potential[i] + group_weights[g]
            for i in range(n)
            for g in range(gcount)
        ):
            raise _Unsupported("count-only side rows required")
        offset = poly.get((), Q(0)) + sum(potential)
        quotas.append((sense, group_weights, offset))
        low = offset + n * min(group_weights)
        high = offset + n * max(group_weights)
        nontrivial |= not (
            (sense == "<=" and high <= 0)
            or (sense == ">=" and low >= 0)
            or (sense == "==" and low == high == 0)
        )
    if not nontrivial:
        raise _Unsupported("ordinary unconstrained uniform case has its own producer")
    return sign, original, objective, parsed_rows, items, profiles, costs, quotas


def _satisfies(sense, value):
    return value == 0 if sense == "==" else value <= 0 if sense == "<=" else value >= 0


def _best_counts(source, items, profiles, costs, quotas):
    n, groups = len(items), len(profiles)
    pair_cost = [[Q(0)] * (n + 1) for _ in range(groups)]
    prefix = [[Q(0)] * (n + 1) for _ in range(groups)]
    for g in range(groups):
        for k in range(1, n + 1):
            source.tick()
            pair_cost[g][k] = pair_cost[g][k - 1] + sum(profiles[g][: k - 1])
            prefix[g][k] = prefix[g][k - 1] + costs[k - 1][g]
    lower, upper = [0] * groups, [n] * groups
    coupled = []
    for sense, weights, offset in quotas:
        for g in range(groups):
            others = {weights[j] for j in range(groups) if j != g}
            if len(others) == 1:
                base = next(iter(others))
                allowed = [
                    k
                    for k in range(n + 1)
                    if _satisfies(sense, offset + base * n + (weights[g] - base) * k)
                ]
                if not allowed:
                    return None, 0, "empty_quota"
                lower[g] = max(lower[g], min(allowed))
                upper[g] = min(upper[g], max(allowed))
                break
        else:
            coupled.append((sense, weights, offset))
    if any(lo > hi for lo, hi in zip(lower, upper)) or sum(lower) > n or sum(upper) < n:
        return None, 0, "empty_quota"

    if not coupled:
        states = {0: (Q(0), ())}
        transitions = 0
        for g in range(groups):
            following = {}
            for used, (value, chosen) in states.items():
                for count in range(lower[g], min(upper[g], n - used) + 1):
                    source.tick()
                    transitions += 1
                    end = used + count
                    proposal = (
                        value + pair_cost[g][count] + prefix[g][end] - prefix[g][used],
                        chosen + (count,),
                    )
                    if end not in following or proposal < following[end]:
                        following[end] = proposal
            states = following
        return states.get(n), transitions, "dynamic_program"

    best = None
    visited = 0

    def search(chosen, remaining, value):
        nonlocal best, visited
        source.tick()
        g = len(chosen)
        for sense, weights, offset in coupled:
            current = offset + sum(weights[j] * chosen[j] for j in range(g))
            low = current + remaining * min(weights[g:])
            high = current + remaining * max(weights[g:])
            if (
                sense == "<="
                and low > 0
                or sense == ">="
                and high < 0
                or sense == "=="
                and not low <= 0 <= high
            ):
                return
        lo = max(lower[g], remaining - sum(upper[g + 1 :]))
        hi = min(upper[g], remaining - sum(lower[g + 1 :]))
        choices = range(lo, hi + 1)
        start = n - remaining
        for count in choices:
            source.tick()
            candidate = chosen + (count,)
            candidate_value = (
                value + pair_cost[g][count] + prefix[g][start + count] - prefix[g][start]
            )
            if g + 1 < groups:
                search(candidate, remaining - count, candidate_value)
            else:
                visited += 1
                if visited > 20_000:
                    raise _Unsupported("complete count search allowance")
                if all(
                    _satisfies(s, c + sum(w[j] * candidate[j] for j in range(groups)))
                    for s, w, c in coupled
                ):
                    proposal = (candidate_value, candidate)
                    if best is None or proposal < best:
                        best = proposal

    search((), n, Q(0))
    return best, visited, "enumeration"


def solve_constrained_counts(model, *, started, deadline):
    """Return a fully checked finite optimum, otherwise leave the solver alone."""
    if (
        type(model) is not Model
        or not 6 <= len(model._variables) <= 192
        or not 3 <= len(model._constraints) <= 96
        or model._objective is None
    ):
        return None
    source = _Source(model._variables, deadline)
    try:
        # A source-owned proof must not be published for a changed row, column,
        # objective or domain, even if the old optimum remains feasible there.
        columns = tuple(id(v) for v in model._variables)
        row_owners = tuple((id(r), id(r.body), r.sense, r.rhs) for r in model._constraints)
        objective_owner = (
            id(model._objective),
            id(model._objective.expression),
            model._objective.sense,
        )
        _, original, objective, rows, items, profiles, costs, quotas = _recognize(model, source)
        answer, visited, method = _best_counts(source, items, profiles, costs, quotas)
        if answer is None:
            # A bounded source refusal and a proved empty count set must not
            # be confused. Leave infeasibility publication to the ordinary solver.
            return None
        value, counts = answer
        point = [0] * len(model._variables)
        cursor = 0
        for g, count in enumerate(counts):
            for i in range(cursor, cursor + count):
                point[items[i][g]] = 1
            cursor += count

        def evaluate(poly):
            total = Q(0)
            for key, coefficient in poly.items():
                source.tick()
                total += coefficient * math.prod(point[i] for i in key)
            return total

        if any(not _satisfies(sense, evaluate(poly)) for sense, poly in rows):
            raise ArithmeticError("constrained count reconstruction violates an original row")
        if evaluate(objective) != objective.get((), Q(0)) + value:
            raise ArithmeticError("constrained count lower bound is not attained")
        exact = evaluate(original)
        floating = float(exact)
        if not math.isfinite(floating) or abs(floating) >= BOUND_INF or Q(floating) != exact:
            raise _Unsupported("nonrepresentable exact objective")
        source.unchanged()
        if (
            columns != tuple(id(v) for v in model._variables)
            or row_owners != tuple((id(r), id(r.body), r.sense, r.rhs) for r in model._constraints)
            or objective_owner
            != (id(model._objective), id(model._objective.expression), model._objective.sense)
        ):
            raise _Unsupported("model ownership changed during proof")
        for name in _ADDITIONAL_SEMANTICS:
            if getattr(model, name, None):
                raise _Unsupported("model semantics changed during proof")
        source.tick()
        elapsed = time.perf_counter() - started
        return SolveResult(
            status="optimal",
            objective=floating,
            bound=floating,
            gap=0.0,
            x={v.name: np.asarray(point[i], dtype=float) for i, v in enumerate(model._variables)},
            wall_time=elapsed,
            python_time=elapsed,
            node_count=0,
            gap_certified=True,
            bound_valid=True,
            bound_source="exact_search",
            termination="exhausted",
            algorithm_route="constrained-counts: exact ordered block search",
            solver_stats={
                "constrained_counts/solved": 1,
                "constrained_counts/items": len(items),
                "constrained_counts/groups": len(profiles),
                "constrained_counts/completed_steps": visited,
                "constrained_counts/dynamic_program": int(method == "dynamic_program"),
            },
        )
    except _Unsupported:
        return None
