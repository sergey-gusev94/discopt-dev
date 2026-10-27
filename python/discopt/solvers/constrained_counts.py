"""Exact bounded count search for ordered assignment cliques.

Nondecreasing pair-distance costs and Monge item costs have a common optimum
made of consecutive group blocks. Affine count quotas are then checked in a
small exact count search. Unsupported sources decline without model mutation.
The derivation and deliberate recognition limits are in docs/dev/constrained-counts.md.
"""

from __future__ import annotations

import heapq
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
    "_gauss_newton_hessian",
)
_MAX_SUM_FANOUT = 16_384
_MAX_POLYNOMIAL_TERMS = 16_384
_MAX_COUNT_STATES = 100_000
_MAX_COUNT_TRANSITIONS = 5_000_000
_MAX_OPEN_STARTS = 2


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
        self.raw_order = []
        self.raw_recorded = set()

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
        if self.work > 6_000_000 or time.perf_counter() >= self.deadline:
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
        # Validate the complete DAG before any algebraic simplification. Only
        # additive chains are kept implicit: each nonadditive operand still
        # receives a complete polynomial, including operands erased by zero.
        stack = [(root, False)]
        active = set()
        complete = set()
        order = []
        children_by_id = {}
        needed = {id(root)}
        while stack:
            self.tick()
            node, ready = stack.pop()
            key = id(node)
            if key in complete:
                continue
            if ready:
                active.remove(key)
                complete.add(key)
                order.append(node)
                if key not in self.raw_recorded:
                    self.raw_recorded.add(key)
                    self.raw_order.append(node)
                continue
            if key in active:
                raise _Unsupported("cyclic source")
            if getattr(node, "shape", None) != ():
                raise _Unsupported("scalar expressions required")
            kind = type(node)
            additive = False
            if kind is Constant:
                self.constant(node)
                children = ()
            elif kind is Variable:
                if key not in self.columns:
                    raise _Unsupported("foreign variable")
                children = ()
            elif kind is BinaryOp and node.op in ("+", "-", "*", "/", "**"):
                children = (node.left, node.right)
                additive = node.op in ("+", "-")
                if node.op == "/" and not self.constant(node.right):
                    raise _Unsupported("zero denominator")
                if node.op == "**" and self.constant(node.right) not in (0, 1, 2):
                    raise _Unsupported("quadratic powers required")
            elif kind is UnaryOp and node.op == "neg":
                children = (node.operand,)
                additive = True
            elif kind is SumOverExpression:
                if len(node.terms) > _MAX_SUM_FANOUT:
                    raise _Unsupported("source fanout allowance")
                children = node.terms
                additive = True
            else:
                raise _Unsupported("polynomial syntax required")
            if len(stack) + len(children) + 1 > 100_000:
                raise _Unsupported("pending source allowance")
            # Charge the edges before scheduling them, not after allocation.
            self.tick(len(children))
            signature = self.signature(node)
            if key in self.nodes and self.nodes[key][1] != signature:
                raise _Unsupported("source changed during reading")
            if key not in self.nodes and len(self.nodes) >= 100_000:
                raise _Unsupported("source node allowance")
            self.nodes[key] = (node, signature)
            children_by_id[key] = children
            if not additive:
                needed.update(id(child) for child in children)
            active.add(key)
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(children))

        position = {id(node): i for i, node in enumerate(order)}
        for node in order:
            self.tick()
            key, kind = id(node), type(node)
            if self.signature(node) != self.nodes[key][1]:
                raise _Unsupported("source changed during reading")
            if key in self.cache:
                continue
            additive = (
                kind is SumOverExpression
                or kind is UnaryOp
                or kind is BinaryOp
                and node.op in ("+", "-")
            )
            if additive and key not in needed:
                continue
            if kind is Constant:
                result = {(): self.constant(node)}
            elif kind is Variable:
                result = {(self.columns[key],): Q(1)}
            elif additive:
                result = {}
                scales = {key: Q(1)}
                pending = [-position[key]]
                while pending:
                    self.tick()
                    current = order[-heapq.heappop(pending)]
                    current_id = id(current)
                    scale = scales.pop(current_id)
                    if not scale:
                        continue
                    current_kind = type(current)
                    if current_id in self.cache:
                        for monomial, coefficient in self.cache[current_id].items():
                            value = self.rational(result.get(monomial, Q(0)) + scale * coefficient)
                            if value:
                                result[monomial] = value
                            else:
                                result.pop(monomial, None)
                        if len(result) > _MAX_POLYNOMIAL_TERMS:
                            raise _Unsupported("polynomial storage allowance")
                        continue
                    for j, child in enumerate(children_by_id[current_id]):
                        self.tick()
                        child_id = id(child)
                        negative = current_kind is UnaryOp or (
                            current_kind is BinaryOp and current.op == "-" and j == 1
                        )
                        contribution = -scale if negative else scale
                        if child_id not in scales:
                            scales[child_id] = contribution
                            heapq.heappush(pending, -position[child_id])
                        else:
                            scales[child_id] = self.rational(scales[child_id] + contribution)
            else:
                left = self.cache[id(node.left)]
                right = self.cache[id(node.right)]
                if node.op == "*":
                    result = self.multiply(left, right)
                elif node.op == "/":
                    divisor = self.constant(node.right)
                    result = {m: self.rational(c / divisor) for m, c in left.items()}
                else:
                    exponent = self.constant(node.right)
                    result = (
                        {(): Q(1)}
                        if exponent == 0
                        else dict(left)
                        if exponent == 1
                        else self.multiply(left, left)
                    )
            result = {m: c for m, c in result.items() if c}
            self.records += len(result)
            if len(result) > _MAX_POLYNOMIAL_TERMS or self.records > 400_000:
                raise _Unsupported("polynomial storage allowance")
            self.cache[key] = result
        return self.cache[id(root)]

    def raw_values(self, point):
        """Replay every raw scalar node at the witness before cancellation.

        Polynomial cancellation can conceal a huge additive intermediate.
        The complete raw postorder includes erased/shared children too; each
        exact value and every partial n-ary sum must fit the rational cap.
        """
        values = {}
        for node in self.raw_order:
            self.tick()
            if self.signature(node) != self.nodes[id(node)][1]:
                raise _Unsupported("source changed during witness evaluation")
            kind = type(node)
            if kind is Constant:
                value = self.constant(node)
            elif kind is Variable:
                value = Q(point[self.columns[id(node)]])
            elif kind is UnaryOp:
                value = -values[id(node.operand)]
            elif kind is SumOverExpression:
                value = Q(0)
                for child in node.terms:
                    value = self.rational(value + values[id(child)])
            else:
                left, right = values[id(node.left)], values[id(node.right)]
                if node.op == "+":
                    value = left + right
                elif node.op == "-":
                    value = left - right
                elif node.op == "*":
                    value = left * right
                elif node.op == "/":
                    value = left / right
                else:
                    value = left ** int(right)
            values[id(node)] = self.rational(value)
        return values

    def multiply(self, left, right):
        result = {}
        for a, ca in left.items():
            for b, cb in right.items():
                self.tick()
                if len(a) + len(b) > 2:
                    raise _Unsupported("quadratic source required")
                key = tuple(sorted(a + b))
                result[key] = self.rational(result.get(key, Q(0)) + ca * cb)
                if len(result) > _MAX_POLYNOMIAL_TERMS:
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
            # x^2=x on the verified binary domain.
            linear[monomial[0]] = source.rational(linear[monomial[0]] + value)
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
        if not 3 <= len(component) <= 48 or any(
            len(neighbors[v]) != len(component) - 1 for v in component
        ):
            raise _Unsupported("complete nonzero group cliques required")
        groups.append(tuple(sorted(component)))
    n = len(groups[0])
    gcount = len(groups)
    if not 2 <= gcount <= 8 or any(len(group) != n for group in groups):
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
    # Remove item potentials: p_i+q_g only adds the fixed sum of p_i to
    # group-uniform fees, so it does not create a new constrained-count class.
    nontrivial = any(
        costs[i][g] - costs[i][0] != costs[0][g] - costs[0][0]
        for i in range(1, n)
        for g in range(1, gcount)
    )
    for sense, poly in extras:
        group_weights = [poly.get((items[0][g],), Q(0)) for g in range(gcount)]
        potential = [
            source.rational(poly.get((items[i][0],), Q(0)) - group_weights[0]) for i in range(n)
        ]
        if any(
            poly.get((items[i][g],), Q(0)) != potential[i] + group_weights[g]
            for i in range(n)
            for g in range(gcount)
        ):
            raise _Unsupported("count-only side rows required")
        offset = poly.get((), Q(0))
        for value in potential:
            offset = source.rational(offset + value)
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


def _interval_quota(source, n, weights, offset, sense):
    """Return an exact interval-count row, or None for a general count row."""
    levels = sorted(set(weights))
    if len(levels) != 2:
        return None
    alternatives = []
    for base, level in (levels, levels[::-1]):
        selected = [g for g, value in enumerate(weights) if value == level]
        if selected != list(range(selected[0], selected[-1] + 1)):
            continue
        allowed = []
        for count in range(n + 1):
            source.tick()
            if _satisfies(sense, offset + base * n + (level - base) * count):
                allowed.append(count)
        lo, hi = (min(allowed), max(allowed)) if allowed else (1, 0)
        # A prefix needs no saved starting total. In particular, canonicalize
        # a suffix to its prefix complement when both representations exist.
        alternatives.append((selected[0] != 0, selected[0], selected[-1], lo, hi))
    if not alternatives:
        return None
    return min(alternatives)[1:]


def _interval_counts(source, n, groups, pair_cost, prefix, lower, upper, intervals):
    """Complete count-prefix DP with at most two remembered start prefixes.

    At boundary g the first g groups have used S_g items. A future row [a,b]
    needs S_a only while a<g<=b; S_0 is known and S_g is the state's used total.
    Equal states have the same feasible continuations and future block costs.
    """
    starts = [
        sorted({a for a, b, _, _ in intervals if 0 < a < boundary <= b})
        for boundary in range(groups + 1)
    ]
    if any(len(active) > _MAX_OPEN_STARTS for active in starts):
        return None  # Eligibility failure; the caller retains general enumeration.
    ending = [[row for row in intervals if row[1] == g] for g in range(groups)]
    states = {(0,): (Q(0), ())}
    transitions = 0
    for g in range(groups):
        following = {}
        suffix_low, suffix_high = sum(lower[g + 1 :]), sum(upper[g + 1 :])
        for key, (value, chosen) in states.items():
            source.tick()
            used = key[0]
            saved = dict(zip(starts[g], key[1:]))
            lo = max(lower[g], n - used - suffix_high)
            hi = min(upper[g], n - used - suffix_low)
            for count in range(lo, hi + 1):
                transitions += 1
                if transitions > _MAX_COUNT_TRANSITIONS:
                    raise _Unsupported("interval count transition allowance")
                source.tick(1 + len(ending[g]))
                end = used + count
                # The start at this group is implicit in the old used total;
                # no temporary expanded frontier needs to be allocated.
                if any(
                    not low <= end - (0 if a == 0 else used if a == g else saved[a]) <= high
                    for a, _, low, high in ending[g]
                ):
                    continue
                next_key = (end, *(used if a == g else saved[a] for a in starts[g + 1]))
                proposal = (
                    source.rational(value + pair_cost[g][count] + prefix[g][end] - prefix[g][used]),
                    chosen + (count,),
                )
                if next_key not in following:
                    if len(following) >= _MAX_COUNT_STATES:
                        raise _Unsupported("interval count state allowance")
                    following[next_key] = proposal
                elif proposal < following[next_key]:
                    following[next_key] = proposal
        states = following
    return states.get((n,)), transitions, "interval_dynamic_program"


def _best_counts(source, items, profiles, costs, quotas):
    n, groups = len(items), len(profiles)
    pair_cost = [[Q(0)] * (n + 1) for _ in range(groups)]
    prefix = [[Q(0)] * (n + 1) for _ in range(groups)]
    for g in range(groups):
        for k in range(1, n + 1):
            pair_cost[g][k] = source.rational(pair_cost[g][k - 1] + sum(profiles[g][: k - 1]))
            prefix[g][k] = source.rational(prefix[g][k - 1] + costs[k - 1][g])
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
                        source.rational(
                            value + pair_cost[g][count] + prefix[g][end] - prefix[g][used]
                        ),
                        chosen + (count,),
                    )
                    if end not in following or proposal < following[end]:
                        following[end] = proposal
            states = following
        return states.get(n), transitions, "dynamic_program"

    intervals = []
    for sense, weights, offset in coupled:
        interval = _interval_quota(source, n, weights, offset, sense)
        if interval is None:
            break
        if interval[2] > interval[3]:
            return None, 0, "empty_quota"
        intervals.append(interval)
    else:
        result = _interval_counts(source, n, groups, pair_cost, prefix, lower, upper, intervals)
        if result is not None:
            return result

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
            candidate_value = source.rational(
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
        or not 6 <= len(model._variables) <= 512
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
                total = source.rational(total + coefficient * math.prod(point[i] for i in key))
            return total

        raw = source.raw_values(point)
        row_values = [evaluate(poly) for _, poly in rows]
        if any(raw[owner[1]] != value for owner, value in zip(row_owners, row_values)):
            raise ArithmeticError("raw original rows disagree with polynomial reconstruction")
        if any(not _satisfies(sense, value) for (sense, _), value in zip(rows, row_values)):
            raise ArithmeticError("constrained count reconstruction violates an original row")
        if evaluate(objective) != objective.get((), Q(0)) + value:
            raise ArithmeticError("constrained count lower bound is not attained")
        exact = evaluate(original)
        if raw[objective_owner[1]] != exact:
            raise ArithmeticError("raw original objective disagrees with polynomial reconstruction")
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
                "constrained_counts/dynamic_program": int(method != "enumeration"),
                "constrained_counts/interval_dynamic_program": int(
                    method == "interval_dynamic_program"
                ),
            },
        )
    except _Unsupported:
        return None
