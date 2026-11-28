"""Exact original-model assignment/path certificates.

The entry helper returns before ordinary solving. Refusal owns no solver
arguments, budget or persistent model mutation. Only admitted certificates are
kept until the existing solve owner finalizes the result.
"""
from dataclasses import dataclass, field
from fractions import Fraction as Q
import math
import os
import time
import weakref


class Refuse(Exception):
    pass


@dataclass
class Work:
    deadline: float
    left: int = 20_000_000
    visits: int = 0
    arcs: int = 100_000_000

    def spend(self, n=1):
        self.left -= n
        if self.left < 0 or time.perf_counter() >= self.deadline:
            raise Refuse("work/deadline")

    def visit(self):
        self.visits += 1
        if self.visits > 8_000_000:
            raise Refuse("source visits")
        if self.visits % 1024 == 0:
            self.spend()

    def rational(self, x):
        if x.numerator.bit_length() > 512 or x.denominator.bit_length() > 512:
            raise Refuse("rational bits")
        return x

    def arc(self):
        self.arcs -= 1
        if self.arcs < 0:
            raise Refuse("path work")
        if self.arcs % 1024 == 0:
            self.spend()


def integer(x):
    x = float(x)
    if not math.isfinite(x) or abs(x) > 2**53 or not x.is_integer():
        raise Refuse("noninteger source")
    return int(x)


@dataclass
class Polynomial:
    terms: dict
    magnitude: int
    operations: int


def polynomial(expr, indices, work, linear=False):
    from discopt.modeling.core import BinaryOp, Constant, SumOverExpression, UnaryOp, Variable

    pending = [(expr, False)]
    values = []
    while pending:
        node, ready = pending.pop()
        if not ready:
            work.visit()
            if type(node) is Variable:
                if id(node) not in indices:
                    raise Refuse("foreign variable")
                values.append(Polynomial({(indices[id(node)],): 1}, 1, 0))
                continue
            if type(node) is Constant:
                if node.value.shape:
                    raise Refuse("shaped constant")
                c = integer(node.value)
                values.append(Polynomial({(): c}, abs(c), 0))
                continue
            if type(node) is BinaryOp and node.op in ("+", "-", "*"):
                children = (node.left, node.right)
            elif type(node) is UnaryOp and node.op == "neg":
                children = (node.operand,)
            elif type(node) is SumOverExpression:
                children = node.terms
            else:
                raise Refuse("source operator")
            pending.append((node, True))
            pending.extend((child, False) for child in reversed(children))
            continue
        count = len(node.terms) if type(node) is SumOverExpression else (1 if type(node) is UnaryOp else 2)
        parts = values[-count:] if count else []
        if count:
            del values[-count:]
        if type(node) is UnaryOp:
            p = parts[0]
            value = Polynomial({k: -v for k, v in p.terms.items()}, p.magnitude, p.operations+1)
        elif type(node) is SumOverExpression or node.op in ("+", "-"):
            terms = parts[0].terms if parts else {}
            magnitude = sum(p.magnitude for p in parts)
            for i, p in enumerate(parts[1:], 1):
                sign = -1 if type(node) is BinaryOp and node.op == "-" else 1
                work.spend(len(p.terms))
                for k, v in p.terms.items():
                    terms[k] = terms.get(k, 0) + sign*v
            value = Polynomial(terms, magnitude, count+sum(p.operations for p in parts))
        else:
            a, b = parts
            work.spend(len(a.terms)*len(b.terms))
            terms = {}
            for ka, va in a.terms.items():
                for kb, vb in b.terms.items():
                    k = tuple(sorted(ka+kb))
                    if len(k) > (1 if linear else 2) or (len(k) == 2 and k[0] == k[1]):
                        raise Refuse("source degree or square")
                    terms[k] = terms.get(k, 0)+va*vb
            value = Polynomial(terms, a.magnitude*b.magnitude, a.operations+b.operations+1)
        if value.magnitude.bit_length() > 512 or len(value.terms) > 1_000_000:
            raise Refuse("source storage/bits")
        values.append(value)
    if len(values) != 1:
        raise Refuse("source stack")
    return values[0]


@dataclass
class Source:
    variables: list
    rows: list  # (coefficient dict, optional lower, optional upper)
    constant: int = 0
    linear: list = field(default_factory=list)
    pair: list = field(default_factory=list)
    objective: Polynomial | None = None


def capture_rows(model, work):
    from discopt.modeling.core import Constraint, ObjectiveSense, VarType

    vs = model._variables
    if (model._objective is None or model._objective.sense != ObjectiveSense.MINIMIZE
            or not vs or not model._constraints or len(vs)**2 > 2_000_000):
        raise Refuse("layout/objective")
    if any(v.shape or v.var_type not in (VarType.BINARY, VarType.INTEGER)
           or float(v.lb) != 0 or float(v.ub) != 1 for v in vs):
        raise Refuse("original [0,1] domains")
    if (model._builder_linear_blocks or model._builder_linear_objective is not None
            or model._builder_quadratic_objective is not None):
        raise Refuse("builder algebra")
    if any(getattr(model, attr, ()) for attr in ("_disjunctions", "_indicators", "_sos_constraints",
                                               "_logical_constraints", "_complementarities")):
        raise Refuse("nonalgebraic constraints")
    index = {id(v): i for i, v in enumerate(vs)}
    rows = []
    for row in model._constraints:
        if type(row) is not Constraint:
            raise Refuse("constraint kind")
        p = polynomial(row.body, index, work, linear=True)
        side = integer(row.rhs)-p.terms.pop((), 0)
        if any(len(k) != 1 for k, v in p.terms.items() if v):
            raise Refuse("nonlinear side row")
        coefficients = {k[0]: v for k, v in p.terms.items() if v}
        if row.sense not in ("==", "<=", ">="):
            raise Refuse("row sense")
        lower = side if row.sense in ("==", ">=") else None
        upper = side if row.sense in ("==", "<=") else None
        # Every accepted point must round to a binary point that satisfies the
        # row exactly: the largest row tolerance of any acceptance route, plus
        # source evaluation error, stays below the integer gap of one.
        delta = INTEGRALITY
        eta = gamma(p.operations+work.visits+4)*p.magnitude*(1+delta)
        if premise_allowance(coefficients, integer(row.rhs), delta)+eta >= 1:
            raise Refuse("premise rounding guard")
        rows.append((coefficients, lower, upper))
    return Source(list(vs), rows)


# Exact values of the binary64 tolerances of Discopt's acceptance routes.
INTEGRALITY = Q(1e-5)         # tree and verifier integrality distance
_TREE_ROW_TOL = Q(1e-4)       # search tree: absolute, at the unrounded point
_MATRIX_ROW_TOL = Q(1e-6)     # matrix-form and heuristic checks: 1e-6 + 1e-9*sum|a_j x_j|
_MATRIX_ROW_RTOL = Q(1e-9)
_VERIFIER_ROW_TOL = Q(1e-6)   # verifier: 1e-6*max(1, |rhs|, max|a_j x_j|), at the snapped point
# The final multiplication and addition of a computed threshold round up by at
# most one unit in the last place each.
_THRESHOLD_ROUNDING = 1+Q(1, 2**50)


def premise_allowance(coefficients, rhs, delta):
    """Largest residual an accepted point can carry into the rounded row.

    Routes that check the unrounded point accept the tree's absolute tolerance or
    the matrix-form tolerance, and rounding a coordinate by at most ``delta``
    moves the row by ``delta*||a||_1``. The verifier checks the snapped point, so
    its tolerance enters without the rounding term. ``|x_j| <= 1+delta`` bounds the
    row scales of accepted binary coordinates; the computed matrix-form row scale
    carries the summation error of its terms. The verifier's anchor uses the
    constraint's stored right-hand side, and its point is snapped, so ``|x_j| <= 1``.
    """
    norm = sum(abs(a) for a in coefficients.values())
    largest = max((abs(a) for a in coefficients.values()), default=0)
    reach = 1+delta
    scale = norm*reach*(1+gamma(len(coefficients)+2))
    matrix = (_MATRIX_ROW_TOL+_MATRIX_ROW_RTOL*scale)*_THRESHOLD_ROUNDING
    unrounded = max(_TREE_ROW_TOL, matrix)+delta*norm
    anchor = max(Q(1), abs(Q(rhs)), Q(largest))
    snapped = _VERIFIER_ROW_TOL*anchor*_THRESHOLD_ROUNDING
    return max(unrounded, snapped)


def gamma(k):
    # One full ulp covers every IEEE rounding direction for normal operations.
    u = Q(k, 2**52)
    if u >= Q(1, 4):
        raise Refuse("evaluation range")
    return u/(1-u)


def capture_objective(model, source, work):
    p = polynomial(model._objective.expression, {id(v): i for i, v in enumerate(source.variables)}, work)
    n = len(source.variables)
    source.objective = p
    source.linear = [0]*n
    source.pair = [[0]*n for _ in range(n)]
    for k, v in p.terms.items():
        if not k:
            source.constant = v
        elif len(k) == 1:
            source.linear[k[0]] = v
        else:
            source.pair[k[0]][k[1]] = source.pair[k[1]][k[0]] = v


def assignment(cost, work):
    n = len(cost)
    u, v = [Q(0)]*(n+1), [Q(0)]*(n+1)
    match, previous = [0]*(n+1), [0]*(n+1)
    for i in range(1, n+1):
        match[0] = i
        j = 0
        distance, used = [None]*(n+1), [False]*(n+1)
        while True:
            used[j] = True
            row, step, next_j = match[j], None, None
            for k in range(1, n+1):
                if used[k]:
                    continue
                work.spend()
                reduced = cost[row-1][k-1]-u[row]-v[k]
                if distance[k] is None or reduced < distance[k]:
                    distance[k], previous[k] = reduced, j
                if step is None or distance[k] < step:
                    step, next_j = distance[k], k
            if step is None:
                raise Refuse("empty assignment")
            for k in range(n+1):
                if used[k]:
                    u[match[k]] += step
                    v[k] -= step
                elif distance[k] is not None:
                    distance[k] -= step
            j = next_j
            if match[j] == 0:
                break
        while j:
            k = previous[j]
            match[j], j = match[k], k
    primal = sum(cost[match[j]-1][j-1] for j in range(1, n+1))
    dual = sum(u[1:])+sum(v[1:])
    if primal != dual or any(u[i+1]+v[j+1] > cost[i][j] for i in range(n) for j in range(n)):
        raise Refuse("assignment certificate")
    return work.rational(Q(dual))


@dataclass
class Grid:
    items: list
    item: list
    bin: list
    weight: list
    capacity: list
    equality: list
    components: list
    cells: list


def grid(source, work):
    n = len(source.variables)
    item, bins, items, chosen = [-1]*n, [-1]*n, [], set()
    for ri, (row, lo, hi) in enumerate(source.rows):
        if lo == hi == 1 and row and all(a == 1 and item[v] < 0 for v, a in row.items()):
            chosen.add(ri)
            for v in row:
                item[v] = len(items)
            items.append(list(row))
    if -1 in item:
        return None
    capacity, equality, weight = [], [], [0]*len(items)
    for ri, (row, lo, hi) in enumerate(source.rows):
        if ri in chosen:
            continue
        if (hi is None or hi < 0 or lo not in (None, hi) or not row
                or any(a <= 0 or bins[v] >= 0 for v, a in row.items())
                or len({item[v] for v in row}) != len(row)):
            continue
        b = len(capacity)
        capacity.append(hi)
        equality.append(lo is not None)
        for v, a in row.items():
            if weight[item[v]] not in (0, a):
                return None
            weight[item[v]], bins[v] = a, b
    if not capacity or -1 in bins:
        return None
    cells = [{bins[v]: v for v in it} for it in items]
    remaining, components = set(range(len(items))), []
    while remaining:
        ks, ls = {min(remaining)}, set()
        while True:
            old = (len(ks), len(ls))
            ls.update(bins[v] for k in ks for v in items[k])
            ks.update(item[v] for v in range(n) if bins[v] in ls)
            if old == (len(ks), len(ls)):
                break
        work.spend(n+len(ks)*len(ls))
        if any(len(items[k]) != len(ls) or set(cells[k]) != ls for k in ks):
            return None
        eq = equality[min(ls)]
        if any(equality[l] != eq for l in ls):
            return None
        if eq and (len(ks) != len(ls) or any(weight[k] != 1 for k in ks)
                   or any(capacity[l] != 1 for l in ls)):
            return None
        components.append((sorted(ks), sorted(ls)))
        remaining -= ks
    return Grid(items, item, bins, weight, capacity, equality, components, cells)


def conditional_transport(s, g, v, ks, ls, work):
    items = [k for k in ks if k != g.item[v]]
    capacities = [g.capacity[l]-(g.weight[g.item[v]] if l == g.bin[v] else 0) for l in ls]
    supply = sum(g.weight[k] for k in items)
    if min(capacities) < 0 or sum(capacities) < supply:
        return None
    if not items:
        return Q(0)
    costs = [[s.pair[v][g.cells[k][l]] for l in ls] for k in items]
    if g.equality[ls[0]]:
        if sum(capacities) != supply:
            return None
        costs = [[row[j] for j, cap in enumerate(capacities) if cap] for row in costs]
        if any(len(row) != len(items) for row in costs):
            return None
        return assignment(costs, work)
    alpha = [row[0] for row in costs]
    diffs = [[c-a for c in row] for a, row in zip(alpha, costs)]
    pivot = next((row for row in diffs if any(row)), [0]*len(ls))
    coordinate = next((j for j, c in enumerate(pivot) if c), None)
    slopes = [Q(row[coordinate], pivot[coordinate]) if coordinate is not None else Q(0) for row in diffs]
    for a, b, row in zip(alpha, slopes, costs):
        work.spend(len(ls))
        if any(c != a+b*d for c, d in zip(row, pivot)):
            raise Refuse("conditional costs not rank one")
    sources = [[b/g.weight[k], g.weight[k]] for k, b in zip(items, slopes)]
    sources.append([Q(0), sum(capacities)-supply])
    sources.sort(key=lambda x: x[0], reverse=True)
    sinks = sorted([d, cap] for d, cap in zip(pivot, capacities))
    value, i, j = Q(sum(alpha)), 0, 0
    while i < len(sources) and j < len(sinks):
        work.spend()
        amount = min(sources[i][1], sinks[j][1])
        value += amount*sources[i][0]*sinks[j][0]
        sources[i][1] -= amount
        sinks[j][1] -= amount
        i += sources[i][1] == 0
        j += sinks[j][1] == 0
        work.rational(value)
    return value


@dataclass
class Certificate:
    lower: Q
    path: list | None = None
    optimum: int | None = None
    completed: bool = False
    omitted: int = 0
    nodes: int = 0


def grid_certificate(s, g, work):
    costs = []
    for v, e in enumerate(s.linear):
        value = Q(e)
        for ks, ls in g.components:
            conditional = conditional_transport(s, g, v, ks, ls, work)
            if conditional is None:
                value = None
                break
            value += conditional/2
            work.rational(value)
        costs.append(value)
    total = Q(s.constant)
    for ks, ls in g.components:
        if g.equality[ls[0]]:
            matrix = [[costs[g.cells[k][l]] for l in ls] for k in ks]
            if any(c is None for row in matrix for c in row):
                raise Refuse("empty assignment master")
            total += assignment(matrix, work)
        else:
            for k in ks:
                options = [costs[v] for v in g.items[k] if costs[v] is not None]
                if not options:
                    raise Refuse("empty private master")
                total += min(options)
    return Certificate(work.rational(total), omitted=costs.count(None))


@dataclass
class Dag:
    source: int
    sink: int
    tail: list
    head: list
    outgoing: list
    order: list


def dag(s, work):
    n = len(s.variables)
    tail, head = [-1]*n, [-1]*n
    sources, sinks = [], []
    outgoing = [[] for _ in s.rows]
    for a, (row, lo, hi) in enumerate(s.rows):
        if lo is None or lo != hi or lo not in (-1, 0, 1):
            return None
        if lo == 1:
            sources.append(a)
        if lo == -1:
            sinks.append(a)
        for h, v in row.items():
            work.spend()
            if v == 1 and tail[h] == -1:
                tail[h] = a
            elif v == -1 and head[h] == -1:
                head[h] = a
            else:
                return None
    if len(sources) != 1 or len(sinks) != 1 or -1 in tail or -1 in head:
        return None
    degree = [0]*len(s.rows)
    for h, (a, b) in enumerate(zip(tail, head)):
        outgoing[a].append(h)
        degree[b] += 1
    order = [a for a, d in enumerate(degree) if d == 0]
    for a in order:
        for h in outgoing[a]:
            degree[head[h]] -= 1
            if degree[head[h]] == 0:
                order.append(head[h])
    if len(order) != len(s.rows):
        return None
    return Dag(sources[0], sinks[0], tail, head, outgoing, order)


def path_value(s, d, path):
    node, value = d.source, s.constant
    for i, h in enumerate(path):
        if d.tail[h] != node:
            raise Refuse("nonpath attainer")
        node = d.head[h]
        value += s.linear[h]+sum(s.pair[h][j] for j in path[:i])
    if node != d.sink:
        raise Refuse("incomplete attainer")
    return value


def path_certificate(s, d, work):
    n, nodes = len(s.variables), len(s.rows)
    se = sum(map(abs, s.linear))
    sq = sum(abs(s.pair[h][j]) for h in range(n) for j in range(h+1, n))
    if 2*abs(s.constant)+4*se+8*sq+2 >= 2**62 or n*nodes > 2_000_000:
        raise Refuse("path integer/storage range")
    before, after = [], []
    for h in range(n):
        costs = s.pair[h]
        values = [None]*nodes
        values[d.tail[h]] = 0
        suffix = [None]*nodes
        suffix[d.sink] = 0
        for a in reversed(d.order):
            for j in d.outgoing[a]:
                work.arc()
                b = d.head[j]
                if values[b] is not None:
                    candidate = costs[j]+values[b]
                    if values[a] is None or candidate < values[a]:
                        values[a] = candidate
                if suffix[b] is not None:
                    candidate = costs[j]+suffix[b]
                    if suffix[a] is None or candidate < suffix[a]:
                        suffix[a] = candidate
        before.append(values)
        after.append(suffix[d.head[h]])

    def bound(start, value, accumulated):
        distances, previous = [None]*nodes, [None]*nodes
        distances[start] = 0
        for a in d.order:
            if distances[a] is None:
                continue
            for h in d.outgoing[a]:
                work.arc()
                if before[h][start] is None or after[h] is None:
                    continue
                b = d.head[h]
                trial = distances[a]+2*s.linear[h]+2*accumulated[h]+before[h][start]+after[h]
                if distances[b] is None or trial < distances[b]:
                    distances[b], previous[b] = trial, h
        if distances[d.sink] is None:
            return None, []
        path, a = [], d.sink
        while a != start:
            h = previous[a]
            path.append(h)
            a = d.tail[h]
        return 2*value+distances[d.sink], path[::-1]

    root, initial = bound(d.source, s.constant, [0]*n)
    if root is None:
        raise Refuse("unreachable sink")
    result = Certificate(Q(root, 2), initial, path_value(s, d, initial))

    def visit(a, value, accumulated, prefix):
        result.nodes += 1
        if len(prefix) >= 256:
            raise Refuse("path search depth")
        lower, proposal = bound(a, value, accumulated)
        if lower is None or lower >= 2*result.optimum-1:
            return
        proposal = prefix+proposal
        candidate = path_value(s, d, proposal)
        if candidate < result.optimum:
            result.optimum, result.path = candidate, proposal
        if lower >= 2*result.optimum-1:
            return
        children = []
        for h in d.outgoing[a]:
            next_accumulated = [x+y for x, y in zip(accumulated, s.pair[h])]
            next_value = value+s.linear[h]+accumulated[h]
            child_bound, _ = bound(d.head[h], next_value, next_accumulated)
            if child_bound is not None and child_bound < 2*result.optimum-1:
                children.append((child_bound, h, next_value, next_accumulated))
        for child_bound, h, next_value, next_accumulated in sorted(children):
            if child_bound < 2*result.optimum-1:
                visit(d.head[h], next_value, next_accumulated, prefix+[h])

    try:
        visit(d.source, s.constant, [0]*n, [])
    except Refuse:
        return result
    result.lower = Q(result.optimum)
    result.completed = True
    return result


def down(x):
    value = float(x)
    if not math.isfinite(value):
        raise Refuse("bound conversion")
    return math.nextafter(value, -math.inf) if Q(value) > x else value


def weakened(s, certificate):
    delta = INTEGRALITY
    perturbation = delta*sum(map(abs, s.linear))
    perturbation += (2*delta+delta*delta)*sum(abs(s.pair[i][j]) for i in range(len(s.linear))
                                           for j in range(i+1, len(s.linear)))
    error = gamma(s.objective.operations+8)*s.objective.magnitude*(1+delta)**2
    return down(Q(math.ceil(certificate.lower))-perturbation-error)


_sessions = weakref.WeakKeyDictionary()


def step(model, fn, args, kwargs, *, entry_started=None):
    """Result/argument tuple for the existing owner; refused arguments alias input."""
    from discopt.modeling.core import ObjectiveSense
    from discopt.solvers._publication import recentred

    if recentred(model):
        return None, args, kwargs
    started = time.perf_counter() if entry_started is None else entry_started
    applicable = acted = completed = False
    reason = "structure"
    certificate = None
    try:
        # Cheap domain refusals precede signature binding and source traversal.
        if model._objective is None or model._objective.sense != ObjectiveSense.MINIMIZE:
            raise Refuse("minimization only")
        if not model._variables or not model._constraints or len(model._variables)**2 > 2_000_000:
            raise Refuse("layout")
        from discopt.modeling.core import VarType
        if any(v.shape or v.var_type not in (VarType.INTEGER, VarType.BINARY)
               or float(v.lb) != 0 or float(v.ub) != 1 for v in model._variables):
            raise Refuse("binary original bounds")
        import inspect
        bound = inspect.signature(fn).bind(model, *args, **kwargs)
        provided = bound.arguments
        allowed = {"self", "model", "time_limit", "threads", "gap_tolerance",
                   "abs_gap_tolerance", "deterministic", "max_nodes", "kwargs"}
        if set(provided)-allowed:
            raise Refuse("explicit solve configuration")
        extra = provided.get("kwargs", {})
        if set(extra)-{"max_nodes", "deterministic"}:
            raise Refuse("unvalidated solve option")
        nodes = extra.get("max_nodes", provided.get("max_nodes", 1))
        if type(nodes) is not int or nodes <= 0:
            raise Refuse("node limit")
        bound.apply_defaults()
        options = bound.arguments
        for key in ("gap_tolerance", "abs_gap_tolerance"):
            tolerance = options.get(key)
            if tolerance is not None and (type(tolerance) not in (int, float)
                    or not math.isfinite(tolerance) or tolerance < 0):
                raise Refuse("gap tolerance")
        limit = float(options.get("time_limit", 3600))
        if not math.isfinite(limit) or limit <= 0 or options.get("threads", 1) != 1:
            raise Refuse("solve allowance")
        for key in ("solver", "sensitivity", "llm", "stream", "validate", "debug", "initial_solution",
                    "initial_point", "warm_start", "tuning", "lazy_constraints", "incumbent_callback",
                    "node_callback", "cut_callback"):
            if options.get(key) not in (None, False):
                raise Refuse("explicit solve route")
        work = Work(started+min(10, limit/5))
        source = capture_rows(model, work)
        paths = dag(source, work)
        grouping = None if paths else grid(source, work)
        if paths is None and grouping is None:
            raise Refuse("no grid or DAG")
        applicable = True
        capture_objective(model, source, work)
        if not any(c for row in source.pair for c in row):
            raise Refuse("no quadratic pair")
        if paths:
            work.deadline = started+limit/2
            certificate = path_certificate(source, paths, work)
        else:
            certificate = grid_certificate(source, grouping, work)
            try:
                span = span_floor(source, grouping, work)
                if span is not None:
                    certificate.lower = max(certificate.lower, span)
            except Refuse:
                pass  # A completed conditional certificate remains independently valid.
        lower = weakened(source, certificate)
        # The entry admits no start point; the model's last solve, if the model
        # is unchanged since, is the only possible incumbent before search.
        from discopt.solvers._publication import (
            closing_epsilon,
            start_points,
            starts_beat,
        )

        known = start_points(None, None, model)
        if starts_beat(model, known, lower):
            raise Refuse("known point below the floor")
        if (certificate.completed
                and source.objective.magnitude+abs(certificate.optimum) < 2**53):
            from discopt.validation.feasibility import verify_point
            from discopt.modeling.core import SolveResult
            import numpy as np

            chosen = set(certificate.path)
            point = np.asarray([int(v in chosen) for v in range(len(source.variables))], dtype=float)
            # Exact leaf checks are separate from the native verifier.
            for row, lo, hi in source.rows:
                activity = sum(a*int(point[v]) for v, a in row.items())
                if (lo is not None and activity < lo) or (hi is not None and activity > hi):
                    raise Refuse("exact attainer row")
            if path_value(source, paths, certificate.path) != certificate.optimum:
                raise Refuse("exact attainer objective")
            checked = verify_point(model, point, with_objective=True)
            epsilon = closing_epsilon(options.get("abs_gap_tolerance"))
            if (checked.ok and checked.objective == certificate.optimum
                    and not starts_beat(model, known, float(certificate.optimum), epsilon=epsilon)
                    and time.perf_counter() < started+limit):
                elapsed = time.perf_counter()-started
                answer = SolveResult(
                    status="optimal", objective=float(certificate.optimum), bound=float(certificate.optimum),
                    gap=0.0, x={v.name: np.asarray(point[i]) for i, v in enumerate(source.variables)},
                    wall_time=elapsed, python_time=elapsed, node_count=certificate.nodes,
                    bound_valid=True, gap_certified=True, bound_source="bnb_tree",
                    algorithm_route="onehot-transport-floor", _model=model,
                    solver_stats={"onehotfloor": {"completed": 1, "nodes": certificate.nodes}},
                )
                from discopt.solver import _withhold_unresolved_objective_certificate, _resolve_abs_gap_tolerance
                _withhold_unresolved_objective_certificate(answer, model,
                    float(options.get("gap_tolerance", 1e-4)), _resolve_abs_gap_tolerance(options.get("abs_gap_tolerance")))
                if answer.gap_certified:
                    acted = completed = True
                    reason = "exact path"
                    return answer, args, kwargs
        elapsed = time.perf_counter()-started
        if elapsed >= limit:
            raise Refuse("publication deadline")
        reason = "scalar prepared"
        _sessions[model] = (lower, elapsed, certificate)
        # Only admission creates different arguments. Refusal returns input objects.
        if args:
            forwarded = (max(0.0, limit-elapsed),)+args[1:]
            revised = kwargs
        else:
            forwarded, revised = args, dict(kwargs, time_limit=max(0.0, limit-elapsed))
        acted = True
        return None, forwarded, revised
    except Exception as exc:
        reason = str(exc)
        _sessions.pop(model, None)
        return None, args, kwargs
    finally:
        if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1" and model not in _sessions:
            print(f"[feature] name=onehotfloor applicable={int(applicable)} acted={int(acted)} "
                  f"seconds={time.perf_counter()-started:.9f}")
            print(f"[onehotfloor] completed={int(completed)} reason={reason!r} "
                  f"nodes={certificate.nodes if certificate else 0}")


def finish(model, result):
    """Retain and report a scalar on every owned exit, including exceptions."""
    saved = _sessions.pop(model, None)
    if saved is None:
        return
    acted = False
    try:
        acted = _finish(model, result, saved)
    finally:
        if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
            print(f"[feature] name=onehotfloor applicable=1 acted={int(bool(acted))} seconds={saved[1]:.9f}")


def _finish(model, result, saved):
    lower, elapsed, certificate = saved
    if result is None or not hasattr(result, "bound"):
        return
    stats = dict(getattr(result, "solver_stats", None) or {})
    stats["onehotfloor"] = {"scalar": lower, "omitted": certificate.omitted,
                            "completed": 0, "below_bound_incumbents": 0}
    result.solver_stats = stats
    upper = getattr(result, "objective", None)
    if upper is not None and math.isfinite(upper) and lower > upper:
        stats["onehotfloor"]["below_bound_incumbents"] = 1
        # The scalar never entered ordinary pruning. Withdraw this publication,
        # keep the native result, and require an original-model audit. No gain credit.
        from discopt.validation.feasibility import verify_point
        import numpy as np
        try:
            point = np.asarray([float(np.asarray(result.x[v.name])) for v in model._variables])
            checked = verify_point(model, point, with_objective=True)
            stats["onehotfloor"]["original_incumbent_ok"] = bool(checked.ok)
        except Exception:
            stats["onehotfloor"]["original_incumbent_ok"] = False
        print("[onehotfloor] below_bound_incumbents=1 completion_credit=0 scalar_withdrawn=1")
        return
    if str(result.status) in ("error", "local_optimal", "local_infeasible", "local_limit", "infeasible", "unbounded"):
        return
    native = result.bound if getattr(result, "bound_valid", False) else None
    changed = native is None or not math.isfinite(native) or lower > native
    if changed:
        from discopt.solvers._publication import record_feature_bound

        result.bound, result.bound_valid, result.bound_source = lower, True, "root_relaxation"
        record_feature_bound("onehot-transport-floor", lower, model)
        if upper is not None and math.isfinite(upper):
            result.gap = abs(upper-lower)/max(abs(upper), abs(lower), 1e-10)
        else:
            result.gap = 1.0
    # Time was subtracted at admission; put it back in reported whole-solve time once.
    if getattr(result, "wall_time", None) is not None:
        result.wall_time += elapsed
    return changed


def span_floor(s, g, work):
    """Retained line-metric coarea certificate, independently verified on the grid."""
    if s.constant or any(s.linear):
        return None
    r = len(g.items[0])
    if r < 2 or any(len(item) != r for item in g.items):
        return None
    for item in g.items:
        if any(s.pair[a][b] for a in item for b in item):
            return None
    edges, orders = [], {}

    def order(matrix):
        work.spend(r*r*r)
        def distance(a, b):
            return sum(abs(x-y) for x, y in zip(matrix[a], matrix[b]))
        a, b = max(itertools.combinations(range(r), 2), key=lambda p: distance(*p))
        return sorted(range(r), key=lambda k: (distance(a, k), k))

    import itertools
    for i in range(len(g.items)):
        for j in range(i+1, len(g.items)):
            matrix = [[s.pair[a][b] for b in g.items[j]] for a in g.items[i]]
            work.spend(r*r)
            values = [c for row in matrix for c in row]
            if not any(values):
                continue
            minimum = min(values)
            increments = [c-minimum for c in values if c != minimum]
            if not increments:
                return None
            slope = min(increments)
            if i not in orders:
                orders[i] = order(matrix)
            if j not in orders:
                orders[j] = order(list(map(list, zip(*matrix))))
            orientation = None
            for reverse in (False, True):
                if all(matrix[orders[i][a]][orders[j][b]] == minimum+slope*abs(a-(r-1-b if reverse else b))
                       for a in range(r) for b in range(r)):
                    orientation = int(reverse)
                    break
            if orientation is None:
                return None
            edges.append((i, j, minimum, slope, orientation))
    if not edges or len(orders) != len(g.items):
        return None
    signs = {0: 0}
    pending = [0]
    for i in pending:
        work.spend(len(edges))
        for a, b, minimum, slope, orientation in edges:
            if i not in (a, b):
                continue
            j = b if i == a else a
            required = signs[i] ^ orientation
            if j in signs and signs[j] != required:
                return None
            if j not in signs:
                signs[j] = required
                pending.append(j)
    if len(signs) != len(g.items):
        return None
    labels = {}
    for k, item in enumerate(g.items):
        for a, position in enumerate(orders[k]):
            labels[item[position]] = r-1-a if signs[k] else a
    occupied = 1
    for ks, ls in g.components:
        if len(ls) != r:
            continue
        seen = set()
        for l in ls:
            shared = {labels[g.cells[k][l]] for k in ks}
            if len(shared) != 1:
                break
            seen.update(shared)
        else:
            if len(seen) == r:
                capacity = max(g.capacity[l] for l in ls)
                if capacity <= 0:
                    continue
                count = (sum(g.weight[k] for k in ks)+capacity-1)//capacity
                if count > r:
                    return None
                occupied = max(occupied, count)
    parent = list(range(len(g.items)))
    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    joins, bottleneck = 0, None
    for a, b, minimum, slope, orientation in sorted(edges, key=lambda e: e[3], reverse=True):
        a, b = find(a), find(b)
        if a != b:
            parent[a] = b
            joins += 1
            bottleneck = slope
    if joins != len(g.items)-1:
        return None
    return Q(sum(e[2] for e in edges)+bottleneck*(occupied-1))
