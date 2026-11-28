"""Outward certificates for points assigned to exclusive ball regions.

The ordinary solver and original rows remain authoritative. A backend status is
never a certificate. Refusal changes no model, solve argument, or route budget.
"""

from __future__ import annotations

import heapq
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations

from discopt.solvers._publication import MAX_MATRIX_CHECK_TERMS

_MAX_BITS = 4096
_SCALE = 1 << 40
_BINARY_TOL = Q.from_float(1e-5)
_ABS_TOL = Q.from_float(1e-6)
_REL_TOL = Q.from_float(1e-4)
_MATRIX_REL_TOL = Q.from_float(1e-9)
_MATRIX_SCALE_LIMIT = Q(float.fromhex("0x1.fffffffffffffp+1023")) / 4
_RAW_ROW_TOL = Q.from_float(1e-4)
_ROUND = Q(1, 1 << 50)
# Comparison enclosures use the same outward grid as the interval evaluator;
# this is larger than the binary64 subnormal floor and keeps operands small.
_TINY = Q(1, 1 << 128)


class Refusal(Exception):
    """Unsupported input, uncertified premises, or bounded work exhausted."""


class Budget:
    def __init__(self, deadline, limit=1_000_000):
        self.deadline = deadline
        self.limit = limit
        self.work = 0
        self.floating_cache = {}

    def poll(self, amount=1):
        self.work += amount
        if self.work > self.limit or time.perf_counter() >= self.deadline:
            raise Refusal("work/deadline")


def number(value):
    value = float(value)
    if not math.isfinite(value):
        raise Refusal("nonfinite coefficient")
    return checked(Q(value))


def checked(q):
    if q.numerator.bit_length() + q.denominator.bit_length() > _MAX_BITS:
        raise Refusal("coefficient size")
    return q


def bound_allowance(side):
    """Cover native tolerance construction and the bound-residual subtraction."""
    magnitude = abs(side)
    inflate = (1 + _ROUND) ** 2
    comparison = 2 * _ROUND * magnitude + 4 * _TINY
    verifier = ((_ABS_TOL + _REL_TOL * magnitude) * inflate + comparison) / (1 - _ROUND)
    # The matrix band scales with |x|, which is at most |side| plus the
    # violation. Move the resulting violation terms to the left.
    matrix = (
        ((_ABS_TOL + _MATRIX_REL_TOL * magnitude) * inflate + comparison)
        / (1 - _MATRIX_REL_TOL * inflate - 2 * _ROUND)
    )
    return max(verifier, matrix)


def row_allowance(scale, derivative_max, error, derivative_error, terms):
    magnitude = scale + derivative_error
    # The matrix/exit check sums the term magnitudes. Pay its separate
    # absolute tolerance and inflate the computed sum and threshold.
    mass = terms * magnitude
    if max(mass, derivative_max) > _MATRIX_SCALE_LIMIT:
        raise Refusal("matrix row scale overflow")
    matrix_band = (_ABS_TOL + _MATRIX_REL_TOL * mass) * (1 + Q(1, 2**38))
    # Up to 1000 products and the sum of their rounded terms, including
    # the final subtraction on an accepted row. The absolute floor covers
    # gradual underflow. The literal tape's error is charged separately.
    matrix_band += Q(1, 2**41) * mass
    threshold = max(_RAW_ROW_TOL, _ABS_TOL * magnitude, matrix_band)
    return threshold * (1 + _ROUND) + error + _TINY


def sqrt_upper(q):
    """An exact dyadic upper enclosure, independent of libm accuracy."""
    q = Q(q)
    if q < 0:
        raise Refusal("negative radicand")
    if not q:
        return Q(0)
    k = math.isqrt((q.numerator << 256) // q.denominator)
    return Q(k + 1, 1 << 128)


def down(q):
    f = float(q)
    if not math.isfinite(f):
        raise Refusal("bound overflow")
    return math.nextafter(f, -math.inf)


@dataclass(frozen=True)
class Ball:
    center: tuple[Q, ...]
    radius: Q  # outward radius, not its square


def pair_certificate(a, b, weights):
    """Use floating water filling only to propose a clipped exact dual point."""
    if len(a.center) != len(b.center) or len(weights) != len(a.center):
        raise Refusal("coordinate mismatch")
    if any(w <= 0 for w in weights):
        raise Refusal("positive finite weights required")
    z = [x - y for x, y in zip(a.center, b.center)]
    R = a.radius + b.radius
    if sum(x * x for x in z) <= R * R:
        return Q(0), tuple(Q(0) for _ in z)
    if not R:
        s = [w if x > 0 else -w if x < 0 else Q(0) for x, w in zip(z, weights)]
    else:
        v = [abs(float(x)) for x in z]
        w = [float(x) for x in weights]
        if any(x <= 0 or not math.isfinite(x) for x in w):
            raise Refusal("positive finite weights required")
        lo, hi = 0.0, max(x / y for x, y in zip(v, w))
        for _ in range(64):
            tau = (lo + hi) / 2
            if sum(min(x, tau * y) ** 2 for x, y in zip(v, w)) < float(R) ** 2:
                lo = tau
            else:
                hi = tau
        if hi <= 0 or not math.isfinite(hi):
            raise Refusal("water level")
        s = [
            min(wi, max(-wi, number(math.copysign(min(float(wi), abs(float(x)) / hi), float(x)))))
            for x, wi in zip(z, weights)
        ]
    result = sum(x * y for x, y in zip(s, z)) - R * sqrt_upper(sum(x * x for x in s))
    if result <= 0:
        return Q(0), tuple(Q(0) for _ in z)
    return checked(result), tuple(s)


def joint_certificate(balls, weights, edges, box=None, split=None):
    """Every edge/split proposal is checked; no stationarity assumption."""
    n, d = len(balls), len(weights)
    g = [[Q(0)] * d for _ in balls]
    for a, b in combinations(range(n), 2):
        s = edges[a, b]
        if len(s) != d:
            raise Refusal("edge dimension")
        for k, (v, w) in enumerate(zip(s, weights)):
            v = min(w, max(-w, number(v)))
            g[a][k] += v
            g[b][k] -= v
    result = Q(0)
    for a, ball in enumerate(balls):
        mu = [Q(0)] * d if split is None else [number(x) for x in split[a]]
        if len(mu) != d or (box is None and any(mu)):
            raise Refusal("box split")
        v = [x - y for x, y in zip(g[a], mu)]
        result += sum(x * y for x, y in zip(ball.center, v)) - ball.radius * sqrt_upper(
            sum(x * x for x in v)
        )
        if box is not None:
            result += sum(min(m * lo, m * hi) for m, (lo, hi) in zip(mu, box))
    return checked(result)


@dataclass(frozen=True)
class Cover:
    bound: Q
    expansions: int
    complete: bool
    sets: tuple[tuple[int, ...], ...]


def subset_floor(costs, count, budget, *, max_expansions=100000, max_frontier=4096, refine=None):
    """Best-first subset cover with exact integer lower keys.

    Stopping, even inside refinement, retains the entry being processed. There
    is no cutoff threshold and no infeasibility claim. Nonfinite/empty input
    refuses before creating a cover.
    """
    size = len(costs)
    if count < 2 or size < count or any(len(row) != size for row in costs):
        raise Refusal("nonempty complete grid required")
    q = [[math.floor(Q(v) * _SCALE) for v in row] for row in costs]
    if any(v < 0 for row in q for v in row):
        raise Refusal("negative pair cost")

    def key(selected, eligible, value):
        m = count - len(selected)
        if not m:
            return 2 * value
        if len(eligible) < m:
            raise Refusal("empty subtree")
        terms = []
        for a in eligible:
            terms.append(
                2 * sum(q[a][b] for b in selected)
                + sum(sorted(q[a][b] for b in eligible if b != a)[: m - 1])
            )
        return 2 * value + sum(sorted(terms)[:m])

    # Keys are in units 1/(2*SCALE); all comparisons and additions are exact.
    root = ((), tuple(range(size)), 0)
    queue = [(key(*root), *root)]
    best = None
    seen = []
    expansions = 0
    pending = None
    try:
        while queue and expansions < max_expansions:
            budget.poll()
            if best is not None and queue[0][0] >= best:
                break
            pending = heapq.heappop(queue)
            lower, selected, eligible, value = pending
            if len(selected) == count:
                leaf = Q(value, _SCALE)
                if refine is not None:
                    leaf = max(leaf, refine(selected))
                leaf_key = math.floor(leaf * (2 * _SCALE))
                best = leaf_key if best is None else min(best, leaf_key)
                seen.append(selected)
                pending = None
                continue
            m = count - len(selected)
            # Do not remove pending coverage until all children are installed.
            if len(queue) + len(eligible) - m + 1 > max_frontier:
                break
            children = []
            for i, a in enumerate(eligible[: len(eligible) - m + 1]):
                budget.poll()
                t = selected + (a,)
                r = eligible[i + 1 :]
                v = value + sum(q[a][b] for b in selected)
                children.append((key(t, r, v), t, r, v))
            for child in children:
                heapq.heappush(queue, child)
            expansions += 1
            pending = None
    except Refusal:
        # Coverage, not success of optional work, owns the bound.
        pass
    floors = [best] if best is not None else []
    if queue:
        floors.append(queue[0][0])
    if pending is not None:
        floors.append(pending[0])
    if not floors:
        raise Refusal("empty cover")
    return Cover(
        Q(min(floors), 2 * _SCALE),
        expansions,
        (pending is None and (not queue or (best is not None and queue[0][0] >= best))),
        tuple(seen),
    )


class Parser:
    """Bounded scalar AST capture and exact quadratic expansion."""

    def __init__(self, variables, budget):
        self.index = {id(v): i for i, v in enumerate(variables)}
        self.nvariables = len(variables)
        self.budget = budget
        self.cache = {}
        self.storage = 0

    def capture(self, expr):
        from discopt.modeling.core import BinaryOp, Constant, SumOverExpression, UnaryOp, Variable

        pending = [(expr, False)]
        visiting = set()
        while pending:
            e, ready = pending.pop()
            identity = id(e)
            if identity in self.cache:
                continue
            self.budget.poll()
            if ready:
                visiting.remove(identity)
                if type(e) is BinaryOp:
                    if e.op not in ["+", "-", "*", "/", "**"]:
                        raise Refusal("unsupported operation")
                    t = (e.op, self.cache[id(e.left)], self.cache[id(e.right)])
                elif type(e) is UnaryOp and e.op == "neg":
                    t = ("neg", self.cache[id(e.operand)])
                elif type(e) is SumOverExpression:
                    t = ("sum", *(self.cache[id(x)] for x in e.terms))
                else:
                    raise Refusal("unsupported scalar expression")
                self.cache[identity] = t
                continue
            if type(e) is Constant:
                if e.value.shape != ():
                    raise Refusal("scalar constants required")
                self.cache[identity] = ("q", number(e.value))
            elif type(e) is Variable:
                if e.shape != () or id(e) not in self.index:
                    raise Refusal("scalar variables required")
                self.cache[identity] = ("v", self.index[id(e)])
            else:
                if identity in visiting:
                    raise Refusal("cyclic expression")
                if len(visiting) >= 256:
                    raise Refusal("expression depth")
                visiting.add(identity)
                pending.append((e, True))
                if type(e) is BinaryOp:
                    children = [e.left, e.right]
                elif type(e) is UnaryOp:
                    children = [e.operand]
                elif type(e) is SumOverExpression:
                    children = e.terms
                else:
                    raise Refusal("unsupported expression")
                pending.extend((c, False) for c in reversed(children))
        return self.cache[id(expr)]

    def poly(self, root):
        cache = {}
        stack = [(root, False)]
        while stack:
            t, ready = stack.pop()
            key = id(t)
            if key in cache:
                continue
            self.budget.poll()
            if t[0] == "q":
                p = {(): t[1]}
            elif t[0] == "v":
                p = {(t[1],): Q(1)}
            elif not ready:
                stack.append((t, True))
                stack.extend((c, False) for c in t[1:])
                continue
            else:
                parts = [cache[id(c)] for c in t[1:]]
                op = t[0]
                if op in ["+", "-", "neg", "sum"]:
                    p = {}
                    for i, part in enumerate(parts):
                        sign = -1 if op == "neg" or (op == "-" and i == 1) else 1
                        self.budget.poll(len(part))
                        for k, v in part.items():
                            p[k] = checked(p.get(k, Q(0)) + sign * v)
                elif op == "*":
                    p = {}
                    self.budget.poll(len(parts[0]) * len(parts[1]))
                    for a, v in parts[0].items():
                        for b, w in parts[1].items():
                            if len(a + b) > 2:
                                raise Refusal("polynomial degree")
                            k = tuple(sorted(a + b))
                            p[k] = checked(p.get(k, Q(0)) + v * w)
                elif op == "/" and set(parts[1]) <= {()} and parts[1].get((), 0):
                    p = {k: checked(v / parts[1][()]) for k, v in parts[0].items()}
                elif op == "**" and parts[1] == {(): Q(2)}:
                    p = {}
                    self.budget.poll(len(parts[0]) ** 2)
                    for a, v in parts[0].items():
                        for b, w in parts[0].items():
                            if len(a + b) > 2:
                                raise Refusal("polynomial degree")
                            k = tuple(sorted(a + b))
                            p[k] = checked(p.get(k, Q(0)) + v * w)
                else:
                    raise Refusal("not a supported quadratic")
            p = {k: v for k, v in p.items() if v}
            self.storage += sum(
                320 + 8 * len(k) + (v.numerator.bit_length() + v.denominator.bit_length()) // 8
                for k, v in p.items()
            )
            if self.storage > 48 * 1024 * 1024:
                raise Refusal("capture storage")
            cache[key] = p
        return cache[id(root)]

    def perspective_body(self, root, denominator):
        """Prove a polynomial in independent v/t symbols, with no bare variables."""
        symbols = {}
        replaced = {}

        def substitute(t):
            key = id(t)
            if key not in replaced:
                self.budget.poll()
                if t[0] == "/" and t[1][0] == "v" and t[2] == denominator:
                    v = t[1][1]
                    symbol = symbols.setdefault(v, self.nvariables + 1 + len(symbols))
                    value = ("v", symbol)
                elif t[0] == "v":
                    raise Refusal("bare variable in perspective body")
                elif t[0] == "q":
                    value = t
                else:
                    value = (t[0], *(substitute(c) for c in t[1:]))
                replaced[key] = value
            return replaced[key]

        p = self.poly(substitute(root))
        return p, {symbol: v for v, symbol in symbols.items()}


def affine(p):
    return all(len(k) <= 1 for k in p)


def ball_polynomial(p):
    """Return exact completed-square data for an isotropic quadratic."""
    diagonal = {k[0]: v for k, v in p.items() if len(k) == 2 and k[0] == k[1]}
    if not diagonal or any(len(k) == 2 and k[0] != k[1] for k in p):
        raise Refusal("not an isotropic ball")
    leading = next(iter(diagonal.values()))
    if leading <= 0 or any(v != leading for v in diagonal.values()):
        raise Refusal("not an isotropic ball")
    coords = tuple(sorted(diagonal))
    if any(len(k) == 1 and k[0] not in diagonal for k in p):
        raise Refusal("foreign ball coordinate")
    center = tuple(-p.get((j,), Q(0)) / (2 * leading) for j in coords)
    radius2 = sum(c * c for c in center) - p.get((), Q(0)) / leading
    if radius2 < 0:
        raise Refusal("empty ball")
    return coords, center, radius2, leading


@dataclass(frozen=True)
class Membership:
    selector: int
    coords: tuple[int, ...]
    center: tuple[Q, ...]
    radius2: Q
    scale: Q
    big_m: Q = Q(0)
    alpha: Q = Q(0)
    beta: Q = Q(0)
    extra: Q = Q(0)


def membership(tree, parser, binaries):
    try:
        p = parser.poly(tree)
    except Refusal as err:
        if str(err) not in ["not a supported quadratic", "polynomial degree"]:
            raise
    else:
        selectors = [k[0] for k in p if len(k) == 1 and k[0] in binaries]
        if len(selectors) != 1:
            raise Refusal("membership selector")
        z = selectors[0]
        M = p.get((z,), Q(0))
        if M < 0:
            raise Refusal("negative big M")
        p = dict(p)
        del p[(z,)]
        p[()] = p.get((), Q(0)) + M
        coords, c, r2, scale = ball_polynomial(p)
        return Membership(z, coords, c, r2, scale, M / scale)
    # Discover a perspective product, then prove the whole normalized row is
    # k*product + E*y-E with k > 0. The enclosing coefficient is part of the
    # membership scale, including every native acceptance allowance.
    candidates = []
    stack = [tree]
    while stack:
        t = stack.pop()
        parser.budget.poll()
        if t[0] == "*":
            for den, body in [(t[1], t[2]), (t[2], t[1])]:
                try:
                    d = parser.poly(den)
                except Refusal as err:
                    if str(err) in ["not a supported quadratic", "polynomial degree"]:
                        continue
                    raise
                if not affine(d):
                    continue
                zvars = [k[0] for k in d if len(k) == 1]
                if len(zvars) != 1 or zvars[0] not in binaries or d.get((), 0) <= 0:
                    continue
                try:
                    g, ratio_columns = parser.perspective_body(body, den)
                    coords, c, r2, scale = ball_polynomial(g)
                    coords = tuple(ratio_columns[j] for j in coords)
                except Refusal as err:
                    if str(err) in [
                        "not a supported quadratic",
                        "polynomial degree",
                        "not an isotropic ball",
                        "foreign ball coordinate",
                        "empty ball",
                    ]:
                        continue
                    raise
                candidates.append((t, zvars[0], d[()], d[(zvars[0],)], coords, c, r2, scale))
        if t[0] not in ["q", "v"]:
            stack.extend(t[1:])
    if len(candidates) != 1:
        raise Refusal("perspective product")
    product, z, alpha, beta, coords, c, r2, scale = candidates[0]

    # An independent formal variable preserves the product's coefficient and
    # exposes nonlinear enclosing arithmetic instead of erasing it with zero.
    atom = parser.nvariables
    replaced = {}

    def substitute(root):
        key = id(root)
        if key not in replaced:
            parser.budget.poll()
            if root is product:
                value = ("v", atom)
            elif root[0] in ["q", "v"]:
                value = root
            else:
                value = (root[0], *(substitute(x) for x in root[1:]))
            replaced[key] = value
        return replaced[key]

    whole = parser.poly(substitute(tree))
    if set(whole) - {(), (z,), (atom,)} or whole.get((), 0) != -whole.get((z,), 0):
        raise Refusal("perspective affine residual")
    coefficient = whole.get((atom,), Q(0))
    if coefficient <= 0:
        raise Refusal("positive perspective product coefficient")
    scale = checked(scale * coefficient)
    return Membership(z, coords, c, r2, scale, Q(0), alpha, beta, whole.get((z,), Q(0)) / scale)


@dataclass
class Source:
    variables: tuple
    bounds: tuple[tuple[Q, Q], ...]
    trees: tuple
    rows: tuple
    objective: dict
    objective_tree: tuple
    groups: tuple
    grid: tuple
    members: tuple
    coordinate_groups: tuple
    weights: tuple[Q, ...]
    carriers: tuple
    links: dict
    aggregates: dict


def assignment_grid(model, binaries, parser):
    """Find the written binary grid before expanding any continuous/nonlinear row."""
    from discopt.modeling.core import BinaryOp, Constant, SumOverExpression, UnaryOp, Variable

    budget = parser.budget
    old_limit, old_deadline = budget.limit, budget.deadline
    budget.limit = min(old_limit, budget.work + 100_000)
    budget.deadline = min(old_deadline, time.perf_counter() + 0.25)
    binary_cache, degree_cache = {}, {}

    def binary_only(e, depth=0):
        budget.poll()
        if depth >= 128:
            raise Refusal("grid expression depth")
        key = id(e)
        if key not in binary_cache:
            if type(e) is Variable:
                value = parser.index.get(id(e)) in binaries
            elif type(e) is Constant:
                value = True
            elif type(e) is BinaryOp:
                value = binary_only(e.left, depth + 1) and binary_only(e.right, depth + 1)
            elif type(e) is UnaryOp:
                value = binary_only(e.operand, depth + 1)
            elif type(e) is SumOverExpression:
                value = all(binary_only(c, depth + 1) for c in e.terms)
            else:
                value = False
            binary_cache[key] = value
        return binary_cache[key]

    def degree(e, depth=0):
        budget.poll()
        if depth >= 128:
            raise Refusal("grid expression depth")
        key = id(e)
        if key not in degree_cache:
            if type(e) is Constant:
                value = 0
            elif type(e) is Variable:
                value = 1
            elif type(e) is UnaryOp and e.op == "neg":
                value = degree(e.operand, depth + 1)
            elif type(e) is SumOverExpression:
                value = 0
                for c in e.terms:
                    value = max(value, degree(c, depth + 1))
                    if value > 1:
                        break
            elif type(e) is BinaryOp:
                a = degree(e.left, depth + 1)
                if a > 1:
                    value = 2
                else:
                    b = degree(e.right, depth + 1)
                    if e.op in ["+", "-"]:
                        value = max(a, b)
                    elif e.op == "*":
                        value = min(2, a + b)
                    elif e.op == "/" and b == 0:
                        value = a
                    else:
                        value = 2
            else:
                value = 2
            degree_cache[key] = value
        return degree_cache[key]

    one, capacity, known = [], [], {}
    try:
        if degree(model._objective.expression) != 1 or binary_only(model._objective.expression):
            raise Refusal("written continuous affine objective required")
        for i, row in enumerate(model._constraints):
            budget.poll()
            if not binary_only(row.body) or degree(row.body) > 1:
                continue
            tree = parser.capture(row.body)
            if row.sense == ">=":
                tree = ("neg", tree)
            elif row.sense not in ["<=", "=="]:
                raise Refusal("row sense")
            if row.rhs:
                raise Refusal("non-normalized row")
            p = parser.poly(tree)
            known[i] = p
            linear = {k[0]: v for k, v in p.items() if k}
            side = -p.get((), Q(0))
            if linear and side and all(v == side for v in linear.values()):
                if row.sense == "==":
                    one.append((i, frozenset(linear)))
                elif side > 0:
                    capacity.append((i, frozenset(linear)))
        if sorted(j for _, r in one for j in r) != sorted(binaries) or sorted(
            j for _, r in capacity for j in r
        ) != sorted(binaries):
            raise Refusal("partition/capacity grid")
        n, K = len(one), len(capacity)
        if (
            n < 2
            or K < n
            or any(len(r) != K for _, r in one)
            or any(len(r) != n for _, r in capacity)
        ):
            raise Refusal("grid dimensions")
        region = {z: a for a, (_, r) in enumerate(capacity) for z in r}
        grid = []
        for _, line in one:
            cells = [-1] * K
            for z in line:
                budget.poll()
                a = region[z]
                if cells[a] != -1:
                    raise Refusal("grid intersection")
                cells[a] = z
            grid.append(tuple(cells))
        return tuple(one + capacity), tuple(grid), known
    finally:
        budget.limit, budget.deadline = old_limit, old_deadline


def capture(model, budget):
    from discopt.modeling.core import Constraint, ObjectiveSense, VarType

    variables = tuple(model._variables)
    if not variables or len(variables) > 20000 or len(model._constraints) > 20000:
        raise Refusal("capture size")
    if model._objective is None or model._objective.sense != ObjectiveSense.MINIMIZE:
        raise Refusal("minimization required")
    if (
        model._builder_linear_blocks
        or getattr(model, "_logical_constraints", [])
        or getattr(model, "_disjunctions", [])
        or any(type(row) is not Constraint for row in model._constraints)
    ):
        raise Refusal("additional model semantics")
    if any(v.shape != () for v in variables):
        raise Refusal("scalar variables required")
    if not any(v.var_type in [VarType.BINARY, VarType.INTEGER] for v in variables):
        raise Refusal("binary grid required")
    binaries = set()
    for i, v in enumerate(variables):
        budget.poll()
        if (
            v.var_type in [VarType.BINARY, VarType.INTEGER]
            and float(v.lb) == 0
            and float(v.ub) == 1
        ):
            binaries.add(i)
        elif v.var_type != VarType.CONTINUOUS:
            raise Refusal("scalar binary grid required")
    if not binaries:
        raise Refusal("scalar binary grid required")
    parser = Parser(variables, budget)
    groups, grid, known = assignment_grid(model, binaries, parser)
    n = len(grid)
    objective_tree = parser.capture(model._objective.expression)
    objective = parser.poly(objective_tree)
    if not affine(objective) or any(
        len(k) == 1 and (v <= 0 or k[0] in binaries) for k, v in objective.items()
    ):
        raise Refusal("positive linear objective required")
    costs = {k[0]: v for k, v in objective.items() if k}
    if not costs or len(costs) % (n * (n - 1) // 2):
        raise Refusal("complete pair objective required")
    bounds = []
    for v in variables:
        budget.poll()
        bounds.append((number(v.lb), number(v.ub)))
    bounds = tuple(bounds)
    trees = []
    rows = []
    nonlinear = []
    links = {}
    aggregates = {}
    for row_index, row in enumerate(model._constraints):
        budget.poll()
        tree = parser.capture(row.body)
        if row.sense == ">=":
            tree = ("neg", tree)
        elif row.sense not in ["<=", "=="]:
            raise Refusal("row sense")
        if row.rhs:
            raise Refusal("non-normalized row")
        trees.append(tree)
        try:
            p = known[row_index] if row_index in known else parser.poly(tree)
        except Refusal as err:
            if str(err) not in ["not a supported quadratic", "polynomial degree"]:
                raise
            p = None
        rows.append((p, row.sense == "=="))
        i = len(rows) - 1
        if p is None or not affine(p):
            nonlinear.append(i)
            continue
        linear = {k[0]: v for k, v in p.items() if k}
        side = -p.get((), Q(0))
        if len(linear) == 2 and len(set(linear) & binaries) == 1 and not side and row.sense != "==":
            z = next(iter(set(linear) & binaries))
            v = next(iter(set(linear) - binaries))
            a = linear[v]
            if a > 0 and linear[z] <= 0:
                links[v] = (z, -linear[z] / a, i, a)
        if row.sense == "==" and not side and linear:
            for x, a in linear.items():
                if (
                    x not in binaries
                    and a in [1, -1]
                    and all(c == -a for j, c in linear.items() if j != x)
                ):
                    aggregates[x] = (frozenset(j for j in linear if j != x), i)

    K = len(grid[0])
    matched = {}
    for i in nonlinear:
        m = membership(trees[i], parser, binaries)
        if m.selector in matched:
            raise Refusal("ambiguous membership")
        matched[m.selector] = (m, i)
    if set(matched) != binaries:
        raise Refusal("complete membership grid")
    coordinate_groups = []
    members = []
    for line in grid:
        if len({bool(matched[z][0].alpha) for z in line}) != 1:
            raise Refusal("mixed object membership")
        object_members = []
        positions = None
        for z in line:
            m, i = matched[z]
            if m.alpha:
                targets = []
                for v in m.coords:
                    if v not in links or links[v][0] != z or bounds[v][0] != 0:
                        raise Refusal("complete two-sided hull links")
                    candidates = [x for x, (copies, _) in aggregates.items() if v in copies]
                    if len(candidates) != 1:
                        raise Refusal("copy aggregation")
                    targets.append(candidates[0])
                order = sorted(range(len(targets)), key=targets.__getitem__)
                pos = tuple(targets[k] for k in order)
                m = Membership(
                    z,
                    tuple(m.coords[k] for k in order),
                    tuple(m.center[k] for k in order),
                    m.radius2,
                    m.scale,
                    m.big_m,
                    m.alpha,
                    m.beta,
                    m.extra,
                )
            else:
                pos = m.coords
            if positions is None:
                positions = pos
            if pos != positions:
                raise Refusal("object coordinates")
            object_members.append((m, i))
        coordinate_groups.append(positions)
        members.append(tuple(object_members))
    if len({x for p in coordinate_groups for x in p}) != sum(map(len, coordinate_groups)):
        raise Refusal("disjoint objects required")
    d = len(coordinate_groups[0])
    if not d or any(len(p) != d for p in coordinate_groups):
        raise Refusal("common dimension")
    # Aggregation must sum exactly the private copies of this object's regions.
    for positions, mm in zip(coordinate_groups, members):
        if not mm[0][0].alpha:
            continue
        for k, x in enumerate(positions):
            copies = frozenset(m.coords[k] for m, _ in mm)
            if len(copies) != K or aggregates.get(x, (None,))[0] != copies:
                raise Refusal("full aggregation")
    coordinate = {j: (i, k) for i, pos in enumerate(coordinate_groups) for k, j in enumerate(pos)}
    triples = {}
    carriers = []
    for t, w in costs.items():
        found = {}
        for i, (p, eq) in enumerate(rows):
            if p is None or eq or len(p) != 3 or () in p or (t,) not in p or p[(t,)] >= 0:
                continue
            a = -p[(t,)]
            others = [(j[0], v / a) for j, v in p.items() if j != (t,)]
            if len(others) != 2 or set(v for _, v in others) != {-1, 1}:
                continue
            plus = next(j for j, v in others if v == 1)
            minus = next(j for j, v in others if v == -1)
            if plus not in coordinate or minus not in coordinate:
                continue
            oi, k = coordinate[plus]
            oj, other_coordinate = coordinate[minus]
            if oi == oj or k != other_coordinate:
                continue
            found[plus, minus] = (i, a)
        if len(found) != 2 or next(iter(found))[::-1] not in found:
            raise Refusal("two epigraph signs")
        plus, minus = next(iter(found))
        oi, k = coordinate[plus]
        oj, _ = coordinate[minus]
        triple = (min(oi, oj), max(oi, oj), k)
        if triple in triples:
            raise Refusal("shared pair carrier")
        triples[triple] = w
        carriers.append((t, w, tuple(found.values())))
    if set(triples) != {(i, j, k) for i, j in combinations(range(n), 2) for k in range(d)}:
        raise Refusal("complete pair graph")
    weights = tuple(triples[0, 1, k] for k in range(d))
    if any(w != weights[k] for (i, j, k), w in triples.items()):
        raise Refusal("uniform pair weights")
    return Source(
        variables,
        bounds,
        tuple(trees),
        tuple(rows),
        objective,
        objective_tree,
        groups,
        grid,
        tuple(members),
        tuple(coordinate_groups),
        weights,
        tuple(carriers),
        links,
        aggregates,
    )


@dataclass(frozen=True)
class Interval:
    lo: Q
    hi: Q

    def __add__(self, b):
        return Interval(self.lo + b.lo, self.hi + b.hi)

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, b):
        return self + -b

    def __mul__(self, b):
        v = [x * y for x in (self.lo, self.hi) for y in (b.lo, b.hi)]
        return Interval(min(v), max(v))

    def __truediv__(self, b):
        if b.lo <= 0 <= b.hi:
            raise Refusal("denominator crosses zero")
        return self * Interval(1 / b.hi, 1 / b.lo)

    def magnitude(self):
        return max(abs(self.lo), abs(self.hi))


def evaluate_interval(tree, box, budget, *, _cache=None):
    """Rational expression range and forward floating-evaluation allowance.

    Basic arithmetic uses a conservative binary64 roundoff factor; powers are
    restricted to integer squares and receive a larger allowance. No libm is
    used in the certificate or its square roots.
    """
    cache = {} if _cache is None else _cache
    stack = [(tree, False)]
    u = Q(1, 1 << 50)
    tiny = Q(1, 1 << 1074)
    while stack:
        t, ready = stack.pop()
        identity = id(t)
        if identity in cache:
            continue
        budget.poll()
        if t[0] == "q":
            value, err = Interval(t[1], t[1]), Q(0)
        elif t[0] == "v":
            value, err = Interval(*box[t[1]]), Q(0)
        elif not ready:
            stack.append((t, True))
            stack.extend((c, False) for c in t[1:])
            continue
        else:
            parts = [cache[id(c)] for c in t[1:]]
            a, ea = parts[0]
            op = t[0]
            if op == "neg":
                value, err = -a, ea
            elif op in ["+", "-", "sum"]:
                value = Interval(Q(0), Q(0))
                err = Q(0)
                for i, (b, eb) in enumerate(parts):
                    if op == "-" and i == 1:
                        b = -b
                    err = err + eb + u * (value.magnitude() + b.magnitude() + err + eb) + tiny
                    value = value + b
            elif op == "*" or (op == "**" and t[2] == ("q", Q(2))):
                b, eb = parts[1] if op == "*" else (a, ea)
                value = a * b
                err = (
                    a.magnitude() * eb
                    + b.magnitude() * ea
                    + ea * eb
                    + u * (a.magnitude() + ea) * (b.magnitude() + eb)
                    + tiny
                )
                if op == "**" and a.lo <= 0 <= a.hi:
                    value = Interval(Q(0), value.hi)
            elif op == "/":
                b, eb = parts[1]
                minimum = min(abs(b.lo), abs(b.hi))
                value = a / b
                if minimum <= eb:
                    raise Refusal("unresolved denominator rounding")
                err = (
                    (ea + a.magnitude() * eb / minimum) / (minimum - eb)
                    + u * (a.magnitude() + ea) / (minimum - eb)
                    + tiny
                )
            else:
                raise Refusal("unsupported interval operation")
        if value.magnitude() + err > Q(float.fromhex("0x1.fffffffffffffp+1023")) / 4:
            raise Refusal("evaluation overflow")
        scale = 1 << 128
        value = Interval(
            Q(math.floor(value.lo * scale), scale), Q(math.ceil(value.hi * scale), scale)
        )
        err = Q(math.ceil(err * scale), scale)
        cache[identity] = value, checked(err)
    return cache[id(tree)]


def floating_allowances(tree, box, budget):
    """Forward value error and a weighted absolute AD error majorant.

    The derivative norm is sum_j |dF/dx_j| sup|x_j| with cancellation removed.
    Its error channel pays for primal value errors, derivative arithmetic, and
    reverse accumulation. Only the error channel enlarges the sharper symbolic
    Jacobian scale. This also covers cancellation in the stored derivative.
    """
    roles = {}
    boxes = []

    def canonical(t):
        budget.poll()
        if t[0] == "v":
            if t[1] not in roles:
                if len(roles) == MAX_MATRIX_CHECK_TERMS:
                    raise Refusal("matrix row term limit")
                roles[t[1]] = len(roles)
                boxes.append(box[t[1]])
            return ("v", roles[t[1]])
        if t[0] == "q":
            return t
        return (t[0], *(canonical(c) for c in t[1:]))

    identity = canonical(tree), tuple(boxes)
    if identity in budget.floating_cache:
        return budget.floating_cache[identity]
    if len(budget.floating_cache) >= 10000:
        raise Refusal("floating enclosure storage")
    values = {}
    _, row_error = evaluate_interval(tree, box, budget, _cache=values)
    derivatives = {}
    stack = [(tree, False)]
    u = Q(1, 1 << 50)
    tiny = Q(1, 1 << 1074)
    scale = 1 << 128
    while stack:
        t, ready = stack.pop()
        key = id(t)
        if key in derivatives:
            continue
        budget.poll()
        if t[0] == "q":
            d, error = Q(0), Q(0)
        elif t[0] == "v":
            d, error = Interval(*box[t[1]]).magnitude(), Q(0)
        elif not ready:
            stack.append((t, True))
            stack.extend((c, False) for c in t[1:])
            continue
        else:
            op = t[0]
            a, ea = values[id(t[1])]
            da, eda = derivatives[id(t[1])]
            A = a.magnitude()
            if op == "neg":
                d, error = da, eda
            elif op in ["+", "-", "sum"]:
                d = sum(derivatives[id(c)][0] for c in t[1:])
                error = sum(derivatives[id(c)][1] for c in t[1:])
                error += 8 * u * (d + error) + tiny
            elif op == "*":
                b, eb = values[id(t[2])]
                db, edb = derivatives[id(t[2])]
                B = b.magnitude()
                d = A * db + B * da
                error = (A + ea) * edb + ea * db + (B + eb) * eda + eb * da
                error += 8 * u * ((A + ea) * (db + edb) + (B + eb) * (da + eda)) + tiny
            elif op == "/":
                b, eb = values[id(t[2])]
                db, edb = derivatives[id(t[2])]
                m = min(abs(b.lo), abs(b.hi))
                me = m - eb
                if me <= 0:
                    raise Refusal("derivative denominator rounding")
                d = da / m + A * db / m**2
                error = eda / me + da * eb / (m * me)
                error += ((A + ea) * (db + edb) - A * db) / me**2
                error += A * db * (1 / me**2 - 1 / m**2)
                error += 8 * u * ((da + eda) / me + (A + ea) * (db + edb) / me**2) + tiny
            elif op == "**" and t[2] == ("q", Q(2)):
                d = 2 * A * da
                error = 2 * (A * eda + ea * da + ea * eda)
                error += 16 * u * (A + ea) * (da + eda) + tiny
            else:
                raise Refusal("unsupported derivative arithmetic")
        derivatives[key] = (
            checked(Q(math.ceil(d * scale), scale)),
            checked(Q(math.ceil(error * scale), scale)),
        )
    d, error = derivatives[id(tree)]
    # A reverse tape may sum the same derivative paths in a different order.
    # 32 primitives per visited node cover its local partials, path products,
    # accumulation and the verifier's final J_ij*x_j multiplication. The
    # unsigned norm above dominates every path, including shared references.
    count = 32 * (len(values) + budget.work)
    gamma = count * u
    if gamma >= Q(1, 4):
        raise Refusal("derivative roundoff count")
    result = row_error, checked(error + gamma * (d + error) / (1 - gamma)), len(roles)
    budget.floating_cache[identity] = result
    return result


def polynomial_allowance(poly, tree, box, budget):
    gradient = {}
    for powers, coefficient in poly.items():
        for i, var in enumerate(powers):
            term = Interval(coefficient, coefficient)
            for j, other in enumerate(powers):
                if i != j:
                    term = term * Interval(*box[other])
            gradient[var] = gradient.get(var, Interval(Q(0), Q(0))) + term
    scale = max([Q(1)] + [(g * Interval(*box[j])).magnitude() for j, g in gradient.items()])
    derivative_max = max((g.magnitude() for g in gradient.values()), default=Q(0))
    error, derivative_error, terms = floating_allowances(tree, box, budget)
    return row_allowance(scale, derivative_max, error, derivative_error, terms)


@dataclass(frozen=True)
class Envelope:
    balls: tuple[Ball, ...]
    box: tuple[tuple[Q, Q], ...]
    epigraph_loss: Q
    row_allowances: tuple[Q, ...]


def envelope(source, budget):
    """Cover both original internal row gates and the snapped reporting gate."""
    eta = _BINARY_TOL
    box = []
    binary = {z for line in source.grid for z in line}
    for i, (lo, hi) in enumerate(source.bounds):
        budget.poll()
        box.append((lo - bound_allowance(lo), hi + bound_allowance(hi)))
        if i in binary:
            box[-1] = (-eta, 1 + eta)
    allowances = []
    for tree, (poly, _) in zip(source.trees, source.rows):
        allowances.append(
            polynomial_allowance(poly, tree, box, budget)
            if poly is not None and affine(poly)
            else Q(0)
        )
    for row, _ in source.groups:
        p, _ = source.rows[row]
        constant = -p.get((), Q(0))
        nu = allowances[row] / abs(constant)
        width = len(source.grid[0]) if source.rows[row][1] else len(source.grid)
        if width * eta + nu >= 1:
            raise Refusal("ambiguous rounded assignment")
    K = len(source.grid[0])
    d = len(source.weights)
    per_region = [[] for _ in range(K)]
    for positions, members in zip(source.coordinate_groups, source.members):
        for a, (m, row) in enumerate(members):
            budget.poll()
            if not m.alpha:
                poly, _ = source.rows[row]
                nu = polynomial_allowance(poly, source.trees[row], box, budget)
                allowances[row] = nu
                radius = sqrt_upper(m.radius2 + m.big_m * eta + nu / m.scale)
            else:
                off = []
                for v in m.coords:
                    z, U, link_row, scale = source.links[v]
                    upper = max(U * eta + allowances[link_row] / scale, -box[v][0])
                    off.append(upper)
                max_row_nu = Q(0)
                for selected in [False, True]:
                    y = Interval(1 - eta, 1 + eta) if selected else Interval(-eta, eta)
                    t = Interval(m.alpha, m.alpha) + Interval(m.beta, m.beta) * y
                    if t.lo <= 0:
                        raise Refusal("perspective denominator")
                    sector = list(box)
                    sector[m.selector] = (y.lo, y.hi)
                    for k, v in enumerate(m.coords):
                        if not selected:
                            sector[v] = (max(box[v][0], -off[k]), min(box[v][1], off[k]))
                    normalized = []
                    scale_value = Q(1)
                    derivative_max = Q(0)
                    for v, c in zip(m.coords, m.center):
                        vbox = Interval(*sector[v])
                        normalized.append(vbox / t)
                        derivative = Interval(2, 2) * (vbox / t - Interval(c, c))
                        scale_value = max(scale_value, m.scale * (derivative * vbox).magnitude())
                        derivative_max = max(derivative_max, m.scale * derivative.magnitude())
                    norm2 = Interval(Q(0), Q(0))
                    for v in normalized:
                        norm2 = norm2 + v * v
                    derivative_y = Interval(m.beta, m.beta) * (
                        Interval(
                            sum(c * c for c in m.center) - m.radius2,
                            sum(c * c for c in m.center) - m.radius2,
                        )
                        - norm2
                    ) + Interval(m.extra, m.extra)
                    scale_value = max(scale_value, m.scale * (derivative_y * y).magnitude())
                    derivative_max = max(derivative_max, m.scale * derivative_y.magnitude())
                    err, derivative_error, terms = floating_allowances(source.trees[row], sector, budget)
                    max_row_nu = max(
                        max_row_nu, row_allowance(scale_value, derivative_max, err, derivative_error, terms)
                    )
                allowances[row] = max_row_nu
                t = Interval(m.alpha, m.alpha) + Interval(m.beta, m.beta) * Interval(
                    1 - eta, 1 + eta
                )
                radius = t.hi * sqrt_upper(
                    m.radius2 + (abs(m.extra) * eta + max_row_nu / m.scale) / t.lo
                )
                radius += max(abs(t.lo - 1), abs(t.hi - 1)) * sqrt_upper(
                    sum(c * c for c in m.center)
                )
                leakage = []
                for k, x in enumerate(positions):
                    copies, agg_row = source.aggregates[x]
                    leak = allowances[agg_row]
                    for copy in copies:
                        if copy == m.coords[k]:
                            continue
                        _, U, link_row, scale = source.links[copy]
                        leak += max(U * eta + allowances[link_row] / scale, -box[copy][0])
                    leakage.append(leak)
                radius += sqrt_upper(sum(x * x for x in leakage))
            per_region[a].append(Ball(m.center, radius))
    balls = []
    for group in per_region:
        center = group[0].center
        radius = max(
            b.radius + sqrt_upper(sum((x - y) ** 2 for x, y in zip(b.center, center)))
            for b in group
        )
        balls.append(Ball(center, radius))
    common_box = tuple(
        (
            min(box[pos[k]][0] for pos in source.coordinate_groups),
            max(box[pos[k]][1] for pos in source.coordinate_groups),
        )
        for k in range(d)
    )
    for ball in balls:
        gap = sum((max(lo, min(c, hi)) - c) ** 2 for c, (lo, hi) in zip(ball.center, common_box))
        if gap > ball.radius**2:
            raise Refusal("empty candidate region")
    loss = sum(
        w * max(allowances[i] / scale for i, scale in signs) for _, w, signs in source.carriers
    )
    # The native objective can round below its exact affine value. Keep its
    # stored expression, so large cancelled terms cannot disappear from this
    # allowance when exact polynomial expansion combines coefficients.
    _, objective_error = evaluate_interval(source.objective_tree, box, budget)
    loss += objective_error
    return Envelope(tuple(balls), common_box, loss, tuple(allowances))


@dataclass(frozen=True)
class Certificate:
    floor: float
    cheap_floor: float
    seconds: float
    source: Source
    envelope: Envelope


def certify(model, *, deadline, joint=True, _shared_import_seconds=None):
    """Return a completed lower-bound certificate or refuse without mutation."""
    # The premise-error contract covers IEEE binary64 arithmetic and the
    # documented <1 ulp pow implementation on the benchmark's two glibc builds:
    # https://github.com/bminor/glibc/blob/release/2.34/master/sysdeps/ieee754/dbl-64/e_pow.c
    # https://github.com/bminor/glibc/blob/release/2.39/master/sysdeps/ieee754/dbl-64/e_pow.c
    from discopt.solvers._float_environment import glibc_version, standard_float_environment

    if not standard_float_environment():
        raise Refusal("unsupported floating-point environment or rounding mode")
    if glibc_version() not in ("2.34", "2.39"):
        raise Refusal("unverified floating evaluation platform")
    start = time.perf_counter()
    budget = Budget(deadline)
    source = capture(model, budget)
    capture_seconds = time.perf_counter() - start
    import_started = time.perf_counter()
    from discopt.validation import feasibility

    # Ordinary search imports this same verifier (including scipy.optimize via
    # validation.__init__). Exclude that shared cost from activity, including
    # refusals after capture, while leaving the entry-based deadline unchanged.
    start = time.perf_counter()
    if _shared_import_seconds is not None:
        _shared_import_seconds[0] += start - import_started
    if (
        number(feasibility.ABS_TOL) != _ABS_TOL
        or number(feasibility.INT_TOL) != _BINARY_TOL
        or number(feasibility.BOUND_REL_TOL) != _REL_TOL
    ):
        raise Refusal("unsupported native verification tolerances")
    outer = envelope(source, budget)
    K = len(outer.balls)
    n = len(source.grid)
    d = len(source.weights)
    if K * K * (64 + 64 * d) > 16 * 1024 * 1024:
        raise Refusal("pair storage")
    costs = [[Q(0)] * K for _ in range(K)]
    edges = {}
    for a, b in combinations(range(K), 2):
        budget.poll(d)
        costs[a][b], edges[a, b] = pair_certificate(outer.balls[a], outer.balls[b], source.weights)
        costs[b][a] = costs[a][b]
    if not any(v for row in costs for v in row):
        raise Refusal("zero pair information")
    cheap = subset_floor(costs, n, budget)
    constant = source.objective.get((), Q(0))
    floor = cheap.bound + constant - outer.epigraph_loss
    if floor <= 0:
        raise Refusal("no positive floor")
    cheap_value = down(floor)
    if joint and time.perf_counter() < deadline:
        import numpy as np

        weights = np.array([float(w) for w in source.weights])

        def refine(selected):
            balls = tuple(outer.balls[a] for a in selected)
            pairs = list(combinations(range(n), 2))
            u = np.array([a for a, b in pairs])
            v = np.array([b for a, b in pairs])
            s = np.array([[float(x) for x in edges[selected[a], selected[b]]] for a, b in pairs])
            centers = np.array([[float(x) for x in ball.center] for ball in balls])
            radii = np.array([float(ball.radius) for ball in balls])
            best = s.copy()
            best_value = -math.inf
            average = centers.copy()
            for iteration in range(64):
                budget.poll(len(pairs) * d)
                g = np.zeros((n, d))
                np.add.at(g, u, s)
                np.add.at(g, v, -s)
                norms = np.linalg.norm(g, axis=1)
                value = float(np.sum(g * centers) - radii @ norms)
                if math.isfinite(value) and value > best_value:
                    best = s.copy()
                    best_value = value
                points = centers - radii[:, None] * g / np.maximum(norms[:, None], 1e-300)
                average += (points - average) / (iteration + 1)
                upper = float(np.sum(np.abs(average[u] - average[v]) * weights))
                grad = points[u] - points[v]
                norm2 = float(np.sum(grad * grad))
                if not math.isfinite(upper) or not math.isfinite(norm2):
                    break
                if not norm2:
                    break
                step = max(0.0, upper - value) / norm2
                s = np.clip(s + step * grad, -weights, weights)
            proposal = {pair: best[i] for i, pair in enumerate(pairs)}
            return joint_certificate(balls, source.weights, proposal)

        stronger = subset_floor(costs, n, budget, refine=refine)
        floor = max(floor, stronger.bound + constant - outer.epigraph_loss)
    return Certificate(
        down(floor), cheap_value, capture_seconds + time.perf_counter() - start, source, outer
    )


# State exists only for an admitted outer Model.solve. Preparation helpers return
# before ordinary recursive work; no wrapper or hot solve frame is introduced.
_local = threading.local()
_logger = logging.getLogger(__name__)


def marker(applicable, acted, seconds):
    if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
        print(
            f"[feature] name=exclusive-region-points applicable={int(applicable)} "
            f"acted={int(acted)} seconds={seconds:.9f}",
            flush=True,
        )


def prepare(model, args, kwargs, entry_kind):
    if os.environ.get("DISCOPT_EXCLUSIVE_REGION_POINTS", "1") != "1":
        return
    start = time.perf_counter()
    from discopt.modeling.core import _SOLVE_OWNED_MODELS

    if entry_kind != "solve" or args or len(_SOLVE_OWNED_MODELS.get()) > 1:
        marker(False, False, time.perf_counter() - start)
        return
    allowed = {
        "time_limit",
        "threads",
        "max_nodes",
        "gap_tolerance",
        "abs_gap_tolerance",
        "deterministic",
        "verify_incumbent",
    }
    if kwargs.keys() - allowed or kwargs.get("verify_incumbent", True) is not True:
        marker(False, False, time.perf_counter() - start)
        return
    limit = kwargs.get("time_limit", 3600.0)
    if not isinstance(limit, (float, int)) or not math.isfinite(limit) or limit <= 0:
        marker(False, False, time.perf_counter() - start)
        return
    shared_import_seconds = [0.0]
    try:
        route_budget = min(5.0, 0.1 * limit)
        certificate = certify(
            model, deadline=start + 0.8 * route_budget, _shared_import_seconds=shared_import_seconds
        )
    except (Refusal, MemoryError, OverflowError, ZeroDivisionError):
        marker(False, False, time.perf_counter() - start - shared_import_seconds[0])
        return
    states = getattr(_local, "states", None)
    if states is None:
        states = {}
        _local.states = states
    states[id(model)] = {
        "certificate": certificate,
        "published": None,
        "failed": False,
        "verification_limit": 0.2 * route_budget,
    }
    # Charge only preparation actually performed. Return verification is
    # bounded reporting work; no unused reserve is taken from ordinary search.
    kwargs["time_limit"] = max(0.0, float(limit) - (time.perf_counter() - start))


def _point_values(certificate, result):
    point = getattr(result, "x", None)
    if point is None:
        return None
    values = []
    for v in certificate.source.variables:
        try:
            x = point[v.name]
            if getattr(x, "size", 1) != 1:
                raise Refusal("scalar returned point")
            values.append(number(x.item() if hasattr(x, "item") else x))
        except (KeyError, TypeError, ValueError):
            raise Refusal("original result variable map") from None
    return values


def original_envelope(certificate, result, *, deadline):
    values = _point_values(certificate, result)
    if values is None:
        raise Refusal("missing original incumbent")
    source = certificate.source
    eta = _BINARY_TOL
    binaries = {z for line in source.grid for z in line}
    for i, (x, (lo, hi)) in enumerate(zip(values, source.bounds)):
        if not lo - bound_allowance(lo) <= x <= hi + bound_allowance(hi):
            raise Refusal("original incumbent bounds")
        if i in binaries and min(abs(x), abs(x - 1)) > eta:
            raise Refusal("original incumbent integrality")
    # The reporting verifier checks rows at snapped binaries. An internal
    # incumbent may instead have been checked without snapping. Prove one
    # complete branch, never a per-row mixture of the two acceptance sets.
    snapped = [Q(1 if x > Q(1, 2) else 0) if i in binaries else x for i, x in enumerate(values)]
    budget = Budget(deadline)
    valid = False
    for candidate in [values, snapped]:
        point = tuple((x, x) for x in candidate)
        valid = True
        for tree, (_, equality), allowance in zip(
            source.trees, source.rows, certificate.envelope.row_allowances
        ):
            value, _ = evaluate_interval(tree, point, budget)
            if value.hi > allowance or (equality and value.lo < -allowance):
                valid = False
                break
        if valid:
            break
    if not valid:
        raise Refusal("original incumbent premise")
    objective = source.objective.get((), Q(0)) + sum(
        v * values[k[0]] for k, v in source.objective.items() if k
    )
    return objective


def observe_incumbent(model, objective):
    """A publication contradiction is visible and never repaired by capping."""
    state = getattr(_local, "states", {}).get(id(model))
    if state is None or state["published"] is None:
        return True
    if (
        objective is not None
        and math.isfinite(float(objective))
        and float(objective) < state["published"]
    ):
        state["failed"] = True
        _logger.error(
            "exclusive-region-points: later incumbent %.17g below published floor %.17g",
            objective,
            state["published"],
        )
        if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
            print("[exclusive-region-points] contract_failures=1 later_incumbent=1", flush=True)
        return False
    return not state["failed"]


def finish(model, result):
    """Publish only after ordinary search and its original reporting check.

    The certificate never enters the ordinary tree or an incumbent cutoff. Thus
    no earlier internal incumbent can be pruned by a newly published floor.
    Every return through this scope is checked, including a later result after a
    previous publication in the same scope. A new solve has a fresh scope.
    """
    state = getattr(_local, "states", {}).get(id(model))
    if state is None:
        return
    certificate = state["certificate"]
    started = time.perf_counter()
    acted = False
    if not hasattr(result, "_set_bound") or result.status in ["infeasible", "unbounded", "error"]:
        marker(True, False, certificate.seconds + time.perf_counter() - started)
        return
    objective = getattr(result, "objective", None)
    if not observe_incumbent(model, objective):
        marker(True, False, certificate.seconds + time.perf_counter() - started)
        return
    if result.status == "optimal":
        marker(True, False, certificate.seconds + time.perf_counter() - started)
        return
    if objective is not None:
        if not math.isfinite(float(objective)) or certificate.floor > float(objective):
            state["failed"] = True
            _logger.error("exclusive-region-points: publication refused, floor exceeds incumbent")
            marker(True, False, certificate.seconds + time.perf_counter() - started)
            return
        try:
            repriced = original_envelope(
                certificate, result, deadline=started + state["verification_limit"]
            )
        except Refusal:
            _logger.error(
                "exclusive-region-points: publication refused, original incumbent outside envelope"
            )
            marker(True, False, certificate.seconds + time.perf_counter() - started)
            return
        # Preserve the native objective, but never use a stale/underpriced value
        # as evidence that this certificate closes a gap.
        if abs(float(repriced) - float(objective)) > 1e-10 * max(1.0, abs(float(repriced))):
            _logger.error(
                "exclusive-region-points: publication refused, original objective mismatch"
            )
            marker(True, False, certificate.seconds + time.perf_counter() - started)
            return
    old = getattr(result, "bound", None)
    if not (
        getattr(result, "bound_valid", False)
        and old is not None
        and math.isfinite(float(old))
        and old >= certificate.floor
    ):
        from discopt.solvers._publication import record_feature_bound

        result._set_bound(certificate.floor, valid=True, source="exclusive_region_certificate")
        record_feature_bound("exclusive-region-points", certificate.floor, model)
        if objective is None:
            result.gap = None
            result.gap_certified = False
        else:
            result.gap = max(0.0, float(objective) - certificate.floor) / max(
                abs(float(objective)), abs(certificate.floor), 1e-10
            )
            # This feature credits progress only. A time-limited native solve
            # remains time-limited even if a reporting bound is much stronger.
            result.gap_certified = False
        state["published"] = certificate.floor
        acted = True
        if getattr(result, "root_bound", None) is None or result.root_bound < certificate.floor:
            result.root_bound = certificate.floor
    marker(True, acted, certificate.seconds + time.perf_counter() - started)


def cleanup(model):
    getattr(_local, "states", {}).pop(id(model), None)
