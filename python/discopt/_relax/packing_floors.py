"""Certified root bounds for complete planar separation blocks.

Recognition uses exact binary coefficients. All geometry uses outward intervals;
original rows remain in the model. No model name participates in recognition.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
from fractions import Fraction
import functools
import threading
import weakref
import math
import logging
import os
import time

INF = math.inf
logger = logging.getLogger(__name__)


class Refuse(Exception):
    """Unsupported structure, arithmetic, or exhausted complete-work budget."""


def down(x):
    if not math.isfinite(x):
        raise Refuse("nonfinite arithmetic")
    return math.nextafter(x, -INF)


def up(x):
    if not math.isfinite(x):
        raise Refuse("nonfinite arithmetic")
    return math.nextafter(x, INF)


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    @classmethod
    def point(cls, x):
        return cls(float(x), float(x))

    def __add__(self, other):
        other = as_interval(other)
        return Interval(down(self.lo + other.lo), up(self.hi + other.hi))

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + -as_interval(other)

    def __rsub__(self, other):
        return as_interval(other) + -self

    def __mul__(self, other):
        other = as_interval(other)
        values = [a * b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Interval(down(min(values)), up(max(values)))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = as_interval(other)
        if other.lo <= 0 <= other.hi:
            raise Refuse("division through zero")
        return self * Interval(down(1 / other.hi), up(1 / other.lo))

    def sqrt(self):
        # IEEE sqrt; widen also for implementations using a libm call.
        if self.hi < 0:
            raise Refuse("negative radicand")
        lo, hi = math.sqrt(max(0.0, self.lo)), math.sqrt(max(0.0, self.hi))
        for _ in range(4):
            lo, hi = max(0.0, down(lo)), up(hi)
        return Interval(lo, hi)

    def positive(self):
        return Interval(max(0.0, self.lo), max(0.0, self.hi))

    def magnitude(self):
        return max(abs(self.lo), abs(self.hi))


def as_interval(x):
    return x if isinstance(x, Interval) else Interval.point(x)


class Budget:
    def __init__(self, limit):
        self.left = limit

    def use(self, n=1):
        if n > self.left:
            self.left = 0
            raise Refuse("work limit")
        self.left -= n


def exact(x):
    value = float(x)
    if not math.isfinite(value) or Fraction(value) != x:
        raise Refuse("nonexact coefficient operation")
    return x


def add_poly(p, q, budget):
    r = p.copy()
    for key, value in q.items():
        budget.use()
        r[key] = exact(r.get(key, Fraction(0)) + value)
        if not r[key]:
            del r[key]
        if len(r) > 8:
            raise Refuse("monomial cap")
    return r


def scale_poly(p, c, budget):
    return add_poly({}, {k: exact(v * c) for k, v in p.items() if v * c}, budget)


def mul_poly(p, q, budget):
    r = {}
    for k, a in p.items():
        for j, b in q.items():
            budget.use()
            if len(k + j) > 2 or -1 in k + j:
                raise Refuse("degree or root product")
            r = add_poly(r, {tuple(sorted(k + j)): exact(a * b)}, budget)
    return r


@dataclass
class Row:
    poly: dict
    root: dict | None
    lo: float
    hi: float
    tree: tuple
    rhs: float


class Reader:
    def __init__(self, model):
        from discopt.modeling.core import (
            Variable,
            Constant,
            BinaryOp,
            UnaryOp,
            FunctionCall,
            Constraint,
            Model,
        )

        if not isinstance(model, Model):
            raise Refuse("unsupported model type")
        if len(model._variables) > 100_000 or len(model._constraints) > 100_000:
            raise Refuse("stored model cap")
        self.types = Variable, Constant, BinaryOp, UnaryOp, FunctionCall
        self.constraint_type = Constraint
        self.index = {id(v): i for i, v in enumerate(model._variables)}
        self.budget = Budget(100_000)

    def tree(self, e):
        self.budget.use()
        Variable, Constant, BinaryOp, UnaryOp, FunctionCall = self.types
        if isinstance(e, Variable) and id(e) in self.index and e.shape == ():
            return ("v", self.index[id(e)])
        if isinstance(e, Constant):
            if getattr(e.value, "shape", ()) != ():
                raise Refuse("array constant")
            return ("c", float(e.value))
        if isinstance(e, BinaryOp):
            if e.op in ("+", "-", "*"):
                return (e.op, self.tree(e.left), self.tree(e.right))
            if e.op == "**" and isinstance(e.right, Constant):
                if getattr(e.right.value, "shape", ()) != ():
                    raise Refuse("array exponent")
                return ("pow", self.tree(e.left), float(e.right.value))
        if isinstance(e, UnaryOp) and e.op == "neg":
            return ("neg", self.tree(e.operand))
        if isinstance(e, FunctionCall) and e.func_name == "sqrt":
            return ("pow", self.tree(e.args[0]), 0.5)
        raise Refuse("unsupported stored expression")

    def poly(self, tree, roots):
        self.budget.use()
        op = tree[0]
        if op == "v":
            return {(tree[1],): Fraction(1)}
        if op == "c":
            return {(): Fraction(tree[1])} if tree[1] else {}
        p = self.poly(tree[1], roots)
        if op == "neg":
            return scale_poly(p, -1, self.budget)
        if op == "pow":
            exponent = tree[2]
            if exponent == 0.5 and not roots:
                roots.append(p)
                return {(-1,): Fraction(1)}
            if exponent == 0:
                return {(): Fraction(1)}
            if exponent == 1:
                return p
            if exponent == 2:
                return mul_poly(p, p, self.budget)
            raise Refuse("unsupported power")
        q = self.poly(tree[2], roots)
        if op == "*":
            return mul_poly(p, q, self.budget)
        if op == "-":
            q = scale_poly(q, -1, self.budget)
        return add_poly(p, q, self.budget)

    def row(self, constraint):
        self.budget.use()
        if not isinstance(constraint, self.constraint_type):
            raise Refuse("unsupported constraint type")
        if getattr(constraint.rhs, "shape", ()) != ():
            raise Refuse("array side")
        tree = self.tree(constraint.body)
        roots = []
        p = self.poly(tree, roots)
        const = p.pop((), Fraction(0))
        side = float(exact(Fraction(float(constraint.rhs)) - const))
        return Row(
            p,
            roots[0] if roots else None,
            side if constraint.sense in (">=", "==") else -INF,
            side if constraint.sense in ("<=", "==") else INF,
            tree,
            float(constraint.rhs),
        )


def distance(poly):
    squares = {k[0] for k, v in poly.items() if len(k) == 2 and k[0] == k[1] and v == 1}
    edges = [k for k, v in poly.items() if len(k) == 2 and k[0] != k[1] and v == -2]
    if (
        len(poly) == 6
        and len(squares) == 4
        and len(edges) == 2
        and set(edges[0] + edges[1]) == squares
    ):
        return edges
    return None


@dataclass
class Block:
    xs: list
    ys: list
    pairs: dict
    mode: str
    carrier: int
    sign: int = 1
    sides: tuple | None = None
    margins: list | None = None
    containment: list | None = None
    product: Row | None = None
    link: Row | None = None
    offset: float = 0.0


def recognize(model):
    """Recognize within one shared stored-expression and structural-work cap."""
    try:
        return _recognize(model)
    except (Refuse, ValueError, OverflowError, RecursionError):
        return []


def _recognize(model):
    """Return structurally applicable blocks; improvement is not part of A."""
    reader = Reader(model)
    rows = []
    for constraint in model._constraints:
        try:
            rows.append(reader.row(constraint))
        except (Refuse, ValueError, OverflowError, RecursionError):
            if reader.budget.left < 0:
                return []
    groups = {}
    for row in rows:
        reader.budget.use()
        p = row.poly
        linear = {k: v for k, v in p.items() if len(k) == 1}
        quad = {k: v for k, v in p.items() if len(k) == 2}
        mode, carrier, sign, separation = None, None, 1, None
        if row.root is None and not linear:
            if math.isfinite(row.lo):
                separation, edges = row.lo, distance(quad)
            else:
                separation, edges = -row.hi, distance({k: -v for k, v in quad.items()})
            if separation > 0 and edges:
                mode = "area"
        elif len(linear) == (2 if row.root else 1) and row.hi == 0:
            # Root has a sentinel linear term. Only a single negative top-level root is allowed.
            q = linear.copy()
            if row.root and quad:
                continue
            if row.root and q.pop((-1,), None) != -1:
                continue
            if len(q) != 1:
                continue
            ((key, coefficient),) = q.items()
            if abs(coefficient) != 1 or key == (-1,):
                continue
            carrier, sign = key[0], int(coefficient)
            edges = distance(row.root if row.root else {k: -v for k, v in quad.items()})
            mode = "distance" if row.root else "squared"
        if mode and edges:
            groups.setdefault((mode, carrier, sign), []).append((edges, row, separation))
    blocks = []
    for (mode, carrier, sign), edges in groups.items():
        adj = {}
        for pair, _, _ in edges:
            for u, v in pair:
                adj.setdefault(u, set()).add(v)
                adj.setdefault(v, set()).add(u)
        components, seen = [], set()
        for start in sorted(adj):
            if start in seen:
                continue
            todo, comp = [start], set()
            while todo:
                u = todo.pop()
                if u not in comp:
                    comp.add(u)
                    todo.extend(adj[u] - comp)
            seen.update(comp)
            if len(comp) >= 3 and all(len(adj[u]) == len(comp) - 1 for u in comp):
                components.append(comp)
        for ci, cx in enumerate(components):
            for cy in components[ci + 1 :]:
                reader.budget.use(len(edges))
                if len(cx) != len(cy):
                    continue
                used = [e for e in edges if set(e[0][0] + e[0][1]) <= cx | cy]
                if len(used) != len(cx) * (len(cx) - 1) // 2:
                    continue
                pairing = {}
                for x in cx:
                    reader.budget.use(len(used))
                    candidates = [set(a + b) & cy for (a, b), _, _ in used if x in a + b]
                    common = set.intersection(*candidates) if candidates else set()
                    if len(common) == 1:
                        pairing[x] = common.pop()
                if len(pairing) != len(cx) or len(set(pairing.values())) != len(cy):
                    continue
                xs = sorted(cx)
                ys = [pairing[x] for x in xs]
                pairs = {}
                for pair, row, separation in used:
                    xe = next((e for e in pair if set(e) <= cx), None)
                    ye = next((e for e in pair if set(e) <= cy), None)
                    if xe is None or ye is None or {pairing[x] for x in xe} != set(ye):
                        break
                    pairs[tuple(sorted(xs.index(x) for x in xe))] = (row, separation)
                if len(pairs) != len(used):
                    continue
                block = Block(xs, ys, pairs, mode, carrier, sign)
                if mode != "area":
                    if carrier not in cx | cy:
                        blocks.append(block)
                    continue
                links = {}
                for row in rows:
                    reader.budget.use()
                    if row.root or len(row.poly) != 2 or not math.isfinite(row.hi):
                        continue
                    plus = [k[0] for k, v in row.poly.items() if len(k) == 1 and v == 1]
                    minus = [k[0] for k, v in row.poly.items() if len(k) == 1 and v == -1]
                    if (
                        len(plus) == len(minus) == 1
                        and plus[0] in cx | cy
                        and minus[0] not in cx | cy
                    ):
                        links.setdefault(plus[0], []).append((minus[0], -row.hi, row))
                keep = [
                    i
                    for i, (x, y) in enumerate(zip(xs, ys))
                    if len(links.get(x, [])) == len(links.get(y, [])) == 1
                    and links[x][0][1] == links[y][0][1]
                    and links[x][0][1] >= 0
                    and math.isfinite(float(model._variables[x].lb))
                    and math.isfinite(float(model._variables[y].lb))
                ]
                if len(keep) < 3:
                    continue
                oldpairs = block.pairs
                block.pairs = {
                    (i, j): oldpairs[tuple(sorted((oldi, oldj)))]
                    for i, oldi in enumerate(keep)
                    for j, oldj in enumerate(keep)
                    if i < j
                }
                xs, ys = [xs[i] for i in keep], [ys[i] for i in keep]
                block.xs, block.ys = xs, ys
                if len({links[x][0][0] for x in xs}) != 1 or len({links[y][0][0] for y in ys}) != 1:
                    continue
                if any(
                    links[x][0][1] != links[y][0][1] or links[x][0][1] < 0 for x, y in zip(xs, ys)
                ):
                    continue
                W, H = links[xs[0]][0][0], links[ys[0]][0][0]
                for product in rows:
                    reader.budget.use()
                    if (
                        product.root
                        or product.lo != 0
                        or product.hi != 0
                        or product.poly.get(tuple(sorted((W, H)))) != -1
                    ):
                        continue
                    rest = {k: v for k, v in product.poly.items() if k != tuple(sorted((W, H)))}
                    if len(rest) != 1:
                        continue
                    ((key, coefficient),) = rest.items()
                    if len(key) != 1 or coefficient != 1:
                        continue
                    area = key[0]
                    for link in rows:
                        reader.budget.use()
                        if (
                            link.root
                            or not math.isfinite(link.lo)
                            or link.lo != link.hi
                            or len(link.poly) != 2
                            or link.poly.get((area,)) != -1
                        ):
                            continue
                        rest = {k: v for k, v in link.poly.items() if k != (area,)}
                        ((key, coefficient),) = rest.items()
                        if len(key) != 1 or coefficient != 1:
                            continue
                        roots = []
                        try:
                            obj = reader.poly(reader.tree(model._objective.expression), roots)
                        except (Refuse, AttributeError):
                            continue
                        if (
                            roots
                            or obj != {key: Fraction(1)}
                            or model._objective.sense.value != "minimize"
                        ):
                            continue
                        block.carrier = key[0]
                        block.sides = W, H
                        block.margins = [links[x][0][1] for x in xs]
                        block.containment = [links[j][0][2] for j in xs + ys]
                        block.product, block.link, block.offset = product, link, -link.lo
                        blocks.append(block)
    return blocks


def evaluate(tree, boxes):
    """Enclose the stored evaluator and its absolute roundoff error.

    Basic operations propagate prior errors before adding a local error. The
    square-root perturbation inequality |sqrt(a)-sqrt(b)| <= sqrt(|a-b|)
    also covers a zero argument. Four ulps cover the native pow/sqrt paths.
    """
    op = tree[0]
    if op == "v":
        return boxes[tree[1]], 0.0
    if op == "c":
        return as_interval(tree[1]), 0.0
    a, ea = evaluate(tree[1], boxes)
    if op == "neg":
        return -a, ea
    if op == "pow":
        exponent = tree[2]
        if exponent == 0.5:
            value = a.positive().sqrt()
            return value, up(math.sqrt(ea) + 8 * 2**-52 * value.magnitude() + 2**-1020)
        if exponent == 0:
            return as_interval(1), 0.0
        if exponent == 1:
            return a, ea
        b, eb = a, ea
        op = "*"
    else:
        b, eb = evaluate(tree[2], boxes)
    if op == "*":
        value = a * b
        err = (
            as_interval(a.magnitude()) * eb
            + b.magnitude() * as_interval(ea)
            + as_interval(ea) * eb
            + 8 * 2**-52 * (a.magnitude() + as_interval(ea)) * (b.magnitude() + as_interval(eb))
            + 2**-1020
        ).hi
    else:
        value = a + b if op == "+" else a - b
        err = (
            as_interval(ea)
            + eb
            + 8 * 2**-52 * (a.magnitude() + as_interval(b.magnitude()) + ea + eb)
            + 2**-1020
        ).hi
    return value, err


def allowance(row, boxes):
    # Source verifier: 1e-6 max(1, |rhs|, max |J_j*x_j|).
    # Python source check: absolute 1e-4. Bounds: 1e-6+1e-4|bound|.
    scale = max(1.0, abs(row.rhs))
    derivative = {}
    if row.root:
        # Polynomial normalization cannot bound the stored sqrt evaluator's
        # Jacobian near cancellation or a singular radicand. No norm action is
        # allowed until that accepting path has a certified derivative envelope.
        raise Refuse("stored norm Jacobian is not certified")
    for key, coefficient in row.poly.items():
        if key == (-1,):
            continue
        for position, j in enumerate(key):
            term = as_interval(float(coefficient))
            for k in key[:position] + key[position + 1 :]:
                term = term * boxes[k]
            derivative[j] = derivative.get(j, as_interval(0)) + term
    for j, d in derivative.items():
        scale = max(scale, (as_interval(d.magnitude()) * boxes[j].magnitude()).hi)
    _, error = evaluate(row.tree, boxes)
    return (as_interval(max(1e-4, up(1e-6 * scale))) + error).hi


def widened_boxes(model):
    result = []
    for v in model._variables:
        if v.shape != ():
            result.append(Interval(-INF, INF))
            continue
        lo, hi = float(v.lb), float(v.ub)
        result.append(
            Interval(
                down(lo - up(max(1e-4, 1e-6 + 1e-4 * abs(lo)))) if math.isfinite(lo) else -INF,
                up(hi + up(max(1e-4, 1e-6 + 1e-4 * abs(hi)))) if math.isfinite(hi) else INF,
            )
        )
    return result


def window(s, e, t):
    """Lower span; s is squared separation, e an upper strip width."""
    s, e = as_interval(s), as_interval(max(0.0, e))
    if t != 2:
        return (s - (e / t) * (e / t)).positive().sqrt().lo
    if s.lo <= 0:
        return 0.0
    d = s.sqrt()
    D = e / d
    values = []
    junction = as_interval(3).sqrt() / 2
    if D.lo <= junction.hi:
        values.append((2 * (s - e * e).positive().sqrt()).lo)
    if D.hi >= junction.lo and D.lo <= 1:
        clipped = Interval(max(D.lo, junction.lo), min(D.hi, 1.0))
        # monotonicity permits endpoint evaluation; interval expression covers junction uncertainty.
        values.append(
            (
                d
                * (
                    (1 - clipped * clipped).positive().sqrt() / 2
                    + as_interval(3).sqrt() * clipped / 2
                )
            ).lo
        )
    if D.hi >= 1 and D.lo <= 2:
        values.append((s - e * e / 4).positive().sqrt().lo)
    if D.hi >= 2:
        values.append(0.0)
    return max(0.0, min(values))


def composition(n, s, e, budget):
    budget.use(n - 1)
    w = [0.0] + [window(s, e, t) for t in range(1, n)]
    L = [0.0] * n
    for k in range(1, n):
        budget.use(k)
        L[k] = max(down(L[k - t] + w[t]) for t in range(1, k + 1))
    return max(0.0, L[-1])


def class_orders(margins, separations):
    """Only exact interchangeable classes; enumerate all orders or none."""
    classes = []
    for i in range(len(margins)):
        match = next(
            (
                g
                for g in classes
                if margins[i] == margins[g[0]]
                and all(
                    separations[i][k] == separations[g[0]][k]
                    for k in range(len(margins))
                    if k not in (i, g[0])
                )
            ),
            None,
        )
        if match is None:
            classes.append([i])
        else:
            match.append(i)
    count = math.factorial(len(margins))
    for g in classes:
        count //= math.factorial(len(g))
    if count > 16:
        return []
    result = []

    def visit(order, counts):
        if len(order) == len(margins):
            result.append(order)
        for ci, group in enumerate(classes):
            if counts[ci] < len(group):
                next_counts = counts.copy()
                next_counts[ci] += 1
                visit(order + [group[counts[ci]]], next_counts)

    visit([], [0] * len(classes))
    return result


class Geometry:
    def __init__(self, margins, separations, xb, yb, a, b, budget):
        self.r, self.s, self.xb, self.yb, self.a, self.b, self.budget = (
            margins,
            separations,
            xb,
            yb,
            a,
            b,
            budget,
        )
        self.orders = class_orders(margins, separations)

    def requirement(self, height, swap=False):
        r, s, budget = self.r, self.s, self.budget
        n = len(r)
        a, b = (self.b, self.a) if swap else (self.a, self.b)
        xb, yb = (self.yb, self.xb) if swap else (self.xb, self.yb)
        lower = max(down(a + 2 * max(r)), max(down(x.lo + r[i]) for i, x in enumerate(xb)))
        for rho in sorted(set(r)):
            subset = [i for i in range(n) if r[i] >= rho]
            if len(subset) > 1:
                sep = min(s[i][j] for i in subset for j in subset if i < j)
                strip = (as_interval(height) - b - 2 * as_interval(rho)).hi
                lower = max(
                    lower,
                    (
                        as_interval(a)
                        + 2 * as_interval(rho)
                        + composition(len(subset), sep, strip, budget)
                    ).lo,
                )
        for order in self.orders:
            D = [0.0] * n
            for j in range(1, n):
                for i in range(j):
                    budget.use()
                    subset = order[i : j + 1]
                    sep = min(s[k][l] for k in subset for l in subset if k < l)
                    rho = min(r[k] for k in subset)
                    strip = (
                        (as_interval(height) - b - as_interval(r[order[i]]) - r[order[j]]).hi
                        if j == i + 1
                        else (as_interval(height) - b - 2 * as_interval(rho)).hi
                    )
                    D[j] = max(D[j], down(D[i] + window(sep, strip, j - i)))
            # Accumulate the minimum only after every exact class order is complete.
            value = (as_interval(a) + r[order[0]] + D[-1] + r[order[-1]]).lo
            if order is self.orders[0]:
                sequence = value
            else:
                sequence = min(sequence, value)
        if self.orders:
            lower = max(lower, sequence)
        transitions = n * (n - 1) * (1 << (n - 2)) if n < 20 else budget.left + 1
        states = n * (1 << (n - 1)) if n < 20 else 1_000_001
        if transitions <= min(budget.left // 4, 100_000) and states <= 100_000:
            budget.use(n * (n - 1) // 2)
            q = [[0.0] * n for _ in r]
            upper = [min(yb[i].hi, (as_interval(height) - r[i]).hi) for i in range(n)]
            for i in range(n):
                for j in range(i):
                    e = max(
                        (as_interval(upper[i]) - yb[j].lo).hi, (as_interval(upper[j]) - yb[i].lo).hi
                    )
                    q[i][j] = q[j][i] = window(s[i][j], e, 1)
            lower = max(lower, pair_chains(q, [x.lo for x in xb], r, budget))
        return lower


def pair_chains(q, lower, margins, budget):
    """Complete minimum-path tables; charge their work before allocating."""
    n = len(lower)
    budget.use(n * (n - 1) * (1 << (n - 2)) + n * (1 << (n - 1)))
    table = {}
    bound = -INF
    for mask in range(1, 1 << n):
        subset = [j for j in range(n) if mask & (1 << j)]
        for j in subset:
            rest = mask ^ (1 << j)
            table[mask, j] = (
                lower[j]
                if not rest
                else min(down(table[rest, i] + q[i][j]) for i in subset if i != j)
            )
        bound = max(bound, min(down(table[mask, j] + margins[j]) for j in subset))
    return bound


def carrier_depth(tree, carrier):
    """Single carrier leaf through sums/negations; reject nonlinear paths."""

    def walk(t):
        if t[0] == "v":
            return (1, 0) if t[1] == carrier else (0, 0)
        if t[0] == "c":
            return 0, 0
        children = [t[1]] if t[0] in ("neg", "pow") else [t[1], t[2]]
        values = [walk(c) for c in children]
        count = sum(x[0] for x in values)
        if count:
            unit_product = t[0] == "*" and any(c[0] == "c" and abs(c[1]) == 1 for c in children)
            unit_power = t[0] == "pow" and t[2] == 1
            if count != 1 or not (t[0] in ("+", "-", "neg") or unit_product or unit_power):
                raise Refuse("nonlinear or repeated carrier path")
        return count, max(x[1] for x in values) + (1 if count else 0)

    count, depth = walk(tree)
    return depth if count == 1 else None


def certificate(model, block, limit=2_000_000, *, budget=None):
    """Return (carrier, lower, upper), or refuse without changing the model."""
    boxes = widened_boxes(model)
    if budget is None:
        budget = Budget(limit)
    used = block.xs + block.ys + (list(block.sides) if block.mode == "area" else [])
    if any(not math.isfinite(boxes[j].lo) or not math.isfinite(boxes[j].hi) for j in used):
        raise Refuse("finite premise box required")
    xb, yb = [boxes[i] for i in block.xs], [boxes[i] for i in block.ys]
    n = len(xb)
    if block.mode != "area":
        # Only t >= 0 needs a geometric argument. Derive a coarse finite box
        # before bounding carrier-dependent Jacobian and evaluator allowances.
        W0 = (as_interval(max(x.hi for x in xb)) - min(x.lo for x in xb)).hi
        H0 = (as_interval(max(y.hi for y in yb)) - min(y.lo for y in yb)).hi
        diag2 = (as_interval(W0) * W0 + as_interval(H0) * H0).hi
        geometric = diag2 if block.mode == "squared" else as_interval(diag2).sqrt().hi
        boxes[block.carrier] = as_interval(0)
        coarse = 0.0
        for row, _ in block.pairs.values():
            depth = carrier_depth(row.tree, block.carrier)
            if depth is None:
                raise Refuse("carrier must occur once on a unit affine path")
            alpha = up(16 * 2**-52 * (depth + 1))
            base_error = allowance(row, boxes)
            # max(absolute tolerance, f*max(C,t)) <= base + f*t.
            cap = ((as_interval(geometric) + base_error) / (1 - as_interval(1e-6) - alpha)).hi
            coarse = max(coarse, cap)
        boxes[block.carrier] = Interval(0.0, coarse) if block.sign == 1 else Interval(-coarse, 0.0)
    eps = max(allowance(row, boxes) for row, _ in block.pairs.values())
    if block.mode != "area":
        W = (as_interval(max(x.hi for x in xb)) - min(x.lo for x in xb)).hi
        H = (as_interval(max(y.hi for y in yb)) - min(y.lo for y in yb)).hi
        lo, hi = 0.0, (as_interval(W) * W + as_interval(H) * H).sqrt().hi
        oler = (
            (
                as_interval(W)
                + H
                + (
                    (as_interval(W) + H) * (as_interval(W) + H)
                    + 8 * (n - 1) * as_interval(W) * H / as_interval(3).sqrt()
                ).sqrt()
            )
            / (2 * (n - 1))
        ).hi
        hi = min(hi, oler)
        for _ in range(48):
            mid = (lo + hi) / 2
            s = (as_interval(mid) * mid).lo
            if composition(n, s, H, budget) > W or composition(n, s, W, budget) > H:
                hi = mid
            else:
                lo = mid
        cap = (
            (as_interval(hi) * hi + eps).hi
            if block.mode == "squared"
            else (as_interval(hi) + eps).hi
        )
        return (block.carrier, -INF, cap) if block.sign == 1 else (block.carrier, -cap, INF)
    eps_wall = max(allowance(row, boxes) for row in block.containment)
    for i in block.xs + block.ys:
        v = model._variables[i]
        eps_wall = max(eps_wall, up(max(1e-4, 1e-6 + 1e-4 * abs(float(v.lb)))))
    margins = [(as_interval(r) - eps_wall).lo for r in block.margins]
    sep = [[0.0] * n for _ in range(n)]
    for (i, j), (row, s) in block.pairs.items():
        sep[i][j] = sep[j][i] = max(0.0, (as_interval(s) - allowance(row, boxes)).lo)
    # a and b are exact lower enclosures; widened margins cover both walls.
    a = min(
        (as_interval(float(model._variables[j].lb)) - r).lo for j, r in zip(block.xs, block.margins)
    )
    b = min(
        (as_interval(float(model._variables[j].lb)) - r).lo for j, r in zip(block.ys, block.margins)
    )
    W, H = [boxes[j] for j in block.sides]
    W = Interval(max(W.lo, max(down(x.lo + r) for x, r in zip(xb, margins))), W.hi)
    H = Interval(max(H.lo, max(down(y.lo + r) for y, r in zip(yb, margins))), H.hi)
    if W.lo < 0 or H.lo < 0:
        raise Refuse("nonnegative side domain required")
    if W.lo > W.hi or H.lo > H.hi:
        raise Refuse("empty side domain")
    geometry = Geometry(margins, sep, xb, yb, a, b, budget)
    if block.sides[0] == block.sides[1]:
        lo, hi = max(W.lo, H.lo), min(W.hi, H.hi)
        if max(geometry.requirement(hi), geometry.requirement(hi, True)) > hi:
            raise Refuse("impossible square domain")
        for _ in range(48):
            mid = (lo + hi) / 2
            if max(geometry.requirement(mid), geometry.requirement(mid, True)) > mid:
                lo = mid
            else:
                hi = mid
        area = (as_interval(lo) * lo).lo
    else:
        # A complete cover is always retained; reserve work for each cell. A
        # partial cell evaluation falls back to its elementary area certificate.
        cells = [(H.lo, H.hi, (as_interval(W.lo) * H.lo).lo, False)]
        while len(cells) < 128 and budget.left > 1000:
            index = min(range(len(cells)), key=lambda i: cells[i][2])
            l, h, old, parent_impossible = cells.pop(index)
            m = l + (h - l) / 2
            if m in (l, h):
                cells.append((l, h, old, parent_impossible))
                break
            for low, high in ((l, m), (m, h)):
                bound = (as_interval(W.lo) * low).lo
                impossible = parent_impossible
                try:
                    required = geometry.requirement(high)
                    impossible = impossible or required > W.hi
                    left, right = W.lo, W.hi
                    for _ in range(12):
                        trial = left + (right - left) / 2
                        if geometry.requirement(trial, True) > high:
                            left = trial
                        else:
                            right = trial
                    bound = max(bound, (as_interval(max(W.lo, required, left)) * low).lo)
                except Refuse:
                    pass
                cells.append((low, high, max(old, bound), impossible))
        if all(c[3] for c in cells):
            raise Refuse("all height cells impossible")
        area = min(c[2] for c in cells)
    error = (as_interval(allowance(block.product, boxes)) + allowance(block.link, boxes)).hi
    floor = (as_interval(area) - block.offset - error).lo
    return block.carrier, floor, INF


def objective_lower(model, block, lo, hi):
    """Map a carrier certificate to a lower bound in tree minimization units.

    The tree minimizes the objective, or its negation for a maximization. The
    stored objective must be the carrier variable itself or its negation, so
    the solver prices it at every point exactly as the carrier value, or its
    negation, without roundoff. An objective that only normalizes to the
    carrier can price differently in binary64 and is refused. The area floor
    counts only for ``minimize z``. Returns None when the certificate does not
    bound the objective.
    """
    from discopt.modeling.core import UnaryOp

    objective = model._objective
    if objective is None:
        return None
    e, v = objective.expression, model._variables[block.carrier]
    if e is v:
        coefficient = 1
    elif isinstance(e, UnaryOp) and e.op == "neg" and e.operand is v:
        coefficient = -1
    else:
        return None
    direction = 1 if objective.sense.value == "minimize" else -1
    if block.mode == "area":
        return lo if coefficient == 1 and direction == 1 else None
    # f = direction * coefficient * t; a cap t <= hi bounds f below only when
    # the product is -1, and a floor t >= lo only when it is +1.
    if direction * coefficient != -block.sign:
        return None
    return -hi if block.sign == 1 else lo


def _marker(applicable, acted, seconds):
    if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
        print(
            f"[feature] name=packingfloors applicable={int(applicable)}"
            f" acted={int(acted)} seconds={seconds:.9f}"
        )


def _refused(reason):
    """A report-mode refusal, in the line form the benchmark harness keeps."""
    if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
        print(f"[packingfloors] refused: {reason}")


def _on_fresh_stack(fn, *args):
    """Return ``fn(*args)`` computed in a new thread, or raise its exception.

    CPython 3.12 keeps a thread's Python frames on a stack of 16 KiB chunks and
    frees a chunk as soon as the frame at its bottom returns. When the frames of
    a loop of short calls cross a chunk boundary, every call maps and unmaps a
    chunk. Inside a deep solve this made the certificate about ten times slower
    (one page fault per call), and whether it happened depended only on the
    caller's stack depth. A new thread starts its frames at the bottom of a
    chunk that is never freed, so the work and its time do not depend on where
    the solve calls it. The caller's context variables are copied in.
    """
    context = contextvars.copy_context()
    out = {}

    def run():
        try:
            out["value"] = context.run(fn, *args)
        except BaseException as exc:
            out["error"] = exc

    worker = threading.Thread(target=run, name="discopt-packing-floors", daemon=True)
    worker.start()
    worker.join()
    if "error" in out:
        raise out["error"]
    return out["value"]


def _certified_updates(model):
    """Recognize the blocks and certify their carrier bounds: (blocks, updates)."""
    from discopt.solvers._float_environment import standard_float_environment

    # The outward steps of one unit in the last place assume IEEE binary64
    # with gradual underflow; flush-to-zero would break the enclosures. The
    # floating-point environment is per thread, so this checks the one that
    # computes.
    if not standard_float_environment():
        raise Refuse("nonstandard floating-point environment")
    blocks = recognize(model)
    updates = []
    budget = Budget(2_000_000)
    for block in blocks:
        if budget.left <= 0:
            break
        try:
            i, lo, hi = certificate(model, block, budget=budget)
            v = model._variables[i]
            if lo <= float(v.ub) and hi >= float(v.lb) and (lo > float(v.lb) or hi < float(v.ub)):
                updates.append((block, i, lo, hi))
        except Exception as exc:
            # Optional strengthening must not prevent the original solve.
            logger.debug("Packing certificate refused: %s: %s", type(exc).__name__, exc)
            continue
    return blocks, updates


def prepare(model, report=False):
    """Tighten working bounds in place; the solve owner restores caller bounds.

    One recognition budget and one numeric budget cover this entire attempt,
    including every block and duplicate supported link. Only complete updates
    (including a certified partial-cover fallback) are installed.

    With ``report``, the bounds stay unchanged. The function instead returns the
    largest certified objective lower bound in tree minimization units, or None,
    for :func:`seed_tree` or :func:`publish_result` to publish; the relaxation
    and propagation never see it.
    """
    start = time.perf_counter()
    blocks, updates = [], []
    try:
        blocks, updates = _on_fresh_stack(_certified_updates, model)
    except Exception as exc:
        logger.debug("Packing recognition refused: %s: %s", type(exc).__name__, exc)
        updates = []
    lower = None
    if report:
        for block, i, lo, hi in updates:
            try:
                value = objective_lower(model, block, lo, hi)
            except Exception as exc:
                logger.debug("Packing objective mapping refused: %s: %s", type(exc).__name__, exc)
                continue
            if value is not None and math.isfinite(value) and (lower is None or value > lower):
                lower = value
        # A prepared floor is not yet an action: the publication routes print
        # acted=1 only once a reported bound has actually been raised.
        acted = False
        if blocks and lower is None:
            _refused(
                "objective is not the bare signed carrier"
                if updates
                else "no certificate tightens the carrier bound"
            )
    else:
        old = []
        try:
            for _, i, lo, hi in updates:
                v = model._variables[i]
                old.append((v, v.lb, v.ub))
                v.lb, v.ub = max(float(v.lb), lo), min(float(v.ub), hi)
        except Exception as exc:
            logger.debug("Packing update rolled back: %s: %s", type(exc).__name__, exc)
            for v, lo, hi in old:
                v.lb, v.ub = lo, hi
            updates = []
        acted = bool(updates)
    _marker(bool(blocks), acted, time.perf_counter() - start)
    return lower if report else model


@dataclass
class _Report:
    entry: object  # weak reference to the solve's entry box
    lower: float
    expression: object  # weak reference: a strong one would keep the model alive
    sense: object


#: Report-only floors of the owned solve that prepared them, by working model.
_REPORTS = weakref.WeakKeyDictionary()


def _held(model):
    """The floor this owned solve prepared, while the objective is unchanged."""
    from discopt.modeling.core import solve_entry_box

    report = _REPORTS.get(model)
    entry = solve_entry_box(model)
    if report is None or entry is None or report.entry() is not entry[0]:
        return None
    objective = model._objective
    if (
        objective is None
        or objective.expression is not report.expression()
        or objective.sense is not report.sense
    ):
        return None
    return report


def seed_tree(tree, model, initial_point=None, warm_start=None):
    """Publish a prepared report-only floor as a paid bound of the search tree.

    The floor enters the tree's global lower bound, so it is reported and closes
    the gap test, and it never enters a relaxation or propagation. The shared
    publication route refuses it inside a lifted or recentred solve, when a
    known start point or the tree's incumbent prices below it, and withdraws
    the bound at exit if the final incumbent crosses it. Only the solve that
    prepared the floor, with its objective unchanged, can publish it.
    """
    report = _held(model)
    if report is None:
        return None
    from discopt.solvers._publication import seed_feature_bound, start_points

    seed = seed_feature_bound(
        "packing-floors", model, tree, report.lower,
        starts=start_points(initial_point, warm_start, model),
    )
    if seed is None:
        _refused("publication refused, route=tree")
    else:
        _marker(True, True, 0.0)
    return seed


def publish_result(result, model, initial_point=None, warm_start=None):
    """Publish a prepared floor on the result of a search without a Python tree.

    The native spatial kernel runs its whole search in Rust, and the pre-tree
    fallback exit runs no search, so the floor can only improve the reported
    bound and gap of their result. The checks match the tree seed: an open
    solve route and exit record, no lifted or recentred solve, no start point
    and no reported incumbent below the floor. The bound is set only once it is
    recorded, so a crossing final incumbent withdraws it.
    """
    report = _held(model)
    if report is None or result is None:
        return result
    from discopt.solvers._gap import reported_gap
    from discopt.solvers._publication import (
        in_solve_route, is_lifted, recentred, record_feature_bound, start_points, starts_beat,
    )

    sign = -1.0 if report.sense.value == "maximize" else 1.0
    lower = report.lower
    objective = result.objective
    published = not (
        not in_solve_route()
        or is_lifted()
        or recentred(model)
        or result.status == "infeasible"
        or objective is not None and not sign * float(objective) >= lower
        or starts_beat(model, start_points(initial_point, warm_start, model), sign * lower)
    )
    current = sign * result.bound if result.bound is not None and result.bound_valid else -INF
    if published and lower <= current:
        _refused("existing bound is at least the floor")
    elif published and record_feature_bound("packing-floors", sign * lower, model):
        result._set_bound(sign * lower, valid=True, source="root_relaxation")
        if objective is not None:
            result.gap = reported_gap(objective, result.bound)
        _marker(True, True, 0.0)
    else:
        _refused("publication refused, route=result")
    return result


def before_declared_tightening(original, report=False):
    """Install on a presolve step, never around the search entry point.

    This step is after the whole-solve clock starts. All preparation, including
    refusal, is charged by that existing clock. Its frame returns before search.
    The weak entry-box reference identifies an owned solve, without retaining
    a model or its bound arrays. Reentrant calls on that working model do not
    replenish either budget; a subsequent owned solve gets a fresh attempt.
    With ``report``, the step records the floor for publication instead of
    tightening the carrier bound.
    """
    prepared = weakref.WeakKeyDictionary()

    @functools.wraps(original)
    def step(model, *args, **kwargs):
        from discopt.modeling.core import solve_entry_box

        entry = solve_entry_box(model)
        if entry is not None and prepared.get(model, lambda: None)() is not entry[0]:
            prepared[model] = weakref.ref(entry[0])
            if report:
                _REPORTS.pop(model, None)
                lower = prepare(model, report=True)
                if lower is not None and model._objective is not None:
                    _REPORTS[model] = _Report(
                        weakref.ref(entry[0]), lower,
                        weakref.ref(model._objective.expression), model._objective.sense,
                    )
            else:
                prepare(model)
        return original(model, *args, **kwargs)

    return step
