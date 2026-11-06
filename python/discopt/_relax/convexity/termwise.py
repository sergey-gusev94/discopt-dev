"""Exact small-block curvature on a recorded proof box.

The gate uses rational coefficients of the *stored* expression. It never calls
interval AD. A positive result carries its box; it is not an unrestricted flag.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import os
import time

from discopt.modeling.core import BinaryOp, Constant, Constraint, FunctionCall, UnaryOp, Variable
from .lattice import Curvature, ExprInfo, Sign

Q = Fraction
Poly = dict[tuple[int, ...], Q]
ONE: Poly = {(): Q(1)}


class Refuse(ValueError):
    """An unsupported form, domain, or exhausted proof resource."""


@dataclass
class Budget:
    deadline: float
    operations: int = 0
    visits: int = 0

    def charge(self, n: int = 1) -> None:
        self.operations += n
        if self.operations > 2_000_000 or time.perf_counter() >= self.deadline:
            raise Refuse("proof budget")

    def number(self, value: Q) -> Q:
        self.charge()
        if value.numerator.bit_length() > 4096 or value.denominator.bit_length() > 4096:
            raise Refuse("coefficient size")
        return value


def enabled() -> bool:
    return os.environ.get("DISCOPT_TERMWISE_CONVEXITY", "0").lower() in {"1", "true", "yes", "on"}


def _add(a: Poly, b: Poly, work: Budget) -> Poly:
    out = a.copy()
    for key, value in b.items():
        out[key] = work.number(out.get(key, Q(0)) + value)
    return {k: v for k, v in out.items() if v}


def _scale(a: Poly, factor: Q, work: Budget) -> Poly:
    return {k: work.number(v * factor) for k, v in a.items() if v * factor}


def _multiply(a: Poly, b: Poly, work: Budget) -> Poly:
    out: Poly = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            key = tuple(sorted(ka + kb))
            if len(key) > 2:
                raise Refuse("degree")
            out[key] = work.number(out.get(key, Q(0)) + va * vb)
    return {k: v for k, v in out.items() if v}


def _normalize(n: Poly, d: Poly, work: Budget) -> tuple[Poly, Poly]:
    if not d or any(len(k) > 1 for k in d):
        raise Refuse("nonaffine or zero denominator")
    if set(d) == {()}:
        return _scale(n, 1 / d[()], work), ONE
    pivot = d[min(k for k in d if k)]
    return _scale(n, 1 / pivot, work), _scale(d, 1 / pivot, work)


def _sum_fraction(a, b, work):
    an, ad = a
    bn, bd = b
    if ad == bd:
        return _normalize(_add(an, bn, work), ad, work)
    if ad == ONE:
        return _normalize(_add(_multiply(an, bd, work), bn, work), bd, work)
    if bd == ONE:
        return _normalize(_add(an, _multiply(bn, ad, work), work), ad, work)
    raise Refuse("different poles")


def _finite(value) -> Q:
    value = float(value)
    if not math.isfinite(value):
        raise Refuse("nonfinite input")
    return Q(value)


class Collector:
    def __init__(self, indices: dict[int, int], work: Budget):
        self.indices = indices
        self.work = work
        self.count = 0
        self.domains: list[Poly] = []

    def rational(self, expr) -> tuple[Poly, Poly]:
        self.count += 1
        self.work.charge()
        if self.count > 128:
            raise Refuse("block size")
        if isinstance(expr, Constant) and expr.value.ndim == 0:
            value = _finite(expr.value)
            return ({(): value} if value else {}), ONE
        if isinstance(expr, Variable) and expr.size == 1:
            return {(self.indices[id(expr)],): Q(1)}, ONE
        if isinstance(expr, UnaryOp) and expr.op == "neg":
            n, d = self.rational(expr.operand)
            return _scale(n, Q(-1), self.work), d
        if not isinstance(expr, BinaryOp):
            raise Refuse("operator")
        if expr.op in {"+", "-"}:
            a, b = self.rational(expr.left), self.rational(expr.right)
            if expr.op == "-":
                b = (_scale(b[0], Q(-1), self.work), b[1])
            return _sum_fraction(a, b, self.work)
        if expr.op in {"*", "/"}:
            a, b = self.rational(expr.left), self.rational(expr.right)
            if expr.op == "/":
                b = self.reciprocal(b)
            return _normalize(
                _multiply(a[0], b[0], self.work), _multiply(a[1], b[1], self.work), self.work
            )
        if expr.op == "**" and isinstance(expr.right, Constant):
            # Exact comparison: approximate powers never acquire a certificate.
            if _finite(expr.right.value) == -1:
                return self.reciprocal(self.rational(expr.left))
        raise Refuse("operator")

    def reciprocal(self, pair):
        n, d = pair
        if d != ONE or any(len(k) > 1 for k in n):
            raise Refuse("nested or nonlinear reciprocal")
        self.domains.append(n)
        return _normalize(ONE, n, self.work)


def affine_range(poly: Poly, box) -> tuple[Q | None, Q | None]:
    low = high = poly.get((), Q(0))
    for key, coefficient in poly.items():
        if not key or not coefficient:
            continue
        if len(key) != 1:
            raise Refuse("not affine")
        lo, hi = box[key[0]]
        a, b = (lo, hi) if coefficient > 0 else (hi, lo)
        low = None if low is None or a is None else low + coefficient * a
        high = None if high is None or b is None else high + coefficient * b
    return low, high


def _nonzero(poly, box) -> bool:
    low, high = affine_range(poly, box)
    return (low is not None and low > 0) or (high is not None and high < 0)


def quadratic_minimum(p2, p1, p0, lo, hi):
    values = [(p2 * lo + p1) * lo + p0]
    if hi is not None:
        values.append((p2 * hi + p1) * hi + p0)
    elif p2 < 0 or (p2 == 0 and p1 < 0):
        return None
    if p2 > 0:
        vertex = -p1 / (2 * p2)
        if vertex >= lo and (hi is None or vertex <= hi):
            values.append((p2 * vertex + p1) * vertex + p0)
    return min(values)


def _log_curvature(n: Poly, d: Poly, box, work):
    work.charge(100)
    support = {j for k in n for j in k} | {j for k in d for j in k}
    if len(support) > 2:
        raise Refuse("log support")
    if d == ONE and all(len(k) <= 1 for k in n):
        low, high = affine_range(n, box)
        if low is None or low <= 0:
            raise Refuse("log domain")
        sign = (
            Sign.POS
            if low > 1
            else Sign.NONNEG
            if low == 1
            else Sign.NEG
            if high is not None and high < 1
            else Sign.UNKNOWN
        )
        return Curvature.CONCAVE if support else Curvature.AFFINE, sign, False
    if len(support) != 2:
        raise Refuse("log support")
    denominator_support = {k[0] for k in d if k}
    if d == ONE:
        # Constant-denominator bilinear case: choose a bounded t axis first.
        roles = [
            (t, x)
            for t in sorted(support)
            for x in support - {t}
            if box[t][0] is not None and box[t][1] is not None and box[x][0] is not None
        ]
        if not roles:
            raise Refuse("bilinear box")
        t, x = roles[0]
    else:
        if len(denominator_support) != 1:
            raise Refuse("pole support")
        x = next(iter(denominator_support))
        t = next(iter(support - {x}))
    lo, hi = box[x]
    tl, tu = box[t]
    if lo is None or tl is None or tu is None or tl >= tu or lo == hi:
        raise Refuse("box")
    if any(k not in {(), (x,), (t,), tuple(sorted((t, x)))} for k in n):
        raise Refuse("not bilinear")
    dl, dh = affine_range(d, box)
    if dh is not None and dh < 0:
        n = {k: -v for k, v in n.items()}
        d = {k: -v for k, v in d.items()}
        dl = -dh
    if dl is None or dl <= 0:
        raise Refuse("pole")
    a0, a1 = n.get((), Q(0)), n.get((x,), Q(0))
    b0, b1 = n.get((t,), Q(0)), n.get(tuple(sorted((t, x))), Q(0))
    if not _nonzero({(): b0, (x,): b1}, box):
        raise Refuse("zero t derivative")
    d0, d1 = d.get((), Q(0)), d.get((x,), Q(0))
    alpha, beta = a1 * d0 - a0 * d1, b1 * d0 - b0 * d1
    for endpoint in (tl, tu):
        lower, _ = affine_range({(): a0 + b0 * endpoint, (x,): a1 + b1 * endpoint}, box)
        if lower is None or lower <= 0:
            raise Refuse("log domain")
        k = 2 * d1 * (alpha + endpoint * beta)
        p2 = k * b1 * b1
        p1 = (
            2 * alpha * beta * b1 - beta * beta * a1 + 2 * k * b0 * b1 + endpoint * beta * beta * b1
        )
        p0 = 2 * alpha * beta * b0 - beta * beta * a0 + k * b0 * b0 + endpoint * beta * beta * b0
        p2, p1, p0 = (work.number(v) for v in (p2, p1, p0))
        minimum = quadratic_minimum(p2, p1, p0, lo, hi)
        if minimum is not None:
            work.number(minimum)
        if minimum is None or minimum < 0:
            raise Refuse("wrong curvature")
    return Curvature.CONCAVE, Sign.UNKNOWN, True


def _logs(expr, work, coefficient=Q(1)):
    work.charge()
    if isinstance(expr, Constant) and expr.value.ndim == 0:
        _finite(expr.value)
        return []
    if isinstance(expr, FunctionCall) and expr.func_name == "log" and len(expr.args) == 1:
        return [(coefficient, expr.args[0])]
    if isinstance(expr, UnaryOp) and expr.op == "neg":
        return _logs(expr.operand, work, -coefficient)
    if isinstance(expr, BinaryOp):
        if expr.op in {"+", "-"}:
            return _logs(expr.left, work, coefficient) + _logs(
                expr.right, work, coefficient if expr.op == "+" else -coefficient
            )
        if expr.op == "*":
            if isinstance(expr.left, Constant) and expr.left.value.ndim == 0:
                return _logs(expr.right, work, coefficient * _finite(expr.left.value))
            if isinstance(expr.right, Constant) and expr.right.value.ndim == 0:
                return _logs(expr.left, work, coefficient * _finite(expr.right.value))
    raise Refuse("not weighted logs")


def _entropy(expr, indices, work, box):
    factors = []
    coefficient = Q(1)
    stack = [expr]
    while stack:
        node = stack.pop()
        work.charge()
        if isinstance(node, BinaryOp) and node.op == "*":
            stack.extend((node.left, node.right))
        elif isinstance(node, UnaryOp) and node.op == "neg":
            coefficient = -coefficient
            stack.append(node.operand)
        elif isinstance(node, Constant) and node.value.ndim == 0:
            coefficient *= _finite(node.value)
        else:
            factors.append(node)
        if len(stack) + len(factors) > 128:
            raise Refuse("entropy block size")
    if len(factors) != 2 or not coefficient:
        raise Refuse("entropy product")
    for outer, inner in (factors, factors[::-1]):
        try:
            collector = Collector(indices, work)
            p, pd = collector.rational(outer)
            if pd != ONE or any(len(k) > 1 for k in p):
                continue
            low, _ = affine_range(p, box)
            if low is None or low <= 0:
                continue
            logs = _logs(inner, work)
            if not logs:
                continue
            signs = set()
            for weight, argument in logs:
                n, d = collector.rational(argument)
                dl, dh = affine_range(d, box)
                if dh is not None and dh < 0:
                    n, d = {k: -v for k, v in n.items()}, {k: -v for k, v in d.items()}
                    dl = -dh
                if dl is None or dl <= 0:
                    raise Refuse("entropy denominator")
                pivot = next(iter(p))
                factor = n.get(pivot, Q(0)) / p[pivot]
                if factor <= 0 or n != {k: v * factor for k, v in p.items()}:
                    raise Refuse("not proportional")
                if coefficient * weight:
                    signs.add(1 if coefficient * weight > 0 else -1)
            if len(signs) != 1 or any(not _nonzero(d, box) for d in collector.domains):
                continue
            if (
                len(
                    {j for k in p for j in k}
                    | {j for _, arg in logs for j in _support(arg, indices, work)}
                )
                > 3
            ):
                continue
            return Curvature.CONVEX if signs.pop() > 0 else Curvature.CONCAVE
        except Refuse:
            if time.perf_counter() >= work.deadline or work.operations > 2_000_000:
                raise
    raise Refuse("no entropy identity")


def _support(expr, indices, work):
    result = set()
    stack = [expr]
    count = 0
    while stack:
        node = stack.pop()
        work.charge()
        count += 1
        if count > 128:
            raise Refuse("block size")
        if isinstance(node, Variable):
            result.add(indices[id(node)])
        else:
            stack.extend(_children(node))
    return result


def _children(expr):
    if isinstance(expr, BinaryOp):
        return (expr.left, expr.right)
    if isinstance(expr, UnaryOp):
        return (expr.operand,)
    if isinstance(expr, FunctionCall):
        return tuple(expr.args)
    return ()


def _affine_row(expr, indices, work):
    result: Poly = {}
    stack = [(expr, Q(1))]
    while stack:
        node, coefficient = stack.pop()
        work.charge()
        if isinstance(node, Constant) and node.value.ndim == 0:
            result[()] = work.number(result.get((), Q(0)) + coefficient * _finite(node.value))
        elif isinstance(node, Variable) and node.size == 1:
            key = (indices[id(node)],)
            result[key] = work.number(result.get(key, Q(0)) + coefficient)
        elif isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((node.operand, -coefficient))
        elif isinstance(node, BinaryOp) and node.op in {"+", "-"}:
            stack.extend(
                (
                    (node.left, coefficient),
                    (node.right, coefficient if node.op == "+" else -coefficient),
                )
            )
        elif isinstance(node, BinaryOp) and node.op == "*" and isinstance(node.left, Constant):
            stack.append((node.right, coefficient * _finite(node.left.value)))
        elif isinstance(node, BinaryOp) and node.op == "*" and isinstance(node.right, Constant):
            stack.append((node.left, coefficient * _finite(node.right.value)))
        else:
            raise Refuse("nonaffine row")
    return {k: v for k, v in result.items() if v}


@dataclass
class Proof:
    expression: object
    curvature: Curvature
    box: dict[int, tuple[Q | None, Q | None]]

    key: tuple = field(init=False)

    def __post_init__(self):
        self.key = _key(self.expression)

    def contains(self, point) -> bool:
        for j, (lo, hi) in self.box.items():
            value = float(point[j])
            if not math.isfinite(value):
                return False
            exact = Q(value)
            if (lo is not None and exact < lo) or (hi is not None and exact > hi):
                return False
        return True


@dataclass
class State:
    indices: dict[int, int]
    box: dict[int, tuple[Q | None, Q | None]]
    proofs: dict[int, Proof] = field(default_factory=dict)
    seeds: dict[int, ExprInfo] = field(default_factory=dict)
    acted: bool = False


def prepare(model, deadline=None) -> State | None:
    """Build a private proof context; never modify source bounds or rows."""
    start = time.perf_counter()
    work = Budget(min(start + 5.0, deadline if deadline is not None else math.inf))
    model._termwise_proofs = None
    # The current consumer scope is continuous scalar models.
    if any(
        v.shape != () or v.size != 1 or str(v.var_type.value) != "continuous"
        for v in model._variables
    ) or any(not isinstance(row, Constraint) for row in model._constraints):
        return None
    indices = {id(v): j for j, v in enumerate(model._variables)}
    box = {
        j: (
            None if not math.isfinite(float(v.lb)) else Q(float(v.lb)),
            None if not math.isfinite(float(v.ub)) else Q(float(v.ub)),
        )
        for j, v in enumerate(model._variables)
    }
    state = State(indices, box)
    model._termwise_proofs = state
    applicable = False
    try:
        for row in model._constraints:
            try:
                affine = _affine_row(row.body, indices, work)
            except Refuse:
                if work.operations > 2_000_000 or time.perf_counter() >= work.deadline:
                    raise
                continue
            keys = [k for k in affine if k]
            if len(keys) != 1:
                continue
            key = keys[0]
            j, coefficient = key[0], affine[key]
            constant = affine.get((), Q(0)) - _finite(row.rhs)
            # Only subtraction of a stored singleton is given a numerical row
            # allowance here. General scaled rows use exact model implication.
            # Neither path tightens the actual variable or accepts a point.
            allowance = Q(0)
            if abs(coefficient) == 1:
                allowance = Q(float(1e-4))
            directions = (
                (1,)
                if row.sense == "<="
                else (-1,)
                if row.sense == ">="
                else (1, -1)
                if row.sense == "=="
                else ()
            )
            for sign in directions:
                slope = coefficient * sign
                cut = (allowance - constant * sign) / slope
                # Conservative bound for binary64 multiply/add on a scalar row.
                margin = (1 + abs(cut) + abs(constant / coefficient)) * Q(1, 2**45)
                lo, hi = box[j]
                if slope > 0:
                    hi = cut + margin if hi is None else min(hi, cut + margin)
                else:
                    lo = cut - margin if lo is None else max(lo, cut - margin)
                box[j] = lo, hi
        roots = [model._objective.expression] if model._objective is not None else []
        roots.extend(row.body for row in model._constraints)
        seen = set()
        stack = list(roots)
        affine_logs = {}
        affine_proofs = {}
        while stack:
            expr = stack.pop()
            if id(expr) in seen:
                continue
            seen.add(id(expr))
            work.visits += 1
            work.charge()
            if work.visits > 250_000:
                raise Refuse("expression visits")
            try:
                if (
                    isinstance(expr, FunctionCall)
                    and expr.func_name == "log"
                    and len(expr.args) == 1
                ):
                    collector = Collector(indices, work)
                    n, d = collector.rational(expr.args[0])
                    if any(not _nonzero(q, box) for q in collector.domains):
                        raise Refuse("operand domain")
                    curvature, sign, novel = _log_curvature(n, d, box, work)
                    if novel:
                        support = {j for k in n for j in k} | {j for k in d for j in k}
                        state.proofs[id(expr)] = Proof(
                            expr, curvature, {j: box[j] for j in support}
                        )
                        state.seeds[id(expr)] = ExprInfo(curvature, sign)
                        applicable = True
                    else:
                        affine_logs[id(expr)] = ExprInfo(curvature, sign)
                        support = {j for k in n for j in k}
                        affine_proofs[id(expr)] = Proof(
                            expr, curvature, {j: box[j] for j in support}
                        )
                elif isinstance(expr, BinaryOp) and expr.op == "*":
                    curvature = _entropy(expr, indices, work, box)
                    support = _support(expr, indices, work)
                    state.proofs[id(expr)] = Proof(expr, curvature, {j: box[j] for j in support})
                    state.seeds[id(expr)] = ExprInfo(curvature, Sign.UNKNOWN)
                    applicable = True
            except Refuse:
                if work.operations > 2_000_000 or time.perf_counter() >= work.deadline:
                    raise
            stack.extend(_children(expr))
        if applicable:
            state.seeds.update(affine_logs)
            state.proofs.update(affine_proofs)
        state.acted = applicable
    except Refuse:
        # Atomic publication: no partially covered context reaches classification.
        state.proofs.clear()
        state.seeds.clear()
        state.acted = False
    if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
        print(
            f"[feature] name=termwiseconvexity applicable={int(applicable)} acted={int(state.acted)} seconds={time.perf_counter() - start:.6f}",
            flush=True,
        )
    return state


# Verified value/first-derivative producer. Endpoints are directed rational
# fixed-point values. It deliberately shares no numerical code with interval AD.
_GRID = 1 << 128


def _down(value):
    return Q((value.numerator * _GRID) // value.denominator, _GRID)


def _up(value):
    return -_down(-value)


@dataclass(frozen=True)
class Enclosure:
    lo: Q
    hi: Q

    @staticmethod
    def point(value):
        return Enclosure(_down(value), _up(value))

    def __add__(self, other):
        return Enclosure(_down(self.lo + other.lo), _up(self.hi + other.hi))

    def __neg__(self):
        return Enclosure(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + -other

    def __mul__(self, other):
        products = [a * b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Enclosure(_down(min(products)), _up(max(products)))

    def reciprocal(self):
        if self.lo <= 0 <= self.hi:
            raise Refuse("enclosed pole")
        return Enclosure(_down(1 / self.hi), _up(1 / self.lo))


def _log_point(value, work):
    if value <= 0:
        raise Refuse("log point domain")
    k = value.numerator.bit_length() - value.denominator.bit_length()
    unit = Q(2**k) if k >= 0 else Q(1, 2**-k)
    u = value / unit
    if u < 1:
        k -= 1
        u *= 2
    elif u >= 2:
        k += 1
        u /= 2

    def series(z):
        zz = Enclosure.point(z)
        square = zz * zz
        power = zz
        total = Enclosure.point(Q(0))
        for j in range(32):
            work.charge()
            total = total + power * Enclosure.point(Q(2, 2 * j + 1))
            power = power * square
        # Use the actual rational z, so underflow of a rounded lower endpoint
        # never erases the strictly positive tail.
        tail = work.number(2 * power.hi / (65 * (1 - square.hi)))
        return Enclosure(total.lo, _up(total.hi + tail))

    reduced = series((u - 1) / (u + 1))
    logtwo = series(Q(1, 3))
    return reduced + logtwo * Enclosure.point(Q(k))


def _log_enclosure(value, work):
    lower = _log_point(value.lo, work)
    upper = _log_point(value.hi, work)
    return Enclosure(lower.lo, upper.hi)


def _key(expr, remaining=128):
    if remaining <= 0:
        raise Refuse("expression depth")
    if isinstance(expr, Constant) and expr.value.ndim == 0:
        return ("constant", _finite(expr.value))
    if isinstance(expr, Variable):
        return ("variable", id(expr))
    if isinstance(expr, BinaryOp):
        return (expr.op, _key(expr.left, remaining - 1), _key(expr.right, remaining - 1))
    if isinstance(expr, UnaryOp):
        return (expr.op, _key(expr.operand, remaining - 1))
    if isinstance(expr, FunctionCall):
        return (expr.func_name, *(_key(a, remaining - 1) for a in expr.args))
    raise Refuse("mutable or unsupported expression")


def _value_gradient(expr, indices, point, work):
    work.charge()
    zero = Enclosure.point(Q(0))
    if isinstance(expr, Constant) and expr.value.ndim == 0:
        return Enclosure.point(_finite(expr.value)), {}
    if isinstance(expr, Variable):
        j = indices[id(expr)]
        return (
            point[j] if isinstance(point[j], Enclosure) else Enclosure.point(Q(float(point[j])))
        ), {j: Enclosure.point(Q(1))}
    if isinstance(expr, UnaryOp) and expr.op == "neg":
        value, grad = _value_gradient(expr.operand, indices, point, work)
        return -value, {j: -v for j, v in grad.items()}
    if isinstance(expr, FunctionCall) and expr.func_name == "log" and len(expr.args) == 1:
        value, grad = _value_gradient(expr.args[0], indices, point, work)
        reciprocal = value.reciprocal()
        return _log_enclosure(value, work), {j: g * reciprocal for j, g in grad.items()}
    if not isinstance(expr, BinaryOp):
        raise Refuse("value operator")
    if expr.op == "**" and isinstance(expr.right, Constant) and _finite(expr.right.value) == -1:
        value, grad = _value_gradient(expr.left, indices, point, work)
        inverse = value.reciprocal()
        return inverse, {j: -(g * inverse * inverse) for j, g in grad.items()}
    av, ag = _value_gradient(expr.left, indices, point, work)
    bv, bg = _value_gradient(expr.right, indices, point, work)
    if expr.op == "/":
        inverse = bv.reciprocal()
        bg = {j: -(g * inverse * inverse) for j, g in bg.items()}
        bv = inverse
        operation = "*"
    else:
        operation = expr.op
    keys = set(ag) | set(bg)
    if operation == "+":
        return av + bv, {j: ag.get(j, zero) + bg.get(j, zero) for j in keys}
    if operation == "-":
        return av - bv, {j: ag.get(j, zero) - bg.get(j, zero) for j in keys}
    if operation == "*":
        return av * bv, {j: ag.get(j, zero) * bv + bg.get(j, zero) * av for j in keys}
    raise Refuse("value operator")


def _float_down(value):
    number = float(value)
    if not math.isfinite(number):
        raise Refuse("row coefficient")
    if Q(number) > value:
        number = math.nextafter(number, -math.inf)
    return number


def _float_up(value):
    return -_float_down(-value)


def verified_support(proof: Proof, state: State, point):
    """Return original-orientation (slopes, intercept), or refuse the plane.

    Concave proofs return an upper row. A final LP consumer must preserve the
    returned binary64 coefficients and intercept, rather than recomputing f-a*x.
    """
    try:
        if _key(proof.expression) != proof.key or not proof.contains(point):
            return None
        work = Budget(time.perf_counter() + 0.2)
        value, gradient = _value_gradient(proof.expression, state.indices, point, work)
        orientation = 1 if proof.curvature == Curvature.CONVEX else -1
        if orientation < 0:
            value = -value
            gradient = {j: -g for j, g in gradient.items()}
        slopes = {}
        constant = value.lo
        for j, derivative in gradient.items():
            lo, hi = proof.box[j]
            anchor = Q(float(point[j]))
            if hi is None:
                slope = _float_down(derivative.lo)
            elif lo is None:
                slope = _float_up(derivative.hi)
            else:
                slope = float((derivative.lo + derivative.hi) / 2)
            exact_slope = Q(slope)
            dl, dh = derivative.lo - exact_slope, derivative.hi - exact_slope
            if (lo is None and dh > 0) or (hi is None and dl < 0):
                return None
            correction = Q(0)
            for endpoint in (lo, hi):
                if endpoint is not None:
                    correction = min(correction, dl * (endpoint - anchor), dh * (endpoint - anchor))
            constant = work.number(constant - exact_slope * anchor + correction)
            slopes[j] = orientation * slope
        intercept = orientation * _float_down(constant)
        return slopes, intercept
    except (Refuse, OverflowError):
        return None


def valid_context(model, point) -> bool:
    state = getattr(model, "_termwise_proofs", None)
    if state is None or not state.acted:
        return True
    if state.indices != {id(v): j for j, v in enumerate(model._variables)}:
        return False
    try:
        return all(_key(p.expression) == p.key and p.contains(point) for p in state.proofs.values())
    except Refuse:
        return False


def certificate_for(expr, model, lower=None, upper=None):
    """A proof for an existing expression consumer, on its actual sub-box."""
    state = getattr(model, "_termwise_proofs", None)
    if (
        state is None
        or not state.acted
        or state.indices != {id(v): j for j, v in enumerate(model._variables)}
    ):
        return None
    work = Budget(time.perf_counter() + 0.05)
    box = state.box.copy()
    try:
        if lower is not None:
            for j, (lo, hi) in box.items():
                a, b = float(lower[j]), float(upper[j])
                if math.isfinite(a):
                    lo = Q(a) if lo is None else max(lo, Q(a))
                if math.isfinite(b):
                    hi = Q(b) if hi is None else min(hi, Q(b))
                if lo is not None and hi is not None and lo > hi:
                    return None
                box[j] = lo, hi
        if isinstance(expr, FunctionCall) and expr.func_name == "log":
            collector = Collector(state.indices, work)
            n, d = collector.rational(expr.args[0])
            curvature, _, novel = _log_curvature(n, d, box, work)
            if not novel or any(not _nonzero(q, box) for q in collector.domains):
                return None
        else:
            curvature = _entropy(expr, state.indices, work, box)
        support = _support(expr, state.indices, work)
        return Proof(expr, curvature, {j: box[j] for j in support})
    except (Refuse, OverflowError):
        return None


def box_value(proof, state):
    """An independently enclosed range for a new finite-box auxiliary."""
    try:
        inputs = {}
        for j, (lo, hi) in proof.box.items():
            if lo is None or hi is None:
                return None
            inputs[j] = Enclosure(lo, hi)
        value, _ = _value_gradient(
            proof.expression, state.indices, inputs, Budget(time.perf_counter() + 0.2)
        )
        return _float_down(value.lo), _float_up(value.hi)
    except (Refuse, OverflowError):
        return None


def support_function(proof, state):
    def support(point):
        # A projection supplies an anchor; it never changes the LP point or
        # declares it feasible. The support remains valid on the recorded box.
        anchor = list(point)
        if any(not math.isfinite(float(anchor[j])) for j in proof.box):
            return None
        for j, (lo, hi) in proof.box.items():
            if lo is not None and Q(float(anchor[j])) < lo:
                anchor[j] = _float_up(lo)
            if hi is not None and Q(float(anchor[j])) > hi:
                anchor[j] = _float_down(hi)
        return verified_support(proof, state, anchor)

    return support
