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


class Exhausted(Refuse):
    """The proof budget ran out."""


@dataclass
class Budget:
    deadline: float
    operations: int = 0
    visits: int = 0

    def charge(self, n: int = 1) -> None:
        self.operations += n
        if self.operations > 2_000_000 or time.perf_counter() >= self.deadline:
            raise Exhausted("proof budget")

    def visit(self):
        self.visits += 1
        self.charge()
        if self.visits > 250_000:
            raise Exhausted("context visits")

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
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise Refuse("nonscalar or unrepresentable input") from None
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
    model: object = None
    variables: tuple = ()
    source_bounds: dict = field(default_factory=dict)
    context_rows: dict = field(default_factory=dict)
    constraint_count: int = 0


def _context_valid(state, columns=None, work=None):
    work = work or Budget(time.perf_counter() + 0.2)
    work.charge()
    model = state.model
    if model is None or len(model._variables) != len(state.variables):
        return False
    if len(model._constraints) != state.constraint_count:
        return False
    columns = range(len(state.variables)) if columns is None else columns
    for j in columns:
        work.visit()
        variable = model._variables[j]
        if variable is not state.variables[j]:
            return False
        lo, hi = state.source_bounds[j]
        if not (float(variable.lb) >= lo and float(variable.ub) <= hi):
            return False
        for position, row, key, sense, rhs in state.context_rows.get(j, ()):
            work.visit()
            if (
                model._constraints[position] is not row
                or row.sense != sense
                or float(row.rhs) != rhs
                or _key(row.body, work) != key
            ):
                return False
    return True


def prepare(model, deadline=None) -> State | None:
    """Build a bounded private context from bounds current at classification."""
    start = time.perf_counter()
    work = Budget(min(start + 5.0, deadline if deadline is not None else math.inf))
    state = None
    try:
        work.charge()  # An expired caller must not even inspect the row list.
        model._termwise_proofs = None
        state = _prepare(model, work)
    except Refuse:
        model._termwise_proofs = None
    if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
        # acted reports published classifier seeds; it does not count LP rows.
        acted = state is not None and state.acted
        print(f"[feature] name=termwiseconvexity applicable={int(acted)} acted={int(acted)} seconds={time.perf_counter()-start:.6f}", flush=True)
    return state


def _prepare(model, work):
    for v in model._variables:
        work.visit()
        if v.shape != () or v.size != 1 or str(v.var_type.value) != "continuous":
            return None
    roots = [model._objective.expression] if model._objective is not None else []
    for row in model._constraints:
        work.visit()
        if not isinstance(row, Constraint):
            return None
        roots.append(row.body)
    # One cheap DAG scan avoids attempting rational/entropy collection at every
    # product in models with no log. Only ancestors of logs can be candidates.
    haslog, candidates = {}, []
    work.charge(len(roots))
    stack = [(root, False) for root in roots]
    while stack:
        node, done = stack.pop()
        work.charge()
        if id(node) in haslog:
            continue
        if not done:
            work.visit()
        children = _children(node)
        if not done and children:
            stack.append((node, True))
            stack.extend((child, False) for child in children)
            continue
        found = (isinstance(node, FunctionCall) and node.func_name == "log") or any(haslog[id(c)] for c in children)
        haslog[id(node)] = found
        if found:
            candidates.append(node)
    if not candidates:
        return None
    indices = {}
    from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL

    def accepted_bound(value, direction):
        work.charge()
        if not math.isfinite(float(value)):
            return None
        value = Q(float(value))
        allowance = Q(ABS_TOL) + Q(BOUND_REL_TOL) * abs(value)
        margin = (1 + abs(value) + allowance) * Q(1, 2**45)
        widened = value + direction * (allowance + margin)
        try:
            return Q(_float_down(widened) if direction < 0 else _float_up(widened))
        except (Refuse, OverflowError):
            return None

    box, source_bounds = {}, {}
    for j, v in enumerate(model._variables):
        work.visit()
        indices[id(v)] = j
        source_bounds[j] = float(v.lb), float(v.ub)
        box[j] = accepted_bound(v.lb, -1), accepted_bound(v.ub, 1)
    work.charge(len(model._variables))
    state = State(
        indices,
        box,
        model=model,
        variables=tuple(model._variables),
        source_bounds=source_bounds,
        constraint_count=len(model._constraints),
    )
    model._termwise_proofs = state
    applicable = False
    try:
        for position, row in enumerate(model._constraints):
            work.visit()
            # Only a literal singleton subtraction has an audited evaluation
            # and tolerance envelope here. Flattened scaled/cancelling rows
            # must not silently supply exact premises for a numerical row.
            if _finite(row.rhs) != 0:
                continue
            node = row.body
            if not (
                isinstance(node, BinaryOp)
                and node.op in {"+", "-"}
                and (
                    (isinstance(node.left, Variable) and isinstance(node.right, Constant))
                    or (isinstance(node.left, Constant) and isinstance(node.right, Variable))
                )
            ):
                continue
            try:
                affine = _affine_row(node, indices, work)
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
            if abs(coefficient) != 1:
                continue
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
                cut = -constant / coefficient
                # Every native scaled row check is capped by distance*|a|
                # plus a cancellation floor. For this literal row |a|=1;
                # solve the possible 1e-9*|x| term outward, and cover rounding.
                noise = Q(1e-9) + Q(1, 2**45)
                allowance = (Q(1e-4) + Q(1e-12) + noise * (1 + abs(cut) + abs(constant))) / (
                    1 - noise
                )
                lo, hi = box[j]
                if slope > 0:
                    widened = Q(_float_up(cut + allowance))
                    hi = widened if hi is None else min(hi, widened)
                else:
                    widened = Q(_float_down(cut - allowance))
                    lo = widened if lo is None else max(lo, widened)
                if box[j] != (lo, hi):
                    state.context_rows.setdefault(j, []).append(
                        (position, row, _key(row.body, work), row.sense, float(row.rhs))
                    )
                box[j] = lo, hi
        stack = list(reversed(candidates))
        affine_logs = {}
        affine_proofs = {}
        while stack:
            expr = stack.pop()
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
                    support = _support(expr, indices, work)
                    if len(support) > 3:
                        raise Refuse("retained block support")
                    if novel:
                        state.proofs[id(expr)] = Proof(
                            expr, curvature, {j: box[j] for j in support}
                        )
                        state.seeds[id(expr)] = ExprInfo(curvature, sign)
                        applicable = True
                    else:
                        affine_logs[id(expr)] = ExprInfo(curvature, sign)
                        affine_proofs[id(expr)] = Proof(
                            expr, curvature, {j: box[j] for j in support}
                        )
                elif isinstance(expr, BinaryOp) and expr.op == "*":
                    # Candidates are in child-first order. Native composition
                    # already scales a proved child; collecting its log argument
                    # again as a possible entropy wrapper adds no information.
                    if ((isinstance(expr.left, Constant) and id(expr.right) in state.proofs)
                            or (isinstance(expr.right, Constant) and id(expr.left) in state.proofs)):
                        continue
                    curvature = _entropy(expr, indices, work, box)
                    support = _support(expr, indices, work)
                    state.proofs[id(expr)] = Proof(expr, curvature, {j: box[j] for j in support})
                    state.seeds[id(expr)] = ExprInfo(curvature, Sign.UNKNOWN)
                    applicable = True
            except Refuse:
                if work.operations > 2_000_000 or time.perf_counter() >= work.deadline:
                    raise
        if applicable:
            state.seeds.update(affine_logs)
            state.proofs.update(affine_proofs)
        state.acted = applicable
    except Refuse:
        # Atomic publication: no partially covered context reaches classification.
        state.proofs.clear()
        state.seeds.clear()
        state.acted = False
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


_LOG_TWO = None


def _log_point(value, work):
    global _LOG_TWO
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
    if _LOG_TWO is None:
        _LOG_TWO = series(Q(1, 3))
    return reduced + _LOG_TWO * Enclosure.point(Q(k))


def _log_enclosure(value, work):
    lower = _log_point(value.lo, work)
    upper = _log_point(value.hi, work)
    return Enclosure(lower.lo, upper.hi)


#: Bits of the integer fixed point of the coarse logarithm below.
_COARSE_BITS = 64
_COARSE_LOG_TWO = None


def _coarse_series(numerator, denominator, up):
    """Directed fixed-point bound on ``2 atanh(z)``, ``z = numerator / denominator``
    in ``[0, 1/3]``: every step rounds down, or up when ``up``, and the upper bound
    adds the tail, at most ``2 z^(2J+1) / ((2J+1)(1 - z^2)) <= (9/4) z^(2J+1) / (2J+1)``."""
    scale = 1 << _COARSE_BITS

    def divide(a, b):
        return -(-a // b) if up else a // b

    z = divide(numerator * scale, denominator)
    square = divide(z * z, scale)
    power, total = z, 0
    for j in range(22):
        total += divide(2 * power, 2 * j + 1)
        power = divide(power * square, scale)
    if up:
        total += divide(9 * power, 4 * 45)
    return total


def _coarse_log(value, work):
    """Enclosure of ``log(value)`` to about 2**-58, in integer fixed point.

    It gives the error analysis the magnitudes it needs at a small fraction of
    the cost of ``_log_point``; nothing else depends on its precision.
    """
    global _COARSE_LOG_TWO
    work.charge()
    if value <= 0:
        raise Refuse("log point domain")
    if _COARSE_LOG_TWO is None:
        _COARSE_LOG_TWO = (_coarse_series(1, 3, False), _coarse_series(1, 3, True))
    n, d = value.numerator, value.denominator
    k = n.bit_length() - d.bit_length()
    if k >= 0:
        d <<= k
    else:
        n <<= -k
    if n < d:
        k -= 1
        n <<= 1
    elif n >= 2 * d:
        k += 1
        d <<= 1
    # value = 2**k * n / d with 1 <= n / d < 2, and log(n / d) = 2 atanh((n - d) / (n + d)).
    low, high = _COARSE_LOG_TWO if k >= 0 else _COARSE_LOG_TWO[::-1]
    scale = 1 << _COARSE_BITS
    return Enclosure(
        Q(_coarse_series(n - d, n + d, False) + k * low, scale),
        Q(_coarse_series(n - d, n + d, True) + k * high, scale),
    )


def _key(expr, work=None):
    count = 0

    def visit(node):
        nonlocal count
        count += 1
        if work is not None:
            work.charge()
        if count > 128:
            raise Refuse("expression snapshot size")
        if isinstance(node, Constant) and node.value.ndim == 0:
            return ("constant", _finite(node.value))
        if isinstance(node, Variable):
            return ("variable", id(node))
        if isinstance(node, BinaryOp):
            return (node.op, visit(node.left), visit(node.right))
        if isinstance(node, UnaryOp):
            return (node.op, visit(node.operand))
        if isinstance(node, FunctionCall):
            return (node.func_name, *(visit(a) for a in node.args))
        raise Refuse("mutable or unsupported expression")

    return visit(expr)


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
        work = Budget(time.perf_counter() + 0.2)
        if (
            not _context_valid(state, proof.box, work)
            or _key(proof.expression, work) != proof.key
            or not proof.contains(point)
        ):
            return None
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


def valid_context(model, point, work=None) -> bool:
    work = work or Budget(time.perf_counter() + 0.2)
    state = getattr(model, "_termwise_proofs", None)
    if state is None or not state.acted:
        return True
    try:
        if not _context_valid(state, work=work):
            return False
        for proof in state.proofs.values():
            work.visit()
            if _key(proof.expression, work) != proof.key or not proof.contains(point):
                return False
        return True
    except Refuse:
        return False


def certificate_for(expr, model, lower=None, upper=None):
    """A proof for an existing expression consumer, on its actual sub-box."""
    state = getattr(model, "_termwise_proofs", None)
    if (
        state is None
        or not state.acted
    ):
        return None
    work = Budget(time.perf_counter() + 0.05)
    box = state.box
    try:
        # Node/FBBT bounds can themselves rely on premise rows. Keep the
        # complete tolerance-expanded source context for every new plane.
        if isinstance(expr, FunctionCall) and expr.func_name == "log":
            collector = Collector(state.indices, work)
            n, d = collector.rational(expr.args[0])
            curvature, _, novel = _log_curvature(n, d, box, work)
            if not novel or any(not _nonzero(q, box) for q in collector.domains):
                return None
        else:
            curvature = _entropy(expr, state.indices, work, box)
        support = _support(expr, state.indices, work)
        if not _context_valid(state, support, work):
            return None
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


def _affine_envelope(expr, indices, work):
    """Exact affine row and absolute leaf magnitudes before cancellation."""
    def scalar(value):
        result = _finite(value)
        if result and not Q(1, 2**100) <= abs(result) <= 2**100:
            raise Refuse("unsupported intermediate constant")
        return result

    row, magnitude = {}, {}
    stack = [(expr, Q(1))]
    count = 0
    while stack:
        node, weight = stack.pop()
        work.charge()
        count += 1
        if weight and not Q(1, 2**100) <= abs(weight) <= 2**100:
            raise Refuse("unsupported intermediate scaling")
        if isinstance(node, Constant):
            scalar(node.value)
        if isinstance(node, Variable):
            key = (indices[id(node)],)
            value = weight
        elif isinstance(node, Constant) and node.value.ndim == 0:
            key = ()
            value = weight * _finite(node.value)
        elif isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((node.operand, -weight))
            continue
        elif isinstance(node, BinaryOp) and node.op in {"+", "-"}:
            stack.extend(((node.left, weight), (node.right, weight if node.op == "+" else -weight)))
            continue
        elif isinstance(node, BinaryOp) and node.op == "*":
            if isinstance(node.left, Constant):
                stack.append((node.right, work.number(weight * scalar(node.left.value))))
            elif isinstance(node.right, Constant):
                stack.append((node.left, work.number(weight * scalar(node.right.value))))
            else:
                raise Refuse("nonaffine premise")
            continue
        else:
            raise Refuse("nonaffine premise")
        row[key] = work.number(row.get(key, Q(0)) + value)
        magnitude[key] = work.number(magnitude.get(key, Q(0)) + abs(value))
    if count > 250_000 or any(v > Q(10) ** 100 for v in magnitude.values()):
        raise Refuse("premise evaluation envelope")
    return row, magnitude, count


def _objective_support(model, state, point, work):
    sign = -1 if model._objective.sense.value == "maximize" else 1
    stack = [(model._objective.expression, Q(sign))]
    slopes, intercept = {}, Q(0)
    while stack:
        expr, weight = stack.pop()
        work.charge()
        proof = state.proofs.get(id(expr))
        if proof is not None and weight:
            if (weight > 0) != (proof.curvature == Curvature.CONVEX):
                raise Refuse("objective proof direction")
            plane = verified_support(proof, state, point)
            if plane is None:
                raise Refuse("objective support")
            row, constant = plane
            intercept = work.number(intercept + weight * Q(constant))
            for j, value in row.items():
                slopes[j] = work.number(slopes.get(j, Q(0)) + weight * Q(value))
        elif isinstance(expr, BinaryOp) and expr.op in {"+", "-"}:
            stack.extend(((expr.left, weight), (expr.right, weight if expr.op == "+" else -weight)))
        elif isinstance(expr, UnaryOp) and expr.op == "neg":
            stack.append((expr.operand, -weight))
        elif isinstance(expr, BinaryOp) and expr.op == "*" and isinstance(expr.left, Constant):
            stack.append((expr.right, work.number(weight * _finite(expr.left.value))))
        elif isinstance(expr, BinaryOp) and expr.op == "*" and isinstance(expr.right, Constant):
            stack.append((expr.left, work.number(weight * _finite(expr.right.value))))
        else:
            affine = _affine_row(expr, state.indices, work)
            intercept = work.number(intercept + weight * affine.get((), Q(0)))
            for key, value in affine.items():
                if key:
                    j = key[0]
                    slopes[j] = work.number(slopes.get(j, Q(0)) + weight * value)
    return slopes, intercept


def _accepted_linear_rows(model, state, work):
    """Outer rows for native accepted residuals, with evaluation error included."""
    from discopt.validation.feasibility import (
        ABS_TOL,
        CANCELLATION_RTOL,
        FEASIBLE_DISTANCE_TOL,
        SMALL_ROW_ABS_FLOOR,
    )

    rows = []
    for source in model._constraints:
        if abs(_finite(source.rhs)) >= Q(10) ** 19:
            raise Refuse("native row-bound sentinel")
        poly, magnitude, count = _affine_envelope(source.body, state.indices, work)
        # Binary64 roundoff in any evaluation of this affine syntax is bounded
        # by gamma times its absolute leaf sum. The larger unit also covers
        # the comparisons and finite Jacobian evaluations in native verifiers.
        unit = Q(1, 2**50)
        gamma = (count + 4) * unit / (1 - (count + 4) * unit)
        norm = max((abs(v) for k, v in poly.items() if k), default=Q(0))
        norm += gamma * max((v for k, v in magnitude.items() if k), default=Q(0))
        allowance = Q(FEASIBLE_DISTANCE_TOL) * norm + Q(SMALL_ROW_ABS_FLOOR)
        # Without a finite Jacobian scale the checks fall back to absolute
        # tests: 1e-4 in the search, ABS_TOL * max(1, |rhs|) in the verifier.
        allowance += Q(1, 10_000) + Q(ABS_TOL) * (1 + abs(_finite(source.rhs)))
        # Each underflow/FTZ error is <= 2^-1022, and any later
        # amplification is <= 2^200 under the scalar-path checks above.
        allowance += count * Q(1, 2**800)
        allowance += gamma * (1 + magnitude.get((), Q(0)) + abs(_finite(source.rhs)))
        errors = {}
        for key in set(poly) | set(magnitude):
            if key:
                errors[key[0]] = Q(CANCELLATION_RTOL) * (
                    abs(poly.get(key, Q(0))) + gamma * magnitude.get(key, Q(0))
                ) + gamma * magnitude.get(key, Q(0))
        signs = (1,) if source.sense == "<=" else (-1,) if source.sense == ">=" else (1, -1)
        for sign in signs:
            coefficients = {k[0]: sign * v for k, v in poly.items() if k and v}
            rhs = sign * (_finite(source.rhs) - poly.get((), Q(0))) + allowance
            for j, error in errors.items():
                lo, hi = state.box[j]
                if lo is not None and hi is not None:
                    rhs += error * max(abs(lo), abs(hi))
                elif lo is not None:
                    coefficients[j] = coefficients.get(j, Q(0)) - error
                    rhs += error * 2 * max(Q(0), -lo)
                elif hi is not None:
                    coefficients[j] = coefficients.get(j, Q(0)) + error
                    rhs += error * 2 * max(Q(0), hi)
                elif error:
                    raise Refuse("free premise axis")
            rows.append(
                ({j: work.number(v) for j, v in coefficients.items() if v}, work.number(rhs))
            )
    return rows


def _outer_box(rows, source, work):
    work.charge()
    work.charge(len(source))
    box = source.copy()
    for _ in range(4):
        work.charge()
        changed = False
        for row, rhs in rows:
            rhs = work.number(rhs)
            minima = {}
            missing = []
            total = Q(0)
            for j, a in row.items():
                work.charge()
                bound = box[j][0 if a > 0 else 1]
                if bound is None:
                    missing.append(j)
                else:
                    minima[j] = work.number(a * bound)
                    total = work.number(total + minima[j])
            for j, a in row.items():
                work.charge()
                if len(missing) > 1 or (missing and missing[0] != j):
                    continue
                residual = work.number(rhs - total)
                residual = work.number(residual + minima.get(j, Q(0)))
                candidate = work.number(residual / a)
                lo, hi = box[j]
                if a > 0 and (hi is None or candidate < hi):
                    hi = candidate
                    changed = True
                if a < 0 and (lo is None or candidate > lo):
                    lo = candidate
                    changed = True
                if lo is not None and hi is not None and lo > hi:
                    raise Refuse("empty outer box")
                box[j] = lo, hi
        if not changed:
            break
    return box


#: Largest relative error of one native binary64 operation (twice the unit
#: roundoff of round-to-nearest, which is checked).
_UNIT = Q(1, 2**52)
#: Premise, not a proof: the native ``log`` (glibc 2.34 or 2.39 on x86_64, whose
#: dbl-64/e_log.c documents 0.52 ulp) is within 4 ulps.
_LIBM = Q(1, 2**50)
#: Absolute error charged per operation for gradual underflow or flush to zero:
#: at most 2**-1022, times up to 2**500 for a constant the tape later applies to
#: it as written inside a tape, rather than folds.
_TINY = Q(1, 2**522)
#: Values and errors stay below this, so no native operation overflows.
_HUGE = Q(2**500)
#: A log argument's spread above this is refined over at most ``_PIECES``
#: pieces of the box of its own columns, if it has at most ``_SPLIT_COLUMNS``.
_SPREAD_TARGET = Q(1, 2**26)
_PIECES = 4
_SPLIT_COLUMNS = 4


def _nearest_rounding():
    """Round-to-nearest in the x87 control word (glibc's ``fegetround``).

    Premise, not checked: the SSE control register (MXCSR) is also at its
    default, round-to-nearest without flush-to-zero or denormals-are-zero, as
    Python and NumPy leave it.
    """
    import ctypes
    import platform

    if platform.machine() != "x86_64" or platform.system() != "Linux":
        return False
    try:
        # FE_TONEAREST is zero on x86_64 glibc.
        return ctypes.CDLL(None).fegetround() == 0
    except (AttributeError, OSError):
        return False


def _libm_premise():
    import platform

    return _nearest_rounding() and platform.libc_ver() in (("glibc", "2.34"), ("glibc", "2.39"))


def _split(interval):
    """Two closed halves of ``interval``; geometric when it is positive.

    The geometric point is only a guess: any rational strictly inside works,
    and the midpoint replaces a guess that binary64 rounded onto or past an end.
    """
    lo, hi = interval
    middle = (lo + hi) / 2
    if lo > 0:
        try:
            guess = Q(math.sqrt(float(lo)) * math.sqrt(float(hi)))
        except (OverflowError, ValueError):
            guess = middle
        if lo < guess < hi:
            middle = guess
    return (lo, middle), (middle, hi)


def _binades(interval):
    """Width of ``interval`` in binades, or infinity if it is not positive."""
    lo, hi = interval
    if lo <= 0:
        return math.inf
    ratio = hi / lo
    return ratio.numerator.bit_length() - ratio.denominator.bit_length()


def _refined_argument(piece, whole, first, work):
    """Hull, largest spread and pieces of a log argument over a cover of ``whole``.

    ``piece(narrowed)`` returns the argument's enclosure and its log spread (or
    None, no bound) over the box ``narrowed``, or None if it cannot analyse that
    box, which discards the split; ``first`` is that pair over ``whole``. The
    worst piece is split first, at most into ``_PIECES`` pieces, along the
    column (widest in binades first) whose two halves have the smaller worst
    spread; a column whose halves both meet ``_SPREAD_TARGET`` is taken at once.
    Each split replaces a box by two closed halves, so the pieces always cover
    ``whole``, and the hull of their enclosures and the largest of their spreads
    hold at every point of it.
    """
    if any(lo is None or hi is None for lo, hi in whole.values()):
        raise Refuse("unbounded objective column")
    unbounded = _HUGE * _HUGE

    def entry(narrowed, enclosure, spread):
        return (unbounded if spread is None else spread, narrowed, enclosure)

    pieces = [entry(whole, *first)]
    while len(pieces) < _PIECES:
        worst = max(range(len(pieces)), key=lambda i: pieces[i][0])
        if pieces[worst][0] <= _SPREAD_TARGET:
            break
        narrowed = pieces[worst][1]
        best = None
        for j in sorted(narrowed, key=lambda j: -_binades(narrowed[j])):
            work.charge()
            if narrowed[j][0] == narrowed[j][1]:
                continue
            results = [(sub, piece(sub)) for sub in
                       ({**narrowed, j: half} for half in _split(narrowed[j]))]
            if any(result is None for _, result in results):
                continue
            halves = [entry(sub, *result) for sub, result in results]
            if best is None or max(h[0] for h in halves) < max(h[0] for h in best):
                best = halves
            if max(h[0] for h in best) <= _SPREAD_TARGET:
                break
        if best is None:
            break
        pieces[worst:worst + 1] = best
    spread = max(p[0] for p in pieces)
    if spread >= unbounded:
        raise Refuse("objective logarithm domain")
    hull = Enclosure(min(p[2].lo for p in pieces), max(p[2].hi for p in pieces))
    return hull, spread, pieces


def _objective_error(model, indices, box, work):
    """Upper bound on |native - exact| of the stored objective at every point of ``box``.

    Forward error analysis of binary64 evaluation under round-to-nearest: each
    node carries an enclosure of its exact value over ``box``, a bound on the
    absolute error of its native value and, where one holds, a bound on its
    relative error. Each operation errs by at most ``_UNIT`` relative plus
    ``_TINY`` absolute. The tape folds constant factors and constant divisors
    into one coefficient, outside in, and multiplies each summand by it; a
    maximal sum may be added in any order. So a cluster of sums, negations and
    constant factors or divisors is bounded as a sum of all its terms, with one
    rounding per term and per folded constant, and every folded coefficient
    must stay zero or within ``[1 / _HUGE, _HUGE]`` so that folding neither
    underflows nor overflows. A relative bound holds for constants, variables,
    products and quotients of nodes that have one, and sums whose terms all
    have one and the same sign over the box; it lets ``log`` charge its
    argument's relative error, which stays small where the argument ranges
    over many binades. Supported: scalar constants and variables, ``+``,
    ``-``, negation, ``*``, ``/`` and ``log``; anything else refuses. The
    evaluator must be the native tape, and the rounding mode is checked.
    """
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator, make_evaluator

    try:
        evaluator = make_evaluator(model)
    except ImportError:
        raise Refuse("objective evaluator") from None
    if type(evaluator) is not TapeNLPEvaluator:
        raise Refuse("objective evaluator")
    if not _nearest_rounding():
        raise Refuse("objective rounding mode")
    premise = []

    def magnitude(v):
        return max(abs(v.lo), abs(v.hi))

    def least(v):
        return Q(0) if v.lo <= 0 <= v.hi else min(abs(v.lo), abs(v.hi))

    def checked(v, e, r=None):
        if r is not None:
            low = least(v)
            if not low or r >= Q(1, 2):
                r = None
            else:
                r = _up(r)
                e = min(e, r * magnitude(v))
        e = _up(e)
        if magnitude(v) + e > _HUGE:
            raise Refuse("objective evaluation range")
        return v, e, r

    def scalar_constant(node):
        return isinstance(node, Constant) and node.value.ndim == 0

    def constant_factor(node):
        """``(factor, other, divides)`` for a product with or quotient by a constant."""
        if isinstance(node, BinaryOp) and node.op == "*":
            if scalar_constant(node.left):
                return node.left, node.right, False
            if scalar_constant(node.right):
                return node.right, node.left, False
        if isinstance(node, BinaryOp) and node.op == "/" and scalar_constant(node.right):
            return node.right, node.left, True
        return None

    def foldable(node):
        return (
            (isinstance(node, BinaryOp) and node.op in {"+", "-"})
            or (isinstance(node, UnaryOp) and node.op == "neg")
            or constant_factor(node) is not None
        )

    def cluster(root, frame):
        value = Enclosure.point(Q(0))
        error = size = worst = Q(0)
        signs = set()
        rounds = 0
        stack = [(root, Q(1))]
        while stack:
            work.charge()
            node, scale = stack.pop()
            if isinstance(node, UnaryOp) and node.op == "neg":
                stack.append((node.operand, -scale))
                continue
            if isinstance(node, BinaryOp) and node.op in {"+", "-"}:
                stack.append((node.left, scale))
                stack.append((node.right, scale if node.op == "+" else -scale))
                continue
            folded = constant_factor(node)
            if folded is not None:
                factor, other, divides = folded
                c = _finite(factor.value)
                if divides:
                    if not c:
                        raise Refuse("objective division by zero")
                    scale = work.number(scale / c)
                else:
                    scale = work.number(scale * c)
                if scale and not 1 / _HUGE <= abs(scale) <= _HUGE:
                    raise Refuse("folded objective coefficient range")
                rounds += 1  # the coefficient's own rounding
                stack.append((other, scale))
                continue
            v, e, r = evaluate(node, frame)
            rounds += 1
            if not scale:
                continue
            term = Enclosure.point(scale) * v
            value = value + term
            error = work.number(error + abs(scale) * e)
            size = work.number(size + abs(scale) * magnitude(v))
            if size > _HUGE:
                raise Refuse("objective evaluation range")
            if r is None or term.lo <= 0 <= term.hi:
                signs.add(None)
            else:
                signs.add(term.lo > 0)
                worst = max(worst, r)
        # Any order of rounds additions and products errs by at most
        # gamma = rounds * u / (1 - rounds * u) times the terms' magnitudes.
        if rounds * _UNIT >= Q(1, 2):
            raise Refuse("objective sum length")
        gamma = rounds * _UNIT / (1 - rounds * _UNIT)
        e = error + gamma * (size + error) + rounds * _TINY
        relative = None
        if len(signs) == 1 and None not in signs and least(value):
            # Same-sign terms: their magnitudes sum to the value's.
            relative = worst + gamma * (1 + worst) + rounds * _TINY / least(value)
        return checked(value, e, relative)

    def evaluate(node, frame):
        """``(enclosure, absolute error, relative error or None)`` of ``node`` over
        ``box`` with the columns in ``frame[0]`` narrowed; ``frame[1]`` memoizes."""
        overrides, memo = frame
        key = id(node)
        if key in memo:
            return memo[key]
        work.charge()
        if scalar_constant(node):
            result = checked(Enclosure.point(_finite(node.value)), Q(0), Q(0))
        elif isinstance(node, Variable) and node.size == 1:
            j = indices.get(id(node))
            lo, hi = overrides[j] if j in overrides else box.get(j, (None, None))
            if lo is None or hi is None:
                raise Refuse("unbounded objective column")
            result = checked(Enclosure(lo, hi), Q(0), Q(0))
        elif foldable(node):
            result = cluster(node, frame)
        elif isinstance(node, BinaryOp) and node.op in {"*", "/"}:
            (a, ea, ra), (b, eb, rb) = evaluate(node.left, frame), evaluate(node.right, frame)
            if node.op == "*":
                v = a * b
                spread = magnitude(a) * eb + magnitude(b) * ea + ea * eb
                e = spread + _UNIT * (magnitude(v) + spread) + _TINY
                r = None
                if ra is not None and rb is not None and least(v):
                    r = (1 + ra) * (1 + rb) * (1 + _UNIT) - 1 + _TINY / least(v)
            else:
                low = least(b)
                if not low or low - eb <= 1 / _HUGE:
                    raise Refuse("objective quotient range")
                v = a * b.reciprocal()
                # |a'/b' - a/b| <= (|a' - a| + |a/b| |b' - b|) / |b'|.
                spread = (ea + magnitude(v) * eb) / (low - eb)
                # A quotient may be lowered as a product with a reciprocal.
                e = spread + 2 * (_UNIT * (magnitude(v) + spread) + _TINY)
                r = None
                if ra is not None and rb is not None and least(v):
                    r = (1 + ra) * (1 + _UNIT) ** 2 / (1 - rb) - 1 + 2 * _TINY / least(v)
            result = checked(v, e, r)
        elif isinstance(node, FunctionCall) and node.func_name == "log" and len(node.args) == 1:
            a, spread = logarithm_argument(node.args[0], frame)
            if not premise:
                premise.append(_libm_premise())
            if not premise[0]:
                raise Refuse("objective logarithm premise")
            v = _coarse_log(a.lo, work)
            v = Enclosure(v.lo, _coarse_log(a.hi, work).hi)
            e = spread + _LIBM * (magnitude(v) + spread) + 4 * _TINY
            r = e / least(v) if least(v) else None
            result = checked(v, e, r)
        else:
            raise Refuse("objective operation")
        memo[key] = result
        return result

    def log_spread(a, ea, ra):
        """Bound on ``|log(native argument) - log(exact argument)|``, or None."""
        if a.lo <= 0:
            raise Refuse("objective logarithm domain")
        # By the absolute error over the least argument, or by
        # log(1 + rel) for a relative error rel.
        bounds = []
        if a.lo - ea > 1 / _HUGE:
            bounds.append(ea / (a.lo - ea))
        if ra is not None:
            bounds.append(ra / (1 - ra))
        return min(bounds) if bounds else None

    def columns(node):
        found, stack, seen = set(), [node], set()
        while stack:
            work.charge()
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, Variable):
                if node.size != 1 or id(node) not in indices:
                    raise Refuse("objective operation")
                found.add(indices[id(node)])
            elif isinstance(node, BinaryOp):
                stack.extend((node.left, node.right))
            elif isinstance(node, UnaryOp):
                stack.append(node.operand)
            elif isinstance(node, FunctionCall):
                stack.extend(node.args)
        return found

    def logarithm_argument(arg, frame):
        """Enclosure of ``arg`` and the spread its log pays, over the frame's box.

        A spread above ``_SPREAD_TARGET`` (interval dependency often makes the
        least argument far too small) is refined over pieces of the box of the
        argument's own columns; nested logs inside a piece are not refined again.
        """
        a, ea, ra = evaluate(arg, frame)
        spread = log_spread(a, ea, ra)
        if spread is not None and spread <= _SPREAD_TARGET:
            return a, spread
        cols = columns(arg) if not frame[0] else ()
        if not cols or len(cols) > _SPLIT_COLUMNS:
            if spread is None:
                raise Refuse("objective logarithm domain")
            return a, spread

        def piece(narrowed):
            # A piece that refuses (a nested log, say, which pieces do not
            # refine) only discards that split; the whole-box result stands.
            try:
                h, eh, rh = evaluate(arg, (narrowed, {}))
                return h, log_spread(h, eh, rh)
            except Exhausted:
                raise
            except Refuse:
                return None

        whole = {j: box.get(j, (None, None)) for j in sorted(cols)}
        hull, refined, _ = _refined_argument(piece, whole, (a, spread), work)
        # Both results hold at every point of the box, so their meet does too.
        hull = Enclosure(max(a.lo, hull.lo), min(a.hi, hull.hi))
        return hull, refined if spread is None else min(spread, refined)

    try:
        return evaluate(model._objective.expression, ({}, {}))[1]
    except RecursionError:
        raise Refuse("objective depth") from None


def verified_bound(model, point, deadline):
    """Internal minimization bound over a tolerance-safe linear outer set.

    LP duals are proposals only. Exact Lagrangian minimization over a proved
    outer box verifies the result, including all coefficient conversions.
    Unsupported objectives, nonlinear physical rows, or budget exhaustion
    withdraw this bound; they never license the native KKT objective as one.
    """
    state = getattr(model, "_termwise_proofs", None)
    if state is None or not state.acted or model._objective is None or point is None:
        return None
    return _on_fresh_thread(lambda: _verified_bound(model, state, point, deadline))


def _on_fresh_thread(fn):
    """``fn()`` on a new thread in a copy of this context, or here if none starts.

    CPython 3.12 keeps frames in 16 KiB chunks and frees a chunk as soon as it
    empties, so a hot call that straddles a chunk boundary maps and unmaps one
    on every call, and where the caller's stack happens to end decides this.
    Inside a solve the arki0019 charge took 1.1-4.6 s by call depth alone
    (strace: 242k chunk mmap/munmap pairs at a bad depth). A fresh thread runs
    the route at the same depth every time. Python-to-Python calls use no C
    stack, so the thread's stack size is whatever new threads get; the
    recursion limit is the interpreter's and stays as it is.

    The route reads the model, so the caller never returns or unwinds while it
    may still run: an interrupt waits for the route to finish, and one that
    arrives while the thread starts either cancels the route before it begins
    or waits for it too. Completion is an explicit event, since an interrupted
    ``Thread.join`` can report a running thread as stopped.
    """
    import contextvars
    import threading

    context = contextvars.copy_context()
    outcome = {}
    gate = threading.Lock()
    flags = {"began": False, "cancelled": False}
    done = threading.Event()

    def run():
        try:
            with gate:
                if flags["cancelled"]:
                    return
                flags["began"] = True
            outcome["value"] = context.run(fn)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
            outcome["error"] = exc
        finally:
            done.set()

    def finish(interrupt):
        while True:
            try:
                done.wait()
                break
            except BaseException as exc:  # noqa: BLE001 - kept until the route ends
                interrupt = interrupt or exc
        if interrupt is not None:
            raise interrupt

    thread = threading.Thread(target=run, name="termwise-bound", daemon=True)
    try:
        thread.start()
    except RuntimeError:
        return fn()
    except BaseException as exc:
        with gate:
            flags["cancelled"] = True
            began = flags["began"]
        if began:
            finish(exc)
        raise
    finish(None)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def _verified_bound(model, state, point, deadline):
    try:
        import numpy as np
        from scipy.optimize import linprog, OptimizeWarning
        import warnings
        from scipy.sparse import csr_matrix

        work = Budget(min(time.perf_counter() + 30, deadline))
        work.charge()
        if not valid_context(model, point, work):
            return None
        slopes, constant = _objective_support(model, state, point, work)
        rows = _accepted_linear_rows(model, state, work)
        box = _outer_box(rows, state.box, work)
        work.charge()
        n = len(state.indices)
        coefficients, columns, offsets = [], [], [0]
        for row, rhs in rows:
            work.charge()
            for j, value in row.items():
                work.charge()
                columns.append(j)
                coefficients.append(float(value))
            offsets.append(len(columns))
        matrix = csr_matrix((coefficients, columns, offsets), shape=(len(rows), n))
        bounds = [
            (_float_down(lo) if lo is not None else None, _float_up(hi) if hi is not None else None)
            for lo, hi in box.values()
        ]
        # SciPy forwards this supported HiGHS option but warns because it is
        # absent from SciPy's smaller option list. Keep the native solver at one thread.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*", category=OptimizeWarning
            )
            proposal = linprog(
                np.array([float(slopes.get(j, Q(0))) for j in range(n)]),
                A_ub=matrix if rows else None,
                b_ub=[float(rhs) for _, rhs in rows] if rows else None,
                bounds=bounds,
                method="highs",
                options={
                    "time_limit": max(0.001, work.deadline - time.perf_counter()),
                    "threads": 1,
                },
            )
        work.charge()
        multipliers = [Q(0)] * len(rows)
        if proposal.success and rows:
            multipliers = [max(Q(0), _finite(-v)) for v in proposal.ineqlin.marginals]
        reduced = slopes.copy()
        bound = constant
        for weight, (row, rhs) in zip(multipliers, rows):
            bound = work.number(bound - weight * rhs)
            for j, value in row.items():
                reduced[j] = work.number(reduced.get(j, Q(0)) + weight * value)
        for j, value in reduced.items():
            if not value:
                continue
            endpoint = box[j][0 if value > 0 else 1]
            if endpoint is None:
                raise Refuse("unbounded verified linear support")
            bound = work.number(bound + value * endpoint)
        # The support bounds the exact objective; accepted points are priced
        # natively, so pay the evaluation error over the containing box.
        bound = work.number(bound - _objective_error(model, state.indices, box, work))
        return _float_down(bound)
    except (Refuse, OverflowError, ValueError):
        return None
