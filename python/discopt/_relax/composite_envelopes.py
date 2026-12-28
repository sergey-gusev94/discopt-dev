"""Opt-in whole-expression bounds. Original evaluators and rows are retained.

Scalar covers use the canonical expression actually owned by a relaxation column.
Radial Taylor covers instead capture the complete literal objective. No certificate
is transferred between these two representations. All proposals are untrusted.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import heapq
import itertools
import math
import os
import time
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal, DecimalException
from fractions import Fraction

import numpy as np

from discopt.solvers._publication import (
    is_lifted,
    recentred,
    seed_feature_bound,
    start_points,
    starts_beat,
)

# Decimal's exp, ln and sqrt are correctly rounded (ROUND_HALF_EVEN).
# One adjacent Decimal on each side encloses that result, independently of libm.
_DN = Context(prec=40, rounding=ROUND_FLOOR)
_UP = Context(prec=40, rounding=ROUND_CEILING)
_NEAR = Context(prec=40)
_RECOGNITION_BUDGET = 200_000
_EXACT_BUDGET = 1_000_000
_ATOM_BUDGET = 2_000_000
_SCALAR_BUDGET = 100_000
_SCALAR_CALL = 2_048
_SCALAR_LOOKUPS = 4_096
_RADIAL_FIRST = 8_000
_RADIAL_STEP = 32_000
_RADIAL_COMPONENT_FIRST = 32_000
_RADIAL_COMPONENT_SHORT = 400_000
_RADIAL_SHORT_ATOMS = 160_000
_RADIAL_SHORT_LEAVES = 1024
_RADIAL_NATIVE_RESERVE = 60
_RADIAL_ATOMS_PER_SECOND = 2_000


class Refuse(Exception):
    """Unsupported structure, arithmetic failure or exhausted certificate budget."""


def dec(x):
    if isinstance(x, Decimal):
        return x
    if isinstance(x, Fraction):
        raise TypeError("a rational requires an interval division")
    if isinstance(x, (int, np.integer)):
        return Decimal(int(x))
    return Decimal.from_float(float(x))


@dataclasses.dataclass(frozen=True)
class IV:
    lo: Decimal
    hi: Decimal

    @classmethod
    def point(cls, x):
        if isinstance(x, Fraction):
            return cls(
                _DN.divide(Decimal(x.numerator), Decimal(x.denominator)),
                _UP.divide(Decimal(x.numerator), Decimal(x.denominator)),
            )
        x = dec(x)
        return cls(x, x)

    def __add__(self, other):
        b = iv(other)
        return IV(_DN.add(self.lo, b.lo), _UP.add(self.hi, b.hi))

    __radd__ = __add__

    def __neg__(self):
        return IV(self.hi.copy_negate(), self.lo.copy_negate())

    def __sub__(self, other):
        return self + -iv(other)

    def __rsub__(self, other):
        return iv(other) + -self

    def __mul__(self, other):
        b = iv(other)
        lows = [_DN.multiply(a, c) for a in (self.lo, self.hi) for c in (b.lo, b.hi)]
        highs = [_UP.multiply(a, c) for a in (self.lo, self.hi) for c in (b.lo, b.hi)]
        return IV(min(lows), max(highs))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = iv(other)
        if b.lo <= 0 <= b.hi:
            raise Refuse("division across zero")
        return self * IV(_DN.divide(Decimal(1), b.hi), _UP.divide(Decimal(1), b.lo))

    def square(self):
        lo = (
            Decimal(0)
            if self.lo <= 0 <= self.hi
            else min(_DN.multiply(self.lo, self.lo), _DN.multiply(self.hi, self.hi))
        )
        return IV(lo, max(_UP.multiply(self.lo, self.lo), _UP.multiply(self.hi, self.hi)))

    def exp(self):
        return IV(_NEAR.next_minus(_NEAR.exp(self.lo)), _NEAR.next_plus(_NEAR.exp(self.hi)))

    def log(self):
        # Refuse domain crossing. We do not depend on the host's undefined-point policy.
        if self.lo <= 0:
            raise Refuse("log domain not established")
        return IV(_NEAR.next_minus(_NEAR.ln(self.lo)), _NEAR.next_plus(_NEAR.ln(self.hi)))

    def sqrt(self):
        if self.lo < 0:
            raise Refuse("square root domain not established")
        return IV(
            max(Decimal(0), _NEAR.next_minus(_NEAR.sqrt(self.lo))),
            _NEAR.next_plus(_NEAR.sqrt(self.hi)),
        )

    def power(self, p):
        p = float(p)
        if p == int(p) and abs(p) <= 64:
            n = abs(int(p))
            if n == 0:
                return iv(1)
            if n % 2 == 0:
                result = self.square().power(n // 2) if n != 2 else self.square()
            else:
                # Monotone odd power. Interval exponentiation of each endpoint.
                def pointpow(x):
                    out, base, k = iv(1), iv(x), n
                    while k:
                        if k & 1:
                            out = out * base
                        k >>= 1
                        if k:
                            base = base * base
                    return out

                result = IV(pointpow(self.lo).lo, pointpow(self.hi).hi)
            return iv(1) / result if p < 0 else result
        if p == 0.5:
            return self.sqrt()
        return (self.log() * p).exp()

    def floats(self):
        lo, hi = float(self.lo), float(self.hi)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise Refuse("nonfinite enclosure")
        if dec(lo) > self.lo:
            lo = math.nextafter(lo, -math.inf)
        if dec(hi) < self.hi:
            hi = math.nextafter(hi, math.inf)
        return lo, hi


def iv(x):
    return x if isinstance(x, IV) else IV.point(x)


@functools.lru_cache(maxsize=4096)
def _accepted(value, direction):
    """The outermost coordinate past ``value`` that native bound checks accept.

    ``validation.feasibility.check_variable_bounds`` accepts a coordinate up to
    ``ABS_TOL + BOUND_REL_TOL * |b|`` outside a bound ``b``, computed in binary64.
    The relative margin covers the rounding of that computed comparison, as in
    termwise convexity. The result is rounded outward; nonfinite refuses.
    """
    from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL

    v = float(value)
    if not math.isfinite(v):
        raise Refuse("nonfinite bound")
    q = Fraction(v)
    allowance = Fraction(ABS_TOL) + Fraction(BOUND_REL_TOL) * abs(q)
    margin = (1 + abs(q) + allowance) * Fraction(1, 2**45)
    target = q + direction * (allowance + margin)
    try:
        out = float(target)
    except OverflowError:
        raise Refuse("nonfinite accepted bound") from None
    toward = -math.inf if direction < 0 else math.inf
    while (Fraction(out) > target) if direction < 0 else (Fraction(out) < target):
        out = math.nextafter(out, toward)
    if not math.isfinite(out):
        raise Refuse("nonfinite accepted bound")
    return out


@dataclasses.dataclass
class Budget:
    deadline: object = None
    walk_depth: int = 0
    atom_limit: int = _RADIAL_FIRST
    radial_seconds: object = None
    atom_stop: int = _RADIAL_FIRST
    radial_progress: dict = dataclasses.field(default_factory=dict)
    radial_finished: set = dataclasses.field(default_factory=set)
    root_ranges: dict = dataclasses.field(default_factory=dict)
    visits: int = 0
    scalar_work: int = 0
    scalar_lookups: int = 0
    atoms: int = 0
    components: int = 0
    component_limit: int = _RADIAL_COMPONENT_SHORT
    component_stop: int = _RADIAL_COMPONENT_FIRST
    exact: int = 0
    seconds: float = 0.0
    applicable: bool = False
    acted: bool = False
    scalar_cache: dict = dataclasses.field(default_factory=dict)
    range_cache: dict = dataclasses.field(default_factory=dict)
    radial_cache: dict = dataclasses.field(default_factory=dict)
    template_cache: dict = dataclasses.field(default_factory=dict)
    template_roots: dict = dataclasses.field(default_factory=dict)

    def check(self, deadline=None):
        if deadline is not None and time.perf_counter() >= deadline:
            raise Refuse("certificate deadline")

    def visit(self, n=1):
        self.check(self.deadline)
        self.visits += n
        if self.visits > _RECOGNITION_BUDGET:
            raise Refuse("recognition cap")

    def rational(self, x):
        self.exact += 1
        if (
            self.exact > _EXACT_BUDGET
            or max(x.numerator.bit_length(), x.denominator.bit_length()) > 16384
        ):
            raise Refuse("exact arithmetic cap")
        return x


_STATE = contextvars.ContextVar("composite_envelopes", default=None)
_RADIAL_SEARCH = contextvars.ContextVar("composite_radial_search", default=None)


@dataclasses.dataclass
class _RadialSearch:
    starts: list | None = None
    seed: object = None
    lower: float = -math.inf
    refinement_refused: bool = False


@contextlib.contextmanager
def solve_scope():
    radial_token = _RADIAL_SEARCH.set(_RadialSearch())
    try:
        if _STATE.get() is not None:
            yield
            return
        state = Budget()
        token = _STATE.set(state)
        try:
            yield
        finally:
            if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
                print(
                    f"[feature] name=composite applicable={int(state.applicable)} "
                    f"acted={int(state.acted)} seconds={state.seconds:.9f}"
                )
            _STATE.reset(token)
    finally:
        _RADIAL_SEARCH.reset(radial_token)


def capture_radial_starts(model, initial_point, warm_start):
    search = _RADIAL_SEARCH.get()
    if search is not None:
        search.starts = start_points(initial_point, warm_start, model)


def state_for(analysis):
    state = _STATE.get()
    if state is None:
        state = analysis.composite
        if state is None:
            state = analysis.composite = Budget()
    return state


def _q(x, state):
    return state.rational(Fraction(x))


def _add(a, b, state):
    # Before doing work, conservatively bound the intermediate bit sizes.
    if (
        max(
            a.numerator.bit_length() + b.denominator.bit_length(),
            b.numerator.bit_length() + a.denominator.bit_length(),
            a.denominator.bit_length() + b.denominator.bit_length(),
        )
        + 1
        > 16384
    ):
        raise Refuse("exact addition size")
    return state.rational(a + b)


def _mul(a, b, state):
    if (
        max(
            a.numerator.bit_length() + b.numerator.bit_length(),
            a.denominator.bit_length() + b.denominator.bit_length(),
        )
        > 16384
    ):
        raise Refuse("exact product size")
    return state.rational(a * b)


def _div(a, b, state):
    if b == 0:
        raise Refuse("exact zero divisor")
    return _mul(a, Fraction(b.denominator, b.numerator), state)


# Scalar compilation. Affine leaves use literal stored coefficients. Exact
# proportionality is a structural test, never a floating-point tolerance.
def _affine(node):
    if node.kind == "var":
        return ((int(node.payload), Fraction(1)),), Fraction(0)
    if (
        node.kind == "sum"
        and len(node.children) <= 8
        and all(c.kind == "var" for c in node.children)
    ):
        coefs, const = node.payload
        if not all(math.isfinite(float(x)) for x in (*coefs, const)):
            raise Refuse("nonfinite affine coefficient")
        a = tuple(
            sorted((int(c.payload), Fraction(float(w))) for c, w in zip(node.children, coefs) if w)
        )
        return (a, Fraction(float(const))) if a else None
    return None


def _carrier(node, state, depth=0):
    state.visit()
    if depth >= 128:
        raise Refuse("carrier depth")
    a = _affine(node)
    if a is not None:
        return a
    for child in node.children:
        found = _carrier(child, state, depth + 1)
        if found is not None:
            return found
    return None


def _compile(node, base, tape, counter, state):
    state.visit()
    counter[0] += 1
    if counter[0] > 256:
        raise Refuse("scalar expression size")
    a = _affine(node)
    if a is not None:
        if tuple(i for i, _ in a[0]) != tuple(i for i, _ in base[0]):
            raise Refuse("different carrier")
        ratio = _div(a[0][0][1], base[0][0][1], state)
        if any(_mul(v, ratio, state) != w for (_, v), (_, w) in zip(base[0], a[0])):
            raise Refuse("different affine direction")
        offset = _add(a[1], -_mul(ratio, base[1], state), state)
        tape.append(("aff", iv(ratio), iv(offset)))
        return len(tape) - 1, 0
    kind, p = node.kind, node.payload
    if kind == "const":
        if not math.isfinite(float(p)):
            raise Refuse("nonfinite constant")
        tape.append(("const", iv(p)))
        return len(tape) - 1, 0
    if kind not in ("sum", "prod", "pow", "call") or (
        kind == "call" and p not in ("exp", "log", "sqrt")
    ):
        raise Refuse("unsupported scalar opcode")
    children, nonlinear = [], 0
    for child in node.children:
        k, count = _compile(child, base, tape, counter, state)
        children.append(k)
        nonlinear += count
    if kind == "sum":
        tape.append(("sum", tuple(children), tuple(iv(w) for w in p[0]), iv(p[1])))
    elif kind == "prod":
        exponents = tuple(float(e) for e in p[0])
        if not all(math.isfinite(e) for e in exponents):
            raise Refuse("nonfinite power")
        nonlinear += int(len(children) >= 2) + sum(e != 1 for e in exponents)
        tape.append(("prod", tuple(children), exponents))
    else:
        nonlinear += 1
        if kind == "pow" and not math.isfinite(float(p)):
            raise Refuse("nonfinite power")
        tape.append((kind, children[0], p))
    return len(tape) - 1, nonlinear


def scalar_pattern(node, state):
    if node in state.scalar_cache:
        return state.scalar_cache[node]
    if state.visits >= _RECOGNITION_BUDGET:
        return None
    result = None
    try:
        base = _carrier(node, state)
        if base is not None:
            tape = []
            _, count = _compile(node, base, tape, [0], state)
            if count >= 2:
                result = (base, tape)
                state.applicable = True
    except Refuse:
        pass
    state.scalar_cache[node] = result
    return result


def _eval(tape, x, state, local):
    n = len(tape)
    if state.scalar_work + n > _SCALAR_BUDGET or local[0] < n:
        raise Refuse("scalar opcode cap")
    state.scalar_work += n
    local[0] -= n
    values = []
    for op in tape:
        k = op[0]
        if k == "aff":
            out = op[1] * x + op[2]
        elif k == "const":
            out = op[1]
        elif k == "sum":
            out = op[3]
            for j, w in zip(op[1], op[2]):
                out = out + values[j] * w
        elif k == "prod":
            out = iv(1)
            for j, p in zip(op[1], op[2]):
                out = out * (values[j] if p == 1 else values[j].power(p))
        elif k == "pow":
            out = values[op[1]].power(op[2])
        else:
            out = getattr(values[op[1]], op[2])()
        values.append(out)
    return values[-1]


def _contained_range(saved, lo, hi):
    if saved is not None:
        lower, upper, result = saved
        if lower <= lo <= hi <= upper:
            return result
    return None


def _intersect_range(result, inherited):
    """Both enclosures must cover the entire requested carrier interval."""
    if inherited is None:
        return result
    lower = max(result[0], inherited[0])
    upper = min(result[1], inherited[1])
    return (lower, upper) if lower <= upper else None


def scalar_range(node, lb, ub, analysis, deadline=None):
    """A complete cover bound, or None. A failed child never removes its parent."""
    state = state_for(analysis)
    start = time.perf_counter()
    inherited = None
    try:
        can_lookup = state.scalar_lookups < _SCALAR_LOOKUPS
        if can_lookup:
            state.scalar_lookups += 1
        allow_new = can_lookup and state.scalar_work < _SCALAR_BUDGET
        fresh = state.root_ranges.get(node)
        outer, other = state.template_roots.get(node, (None, None))
        if not allow_new and fresh is None and outer is None:
            return None
        if node not in state.scalar_cache:
            state.check(deadline)
        pattern = scalar_pattern(node, state)
        if pattern is None:
            return None
        (a, b), tape = pattern
        box = iv(b)
        for j, w in a:
            if not (math.isfinite(lb[j]) and math.isfinite(ub[j]) and lb[j] <= ub[j]):
                return None
            box = box + iv(w) * IV(dec(_accepted(lb[j], -1)), dec(_accepted(ub[j], 1)))
        lo, hi = box.floats()
        # A template root can arrive after a child was cached. Apply it on
        # reads too, but never let it prevent a tighter child evaluation.
        inherited = _contained_range(outer, lo, hi)
        result = _contained_range(other, lo, hi)
        if result is not None:
            inherited = _intersect_range(result, inherited)
            if inherited is None:
                return None
        result = _contained_range(fresh, lo, hi)
        if result is not None:
            return _intersect_range(result, inherited)
        if not allow_new:
            return inherited
        key = (node, lo, hi)
        result = state.range_cache.get(key)
        if result is not None:
            return _intersect_range(result, inherited)
        template = (tuple(tape), lo, hi)
        raw = state.template_cache.get(template)
        if raw is not None:
            result = _intersect_range(raw, inherited)
            if result is None:
                return None
            # Pin the outer box for siblings and one more hit for descendants.
            # Backtracking can reveal the outer box after the child.
            saved = (lo, hi, result)
            if outer is None or lo <= outer[0] <= outer[1] <= hi:
                state.template_roots[node] = (saved, outer)
            else:
                state.template_roots[node] = (outer, saved)
            if len(state.range_cache) < 4096:
                state.range_cache[key] = result
            return result
        state.check(deadline)
        local = [_SCALAR_CALL]
        # The first enclosure may refuse a domain crossing. Subdivision of a
        # partially undefined function is deliberately excluded in discopt.
        first = _eval(tape, IV(dec(lo), dec(hi)), state, local).floats()
        cover = [(lo, hi, first)]
        minimum, maximum = math.inf, -math.inf
        for x in (lo, hi):
            try:
                lower, u = _eval(tape, iv(x), state, local).floats()
                minimum, maximum = min(minimum, u), max(maximum, lower)
            except (Refuse, DecimalException, OverflowError, RecursionError):
                break
        while len(cover) < 512 and local[0] >= 3 * len(tape):
            try:
                state.check(deadline)
            except Refuse:
                break
            scores = [max(minimum - r[2][0], r[2][1] - maximum) for r in cover]
            j = max(range(len(cover)), key=scores.__getitem__)
            if scores[j] <= 0.001 * max(0.001, abs(minimum), abs(maximum)):
                break
            lower, u, _ = cover[j]
            m = lower * 0.5 + u * 0.5
            if not lower < m < u:
                break
            try:
                v = _eval(tape, iv(m), state, local).floats()
                left = _eval(tape, IV(dec(lower), dec(m)), state, local).floats()
                right = _eval(tape, IV(dec(m), dec(u)), state, local).floats()
            except (Refuse, DecimalException, OverflowError, RecursionError):
                break
            minimum, maximum = min(minimum, v[1]), max(maximum, v[0])
            cover[j] = (lower, m, left)
            cover.append((m, u, right))
        raw = min(c[2][0] for c in cover), max(c[2][1] for c in cover)
        result = _intersect_range(raw, inherited)
        if result is None:
            return None
        state.root_ranges[node] = (lo, hi, result)
        if len(state.range_cache) < 4096:
            state.range_cache[key] = result
            # Only the tape's own cover is shared across nodes.
            state.template_cache[template] = raw
        return result
    except (Refuse, DecimalException, OverflowError, RecursionError):
        return inherited
    finally:
        state.seconds += time.perf_counter() - start


# Literal objective capture. These nodes are never canonicalized or simplified
# with floating-point algebra. Constants are exact stored dyadics.
@dataclasses.dataclass(frozen=True, eq=False)
class Literal:
    kind: str
    value: object = None
    children: tuple = ()
    identity: int = -1


def _literal(expr, state):
    memo, signatures = {}, {}

    def node(kind, value=None, children=()):
        # Shallow exact keys avoid recursively expanding a shared expression DAG.
        signature = kind, value, tuple(c.identity for c in children)
        identity = signatures.setdefault(signature, len(signatures))
        return Literal(kind, value, children, identity)

    stack = [(expr, False)]
    while stack:
        x, ready = stack.pop()
        if id(x) in memo:
            continue
        if not ready:
            state.visit()
            name = type(x).__name__
            if name == "Constant":
                arr = np.asarray(x.value)
                if arr.size != 1 or not math.isfinite(float(arr.reshape(()))):
                    raise Refuse("non-scalar literal constant")
                memo[id(x)] = node("const", _q(float(arr.reshape(())), state))
                continue
            if name == "Variable" and x.size == 1:
                memo[id(x)] = node("var", int(x._index))
                continue
            if name == "BinaryOp":
                kind, children = x.op, (x.left, x.right)
            elif name == "UnaryOp" and x.op == "neg":
                kind, children = "neg", (x.operand,)
            elif name == "FunctionCall" and x.func_name in ("sqrt", "exp"):
                kind, children = x.func_name, tuple(x.args)
            elif name == "SumOverExpression":
                kind, children = "+", tuple(x.terms)
            else:
                raise Refuse("unsupported literal objective")
            state.visit(len(children))
            stack.append((x, (kind, children)))
            stack.extend((c, False) for c in reversed(children))
        else:
            kind, children = ready
            lowered = tuple(memo[id(c)] for c in children)
            if kind == "+" and len(lowered) < 2:
                # Both lowering paths replace empty and singleton sums before
                # POUNCE sees them. A singleton can expose a literal scale.
                memo[id(x)] = lowered[0] if lowered else node("const", Fraction(0))
            else:
                memo[id(x)] = node(kind, children=lowered)
    return memo[id(expr)]


def _metered(function):
    @functools.wraps(function)
    def wrapped(x, *args):
        state = args[-1]
        state.visit()
        if state.walk_depth >= 64:
            raise Refuse("literal algebra depth")
        state.walk_depth += 1
        try:
            return function(x, *args)
        finally:
            state.walk_depth -= 1
    return wrapped


@_metered
def _constant(x, state):
    if x.kind == "const":
        return x.value
    if x.kind == "neg":
        return -_constant(x.children[0], state)
    if x.kind in ("*", "/"):
        a, b = (_constant(c, state) for c in x.children)
        return _mul(a, b, state) if x.kind == "*" else _div(a, b, state)
    raise Refuse("not a literal constant")


def _factors(x, state):
    result, stack = [], [x]
    while stack:
        state.visit()
        n = stack.pop()
        if n.kind == "neg":
            result.append(Literal("const", Fraction(-1)))
            stack.append(n.children[0])
        elif n.kind == "*":
            stack.extend(reversed(n.children))
        else:
            result.append(n)
        if len(result) + len(stack) > 512:
            raise Refuse("literal factor count")
    return tuple(result)


def _terms(x, state, weight=Fraction(1)):
    # Iterative for the long left-associated sums produced by some .nl readers.
    stack = [(x, weight)]
    while stack:
        state.visit()
        n, w = stack.pop()
        if n.kind == "+":
            stack.extend((c, w) for c in reversed(n.children))
        elif n.kind == "-":
            stack.extend(((n.children[1], -w), (n.children[0], w)))
        elif n.kind == "neg":
            stack.append((n.children[0], -w))
        elif n.kind in ("*", "/"):
            # Only distribute a literal constant, exactly.
            try:
                a = _constant(n.children[1], state)
                a = a if n.kind == "*" else _div(Fraction(1), a, state)
                stack.append((n.children[0], _mul(w, a, state)))
            except Refuse:
                if n.kind == "/":
                    yield w, n
                    continue
                try:
                    a = _constant(n.children[0], state)
                    stack.append((n.children[1], _mul(w, a, state)))
                except Refuse:
                    yield w, n
        else:
            yield w, n


@_metered
def _linear(x, state):
    if x.kind == "var":
        return {x.value: Fraction(1)}, Fraction(0)
    if x.kind == "const":
        return {}, x.value
    if x.kind in ("+", "-", "neg"):
        terms, constant = {}, Fraction(0)
        for i, c in enumerate(x.children):
            s = Fraction(-1 if x.kind == "neg" or (x.kind == "-" and i == 1) else 1)
            a, b = _linear(c, state)
            constant = _add(constant, _mul(s, b, state), state)
            for j, v in a.items():
                terms[j] = _add(terms.get(j, Fraction(0)), _mul(s, v, state), state)
        return {j: a for j, a in terms.items() if a}, constant
    if x.kind in ("*", "/"):
        try:
            w = _constant(x.children[1], state)
            if x.kind == "/":
                w = _div(Fraction(1), w, state)
            a, b = _linear(x.children[0], state)
        except Refuse:
            if x.kind == "/":
                raise
            w = _constant(x.children[0], state)
            a, b = _linear(x.children[1], state)
        return {j: _mul(w, v, state) for j, v in a.items()}, _mul(w, b, state)
    raise Refuse("not literal affine")


def _key(x):
    return x.identity


def _sqrt_base(x):
    if x.kind == "sqrt":
        return x.children[0]
    if x.kind == "**" and x.children[1].kind == "const" and x.children[1].value == Fraction(1, 2):
        return x.children[0]
    raise Refuse("not a literal square root")


@_metered
def _poly(x, radius, state):
    if _key(x) == _key(radius):
        return {2: Fraction(1)}
    try:
        if _key(_sqrt_base(x)) == _key(radius):
            return {1: Fraction(1)}
    except Refuse:
        pass
    if x.kind == "const":
        return {0: x.value}
    if x.kind in ("+", "-", "neg"):
        result = {}
        for i, c in enumerate(x.children):
            s = Fraction(-1 if x.kind == "neg" or (x.kind == "-" and i == 1) else 1)
            for j, v in _poly(c, radius, state).items():
                result[j] = _add(result.get(j, Fraction(0)), _mul(s, v, state), state)
        return result
    if x.kind == "*":
        result = {0: Fraction(1)}
        for c in x.children:
            result = _polymul(result, _poly(c, radius, state), state)
        return result
    raise Refuse("not a literal radial polynomial")


def _polymul(a, b, state):
    out = {}
    for i, v in a.items():
        for j, w in b.items():
            if i + j > 2:
                raise Refuse("radial degree")
            out[i + j] = _add(out.get(i + j, Fraction(0)), _mul(v, w, state), state)
    return out


@dataclasses.dataclass
class Radial:
    constant: Fraction
    linear: dict
    atoms: list
    columns: tuple
    box: tuple
    sense: object = None
    layout: tuple = ()
    expression: object = None
    error: object = None
    inputs: tuple = ()


def capture_radial(model, state):
    """Exact literal profile identities; a failed capture has no solver effects."""
    if model._objective is None:
        return None
    from discopt._relax.model_utils import flat_variable_bounds

    lb, ub = flat_variable_bounds(model)
    expr = _literal(model._objective.expression, state)
    constant, linear, atoms = Fraction(0), {}, {}
    for scale, term in _terms(expr, state):
        try:
            a, b = _linear(term, state)
            constant = _add(constant, _mul(scale, b, state), state)
            for j, w in a.items():
                linear[j] = _add(linear.get(j, Fraction(0)), _mul(scale, w, state), state)
            continue
        except Refuse:
            pass
        factors = _factors(term, state)
        exps = [c for c in factors if c.kind == "exp"]
        if len(exps) != 1:
            raise Refuse("radial exponential factor")
        expnode = exps[0]
        arg = _factors(expnode.children[0], state)
        roots, coefficient = [], Fraction(1)
        for c in arg:
            try:
                coefficient = _mul(coefficient, _constant(c, state), state)
            except Refuse:
                roots.append(c)
        if len(roots) != 1 or coefficient >= 0:
            raise Refuse("radial exponential argument")
        radius, a = _sqrt_base(roots[0]), -coefficient
        polynomial = {0: Fraction(1)}
        for c in factors:
            if c is not expnode:
                polynomial = _polymul(polynomial, _poly(c, radius, state), state)
        w = polynomial.get(0, Fraction(0))
        if not w or polynomial.get(1, Fraction(0)) != _mul(w, a, state):
            raise Refuse("literal centre cancellation identity")
        b = _div(polynomial.get(2, Fraction(0)), w, state)
        if b < 0:
            raise Refuse("negative profile quadratic")
        components = []
        for d, component in _terms(radius, state):
            try:
                if _constant(component, state) == 0:
                    continue
            except Refuse:
                pass
            fs = _factors(component, state)
            squares = []
            for c in fs:
                if c.kind == "**" and c.children[1].kind == "const" and c.children[1].value == 2:
                    squares.append(c.children[0])
                else:
                    d = _mul(d, _constant(c, state), state)
            if len(squares) != 1 or d < 0:
                raise Refuse("radius is not a nonnegative sum of affine squares")
            coeffs, offset = _linear(squares[0], state)
            if d:
                components.append((d, tuple(sorted(coeffs.items())), offset))
        key = a, b, tuple(components)
        atoms[key] = _add(atoms.get(key, Fraction(0)), _mul(scale, w, state), state)
    atoms = [(w, *key) for key, w in atoms.items() if w]
    columns = tuple(
        sorted(
            {j for _, _, _, cs in atoms for _, row, _ in cs for j, v in row if v}
            | {j for j, v in linear.items() if v}
        )
    )
    if not atoms or not 1 <= len(columns) <= 2:
        raise Refuse("radial input dimension")
    box = tuple((float(lb[j]), float(ub[j])) for j in columns)
    if not all(math.isfinite(lower) and math.isfinite(u) and lower <= u for lower, u in box):
        raise Refuse("radial bounds")
    if not any(lb[j] < ub[j] for j in columns):
        raise Refuse("fixed objective inputs")
    if not any(row for _, _, _, cs in atoms for d, row, _ in cs if d):
        raise Refuse("constant radial sum")
    sign = -1 if model._objective.sense.value == "maximize" else 1
    return Radial(
        constant * sign,
        {j: v * sign for j, v in linear.items()},
        [(w * sign, a, b, cs) for w, a, b, cs in atoms],
        columns,
        box,
        model._objective.sense,
        tuple((id(v), v._index, v.size, tuple(v.shape)) for v in model._variables),
        expr,
    )


def _charge_components(state, count):
    # Reserve the entire walk before starting it, including centre verification.
    if state.components + count > min(state.component_limit, state.component_stop):
        raise Refuse("radial component cap")
    state.components += count


def _radial_data(radial, state):
    """Precompute exact radius matrices and an outward Hessian Lipschitz bound."""
    columns = radial.columns
    data, lam = [], iv(0)
    for w, a, b, components in radial.atoms:
        _charge_components(state, len(components))
        matrix = [[Fraction(0) for _ in columns] for _ in columns]
        converted = []
        for d, row, offset in components:
            row = dict(row)
            u = tuple(row.get(j, Fraction(0)) for j in columns)
            for j in range(len(columns)):
                for k in range(len(columns)):
                    v = _mul(d, _mul(u[j], u[k], state), state)
                    matrix[j][k] = _add(matrix[j][k], v, state)
            converted.append((iv(d), tuple(iv(v) for v in u), iv(offset), d, u, offset))
        # A diagonal radius matrix admits max(diagonal); otherwise trace bounds
        # its largest eigenvalue. Offsets do not enter this operator norm.
        sigma2 = (
            max(matrix[j][j] for j in range(len(columns)))
            if all(
                matrix[j][k] == 0
                for j in range(len(columns))
                for k in range(len(columns))
                if j != k
            )
            else _add(matrix[0][0], matrix[1][1], state)
        )
        aa = _mul(a, a, state)
        coefficient = _add(
            _mul(
                _mul(Fraction(5), a, state),
                abs(_add(aa, -_mul(Fraction(3), b, state), state)),
                state,
            ),
            _mul(_mul(Fraction(7), a, state), b, state),
            state,
        )
        lam = lam + iv(abs(w)) * iv(sigma2).sqrt().power(3) * iv(coefficient)
        data.append((iv(w), iv(a), iv(b), [[iv(v) for v in row] for row in matrix], converted))
    return data, lam


def _coefficients(radial, data, midpoint, state):
    n = len(midpoint)
    if state.atoms + len(data) > min(_ATOM_BUDGET, state.atom_limit, state.atom_stop):
        raise Refuse("radial atom cap")
    _charge_components(state, 2 * sum(len(atom[4]) for atom in data))
    state.atoms += len(data)
    m = tuple(iv(x) for x in midpoint)
    value = iv(radial.constant)
    gradient = [iv(radial.linear.get(j, Fraction(0))) for j in radial.columns]
    hessian = [[iv(0) for _ in range(n)] for _ in range(n)]
    for j, col in enumerate(radial.columns):
        value = value + iv(radial.linear.get(col, Fraction(0))) * m[j]
    for w, a, b, matrix, components in data:
        radius2, z = iv(0), [iv(0) for _ in range(n)]
        for d, u, offset, *_ in components:
            y = offset
            for j in range(n):
                y = y + u[j] * m[j]
            radius2 = radius2 + d * y.square()
            for j in range(n):
                z[j] = z[j] + d * u[j] * y
        if radius2.lo == 0:
            # Only exact zero authorizes the limiting formula. A tiny positive
            # radius is never snapped to its centre.
            zero = True
            for _, _, _, d, u, offset in components:
                y = offset
                for j in range(n):
                    y = _add(y, _mul(u[j], midpoint[j], state), state)
                if d and y:
                    zero = False
                    break
            if not zero:
                raise Refuse("unseparated positive radius")
            val, p, pr = iv(1), 2 * b - a * a, None
        else:
            r = radius2.sqrt()
            exponential = (-a * r).exp()
            val = (1 + a * r + b * radius2) * exponential
            p = (2 * b - a * a - a * b * r) * exponential
            pr = (a * (a * a - 3 * b) + a * a * b * r) * exponential / r
        value = value + w * val
        for j in range(n):
            gradient[j] = gradient[j] + w * p * z[j]
            for k in range(n):
                entry = p * matrix[j][k]
                if pr is not None:
                    entry = entry + pr * z[j] * z[k]
                hessian[j][k] = hessian[j][k] + w * entry
    return value, gradient, hessian


def quadratic_minimum(v, g, H, rho, state):
    """Exact face enumeration, including singular Hessians and zero widths."""
    n, candidates = len(g), []
    for face in itertools.product((-1, 0, 1), repeat=n):
        free = [j for j in range(n) if face[j] == 0 and rho[j] != 0]
        fixed = [j for j in range(n) if j not in free]
        x = [rho[j] * face[j] for j in range(n)]
        rhs = [-g[j] for j in free]
        for i, j in enumerate(free):
            for k in fixed:
                rhs[i] = _add(rhs[i], -_mul(H[j][k], x[k], state), state)
        if len(free) == 1:
            j = free[0]
            if H[j][j] == 0:
                continue
            x[j] = _div(rhs[0], H[j][j], state)
        elif len(free) == 2:
            j, k = free
            det = _add(_mul(H[j][j], H[k][k], state), -_mul(H[j][k], H[k][j], state), state)
            if det == 0:
                continue
            x[j] = _div(
                _add(_mul(rhs[0], H[k][k], state), -_mul(rhs[1], H[j][k], state), state), det, state
            )
            x[k] = _div(
                _add(_mul(rhs[1], H[j][j], state), -_mul(rhs[0], H[k][j], state), state), det, state
            )
        if any(abs(x[j]) > rho[j] for j in free):
            continue
        q = v
        for j in range(n):
            q = _add(q, _mul(g[j], x[j], state), state)
            for k in range(n):
                h = _mul(H[j][k], _mul(x[j], x[k], state), state)
                q = _add(q, _div(h, Fraction(2), state), state)
        candidates.append(q)
    return min(candidates)


def _entry_error(enclosure, proposal):
    difference = enclosure - iv(proposal)
    return IV(Decimal(0), max(difference.lo.copy_abs(), difference.hi.copy_abs()))


def _cell(radial, data, lam, lo, hi, state):
    midpoint = tuple((Fraction(lower) + Fraction(u)) / 2 for lower, u in zip(lo, hi))
    rho = tuple((Fraction(u) - Fraction(lower)) / 2 for lower, u in zip(lo, hi))
    value, gradient, hessian = _coefficients(radial, data, midpoint, state)

    def propose(v):
        lower, u = v.floats()
        return _q(lower * 0.5 + u * 0.5, state)

    v = propose(value)
    g = [propose(a) for a in gradient]
    H = [[propose(a) for a in row] for row in hessian]
    if len(g) == 2:
        H[0][1] = H[1][0] = _div(_add(H[0][1], H[1][0], state), Fraction(2), state)
    error = _entry_error(value, v)
    for j in range(len(g)):
        error = error + _entry_error(gradient[j], g[j]) * iv(rho[j])
        for k in range(len(g)):
            error = error + _entry_error(hessian[j][k], H[j][k]) * iv(rho[j]) * iv(rho[k]) / 2
    radius2 = sum((iv(x).square() for x in rho), iv(0))
    error = error + lam * radius2.sqrt().power(3) / 6
    bound = iv(quadratic_minimum(v, g, H, rho, state)) - error
    return bound.floats()[0], value.floats()[1]


@dataclasses.dataclass(frozen=True)
class RootCertificate:
    lower: float
    columns: tuple
    box: tuple
    leaves: int
    inputs: tuple = ()

    def contains(self, lb, ub):
        """Whether every input's accepted box lies inside the one certified."""
        return _accepted_inside(self.inputs, lb, ub)


def _accepted_inside(inputs, lb, ub):
    if not inputs:
        return False
    try:
        return all(
            lb[j] <= ub[j] and lower <= _accepted(lb[j], -1) and _accepted(ub[j], 1) <= u
            for j, (lower, u) in inputs
        )
    except Refuse:
        return False


# The tape allowance covers POUNCE 0.14.0's objective value path. The
# separate libm premise applies to exp and the square-root lowering.
_U = _UP.power(Decimal(2), -53)
_TINY = _UP.power(Decimal(2), -1074)
_LIBM = _UP.multiply(8, _U)
_HUGE = Decimal("1e300")
_SCALE = Decimal(2**700)


def _evaluation_platform(model):
    """Require the tape and arithmetic covered by the allowance."""
    from discopt._tape_nlp_evaluator import cached_tape_evaluator, tape_backend_requested
    from discopt.solvers._float_environment import glibc_version, standard_float_environment

    if glibc_version() not in ("2.34", "2.39") or not standard_float_environment():
        raise Refuse("unverified objective evaluation platform")
    if model._objective_expression() is not model._objective.expression:
        raise Refuse("objective evaluator outside the premise")
    try:
        native = cached_tape_evaluator(model) if tape_backend_requested() else None
    except Exception as exc:
        raise Refuse("objective evaluator outside the premise") from exc
    if native is None or getattr(native._pounce, "__version__", None) != "0.14.0":
        raise Refuse("objective evaluator outside the premise")


def _gamma(k):
    # gamma_k = k u / (1 - k u), bounded above for k u < 1e-6.
    if k >= 2**30:
        raise Refuse("evaluation operation count")
    return _UP.multiply(_UP.multiply(Decimal(k), _U), Decimal("1.000001"))


def _magnitude(a):
    return max(a.lo.copy_abs(), a.hi.copy_abs())


def _spread(a):
    """max(|c|, 1/|c|) over a nonzero constant's enclosure, rounded outward."""
    least = min(a.lo.copy_abs(), a.hi.copy_abs())
    return max(_magnitude(a), _UP.divide(1, least))


def evaluation_error(model, radial, state):
    """An upper bound on |native value - real value| of the literal objective.

    The bound holds at every point of ``radial.box`` for the captured columns and
    the accepted box of every other occurring variable. It follows the rules of
    the numerical-safety chapter: each operation adds its rounding error to the
    propagated operand errors. Unsupported operations and unbounded inputs refuse.
    """
    _evaluation_platform(model)
    if any(int(v.size) != 1 for v in model._variables):
        raise Refuse("array variables in objective evaluation")
    from discopt._relax.model_utils import flat_variable_bounds

    lb, ub = flat_variable_bounds(model)
    box = {j: b for j, b in zip(radial.columns, radial.box)}
    memo, scale = {}, {}
    tiny = _TINY
    # Shared subexpressions can be expanded when lowered or split into
    # separate tapes. Count occurrences, not distinct nodes.
    occurrences, stack = {}, [(radial.expression, False)]
    while stack:
        n, ready = stack.pop()
        if n.identity in occurrences:
            continue
        if not ready:
            state.visit()
            stack.append((n, True))
            stack.extend((c, False) for c in n.children)
            continue
        count = 1 + sum(occurrences[c.identity][0] for c in n.children)
        depth = 1 + max((occurrences[c.identity][1] for c in n.children), default=0)
        if count > 2**22:
            raise Refuse("expanded objective size")
        occurrences[n.identity] = count, depth
    # An expanded subtree has at most one arithmetic operation per node
    # except for the square-root selector, summed operands and final scaling.
    # Retain the depth multiplier in the subtree allowances.
    levels = occurrences[radial.expression.identity][1] + 1

    def rewritten(node):
        return occurrences[node.identity][0] * levels

    def leaves(x, kind):
        # Flatten nested sums (with signs) or products into one n-ary operation.
        out, stack = [], [(x, 1)]
        while stack:
            state.visit()
            n, sign = stack.pop()
            if kind == "+" and n.kind in ("+", "-", "neg"):
                for i, c in enumerate(n.children):
                    flip = n.kind == "neg" or (n.kind == "-" and i == 1)
                    stack.append((c, -sign if flip else sign))
            elif kind == "*" and n.kind == "*":
                stack.extend((c, 1) for c in n.children)
            else:
                out.append((n, sign))
            if len(out) + len(stack) > 4096:
                raise Refuse("evaluation operand count")
        return out

    def squares(q):
        """For q = sum d_i y_i^2 with constants d_i >= 0, a bound on the error of
        sqrt(q) by Minkowski's inequality, or None for another argument.

        The tape computes q' = sum d_i y_i'^2 (1 + t_i) with |y_i' - y_i| <= e_i
        and |t_i| <= rel, so |sqrt(q') - sqrt(q)| <= sqrt(sum d_i e_i^2)
        + rel * sqrt(sum d_i (|y_i| + e_i)^2), plus the underflow of the squares.
        This avoids the sqrt(e) charge at a kernel centre.
        """
        parts = []
        for n, sign in leaves(q, "+"):
            if sign < 0:
                return None
            factors = [f for f, _ in leaves(n, "*")] if n.kind == "*" else [n]
            squared = [
                f for f in factors
                if f.kind == "**" and f.children[1].kind == "const" and f.children[1].value == 2
            ]
            if len(squared) != 1 or any(f.kind != "const" for f in factors if f is not squared[0]):
                return None
            d, weight = Fraction(1), Decimal(1)
            for f in factors:
                if f is not squared[0]:
                    d *= f.value
                    if f.value:
                        weight = _UP.multiply(weight, _spread(IV.point(f.value)))
            if d < 0:
                return None
            parts.append((IV.point(d).hi, weight, squared[0].children[0]))
        if not parts:
            return None
        errors, sizes, under = Decimal(0), Decimal(0), Decimal(0)
        for d, weight, base in parts:
            a, e = walk(base)
            m = _UP.add(_magnitude(a), e)
            errors = _UP.add(errors, _UP.multiply(d, _UP.multiply(e, e)))
            sizes = _UP.add(sizes, _UP.multiply(d, _UP.multiply(m, m)))
            # An underflowed square or partial product is later scaled by the
            # remaining constant factors, in any order: at most the product of
            # max(|c|, 1/|c|) over them, times max(1, m^2), per injection.
            under = _UP.add(
                under, _UP.multiply(weight, max(Decimal(1), _UP.multiply(m, m)))
            )
        rel = _UP.add(_gamma(rewritten(q)), _UP.multiply(2, _LIBM))
        under = _UP.multiply(_UP.multiply(under, rewritten(q)), _TINY)
        return _UP.add(
            _UP.add(_NEAR.next_plus(_NEAR.sqrt(errors)), _NEAR.next_plus(_NEAR.sqrt(under))),
            _UP.multiply(rel, _NEAR.next_plus(_NEAR.sqrt(sizes))),
        )

    def walk(x):
        if x.identity in memo:
            return memo[x.identity]
        state.visit()
        if x.kind == "const":
            value, err = IV.point(x.value), Decimal(0)
        elif x.kind == "var":
            j = x.value
            if j not in box:
                if not (math.isfinite(lb[j]) and math.isfinite(ub[j])):
                    raise Refuse("unbounded evaluation input")
                box[j] = (_accepted(lb[j], -1), _accepted(ub[j], 1))
            value, err = IV(dec(box[j][0]), dec(box[j][1])), Decimal(0)
        elif x.kind in ("+", "-", "neg"):
            terms = leaves(x, "+")
            value, err, total = iv(0), Decimal(0), Decimal(0)
            for n, sign in terms:
                a, e = walk(n)
                value = value + (a if sign > 0 else -a)
                err = _UP.add(err, e)
                total = _UP.add(total, _UP.add(_magnitude(a), e))
            ops = len(terms) - 1
            if total > _HUGE:
                raise Refuse("partial sum overflow")
            err = _UP.add(
                err, _UP.add(_UP.multiply(_gamma(rewritten(x)), total), _UP.multiply(ops, tiny))
            )
        elif x.kind == "*":
            factors = leaves(x, "*")
            value, exact, rounded, carry = iv(1), Decimal(1), Decimal(1), Decimal(1)
            for n, _ in factors:
                a, e = walk(n)
                value = value * a
                m = _magnitude(a)
                exact = _DN.multiply(exact, m)
                rounded = _UP.multiply(rounded, _UP.add(m, e))
                carry = _UP.multiply(carry, max(Decimal(1), _UP.add(m, e)))
            ops = len(factors) - 1
            # No partial product, in any order, may leave the finite range.
            if carry > _HUGE:
                raise Refuse("partial product overflow")
            # An underflow term of one multiplication is scaled by the factors
            # multiplied after it, in whatever order; carry bounds that scale.
            amplified = _UP.multiply(_UP.multiply(ops, tiny), carry)
            err = _UP.subtract(
                _UP.multiply(_UP.add(1, _gamma(rewritten(x))), _UP.add(rounded, amplified)), exact
            )
        elif x.kind == "/":
            (a, ea), (b, eb) = walk(x.children[0]), walk(x.children[1])
            least = min(b.lo.copy_abs(), b.hi.copy_abs())
            if b.lo <= 0 <= b.hi or least <= eb:
                raise Refuse("unresolved evaluation denominator")
            if _UP.divide(1, _DN.subtract(least, eb)) > _HUGE:
                raise Refuse("reciprocal overflow")
            value = a / b
            below = _DN.subtract(least, eb)
            # Inside a summand the tape divides directly. Reserve two
            # roundings here, with the reciprocal and quotient in range.
            err = _UP.add(
                _UP.divide(_UP.add(ea, _UP.divide(_UP.multiply(_magnitude(a), eb), least)), below),
                _UP.add(
                    _UP.divide(_UP.multiply(_UP.multiply(3, _U), _UP.add(_magnitude(a), ea)),
                               below),
                    _UP.multiply(2, tiny),
                ),
            )
        elif x.kind == "**" and x.children[1].kind == "const" and x.children[1].value == 2:
            a, e = walk(x.children[0])
            value, m = a.square(), _magnitude(a)
            rounded = _UP.multiply(_UP.add(m, e), _UP.add(m, e))
            err = _UP.add(
                _UP.subtract(_UP.multiply(_UP.add(1, _LIBM), rounded), _DN.multiply(m, m)), tiny
            )
        elif x.kind == "sqrt" or (
            x.kind == "**"
            and x.children[1].kind == "const"
            and x.children[1].value == Fraction(1, 2)
        ):
            a, e = walk(x.children[0])
            value = a.sqrt()
            low = _DN.subtract(a.lo, e)
            spread = _NEAR.next_plus(_NEAR.sqrt(e))
            if low > 0:
                root = _NEAR.next_minus(_NEAR.sqrt(low))
                spread = min(spread, _UP.divide(e, _DN.multiply(2, root)))
            radius = squares(x.children[0])
            if radius is not None:
                spread = min(spread, radius)
            top = _NEAR.next_plus(_NEAR.sqrt(_UP.add(a.hi, e)))
            err = _UP.add(spread, _UP.add(_UP.multiply(_LIBM, top), tiny))
        elif x.kind == "exp":
            a, e = walk(x.children[0])
            value = a.exp()
            top = _NEAR.next_plus(_NEAR.exp(a.hi))
            grow = _UP.subtract(_NEAR.next_plus(_NEAR.exp(e)), 1)
            spread = _UP.multiply(top, grow)
            err = _UP.add(
                spread, _UP.add(_UP.multiply(_LIBM, _UP.add(top, spread)), _UP.multiply(8, tiny))
            )
        else:
            raise Refuse("unsupported objective evaluation")
        if not (value.lo.is_finite() and value.hi.is_finite() and err.is_finite()):
            raise Refuse("nonfinite objective evaluation")
        if _UP.add(_magnitude(value), err) > _HUGE:
            raise Refuse("objective evaluation overflow")
        # Carry a separate underflow charge through each opaque subtree.
        # Each injection can be amplified by the remaining factors.
        if x.kind == "const":
            k = _spread(value) if x.value else Decimal(1)
        elif x.kind == "*":
            k = Decimal(1)
            for n, _ in factors:
                k = _UP.multiply(k, scale[n.identity])
        elif x.kind in ("+", "-", "neg"):
            k = max(scale[n.identity] for n, _ in terms)
        elif x.kind == "/":
            k = _UP.multiply(scale[x.children[0].identity], scale[x.children[1].identity])
        else:
            k = max(Decimal(1), _UP.add(_magnitude(value), err))
        if k > _SCALE:
            raise Refuse("evaluation scale")
        err = _UP.add(err, _UP.multiply(_UP.multiply(rewritten(x), _TINY), k))
        memo[x.identity] = value, err
        scale[x.identity] = k
        return value, err

    # POUNCE splits only from the objective root, through signed sums and
    # literal scales. Sharing can stop the split at any intermediate node.
    # Expand all such paths for a bound that also covers hybrids of splitting
    # and keeping a subtree opaque. Exact algebra assigns each terminal its
    # path's weight. Each rounding in the prefix contributes per-term relative
    # factors and possibly an additive underflow error.
    mass = propagated = range_mass = Decimal(0)
    max_carry = Decimal(1)
    stack = [(radial.expression, Decimal(1), Decimal(1))]
    while stack:
        state.visit()
        x, weight, carry = stack.pop()
        if x.kind in ("+", "-", "neg"):
            stack.extend((child, weight, carry) for child in x.children)
            continue
        # The split recognizes a literal coefficient, even when all operands
        # also qualify as constants. Inside a terminal the tape keeps arithmetic
        # operators and only flattens additive chains.
        child = coefficient = None
        if x.kind == "*":
            a, b = x.children
            if a.kind == "const":
                coefficient, child = a, b
            elif b.kind == "const":
                coefficient, child = b, a
        elif x.kind == "/" and x.children[1].kind == "const" and x.children[1].value:
            child, coefficient = x.children
        if coefficient is not None:
            exact = IV.point(abs(coefficient.value))
            if x.kind == "/":
                exact = iv(1) / exact
            if exact.hi:
                carry = _UP.multiply(carry, _spread(exact))
            if carry > _SCALE:
                raise Refuse("split objective evaluation scale")
            stack.append((child, _UP.multiply(weight, exact.hi), carry))
            continue
        a, e = walk(x)
        magnitude = _UP.add(_magnitude(a), e)
        mass = _UP.add(mass, _UP.multiply(weight, magnitude))
        propagated = _UP.add(propagated, _UP.multiply(weight, e))
        # Any partial product of nonzero scales is between 1/carry and carry.
        # This keeps coefficient folding normal and bounds all data-dependent
        # partial sums and products (including subtrees kept by sharing).
        range_mass = _UP.add(range_mass, _UP.multiply(carry, max(Decimal(1), magnitude)))
        max_carry = max(max_carry, carry)
        if range_mass > _HUGE:
            raise Refuse("split objective partial sum or product overflow")

    # At most one scale operation per visited prefix node, one materialized
    # scale and one sum per entry, and the final adds of the zero offsets.
    ops = 3 * occurrences[radial.expression.identity][0] + 3
    # A cached tape may have folded its normal coefficients in a directed
    # mode. Each of those roundings has relative error at most 2u.
    gamma = _gamma(2 * ops)
    under = _UP.multiply(_UP.multiply(ops, tiny), max_carry)
    radial.inputs = tuple(sorted(box.items()))
    return _UP.add(
        propagated,
        _UP.add(_UP.multiply(gamma, mass), _UP.multiply(_UP.add(1, gamma), under)),
    )


def _root(heap, radial):
    """The cover's least leaf, minus the native objective evaluation error."""
    if radial.error is None:
        raise Refuse("unpaid objective evaluation")
    lower = (iv(heap[0][0]) - IV(radial.error, radial.error)).floats()[0]
    return RootCertificate(lower, radial.columns, radial.box, len(heap), radial.inputs)


def prepare_radial(model, deadline=None, *, solve_seconds=None):
    """Read-only capture before any native canonicalization, under shared caps."""
    if recentred(model):
        return
    state = _STATE.get()
    if state is None or model._objective is None or is_lifted():
        return
    start = time.perf_counter()
    state.deadline = deadline
    if solve_seconds is not None and state.radial_seconds is None:
        state.radial_seconds = solve_seconds

    try:
        from discopt._relax.model_utils import flat_variable_bounds

        lb, ub = flat_variable_bounds(model)
        old = state.radial_cache.get(id(model._objective.expression))
        if old is not None:
            _, _, captured, _ = old
            layout = tuple((id(v), v._index, v.size, tuple(v.shape)) for v in model._variables)
            if (
                captured.sense is model._objective.sense
                and captured.layout == layout
                and _accepted_inside(captured.inputs, lb, ub)
            ):
                return
            # A stale capture, its progress and its certificate are discarded
            # before recapture, so a failed recapture leaves none of them.
            key = id(model._objective.expression)
            state.radial_cache.pop(key, None)
            state.radial_progress.pop(key, None)
            state.radial_finished.discard(key)
        # A deliberately cheap structural subgate: at most two nonfixed model
        # variables. No traversal of a large high-dimensional objective.
        if not 1 <= int(np.count_nonzero(lb != ub)) <= 2:
            return
        state.check()
        radial = capture_radial(model, state)
        seconds = state.radial_seconds if state.radial_seconds is not None else 60
        short = min(_RADIAL_SHORT_ATOMS, (2 * _RADIAL_SHORT_LEAVES - 1) * len(radial.atoms),
                    max(_RADIAL_FIRST, int(_RADIAL_SHORT_ATOMS * seconds / 60)))
        state.atom_limit = int(min(_ATOM_BUDGET, max(_RADIAL_FIRST, short) +
            _RADIAL_ATOMS_PER_SECOND * max(0, seconds - _RADIAL_NATIVE_RESERVE)))
        state.component_limit = max(_RADIAL_COMPONENT_FIRST, 4 * state.atom_limit)
        # A useful first pass must afford preprocessing and a parent with both
        # children. Otherwise retain the ordinary model and native relaxation.
        state.applicable = True
        component_count = sum(len(atom[3]) for atom in radial.atoms)
        if 3 * len(radial.atoms) > _RADIAL_FIRST or 7 * component_count > _RADIAL_COMPONENT_FIRST:
            return
        # Cover every coordinate the native bound checks accept, and the native
        # evaluation error of the literal objective over that box.
        radial.box = tuple((_accepted(lower, -1), _accepted(u, 1)) for lower, u in radial.box)
        radial.error = evaluation_error(model, radial, state)
        state.radial_progress.pop(id(model._objective.expression), None)
        state.radial_finished.discard(id(model._objective.expression))
        state.radial_cache[id(model._objective.expression)] = (
            model._objective.expression,
            tuple(model._variables),
            radial,
            None,
        )
        state.applicable = True
    except (Refuse, DecimalException, OverflowError, RecursionError):
        pass
    finally:
        state.seconds += time.perf_counter() - start


def _timed(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        state = _STATE.get()
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            if state is not None:
                state.seconds += time.perf_counter() - start

    return wrapped


@_timed
def root_certificate(model, lb, ub, deadline=None, *, refine=False):
    if recentred(model):
        return None
    state = _STATE.get()
    if state is None or model._objective is None or is_lifted():
        return None
    capture = state.radial_cache.get(id(model._objective.expression))
    if capture is None:
        return None
    try:
        # A cached certificate is used only while its premise still holds.
        _evaluation_platform(model)
    except Refuse:
        return None
    expr, variables, radial, cached = capture
    if radial.sense is not model._objective.sense or radial.layout != tuple(
        (id(v), v._index, v.size, tuple(v.shape)) for v in model._variables
    ):
        return None
    if (
        expr is not model._objective.expression
        or len(variables) != len(model._variables)
        or any(a is not b for a, b in zip(variables, model._variables))
    ):
        return None
    if cached is not None and not refine:
        return cached if cached.contains(lb, ub) else None
    if cached is not None and state.atom_limit - state.atoms < 2 * len(radial.atoms):
        return cached if cached.contains(lb, ub) else None
    state.atom_stop = min(
        state.atom_limit, state.atoms + (_RADIAL_STEP if refine else _RADIAL_FIRST)
    )
    state.component_stop = min(state.component_limit, state.components +
        (_RADIAL_COMPONENT_SHORT if refine else _RADIAL_COMPONENT_FIRST))
    completed = cached
    progress = state.radial_progress.get(id(expr))
    try:
        state.check(deadline)
        if progress is None:
            data, lam = _radial_data(radial, state)
            lo, hi = tuple(lower for lower, _ in radial.box), tuple(u for _, u in radial.box)
            bound, best = _cell(radial, data, lam, lo, hi, state)
            heap, serial = [(bound, 0, lo, hi)], 0
        else:
            data, lam, lo, hi, heap, serial, best = progress
        while len(heap) < 4096:
            completed = _root(heap, radial)
            if best - heap[0][0] <= 1e-4 * max(1.0, abs(best)):
                break
            state.check(deadline)
            old, _, lower, u = heap[0]
            dim = max(range(len(lower)), key=lambda j: (u[j] - lower[j]) / (hi[j] - lo[j]))
            m = lower[dim] * 0.5 + u[dim] * 0.5
            if not lower[dim] < m < u[dim]:
                break
            h1, l2 = list(u), list(lower)
            h1[dim] = l2[dim] = m
            # Keep the parent until BOTH children finish. Interrupted second
            # children are charged, and the complete parent cover is retained.
            b1, v1 = _cell(radial, data, lam, lower, tuple(h1), state)
            b2, v2 = _cell(radial, data, lam, tuple(l2), u, state)
            heapq.heappop(heap)
            serial += 1
            heapq.heappush(heap, (max(old, b1), serial, lower, tuple(h1)))
            serial += 1
            heapq.heappush(heap, (max(old, b2), serial, tuple(l2), u))
            best = min(best, v1, v2)
        completed = _root(heap, radial)
    except (Refuse, DecimalException, OverflowError, RecursionError):
        pass
    if "heap" in locals():
        state.radial_progress[id(expr)] = data, lam, lo, hi, heap, serial, best
        completed = _root(heap, radial)
    if completed is not None and completed.contains(lb, ub):
        state.radial_cache[id(expr)] = expr, variables, radial, completed
        return completed
    return None


@_timed
def keep_literal_objective(model):
    """Preserve a certified source model; no transfer through rounded lifts."""
    if recentred(model):
        return False
    state = _STATE.get()
    search = _RADIAL_SEARCH.get()
    if (
        state is None or search is None or search.starts is None
        or model._objective is None or is_lifted()
    ):
        return False
    capture = state.radial_cache.get(id(model._objective.expression))
    if capture is None or capture[3] is None:
        return False
    try:
        _evaluation_platform(model)
    except Refuse:
        return False
    expr, variables, radial, certificate = capture
    if radial.sense is not model._objective.sense or radial.layout != tuple(
        (id(v), v._index, v.size, tuple(v.shape)) for v in model._variables
    ):
        return False
    if (
        expr is not model._objective.expression
        or len(variables) != len(model._variables)
        or any(a is not b for a, b in zip(variables, model._variables))
    ):
        return False
    from discopt._relax.model_utils import flat_variable_bounds

    lb, ub = flat_variable_bounds(model)
    if not certificate.contains(lb, ub):
        return False
    bound = -certificate.lower if radial.sense.value == "maximize" else certificate.lower
    kept = not starts_beat(model, search.starts, bound)
    if kept:
        state.acted = True
    return kept


def _install_radial_seed(model, tree, lower, search):
    if search.starts is None:
        return False
    seed = seed_feature_bound("composite", model, tree, lower, starts=search.starts)
    if seed is None:
        return False
    search.seed = seed
    search.lower = lower
    _STATE.get().acted = True
    return True


def seed_radial_root(model, lb, ub, tree, deadline):
    search = _RADIAL_SEARCH.get()
    if search is None:
        return
    certificate = root_certificate(model, lb, ub, deadline)
    if certificate is not None:
        _install_radial_seed(model, tree, certificate.lower, search)


def refine_after_root(model, lb, ub, tree, deadline):
    """Continue a captured cover only while native search needs a bound.

    A failed child may consume atom work without enlarging the complete cover.
    Such an unchanged cover must stop the tier, rather than retrying the same
    arithmetic refusal until the solve deadline.
    """
    state = _STATE.get()
    search = _RADIAL_SEARCH.get()
    if (
        search is None or search.seed is None or search.refinement_refused or search.seed.crossed
        or model._objective is None or is_lifted() or tree.is_finished()
    ):
        return
    key = id(model._objective.expression)
    if key in state.radial_finished:
        return
    previous = root_certificate(model, lb, ub, deadline)
    if previous is None:
        return
    while not tree.is_finished():
        certificate = root_certificate(model, lb, ub, deadline, refine=True)
        if certificate is None:
            state.radial_finished.add(key)
            return
        if certificate.lower > search.lower and not _install_radial_seed(
            model, tree, certificate.lower, search
        ):
            search.refinement_refused = True
            return
        if certificate.leaves <= previous.leaves:
            state.radial_finished.add(key)
            return
        previous = certificate
