"""Bounded, additive finite-image graphs. Source rows/objective are never rewritten.

Canonical auxiliary choices describe nearest integers, not the raw near-integer
source coordinates. Each image carries source-row and integrality displacement.
All generated rows are planned before a new Model is created.
"""

from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction as Q

from discopt.constants import DEFAULT_VARIABLE_BOUND
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Expression,
    FunctionCall,
    Model,
    UnaryOp,
    Variable,
    VarType,
    carry_builder_objective,
    carry_validation_guards,
)
from discopt.mpec import carry_complementarities
from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL, INT_TOL

_WORK = 1 << 18
_ENTRIES = 4096
_BITS = 4096
# The broad Python incumbent path uses 1e-4; the strict validator can only narrow it.
_ROW_TOL = max(ABS_TOL, 1e-4)
_EPS = Q(1, 1 << 52)
# Largest admitted ratio of another stored coefficient to a graph output's
# coefficient in one generated row (see _Plan.amplified).
_AMPLIFICATION = 2


class _Decline(Exception):
    pass


class _Budget(_Decline):
    pass


@dataclass
class _Affine:
    constant: Q
    terms: dict[int, Q]
    # Absolute expansion before cancellation, for evaluator/relative-row bounds.
    magnitude: Q
    magnitudes: dict[int, Q]
    operations: int = 0


@dataclass
class _Image:
    argument: Expression
    values: tuple[Q, ...]
    radius: Q
    bits: tuple[int, ...] | None = None
    base: bool = False
    # Number of distinct values. An encoded image lists one entry per
    # selector, so bits with equal coefficients repeat a value.
    distinct: int = 0


@dataclass
class _Row:
    terms: dict[int, Q]
    lower: Q | None
    upper: Q | None
    block: int | None = None  # id of the root expression of the planning block


def _owned(method):
    # Tag every row planned inside a block with the block's root expression.
    @functools.wraps(method)
    def wrapper(self, e, *args, **kwargs):
        previous = self.current
        self.current = id(e)
        try:
            return method(self, e, *args, **kwargs)
        finally:
            self.current = previous

    return wrapper


def _q(x) -> Q:
    v = float(x)
    if not math.isfinite(v) or (v and not 2.0**-200 <= abs(v) <= 2.0**200):
        raise _Decline
    return Q(v)


def _up(q: Q) -> float:
    v = float(q)
    if not math.isfinite(v):
        raise _Decline
    if Q(v) < q:
        v = math.nextafter(v, math.inf)
    return v


def _down(q: Q) -> float:
    return -_up(-q)


def _sqrt(q: Q, upper: bool) -> Q:
    if q < 0:
        raise _Decline
    f = math.sqrt(float(q))
    for _ in range(4):
        r = Q(f)
        if (r * r >= q) if upper else (r * r <= q):
            return r
        f = math.nextafter(f, math.inf if upper else -math.inf)
    raise _Decline


def _function_exact(kind: str, lo: Q, hi: Q, exponent: int = 1) -> tuple[Q, Q]:
    if kind == "sqrt":
        return _sqrt(lo, False), _sqrt(hi, True)
    if kind == "reciprocal":
        if lo <= 0 <= hi:
            raise _Decline
        return min(1 / lo, 1 / hi), max(1 / lo, 1 / hi)
    if kind in ("log", "exp"):
        if kind == "log" and lo <= 0:
            raise _Decline
        # Decimal ln/exp are correctly rounded; adjacent decimals enclose both
        # the exact rational input conversion and the correctly rounded output.
        with localcontext() as c:
            c.prec = 80
            a = Decimal(lo.numerator) / Decimal(lo.denominator)
            b = Decimal(hi.numerator) / Decimal(hi.denominator)
            a, b = a.next_minus(), b.next_plus()
            f = (lambda x: x.ln()) if kind == "log" else (lambda x: x.exp())
            lo_value, u = f(a).next_minus(), f(b).next_plus()
            if not lo_value.is_finite() or not u.is_finite():
                raise _Decline
            return Q(lo_value), Q(u)
    if kind == "power" and -16 <= exponent <= 16:
        if exponent < 0 and lo <= 0 <= hi:
            raise _Decline
        vals = [lo**exponent, hi**exponent]
        if exponent > 0 and exponent % 2 == 0 and lo <= 0 <= hi:
            vals.append(Q(0))
        return min(vals), max(vals)
    raise _Decline


def _function(kind: str, lo: Q, hi: Q, exponent: int = 1) -> tuple[Q, Q]:
    lower, upper = _function_exact(kind, lo, hi, exponent)
    # Export the interval outward now: shared dyadic endpoints also prevent
    # least-common-denominator growth when assembling many table entries.
    return Q(_down(lower)), Q(_up(upper))


def _gamma(n: int) -> Q:
    neps = n * _EPS
    if n < 0 or neps >= 1:
        raise _Decline
    return neps / (1 - neps)


def _scale(magnitude: Q, product: bool = False) -> Q:
    # Hygiene, not a validity premise. The extra power of two accounts for the
    # fact that INT_TOL exceeds ABS_TOL in Discopt's defaults.
    m = max(Q(1), abs(magnitude))
    if product:
        m *= max(Q(1), Q(INT_TOL) / Q(ABS_TOL))
    s = Q(2) ** max(0, math.ceil(math.log2(float(m))))
    if s < m:
        s *= 2
    if s > 2**100:
        raise _Decline
    return s


class _Plan:
    def __init__(self, model: Model, refused: frozenset[int] = frozenset(), work: int = 0):
        self.source = model
        self.refused = refused
        self.current: int | None = None
        self.outputs: set[int] = set()
        self.vars = list(model._variables)
        if any(v.size != 1 or v.shape != () for v in self.vars):
            raise _Decline
        self.ids = {id(v): i for i, v in enumerate(self.vars)}
        # Work already charged by earlier rounds of the same attempt.
        self.work = work
        self.memory = 0
        self.depth = 0
        self.charge(512 * len(self.vars))
        self.tick(len(self.vars))
        self.linked_images: set[int] = set()
        self.affines: dict[int, _Affine | None] = {}
        self.rows: list[_Row] = []
        self.specs: list[tuple[float, float, bool]] = []
        self.graphs: list[tuple[int, Expression, Q, Q]] = []
        self.copies: dict[int, int] = {}
        self.partitions: dict[tuple, list[int]] = {}
        self.images: dict[int, _Image | None] = {}
        self.binary_cache: dict[int, bool] = {}
        self.groups: list[tuple[frozenset[int], bool]] = []
        self.definitions: dict[int, list[_Affine]] = {}
        self.bound: dict[int, Q] = {}
        self.blocks = 0
        self.root_edges = []
        self.acted_nodes: set[int] = set()
        self.source_atoms: list[Expression] = []
        self.links: list[Expression] = []
        self.entries = 0
        self.seen: set[tuple[int, int]] = set()
        self.intervals: dict[tuple[int, bool], tuple[Q, Q]] = {}

    def tick(self, amount: int = 1):
        self.work += amount
        if self.work > _WORK:
            raise _Budget

    def function(self, kind: str, lo: Q, hi: Q, exponent: int = 1):
        self.tick(200 if kind in ("log", "exp") else 1)
        return _function(kind, lo, hi, exponent)

    def summands(self, root: Expression, *, require_affine: bool = False):
        """Flatten +/- DAGs once, preserving signs, multiplicity and roundoff.

        Shared sums are visited once; expanded multiplicity is bounded before
        propagating it, so a small doubling DAG cannot overflow error counts.
        """
        order, seen, pending = [], set(), [(root, False)]
        while pending:
            e, done = pending.pop()
            if done:
                order.append(e)
            elif id(e) not in seen:
                self.tick()
                seen.add(id(e))
                if require_affine and not (type(e) is BinaryOp and e.op in ("+", "-")):
                    if self.affine(e) is None:
                        return None
                self.charge(512)
                pending.append((e, True))
                if type(e) is BinaryOp and e.op in ("+", "-"):
                    pending.extend(((e.right, False), (e.left, False)))
        weights, counts = {id(root): 1}, {id(root): 1}
        leaves, operations = [], 0
        for e in reversed(order):
            w, count = weights[id(e)], counts[id(e)]
            if type(e) is BinaryOp and e.op in ("+", "-"):
                operations += count
                if operations > _WORK:
                    raise _Decline
                for child, sign in ((e.left, 1), (e.right, 1 if e.op == "+" else -1)):
                    j = id(child)
                    weights[j] = weights.get(j, 0) + sign * w
                    counts[j] = counts.get(j, 0) + count
            else:
                leaves.append((e, w, count))
        return leaves, operations

    def charge(self, amount: int):
        self.memory += amount
        if self.memory > 64 * (1 << 20):
            raise _Budget

    def guard(self, a: _Affine) -> _Affine:
        if a.operations > _WORK or a.operations < 0:
            raise _Decline
        self.tick(len(a.terms) + 1)
        for v in (a.constant, a.magnitude, *a.terms.values(), *a.magnitudes.values()):
            if max(v.numerator.bit_length(), v.denominator.bit_length()) > _BITS:
                raise _Decline
        return a

    def affine(self, e: Expression) -> _Affine | None:
        self.depth += 1
        try:
            if self.depth > 128:
                raise _Decline
            return self._affine(e)
        finally:
            self.depth -= 1

    def _affine(self, e: Expression) -> _Affine | None:
        self.tick()
        if id(e) in self.affines:
            return self.affines[id(e)]
        a = None
        if type(e) is Constant and e.value.shape == ():
            c = _q(e.value)
            a = _Affine(c, {}, abs(c), {})
        elif type(e) is Variable and id(e) in self.ids:
            j = self.ids[id(e)]
            a = _Affine(Q(0), {j: Q(1)}, Q(0), {j: Q(1)})
        elif type(e) is UnaryOp and e.op == "neg":
            b = self.affine(e.operand)
            if b is not None:
                a = _Affine(
                    -b.constant,
                    {j: -v for j, v in b.terms.items()},
                    b.magnitude,
                    dict(b.magnitudes),
                    b.operations + 1,
                )
        elif type(e) is BinaryOp and e.op in ("+", "-"):
            result = self.summands(e, require_affine=True)
            if result is not None:
                leaves, operations = result
                a = _Affine(Q(0), {}, Q(0), {}, operations)
                for leaf, weight, count in leaves:
                    b = self.affines[id(leaf)]
                    a.constant += weight * b.constant
                    a.magnitude += count * b.magnitude
                    a.operations += count * b.operations
                    for j, v in b.terms.items():
                        a.terms[j] = a.terms.get(j, Q(0)) + weight * v
                    for j, v in b.magnitudes.items():
                        a.magnitudes[j] = a.magnitudes.get(j, Q(0)) + count * v
                a.terms = {j: v for j, v in a.terms.items() if v}
        elif type(e) is BinaryOp and e.op == "*":
            b, c = self.affine(e.left), self.affine(e.right)
            if b is not None and c is not None and (not b.terms or not c.terms):
                if b.terms:
                    b, c = c, b
                if b.magnitudes:
                    # Algebraic cancellation does not make a floating scalar
                    # independent of its source variables.
                    raise _Decline
                a = _Affine(
                    b.constant * c.constant,
                    {j: b.constant * v for j, v in c.terms.items()},
                    b.magnitude * c.magnitude,
                    {j: b.magnitude * v for j, v in c.magnitudes.items()},
                    b.operations + c.operations + 1,
                )
        if a is not None:
            a = self.guard(a)
        self.charge(256 + (2048 * (len(a.terms) + len(a.magnitudes)) if a is not None else 0))
        self.affines[id(e)] = a
        return a

    def quadratic(self, e: Expression, cache: dict[int, int | None]) -> int | None:
        self.depth += 1
        try:
            if self.depth > 128:
                raise _Decline
            self.tick()
            if id(e) in cache:
                return cache[id(e)]
            degree = None
            if type(e) is Constant and e.value.shape == ():
                degree = 0
            elif type(e) is Variable:
                degree = 1
            elif type(e) is UnaryOp and e.op == "neg":
                degree = self.quadratic(e.operand, cache)
            elif type(e) is BinaryOp and e.op in ("+", "-"):
                # Signs and expanded multiplicities cannot establish a quadratic
                # degree. Traverse unique sum nodes without assembling weights,
                # and stop as soon as the certificate is impossible.
                degree, pending, seen = 0, [e], set()
                while pending:
                    node = pending.pop()
                    if id(node) in seen:
                        continue
                    seen.add(id(node))
                    self.tick()
                    self.charge(128)
                    if type(node) is BinaryOp and node.op in ("+", "-"):
                        pending.extend((node.right, node.left))
                    else:
                        d = self.quadratic(node, cache)
                        if d is None:
                            degree = None
                            break
                        degree = max(degree, d)
                        if degree > 2:
                            break
            elif type(e) is BinaryOp:
                a, b = self.quadratic(e.left, cache), self.quadratic(e.right, cache)
                if a is not None and b is not None:
                    if e.op in ("+", "-"):
                        degree = max(a, b)
                    elif e.op == "*":
                        degree = min(3, a + b)
                    elif e.op == "/" and type(e.right) is Constant and _q(e.right.value):
                        degree = a
                    elif e.op == "**" and type(e.right) is Constant:
                        power = float(e.right.value)
                        if power >= 0 and power.is_integer():
                            degree = min(3, a * int(power))
            self.charge(128)
            cache[id(e)] = degree
            return degree
        finally:
            self.depth -= 1

    def native_quadratic(self) -> bool:
        cache: dict[int, int | None] = {}
        self.tick(len(self.source._constraints) + 1)
        self.charge(128 * len(self.source._constraints))
        if any(type(c) is not Constraint for c in self.source._constraints):
            raise _Decline
        expressions = [c.body for c in self.source._constraints]
        if self.source._objective is not None:
            expressions.append(self.source._objective.expression)
        return bool(expressions) and all(
            (d := self.quadratic(e, cache)) is not None and d <= 2 for e in expressions
        )

    def bounds(self, j: int) -> tuple[Q, Q]:
        v = self.vars[j]
        # The native default-bound sentinel denotes an unbounded side, even
        # though its storage is finite. It cannot certify a product range.
        if max(abs(float(v.lb)), abs(float(v.ub))) >= DEFAULT_VARIABLE_BOUND:
            raise _Decline
        lo, hi = _q(v.lb), _q(v.ub)
        # Include the broad native variable-bound acceptance rule.
        margin = Q(ABS_TOL) + Q(BOUND_REL_TOL) * max(Q(1), abs(lo), abs(hi))
        return lo - margin, hi + margin

    def binary(self, j: int) -> bool:
        if j in self.binary_cache:
            return self.binary_cache[j]
        v = self.vars[j]
        ok = False
        if v.var_type in (VarType.BINARY, VarType.INTEGER):
            try:
                lo, hi = self.bounds(j)
                ok = math.ceil(lo - Q(INT_TOL)) == 0 and math.floor(hi + Q(INT_TOL)) == 1
            except _Budget:
                raise
            except _Decline:
                pass
        self.binary_cache[j] = ok
        return ok

    def magnitude(self, j: int) -> Q:
        if j in self.bound:
            return self.bound[j]
        lo, hi = self.bounds(j)
        return max(abs(lo), abs(hi))

    def coefficient(self, a: _Affine) -> Q:
        # The broad source checker licenses at most tol times the absolute
        # expression expansion. gamma covers all supported scalar arithmetic.
        n = 2 * a.operations + len(a.terms) + 2
        g = _gamma(n)
        return 2 * Q(_ROW_TOL) + 4 * g

    def index_rows(self):
        for c in self.source._constraints:
            self.tick()
            if type(c) is not Constraint:
                raise _Decline
            a = self.affine(c.body)
            if a is None or not a.terms:
                continue
            if c.rhs != 0:
                raise _Decline
            if all(self.binary(j) for j in a.terms):
                coef = set(a.terms.values())
                if len(coef) == 1:
                    v = next(iter(coef))
                    sign = -1 if v < 0 else 1
                    side = -a.constant * sign
                    v = abs(v)
                    upper = (c.sense in ("<=", "==") and sign == 1) or (
                        c.sense in (">=", "==") and sign == -1
                    )
                    if upper and side == v:
                        mag = a.magnitude + sum(
                            t * self.magnitude(j) for j, t in a.magnitudes.items()
                        )
                        rho = self.coefficient(a) * max(Q(1), mag)
                        if v * (1 - len(a.terms) * Q(INT_TOL)) > rho:
                            self.groups.append((frozenset(a.terms), c.sense == "=="))
            if c.sense == "==":
                nonbinary = [j for j in a.terms if not self.binary(j)]
                if len(nonbinary) == 1:
                    self.definitions.setdefault(nonbinary[0], []).append(a)

    def encoded(self, e: Expression, a: _Affine) -> _Image | None:
        self.tick(len(a.terms) + 1)
        bs = frozenset(a.terms)
        if not bs or not all(self.binary(j) for j in bs):
            return None
        self.tick(len(self.groups) * (len(bs) + 1))
        groups = [(g, eo) for g, eo in self.groups if bs <= g]
        if len(bs) == 1:
            groups.append((bs, False))
        if not groups:
            return None
        g, eo = min(groups, key=lambda v: (len(v[0]), tuple(sorted(v[0])), not v[1]))
        bits = tuple(sorted(bs))
        base = not (eo and bs == g)
        vals = ([a.constant] if base else []) + [a.constant + a.terms[j] for j in bits]
        delta = sum(abs(v) * Q(INT_TOL) for v in a.terms.values())
        return _Image(e, tuple(vals), delta, bits, base)

    def image(self, e: Expression) -> _Image | None:
        if id(e) in self.images:
            return self.images[id(e)]
        self.tick()
        candidates = []
        a = self.affine(e)
        if a is not None:
            direct = self.encoded(e, a)
            if direct is not None:
                candidates.append(direct)
            if a.terms and all(
                self.vars[j].var_type in (VarType.BINARY, VarType.INTEGER) for j in a.terms
            ):
                values = {a.constant}
                delta = Q(0)
                try:
                    for j, c in sorted(a.terms.items()):
                        lo, hi = self.bounds(j)
                        lo_value = math.ceil(lo - Q(INT_TOL))
                        u = math.floor(hi + Q(INT_TOL))
                        if (
                            u < lo_value
                            or u - lo_value >= _ENTRIES
                            or len(values) * (u - lo_value + 1) > _WORK - self.work
                        ):
                            raise _Decline
                        self.tick(len(values) * (u - lo_value + 1))
                        next_values = set()
                        for v in values:
                            for k in range(lo_value, u + 1):
                                next_values.add(v + c * k)
                                if len(next_values) > _ENTRIES:
                                    raise _Decline
                        values = next_values
                        if len(values) > _ENTRIES:
                            raise _Decline
                        delta += abs(c) * Q(INT_TOL)
                    candidates.append(_Image(e, tuple(sorted(values)), delta))
                except _Budget:
                    raise
                except _Decline:
                    pass
        if type(e) is Variable and id(e) in self.ids:
            j = self.ids[id(e)]
            for row in self.definitions.get(j, []):
                alpha = row.terms[j]
                other = {k: v for k, v in row.terms.items() if k != j}
                b = _Affine(
                    -row.constant / alpha, {k: -v / alpha for k, v in other.items()}, Q(0), {}
                )
                im = self.encoded(e, b)
                if im is None:
                    continue
                rest = row.magnitude + sum(
                    v * self.magnitude(k) for k, v in row.magnitudes.items() if k != j
                )
                natural = abs(row.constant) + sum(
                    abs(v) * self.magnitude(k) for k, v in other.items()
                )
                kappa = self.coefficient(row)
                denom = abs(alpha) - kappa * row.magnitudes.get(j, Q(0))
                if denom <= 0:
                    continue
                ub = (natural + kappa * max(Q(1), rest)) / denom
                if ub > 2**100:
                    continue
                rho = kappa * (max(Q(1), rest) + row.magnitudes.get(j, Q(0)) * ub)
                im.radius += rho / abs(alpha)
                self.bound[j] = max(self.bound.get(j, Q(0)), ub)
                candidates.append(im)
        im = min(candidates, key=lambda v: (len(v.values), v.bits is None)) if candidates else None
        if im is not None:
            # Conversion and direct-expression arithmetic, not checker tolerance.
            mag = max(Q(1), max(map(abs, im.values)))
            if a is not None and a.operations:
                envelope = a.magnitude + sum(c * self.magnitude(j) for j, c in a.magnitudes.items())
                n = 2 * a.operations + len(a.terms) + 2
                im.radius += _gamma(n) * envelope
            im.radius += Q(128) * _EPS * mag
            if im.radius < 0:
                raise _Decline
            if im.radius > mag:
                im = None
        if im is not None:
            self.tick(len(im.values))
            im.distinct = len(set(im.values))
        self.images[id(e)] = im
        return im

    def newvar(self, lo: Q, hi: Q, binary: bool = False) -> int:
        self.tick()
        if len(self.specs) >= 16384 or (binary and sum(x[2] for x in self.specs) >= 4096):
            raise _Decline
        if not lo <= hi or max(abs(lo), abs(hi)) > 2**100:
            raise _Decline
        j = len(self.vars) + len(self.specs)
        self.charge(1024)
        self.specs.append((_down(lo), _up(hi), binary))
        self.bound[j] = max(abs(lo), abs(hi))
        return j

    def row(self, terms: dict[int, Q], lo: Q | None = None, hi: Q | None = None):
        if lo is not None and hi is not None and lo > hi:
            raise _Decline
        terms = {j: Q(v) for j, v in terms.items() if v}
        self.tick(len(terms) + 1)
        if len(self.rows) >= 65536:
            raise _Decline
        scale = _scale(max((abs(a) for a in terms.values()), default=Q(1)))
        # Keep generated-column coefficient ratios below the native scale warning.
        # The full grid movement is paid in the row sides.
        grid = 1 << 24
        prepared = {}
        movement = Q(0)
        for j, a in terms.items():
            normalized = a / scale
            stored = Q(0)
            if abs(normalized) < Q(32, 10**9):
                if j < len(self.vars) and not (
                    math.isfinite(float(self.vars[j].lb))
                    and math.isfinite(float(self.vars[j].ub))
                    and max(abs(float(self.vars[j].lb)), abs(float(self.vars[j].ub)))
                    < DEFAULT_VARIABLE_BOUND
                ):
                    raise _Decline
            else:
                positive = abs(normalized) * grid
                rounded = (2 * positive.numerator + positive.denominator) // (
                    2 * positive.denominator
                )
                stored = Q(rounded if normalized > 0 else -rounded, grid)
            movement += abs(stored - normalized) * self.magnitude(j)
            if max(movement.numerator.bit_length(), movement.denominator.bit_length()) > _BITS:
                raise _Decline
            if stored:
                prepared[j] = stored * grid
        divisor = math.gcd(*(abs(a.numerator) for a in prepared.values())) or 1
        factor = Q(grid, divisor)
        prepared = {j: a / divisor for j, a in prepared.items()}
        mag = Q(0)
        for j, a in prepared.items():
            mag += abs(a) * self.magnitude(j)
            if max(mag.numerator.bit_length(), mag.denominator.bit_length()) > _BITS:
                raise _Decline
        if mag > 2**60:
            raise _Decline
        error = movement * factor + Q(128 * (len(prepared) + 2)) * _EPS * max(Q(1), mag)
        self.charge(2048 * (len(prepared) + 1))
        row = _Row(
            prepared,
            None if lo is None else lo / scale * factor - error,
            None if hi is None else hi / scale * factor + error,
            self.current,
        )
        for value in (error, row.lower, row.upper):
            if (
                value is not None
                and max(value.numerator.bit_length(), value.denominator.bit_length()) > _BITS
            ):
                raise _Decline
        self.rows.append(row)

    def choices(self, im: _Image) -> list[int]:
        key = (im.bits, im.base) if im.bits is not None else ("image", id(im.argument))
        if id(im.argument) in self.linked_images:
            return self.partitions[key]
        self.entries += len(im.values)
        if self.entries > _ENTRIES:
            raise _Decline
        ps = []
        if key in self.partitions:
            ps = self.partitions[key]
        elif im.bits is not None:
            for j in im.bits:
                if j not in self.copies:
                    q = self.newvar(Q(0), Q(1), True)
                    self.copies[j] = q
                    self.row({j: Q(1), q: Q(-1)}, -Q(INT_TOL), Q(INT_TOL))
                ps.append(self.copies[j])
            if im.base:
                ps.insert(0, self.newvar(Q(0), Q(1), True))
        else:
            ps = [self.newvar(Q(0), Q(1), True) for _ in im.values]
        self.row({p: Q(1) for p in ps}, Q(1), Q(1))
        a = self.affine(im.argument)
        if a is not None:
            terms = dict(a.terms)
            const = a.constant
        else:
            raise _Decline
        for p, v in zip(ps, im.values):
            terms[p] = terms.get(p, Q(0)) - v
        self.row(terms, -im.radius - const, im.radius - const)
        self.partitions[key] = ps
        self.linked_images.add(id(im.argument))
        return ps

    def graph(self, e: Expression, lo: Q, hi: Q, scale: Q) -> int:
        if lo > hi or 1 / scale < Q(32, 10**9):
            raise _Decline
        pad = Q(256) * _EPS * max(Q(1), abs(lo / scale), abs(hi / scale))
        h = self.newvar(lo / scale - pad, hi / scale + pad)
        self.outputs.add(h)
        a = self.affine(e)
        if a is not None:
            envelope = a.magnitude + sum(v * self.magnitude(j) for j, v in a.magnitudes.items())
            n = 2 * a.operations + len(a.terms) + 2
            error = _gamma(n) * envelope
            terms = {j: -v for j, v in a.terms.items()}
            terms[h] = scale
            self.row(terms, a.constant - scale * pad - error, a.constant + scale * pad + error)
        else:
            self.graphs.append((h, e, scale, pad))
            self.source_atoms.append(e)
        return h

    @_owned
    def univariate(
        self,
        e: Expression,
        arg: Expression,
        kind: str,
        exponent: int = 1,
        factor: Q = Q(1),
        direction: int = 0,
    ) -> bool:
        im = self.image(arg)
        if im is None or im.distinct < 2:
            return False
        # Preserve native convex occurrences: an added graph equality would
        # hide their specialized proof route without a missing envelope to fix.
        curvature = -1 if kind in ("sqrt", "log") else 1 if kind == "exp" else 0
        if kind in ("reciprocal", "power"):
            p = -1 if kind == "reciprocal" else exponent
            if min(im.values) - im.radius > 0:
                curvature = 1
            elif max(im.values) + im.radius < 0:
                curvature = 1 if p % 2 == 0 else -1
        if factor < 0:
            curvature = -curvature
        if direction and direction == curvature:
            return False
        try:
            bands = [self.function(kind, v - im.radius, v + im.radius, exponent) for v in im.values]
        except _Budget:
            raise
        except _Decline:
            return False
        bands = [
            (min(factor * lo_value, factor * u), max(factor * lo_value, factor * u))
            for lo_value, u in bands
        ]
        lo = min(v[0] for v in bands)
        hi = max(v[1] for v in bands)
        # A deterministic nontriviality test: some conditional interval is
        # strictly narrower than the complete output box after assembly padding.
        scale = _scale(max(abs(lo), abs(hi)))
        if not any(
            (a > lo or b < hi) and b - a < hi - lo - Q(1024) * _EPS * scale for a, b in bands
        ):
            return False
        ps = self.choices(im)
        h = self.graph(e, lo, hi, scale)
        lower = {h: Q(1)}
        upper = {h: Q(1)}
        for p, (lo_value, u) in zip(ps, bands):
            lower[p] = -lo_value / scale
            upper[p] = -u / scale
        self.row(lower, Q(0))
        self.row(upper, hi=Q(0))
        self.acted_nodes.add(id(e))
        self.blocks += 1
        return True

    def partition(self, ps: list[int], t: int, lo: Q, hi: Q) -> list[int]:
        if max(abs(lo), abs(hi)) * Q(INT_TOL) > Q(ABS_TOL):
            raise _Decline
        zs = []
        for p in ps:
            z = self.newvar(min(Q(0), lo), max(Q(0), hi))
            zs.append(z)
            self.row({z: Q(1), p: -lo}, Q(0))
            self.row({z: Q(1), p: -hi}, hi=Q(0))
        self.row({t: Q(-1), **{z: Q(1) for z in zs}}, Q(0), Q(0))
        return zs

    @_owned
    def root_product(self, e: Expression, arg: Expression) -> bool:
        if not (type(arg) is BinaryOp and arg.op == "*"):
            return False
        ia, ib = self.image(arg.left), self.image(arg.right)
        if ia is None or ib is None:
            return False
        roots = []
        errors = []
        for im in (ia, ib):
            rs = []
            err = Q(0)
            for v in im.values:
                if v - im.radius < 0:
                    return False
                a, b = math.isqrt(v.numerator), math.isqrt(v.denominator)
                if a * a != v.numerator or b * b != v.denominator:
                    return False
                r = Q(a, b)
                rs.append(r)
                lo_value, u = self.function("sqrt", v - im.radius, v + im.radius)
                err = max(err, r - lo_value, u - r)
            roots.append(rs)
            errors.append(err)
        # Minimize the number of products, deterministically.
        if len(ia.values) > len(ib.values):
            ia, ib = ib, ia
            roots.reverse()
            errors.reverse()
        ra, rb = roots
        ea, eb = errors
        A = _scale(max(ra))
        B = _scale(max(rb), True)
        pa, pb = self.choices(ia), self.choices(ib)
        t = self.newvar(min(rb) / B, max(rb) / B)
        self.row({t: Q(1), **{p: -r / B for p, r in zip(pb, rb)}}, Q(0), Q(0))
        zs = self.partition(pa, t, min(rb) / B, max(rb) / B)
        error = (max(ra) * eb + max(rb) * ea + ea * eb) / (A * B)
        hlo, hhi = self.function(
            "sqrt",
            (min(ia.values) - ia.radius) * (min(ib.values) - ib.radius),
            (max(ia.values) + ia.radius) * (max(ib.values) + ib.radius),
        )
        h = self.graph(e, hlo, hhi, A * B)
        self.row({h: Q(1), **{z: -r / A for z, r in zip(zs, ra)}}, -error, error)
        def key(im):
            a = self.affine(im.argument)
            return a.constant, tuple(sorted(a.terms.items()))
        self.charge(256)
        self.root_edges.append((key(ia), key(ib)))
        self.acted_nodes.add(id(e))
        self.blocks += 1
        return True

    def sparse_root_plan(self):
        # Paths and cycles have no branching carrier. Leave these root-only
        # interaction components on the native route rather than adding a
        # second selector/NLP representation of every edge.
        if not self.root_edges or len(self.root_edges) != self.blocks:
            return False
        self.tick(3 * len(self.root_edges))
        neighbors = {}
        for a, b in self.root_edges:
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
        return all(len(partners) <= 2 for partners in neighbors.values())

    def interval(self, e: Expression, accepted: bool = True) -> tuple[Q, Q]:
        key = (id(e), accepted)
        if key in self.intervals:
            return self.intervals[key]
        if type(e) is BinaryOp and e.op in ("+", "-"):
            pending = [(e, False)]
            while pending:
                node, done = pending.pop()
                nodekey = (id(node), accepted)
                if nodekey in self.intervals:
                    continue
                self.tick()
                if type(node) is BinaryOp and node.op in ("+", "-"):
                    if not done:
                        pending.extend(((node, True), (node.right, False), (node.left, False)))
                        continue
                    a, b = self.intervals[(id(node.left), accepted)]
                    c, d = self.intervals[(id(node.right), accepted)]
                    lo, hi = (a + c, b + d) if node.op == "+" else (a - d, b - c)
                    if accepted:
                        lo = Q(math.nextafter(_down(lo), -math.inf))
                        hi = Q(math.nextafter(_up(hi), math.inf))
                    self.intervals[nodekey] = lo, hi
                    self.charge(256)
                else:
                    self.intervals[nodekey] = self.interval(node, accepted)
            return self.intervals[key]
        self.depth += 1
        try:
            if self.depth > 128:
                raise _Decline
            lo, hi = self._interval(e, accepted)
            if accepted and type(e) not in (Variable, Constant, UnaryOp):
                if type(e) is FunctionCall:
                    pad = Q(256) * _EPS * max(Q(1), abs(lo), abs(hi))
                    lo, hi = lo - pad, hi + pad
                # Outward conversion plus one adjacent binary64 bounds a rounded
                # native arithmetic operation, including intermediate cancellation.
                lo = Q(math.nextafter(_down(lo), -math.inf))
                hi = Q(math.nextafter(_up(hi), math.inf))
            if (
                max(
                    lo.numerator.bit_length(),
                    lo.denominator.bit_length(),
                    hi.numerator.bit_length(),
                    hi.denominator.bit_length(),
                )
                > _BITS
            ):
                raise _Decline
            return lo, hi
        finally:
            self.depth -= 1

    def _interval(self, e: Expression, accepted: bool) -> tuple[Q, Q]:
        self.tick()
        if type(e) is Variable and id(e) in self.ids:
            j = self.ids[id(e)]
            if accepted:
                try:
                    return self.bounds(j)
                except _Budget:
                    raise
                except _Decline:
                    im = self.image(e)
                    if im is None:
                        raise
                    return min(im.values) - im.radius, max(im.values) + im.radius
            return _q(e.lb), _q(e.ub)
        if type(e) is Constant and e.value.shape == ():
            c = _q(e.value)
            return c, c
        if type(e) is UnaryOp and e.op == "neg":
            lo_value, u = self.interval(e.operand, accepted)
            return -u, -lo_value
        if type(e) is BinaryOp and e.op in ("+", "-", "*", "/"):
            lo_value, u = self.interval(e.left, accepted)
            a, b = self.interval(e.right, accepted)
            if e.op == "+":
                return lo_value + a, u + b
            if e.op == "-":
                return lo_value - b, u - a
            if e.op == "/":
                if a <= 0 <= b:
                    raise _Decline
                vals = [lo_value / a, lo_value / b, u / a, u / b]
            else:
                vals = [lo_value * a, lo_value * b, u * a, u * b]
            return min(vals), max(vals)
        if type(e) is FunctionCall and len(e.args) == 1 and e.func_name in ("sqrt", "log", "exp"):
            lo_value, u = self.interval(e.args[0], accepted)
            return self.function(e.func_name, lo_value, u)
        raise _Decline

    @_owned
    def quotient(self, e: Expression) -> bool:
        im = self.image(e.right)
        if im is None or im.distinct < 2:
            return False
        try:
            nl, nu = self.interval(e.left)
            endpoints = []
            for v in im.values:
                lo_value, u = v - im.radius, v + im.radius
                if lo_value <= 0 <= u:
                    return False
                endpoints.extend([nl / lo_value, nl / u, nu / lo_value, nu / u])
        except _Budget:
            raise
        except _Decline:
            return False
        lo, hi = min(endpoints), max(endpoints)
        W = _scale(max(abs(lo), abs(hi)), True)
        S = _scale(max(map(abs, im.values)))
        ps = self.choices(im)
        w = self.graph(e, lo, hi, W)
        zs = self.partition(ps, w, lo / W, hi / W)
        row = {z: v / S for z, v in zip(zs, im.values)}
        if type(e.left) is Constant:
            rhs = _q(e.left.value) / (W * S)
        else:
            n = self.graph(e.left, nl, nu, W)
            row[n] = -1 / S
            rhs = Q(0)
        error = im.radius * max(abs(lo), abs(hi)) / (W * S)
        self.row(row, rhs - error, rhs + error)
        self.acted_nodes.add(id(e))
        self.blocks += 1
        return True

    @_owned
    def product(self, e: Expression) -> bool:
        if not (type(e) is BinaryOp and e.op == "*"):
            return False
        candidates = []
        for finite, other in [(e.left, e.right), (e.right, e.left)]:
            kind = "identity"
            arg = finite
            if (
                type(finite) is FunctionCall
                and finite.func_name in ("sqrt", "log", "exp")
                and len(finite.args) == 1
            ):
                kind = finite.func_name
                arg = finite.args[0]
            # Scaling or adding a constant does not remove the native
            # single-binary product hull. Do not hide it in a graph equality
            # (a fast path of the two-value rule below).
            if kind == "identity":
                a = self.affine(arg)
                if a is not None and len(a.terms) == 1 and self.binary(next(iter(a.terms))):
                    continue
            im = self.image(arg)
            if im is None or im.distinct < 2:
                continue
            # Native polynomial handlers already cover ordinary integer boxes.
            # This product path requires an explicit binary choice encoding.
            # An identity product over at most two distinct values is the
            # McCormick envelope of the product on the image hull, which the
            # native relaxation already has; the block would add size only.
            if kind == "identity" and (im.bits is None or im.distinct <= 2):
                continue
            try:
                bands = [
                    (v - im.radius, v + im.radius)
                    if kind == "identity"
                    else self.function(kind, v - im.radius, v + im.radius)
                    for v in im.values
                ]
                lo_value, u = self.interval(other)
                nl, nu = self.interval(other, False)
            except _Budget:
                raise
            except _Decline:
                continue
            sign = 1
            if nu <= 0:
                sign = -1
                lo_value, u = -u, -lo_value
                nl, nu = -nu, -nl
            if nl < 0:
                continue
            candidates.append((len(im.values), im, other, bands, lo_value, u, sign))
        if not candidates:
            return False
        _, im, other, bands, lo_value, u, sign = min(candidates, key=lambda c: c[0])
        fl, fu = min(a for a, b in bands), max(b for a, b in bands)
        A = _scale(max(abs(fl), abs(fu)))
        T = _scale(max(abs(lo_value), abs(u)), True)
        vals = [fl * lo_value, fl * u, fu * lo_value, fu * u]
        hlo, hhi = min(vals), max(vals)
        ps = self.choices(im)
        if sign == -1:
            other = -other
        t = self.graph(other, lo_value, u, T)
        zs = self.partition(ps, t, lo_value / T, u / T)
        h = self.graph(e, min(sign * hlo, sign * hhi), max(sign * hlo, sign * hhi), A * T)
        lower = {h: Q(sign)}
        upper = {h: Q(sign)}
        for z, (a, b) in zip(zs, bands):
            lower[z] = -a / A
            upper[z] = -b / A
        # Accepted excursions below a nominal zero lower bound need only the
        # interval-width times the negative excursion, not refusal of all zeros.
        beta = max(Q(0), -lo_value)
        error = max(b - a for a, b in bands) * beta / (A * T)
        self.row(lower, -error)
        self.row(upper, hi=error)
        self.acted_nodes.add(id(e))
        self.blocks += 1
        return True

    def visit(self, e: Expression, direction: int = 0):
        self.depth += 1
        try:
            if self.depth > 128:
                raise _Decline
            self._visit(e, direction)
        finally:
            self.depth -= 1

    def _visit(self, e: Expression, direction: int):
        self.tick()
        key = (id(e), direction)
        if id(e) in self.acted_nodes or key in self.seen:
            return
        self.seen.add(key)
        if self.affine(e) is not None:
            return
        # Carry the convex/concave requirement through affine outer operations.
        # Unknown products/compositions and nonlinear equalities use direction 0.
        if type(e) is UnaryOp and e.op == "neg":
            self.visit(e.operand, -direction)
            return
        if type(e) is BinaryOp and e.op in ("+", "-"):
            leaves, _ = self.summands(e)
            for leaf, weight, _ in leaves:
                if weight:
                    self.visit(leaf, direction if weight > 0 else -direction)
            return
        if type(e) is BinaryOp and e.op == "*":
            for c, other in ((e.left, e.right), (e.right, e.left)):
                a = self.affine(c)
                if a is not None and not a.terms:
                    if a.magnitudes:
                        raise _Decline
                    if a.constant:
                        self.visit(other, direction if a.constant > 0 else -direction)
                    return
        if id(e) in self.refused:
            pass  # an amplifying block stays native; its children are still visited
        elif type(e) is FunctionCall and len(e.args) == 1 and e.func_name in ("sqrt", "log", "exp"):
            arg = e.args[0]
            try:
                if e.func_name == "sqrt" and self.root_product(e, arg):
                    return
                if self.univariate(e, arg, e.func_name, direction=direction):
                    return
            except _Budget:
                raise
            except _Decline:
                # Unsupported groups must not leave a partial plan. A failed
                # action abandons this whole bounded attempt, never a half block.
                raise
        elif (
            type(e) is BinaryOp
            and e.op == "**"
            and type(e.right) is Constant
            and e.right.value.shape == ()
        ):
            power = float(e.right.value)
            if power == 0.5:
                if self.root_product(e, e.left) or self.univariate(
                    e, e.left, "sqrt", direction=direction
                ):
                    return
            elif power < 0 and power.is_integer() and abs(power) <= 16:
                if self.univariate(e, e.left, "power", int(power), direction=direction):
                    return
        elif type(e) is BinaryOp and e.op == "*":
            if self.product(e):
                return
        elif type(e) is BinaryOp and e.op == "/":
            if type(e.left) is Constant and e.left.value.shape == ():
                factor = _q(e.left.value)
                if factor:
                    self.univariate(e, e.right, "reciprocal", factor=factor, direction=direction)
                return
            if self.quotient(e):
                return
        if type(e) is BinaryOp:
            self.visit(e.left)
            self.visit(e.right)
        elif type(e) is UnaryOp:
            self.visit(e.operand)
        elif type(e) is FunctionCall:
            for a in e.args:
                self.visit(a)

    def amplified(self) -> set[int | None]:
        """Blocks whose rows carry a graph output with a small relative coefficient.

        The ratio of the largest other coefficient to the output's coefficient
        bounds how far a tolerance-sized row movement moves the output, while
        the output's graph admits only a much smaller pad.
        """
        offending = set()
        for r in self.rows:
            self.tick(len(r.terms))
            for h in self.outputs.intersection(r.terms):
                other = max((abs(a) for j, a in r.terms.items() if j != h), default=Q(0))
                if other > _AMPLIFICATION * abs(r.terms[h]):
                    offending.add(r.block)
        return offending

    def install(self) -> Model:
        dst = Model(self.source.name)
        dst._variables = list(self.vars)
        dst._parameters = list(self.source._parameters)
        dst._rebuild_name_index()
        dst._objective = self.source._objective
        dst._constraints = list(self.source._constraints)
        names = {v.name for v in self.vars}
        added_names = []
        for i, (lo, hi, binary) in enumerate(self.specs):
            name = f"_finite_image_{i}"
            while name in names:
                name += "_"
            names.add(name)
            added_names.append(name)
            (dst.binary(name) if binary else dst.continuous(name, lb=lo, ub=hi))
        for r in self.rows:
            # A long left-associated sum can exceed the downstream compiler's
            # recursion limit even though the bounded source DAG is shallow.
            terms = [float(a) * dst._variables[j] for j, a in r.terms.items()]
            while len(terms) > 1:
                terms = [terms[k] + terms[k + 1] for k in range(0, len(terms) - 1, 2)] + (
                    terms[-1:] if len(terms) % 2 else []
                )
            expr = terms[0] if terms else Constant(0.0)
            if r.lower is not None:
                dst.subject_to(expr >= _down(r.lower))
            if r.upper is not None:
                dst.subject_to(expr <= _up(r.upper))
        for j, e, scale, pad in self.graphs:
            expr = float(scale) * dst._variables[j] - e
            dst.subject_to(expr >= -_up(scale * pad))
            dst.subject_to(expr <= _up(scale * pad))
            self.links.append(expr)
        carry_validation_guards(self.source, dst)
        carry_complementarities(self.source, dst, pass_name="finite images")
        carry_builder_objective(self.source, dst)
        # Use the existing result-projection context shared by expression lifts.
        from .factorable_reform import _LIFT_AUX_SINK

        sink = _LIFT_AUX_SINK.get()
        if sink is not None:
            sink.update(added_names)
        dst._finite_image_stats = {
            "blocks": self.blocks,
            "rows": len(self.rows),
            "graphs": len(self.graphs),
            "work": self.work,
            "atoms": self.source_atoms,
            "links": self.links,
        }
        return dst


def strengthen(model: Model, *, emit: bool = True, allowed: bool = True) -> Model:
    """Return an additive extension, or the identical input on bounded refusal.

    No model object is mutated during planning. The source constraints and
    objective retain their identity in the extension.
    """
    start = time.perf_counter()
    acted = False
    applicable = False
    try:
        if not allowed or getattr(model, "_builder", None) is not None:
            raise _Decline
        if any(
            getattr(model, a, None)
            for a in (
                "_decomp_stages",
                "_decomp_blocks",
                "_coupling_keys",
                "_block_labels_var",
                "_block_labels_con",
            )
        ):
            raise _Decline
        # Every nonconstant image certificate needs an explicit source
        # integer or binary variable, including carrier/packing certificates.
        variables = model._variables
        if len(variables) > _WORK or not any(
            v.var_type in (VarType.BINARY, VarType.INTEGER) for v in variables
        ):
            raise _Decline
        # Plan, then refuse every block whose rows amplify a graph output by
        # more than the limit and plan again without those blocks.
        # One work budget covers every round, including discarded plans.
        refused: frozenset[int] = frozenset()
        spent = 0
        for _round in range(8):
            p = _Plan(model, refused, spent)
            p.tick(len(variables))  # Charge the necessary-condition scan too.
            if p.native_quadratic():
                raise _Decline
            p.index_rows()
            if model._objective is not None:
                p.visit(
                    model._objective.expression,
                    1 if model._objective.sense.value == "minimize" else -1,
                )
            for c in model._constraints:
                p.visit(c.body, 1 if c.sense == "<=" else -1 if c.sense == ">=" else 0)
            offending = p.amplified()
            spent = p.work
            if None in offending:
                raise _Decline
            if not offending:
                break
            if offending <= refused:
                raise _Decline
            refused = refused | offending
        else:
            raise _Decline
        applicable = p.blocks > 0
        if applicable:
            if p.sparse_root_plan():
                raise _Decline
            result = p.install()
            acted = True
        else:
            result = model
    except (_Decline, DecimalException, OverflowError, ZeroDivisionError):
        result = model
    if emit:
        print(
            f"[feature] name=finite-log-images applicable={int(applicable)} "
            f"acted={int(acted)} seconds={time.perf_counter() - start:.6f}"
        )
    return result
