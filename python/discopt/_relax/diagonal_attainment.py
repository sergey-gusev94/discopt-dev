"""An exact structural reduction for finite exchangeable integer objectives.

If ``F(x) = sum(f(x_i)) + sum(H_j(sum(log(x_i))))`` and every ``H_j`` is
concave, Jensen gives ``F(x) >= sum(F(x_i, ..., x_i))/n``. Thus a diagonal
point minimizes F on an independent common domain. This module admits only
negative constant multiples of powers of a full positive variable product
as aggregate terms. It checks every source node, including zero-weight terms.

Decimal's correctly rounded ``ln`` and ``exp`` are widened by one decimal
ulp. All other arithmetic uses directed contexts; source float constants are
converted exactly. Overlapping intervals, unsupported expressions and budget
exhaustion decline without changing the model.

The bound is exact, not weakened by a tolerance allowance, so it is published
only as a proved optimum. The integer domain is the one Discopt accepts: when the
bound tolerance or integer rounding would admit an integer outside
``ceil(lb)..floor(ub)``, the method declines. The bound is lowered by a forward
bound on the native evaluator's rounding error over the box, so it also covers
the native objective at every accepted point (premise: native log, exp and pow
are within 4 ulps, checked at run time against the glibc versions whose tables
support it). The diagonal witness must pass the native check of the
original model. The outward-rounded objective and bound, and the native
objective at the witness and the bound, must differ by at most
``min(abs_gap_tolerance, 1e-9)``, compared exactly. A wider
pair declines: no other bound is published. The method runs before any search,
so the only possible incumbents are the known points: the caller's start points
and the point of the model's last solve. The method declines if one of them
prices below the published objective, which is at least the exact optimum, by
more than that gap, whether or not it is feasible.
"""

from __future__ import annotations

import functools
import math
import time
from collections import Counter
from dataclasses import dataclass
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DecimalException,
)
from fractions import Fraction

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    FunctionCall,
    Model,
    ObjectiveSense,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)
from discopt._tape_nlp_evaluator import TapeNLPEvaluator, make_evaluator
from discopt.solvers._gap import BOUND_INF
from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL, INT_TOL, verify_point

#: The largest objective gap a proved optimum may close with (PROTOCOL.md).
_CLOSING_GAP = Fraction(1, 10**9)


class _Decline(Exception):
    pass


@dataclass(frozen=True)
class DiagonalAttainment:
    """A proven unique original optimum with an enclosing objective interval."""

    value: int
    lower: float
    upper: float
    domain_size: int
    source_exponents: tuple[float, ...]


class _Intervals:
    def __init__(self):
        # Fixed exponent and precision bounds make a single elementary operation
        # bounded even when the source contains an extreme finite float.
        self.down = Context(prec=80, rounding=ROUND_FLOOR, Emin=-10000, Emax=10000)
        self.up = Context(prec=80, rounding=ROUND_CEILING, Emin=-10000, Emax=10000)
        self.near = Context(prec=80, rounding=ROUND_HALF_EVEN, Emin=-10000, Emax=10000)

    def add(self, a, b):
        return self.down.add(a[0], b[0]), self.up.add(a[1], b[1])

    @staticmethod
    def neg(a):
        # copy_negate does not round in the caller's ambient decimal context.
        return a[1].copy_negate(), a[0].copy_negate()

    def mul(self, a, b):
        pairs = [(x, y) for x in a for y in b]
        return (
            min(self.down.multiply(x, y) for x, y in pairs),
            max(self.up.multiply(x, y) for x, y in pairs),
        )

    def div(self, a, b):
        if b[0] <= 0 <= b[1]:
            raise _Decline
        pairs = [(x, y) for x in a for y in b]
        return (
            min(self.down.divide(x, y) for x, y in pairs),
            max(self.up.divide(x, y) for x, y in pairs),
        )

    def log(self, a):
        if a[0] <= 0:
            raise _Decline
        return (
            self.near.next_minus(self.near.ln(a[0])),
            self.near.next_plus(self.near.ln(a[1])),
        )

    def exp(self, a):
        if max(a[0].copy_abs(), a[1].copy_abs()) > 10000:
            raise _Decline
        return (
            self.near.next_minus(self.near.exp(a[0])),
            self.near.next_plus(self.near.exp(a[1])),
        )

    def power(self, a, exponent):
        if exponent == exponent.to_integral_value() and exponent.copy_abs() <= 1024:
            n = int(exponent)
            # Integer powers remain defined for negative bases. Squaring with
            # interval multiplication can overestimate across zero, but encloses.
            ans = (Decimal(1), Decimal(1))
            base = a
            k = abs(n)
            while k:
                if k & 1:
                    ans = self.mul(ans, base)
                k //= 2
                if k:
                    base = self.mul(base, base)
            return self.div((Decimal(1), Decimal(1)), ans) if n < 0 else ans
        if exponent.copy_abs() > 1024:
            raise _Decline
        return self.exp(self.mul(self.log(a), (exponent, exponent)))


def _finite_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise _Decline from None
    if not math.isfinite(value):
        raise _Decline
    return value


def _bound_margin(bound):
    """How far outside ``bound`` Discopt may still accept an integer.

    The verifier allows ``ABS_TOL + BOUND_REL_TOL * |bound|`` and the search rounds
    integer bounds with ``INT_TOL``. The sum exceeds the larger allowance by at
    least 1e-6, far above the verifier's float rounding for ``|bound| <= 1e6``.
    """
    return Fraction(ABS_TOL) + Fraction(BOUND_REL_TOL) * abs(Fraction(bound)) + Fraction(INT_TOL)


def _capture(model, deadline):
    if (
        type(model) is not Model
        or model._objective is None
        or model._objective.sense is not ObjectiveSense.MINIMIZE
        or model._constraints
        or not 2 <= len(model._variables) <= 64
    ):
        raise _Decline
    # These carry semantics that are not represented by _constraints/objective.
    for name in (
        "_parameters",
        "_builder_linear_blocks",
        "_complementarities",
        "_gdp_factory_disjunctions",
        "_gdp_factory_disjuncts",
        "_atan2_preconditions",
        "_piecewise_domains",
    ):
        if getattr(model, name, None):
            raise _Decline
    from discopt.solvers._publication import recentred

    if recentred(model):
        raise _Decline
    for name in ("_builder", "_builder_linear_objective", "_builder_quadratic_objective"):
        if getattr(model, name, None) is not None:
            raise _Decline
    if getattr(model._objective, "_is_placeholder", False) or model._num_builder_constraint_rows():
        raise _Decline

    variables = tuple(model._variables)
    if len({id(v) for v in variables}) != len(variables):
        raise _Decline
    positions = {id(v): i for i, v in enumerate(variables)}
    domain = None
    for v in variables:
        if type(v) is not Variable or v.shape != () or v.var_type is not VarType.INTEGER:
            raise _Decline
        lb, ub = _finite_float(v.lb), _finite_float(v.ub)
        lo, hi = math.ceil(lb), math.floor(ub)
        if not 1 <= lo <= hi <= 10**6 or hi - lo >= 64:
            raise _Decline
        # An integer just outside a bound may still be one Discopt accepts.
        below, above = Fraction(lb) - (lo - 1), (hi + 1) - Fraction(ub)
        if below <= _bound_margin(lb) or above <= _bound_margin(ub):
            raise _Decline
        if domain is not None and domain != (lo, hi):
            raise _Decline
        domain = (lo, hi)

    nodes, memo, visiting, templates = [], {}, set(), {}

    def template_id(key):
        if key not in templates:
            templates[key] = len(templates)
        return templates[key]

    def visit(expr, depth=0):
        if time.perf_counter() >= deadline or len(nodes) >= 4096 or depth > 192:
            raise _Decline
        identity = id(expr)
        if identity in memo:
            return memo[identity]
        if identity in visiting:
            raise _Decline
        visiting.add(identity)
        if type(expr) is Constant and expr.value.shape == ():
            value = _finite_float(expr.value)
            key, support, template = ("c", value), frozenset(), template_id(("c", value.hex()))
        elif type(expr) is Variable and identity in positions:
            index = positions[identity]
            key, support, template = ("v", index), frozenset((index,)), template_id(("v",))
        elif type(expr) is UnaryOp and expr.op == "neg":
            a = visit(expr.operand, depth + 1)
            key, support, template = ("neg", a), nodes[a][1], template_id(("neg", nodes[a][2]))
        elif type(expr) is BinaryOp and expr.op in ("+", "-", "*", "/", "**"):
            a, b = visit(expr.left, depth + 1), visit(expr.right, depth + 1)
            if expr.op == "**" and nodes[b][0][0] != "c":
                raise _Decline
            key = (expr.op, a, b)
            support = nodes[a][1] | nodes[b][1]
            template = template_id((expr.op, nodes[a][2], nodes[b][2]))
        elif (
            type(expr) is FunctionCall and expr.func_name in ("log", "exp") and len(expr.args) == 1
        ):
            a = visit(expr.args[0], depth + 1)
            key, support, template = (
                (expr.func_name, a),
                nodes[a][1],
                template_id((expr.func_name, nodes[a][2])),
            )
        elif type(expr) is SumOverExpression and len(expr.terms) <= 4096:
            children = tuple(visit(a, depth + 1) for a in expr.terms)
            key = ("sum", children)
            support = frozenset().union(*(nodes[a][1] for a in children))
            template = template_id(("sum", tuple(nodes[a][2] for a in children)))
        else:
            raise _Decline
        result = len(nodes)
        nodes.append((key, support, template))
        memo[identity] = result
        visiting.remove(identity)
        return result

    root = visit(model._objective.expression)
    per_variable = [Counter() for _ in variables]
    full = frozenset(range(len(variables)))
    exponents = []
    product_supports = {}

    def product(index):
        if time.perf_counter() >= deadline:
            raise _Decline
        if index in product_supports:
            return product_supports[index]
        key = nodes[index][0]
        if key[0] == "c" and key[1] > 0:
            support = frozenset()
        elif key[0] == "v":
            support = frozenset((key[1],))
        elif key[0] == "*":
            left, right = product(key[1]), product(key[2])
            if left & right:
                raise _Decline
            support = left | right
        else:
            raise _Decline
        product_supports[index] = support
        return support

    def terms(index, coefficient=Fraction(1)):
        if time.perf_counter() >= deadline:
            raise _Decline
        if max(coefficient.numerator.bit_length(), coefficient.denominator.bit_length()) > 8192:
            raise _Decline
        key, support, template = nodes[index]
        if key[0] in ("+", "-"):
            terms(key[1], coefficient)
            terms(key[2], coefficient if key[0] == "+" else -coefficient)
        elif key[0] == "neg":
            terms(key[1], -coefficient)
        elif key[0] == "sum":
            for child in key[1]:
                terms(child, coefficient)
        elif key[0] == "*" and nodes[key[1]][0][0] == "c":
            terms(key[2], coefficient * Fraction(nodes[key[1]][0][1]))
        elif key[0] == "*" and nodes[key[2]][0][0] == "c":
            terms(key[1], coefficient * Fraction(nodes[key[2]][0][1]))
        elif len(support) == 1:
            per_variable[next(iter(support))][(coefficient, template)] += 1
        elif not support:
            pass
        elif support == full and key[0] == "**" and coefficient < 0 and product(key[1]) == full:
            exponents.append(nodes[key[2]][0][1])
        else:
            raise _Decline

    terms(root)
    if not exponents or any(c != per_variable[0] for c in per_variable[1:]):
        raise _Decline
    return nodes, root, domain, tuple(exponents)


def _evaluate(nodes, root, value, arithmetic, deadline):
    values = []
    for key, _, _ in nodes:
        if time.perf_counter() >= deadline:
            raise _Decline
        op = key[0]
        if op == "c":
            d = Decimal.from_float(key[1])
            out = (d, d)
        elif op == "v":
            out = (Decimal(value), Decimal(value))
        elif op == "neg":
            out = arithmetic.neg(values[key[1]])
        elif op == "+":
            out = arithmetic.add(values[key[1]], values[key[2]])
        elif op == "-":
            out = arithmetic.add(values[key[1]], arithmetic.neg(values[key[2]]))
        elif op == "*":
            out = arithmetic.mul(values[key[1]], values[key[2]])
        elif op == "/":
            out = arithmetic.div(values[key[1]], values[key[2]])
        elif op == "**":
            out = arithmetic.power(values[key[1]], Decimal.from_float(nodes[key[2]][0][1]))
        elif op == "log":
            out = arithmetic.log(values[key[1]])
        elif op == "exp":
            out = arithmetic.exp(values[key[1]])
        else:  # sum
            out = (Decimal(0), Decimal(0))
            for child in key[1]:
                out = arithmetic.add(out, values[child])
        if not all(d.is_finite() for d in out):
            raise _Decline
        values.append(out)
    return values[root]


#: Unit roundoff of binary64 (exact, independent of the ambient context).
_UNIT = Decimal.from_float(2.0**-53)
#: Host premise, checked at run time by :func:`_libm_premise`: the native log,
#: exp and pow are within 4 ulps, a relative error of at most 4 * 2**-52 anywhere
#: in a binade. That is four times the 1-ulp maximum that the x86_64
#: ``libm-test-ulps`` tables of glibc release/2.34/master and release/2.39/master
#: list for double exp, log and pow. Any other host refuses.
_LIBM = Decimal.from_float(2.0**-50)
_LIBM_HOSTS = frozenset({("2.34", "x86_64"), ("2.39", "x86_64")})
#: Largest absolute error of one rounding into the subnormal range.
_TINY = Decimal.from_float(2.0**-1074)
#: Node kinds the evaluator may merge into one flattened sum.
_ADDITIVE = ("+", "-", "sum", "neg")
#: Every value, and every intermediate of a lowered power or division, stays
#: within [2**-500, 2**500] in magnitude or the method declines, so the
#: evaluator can neither overflow nor lose more than the charged underflow.
_HUGE = Decimal.from_float(2.0**500)
_SMALL = Decimal.from_float(2.0**-500)


@functools.lru_cache(maxsize=1)
def _libm_host():
    """(glibc version, machine, fegetround) of this process, or None."""
    try:
        import ctypes
        import platform

        native = ctypes.CDLL(None)
        native.gnu_get_libc_version.restype = ctypes.c_char_p
        native.fegetround.restype = ctypes.c_int
        return native.gnu_get_libc_version().decode("ascii"), platform.machine(), native.fegetround
    except (AttributeError, ImportError, OSError, UnicodeError):
        return None


@functools.lru_cache(maxsize=1)
def _libm_provider():
    """True when exp, log and pow resolve to glibc's ``libm.so.6`` in this process,
    both the default and the legacy ``GLIBC_2.2.5`` versions the tape binds; a
    preloaded replacement resolves elsewhere."""
    try:
        import ctypes
        import os

        class _Info(ctypes.Structure):
            _fields_ = [
                ("fname", ctypes.c_char_p),
                ("fbase", ctypes.c_void_p),
                ("sname", ctypes.c_char_p),
                ("saddr", ctypes.c_void_p),
            ]

        native = ctypes.CDLL(None)
        native.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Info)]
        native.dlvsym.restype = ctypes.c_void_p
        native.dlvsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        for name in ("exp", "log", "pow"):
            default = ctypes.cast(getattr(native, name), ctypes.c_void_p).value
            legacy = native.dlvsym(None, name.encode(), b"GLIBC_2.2.5")
            for address in (default, legacy):
                info = _Info()
                if not address or not native.dladdr(address, ctypes.byref(info)):
                    return False
                if info.fname is None or os.path.basename(info.fname.decode()) != "libm.so.6":
                    return False
        return True
    except (AttributeError, ImportError, OSError, UnicodeError, ValueError):
        return False


def _float_environment():
    """Round-to-nearest, gradual underflow and no enabled traps in this thread.

    Read from the x87 control word and the SSE MXCSR in glibc's x86_64
    ``fenv_t`` (control word at byte 0, MXCSR at byte 28), without floating-point
    arithmetic, so an enabled trap cannot fire here.
    """
    try:
        import ctypes

        env = ctypes.create_string_buffer(32)
        if ctypes.CDLL(None).fegetenv(env) != 0:
            return False
    except (AttributeError, ImportError, OSError):
        return False
    control = int.from_bytes(env.raw[0:2], "little")
    mxcsr = int.from_bytes(env.raw[28:32], "little")
    return (
        control & 0x0C00 == 0  # x87 round-to-nearest
        and control & 0x003F == 0x003F  # x87 exceptions masked
        and mxcsr & 0x6000 == 0  # SSE round-to-nearest
        and mxcsr & 0x8040 == 0  # no flush-to-zero, no denormals-are-zero
        and mxcsr & 0x1F80 == 0x1F80  # SSE exceptions masked
    )


def _libm_premise():
    """True on a host the 4-ulp premise names, with glibc's libm, round-to-nearest,
    gradual underflow and no enabled traps.

    Not covered: code that changes the floating-point environment during a native
    call and restores it before returning; no check outside the call can see it.
    """
    host = _libm_host()
    return (
        host is not None
        and (host[0], host[1]) in _LIBM_HOSTS
        and host[2]() == 0
        and _libm_provider()
        and _float_environment()
    )


def _native_error(nodes, root, domain, arithmetic, deadline):
    """Upper bound on |native - exact| of the objective at every point of the box.

    Forward error analysis of binary64 evaluation with gradual underflow: each
    node carries an enclosure of its exact value over the box and a bound on the
    error of its native value. Every maximal sum is bounded in any order, since
    the evaluator may flatten it. A power may be evaluated as repeated products
    or as ``exp(p * log(x))``; the bound covers both. The evaluator may also fold
    constant factors in another order, also into the terms of a sum: any product
    of the constants met along a path must stay within [2**-500, 2**500].
    """
    up = arithmetic.up
    box = (Decimal(domain[0]), Decimal(domain[1]))
    values, errors = [], []
    # Smallest and largest product of a subset of the constant factors that
    # multiply a node's terms, which the evaluator may fold in any order.
    folds = []

    def fold(key):
        op = key[0]
        one = Decimal(1)
        if op == "c":
            size = Decimal.from_float(key[1]).copy_abs()
            return (min(one, size), max(one, size)) if size else (one, one)
        if op == "v" or op in ("log", "exp", "**"):
            return one, one  # a variable or an opaque function value
        if op in _ADDITIVE:
            children = [key[1]] if op == "neg" else key[1] if op == "sum" else [key[1], key[2]]
            return min(folds[c][0] for c in children), max(folds[c][1] for c in children)
        (low_a, high_a), (low_b, high_b) = folds[key[1]], folds[key[2]]
        if op == "*":
            return arithmetic.down.multiply(low_a, low_b), up.multiply(high_a, high_b)
        if nodes[key[2]][0][0] == "c":  # a quotient by a constant
            divisor = Decimal.from_float(nodes[key[2]][0][1]).copy_abs()
            if divisor == 0:
                raise _Decline
            return (
                arithmetic.down.multiply(low_a, min(one, arithmetic.down.divide(1, divisor))),
                up.multiply(high_a, max(one, up.divide(1, divisor))),
            )
        return low_a, high_a  # the divisor's own constants fold inside it

    def mag(v):
        return max(v[0].copy_abs(), v[1].copy_abs())

    def rounded(v, propagated, relative, ulps=1):
        # The native result is the propagated value rounded once more. In the
        # subnormal range an ulp is absolute: a libm result within 4 ulps may
        # be 4 subnormal ulps off, and so may each of k products.
        absolute = up.multiply(ulps, _TINY)
        return up.add(
            up.add(propagated, up.multiply(relative, up.add(mag(v), propagated))), absolute
        )

    for key, _, _ in nodes:
        if time.perf_counter() >= deadline:
            raise _Decline
        folds.append(fold(key))
        if folds[-1][0] < _SMALL or folds[-1][1] > _HUGE:
            raise _Decline
        op = key[0]
        if op in ("log", "exp", "**") and not _libm_premise():
            raise _Decline
        if op == "c":
            d = Decimal.from_float(key[1])
            v, e = (d, d), Decimal(0)
        elif op == "v":
            v, e = box, Decimal(0)
        elif op in _ADDITIVE:
            if op == "neg":
                v = arithmetic.neg(values[key[1]])
            elif op == "sum":
                v = (Decimal(0), Decimal(0))
                for child in key[1]:
                    v = arithmetic.add(v, values[child])
            else:
                right = values[key[2]]
                v = arithmetic.add(values[key[1]], arithmetic.neg(right) if op == "-" else right)
            # The evaluator may flatten and reorder sums, also across a product
            # or quotient with a constant, which it may distribute or drop: bound
            # the maximal sum as n terms in any order, n - 1 roundings each at
            # most u times the sum of the scaled term magnitudes, plus one
            # rounding for each constant product a term passes.
            terms, e, size = 0, Decimal(0), Decimal(0)
            start = [key[1]] if op == "neg" else list(key[1]) if op == "sum" else [key[1], key[2]]
            todo = [(child, Decimal(1)) for child in start]
            while todo:
                if time.perf_counter() >= deadline:
                    raise _Decline
                child, scale = todo.pop()
                child_key = nodes[child][0]
                child_op = child_key[0]
                if child_op in _ADDITIVE:
                    if child_op == "neg":
                        todo.append((child_key[1], scale))
                    elif child_op == "sum":
                        todo.extend((grandchild, scale) for grandchild in child_key[1])
                    else:
                        todo.extend(((child_key[1], scale), (child_key[2], scale)))
                    continue
                if child_op == "*" and "c" in (nodes[child_key[1]][0][0], nodes[child_key[2]][0][0]):
                    constant, other = (
                        (child_key[1], child_key[2])
                        if nodes[child_key[1]][0][0] == "c"
                        else (child_key[2], child_key[1])
                    )
                    factor = Decimal.from_float(nodes[constant][0][1]).copy_abs()
                    roundings = 1
                elif child_op == "/" and nodes[child_key[2]][0][0] == "c":
                    # A quotient by a constant is distributed as a product with
                    # its rounded reciprocal: two roundings.
                    other = child_key[1]
                    divisor = Decimal.from_float(nodes[child_key[2]][0][1]).copy_abs()
                    if divisor == 0:
                        raise _Decline
                    factor = up.divide(1, divisor)
                    roundings = 2
                else:
                    other = None
                if other is not None and (
                    nodes[other][0][0] in _ADDITIVE or nodes[other][0][0] in ("*", "/")
                ):
                    # The constant operation's own roundings: relative ones are
                    # counted as terms; an underflow happens before the factors
                    # outside it, so its absolute error is scaled by them.
                    terms += roundings
                    e = up.add(e, up.multiply(scale, up.multiply(roundings, _TINY)))
                    todo.append((other, up.multiply(scale, factor)))
                    continue
                terms += 1
                e = up.add(e, up.multiply(scale, errors[child]))
                size = up.add(size, up.multiply(scale, mag(values[child])))
            e = up.add(e, up.multiply(terms, up.add(up.multiply(_UNIT, up.add(size, e)), _TINY)))
        else:
            a, ea = values[key[1]], errors[key[1]]
            widened = (arithmetic.down.subtract(a[0], ea), up.add(a[1], ea))
            if op == "*":
                b, eb = values[key[2]], errors[key[2]]
                v = arithmetic.mul(a, b)
                propagated = up.add(
                    up.add(up.multiply(mag(a), eb), up.multiply(mag(b), ea)), up.multiply(ea, eb)
                )
                e = rounded(v, propagated, _UNIT)
            elif op == "/":
                b, eb = values[key[2]], errors[key[2]]
                v = arithmetic.div(a, b)
                low = min(b[0].copy_abs(), b[1].copy_abs())
                if b[0] <= 0 <= b[1] or low <= eb or arithmetic.down.subtract(low, eb) < _SMALL:
                    raise _Decline
                numerator = up.add(up.multiply(ea, mag(b)), up.multiply(mag(a), eb))
                margin = arithmetic.down.subtract(low, eb)
                propagated = up.divide(numerator, arithmetic.down.multiply(low, margin))
                # A quotient may be lowered as a product with a reciprocal.
                e = rounded(v, propagated, up.multiply(2, _UNIT), 2)
            elif op == "log":
                v = arithmetic.log(a)
                if a[0] <= ea:
                    raise _Decline
                e = rounded(v, up.divide(ea, arithmetic.down.subtract(a[0], ea)), _LIBM, 4)
            elif op == "exp":
                v = arithmetic.exp(a)
                # |exp(a') - exp(a)| <= exp(max(a, a')) * |a' - a|.
                e = rounded(v, up.multiply(arithmetic.exp(widened)[1], ea), _LIBM, 4)
            else:  # "**" with a constant exponent
                p = Decimal.from_float(nodes[key[2]][0][1])
                v = arithmetic.power(a, p)
                if p == p.to_integral_value():
                    # Repeated products, then a reciprocal for p < 0: the
                    # intermediate |base|**|p| must stay in range too.
                    k = int(p.copy_abs())
                    if up.power(mag(widened), k) > _HUGE:
                        raise _Decline
                    if p < 0:
                        if widened[0] <= 0 <= widened[1]:
                            raise _Decline
                        least = min(widened[0].copy_abs(), widened[1].copy_abs())
                        if arithmetic.down.power(least, k) < _SMALL:
                            raise _Decline
                if p == 0:
                    e = Decimal(0)
                else:
                    below = arithmetic.near.subtract(p, 1)
                    slope = up.multiply(p.copy_abs(), mag(arithmetic.power(widened, below)))
                    logs = Decimal(1)
                    if widened[0] > 0:
                        logs = up.add(logs, mag(arithmetic.log(widened)))
                    relative = up.multiply(_LIBM, up.add(1, up.multiply(p.copy_abs(), logs)))
                    integral = p == p.to_integral_value()
                    ulps = 4 + (int(p.copy_abs()) if integral else 0)
                    e = rounded(v, up.multiply(slope, ea), relative, ulps)
        if not e.is_finite() or up.add(mag(v), e) > _HUGE:
            raise _Decline
        values.append(v)
        errors.append(e)
    return errors[root]


def _float_outward(value, *, lower):
    result = float(value)
    if not math.isfinite(result):
        raise _Decline
    exact = Decimal.from_float(result)
    if (lower and exact > value) or (not lower and exact < value):
        result = math.nextafter(result, -math.inf if lower else math.inf)
    if abs(result) >= BOUND_INF:
        raise _Decline
    return result


def prove_diagonal_attainment(model, *, deadline, abs_gap_tolerance, admitted=None, starts=()):
    """Return a publishable unique-attainment proof, or None without model mutation.

    The caller supplies a complete-solve deadline, its absolute gap tolerance and
    the solve's known points (``_publication.start_points``) as ``starts``.
    The fixed source/domain caps also bound this optional method independently of
    the caller's time limit. A list given as ``admitted`` is appended to once the
    source is captured, which the solver's marker line reports as applicable.
    A refusal removes the evaluator caches the native checks attached to ``model``.
    """
    from discopt.solvers._publication import _drop_new_caches

    before = set(vars(model))
    proved = _prove(model, deadline, abs_gap_tolerance, admitted, starts)
    if proved is None:
        _drop_new_caches(model, before)
    return proved


def _prove(model, deadline, abs_gap_tolerance, admitted, starts):
    try:
        nodes, root, domain, exponents = _capture(model, deadline)
        if admitted is not None:
            admitted.append(True)
        if len(nodes) * (domain[1] - domain[0] + 1) > 100_000:
            return None
        arithmetic = _Intervals()
        values = [
            (v, _evaluate(nodes, root, v, arithmetic, deadline))
            for v in range(domain[0], domain[1] + 1)
        ]
        winner, enclosure = min(values, key=lambda item: item[1][1])
        if any(v != winner and enclosure[1] >= interval[0] for v, interval in values):
            return None
        # The bound covers the native value at every accepted point of the box.
        error = _native_error(nodes, root, domain, arithmetic, deadline)
        lower = _float_outward(arithmetic.down.subtract(enclosure[0], error), lower=True)
        upper = _float_outward(enclosure[1], lower=False)
        tolerance = float(abs_gap_tolerance)
        closing = _CLOSING_GAP if tolerance >= 1e-9 else Fraction(max(0.0, tolerance))
        if Fraction(upper) - Fraction(lower) > closing:
            return None
        # The native value at the witness must lie within the closing gap of the
        # published bound and objective too.
        # The error bound assumes binary64 with gradual underflow; JAX on CPU
        # flushes subnormals to zero.
        try:
            evaluator = make_evaluator(model)
        except ImportError:  # for example JAX selected but missing
            return None
        if type(evaluator) is not TapeNLPEvaluator:
            return None
        witness = verify_point(
            model,
            np.full(len(model._variables), float(winner)),
            with_objective=True,
            evaluator=evaluator,
        )
        if not witness or any(
            abs(Fraction(witness.objective) - Fraction(end)) > closing for end in (lower, upper)
        ):
            return None
        from discopt.solvers._publication import starts_beat

        # ``upper`` is at least the exact optimum, so a point below the optimum
        # minus the closing gap is below ``upper`` minus it too.
        if starts_beat(model, list(starts), upper, epsilon=closing, evaluator=evaluator):
            return None
        # The floating-point environment may have changed while the tape was
        # built and evaluated: the premise must still hold afterwards.
        if any(key[0] in ("log", "exp", "**") for key, _, _ in nodes) and not _libm_premise():
            return None
        if time.perf_counter() >= deadline:
            return None
        return DiagonalAttainment(
            value=winner,
            lower=lower,
            upper=upper,
            domain_size=len(values),
            source_exponents=exponents,
        )
    except (_Decline, DecimalException, OverflowError):
        return None
