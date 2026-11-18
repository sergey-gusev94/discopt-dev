"""Acceptance-domain enclosures for the supported scalar tape expression grammar.

The libm accuracy premise is explicit. Unknown evaluator routes refuse. Positive
majorants retain the actual expression tree, including terms that cancel during
exact coefficient collection. Every bootstrap solves an affine inequality;
no bound is proved by assuming the box it is trying to establish.
"""

from __future__ import annotations

import math
import platform
from fractions import Fraction as Q
from functools import lru_cache

import numpy as np

from .chordal_shor import Refusal, rational

_U = Q(1, 1 << 53)
_RND = _U / (1 - _U)
_TINY = Q(1, 1 << 1074)
# Scalar double sin/cos, x86_64 libm-test-ulps in glibc release/2.34/master
# and release/2.39/master: 1 ULP each. Four times that observed maximum is an
# explicit coordinator premise, not a global accuracy proof.
_GLIBC_SCALAR_ULPS = {"2.34": 1, "2.39": 1}
_TRIG = Q(4, 1 << 52)
_ATOL = Q(1, 10000)
_RTOL = Q(1001, 1_000_000_000)  # encloses all supported row scale predicates


def trig_ulp_limit(version, machine):
    return 4 * _GLIBC_SCALAR_ULPS.get(version, 0) if machine == "x86_64" else 0


@lru_cache(maxsize=1)
def _native_libm():
    import ctypes

    try:
        native = ctypes.CDLL(None)
        native.gnu_get_libc_version.restype = ctypes.c_char_p
        native.fegetround.restype = ctypes.c_int
        return (
            native.gnu_get_libc_version().decode("ascii"),
            platform.machine(),
            native.fegetround,
        )
    except (AttributeError, OSError, UnicodeError):
        return None


def trig_premise():
    native = _native_libm()
    return bool(
        native is not None and trig_ulp_limit(native[0], native[1]) and native[2]() == 0
    )  # x86_64 FE_TONEAREST


def _flup(x):
    try:
        y = float(x)
    except OverflowError:
        raise Refusal("acceptance overflow") from None
    if not math.isfinite(y) or y < 0:
        raise Refusal("acceptance arithmetic")
    if y == 0 and x == 0:
        return 0.0
    return math.nextafter(y, math.inf)


def _sum(a, b):
    return _flup(_flup(a[0]) + _flup(b[0])), _flup(_flup(a[1]) + _flup(b[1]))


def _scale(a, b):
    f = _flup(b)
    return (
        (_flup(_flup(a[0]) * f) or math.ulp(0.0)) if a[0] and b else 0.0,
        (_flup(_flup(a[1]) * f) or math.ulp(0.0)) if a[1] and b else 0.0,
    )


def _product(a, b):
    if a[0] and b[0]:
        raise Refusal("nonaffine acceptance bootstrap")
    return _sum(_scale(a, b[1]), _scale(b, a[1]))[0], _scale(a, b[1])[1]


def majorants(expr, index, bounds, budget, unknown=None):
    """(absolute value, activity error, AD term sum), affine in |unknown|.

    The scalar tape uses the same elementary operations. Positive AD majorants
    include multiplication/addition roundoff; the final factor two also covers
    reverse accumulation and the verifier's floating dot/max predicates. Under
    the two-million-reference cap their gamma bound is below one half. Each
    operation includes gradual underflow explicitly.
    """
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        FunctionCall,
        IndexExpression,
        UnaryOp,
        Variable,
    )

    todo = [(expr, False)]
    memo = {}
    zero = (Q(0), Q(0))
    tiny = (Q(0), _TINY)

    def rnd(b):
        return _sum(_scale(b, _RND), tiny)

    # The tape may flatten and reorder a tree of + and -, so a maximal sum is
    # kept as an aggregate of its terms and charged, where it is used, n
    # roundings each at most the rounding of the sum of the term magnitudes.
    def get(node):
        entry = memo[id(node)]
        if entry[0] != "sum":
            return entry
        _, count, v, e, d = entry
        rv, rd = _scale(rnd(v), count), _scale(rnd(d), count)
        return _sum(v, rv), _sum(e, rv), _sum(d, rd)

    def terms(node):
        entry = memo[id(node)]
        return entry[1:] if entry[0] == "sum" else (1, *entry)

    while todo:
        node, ready = todo.pop()
        if id(node) in memo:
            continue
        budget.charge()
        if isinstance(node, Constant):
            memo[id(node)] = ((0.0, abs(float(np.asarray(node.value).reshape(())))), zero, zero)
            continue
        if isinstance(node, (Variable, IndexExpression)):
            base = node.base if isinstance(node, IndexExpression) else node
            a = index[id(base)]
            if a == unknown:
                b = (Q(1), Q(0))
            else:
                lo, hi = bounds[a]
                if not math.isfinite(lo) or not math.isfinite(hi):
                    raise Refusal("unbounded acceptance coordinate")
                b = (0.0, _flup(max(abs(Q(lo)), abs(Q(hi)))))
            memo[id(node)] = (b, zero, b)
            continue
        if isinstance(node, BinaryOp):
            children = (node.left, node.right)
        elif isinstance(node, UnaryOp):
            children = (node.operand,)
        elif isinstance(node, FunctionCall):
            children = node.args
        else:
            raise Refusal("acceptance expression")
        if not ready:
            todo.append((node, True))
            todo.extend((c, False) for c in children)
            continue
        if isinstance(node, UnaryOp) and node.op == "neg":
            memo[id(node)] = memo[id(children[0])]
            continue
        if isinstance(node, BinaryOp) and node.op in ("+", "-"):
            (n1, v1, e1, d1), (n2, v2, e2, d2) = terms(children[0]), terms(children[1])
            entry = ("sum", n1 + n2, _sum(v1, v2), _sum(e1, e2), _sum(d1, d2))
            for pair in entry[2:]:
                budget.charge(2)
                if any(not math.isfinite(float(x)) or x < 0 for x in pair):
                    raise Refusal("acceptance overflow")
            memo[id(node)] = entry
            continue
        a, ea, da = get(children[0])
        if isinstance(node, FunctionCall) and node.func_name in ("sin", "cos"):
            if not trig_premise():
                raise Refusal("native trig premise")
            value = (
                (Q(0), 1 + _TRIG),
                _sum(ea, (Q(0), _TRIG)),
                _sum(_scale(da, 1 + _TRIG), rnd(_scale(da, 1 + _TRIG))),
            )
        else:
            if isinstance(node, FunctionCall) and node.func_name == "square":
                b, eb, db = a, ea, da
                op = "*"
            elif isinstance(node, BinaryOp) and node.op == "**":
                if not isinstance(node.right, Constant) or float(node.right.value) != 2:
                    raise Refusal("acceptance power")
                b, eb, db = a, ea, da
                op = "*"
            elif isinstance(node, BinaryOp):
                b, eb, db = get(children[1])
                op = node.op
            else:
                raise Refusal("acceptance operation")
            if op == "*":
                v = _product(a, b)
                # a,b already enclose real and native values, so this bound
                # includes the child cross-error without subtractive cancellation.
                e = _sum(_sum(_product(ea, b), _product(a, eb)), rnd(v))
                d = _sum(_product(da, b), _product(a, db))
                d = _sum(d, rnd(d))
                v = _sum(v, rnd(v))
            elif op == "/":
                if not isinstance(node.right, Constant):
                    raise Refusal("acceptance divisor")
                divisor = abs(rational(float(node.right.value)))
                if not divisor:
                    raise Refusal("zero divisor")
                # The reciprocal must be a normal binary64 number for the two
                # relative roundings below to cover it.
                if not Q(1, 1 << 1000) <= divisor <= Q(1 << 1000):
                    raise Refusal("acceptance divisor range")
                # The tape multiplies by a rounded reciprocal: two roundings.
                v = _scale(a, 1 / divisor)
                e = _sum(_scale(ea, 1 / divisor), _scale(rnd(v), 2))
                d = _scale(da, 1 / divisor)
                d = _sum(d, _scale(rnd(d), 2))
                v = _sum(v, _scale(rnd(v), 2))
            else:
                raise Refusal("acceptance operator")
            value = (v, e, d)
        for pair in value:
            budget.charge(2)
            if any(not math.isfinite(float(x)) or x < 0 for x in pair):
                raise Refusal("acceptance overflow")
        memo[id(node)] = value
    b, e, d = get(expr)
    # Native reverse accumulation plus scale-predicate arithmetic: <= 8e6
    # nonnegative elementary operations, gamma < 1/2 in binary64.
    coordinate_sum = 0.0
    for lo, hi in bounds:
        if math.isfinite(lo) and math.isfinite(hi):
            coordinate_sum = _flup(coordinate_sum + _flup(max(abs(Q(lo)), abs(Q(hi)))))
    accumulation = (Q(1) if unknown is not None else Q(0), coordinate_sum + 1)
    return (
        tuple(Q(x) for x in b),
        tuple(Q(x) for x in _sum(e, (Q(0), 8_000_000 * _TINY))),
        tuple(Q(x) for x in _sum(_scale(d, 2), _scale(accumulation, 8_000_000 * _TINY))),
    )


def _allowance(expr, index, bounds, budget, side, unknown=None):
    _, err, terms = majorants(expr, index, bounds, budget, unknown)
    # This upper envelope covers both relative row predicates and the looser
    # absolute search predicate. Subtraction/comparison roundoff is charged too.
    tolerance = _sum((Q(0), _ATOL * max(Q(1), abs(side))), _scale(terms, _RTOL))
    result = _sum(err, tolerance)
    return tuple(Q(x) for x in _sum(result, _sum(_scale(result, 8 * _RND), (Q(0), 8 * _TINY))))


def _literal_norm(expr, index, pair, budget):
    from discopt.modeling.core import BinaryOp, Constant, UnaryOp, Variable

    memo = {}
    pending = [(expr, False)]
    while pending:
        node, ready = pending.pop()
        if id(node) in memo:
            continue
        budget.charge()
        children = (
            [node.left, node.right]
            if isinstance(node, BinaryOp)
            else [node.operand]
            if isinstance(node, UnaryOp)
            else []
        )
        if children and not ready:
            budget.charge(len(children))
            pending.append((node, True))
            pending.extend((child, False) for child in children)
            continue
        valid = isinstance(node, Constant)
        if isinstance(node, UnaryOp) and node.op == "neg":
            valid = isinstance(node.operand, Constant)
        if isinstance(node, BinaryOp):
            left, right = node.left, node.right
            if node.op == "+":
                valid = memo[id(left)] and memo[id(right)]
            elif node.op == "-" and isinstance(right, Constant):
                valid = memo[id(left)]
            elif node.op == "**" and isinstance(left, Variable) and isinstance(right, Constant):
                valid = index[id(left)] in pair and float(right.value) == 2
            elif node.op == "*":
                if left is right and isinstance(left, Variable):
                    valid = index[id(left)] in pair
                elif isinstance(left, Constant) and float(left.value) > 0:
                    valid = memo[id(right)]
                elif isinstance(right, Constant) and float(right.value) > 0:
                    valid = memo[id(left)]
        memo[id(node)] = bool(valid)
    return memo[id(expr)]


def accepted_domain(model, problem, budget):
    # Check the canonical factory's actual result, including fallback selection.
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator, make_evaluator

    if type(make_evaluator(model)) is not TapeNLPEvaluator:
        raise Refusal("unsupported acceptance evaluator")
    native = _native_libm()
    if native is None or native[2]() != 0:
        raise Refusal("unknown native rounding premise")
    from discopt import solver
    from discopt.validation import feasibility as verifier

    if (
        verifier.ABS_TOL,
        verifier.BOUND_REL_TOL,
        solver._NLPBB_EXIT_ABS_TOL,
        solver._NLPBB_EXIT_RTOL,
    ) != (1e-6, 1e-4, 1e-6, 1e-9):
        raise Refusal("changed acceptance predicates")
    variables = list(model._variables)
    index = {id(v): i for i, v in enumerate(variables)}
    bodies = [c.body for c in model._constraints]
    bounds = []
    for v in variables:
        lo = float(np.asarray(v.lb).reshape(()))
        hi = float(np.asarray(v.ub).reshape(()))
        low = Q(lo) - Q(1, 1_000_000) - Q(1, 10000) * abs(Q(lo)) if math.isfinite(lo) else lo
        high = Q(hi) + Q(1, 1_000_000) + Q(1, 10000) * abs(Q(hi)) if math.isfinite(hi) else hi
        # The verifier compares with ends computed in binary64, which can lie
        # outside the exact ones: take whichever is wider, exactly.
        # Python floats round like the verifier's NumPy float64 operations.
        if math.isfinite(lo):
            end = lo - (verifier.ABS_TOL + verifier.BOUND_REL_TOL * abs(lo))
            if not math.isfinite(end):
                raise Refusal("acceptance bound overflow")
            low = min(low, Q(end))
        if math.isfinite(hi):
            end = hi + (verifier.ABS_TOL + verifier.BOUND_REL_TOL * abs(hi))
            if not math.isfinite(end):
                raise Refusal("acceptance bound overflow")
            high = max(high, Q(end))
        bounds.append((low, high))
    # Singleton rows: |a*x| <= |b|+epsilon(|x|). The two finite sides are
    # derived separately; neither assumes a candidate bound on x.
    for rid, (poly, sense) in enumerate(problem.source_rows):
        nonconstant = {k: v for k, v in poly.items() if k}
        if len(nonconstant) != 1:
            continue
        key, a = next(iter(nonconstant.items()))
        if len(key) != 1:
            continue
        j = key[0]
        side = -poly.get((), Q(0))
        aa, bb = _allowance(bodies[rid], index, bounds, budget, side, j)
        if aa >= abs(a):
            raise Refusal("singleton acceptance coercivity")
        # First obtain an absolute enclosure from a two-sided native bound or
        # a singleton equality; one-sided physical bounds are paired below.
        lo, hi = bounds[j]
        if math.isfinite(lo) and math.isfinite(hi):
            err = aa * max(abs(Q(lo)), abs(Q(hi))) + bb
        else:
            # A one-sided bound can use |x| on its relevant exterior ray.
            # The resulting endpoint bounds that ray, regardless of the other end.
            err = aa * (abs(side) + bb) / (abs(a) - aa) + bb
        sign = 1 if sense != ">=" else -1
        if sense == "==" or sign * a > 0:
            endpoint = (side + err) / a if a > 0 else (side - err) / a
            hi = min(hi, endpoint)
        if sense == "==" or sign * a < 0:
            endpoint = (side - err) / a if a > 0 else (side + err) / a
            lo = max(lo, endpoint)
        bounds[j] = (lo, hi)
    norms = []
    if problem.polar:
        for a in problem.buses:
            lo, hi = bounds[a]
            if not math.isfinite(lo) or not math.isfinite(hi):
                raise Refusal("magnitude acceptance bounds")
            norms.append((Q(0) if lo <= 0 <= hi else min(lo * lo, hi * hi), max(lo * lo, hi * hi)))
    else:
        # A norm upper test gives s <= h + tau*max(1,h) + gamma*s.
        # The supported polynomial/AD grammar and reference cap imply gamma
        # <= 8e6*u/(1-8e6*u) plus the row term-scale allowance 4*rho.
        gamma = Q(8_000_000) * _U / (1 - Q(8_000_000) * _U) + 4 * _RTOL
        for i, (lo, hi) in enumerate(problem.norms):
            uppers = [
                rid
                for rid in problem.norm_sources[i]
                if problem.source_rows[rid][1] in ("<=", "==")
            ]
            if not uppers or any(
                not _literal_norm(bodies[rid], index, set(problem.buses[i]), budget)
                for rid in uppers
            ):
                raise Refusal("nonliteral norm acceptance bootstrap")
            zero_bounds = list(bounds)
            for a in problem.buses[i]:
                zero_bounds[a] = (Q(0), Q(0))
            constant_error = Q(0)
            for rid in uppers:
                _, error = _allowance(bodies[rid], index, zero_bounds, budget, Q(0))
                coef = next(v for k, v in problem.source_rows[rid][0].items() if len(k) == 2)
                constant_error = max(constant_error, error / abs(coef))
            hp = (hi + constant_error + Q(8_000_000) * _TINY) / (1 - gamma)
            f = math.sqrt(float(hp))
            q = Q(f)
            while q * q < hp:
                f = math.nextafter(f, math.inf)
                q = Q(f)
            for a in problem.buses[i]:
                bounds[a] = (max(bounds[a][0], -q), min(bounds[a][1], q))
            # Lower norm side gets its allowance on this now-proved upper box.
            lp = lo
            for rid in problem.norm_sources[i]:
                poly, sense = problem.source_rows[rid]
                coef = next(v for k, v in poly.items() if len(k) == 2)
                if sense in (">=", "=="):
                    _, err = _allowance(bodies[rid], index, bounds, budget, -poly.get((), Q(0)))
                    lp = min(lp, max(Q(0), lo - err / abs(coef)))
            norms.append((lp, hp))
    # Bound angle coordinates using paired affine difference sides and a fixed
    # reference. Their individual magnitudes matter to native AD term scaling.
    intervals = {}
    for rid, (poly, sense) in enumerate(problem.source_rows):
        d = {k[0]: v for k, v in poly.items() if k and len(k) == 1}
        if len(d) != 2 or not set(d) <= problem.angles or len([k for k in poly if k]) != 2:
            continue
        first = min(d)
        scale = d[first]
        key = tuple(sorted((a, v / scale) for a, v in d.items()))
        side = -poly.get((), Q(0)) / scale
        lo, hi, rids = intervals.get(key, (-math.inf, math.inf, []))
        sg = 1 if sense != ">=" else -1
        if sense == "==" or sg * scale > 0:
            hi = min(hi, side)
        if sense == "==" or sg * scale < 0:
            lo = max(lo, side)
        intervals[key] = (lo, hi, rids + [rid])
    changed = True
    while changed:
        changed = False
        for key, (lo, hi, rids) in intervals.items():
            if not math.isfinite(lo) or not math.isfinite(hi):
                continue
            d = dict(key)
            for a, coef in key:
                if all(math.isfinite(v) for v in bounds[a]):
                    continue
                other = next(j for j in d if j != a)
                if not all(math.isfinite(v) for v in bounds[other]):
                    continue
                kmax = max(abs(Q(lo)), abs(Q(hi))) + abs(d[other]) * max(
                    abs(Q(x)) for x in bounds[other]
                )
                slope = Q(0)
                constant = Q(0)
                for rid in rids:
                    aa, bb = _allowance(
                        bodies[rid],
                        index,
                        bounds,
                        budget,
                        -problem.source_rows[rid][0].get((), Q(0)),
                        a,
                    )
                    scale = abs(problem.source_rows[rid][0].get((a,), Q(0)) / coef)
                    slope = max(slope, aa / scale)
                    constant = max(constant, bb / scale)
                if slope >= abs(coef):
                    raise Refusal("angle coercivity")
                mx = (kmax + constant) / (abs(coef) - slope)
                bounds[a] = (-mx, mx)
                changed = True
    # Original free flow definitions contain just one network coordinate and
    # bounded phasors. Their acceptance error is affine in the free coordinate.
    for row in problem.rows:
        if not row.equality or not row.matrix or len(row.network) != 1:
            continue
        key, coef = next(iter(row.network.items()))
        if len(key) != 1:
            continue
        a = key[0]
        if all(math.isfinite(v) for v in bounds[a]):
            continue
        constant = abs(row.side)
        for (i, j), v in row.matrix.items():
            hi_i = norms[i // 2][1]
            hi_j = norms[j // 2][1]
            # sqrt products <= (h_i+h_j)/2, exact and conservative.
            constant += abs(v) * (1 if i == j else 2) * (hi_i + hi_j) / 2
        aa, bb = _allowance(bodies[row.source], index, bounds, budget, row.side, a)
        if aa >= abs(coef):
            raise Refusal("flow coercivity")
        mx = (constant + bb) / (abs(coef) - aa)
        bounds[a] = (-mx, mx)
    if any(not math.isfinite(x) for pair in bounds for x in pair):
        raise Refusal("acceptance domain not bounded")
    allowances = []
    for row in problem.rows:
        slope, value = _allowance(bodies[row.source], index, bounds, budget, row.side)
        if slope:
            raise Refusal("acceptance enclosure")
        allowances.append(value)
    if any(lo > hi for lo, hi in bounds) or any(lo > hi for lo, hi in norms):
        raise Refusal("acceptance interval inversion")
    return bounds, norms, allowances
