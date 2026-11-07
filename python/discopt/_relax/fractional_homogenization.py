"""Certified common-denominator root bounds and affine fractional integer search.

LP engines propose points/duals only. Every bound pays the entire dual residual
on an accepted-domain box; every new incumbent passes exact source row checks.
Nothing in this module depends on a model name or a reference objective.
"""

from __future__ import annotations

import heapq
import math
import os
import time
from dataclasses import dataclass, field
from fractions import Fraction as Q
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    FunctionCall,
    UnaryOp,
    Variable,
    VarType,
)
from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL, INT_TOL

_EPS = np.finfo(float).eps
_TINY = float(np.nextafter(0.0, 1.0))
_VISITS = 8_000_000
_NONZEROS = 2_000_000
_PIVOTS = 100_000
_NODES = 128
_ANCHORS = 8
_COEFF_LOW = Q(2) ** -128
_COEFF_HIGH = Q(2) ** 128
_MAG_HIGH = Q(2) ** 256


class Refuse(Exception):
    """An explicit structural, arithmetic or work-limit refusal."""


@dataclass
class Work:
    deadline: float
    visits: int = 0
    pivots: int = 0

    def tick(self, n=1):
        self.visits += n
        if self.visits > _VISITS or self.pivots >= _PIVOTS:
            raise Refuse("deterministic work limit")
        if self.visits % 1024 < n and time.perf_counter() >= self.deadline:
            raise Refuse("solve deadline")


@lru_cache(maxsize=4096)
def _q(x):
    if not math.isfinite(float(x)):
        raise Refuse("nonfinite coefficient")
    out = Q(float(x))
    if out and not _COEFF_LOW <= abs(out) <= _COEFF_HIGH:
        raise Refuse("coefficient exponent")
    return out


def _down(q):
    try:
        f = float(q)
    except (OverflowError, ValueError) as exc:
        raise Refuse("arithmetic range") from exc
    if (
        isinstance(q, Q)
        and q.numerator.bit_length() <= 53
        and q.denominator.bit_count() == 1
        and math.isfinite(f)
    ):
        return f
    if not math.isfinite(f):
        raise Refuse("arithmetic range")
    return math.nextafter(f, -math.inf) if Q(f) > q else f


def _up(q):
    return -_down(-q)


def _ast(root, indices, work):
    """Scalar imported expression, with no approximate algebraic comparisons."""
    memo = {}
    stack = [(root, False)]
    while stack:
        e, done = stack.pop()
        work.tick()
        if id(e) in memo:
            continue
        if isinstance(e, Variable):
            if e.size != 1 or id(e) not in indices:
                raise Refuse("nonscalar variable")
            memo[id(e)] = ("v", indices[id(e)])
        elif isinstance(e, Constant):
            if np.size(e.value) != 1:
                raise Refuse("nonscalar constant")
            memo[id(e)] = ("c", _q(float(np.asarray(e.value).item())))
        elif isinstance(e, BinaryOp) and e.op in ("+", "-", "*", "/", "**"):
            if done:
                memo[id(e)] = (e.op, memo[id(e.left)], memo[id(e.right)])
            else:
                stack.extend([(e, True), (e.right, False), (e.left, False)])
        elif isinstance(e, FunctionCall):
            if done:
                memo[id(e)] = (
                    ("exp", memo[id(e.args[0])])
                    if e.func_name == "exp" and len(e.args) == 1
                    else ("opaque", *(memo[id(a)] for a in e.args))
                )
            else:
                stack.extend([(e, True)] + [(a, False) for a in e.args])
        elif isinstance(e, UnaryOp) and e.op in ("neg", "exp"):
            if done:
                memo[id(e)] = (e.op, memo[id(e.operand)])
            else:
                stack.extend([(e, True), (e.operand, False)])
        else:
            raise Refuse("unsupported expression")
    return memo[id(root)]


def _sumterms(e, scale=Q(1)):
    stack = [(e, scale)]
    while stack:
        t, c = stack.pop()
        if c and not _COEFF_LOW <= abs(c) <= _COEFF_HIGH:
            raise Refuse("coefficient exponent")
        if c.numerator.bit_length() + c.denominator.bit_length() > 4096:
            raise Refuse("coefficient bits")
        if t[0] == "+":
            stack.extend([(t[2], c), (t[1], c)])
        elif t[0] == "-":
            stack.extend([(t[2], -c), (t[1], c)])
        elif t[0] == "neg":
            stack.append((t[1], -c))
        elif t[0] == "*" and t[1][0] == "c":
            stack.append((t[2], c * t[1][1]))
        elif t[0] == "*" and t[2][0] == "c":
            stack.append((t[1], c * t[2][1]))
        else:
            yield t, c


def _affine(e):
    if e[0] == "aff":
        return e[1:]
    a = {}
    weights = {}
    c = Q(0)
    ca = Q(0)
    for t, k in _sumterms(e):
        if t[0] == "v":
            j = t[1]
            if j not in a:
                a[j] = k
                weights[j] = k if k >= 0 else -k
            else:
                a[j] += k
                weights[j] += abs(k)
        elif t[0] == "c":
            c += k * t[1]
            ca += abs(k * t[1])
        else:
            raise Refuse("not affine")
    if any(q.numerator.bit_length() + q.denominator.bit_length() > 4096 for q in (*a.values(), c)):
        raise Refuse("coefficient bits")
    return a, c, weights, ca


def _contains(e, j):
    todo = [e]
    while todo:
        t = todo.pop()
        if t[0] == "aff":
            if j in t[3]:
                return True
        elif t[0] == "v":
            if t[1] == j:
                return True
        elif t[0] != "c":
            todo.extend(t[1:])
    return False


def _add(parts):
    e = ("c", Q(0))
    for t, c in parts:
        e = ("+", e, ("*", ("c", c), t))
    return e


def _constant_mass(e, work=None):
    mass = Q(0)
    for term, scale in _sumterms(e):
        if work is not None:
            work.tick()
        if term[0] == "c":
            mass += abs(scale * term[1])
    return mass


def _ratio(e):
    offset = Q(0)
    found = None
    scale = Q(0)
    for t, c in _sumterms(e):
        if t[0] == "c":
            offset += c * t[1]
        elif t[0] == "/" and found is None:
            found = (t[1], t[2])
            scale = c
        elif t[0] == "*" and found is None and t[2][0] == "**" and t[2][2] == ("c", Q(-1)):
            found = (t[1], t[2][1])
            scale = c
        else:
            raise Refuse("not one complete ratio")
    if found is None or scale == 0:
        raise Refuse("missing ratio")
    return _add([(found[0], scale)]), found[1], offset


def _varmultiple(e):
    a, c, weights, ca = _affine(e)
    a = {j: v for j, v in a.items() if v}
    if (
        c
        or ca
        or len(a) != 1
        or {j for j, w in weights.items() if w} != set(a)
        or any(weights[j] != abs(v) for j, v in a.items())
    ):
        raise Refuse("not one variable")
    return next(iter(a.items()))


def _reward(e):
    """Match the WHOLE n*(a + b*exp(-beta*t/n)) term, including every child."""
    if e[0] != "*":
        raise Refuse("not perspective product")
    for nside, inside in [(e[1], e[2]), (e[2], e[1])]:
        try:
            n, nscale = _varmultiple(nside)
        except Refuse:
            continue
        c0 = Q(0)
        constant_mass = Q(0)
        expcoef = Q(0)
        argument = None
        for t, c in _sumterms(inside):
            if t[0] == "c":
                c0 += c * t[1]
                constant_mass += abs(c * t[1])
            elif t[0] == "exp" and argument is None:
                expcoef = c
                argument = t[1]
            else:
                raise Refuse("extra child in production term")
        if argument is None:
            raise Refuse("missing exponential")
        # Complete affine-over-one-variable exponent, including negation.
        num, den, off = _ratio(argument)
        if off or _constant_mass(argument):
            raise Refuse("exponential offset")
        tj, coef = _varmultiple(num)
        nj, ncoef = _varmultiple(den)
        if nj != n or ncoef == 0:
            raise Refuse("different perspective coordinate")
        beta = -coef / ncoef
        if beta <= 0:
            raise Refuse("exponential direction")
        return tj, n, beta, nscale * expcoef, nscale * c0, abs(nscale) * constant_mass
    raise Refuse("missing count factor")


@dataclass
class Row:
    a: dict
    b: Q
    weights: dict
    anchor: Q
    gamma: Q
    source: tuple
    side: str

    def allowance(self, lo, up):
        mags = {j: max(abs(lo[j]), abs(up[j])) for j in self.weights}
        maximum = max([Q(1), self.anchor] + [w * mags[j] for j, w in self.weights.items()])
        magnitude = self.anchor + sum(w * mags[j] for j, w in self.weights.items())
        return Q(ABS_TOL) * maximum + (1 + Q(ABS_TOL)) * self.gamma * magnitude


@dataclass
class Packet:
    variables: list
    rows: list
    original_rows: list
    lo: list
    up: list
    declared_lo: list
    declared_up: list
    integers: list
    numerator: dict
    n0: Q
    denominator: dict
    d0: Q
    rewards: list
    offset: Q
    alpha: Q
    sign: int
    carrier: int | None
    carrier_kind: str
    carrier_scale: Q
    carrier_offset: Q
    carrier_ast: tuple | None
    carrier_rhs: Q
    complete_affine: bool
    work: Work
    dl: Q = Q(0)
    du: Q = Q(0)


def _mentions(root, target, work):
    """Cheap private-carrier ownership scan, before coefficient arithmetic."""
    todo = [root]
    seen = set()
    while todo:
        node = todo.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        work.tick()
        if node is target:
            return True
        if isinstance(node, BinaryOp):
            todo.extend((node.left, node.right))
        elif isinstance(node, UnaryOp):
            todo.append(node.operand)
        elif isinstance(node, FunctionCall):
            todo.extend(node.args)
        elif not isinstance(node, (Variable, Constant)):
            raise Refuse("unsupported carrier observation")
    return False


def recognize(model, work):
    vs = model._variables
    if len(vs) > _NONZEROS // 4:
        raise Refuse("scaled box storage")
    work.tick(len(vs))
    if not vs or any(v.size != 1 for v in vs) or model._objective is None:
        raise Refuse("scalar model required")
    if getattr(model, "_builder_linear_blocks", []) or getattr(model, "_parameters", []):
        raise Refuse("builder or parameters")
    indices = {id(v): j for j, v in enumerate(vs)}
    before = work.visits
    obj = _ast(model._objective.expression, indices, work)
    objops = work.visits - before
    sign = 1 if model._objective.sense.value == "minimize" else -1
    try:
        _ratio(obj)
        possible_carrier = None
    except Refuse:
        oa, _, _, _ = _affine(obj)
        oa = {j: c for j, c in oa.items() if c}
        if len(oa) != 1 or next(iter(oa.values())) <= 0:
            raise Refuse("objective form")
        possible_carrier = next(iter(oa))
    if possible_carrier is not None:
        target = vs[possible_carrier]
        owners = 0
        for con in model._constraints:
            if type(con) is not Constraint:
                raise Refuse("nonplain row")
            owners += _mentions(con.body, target, work)
            if owners > 1:
                raise Refuse("nonprivate objective carrier")
        if owners != 1:
            raise Refuse("no private carrier row")
    raw = []
    rowops = []
    carrier_hits = 0
    for con in model._constraints:
        if type(con) is not Constraint or con.sense not in ("<=", ">=", "=="):
            raise Refuse("nonplain row")
        before = work.visits
        e = _ast(con.body, indices, work)
        rowops.append(work.visits - before)
        try:
            e = ("aff", *_affine(e))
        except Refuse:
            pass
        raw.append((e, con.sense, _q(con.rhs)))
        if possible_carrier is not None and _contains(e, possible_carrier):
            carrier_hits += 1
            if carrier_hits > 1:
                raise Refuse("nonprivate objective carrier")
    offset_mass = _constant_mass(obj, work)
    carrier = None
    kind = "direct"
    rho = Q(1)
    alpha = Q(1)
    offset = Q(0)
    skip = -1
    carrier_ast = None
    carrier_rhs = Q(0)
    carrier_offset = Q(0)
    try:
        N, D, offset = _ratio(obj)
    except Refuse:
        oa, offset, objective_weights, _ = _affine(obj)
        oa = {j: c for j, c in oa.items() if c}
        if len(oa) != 1:
            raise Refuse("objective carrier")
        carrier, alpha = next(iter(oa.items()))
        if (
            alpha <= 0
            or {j for j, w in objective_weights.items() if w} != {carrier}
            or objective_weights[carrier] != alpha
        ):
            raise Refuse("carrier objective direction or cancellation")
        hits = [i for i, (e, _, _) in enumerate(raw) if _contains(e, carrier)]
        if len(hits) != 1:
            raise Refuse("carrier not private")
        skip = hits[0]
        e, side, rhs = raw[skip]
        parts = []
        da = {}
        dc = Q(0)
        carrier_terms = 0
        for t, c in _sumterms(e):
            if not _contains(t, carrier):
                parts.append((t, c))
                continue
            carrier_terms += 1
            if carrier_terms > 1:
                raise Refuse("multiple carrier terms")
            if t == ("v", carrier):
                dc += c
                continue
            if t[0] != "*":
                raise Refuse("carrier product")
            if t[1] == ("v", carrier):
                other = t[2]
            elif t[2] == ("v", carrier):
                other = t[1]
            else:
                raise Refuse("nonlinear carrier use")
            aa, cc, dw, dca = _affine(other)
            if dca != abs(cc) or any(w != abs(aa.get(j, Q(0))) for j, w in dw.items()):
                raise Refuse("denominator cancellation")
            if carrier in aa:
                raise Refuse("carrier squared")
            for j, v in aa.items():
                da[j] = da.get(j, Q(0)) + c * v
            dc += c * cc
        rem = _add(parts + [(("c", -rhs), Q(1))])
        carrier_ast = e
        carrier_rhs = rhs
        if da:
            if side != "==":
                raise Refuse("product carrier must be equality")
            D = _add([(("v", j), v) for j, v in da.items()] + [(("c", dc), Q(1))])
            N = _add([(rem, Q(-1))])
            kind = "product"
        else:
            if dc == 0:
                raise Refuse("missing carrier coefficient")
            direction = 1 if side == "<=" else -1 if side == ">=" else 0
            if direction and direction * dc * sign >= 0:
                raise Refuse("opposite carrier direction")
            f = _add([(rem, -1 / dc)])
            N, D, inneroff = _ratio(f)
            offset += alpha * inneroff
            offset_mass += alpha * _constant_mass(f, work)
            carrier_offset = inneroff
            rho = abs(dc)
            kind = "quotient"
    da, dc, dw, dca = _affine(D)
    # The quotient error cover uses the denominator's combined magnitude.
    # Do not erase large evaluation paths before applying that cover.
    if dca != abs(dc) or any(w != abs(da.get(j, Q(0))) for j, w in dw.items()):
        raise Refuse("denominator cancellation")
    if not any(da.values()):
        raise Refuse("constant denominator")
    # A denominator known negative from the declared finite box may be flipped.
    dlo = []
    dup = []
    lo = []
    up = []
    ints = []
    for j, v in enumerate(vs):
        lower = float(v.lb)
        u = float(v.ub)
        lower = -math.inf if math.isnan(lower) else lower
        u = math.inf if math.isnan(u) else u
        dlo.append(None if not math.isfinite(lower) else Q(lower))
        dup.append(None if not math.isfinite(u) else Q(u))
        lo.append(
            None
            if dlo[-1] is None
            else dlo[-1]
            - Q(ABS_TOL)
            - Q(BOUND_REL_TOL) * abs(dlo[-1])
            - 16 * Q(_EPS) * (1 + abs(dlo[-1]))
        )
        up.append(
            None
            if dup[-1] is None
            else dup[-1]
            + Q(ABS_TOL)
            + Q(BOUND_REL_TOL) * abs(dup[-1])
            + 16 * Q(_EPS) * (1 + abs(dup[-1]))
        )
        if v.var_type in (VarType.INTEGER, VarType.BINARY):
            ints.append(j)
            if dlo[-1] is not None:
                lo[-1] = max(lo[-1], Q(math.ceil(lo[-1] - Q(INT_TOL))) - Q(INT_TOL))
            if dup[-1] is not None:
                up[-1] = min(up[-1], Q(math.floor(up[-1] + Q(INT_TOL))) + Q(INT_TOL))
    if carrier is not None and carrier in da:
        raise Refuse("carrier denominator")
    nominal_upper = dc
    for j, c in da.items():
        edge = dup[j] if c > 0 else dlo[j]
        if edge is None:
            nominal_upper = None
            break
        nominal_upper += c * edge
    if nominal_upper is not None and nominal_upper <= 0:
        da = {j: -c for j, c in da.items()}
        dc = -dc
        N = _add([(N, Q(-1))])
    numerator = {}
    n0 = Q(0)
    rewards = []
    noise_weights = {}
    noise_c = Q(0)
    for t, c in _sumterms(N):
        try:
            a, k, weights, ca = _affine(t)
            noise_c += abs(alpha * c) * ca
            for j, w in weights.items():
                noise_weights[j] = noise_weights.get(j, Q(0)) + abs(alpha * c) * w
            for j, v in a.items():
                numerator[j] = numerator.get(j, Q(0)) + sign * alpha * c * v
            n0 += sign * alpha * c * k
        except Refuse:
            tj, n, beta, ec, k, constant_mass = _reward(t)
            p = sign * alpha * c * ec
            if p < 0:
                raise Refuse("nonconvex reward orientation")
            if p:
                rewards.append((tj, n, beta, p))
            noise_weights[n] = noise_weights.get(n, Q(0)) + abs(alpha * c) * (
                abs(k + ec) + constant_mass
            )
            numerator[n] = numerator.get(n, Q(0)) + sign * alpha * c * (k + ec)
    rows = []
    complete = True
    for i, (e, side, rhs) in enumerate(raw):
        if i == skip:
            continue
        try:
            a, c, w, ca = _affine(e)
        except Refuse:
            complete = False
            continue
        if carrier is not None and carrier in a:
            raise Refuse("carrier observation")
        ops = max(1, rowops[i] * 8)
        gamma = Q(ops) * Q(_EPS) / (1 - Q(ops) * Q(_EPS))
        anchor = Q(1) + abs(rhs) + ca
        for orientation in [1, -1] if side == "==" else [1] if side == "<=" else [-1]:
            rows.append(
                Row(
                    a if orientation == 1 else {j: -v for j, v in a.items()},
                    orientation * (rhs - c),
                    w,
                    anchor,
                    gamma,
                    e,
                    side,
                )
            )
    work.tick(sum(len(r.a) for r in rows))
    if sum(len(r.a) for r in rows) > _NONZEROS:
        raise Refuse("packet storage")
    if carrier is not None and (
        carrier in ints or dlo[carrier] is not None or dup[carrier] is not None
    ):
        complete = False  # bound implication survives; exact elimination does not
    pack = Packet(
        vs,
        rows,
        raw,
        lo,
        up,
        dlo,
        dup,
        ints,
        numerator,
        n0,
        da,
        dc,
        rewards,
        sign * offset,
        alpha,
        sign,
        carrier,
        kind,
        rho,
        carrier_offset,
        carrier_ast,
        carrier_rhs,
        complete,
        work,
    )
    if any(lo[j] is None or up[j] is None for j in range(len(vs)) if j != carrier):
        _propagate(pack)
    used = [j for j in range(len(vs)) if j != carrier]
    if any(lo[j] is None or up[j] is None or lo[j] > up[j] for j in used):
        raise Refuse("no accepted finite box")
    dmin = dc + sum(c * (lo[j] if c > 0 else up[j]) for j, c in da.items())
    dmax = dc + sum(c * (up[j] if c > 0 else lo[j]) for j, c in da.items())
    if dmax < 0:
        da = {j: -c for j, c in da.items()}
        pack.denominator = da
        pack.d0 = -dc
        pack.numerator = {j: -c for j, c in numerator.items()}
        pack.n0 = -n0
        if rewards:
            raise Refuse("negative production denominator")
        dmin, dmax = -dmax, -dmin
    if dmin <= 0:
        raise Refuse("denominator sign")
    if dmin < _COEFF_LOW or dmax > _MAG_HIGH:
        raise Refuse("denominator exponent")
    if any(max(abs(lo[j]), abs(up[j])) > _COEFF_HIGH for j in used):
        raise Refuse("box exponent")
    pack.dl = dmin
    pack.du = dmax
    pack.noise_weights = noise_weights
    pack.noise_c = noise_c
    pack.expr_ops = 16 + 8 * (rowops[skip] + objops if skip >= 0 else objops) + len(da) * 8
    pack.offset_mass = offset_mass
    for t, n, b, p in rewards:
        if dlo[n] is None or dlo[n] <= 0 or lo[n] <= 0:
            raise Refuse("count positivity")
        if dlo[t] is None or dlo[t] < 0:
            raise Refuse("time domain")
    return pack


def _propagate(p):
    """Containing interval propagation, including relative stored-row tolerance.

    Sum a*x - tau*w*abs(x) <= b + tau*anchor contains every accepted
    row. Each summand is monotone when abs(a)>tau*w; isolate it exactly.
    """
    for sweep in range(12):
        changed = False
        for r in p.rows:
            p.work.tick(len(r.a))
            tau = Q(ABS_TOL) + (1 + Q(ABS_TOL)) * r.gamma
            terms = {}
            missing = 0
            total = Q(0)
            for j, a in r.a.items():
                w = r.weights[j]
                if a == 0 or abs(a) <= tau * w:
                    terms[j] = None
                    missing += 1
                    continue
                edge = p.lo[j] if a > 0 else p.up[j]
                if edge is None:
                    terms[j] = None
                    missing += 1
                else:
                    terms[j] = a * edge - tau * w * abs(edge)
                    total += terms[j]
            for j, a in r.a.items():
                if a == 0 or abs(a) <= tau * r.weights[j]:
                    continue
                if missing - (terms[j] is None):
                    continue
                c = r.b + tau * r.anchor - total + (terms[j] or 0)
                t = tau * r.weights[j] / abs(a)
                bound = c / (1 - t if c >= 0 else 1 + t) / a
                # Small dyadic outer rounding bounds arithmetic and keeps sweeps cheap.
                den = 2**40
                bound = Q(math.ceil(bound * den) if a > 0 else math.floor(bound * den), den)
                if a > 0 and (p.up[j] is None or bound < p.up[j]):
                    p.up[j] = bound
                    changed = True
                if a < 0 and (p.lo[j] is None or bound > p.lo[j]):
                    p.lo[j] = bound
                    changed = True
        if not changed:
            break


def _interval_dot(a, b):
    """Outward dot enclosure using the standard finite-sum rounding bound."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size == 0:
        return 0.0, 0.0
    products = a * b
    if not np.isfinite(products).all():
        raise Refuse("dot range")
    g = (2 * a.size + 4) * _EPS
    if g >= 0.01:
        raise Refuse("dot count")
    mag = math.nextafter(float(np.sum(np.abs(products))) / (1 - g), math.inf)
    error = math.nextafter(g * mag + a.size * _TINY, math.inf)
    val = float(np.sum(products))
    return math.nextafter(val - error, -math.inf), math.nextafter(val + error, math.inf)


def verify_dual(A, lower, u, c, clo, chi, pi, lo, up, offset=0.0):
    """Signed-row dual plus interval residual-box support; no LP status trust."""
    pi = np.asarray(pi, float).copy()
    pi[(pi > 0) & ~np.isfinite(lower)] = 0
    pi[(pi < 0) & ~np.isfinite(u)] = 0
    if not np.isfinite(pi).all():
        raise Refuse("nonfinite dual")
    sides = np.where(
        pi >= 0, np.where(np.isfinite(lower), lower, 0), np.where(np.isfinite(u), u, 0)
    )
    base = _interval_dot(pi, sides)[0]
    coo = A.tocoo()
    v = pi[coo.row] * coo.data
    counts = np.bincount(coo.col, minlength=A.shape[1])
    g = (2 * counts + 4) * _EPS
    sums = np.bincount(coo.col, weights=v, minlength=A.shape[1])
    mag = np.bincount(coo.col, weights=np.abs(v), minlength=A.shape[1])
    error = np.nextafter(g * np.nextafter(mag / (1 - g), np.inf) + counts * _TINY, np.inf)
    rlo = np.nextafter(clo - np.nextafter(sums + error, np.inf), -np.inf)
    rhi = np.nextafter(chi - np.nextafter(sums - error, -np.inf), np.inf)
    support = np.minimum.reduce([rlo * lo, rlo * up, rhi * lo, rhi * up])
    support = np.nextafter(support, -np.inf)
    if not np.isfinite(support).all():
        raise Refuse("residual range")
    return math.nextafter(
        math.nextafter(offset + base, -math.inf) + _interval_dot(support, np.ones(len(support)))[0],
        -math.inf,
    )


def _exp_bounds(a):
    # Positive series and geometric tail, followed by outward dyadic rounding.
    a = Q(a)
    term = Q(1)
    s = term
    for k in range(1, 97):
        term = term * a / k
        s += term
    if a < 0 or a >= 32:
        raise Refuse("anchor range")
    tail = term * a / 97 / (1 - a / 98)
    d = 2**80
    return Q(math.floor(d / (s + tail)), d), Q(math.ceil(d / s), d)


@dataclass
class Relaxation:
    p: Packet
    rows: list = field(default_factory=list)
    sides: list = field(default_factory=list)
    bounds: list = field(default_factory=list)
    cost: list = field(default_factory=list)
    mp: dict = field(default_factory=dict)
    rewards: list = field(default_factory=list)
    nonzeros: int = 0

    def var(self, lo, up, c=Q(0)):
        self.bounds.append((_down(lo), _up(up)))
        self.cost.append(Q(c))
        return len(self.bounds) - 1

    def row(self, a, lo=None, up=None):
        self.p.work.tick(len(a) + 1)
        self.nonzeros += len(a)
        if self.nonzeros > _NONZEROS:
            raise Refuse("emitted LP storage")
        a = {j: (c if isinstance(c, Q) else Q(c)) for j, c in a.items() if c}
        err = Q(0)
        out = {}
        for j, c in a.items():
            out[j] = float(c)
            if c.numerator.bit_length() > 53 or c.denominator.bit_count() != 1:
                err += abs(c - Q(out[j])) * max(
                    abs(Q(self.bounds[j][0])), abs(Q(self.bounds[j][1]))
                )
        self.rows.append(out)
        self.sides.append(
            (
                -math.inf if lo is None else _down(Q(lo) - err),
                math.inf if up is None else _up(Q(up) + err),
            )
        )

    def tangent(self, h, t, n, b, a):
        el, eu = _exp_bounds(a)
        aa = 1 - (1 + a) * el
        bb = b * eu
        # Negative accepted times require the signed coefficient-rounding debt.
        self.row({h: 1, n: -aa, t: -bb}, up=0)
        debt = (eu - el) * b * max(Q(0), -Q(self.bounds[t][0]))
        if debt:
            self.sides[-1] = (self.sides[-1][0], _up(Q(self.sides[-1][1]) + debt))

    def solve(self, branches=()):
        from discopt.solvers.lp_backend import get_lp_solver

        p = self.p
        p.work.tick()
        rows = self.rows.copy()
        sides = self.sides.copy()
        for j, lower, upper in branches:
            # Branch over containing original-coordinate neighborhoods.
            for edge, is_lower in [(lower, True), (upper, False)]:
                if edge is None:
                    continue
                f = float(edge)
                debt = abs(Q(f) - edge) * Q(self.bounds[self.s][1])
                rows.append({self.mp[j]: 1, self.s: -f})
                sides.append((_down(-debt), math.inf) if is_lower else (-math.inf, _up(debt)))
        data = []
        ix = []
        ptr = [0]
        for row in rows:
            p.work.tick(len(row))
            data.extend(row.values())
            ix.extend(row)
            ptr.append(len(data))
        if len(data) > _NONZEROS:
            raise Refuse("node LP storage")
        A = sp.csr_matrix((data, ix, ptr), shape=(len(rows), len(self.cost)))
        row_lower = np.array([a for a, b in sides])
        u = np.array([b for a, b in sides])
        # Backends consume <= rows; keep a complete map back to the signed rows.
        upper = np.flatnonzero(np.isfinite(u))
        lower = np.flatnonzero(np.isfinite(row_lower))
        AA = sp.vstack([A[upper], -A[lower]], format="csr")
        rhs = np.r_[u[upper], -row_lower[lower]]
        c = np.array([float(q) for q in self.cost])
        clo = np.array([_down(q) for q in self.cost])
        chi = np.array([_up(q) for q in self.cost])
        out = get_lp_solver()(
            c,
            A_ub=AA,
            b_ub=rhs,
            bounds=self.bounds,
            time_limit=max(0.0, p.work.deadline - time.perf_counter()),
            max_iter=max(1, _PIVOTS - p.work.pivots),
        )
        p.work.pivots += int(out.iterations or 0)
        if out.dual_values is None or len(out.dual_values) != len(rhs):
            return None, None
        dual = np.zeros(len(rows))
        np.add.at(dual, upper, out.dual_values[: len(upper)])
        np.add.at(dual, lower, -out.dual_values[len(upper) :])
        p.work.tick(A.nnz + A.shape[1])
        b = verify_dual(
            A,
            row_lower,
            u,
            c,
            clo,
            chi,
            dual,
            np.array([v[0] for v in self.bounds]),
            np.array([v[1] for v in self.bounds]),
            _down(p.offset),
        )
        return b, out.x


def build_relaxation(p):
    r = Relaxation(p)
    L = 1 / p.du
    U = 1 / p.dl
    for j in range(len(p.variables)):
        if j == p.carrier:
            continue
        r.mp[j] = r.var(
            min(p.lo[j] * L, p.lo[j] * U), max(p.up[j] * L, p.up[j] * U), p.numerator.get(j, Q(0))
        )
    r.s = r.var(L, U, p.n0)
    d = {r.mp[j]: c for j, c in p.denominator.items()}
    d[r.s] = p.d0
    r.row(d, 1, 1)
    for j, k in r.mp.items():
        r.row({k: 1, r.s: -p.lo[j]}, lo=0)
        r.row({k: 1, r.s: -p.up[j]}, up=0)
    mags = np.array(
        [
            0.0 if j == p.carrier else _up(max(abs(p.lo[j]), abs(p.up[j])))
            for j in range(len(p.variables))
        ]
    )
    for row in p.rows:
        a = {r.mp[j]: v for j, v in row.a.items() if j != p.carrier}
        a[r.s] = -row.b
        # allowance * s is a containing mapped original row, not a new tolerance.
        weights = np.array([_up(w) for w in row.weights.values()])
        ix = list(row.weights)
        products = np.nextafter(weights * mags[ix], np.inf)
        anchor = _up(row.anchor)
        gamma = _up(row.gamma)
        scale = max(1.0, anchor, float(np.max(products, initial=0.0)))
        total = _interval_dot(weights, mags[ix])[1]
        debt = math.nextafter(ABS_TOL * scale, math.inf)
        debt = math.nextafter(
            debt
            + math.nextafter(
                (1 + ABS_TOL) * gamma * math.nextafter(total + anchor, math.inf), math.inf
            ),
            math.inf,
        )
        a[r.s] -= Q(debt)
        r.row(a, up=0)
    for tj, nj, b, pweight in p.rewards:
        t = r.mp[tj]
        n = r.mp[nj]
        # Exact source reward can be slightly negative in the accepted box.
        neg = max(Q(0), -p.lo[tj])
        excess = float(b * neg / p.lo[nj])
        if excess > 1:
            raise Refuse("accepted exponential range")
        low = -Q(2) * b * neg * U
        h = r.var(low, p.up[nj] * U, -pweight)
        r.row({h: 1, n: -1}, up=0)
        for k in range(17):
            r.tangent(h, t, n, b, Q(k, 2))
        r.rewards.append((h, t, n, b))
    return r


def _carrier_correct(p, b):
    # Operation-count error cover for scalar IEEE evaluation. The admitted
    # exponential arguments have upper bound one; overflow/undefined domains
    # refuse during construction. A positive-series enclosure proves tangents.
    mags = {j: max(abs(p.lo[j]), abs(p.up[j])) for j in range(len(p.variables)) if j != p.carrier}
    magnitude = p.noise_c + sum(w * mags[j] for j, w in p.noise_weights.items())
    for t, n, beta, w in p.rewards:
        magnitude += 8 * w * (mags[n] + beta * mags[t])
    dmag = abs(p.d0) + sum(abs(c) * mags[j] for j, c in p.denominator.items())
    count = 8 * p.expr_ops + 64
    unit = Q(_EPS)
    gamma = count * unit / (1 - count * unit)
    if max(magnitude, dmag) > _MAG_HIGH:
        raise Refuse("evaluation exponent")
    magnitude += 1  # covers all underflow errors in the admitted exponent range
    derr = gamma * dmag
    if derr >= p.dl / 2:
        raise Refuse("denominator evaluator range")
    noise = gamma * (magnitude + magnitude * dmag / p.dl) / (p.dl - derr)
    noise += gamma * getattr(p, "offset_mass", abs(p.offset))
    noise += unit * (magnitude * (1 + gamma)) / (p.dl - derr) + 8 * unit * (
        abs(p.offset) + magnitude / p.dl
    )
    if p.carrier is None:
        return _down(Q(b) - noise)
    # Bound the canonical relative stored-row tolerance on its actual units.
    # For D=c*x, max |d_j*x_j|/D is exactly one, not M/delta.
    dratio = (
        Q(1)
        if p.d0 == 0 and len(p.denominator) == 1
        else max(Q(1), max([abs(c) * mags[j] / p.dl for j, c in p.denominator.items()] + [Q(1)]))
    )
    gradient = {j: abs(c) * mags[j] for j, c in p.numerator.items()}
    nmag = abs(p.n0) + sum(abs(c) * mags[j] for j, c in p.numerator.items())
    for t, n, beta, w in p.rewards:
        q = beta * max(Q(0), -p.lo[t]) / p.lo[n]
        if q > 1:
            raise Refuse("exponential accepted range")
        exp_upper = min(Q(3), 1 / (1 - q)) if q < 1 else Q(3)
        gradient[t] = gradient.get(t, Q(0)) + w * beta * exp_upper * mags[t]
        gradient[n] = gradient.get(n, Q(0)) + w * mags[n]
        nmag += w * max(mags[n], 2 * beta * max(Q(0), -p.lo[t]))
    gradmax = max([Q(0), *gradient.values()])
    if p.carrier_kind == "product":
        err = Q(ABS_TOL) * (p.alpha * max(Q(1), abs(p.carrier_rhs)) / p.dl + gradmax / p.dl)
        tau = Q(ABS_TOL) * dratio + gamma * (1 + dmag / p.dl)
    else:
        err = Q(ABS_TOL) * (
            p.alpha * max(Q(1), abs(p.carrier_rhs)) / p.carrier_scale
            + gradmax / p.dl
            + nmag * dratio / p.dl
        )
        tau = Q(ABS_TOL) + gamma
    err += noise + tau * abs(p.alpha * p.carrier_offset)
    if tau >= 1:
        raise Refuse("carrier relative allowance")
    bb = Q(b) - p.offset - err
    return _down(p.offset + min(bb, bb / (1 - tau), bb / (1 + tau)))


@dataclass
class Attempt:
    applicable: bool = False
    bound: float | None = None
    root_bound: float | None = None
    point: np.ndarray | None = None
    objective: float | None = None
    nodes: int = 0
    closed_by: str = "none"
    visits: int = 0
    seconds: float = 0.0


def _candidate(p, r, x):
    if not p.complete_affine or p.rewards or x is None:
        return None
    if not np.isfinite(x).all() or x[r.s] <= 0:
        return None
    vals = np.array(
        [0.0 if j == p.carrier else x[r.mp[j]] / x[r.s] for j in range(len(p.variables))]
    )
    labels = {j: int(round(vals[j])) for j in p.integers}
    # The label is a proposal; solve a new original-space affine LP, with a
    # margin on inequalities. No scaled coordinate is clipped into feasibility.
    from discopt.solvers.lp_backend import get_lp_solver

    n = len(vals)
    rows = []
    rhs = []
    eq = []
    erhs = []
    for ast, side, b in p.original_rows:
        if p.carrier is not None and _contains(ast, p.carrier):
            continue
        a, c, _, _ = _affine(ast)
        p.work.tick(len(a))
        row = {j: float(v) for j, v in a.items()}
        bound = float(b - c)
        if side == "==":
            eq.append(row)
            erhs.append(bound)
        else:
            direction = 1 if side == "<=" else -1
            rows.append({j: direction * v for j, v in row.items()})
            rhs.append(direction * bound - 1e-8)

    def matrix(rows):
        rr = []
        cc = []
        dd = []
        for i, a in enumerate(rows):
            for j, c in a.items():
                rr.append(i)
                cc.append(j)
                dd.append(c)
        return sp.csr_matrix((dd, (rr, cc)), shape=(len(rows), n))

    bounds = []
    for j in range(n):
        if j == p.carrier:
            bounds.append((0.0, 0.0))
        elif j in labels:
            bounds.append((labels[j], labels[j]))
        else:
            bounds.append(
                (
                    _down(p.declared_lo[j] if p.declared_lo[j] is not None else p.lo[j]),
                    _up(p.declared_up[j] if p.declared_up[j] is not None else p.up[j]),
                )
            )
    lam = float(sum(c * Q(vals[j]) for j, c in p.numerator.items()) + p.n0) / float(
        sum(c * Q(vals[j]) for j, c in p.denominator.items()) + p.d0
    )
    cost = np.zeros(n)
    for j, c in p.numerator.items():
        cost[j] = float(c)
    for j, c in p.denominator.items():
        cost[j] -= lam * float(c)
    out = get_lp_solver()(
        cost,
        A_ub=matrix(rows),
        b_ub=np.array(rhs),
        A_eq=matrix(eq),
        b_eq=np.array(erhs),
        bounds=bounds,
        time_limit=max(0.0, p.work.deadline - time.perf_counter()),
        max_iter=max(1, _PIVOTS - p.work.pivots),
    )
    p.work.pivots += int(out.iterations or 0)
    if out.x is None:
        return None
    vals = np.asarray(out.x, float)
    qv = [Q(float(v)) for v in vals]
    for j, v in enumerate(qv):
        if j == p.carrier:
            continue
        if p.declared_lo[j] is not None and v < p.declared_lo[j]:
            return None
        if p.declared_up[j] is not None and v > p.declared_up[j]:
            return None
        if j in labels and v.denominator != 1:
            return None
    for ast, side, rhsq in p.original_rows:
        if p.carrier is not None and _contains(ast, p.carrier):
            continue
        a, c, _, _ = _affine(ast)
        p.work.tick(len(a))
        res = c + sum(v * qv[j] for j, v in a.items()) - rhsq
        if (side == "<=" and res > 0) or (side == ">=" and res < 0) or (side == "==" and res):
            return None
    denom = p.d0 + sum(c * qv[j] for j, c in p.denominator.items())
    if denom <= 0:
        return None
    objective = p.offset + (p.n0 + sum(c * qv[j] for j, c in p.numerator.items())) / denom
    if p.carrier is not None:
        z = (objective - p.offset) / p.alpha * p.sign + p.carrier_offset
        vals[p.carrier] = _up(z) if p.sign > 0 else _down(z)
        # Product equalities cannot manufacture slack by rounding.
        if p.carrier_kind == "product" and Q(float(vals[p.carrier])) != z:
            return None
        objective = p.offset + p.alpha * p.sign * (Q(float(vals[p.carrier])) - p.carrier_offset)
    from discopt.validation.feasibility import verify_point

    verdict = verify_point(
        p.model, vals, with_objective=True, evaluator=getattr(p, "evaluator", None)
    )
    if not verdict.ok:
        return None
    if verdict.objective is None or not math.isfinite(verdict.objective):
        return None
    return vals, max(_up(objective), p.sign * float(verdict.objective))


def attempt(model, time_limit=60.0, gap_tolerance=1e-4, abs_gap_tolerance=1e-6, max_nodes=100000):
    start = time.perf_counter()
    result = Attempt()
    work = Work(start + max(0.0, time_limit))
    try:
        p = recognize(model, work)
        p.model = model
        # Authenticate the actual source evaluator: the debt below covers the
        # native binary64 tape, not a silently selected legacy/JAX evaluator.
        from discopt._tape_nlp_evaluator import cached_tape_evaluator, tape_backend_requested

        if not tape_backend_requested():
            raise Refuse("source evaluator contract")
        p.evaluator = cached_tape_evaluator(model)
        if p.evaluator is None:
            raise Refuse("source evaluator contract")
        work.tick(sum(len(row.a) for row in p.rows))
        result.applicable = True
        r = build_relaxation(p)
        bound, x = r.solve()
        if bound is None:
            return result
        best = _carrier_correct(p, bound)
        result.bound = best
        result.root_bound = best
        for _ in range(_ANCHORS if r.rewards else 0):
            if x is None:
                break
            for h, t, n, b in r.rewards:
                if x[n] <= 0:
                    continue
                a = Q(round(min(31.0, max(0.0, float(b) * x[t] / x[n])) * 2**20), 2**20)
                r.tangent(h, t, n, b, a)
            bb, xx = r.solve()
            if bb is None:
                break
            best = max(best, _carrier_correct(p, bb))
            result.bound = best
            result.root_bound = best
            x = xx
        if not p.complete_affine or p.rewards:
            return result
        # Search the exact affine reformulation. Children start with their parent
        # proof and remain in the cover when an LP fails or the budget expires.
        queue = [(best, 0, (), x)]
        serial = 0
        inc = None
        incvalue = math.inf
        processed = 0
        while queue and processed < min(_NODES, max_nodes):
            work.tick()
            floor, node_serial, branches, x = heapq.heappop(queue)
            processed += 1
            if floor >= incvalue:
                continue
            proposal = _candidate(p, r, x)
            if proposal is not None and proposal[1] < incvalue:
                inc, incvalue = proposal
                result.point = inc
                result.objective = incvalue
            live = min([floor] + [node[0] for node in queue])
            global_bound = max(best, min(incvalue, live))
            if inc is not None:
                absolute = max(0.0, incvalue - global_bound)
                relative = absolute / max(abs(incvalue), abs(global_bound), 1e-10)
                if absolute <= abs_gap_tolerance or relative <= gap_tolerance:
                    result.bound = global_bound
                    result.closed_by = "root_gap" if best == global_bound else "cover_gap"
                    break
            if x is None:
                heapq.heappush(queue, (floor, node_serial, branches, None))
                break
            fractions = [
                (abs(x[r.mp[j]] / x[r.s] - round(x[r.mp[j]] / x[r.s])), j) for j in p.integers
            ]
            if not fractions:
                break
            frac, j = max(fractions)
            if frac < 1e-8:
                # An LP-integral leaf still needs its certified bound to meet the
                # requested gap. It cannot disappear on a numerical optimum.
                heapq.heappush(queue, (floor, node_serial, branches, None))
                break
            cut = math.floor(x[r.mp[j]] / x[r.s])
            eta = Q(INT_TOL)
            for child in [(j, None, cut + eta), (j, cut + 1 - eta, None)]:
                serial += 1
                new = branches + (child,)
                heapq.heappush(queue, (floor, serial, new, None))
                bb, xx = r.solve(new)
                # Replace only this child's inherited proof, after verification.
                queue = [node for node in queue if node[1] != serial]
                heapq.heapify(queue)
                childfloor = floor if bb is None else max(floor, _carrier_correct(p, bb))
                if childfloor < incvalue:
                    heapq.heappush(queue, (childfloor, serial, new, xx))
            result.bound = max(best, min([incvalue] + [node[0] for node in queue]))
            result.nodes = processed
        result.nodes = processed
    except Refuse:
        pass
    finally:
        result.visits = work.visits
        result.seconds = time.perf_counter() - start
    return result


def solve_with_fractional(solve, model, args, kwargs):
    """One scoped entry/exit: all ordinary return routes keep the proved bound."""
    import inspect
    from dataclasses import replace

    from discopt.modeling.core import SolveResult
    from discopt.solvers._gap import reported_gap

    started = time.perf_counter()

    def unchanged():
        elapsed = time.perf_counter() - started
        if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
            print(
                f"[feature] name=fractional-homogenization applicable=0 acted=0 seconds={elapsed:.6f}"
            )
        return solve(model, *args, **kwargs)

    # Nondefault engines and callbacks keep their existing option semantics.
    allowed = {
        "time_limit",
        "gap_tolerance",
        "abs_gap_tolerance",
        "threads",
        "deterministic",
        "max_nodes",
    }
    signature = inspect.signature(solve)
    if len(args) > 6:
        return unchanged()
    for key, value in kwargs.items():
        if key in allowed or key == "tuning" and value is None:
            continue
        parameter = signature.parameters.get(key)
        if parameter is None or (
            value is not parameter.default
            and (parameter.default is None or not np.isscalar(value) or value != parameter.default)
        ):
            return unchanged()
    bound = signature.bind(model, *args, **kwargs)
    bound.apply_defaults()
    options = bound.arguments
    if args:
        return unchanged()
    if not isinstance(options["deterministic"], bool):
        return unchanged()
    limit = float(options["time_limit"])
    gap = float(options["gap_tolerance"])
    absolute = options["abs_gap_tolerance"]
    absolute = 1e-6 if absolute is None else float(absolute)
    if (
        not math.isfinite(limit)
        or limit <= 0
        or not math.isfinite(gap)
        or gap < 0
        or not math.isfinite(absolute)
        or absolute < 0
    ):
        return unchanged()
    if (
        not isinstance(options["threads"], int)
        or options["threads"] <= 0
        or not isinstance(options["max_nodes"], int)
        or options["max_nodes"] < 0
    ):
        return unchanged()
    out = attempt(model, limit, gap, absolute, options["max_nodes"])
    if not out.applicable:
        # A refused recognizer must not change option presence, budgets, route
        # selection, or any general solver switch on an unrelated model.
        return unchanged()
    sign = 1 if model._objective is None or model._objective.sense.value == "minimize" else -1
    if out.point is not None and out.closed_by != "none":
        x = {
            v.name: np.asarray(out.point[j]).reshape(v.shape)
            for j, v in enumerate(model._variables)
        }
        res = SolveResult(
            status="optimal",
            objective=sign * out.objective,
            bound=sign * out.bound,
            gap=reported_gap(out.objective, out.bound),
            x=x,
            wall_time=time.perf_counter() - started,
            node_count=out.nodes,
            root_bound=sign * out.root_bound,
            gap_certified=True,
            bound_valid=True,
            bound_source="root_relaxation",
            solver_stats={"fractional/nodes": out.nodes, "fractional/closed_by": out.closed_by},
        )
        acted = True
    else:
        call = dict(kwargs)
        call["time_limit"] = max(0.0, limit - (time.perf_counter() - started))
        res = solve(model, **call)
        acted = False
        if out.bound is not None and res.status not in (
            "error",
            "infeasible",
            "unbounded",
            "local_infeasible",
        ):
            old = (
                sign * res.bound
                if res.bound_valid and res.bound is not None and math.isfinite(res.bound)
                else None
            )
            if old is None or (math.isfinite(old) and out.bound > old):
                values = {
                    "bound": sign * out.bound,
                    "bound_valid": True,
                    "bound_source": "root_relaxation",
                }
                if res.objective is not None and math.isfinite(res.objective):
                    incumbent = sign * res.objective
                    distance = max(0.0, incumbent - out.bound)
                    values["gap"] = reported_gap(incumbent, out.bound)
                    if res.x is not None and (
                        distance <= absolute
                        or distance <= gap * max(abs(incumbent), abs(out.bound), 1e-10)
                    ):
                        values.update(status="optimal", gap_certified=True)
                        out.closed_by = "bound_native_incumbent"
                res = replace(res, **values)
                acted = True
        res = replace(res, wall_time=res.wall_time + out.seconds)
    stats = dict(res.solver_stats or {})
    stats.update({"fractional/visits": out.visits, "fractional/closed_by": out.closed_by})
    res = replace(res, solver_stats=stats)
    if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
        print(
            f"[feature] name=fractional-homogenization applicable={int(out.applicable)} "
            f"acted={int(acted)} seconds={out.seconds:.6f}"
        )
    return res
