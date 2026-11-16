"""Private-copy disjunction compaction with separate bound and proposal models.

Default-off, selected at import by Model.solve. Refusal returns before the
ordinary solve starts and never edits its model, arguments or route budgets.
All structural equalities and polynomial coefficients use stored dyadics.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np

from discopt.validation import feasibility as _feasibility

FLAG = "DISCOPT_ONOFF_HULL"
_STATE = threading.local()
_MAX_VISITS = 250_000
_GATE_SECONDS = 0.1
_MAX_COEFFICIENT_BITS = 4096
_MAX_DERIVATIVE_ENTRIES = 2_000_000


class Refusal(Exception):
    pass


@dataclass
class Budget:
    deadline: float
    visits: int = 0

    def charge(self, n=1):
        self.visits += n
        if self.visits > _MAX_VISITS or time.perf_counter() > self.deadline:
            raise Refusal("recognition budget")


def dyadic(x):
    x = float(x)
    if not math.isfinite(x):
        raise Refusal("nonfinite coefficient")
    return Q(x)


def ast(e, ids, budget, memo):
    from discopt.modeling.core import BinaryOp, Constant, UnaryOp, Variable

    key = id(e)
    if key in memo:
        return memo[key]
    budget.charge()
    if isinstance(e, Variable):
        if key not in ids or e.shape != ():
            raise Refusal("non-scalar variable")
        out = ("v", ids[key])
    elif isinstance(e, Constant):
        if np.size(e.value) != 1:
            raise Refusal("non-scalar constant")
        out = ("n", dyadic(np.asarray(e.value).item()))
    elif isinstance(e, BinaryOp) and e.op in ("+", "-", "*", "/", "**"):
        out = (e.op, ast(e.left, ids, budget, memo), ast(e.right, ids, budget, memo))
    elif isinstance(e, UnaryOp) and e.op == "neg":
        out = ("neg", ast(e.operand, ids, budget, memo))
    else:
        raise Refusal("unsupported expression")
    memo[key] = out
    return out


def support(e, budget=None):
    stack = [e]
    out = set()
    seen = set()
    while stack:
        if budget is not None:
            budget.charge()
        a = stack.pop()
        if id(a) in seen:
            continue
        seen.add(id(a))
        if a[0] == "v":
            out.add(a[1])
        elif a[0] != "n":
            stack.extend(a[1:])
    return out


def _coefficient(value):
    if (
        not isinstance(value, (int, Q))
        or max(value.numerator.bit_length(), value.denominator.bit_length()) > _MAX_COEFFICIENT_BITS
    ):
        raise Refusal("exact arithmetic budget")
    return value


def _product_bits(a, b):
    if not a or not b:
        return 0
    if abs(a) == 1:
        return b.bit_length()
    if abs(b) == 1:
        return a.bit_length()
    return a.bit_length() + b.bit_length()


def _check_product(a, b):
    if _product_bits(a, b) > _MAX_COEFFICIENT_BITS:
        raise Refusal("exact arithmetic budget")


def _qmul(a, b, budget=None, *, divide=False):
    if budget is not None:
        budget.charge()
    _coefficient(a)
    _coefficient(b)
    if divide and not b:
        raise Refusal("zero denominator")
    if not a or (not divide and not b):
        return Q(0)
    an, ad = a.numerator, a.denominator
    bn, bd = b.numerator, b.denominator
    if divide:
        bn, bd = bd, bn
        if bd < 0:
            an, bd = -an, -bd
    # Cancel before allocating products, then bound both integer allocations.
    g = math.gcd(an, bd)
    an, bd = an // g, bd // g
    g = math.gcd(bn, ad)
    bn, ad = bn // g, ad // g
    _check_product(an, bn)
    _check_product(ad, bd)
    return Q(an * bn, ad * bd)


def _qadd(a, b, budget=None):
    if budget is not None:
        budget.charge()
    _coefficient(a)
    _coefficient(b)
    if not a:
        return b
    if not b:
        return a
    if a == -b:
        return Q(0)
    g = math.gcd(a.denominator, b.denominator)
    af, bf = b.denominator // g, a.denominator // g
    _check_product(a.numerator, af)
    _check_product(b.numerator, bf)
    _check_product(a.denominator, af)
    if (a > 0) == (b > 0) and max(
        _product_bits(a.numerator, af), _product_bits(b.numerator, bf)
    ) + 1 > _MAX_COEFFICIENT_BITS:
        raise Refusal("exact arithmetic budget")
    return Q(a.numerator * af + b.numerator * bf, a.denominator * af)


def _check_polynomial(p, budget):
    if len(p) > 512:
        raise Refusal("polynomial size")
    for c in p.values():
        if budget is not None:
            budget.charge()
        _coefficient(c)


def add(p, r, factor=Q(1), budget=None):
    _check_polynomial(p, budget)
    _check_polynomial(r, budget)
    _coefficient(factor)
    out = dict(p)
    for k, v in r.items():
        c = _qadd(out.get(k, Q(0)), _qmul(factor, v, budget), budget)
        if not c:
            out.pop(k, None)
        else:
            if k not in out and len(out) >= 512:
                raise Refusal("polynomial size")
            out[k] = c
    return out


def mul(p, r, budget=None):
    _check_polynomial(p, budget)
    _check_polynomial(r, budget)
    if len(p) * len(r) > 4096:
        raise Refusal("polynomial work")
    out = {}
    for k, v in p.items():
        for other_key, w in r.items():
            if budget is not None:
                budget.charge()
            if len(k + other_key) > 2:
                raise Refusal("polynomial degree")
            m = tuple(sorted(k + other_key))
            out = add(out, {m: _qmul(v, w, budget)}, budget=budget)
    return out


def poly(e, fixed=None, budget=None):
    memo = {}
    budget = budget or Budget(time.perf_counter() + _GATE_SECONDS)
    fixed = fixed or {}

    def visit(node):
        budget.charge()
        key = id(node)
        if key not in memo:
            memo[key] = _polynomial(node, fixed, visit, budget)
        return memo[key]

    return visit(e)


def _polynomial(e, fixed, visit, budget):
    fixed = fixed or {}
    if e[0] == "n":
        _coefficient(e[1])
        return {(): e[1]} if e[1] else {}
    if e[0] == "v":
        if e[1] in fixed:
            _coefficient(fixed[e[1]])
            return {(): fixed[e[1]]} if fixed[e[1]] else {}
        return {(e[1],): Q(1)}
    p = visit(e[1])
    if e[0] == "neg":
        return add({}, p, -1, budget)
    r = visit(e[2])
    if e[0] == "+":
        return add(p, r, budget=budget)
    if e[0] == "-":
        return add(p, r, -1, budget)
    if e[0] == "*":
        return mul(p, r, budget)
    if e[0] == "/" and not (set(r) - {()}):
        d = r.get((), 0)
        if not d:
            raise Refusal("zero denominator")
        budget.charge(len(p))
        return {k: _qmul(v, d, budget, divide=True) for k, v in p.items()}
    if e[0] == "**" and r == {(): Q(2)}:
        return mul(p, p, budget)
    raise Refusal("not polynomial")


def affine(e, budget=None):
    try:
        p = poly(e, budget=budget)
        return p if all(len(k) <= 1 for k in p) else None
    except Refusal:
        return None


def intersect(box, bounds):
    out = {i: (max(lo, bounds[i][0]), min(u, bounds[i][1])) for i, (lo, u) in box.items()}
    if any(lo > u for lo, u in out.values()):
        raise Refusal("empty term box")
    return out


@dataclass
class Block:
    partition: int
    ys: tuple
    aggregates: dict  # row -> aggregate coordinate
    copies: dict  # copy -> (aggregate, binary)
    terms: tuple  # (row, owner, exact active polynomial)
    links: set
    boxes: dict


@dataclass
class Certificate:
    variables: list
    rows: list
    trees: list
    objective: tuple
    blocks: list
    links: dict
    bounds: dict
    binary: set
    budget: Budget
    integral: set


def has_perspective(e, y, budget=None):
    budget = budget or Budget(time.perf_counter() + _GATE_SECONDS)
    stack = [e]
    seen = set()
    while stack:
        budget.charge()
        a = stack.pop()
        if id(a) in seen:
            continue
        seen.add(id(a))
        if a[0] == "/":
            p = affine(a[2], budget)
            if p is not None and set(p) - {()} == {(y,)} and p.get((), 0) > 0 and p[(y,)] > 0:
                return True
        if a[0] not in ("v", "n"):
            stack.extend(a[1:])
    return False


def capture(model, budget):
    from discopt.modeling.core import Constraint, ObjectiveSense, VarType

    budget.charge(len(model._variables))
    vs = list(model._variables)
    binary = set()
    for i, v in enumerate(vs):
        budget.charge()
        if v.shape != ():
            raise Refusal("scalar columns required")
        if (
            v.var_type in (VarType.BINARY, VarType.INTEGER)
            and float(v.lb) == 0
            and float(v.ub) == 1
        ):
            binary.add(i)
    if not binary:
        raise Refusal("no binary variables")
    if (
        model._builder_linear_blocks
        or model._parameters
        or model._complementarities
        or model._gdp_factory_disjunctions
        or model._atan2_preconditions
        or model._piecewise_domains
    ):
        raise Refusal("unsupported model ownership")
    if model._objective is None or model._objective.sense != ObjectiveSense.MINIMIZE:
        raise Refusal("objective sense")
    for c in model._constraints:
        budget.charge()
        if type(c) is not Constraint:
            raise Refusal("non-algebraic constraint")
    ids = {}
    bounds = {}
    for i, v in enumerate(vs):
        # Large rejected models must not convert every column to rationals
        # before the next deadline check.
        budget.charge()
        ids[id(v)] = i
        lo, hi = (float(np.asarray(b).item()) for b in (v.lb, v.ub))
        bounds[i] = tuple(dyadic(b) if math.isfinite(b) else b for b in (lo, hi))
    memo = {}
    trees = []
    rows = []
    for c in model._constraints:
        budget.charge()
        if c.rhs != 0 or c.sense not in ("<=", ">=", "=="):
            raise Refusal("row contract")
        e = ast(c.body, ids, budget, memo)
        if c.sense == ">=":
            e = ("neg", e)
        trees.append(e)
        rows.append(affine(e, budget))
    obj = ast(model._objective.expression, ids, budget, memo)
    objvars = support(obj, budget)
    partitions = {}
    for r, p in enumerate(rows):
        budget.charge(1 + (len(p) if p is not None else 0))
        if (
            p is not None
            and model._constraints[r].sense == "=="
            and p.get((), 0) == -1
            and len(p) >= 3
            and all(len(k) == 1 and k[0] in binary and v == 1 for k, v in p.items() if k)
        ):
            partitions[r] = frozenset(k[0] for k in p if k)
    if not partitions:
        raise Refusal("no exactly-one partition")
    sides = {}
    for r, p in enumerate(rows):
        budget.charge()
        if p is None or p.get((), 0) or len(p) != 2 or model._constraints[r].sense == "==":
            continue
        for k, a in p.items():
            if len(k) != 1 or k[0] in binary:
                continue
            others = [(other_key, b) for other_key, b in p.items() if other_key != k]
            other_key, b = others[0]
            if len(other_key) != 1 or other_key[0] not in binary:
                continue
            key = (k[0], other_key[0])
            s = sides.setdefault(key, [None, None, set()])
            ix = 1 if a > 0 else 0
            v = -b / a
            s[ix] = v if s[ix] is None else (min(s[ix], v) if ix else max(s[ix], v))
            s[2].add(r)
    links = {}
    bycopy = {}
    for (v, y), s in sides.items():
        budget.charge()
        if s[0] is None and bounds[v][0] == 0:
            s[0] = Q(0)
        if s[1] is None and bounds[v][1] == 0:
            s[1] = Q(0)
        if s[0] is not None and s[1] is not None and s[0] <= 0 <= s[1]:
            bycopy.setdefault(v, []).append((y, s))
    for v, opts in bycopy.items():
        budget.charge()
        if len(opts) == 1:
            links[v] = (opts[0][0], *opts[0][1])
    ownerparts = {}
    for r, ys in partitions.items():
        budget.charge(len(ys))
        for y in ys:
            ownerparts.setdefault(y, set()).add(r)
    groups = {}
    for r, p in enumerate(rows):
        budget.charge()
        if p is None or p.get((), 0) or model._constraints[r].sense != "==" or len(p) < 3:
            continue
        for key, c in p.items():
            budget.charge(len(p))
            if not key or len(key) != 1 or c not in (-1, 1):
                continue
            x = key[0]
            cp = [k[0] for k in p if k != key]
            if any(len(k) != 1 for k in p) or any(v not in links or p[(v,)] != -c for v in cp):
                continue
            ys = {links[v][0] for v in cp}
            if len(ys) != len(cp):
                continue
            prs = set.intersection(*(ownerparts.get(y, set()) for y in ys))
            if len(prs) != 1:
                continue
            pr = next(iter(prs))
            groups.setdefault(pr, []).append((r, x, cp))
            break
    incidence = {i: set() for i in range(len(vs))}
    supports = [support(e, budget) for e in trees]
    for r, ss in enumerate(supports):
        budget.charge(len(ss))
        for i in ss:
            incidence[i].add(r)
    blocks = []
    used = set()
    for pr, aggs in groups.items():
        budget.charge(len(aggs))
        cp = {}
        ars = {}
        for r, x, cols in aggs:
            budget.charge(len(cols))
            ars[r] = x
            for v in cols:
                if v in cp:
                    raise Refusal("copy ownership")
                cp[v] = (x, links[v][0])
        if len(set(ars.values())) != len(ars) or set(cp) & set(ars.values()) or set(cp) & used:
            continue
        if any(
            v in objvars
            or vs[v].var_type != VarType.CONTINUOUS
            or not bounds[v][0] <= 0 <= bounds[v][1]
            for v in cp
        ):
            continue
        linkrows = set().union(*(links[v][3] for v in cp))
        special = set(ars) | linkrows | {pr}
        trs = set().union(*(incidence[v] for v in cp)) - special
        terms = []
        ok = True
        for r in trs:
            budget.charge(len(supports[r]))
            owners = {cp[v][1] for v in supports[r] if v in cp}
            if len(owners) != 1 or model._constraints[r].sense == "==":
                ok = False
                break
            y = next(iter(owners))
            if any(v != y and (v not in cp or cp[v][1] != y) for v in supports[r]):
                ok = False
                break
            if rows[r] is not None:
                if rows[r].get((), 0):
                    ok = False
                    break
            elif not has_perspective(trees[r], y, budget):
                ok = False
                break
            try:
                active = poly(trees[r], {y: Q(1)}, budget)
                if any(len(k) == 2 and (k[0] != k[1] or a < 0) for k, a in active.items()):
                    raise Refusal("nonconvex active row")
                mapped = {}
                for k, a in active.items():
                    mapped = add(mapped, {tuple(sorted(cp[v][0] for v in k)): a}, budget=budget)
                poly(trees[r], {v: Q(0) for v in supports[r]}, budget)  # original off domain
            except (Refusal, KeyError):
                ok = False
                break
            terms.append((r, y, mapped))
        if not ok or not terms:
            continue
        xs = set(ars.values())
        boxes = {}
        try:
            budget.charge(len(cp))
            choices = {(y, x): v for v, (x, y) in cp.items()}
            for y in partitions[pr]:
                box = {}
                for x in xs:
                    budget.charge()
                    box[x] = (Q(0), Q(0))
                    v = choices.get((y, x))
                    if v is not None:
                        _, lo, u, _ = links[v]
                        box[x] = (max(lo, bounds[v][0]), min(u, bounds[v][1]))
                boxes[y] = intersect(box, bounds)
        except Refusal:
            continue
        used.update(cp)
        blocks.append(
            Block(pr, tuple(sorted(partitions[pr])), ars, cp, tuple(terms), linkrows, boxes)
        )
    if not blocks:
        raise Refusal("no private hull block")
    return Certificate(
        vs,
        rows,
        trees,
        obj,
        blocks,
        links,
        bounds,
        binary,
        budget,
        {i for i, v in enumerate(vs) if v.var_type != VarType.CONTINUOUS},
    )


# Exact interval arithmetic, including symbolic first derivatives.
def ivadd(a, b):
    return _qadd(a[0], b[0]), _qadd(a[1], b[1])


def ivmul(a, b):
    p = [_qmul(x, y) for x in a for y in b]
    return min(p), max(p)


def ivabs(a):
    return max(abs(a[0]), abs(a[1]))


def ivneg(a):
    return -a[1], -a[0]


def up_grid(x):
    q = _qmul(x, 2**80)
    n = -(-q.numerator // q.denominator)
    _coefficient(n)
    return Q(n, 2**80)


def grid_interval(a):
    return -up_grid(-a[0]), up_grid(a[1])


def ivinv(a):
    if a[0] <= 0 <= a[1]:
        raise Refusal("interval domain")
    lo = _qmul(1, a[0], divide=True)
    hi = _qmul(1, a[1], divide=True)
    return min(lo, hi), max(lo, hi)


def _qsum(*values):
    out = Q(0)
    for value in values:
        out = _qadd(out, value)
    return out


def interval_ad(e, box, budget=None):
    memo = {}
    if budget is None:
        budget = Budget(time.perf_counter() + _GATE_SECONDS)
    entries = 0

    def reserve(n):
        nonlocal entries
        # A union of two supports has at most their summed sizes. Reserving
        # this upper bound avoids allocating a temporary union or signed map.
        budget.charge(n)
        if n > _MAX_DERIVATIVE_ENTRIES - entries:
            raise Refusal("derivative storage budget")
        entries += n

    def visit(node):
        budget.charge()
        key = id(node)
        if key not in memo:
            memo[key] = _interval_ad(node, box, visit, reserve, budget)
        return memo[key]

    return visit(e)


def _interval_ad(e, box, visit, reserve, budget):
    t = e[0]
    if t == "n":
        return (e[1], e[1]), {}, Q(0), 1
    if t == "v":
        reserve(1)
        if not all(math.isfinite(float(x)) for x in box[e[1]]):
            raise Refusal("unbounded acceptance context")
        return box[e[1]], {e[1]: (Q(1), Q(1))}, Q(0), 1
    a, g, err, n = visit(e[1])
    if t == "neg":
        reserve(len(g))
        d = {}
        for i, v in g.items():
            budget.charge()
            d[i] = ivneg(v)
        return ivneg(a), d, err, n + 1
    b, h, errb, m = visit(e[2])
    if t not in ("+", "-", "*", "/") and not (t == "**" and e[2] == ("n", Q(2))):
        raise Refusal("interval operator")
    reserve(len(g) + len(h))
    eps = Q(1, 2**48)
    if t in ("+", "-"):
        v = ivadd(a, ivneg(b) if t == "-" else b)
        er = _qsum(err, errb, _qmul(eps, _qsum(ivabs(a), ivabs(b), ivabs(v))))
    elif t == "*":
        v = ivmul(a, b)
        er = _qsum(
            _qmul(err, ivabs(b)), _qmul(errb, ivabs(a)), _qmul(err, errb), _qmul(eps, ivabs(v))
        )
    elif t == "/":
        inv = ivinv((b[0] - errb, b[1] + errb))
        v = ivmul(a, ivinv(b))
        invmag = ivabs(inv)
        inv2 = _qmul(invmag, invmag)
        er = _qsum(
            _qmul(err, invmag), _qmul(_qmul(ivabs(a), errb), inv2), _qmul(eps, _qadd(ivabs(v), 1))
        )
    else:
        v = ivmul(a, a)
        er = _qsum(_qmul(_qmul(2, ivabs(a)), err), _qmul(err, err), _qmul(eps, _qadd(ivabs(v), 1)))
    # Only absolute path derivatives are needed for native Jacobian scaling.
    # Build the one reserved result map directly, without temporary unions,
    # signed derivative maps, or a second rounding map.
    d = {}
    for child in (g, h):
        for i in child:
            budget.charge()
            if i in d:
                continue
            gi = ivabs(g.get(i, (Q(0), Q(0))))
            hi = ivabs(h.get(i, (Q(0), Q(0))))
            if t in ("+", "-"):
                z = _qadd(gi, hi)
            elif t == "*":
                z = _qadd(_qmul(gi, _qadd(ivabs(b), errb)), _qmul(hi, _qadd(ivabs(a), err)))
            elif t == "/":
                z = _qadd(_qmul(gi, invmag), _qmul(_qmul(hi, _qadd(ivabs(a), err)), inv2))
            else:
                z = _qmul(2, _qmul(_qadd(ivabs(a), err), gi))
            bound = up_grid(_qmul(z, 1 + eps))
            d[i] = (-bound, bound)
    return grid_interval(v), d, up_grid(_qadd(_qmul(er, 1 + eps), Q(1, 2**800))), n + m + 1


def bound_radius(b):
    return max(Q(1, 10000), Q(1, 10**6) + Q(1, 10000) * abs(b))


def affine_program(e, budget=None):
    """An affine evaluator program; no canceled nonlinear intermediates."""
    budget = budget or Budget(time.perf_counter() + _GATE_SECONDS)
    memo = {}

    def visit(node):
        budget.charge()
        key = id(node)
        if key in memo:
            return memo[key]
        op = node[0]
        if op in ("v", "n"):
            result = True
        elif op == "neg":
            result = visit(node[1])
        elif op in ("+", "-"):
            result = visit(node[1]) and visit(node[2])
        elif op == "*":
            result = (not support(node[1], budget) and visit(node[2])) or (
                not support(node[2], budget) and visit(node[1])
            )
        elif op == "/":
            result = not support(node[2], budget) and visit(node[1])
        else:
            result = False
        memo[key] = result
        return result

    return visit(e)


def source_context(cert):
    # Union of absolute internal row checks and the scaled verifier. Close
    # the link's occurrence of |v| before using it to bound copy coordinates.
    f = _feasibility
    if sys.float_info.mant_dig != 53 or ctypes.CDLL(None).fegetround() != 0:
        raise Refusal("binary64 rounding mode")
    if (f.ABS_TOL, f.INT_TOL, f.BOUND_REL_TOL) != (1e-6, 1e-5, 1e-4):
        raise Refusal("acceptance constants changed")
    eta = Q(1, 100000)
    box = {i: (lo - bound_radius(lo), u + bound_radius(u)) for i, (lo, u) in cert.bounds.items()}
    for i in cert.integral - cert.binary:
        box[i] = (box[i][0] - eta, box[i][1] + eta)
    delta = {}
    for v, (y, lo, u, rs) in cert.links.items():
        cert.budget.charge()
        mag = max(abs(lo), abs(u))
        Y = 1 + eta
        pad = bound_radius(Q(0))
        for r in rs:
            if not affine_program(cert.trees[r], cert.budget):
                raise Refusal("nonlinear link program")
            _, grad, error, n = interval_ad(
                cert.trees[r], {v: (Q(-1), Q(1)), y: (-Y, Y)}, cert.budget
            )
            factor = (1 + Q(n, 2**48)) / (1 - Q(n, 2**48))
            av = ivabs(grad[v]) * factor
            ay = ivabs(grad.get(y, (Q(0), Q(0)))) * factor
            # The affine program's evaluation error scales by at most 1+|v|.
            a = abs(cert.rows[r][(v,)])
            slope = Q(1, 10**6) * av + error
            if a <= slope:
                raise Refusal("ill-conditioned link program")
            base = (
                Q(1, 10000) + Q(1, 10**6) * max(Q(1), av * mag * Y, ay * Y) + error * (1 + mag * Y)
            )
            pad = max(pad, base / (a - slope))
        delta[v] = up_grid(pad)
        box[v] = (
            max(box[v][0], min(Q(0), lo) - eta * mag - delta[v]),
            min(box[v][1], max(Q(0), u) + eta * mag + delta[v]),
        )
    return eta, box, delta


def row_allowance(e, box, budget=None):
    value, grad, err, n = interval_ad(e, box, budget)
    if n >= 2**40:
        raise Refusal("row arithmetic budget")
    factor = (1 + Q(n, 2**48)) / (1 - Q(n, 2**48))
    grad = {i: (g[0] * factor, g[1] * factor) for i, g in grad.items()}
    scale = max([Q(1)] + [ivabs(g) * ivabs(box[i]) for i, g in grad.items()])
    tolerance = max(Q(1, 10000), Q(1, 10**6) * scale)
    # Pay the source evaluator and the rebuilt evaluator separately, including
    # the final outward weakening subtraction.
    emission = (err + Q(1, 2**48) * (ivabs(value) + tolerance + err + 1)) / (1 - Q(1, 2**48))
    return up_grid(tolerance + err + emission), grad


def quadratic_max(p, box, budget=None):
    total = p.get((), Q(0))
    for i in {k[0] for k in p if k}:
        if budget is not None:
            budget.charge()
        a = p.get((i, i), Q(0))
        b = p.get((i,), Q(0))
        lo, u = box[i]
        total += max(a * lo * lo + b * lo, a * u * u + b * u)
    return total


def compaction_rows(cert, relaxed, context=None):
    eta, box, delta = context or (source_context(cert) if relaxed else (Q(0), cert.bounds, {}))
    new = []
    remove = set()
    copyset = set()
    for block in cert.blocks:
        cert.budget.charge(len(block.terms))
        part = row_allowance(cert.trees[block.partition], box, cert.budget)[0] if relaxed else Q(0)
        if len(block.ys) * eta + part >= 1:
            raise Refusal("partition rounding")
        remove |= set(block.aggregates) | block.links | {r for r, y, p in block.terms}
        copyset.update(block.copies)
        qs = {}
        es = {}
        for y in block.ys if relaxed else ():
            qs[y] = {}
            es[y] = {}
            for ar, x in block.aggregates.items():
                cert.budget.charge()
                ag, _ = row_allowance(cert.trees[ar], box, cert.budget)
                e = ag
                d = Q(0)
                for v, (xx, yy) in block.copies.items():
                    if xx != x:
                        continue
                    _, lo, u, _ = cert.links[v]
                    pad = eta * max(abs(lo), abs(u)) + delta[v]
                    if yy != y:
                        e += pad
                    else:
                        d = (
                            pad
                            + max(bound_radius(cert.bounds[v][0]), bound_radius(cert.bounds[v][1]))
                            if max(abs(z) for z in cert.bounds[v]) < Q(1e19)
                            else pad
                        )
                if x in cert.integral:
                    e += eta
                es[y][x] = e
                qs[y][x] = max(
                    e + d, max(bound_radius(cert.bounds[x][0]), bound_radius(cert.bounds[x][1]))
                )
        for r, k, p in block.terms:
            cert.budget.charge()
            M = {y: quadratic_max(p, block.boxes[y], cert.budget) for y in block.ys if y != k}
            G = {y: Q(0) for y in block.ys}
            if relaxed:
                for y in block.ys:
                    expanded = {
                        i: (lo - qs[y][i], u + qs[y][i]) for i, (lo, u) in block.boxes[y].items()
                    }
                    if y == k:
                        # Native source derivatives in the active sector only.
                        sector = dict(box)
                        sector[k] = (1 - eta, 1 + eta)
                        for v, (x, yy) in block.copies.items():
                            if yy == k:
                                sector[v] = (
                                    min(box[v][0], block.boxes[k][x][0] - qs[k][x]),
                                    max(box[v][1], block.boxes[k][x][1] + qs[k][x]),
                                )
                        nu, grad = row_allowance(cert.trees[r], sector, cert.budget)
                        G[y] = (
                            nu
                            + sum(
                                ivabs(grad.get(v, (Q(0), Q(0)))) * es[y][x]
                                for v, (x, yy) in block.copies.items()
                                if yy == k
                            )
                            + ivabs(grad.get(k, (Q(0), Q(0)))) * eta
                        )
                    else:
                        G[y] = sum(
                            max(
                                abs(2 * p.get((i, i), 0) * lo + p.get((i,), 0)),
                                abs(2 * p.get((i, i), 0) * u + p.get((i,), 0)),
                            )
                            * qs[y][i]
                            for i, (lo, u) in expanded.items()
                        )
            # Shadow uses the exact rounded selector: no second eta*M charge.
            row = dict(p)
            for y in block.ys:
                row = add(row, {(y,): -(M.get(y, 0) + G[y])}, budget=cert.budget)
            new.append((row, "<="))
        for x in block.aggregates.values():
            for sign in (-1, 1):
                row = {(x,): Q(sign)}
                for y in block.ys:
                    b = block.boxes[y][x][1 if sign == 1 else 0]
                    row = add(row, {(y,): -sign * b}, budget=cert.budget)
                if relaxed:
                    row = add(row, {(): -max(qs[y][x] for y in block.ys)}, budget=cert.budget)
                new.append((row, "<="))
    return new, remove, copyset, box


def build_expression(e, variables, budget=None, memo=None):
    from discopt.modeling.core import Constant

    memo = {} if memo is None else memo
    if budget is not None:
        budget.charge()
    key = id(e)
    if key in memo:
        return memo[key]
    if e[0] == "n":
        out = Constant(float(e[1]))
    elif e[0] == "v":
        out = variables[e[1]]
    else:
        a = build_expression(e[1], variables, budget, memo)
        if e[0] == "neg":
            out = -a
        else:
            b = build_expression(e[2], variables, budget, memo)
            out = {
                "+": lambda: a + b,
                "-": lambda: a - b,
                "*": lambda: a * b,
                "/": lambda: a / b,
                "**": lambda: a**b,
            }[e[0]]()
    memo[key] = out
    return out


def polynomial_expression(p, variables, box, outward=False, budget=None):
    from discopt.modeling.core import Constant

    largest = max([Q(1)] + [abs(c) for c in p.values()])
    scale = Q(1, 2 ** max(0, math.frexp(float(largest))[1]))
    p = {key: c * scale for key, c in p.items()}
    expr = Constant(0.0)
    tree = ("n", Q(0))
    err = Q(0)
    for key, c in p.items():
        if budget is not None:
            budget.charge()
        value = float(c)
        weight = Q(1)
        term = Constant(value)
        term_tree = ("n", Q(value))
        for i in key:
            term = term * variables[i]
            term_tree = ("*", term_tree, ("v", i))
            weight *= ivabs(box[i])
        err += abs(Q(value) - c) * weight
        expr = expr + term
        tree = ("+", tree, term_tree)
    if outward:
        value, _, evaluation, _ = interval_ad(tree, box, budget)
        shift = (err + evaluation + Q(1, 2**48) * (ivabs(value) + 1)) / (1 - Q(1, 2**48))
        expr = expr - Constant(math.nextafter(float(up_grid(shift)), math.inf))
    return expr


def transform(model, *, certificate, relaxed=False, upper_caps=None):
    from discopt.modeling.core import Constant, Model, VarType

    cert = certificate
    context = source_context(cert) if relaxed else (Q(0), cert.bounds, {})
    if upper_caps:
        for i, u in upper_caps.items():
            context[1][i] = (context[1][i][0], min(context[1][i][1], u))
    new, remove, copies, box = compaction_rows(cert, relaxed, context)
    out = Model(name=model.name)
    mapping = {}
    emission_memo = {}
    for i, v in enumerate(cert.variables):
        cert.budget.charge()
        if i in copies:
            continue
        lo, u = cert.bounds[i]
        if relaxed and i not in cert.binary:
            lo, u = box[i]
        if upper_caps and i in upper_caps:
            u = min(u, upper_caps[i])
        if v.var_type == VarType.BINARY:
            mapping[i] = out.binary(v.name)
            mapping[i].lb = float(lo)
            mapping[i].ub = float(u)
        elif v.var_type == VarType.INTEGER:
            mapping[i] = out.integer(v.name, lb=float(lo), ub=float(u))
        else:
            mapping[i] = out.continuous(
                v.name,
                lb=math.nextafter(float(lo), -math.inf) if relaxed else float(lo),
                ub=math.nextafter(float(u), math.inf) if relaxed else float(u),
            )
    # Rebuild all remaining rows without changing their evaluator program.
    for r, c in enumerate(model._constraints):
        cert.budget.charge()
        if r in remove:
            continue
        e = build_expression(cert.trees[r], mapping, cert.budget, emission_memo)
        if relaxed:
            nu, g = row_allowance(cert.trees[r], box, cert.budget)
            nu += sum(ivabs(g.get(i, (Q(0), Q(0)))) * Q(1, 100000) for i in cert.integral)
            if c.sense == "==":
                out.subject_to(e <= math.nextafter(float(nu), math.inf))
                out.subject_to(-e <= math.nextafter(float(nu), math.inf))
                continue
            e = e - Constant(math.nextafter(float(nu), math.inf))
        out.subject_to(e == 0 if c.sense == "==" else e <= 0)
    for p, sense in new:
        out.subject_to(
            polynomial_expression(p, mapping, box, outward=relaxed, budget=cert.budget) <= 0
        )
    out.minimize(build_expression(cert.objective, mapping, cert.budget, emission_memo))
    return out


def lift(cert, values):
    x = {k: np.asarray(v).copy() for k, v in values.items()}
    for b in cert.blocks:
        active = [y for y in b.ys if int(round(float(np.asarray(x[cert.variables[y].name])))) == 1]
        if len(active) != 1:
            raise Refusal("proposal partition")
        for y in b.ys:
            x[cert.variables[y].name] = np.asarray(float(y == active[0]))
        for v, (i, y) in b.copies.items():
            x[cert.variables[v].name] = np.asarray(
                x[cert.variables[i].name] if y == active[0] else 0.0
            )
    return x


def checked(model, values):
    from discopt.validation.feasibility import snap_integers, verify_point

    vec = np.array([float(np.asarray(values[v.name])) for v in model._variables])
    verdict = verify_point(model, vec, with_objective=True)
    if not verdict.ok:
        raise Refusal("original proposal verification")
    vec = snap_integers(model, vec)
    return {v.name: np.asarray(vec[i]) for i, v in enumerate(model._variables)}, float(
        verdict.objective
    )


def objective_caps(cert, upper):
    # Summaries retain multiplicity without expanding shared objective nodes.
    # The occurrence count pays the original evaluator's arithmetic, even
    # when the certificate computation visits each node only once.
    budget = cert.budget
    memo = {}

    def visit(e):
        budget.charge()
        key = id(e)
        if key in memo:
            return memo[key]
        if e[0] == "+":
            left, n = visit(e[1])
            right, m = visit(e[2])
            count = n + m + 1
            if (count + 1) * 1000 >= 2**40:
                raise Refusal("objective arithmetic")
            costs = add(left, right, budget=budget)
        elif e[0] == "n" and e[1] >= 0:
            _coefficient(e[1])
            costs, count = {}, 1
        elif e[0] == "v" and cert.bounds[e[1]][0] >= 0:
            costs, count = {(e[1],): Q(1)}, 1
        elif e[0] == "*" and e[1][0] == "n" and e[1][1] >= 0:
            child, n = visit(e[2])
            costs, count = add({}, child, e[1][1], budget), n + 1
        elif e[0] == "*" and e[2][0] == "n" and e[2][1] >= 0:
            child, n = visit(e[1])
            costs, count = add({}, child, e[2][1], budget), n + 1
        elif e[0] == "**" and e[2] == ("n", Q(2)) and affine(e[1], budget) is not None:
            costs, count = {}, 1
        else:
            raise Refusal("objective cost envelope")
        memo[key] = costs, count
        return memo[key]

    costs, nodes = visit(cert.objective)
    gamma = Q(nodes + 1, 2**40)
    if gamma >= Q(1, 1000):
        raise Refusal("objective arithmetic")
    negative = Q(0)
    for (i,), c in costs.items():
        budget.charge()
        negative = _qadd(negative, _qmul(c, bound_radius(cert.bounds[i][0]), budget), budget)
    numerator = _qadd(
        _qadd(dyadic(upper), _qmul(1 + gamma, negative, budget), budget), Q(1, 2**700), budget
    )
    caps = {}
    for (i,), c in costs.items():
        budget.charge()
        if c > 0 and cert.bounds[i][1] >= Q(1e19):
            u = _qmul(numerator, _qmul(1 - gamma, c, budget), budget, divide=True)
            caps[i] = _qadd(u, Q(1, 100000) if i in cert.integral else Q(0), budget)
    return caps


def finish(out, values, objective, bound, relative, absolute):
    """Combine only original-checked points and independently valid bounds."""
    if objective is not None and (
        out.objective is None or not math.isfinite(out.objective) or objective < out.objective
    ):
        out.objective = objective
        out.x = values
    if out.objective is not None:
        if (
            not out.bound_valid
            or out.bound is None
            or not math.isfinite(out.bound)
            or out.bound > out.objective
        ):
            out.bound = None
            out.bound_valid = False
        if (
            bound is not None
            and bound <= out.objective
            and (out.bound is None or bound > out.bound)
        ):
            out.bound = bound
            out.bound_valid = True
            out.bound_source = "onoff-hull-shadow"
        gap = math.inf if out.bound is None else max(0.0, out.objective - out.bound)
        out.gap = gap / max(abs(out.objective), abs(out.bound or 0.0), 1e-10)
        out.gap_certified = out.bound_valid and (gap <= absolute or out.gap <= relative)
        if out.gap_certified:
            out.status = "optimal"
        elif out.status in ("optimal", "infeasible", "unbounded", "unknown"):
            out.status = "feasible"
    return out


def _marker(applicable, acted, seconds, reason=""):
    if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
        print(
            f"[feature] name=onoffhull applicable={int(applicable)} "
            f"acted={int(acted)} seconds={seconds:.9f}",
            flush=True,
        )
        if reason:
            print(f"[onoffhull] reason={reason}", flush=True)


def prepare(model, entry):
    if getattr(_STATE, "active", False):
        return None
    start = time.perf_counter()
    applicable = False
    acted = False
    values = None
    obj = None
    bound = None
    try:
        from discopt.solver_tuning import current

        if entry.get("deterministic") or current().deterministic:
            raise Refusal("deterministic mode is not supported by the multi-solve budget")
        if (
            any(
                entry.get(k)
                for k in (
                    "stream",
                    "llm",
                    "sensitivity",
                    "validate",
                    "gauss_newton",
                    "partitions",
                    "skip_convex_check",
                )
            )
            or entry.get("verify_incumbent") is False
            or any(
                entry.get(k) is not None
                for k in (
                    "solver",
                    "lazy_constraints",
                    "incumbent_callback",
                    "node_callback",
                    "cut_callback",
                    "debug",
                    "tuning",
                    "initial_solution",
                    "warm_start",
                    "nlp_bb",
                )
            )
        ):
            raise Refusal("unsupported solve options")
        kwargs = dict(entry.get("kwargs") or {})
        if kwargs:
            raise Refusal("unsupported solve options")
        budget = Budget(start + _GATE_SECONDS)
        cert = capture(model, budget)
        # All construction/certification before admission is bounded. Its own
        # fresh helpers return before the ordinary route on refusal.
        from discopt.transformations import get

        # This functional pass already constructs a fresh model. create_using
        # would clone the certificate and its spent budget as well as the
        # source, splitting the stage's work accounting across copies.
        transformation = get("core.onoff_hull")
        proposal = transformation.apply(model, certificate=cert, relaxed=False)
        if time.perf_counter() > cert.budget.deadline:
            raise Refusal("construction budget")
        limit = float(entry.get("time_limit", 3600.0))
        deadline = start + limit
        opts = dict(
            time_limit=max(0.0, min(limit * 0.4, deadline - time.perf_counter())),
            threads=entry.get("threads", 1),
            gap_tolerance=entry.get("gap_tolerance", 1e-4),
            abs_gap_tolerance=entry.get("abs_gap_tolerance"),
            deterministic=entry.get("deterministic", False),
            **kwargs,
        )
        if opts["time_limit"] <= 0:
            raise Refusal("no admitted time")
        applicable = True
        acted = True
        _STATE.active = True
        r = proposal.solve(**opts)
        if r.x:
            values = lift(cert, r.x)
            try:
                values, obj = checked(model, values)
            except Refusal:
                repair = model.clone()
                fixed = {v.name for b in cert.blocks for y in b.ys for v in [cert.variables[y]]}
                for v in repair._variables:
                    if v.name in fixed:
                        v.lb = v.ub = float(values[v.name])
                rr = repair.solve(
                    time_limit=max(0.0, min(limit * 0.15, deadline - time.perf_counter())),
                    threads=opts["threads"],
                    initial_solution={v: values[v.name] for v in repair._variables},
                )
                if rr.x:
                    values, obj = checked(model, rr.x)
                else:
                    values = None
        bound = None
        nodes = r.node_count
        if values is not None:
            cert.budget = Budget(time.perf_counter() + _GATE_SECONDS)
            caps = objective_caps(cert, obj)
            shadow = transformation.apply(model, certificate=cert, relaxed=True, upper_caps=caps)
            # Also use the proved caps for source objective evaluation error.
            _, box, _ = source_context(cert)
            for i, u in caps.items():
                box[i] = (box[i][0], min(box[i][1], u))
            _, grad, err, _ = interval_ad(cert.objective, box, cert.budget)
            err += sum(ivabs(grad.get(i, (Q(0), Q(0)))) * Q(1, 100000) for i in cert.integral)
            rb = shadow.solve(
                time_limit=max(0.0, min(limit * 0.4, deadline - time.perf_counter())),
                threads=opts["threads"],
                gap_tolerance=opts["gap_tolerance"],
                deterministic=opts["deterministic"],
                **kwargs,
            )
            nodes += rb.node_count
            if rb.bound_valid and rb.bound is not None and math.isfinite(rb.bound):
                bound = math.nextafter(rb.bound - float(err), -math.inf)
        left = max(0.0, deadline - time.perf_counter())
        gap = math.inf if obj is None or bound is None else max(0.0, obj - bound)
        tol = float(entry.get("gap_tolerance", 1e-4))
        abstol = (
            1e-6 if entry.get("abs_gap_tolerance") is None else float(entry["abs_gap_tolerance"])
        )
        if (
            obj is not None
            and bound is not None
            and bound <= obj
            and (gap <= abstol or gap <= tol * max(abs(obj), abs(bound), 1e-10))
        ):
            from discopt.modeling.core import SolveResult

            out = SolveResult(
                status="optimal",
                objective=obj,
                bound=bound,
                x=values,
                gap=gap / max(abs(obj), abs(bound), 1e-10),
                wall_time=time.perf_counter() - start,
                node_count=nodes,
                gap_certified=True,
                bound_valid=True,
                bound_source="onoff-hull-shadow",
            )
            _marker(True, True, out.wall_time)
            return out
        # Admission consumed time. The ordinary original solver continues with
        # a valid original warm start; it never sees the compact shadow's point.
        out = model.solve(
            time_limit=left,
            threads=opts["threads"],
            gap_tolerance=tol,
            abs_gap_tolerance=entry.get("abs_gap_tolerance"),
            deterministic=opts["deterministic"],
            initial_solution=None
            if values is None
            else {v: values[v.name] for v in model._variables},
            **kwargs,
        )
        out = finish(out, values, obj, bound, tol, abstol)
        out.wall_time = time.perf_counter() - start
        out.solver_stats = dict(out.solver_stats or {}, onoffhull_nodes=nodes)
        _marker(True, True, out.wall_time)
        return out
    except (Refusal, RecursionError, ArithmeticError, ValueError, KeyError) as exc:
        _marker(
            applicable, acted, time.perf_counter() - start, type(exc).__name__ + ": " + str(exc)
        )
        # After admission, finish the original model within the remaining time.
        if acted:
            _STATE.active = True
            try:
                out = model.solve(
                    time_limit=max(
                        0.0, float(entry.get("time_limit", 3600.0)) - (time.perf_counter() - start)
                    ),
                    threads=entry.get("threads", 1),
                    gap_tolerance=entry.get("gap_tolerance", 1e-4),
                    abs_gap_tolerance=entry.get("abs_gap_tolerance"),
                    deterministic=entry.get("deterministic", False),
                    initial_solution=None
                    if values is None or obj is None
                    else {v: values[v.name] for v in model._variables},
                    **dict(entry.get("kwargs") or {}),
                )
                out = finish(
                    out,
                    values,
                    obj,
                    bound,
                    float(entry.get("gap_tolerance", 1e-4)),
                    1e-6
                    if entry.get("abs_gap_tolerance") is None
                    else float(entry["abs_gap_tolerance"]),
                )
                out.wall_time = time.perf_counter() - start
                return out
            finally:
                _STATE.active = False
        return None
    finally:
        _STATE.active = False
