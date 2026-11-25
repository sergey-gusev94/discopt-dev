"""Certified affinity-law pump prices and fixed station-loss tangents.

On by default; set DISCOPT_PUMP_FLOORS=0 to disable the rows. The premises
come from the verification snapshot of the model being solved, which for a
recentred solve is the recentred twin that its search tree checks. The rows
pay the row thresholds of every check of that model's search (the tree's
absolute one and the verifier's scaled one) and are emitted only while the
searched model still checks the captured premise rows within the captured
box (see emit). All arithmetic in the implication proof is exact on stored
binary64 data.
"""

from __future__ import annotations

import math
import os
import platform
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np


def covered_libm(libc, machine):
    # Tagged glibc 2.34 and 2.39 e_pow.c both document <=0.54 ULP.
    return libc in (("glibc", "2.34"), ("glibc", "2.39")) and machine == "x86_64"


def screen(model, variables):
    """Cheap necessary operating-domain and syntactically affine-objective checks."""
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        ObjectiveSense,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    if model._objective.sense != ObjectiveSense.MINIMIZE or len(variables) > 100000:
        return False
    speed = False
    for v in variables:
        if v.size != 1 or getattr(v.lb, "ndim", 0) != 0 or getattr(v.ub, "ndim", 0) != 0:
            return False
        try:
            lower, _upper = float(v.lb), float(v.ub)
        except (ValueError, TypeError):
            return False
        speed |= 0 < lower < 1e20
    if not speed:
        return False
    # No exact coefficients, domains or constraint graph are constructed here.
    stack = [(model._objective.expression, False)]
    degree = {}
    visits = 0
    while stack:
        e, done = stack.pop()
        visits += 1
        if visits > 100000:
            return False
        if id(e) in degree:
            continue
        if isinstance(e, Variable):
            d = 1
        elif isinstance(e, Constant):
            d = 0
        else:
            if isinstance(e, UnaryOp) and e.op == "neg":
                children = [e.operand]
            elif isinstance(e, SumOverExpression):
                children = e.terms
            elif isinstance(e, BinaryOp) and e.op in ("+", "-", "*", "**"):
                children = [e.left, e.right]
            else:
                return False
            if len(children) > 100000:
                return False
            if not done:
                stack.append((e, True))
                stack.extend((c, False) for c in children)
                continue
            ds = [degree[id(c)] for c in children]
            if isinstance(e, BinaryOp) and e.op == "*":
                d = sum(ds)
            elif isinstance(e, BinaryOp) and e.op == "**":
                if not isinstance(e.right, Constant) or e.right.value.size != 1:
                    return False
                d = ds[0] * float(e.right.value)
            else:
                d = max(ds, default=0)
        if d > 1 or d < 0:
            return False
        degree[id(e)] = d
    return True


def literal_power(exponent):
    """The exponent 0, 1, 2 or 3 of a scalar literal, else None."""
    from discopt.modeling.core import Constant

    if not isinstance(exponent, Constant) or exponent.value.size != 1:
        return None
    value = float(exponent.value)
    return int(value) if value in (0, 1, 2, 3) else None


class Exhausted(Exception):
    """The whole attempt exhausted its certified work budget."""


class Refusal(Exception):
    """No certified action; ordinary solving continues unchanged."""


@dataclass
class Budget:
    deadline: float
    work: int = 0
    limit: int = 1_000_000

    def pay(self, n=1, values=()):
        self.work += n
        if self.work > self.limit or time.perf_counter() > self.deadline:
            raise Exhausted("work/deadline")
        for v in values:
            if v.numerator.bit_length() > 4096 or v.denominator.bit_length() > 4096:
                raise Exhausted("exact bit size")


def add(p, r, scale=Q(1)):
    out = p.copy()
    for m, a in r.items():
        out[m] = out.get(m, Q(0)) + scale * a
        if not out[m]:
            del out[m]
    if len(out) > 1024:
        raise Refusal("terms")
    return out


def mul(p, r):
    out = {}
    for m, a in p.items():
        for n, b in r.items():
            k = tuple(sorted(m + n))
            if len(k) > 4:
                raise Refusal("degree")
            out[k] = out.get(k, Q(0)) + a * b
    if len(out) > 64:
        raise Refusal("product terms")
    return {m: a for m, a in out.items() if a}


def magnitude(p, box):
    value = Q(0)
    for m, a in p.items():
        v = abs(a)
        for j in m:
            if box[j] is None:
                raise Refusal("unbounded premise")
            v *= max(abs(box[j][0]), abs(box[j][1]))
        value += v
    return value


@dataclass
class Row:
    p: dict
    side: Q
    equality: bool
    nodes: tuple
    native_side: Q | None = None


class Capture:
    def __init__(self, model, evaluator, variables, budget):
        from discopt.modeling.core import (
            BinaryOp,
            Constant,
            ObjectiveSense,
            SumOverExpression,
            UnaryOp,
            Variable,
            VarType,
        )

        self.budget = budget
        if model._objective.sense != ObjectiveSense.MINIMIZE:
            raise Refusal("objective sense")
        if any(v.size != 1 or np.ndim(v.lb) != 0 or np.ndim(v.ub) != 0 for v in variables):
            raise Refusal("scalar columns required")
        if len(variables) > 100_000:
            raise Refusal("capture size")
        # A verified libm envelope for the integer powers in the native tape.
        # glibc 2.34/2.39 dbl-64/e_pow.c state 0.54 ULP; 256u/node below covers this,
        # tape arithmetic, side subtraction and comparison. Refuse other libms.
        if not covered_libm(platform.libc_ver(), platform.machine()):
            raise Refusal("unverified native power evaluation")
        self.binary = {
            i
            for i, v in enumerate(variables)
            if v.var_type in (VarType.BINARY, VarType.INTEGER)
            and float(np.asarray(v.lb)) == 0
            and float(np.asarray(v.ub)) == 1
        }
        self.original = []
        self.box = []

        # Declared bound tolerance; never use FBBT's mutable model bounds.
        # The checks compare in binary64; 8 ulps cover their endpoints.
        def widened(b, sign):
            margin = Q(1e-6) + Q(1e-4) * abs(Q(b))
            pad = 8 * Q(1, 2**52) * (abs(Q(b)) + margin) + 8 * Q(1, 2**1074)
            return Q(b) + sign * (margin + pad)

        for v in variables:
            lower_endpoint, u = float(np.asarray(v.lb)), float(np.asarray(v.ub))
            if lower_endpoint <= -1e20:
                lower_endpoint = -math.inf
            if u >= 1e20:
                u = math.inf
            self.original.append(
                None if not math.isfinite(lower_endpoint + u) else (Q(lower_endpoint), Q(u))
            )
            self.box.append(
                None
                if not math.isfinite(lower_endpoint + u)
                else (widened(lower_endpoint, -1), widened(u, 1))
            )
        self.types = tuple(v.var_type for v in variables)
        ids = {id(v): i for i, v in enumerate(model._variables)}
        self.visits = 0

        def parse(expr):
            # Postorder avoids source sum depth becoming a Python recursion limit.
            stack = [(expr, False)]
            cache = {}
            indices = {}
            nodepolys = []
            while stack:
                e, done = stack.pop()
                key = id(e)
                budget.pay()
                self.visits += 1
                if key in cache:
                    continue
                if self.visits > 100_000:
                    raise Refusal("expression visits")
                if isinstance(e, Variable):
                    if e.size != 1 or key not in ids:
                        raise Refusal("column")
                    p = {(ids[key],): Q(1)}
                elif isinstance(e, Constant):
                    if e.value.size != 1:
                        raise Refusal("nonscalar constant")
                    p = {(): Q(float(e.value))}
                elif isinstance(e, UnaryOp) and e.op == "neg":
                    if not done:
                        stack.extend(((e, True), (e.operand, False)))
                        continue
                    p = {m: -a for m, a in cache[id(e.operand)].items()}
                elif isinstance(e, SumOverExpression):
                    if not done:
                        budget.pay(len(e.terms))
                        if len(e.terms) > 100_000:
                            raise Refusal("expression references")
                        stack.append((e, True))
                        stack.extend((term, False) for term in reversed(e.terms))
                        continue
                    p = {}
                    for term in e.terms:
                        budget.pay(len(p) + 1, p.values())
                        p = add(p, cache[id(term)])
                        budget.pay(values=p.values())
                elif isinstance(e, BinaryOp):
                    if not done:
                        stack.extend(((e, True), (e.right, False), (e.left, False)))
                        continue
                    a, b = cache[id(e.left)], cache[id(e.right)]
                    if e.op in ("+", "-"):
                        p = add(a, b, Q(1) if e.op == "+" else Q(-1))
                    elif e.op == "*":
                        p = mul(a, b)
                    elif e.op == "**" and (n := literal_power(e.right)) is not None:
                        # The tape evaluates only a stored exponent exactly; a
                        # computed one can round to another value, and the band
                        # bounds no error in the exponent.
                        p = {(): Q(1)}
                        for _ in range(n):
                            p = mul(p, a)
                    else:
                        raise Refusal("operator")
                else:
                    raise Refusal("expression type")
                if isinstance(e, Variable):
                    node = ("var", ids[key])
                elif isinstance(e, Constant):
                    node = ("const", Q(float(e.value)))
                elif isinstance(e, UnaryOp):
                    node = ("sum", ((indices[id(e.operand)], Q(-1)),), Q(0))
                elif isinstance(e, SumOverExpression):
                    children = []
                    for term in e.terms:
                        budget.pay()
                        children.append((indices[id(term)], Q(1)))
                    node = ("sum", tuple(children), Q(0))
                elif e.op in ("+", "-"):
                    node = (
                        "sum",
                        (
                            (indices[id(e.left)], Q(1)),
                            (indices[id(e.right)], Q(1) if e.op == "+" else Q(-1)),
                        ),
                        Q(0),
                    )
                elif e.op == "*":
                    node = ("prod", (indices[id(e.left)], indices[id(e.right)]), Q(1))
                else:
                    node = ("pow", indices[id(e.left)], literal_power(e.right))
                budget.pay(len(p), p.values())
                cache[key] = p
                indices[key] = len(nodepolys)
                nodepolys.append(node)
            return cache[id(expr)], tuple(nodepolys)

        objective, _ = parse(model._objective.expression)
        if any(len(m) != 1 for m in objective if m):
            raise Refusal("nonlinear objective")
        self.prices = {m[0]: a for m, a in objective.items() if len(m) == 1 and a > 0}
        if not self.prices:
            raise Refusal("no priced power")
        self.rows = []
        entries = evaluator.constraint_row_map()
        if len(entries) > 100_000:
            raise Refusal("row capture")
        for start, stop, c in entries:
            if stop - start != 1:
                raise Refusal("nonscalar rows")
            try:
                p, nodes = parse(c.body)
            except Refusal as exc:
                if str(exc) in ("operator", "expression type", "degree", "product terms"):
                    continue  # Unused constraints supply no premises.
                raise
            rhs = Q(float(c.rhs))
            native_side = rhs
            if c.sense == ">=":
                p = {m: -a for m, a in p.items()}
                rhs = -rhs
            elif c.sense not in ("<=", "=="):
                continue
            rhs -= p.get((), Q(0))
            p = {m: a for m, a in p.items() if m}
            self.rows.append(Row(p, rhs, c.sense == "==", nodes, native_side))
        # Every captured row, which the search must still check for the
        # certificate to hold (see covered).
        self.premises = tuple((c, c.body, c.sense, stored_side(c)) for _, _, c in entries)
        # Only definitions with one output and a single monomial are composed.
        self.defs = {}
        for row in self.rows:
            lin = [(m[0], a) for m, a in row.p.items() if len(m) == 1]
            non = [(m, a) for m, a in row.p.items() if len(m) > 1]
            if (
                row.equality
                and row.side == 0
                and len(lin) == 1
                and len(non) == 1
                and len(row.p) == 2
            ):
                v, a = lin[0]
                m, b = non[0]
                if v not in m:
                    self.defs[v] = ({m: -b / a}, row, abs(a))
        for _ in range(8):
            for row in self.rows:
                if not row.equality or row.side or len(row.p) != 2:
                    continue
                if any(len(m) != 1 for m in row.p):
                    continue
                known = [m[0] for m in row.p if m[0] in self.defs]
                if len(known) == 1:
                    u = known[0]
                    v = next(m[0] for m in row.p if m[0] != u)
                    if v not in self.defs:
                        a = row.p[(v,)]
                        self.defs[v] = ({(u,): -row.p[(u,)] / a}, row, abs(a))
        self.bands = {}
        self.delta = Q(1e-5)
        # The search tree's row check accepts an absolute threshold at the
        # stored point, with integers within _TREE_INTEGRALITY_TOL and not
        # snapped first, and bounds within _SOURCE_BOX_TOL. The bands pay it.
        from discopt.solver import _SOURCE_BOX_TOL, _SOURCE_ROW_TOL, _TREE_INTEGRALITY_TOL

        if _TREE_INTEGRALITY_TOL > self.delta or _SOURCE_BOX_TOL > 1e-6:
            raise Refusal("tree tolerances")
        self.tree_row = Q(_SOURCE_ROW_TOL)

    def resolve_lifts(self):
        # Resolve initially free lift bounds through their own native checks.
        for _ in range(9):
            for v, (p, row, a) in self.defs.items():
                if self.box[v] is not None:
                    continue
                try:
                    B = magnitude(p, self.box)
                    alpha, theta = self.band(row, unknown=v)
                except Refusal:
                    continue
                if theta >= a:
                    continue
                bound = (a * B + alpha) / (a - theta)
                self.budget.pay(values=(bound,))
                self.box[v] = (-bound, bound)

    def band(self, row, unknown=None):
        """Absolute residual band alpha + theta*|unknown|, including snapping.

        max-Jacobian and sum-Jacobian row scales are bounded by sums of
        absolute polynomial terms times their degrees. Binary snapping is
        charged by the mean-value bound on the declared accepted box.
        """
        # Pairs represent nonnegative affine bounds alpha+theta*|unknown|.
        # Keep the original evaluation graph: expanding/cancelling a polynomial
        # before bounding floating error would lose amplified cancellation.
        budget = self.budget
        u = Q(1, 2**53)
        eta = Q(1, 2**1074)

        def checked(pair):
            budget.pay(0, pair)
            return pair

        def plus(a, b):
            return checked((a[0] + b[0], a[1] + b[1]))

        def scale(a, c):
            return checked((a[0] * c, a[1] * c))

        def times(a, b):
            if a[1] * b[1]:
                raise Refusal("self dependence")
            return checked((a[0] * b[0], a[0] * b[1] + a[1] * b[0]))

        def product(a, b):
            B, e, D, S = a
            C, f, E, T = b
            err = plus(plus(times(B, f), times(C, e)), times(e, f))
            err = plus(err, plus(scale(times(plus(B, e), plus(C, f)), u), (eta, Q(0))))
            return times(B, C), err, plus(times(D, C), times(E, B)), plus(times(S, C), times(T, B))

        def outward(value):
            def up(q):
                budget.pay(0, (q,))
                f = float(q)
                if not math.isfinite(f):
                    raise Refusal("evaluation overflow")
                if Q(f) < q:
                    f = math.nextafter(f, math.inf)
                return Q(f)

            return tuple(tuple(up(x) for x in pair) for pair in value)

        zero = (Q(0), Q(0))
        one = (Q(1), Q(0))
        values = []
        additive_operands = []
        for node in row.nodes:
            budget.pay(4)
            operands = 1
            if node[0] == "var":
                v = node[1]
                B = (Q(0), Q(1)) if v == unknown else (Q(0), Q(0))
                if v != unknown:
                    if self.box[v] is None:
                        raise Refusal("unbounded evaluation")
                    B = (max(abs(self.box[v][0]), abs(self.box[v][1])), Q(0))
                value = B, zero, B, one if v in self.binary else zero
            elif node[0] == "const":
                value = (abs(node[1]), Q(0)), zero, zero, zero
            elif node[0] == "sum":
                # Lowering may flatten the entire signed additive subtree,
                # including balanced trees and repeated references. Count its
                # operands, not merely this source node's immediate children.
                operands = int(bool(node[2]))
                for child, _ in node[1]:
                    budget.pay()
                    operands += additive_operands[child]
                    if operands > 100_000:
                        raise Refusal("flattened sum size")
                budget.pay(operands)
                B = (abs(node[2]), Q(0))
                e = D = S = zero
                for child, c in node[1]:
                    budget.pay()
                    C, f, E, T = values[child]
                    c = abs(c)
                    # Explicit coefficient multiplication, then ordered sum.
                    C = scale(C, c)
                    f = plus(scale(f, c), plus(scale(plus(C, scale(f, c)), u), (eta, Q(0))))
                    e = plus(plus(e, f), plus(scale(plus(plus(B, C), plus(e, f)), u), (eta, Q(0))))
                    B = plus(B, C)
                    D = plus(D, scale(E, c))
                    S = plus(S, scale(T, c))
                    B, e, D, S = outward((B, e, D, S))
                # B bounds the unsigned ideal leaves and e includes their
                # input errors. Any order of n operands needs <=n-1 additions.
                # gamma_(2n+4)*(B+e)+(2n+4)*eta covers their rounding and
                # underflow (n*u<1/2), independently of the source tree.
                operations = 2 * operands + 4
                gamma = operations * u / (1 - operations * u)
                e = plus(e, plus(scale(plus(B, e), gamma), (operations * eta, Q(0))))
                value = B, e, D, S
            elif node[0] == "prod":
                value = (abs(node[2]), Q(0)), zero, zero, zero
                for child in node[1]:
                    budget.pay()
                    value = outward(product(value, values[child]))
            else:
                B, e, D, S = values[node[1]]
                n = node[2]
                value = one, zero, zero, zero
                # The recurrence bounds repeated multiplication too. The native
                # libm path has <=2u relative error plus subnormal error, and
                # input error uses the mean-value bound.
                for _ in range(n):
                    budget.pay()
                    value = outward(product(value, (B, e, D, S)))
                BN, en, DN, SN = value
                value = BN, plus(en, plus(scale(BN, 2 * u), (2 * eta, Q(0)))), DN, SN

            value = outward(value)
            values.append(value)
            additive_operands.append(operands)
        B, e, D, S = values[-1]
        # Every admitted graph has bounded positive degree and <=100000 visits.
        # Twice the unsigned derivative recurrence covers AD evaluation roundoff
        # (gamma_(256*visits)<1); no cancelled polynomial derivative is trusted.
        side_scale = max(
            abs(row.side), abs(row.native_side) if row.native_side is not None else Q(0)
        )
        # The verifier accepts 1e-6*max(1, |side|, Jacobian terms) at the
        # snapped point, the matrix check 1e-6 + 1e-9*sum|terms|, and the
        # search tree an absolute tree_row at the stored point. Pay the larger
        # threshold; e, D and S follow.
        threshold = max(Q(1e-6) * (1 + side_scale), self.tree_row)
        bound = plus((threshold, Q(0)), e)
        bound = plus(bound, scale(D, 2 * Q(1e-6)))
        bound = plus(bound, scale(S, 2 * Q(1e-5)))
        budget.pay(values=bound)
        return bound

    def residual(self, row):
        key = id(row)
        if key not in self.bands:
            a, t = self.band(row)
            assert not t
            self.bands[key] = a
        return self.bands[key]

    def expanded(self, p, gate=None, depth=0, trail=()):
        if depth > 8:
            raise Refusal("composition depth")
        out = {}
        error = Q(0)
        for mon, a in p.items():
            product = {(): Q(1)}
            err = Q(0)
            for v in mon:
                self.budget.pay()
                if v == gate:
                    ideal = {(): Q(1)}
                    e = Q(1e-5)
                elif v in self.defs:
                    if v in trail:
                        raise Refusal("definition cycle")
                    poly, row, coef = self.defs[v]
                    ideal, e = self.expanded(poly, gate, depth + 1, trail + (v,))
                    e += self.residual(row) / coef
                else:
                    ideal = {(v,): Q(1)}
                    e = Q(0)
                B = magnitude(product, self.box)
                C = magnitude(ideal, self.box)
                err = B * e + C * err + err * e
                product = mul(product, ideal)
            out = add(out, product, a)
            error += abs(a) * err
        self.budget.pay(len(out), (*out.values(), error))
        return out, error

    def linear_bounds(self, accepted):
        box = list(self.box if accepted else self.original)
        for _ in range(3):
            changed = False
            for row in self.rows:
                if any(
                    len(m) > 1 or (m and (m[0] in self.binary or m[0] in self.prices))
                    for m in row.p
                ):
                    continue
                try:
                    band = self.residual(row) if accepted else Q(0)
                except Refusal:
                    continue
                rhs = row.side - row.p.get((), Q(0))
                coeff = {m[0]: a for m, a in row.p.items() if len(m) == 1}
                for sign in (1, -1) if row.equality else (1,):
                    for v, a in coeff.items():
                        self.budget.pay(len(coeff))
                        rem = Q(0)
                        for u, b in coeff.items():
                            if u == v:
                                continue
                            if box[u] is None:
                                break
                            rem += sign * b * (box[u][0] if sign * b > 0 else box[u][1])
                        else:
                            bound = (sign * rhs + band - rem) / (sign * a)
                            self.budget.pay(values=(bound,))
                            if box[v] is None:
                                continue  # Only finite captured columns here.
                            lower_endpoint, h = box[v]
                            if sign * a > 0 and bound < h:
                                box[v] = (lower_endpoint, bound)
                                changed = True
                            if sign * a < 0 and bound > lower_endpoint:
                                box[v] = (bound, h)
                                changed = True
            if not changed:
                break
        return box


def lower(poly, lo, hi):
    mid = (lo + hi) / 2
    radius = (hi - lo) / 2
    co = [
        sum(poly[j] * math.comb(j, k) * mid ** (j - k) for j in range(k, len(poly)))
        for k in range(len(poly))
    ]
    return (
        co[0]
        - sum(abs(co[k]) * radius**k for k in range(1, len(co)) if k % 2)
        + sum(min(Q(0), co[k]) * radius**k for k in range(2, len(co), 2))
    )


def certificate(a, b, c, d, ql, qu, wl, wu, k, budget):
    if not (0 <= ql <= qu and 0 < wl <= wu and d > 0 and k > 0):
        return False
    if not qu:
        return True
    lo = ql / wu
    hi = qu / wl
    split = qu / wu
    endpoints = sorted({lo, split, hi})
    pieces = list(zip(endpoints, endpoints[1:])) if lo < hi else [(lo, hi)]
    todo = []
    for lower_endpoint, h in pieces:
        phi = (
            [wu * wu * b[0] - d, wu * wu * b[1], wu * wu * b[2]]
            if h <= split
            else [qu * qu * b[0], qu * qu * b[1], qu * qu * b[2] - d]
        )
        todo.append((lower_endpoint, h, phi))
    f = [a[0]] + [a[j] - k * c * b[j - 1] for j in range(1, 4)]
    count = 0
    while todo:
        lower_endpoint, h, phi = todo.pop()
        count += 1
        budget.pay(64, (*f, *phi, lower_endpoint, h))
        if lower([-x for x in phi], lower_endpoint, h) > 0 or lower(f, lower_endpoint, h) >= 0:
            continue
        if lower_endpoint == h or count >= 4096:
            return False
        mid = (lower_endpoint + h) / 2
        todo.extend(((lower_endpoint, mid, phi), (mid, h, phi)))
    return True


def propose(a, b, c, d, ql, qu, wl, wu, budget):
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _propose(a, b, c, d, ql, qu, wl, wu, budget)
    except (OverflowError, ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise Refusal("floating proposal failed") from exc


def _propose(a, b, c, d, ql, qu, wl, wu, budget):
    # Floating roots propose only. The independent exact implication covers
    # every reachable component, endpoint and singleton before publication.
    af = np.polynomial.Polynomial([float(x) for x in a])
    bf = np.polynomial.Polynomial([float(x) for x in b])
    sb = bf * np.polynomial.Polynomial([0, 1])
    lf, hf = float(ql / wu), float(qu / wl)
    points = [lf, hf, float(qu / wu)]
    for p in (
        float(wu * wu) * bf - float(d),
        float(qu * qu) * bf - np.polynomial.Polynomial([0, 0, float(d)]),
        af.deriv() * sb - af * sb.deriv(),
    ):
        for z in p.roots():
            if abs(z.imag) < 1e-8 and lf <= z.real <= hf:
                points.append(float(z.real))
    values = []
    for s in points + list(np.linspace(lf, hf, 33)):
        if (
            s > 0
            and bf(s) > 0
            and min(float(wu), float(qu) / s) ** 2 * bf(s) >= float(d) * (1 - 1e-12)
        ):
            values.append(af(s) / (float(c) * s * bf(s)))
    if not values or min(values) <= 0:
        raise Refusal("no positive price proposal")
    k = Q(math.floor(min(values) * (1 - 1e-5) * 2**36), 2**36)
    for _ in range(3):
        if certificate(a, b, c, d, ql, qu, wl, wu, k, budget):
            return k
        k /= 2
    raise Refusal("implication")


def export(coeff, side, box):
    """Convert a rational >= row, charging every stored coefficient change."""
    largest = max(abs(a) for a in coeff.values())
    exponent = math.frexp(float(largest))[1]
    scale = Q(2) ** exponent
    exact = {v: a / scale for v, a in coeff.items()}
    side /= scale
    stored = {v: float(a) for v, a in exact.items()}
    err = Q(0)
    for v, a in exact.items():
        if box[v] is None or not math.isfinite(stored[v]) or (a and not stored[v]):
            raise Refusal("export bounds")
        err += abs(Q(stored[v]) - a) * max(abs(box[v][0]), abs(box[v][1]))
    rhs = float(side - err)
    if Q(rhs) > side - err:
        rhs = math.nextafter(rhs, -math.inf)
    if not math.isfinite(rhs):
        raise Refusal("export side")
    return tuple(sorted(stored.items())), rhs


def preflight(model, evaluator, variables, deadline):
    """Untrusted floating support proposal; a refusal leaves the model alone."""
    from types import SimpleNamespace

    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        SumOverExpression,
        UnaryOp,
        Variable,
        VarType,
    )

    budget = Budget(deadline, limit=100000)
    ids = {id(v): j for j, v in enumerate(model._variables)}
    binary = {
        j
        for j, v in enumerate(variables)
        if v.var_type in (VarType.BINARY, VarType.INTEGER) and float(v.lb) == 0 and float(v.ub) == 1
    }

    def parse(expr):
        cache = {}
        stack = [(expr, False)]
        while stack:
            e, done = stack.pop()
            budget.pay()
            if id(e) in cache:
                continue
            if isinstance(e, Variable):
                if e.size != 1:
                    raise Refusal("screen scalar column")
                p = {(ids[id(e)],): 1.0}
            elif isinstance(e, Constant):
                if e.value.size != 1:
                    raise Refusal("screen scalar constant")
                p = {(): float(e.value)}
            else:
                if isinstance(e, UnaryOp) and e.op == "neg":
                    children = [e.operand]
                elif isinstance(e, SumOverExpression):
                    children = e.terms
                elif isinstance(e, BinaryOp) and e.op in ("+", "-", "*", "**"):
                    children = [e.left, e.right]
                else:
                    raise Refusal("screen operator")
                if not done:
                    if len(children) > 100000:
                        raise Refusal("screen arity")
                    stack.append((e, True))
                    stack.extend((c, False) for c in children)
                    continue
                parts = [cache[id(c)] for c in children]

                def product(a, b):
                    out = {}
                    for m, x in a.items():
                        for n, y in b.items():
                            budget.pay()
                            mon = tuple(sorted(m + n))
                            if len(mon) > 4:
                                raise Refusal("screen degree")
                            out[mon] = out.get(mon, 0.0) + x * y
                    if len(out) > 64:
                        raise Refusal("screen product size")
                    return out

                if isinstance(e, BinaryOp) and e.op == "*":
                    p = product(*parts)
                elif isinstance(e, BinaryOp) and e.op == "**":
                    n = parts[1].get((), 0)
                    if set(parts[1]) - {()} or n not in (0, 1, 2, 3):
                        raise Refusal("screen power")
                    p = {(): 1.0}
                    for _ in range(int(n)):
                        p = product(p, parts[0])
                else:
                    p = {}
                    for j, part in enumerate(parts):
                        sign = (
                            -1.0
                            if isinstance(e, UnaryOp)
                            or isinstance(e, BinaryOp)
                            and e.op == "-"
                            and j == 1
                            else 1.0
                        )
                        for mon, x in part.items():
                            budget.pay()
                            p[mon] = p.get(mon, 0.0) + sign * x
                        if len(p) > 1024:
                            raise Refusal("screen terms")
            if any(not math.isfinite(x) for x in p.values()):
                raise Refusal("screen arithmetic")
            # Spend the larger proposal budget only after a cubic support hint.
            # Purely quadratic and unrelated models keep the small screen cap.
            if any(
                len([v for v in mon if v not in binary]) == 3 and len(set(mon) - binary) <= 2
                for mon in p
            ):
                budget.limit = 1000000
            cache[id(e)] = {m: x for m, x in p.items() if x}
        return cache[id(expr)]

    objective = parse(model._objective.expression)
    if any(len(m) > 1 for m in objective):
        return False
    prices = {m[0]: x for m, x in objective.items() if len(m) == 1 and x > 0}
    if not prices:
        return False
    rows = []
    defs = {}
    entries = evaluator.constraint_row_map()
    if len(entries) > 100000:
        return False
    for start, stop, c in entries:
        if stop - start != 1:
            return False
        try:
            p = parse(c.body)
        except Refusal:
            continue
        if np.ndim(c.rhs) != 0:
            return False
        side = float(c.rhs) - p.pop((), 0.0)
        if c.sense == ">=":
            p = {m: -x for m, x in p.items()}
        row = SimpleNamespace(p=p, side=0, equality=c.sense == "==")
        rows.append(row)
        lin = [(m[0], x) for m, x in p.items() if len(m) == 1]
        non = [(m, x) for m, x in p.items() if len(m) > 1]
        if row.equality and side == 0 and len(lin) == 1 and len(non) == 1:
            v, a = lin[0]
            mon, b = non[0]
            if v not in mon:
                defs[v] = ({mon: -b / a}, row, abs(a))
        if (
            not row.equality
            and any(len(mon) == 1 and mon[0] in prices and x < 0 for mon, x in p.items())
            and any(len(mon) > 1 for mon in p)
        ):
            if structural_candidate(
                SimpleNamespace(rows=rows, defs=defs, prices=prices, binary=binary, budget=budget)
            ):
                return True
    for _ in range(8):
        for row in rows:
            budget.pay()
            if not row.equality or len(row.p) != 2 or any(len(m) != 1 for m in row.p):
                continue
            known = [m[0] for m in row.p if m[0] in defs]
            if len(known) == 1:
                u = known[0]
                v = next(m[0] for m in row.p if m[0] != u)
                if v not in defs:
                    defs[v] = ({(u,): 1.0}, row, 1.0)
    return structural_candidate(
        SimpleNamespace(rows=rows, defs=defs, prices=prices, binary=binary, budget=budget)
    )


def structural_candidate(cap):
    """Match cubic/head supports before any tolerance bands or bound sweeps.

    Definitions contain one monomial, so support substitution needs no exact
    coefficient arithmetic. Ignoring cancellations only admits extra candidates.
    """

    def expand(mon, trail=()):
        out = []
        for v in mon:
            cap.budget.pay()
            if v in cap.binary:
                continue
            if v in cap.defs:
                if v in trail or len(trail) > 8:
                    raise Refusal("screen definition cycle/depth")
                part = expand(next(iter(cap.defs[v][0])), trail + (v,))
            else:
                part = (v,)
            out.extend(part)
            if len(out) > 3:
                return tuple(out[:4])
        return tuple(sorted(out))

    heads = defaultdict(set)
    for row in cap.rows:
        cap.budget.pay()
        if row.side:
            continue
        support = [expand(mon) for mon in row.p]
        linear = {mon[0] for mon in support if len(mon) == 1}
        linear.update(mon[0] for mon in row.p if len(mon) == 1 and mon[0] in cap.binary)
        for mon in support:
            if len(mon) == 2:
                heads[frozenset(mon)].update(linear - set(mon))
    for row in cap.rows:
        cap.budget.pay()
        if row.equality or row.side:
            continue
        for mon, coef in row.p.items():
            if len(mon) != 1 or mon[0] not in cap.prices or coef >= 0:
                continue
            singles = set()
            for other in row.p:
                if other == mon:
                    continue
                expanded = expand(other)
                pair = frozenset(expanded)
                if len(expanded) != 3 or len(pair) > 2:
                    continue
                if len(pair) == 1:
                    singles.update(pair)
                    continue
                if any(heads[key] - pair for key in (pair, *(frozenset([v]) for v in pair))):
                    return True
            for v in singles:
                for w in singles - {v}:
                    cap.budget.pay()
                    pair = frozenset((v, w))
                    if any(heads[key] - pair for key in (pair, frozenset([v]), frozenset([w]))):
                        return True
    return False


def derive(cap):
    """Return immutable global rows and activity counts from captured premises."""
    if not structural_candidate(cap):
        return (), dict(pumps=0, stations=0)
    cap.resolve_lifts()
    rows = cap.rows
    budget = cap.budget
    pumps = []
    pending = []
    linear = [r for r in rows if all(len(m) <= 1 for m in r.p)]
    bycol = defaultdict(list)
    for r in linear:
        for m in r.p:
            if m:
                bycol[m[0]].append(r)
    # Head bounds need the nonnegative sign of every composed square, with
    # accepted definition error. Seed these before original-side propagation.
    for v, (p, row, coef) in cap.defs.items():
        try:
            ideal, e = cap.expanded(p)
            e += cap.residual(row) / coef
        except Refusal:
            continue
        if len(ideal) == 1:
            m, a = next(iter(ideal.items()))
            if len(m) == 2 and m[0] == m[1] and a > 0 and cap.box[v] is not None:
                lower_endpoint, h = cap.box[v]
                cap.box[v] = (max(lower_endpoint, -e), h)
                if cap.original[v] is not None:
                    lower_endpoint, h = cap.original[v]
                    cap.original[v] = (max(lower_endpoint, Q(0)), h)
    exact = cap.linear_bounds(False)
    accepted = cap.linear_bounds(True)
    heads = []
    for row in rows:
        try:
            p, e = cap.expanded(row.p)
        except Refusal:
            continue
        lin = [(m[0], a) for m, a in p.items() if len(m) == 1]
        non = [m for m in p if len(m) > 1]
        if len(lin) == 1 and non and all(len(m) == 2 for m in non):
            H, a = lin[0]
            support = {v for m in non for v in m}
            if not row.equality and a <= 0:
                continue
            if len(support) == 2 and not row.side and not p.get((), 0):
                heads.append((H, a, p, e + cap.residual(row), row))
    for row in rows:
        priced = [
            (m[0], a) for m, a in row.p.items() if len(m) == 1 and m[0] in cap.prices and a < 0
        ]
        if len(priced) != 1 or row.equality:
            continue
        P, neg = priced[0]
        c = -neg
        try:
            poly, unused = cap.expanded({m: a for m, a in row.p.items() if m != (P,)})
        except Refusal:
            continue
        gates = {v for m in poly for v in m if v in cap.binary}
        if len(gates) > 1:
            continue
        power_gate = next(iter(gates)) if gates else None
        y = power_gate
        clean = {}
        valid = True
        for m, a in poly.items():
            if m.count(y) > 1:
                valid = False
                break
            mon = tuple(v for v in m if v != y)
            if len(mon) != 3:
                valid = False
                break
            clean[mon] = clean.get(mon, Q(0)) + a
        pair = {v for m in clean for v in m}
        if not valid or len(pair) != 2 or row.side:
            continue
        for q, w in (tuple(pair), tuple(reversed(tuple(pair)))):
            y = power_gate
            if y is None:
                possible = {
                    v
                    for r in bycol[q]
                    if not r.side and len(r.p) == 2
                    for mon in r.p
                    for v in mon
                    if v in cap.binary
                }
                if len(possible) > 1:
                    continue
                y = next(iter(possible)) if possible else None
            flowlo = []
            flowhi = []
            for r in bycol[q]:
                budget.pay(len(r.p))
                if set(r.p) != {(q,), (y,)} or r.side:
                    continue
                a = r.p[(q,)]
                b = r.p[(y,)]
                if a * b >= 0:
                    continue
                (flowlo if a < 0 else flowhi).append((-b / a, r, abs(a)))
            if y is None:
                if cap.original[q] is None or cap.original[q][0] < 0:
                    continue
                ql, qu = cap.original[q]
                rl = ru = None
                al = au = Q(1)
            else:
                if not flowlo or not flowhi:
                    continue
                ql, rl, al = max(flowlo, key=lambda x: x[0])
                qu, ru, au = min(flowhi, key=lambda x: x[0])
            if ql < 0 or qu <= 0 or cap.original[w] is None or cap.original[w][0] <= 0:
                continue
            hm = [x for x in heads if {v for m in x[2] if len(m) == 2 for v in m} == {q, w}]
            if len(hm) != 1:
                continue
            H, ha, hpoly, herror, hrow = hm[0]
            # hrow has H coefficient positive: h >= H (or equality).
            b = [
                -sum(a for m, a in hpoly.items() if len(m) == 2 and m.count(q) == j) / ha
                for j in range(3)
            ]
            links = []
            for link in bycol[H]:
                budget.pay(len(link.p))
                if link.p.get((H,), 0) >= 0:
                    continue
                if y is None:
                    if len(link.p) != 2 or link.side:
                        continue
                elif len(link.p) != 3 or link.p.get((y,), 0) <= 0:
                    continue
                candidates = [
                    v for (v,), a in link.p.items() if v not in (H, y) and a == -link.p[(H,)]
                ]
                if len(candidates) == 1 and link.side == link.p.get((y,), Q(0)):
                    links.append((candidates[0], link, -link.p[(H,)]))
            if len(links) != 1:
                continue
            D, link, la = links[0]
            if exact[D] is None or accepted[D] is None:
                continue
            d = exact[D][0]
            if d <= 0:
                continue
            try:
                ideal, ep = cap.expanded({m: a for m, a in row.p.items() if m != (P,)}, y)
                a = [sum(v for m, v in ideal.items() if m.count(q) == j) for j in range(4)]
                ep += cap.residual(row)
                eh = herror / abs(ha)
                el = cap.residual(link) / la + link.p.get((y,), Q(0)) / la * cap.delta
                ed = max(Q(0), d - accepted[D][0])
                E = eh + el + ed
                lowerq = (
                    max(Q(0), cap.box[q][0])
                    if y is None
                    else max(Q(0), ql * (1 - cap.delta) - cap.residual(rl) / al)
                )
                upperq = (
                    cap.box[q][1]
                    if y is None
                    else min(cap.box[q][1], qu * (1 + cap.delta) + cap.residual(ru) / au)
                )
                wl, wu = cap.box[w]
                if d <= E or upperq <= 0 or wl <= 0:
                    continue
                beta = max(Q(0), -cap.box[P][0])
                qoff = Q(0) if y is None else max(Q(0), qu * cap.delta + cap.residual(ru) / au)
                pending.append(
                    (
                        dict(
                            P=P,
                            q=q,
                            w=w,
                            y=y,
                            D=D,
                            d=d,
                            qu=qu,
                            qp=upperq,
                            off=qoff,
                            beta=beta,
                            ep=ep,
                            c=c,
                            eh=eh,
                            el=el,
                            E=E,
                        ),
                        a,
                        b,
                        [d - E, lowerq, upperq, wl, wu],
                    )
                )
            except Refusal:
                continue
            break
    # Prove one common certificate on a containing box per identical curve
    # and tariff. Taking the union can only weaken k; all source bands remain
    # pump-specific in the final allowances. No near-equal cache-key matching.
    shared = defaultdict(list)
    for item in pending:
        shared[tuple(item[1] + item[2] + [item[0]["c"]])].append(item)
    for entries in shared.values():
        dom = list(entries[0][3])
        for entry in entries[1:]:
            for j, v in enumerate(entry[3]):
                dom[j] = max(dom[j], v) if j in (2, 4) else min(dom[j], v)
        sample, a, b, _ = entries[0]
        try:
            k = propose(a, b, sample["c"], *dom, budget)
        except Refusal:
            continue
        for p, _, _, _ in entries:
            A = max(
                p["beta"],
                k * p["qp"] * p["E"] + p["ep"] / p["c"],
                k * p["d"] * p["off"] + p["beta"],
            )
            if A <= Q(5, 100) * k * p["d"] * p["qu"]:
                p["k"] = k
                pumps.append(p)
    if not pumps:
        return (), dict(pumps=0, stations=0)
    output = []
    for p in pumps:
        E = p["eh"] + p["el"] + max(Q(0), p["d"] - accepted[p["D"]][0])
        A = max(
            p["beta"],
            p["k"] * p["qp"] * E + p["ep"] / p["c"],
            p["k"] * p["d"] * p["off"] + p["beta"],
        )
        output.append(export({p["P"]: Q(1), p["q"]: -p["k"] * p["d"]}, -A, cap.box))
    # +/-1 aliases prove pipe flow = the complete selected pump sum.
    parent = list(range(len(cap.box)))

    def root(v):
        while parent[v] != v:
            v = parent[v]
        return v

    for r in linear:
        if r.equality and r.side == 0 and len(r.p) == 2 and set(r.p.values()) == {Q(-1), Q(1)}:
            a, b = [m[0] for m in r.p]
            parent[root(a)] = root(b)
    groups = defaultdict(list)
    for p in pumps:
        groups[p["D"]].append(p)
    stationcount = 0
    adjacent = defaultdict(list)
    for r in linear:
        if r.equality:
            for m in r.p:
                if len(m) == 1:
                    adjacent[m[0]].append(r)
    allqs = {p["q"] for p in pumps}
    totals = defaultdict(list)
    stationroots = set()
    for total in linear:
        budget.pay(len(total.p))
        if not total.equality or total.side:
            continue
        qs = frozenset(m[0] for m in total.p if m[0] in allqs)
        rest = [m[0] for m in total.p if m[0] not in qs]
        if qs and len(rest) == 1:
            V = rest[0]
            if all(total.p[(q,)] == -total.p[(V,)] for q in qs):
                totals[qs].append((V, total))
                stationroots.add(root(V))
    losses = defaultdict(list)
    for L, (poly, r, coef) in cap.defs.items():
        try:
            ideal, e = cap.expanded(poly)
            e += cap.residual(r) / coef
        except Refusal:
            continue
        if len(ideal) != 1:
            continue
        m, rr = next(iter(ideal.items()))
        if len(m) == 2 and m[0] == m[1] and rr > 0 and root(m[0]) in stationroots:
            losses[root(m[0])].append((L, m[0], rr, e))
    for D, group in groups.items():
        qs = frozenset(p["q"] for p in group)
        if len(qs) != len(group):
            continue  # A pipe sum must count each pump flow exactly once.
        candidates = []
        matching = []
        for V, total in totals[qs]:
            matching.extend((V, total, *loss) for loss in losses[root(V)])
        for V, total, L, X, rr, e in matching:
            aliasband = None
            # Follow actual alias rows, accumulating each residual.
            todo = deque([(V, Q(0))])
            seen = set()
            while todo:
                v, err = todo.popleft()
                if v == X:
                    aliasband = err + cap.residual(total) / abs(total.p[(V,)])
                    break
                if v in seen:
                    continue
                seen.add(v)
                for ar in adjacent[v]:
                    if ar.side == 0 and len(ar.p) == 2 and set(ar.p.values()) == {Q(-1), Q(1)}:
                        u = next(m[0] for m in ar.p if m[0] != v)
                        todo.append((u, err + cap.residual(ar)))
            if aliasband is None:
                continue
            # Retain L symbolically while substituting short equality paths.
            queue = deque([({D: Q(1), L: Q(-1)}, Q(0), Q(0), 0)])
            best = None
            seen = set()
            while queue:
                pol, z, err, depth = queue.popleft()
                budget.pay(len(pol))
                key = (tuple(sorted(pol.items())), z)
                if key in seen:
                    continue
                seen.add(key)
                if D not in pol and L not in pol:
                    nominal = z
                    actual = z - err
                    ok = True
                    for v, a in pol.items():
                        if exact[v] is None or accepted[v] is None:
                            ok = False
                            break
                        nominal += a * (exact[v][0] if a > 0 else exact[v][1])
                        actual += a * (accepted[v][0] if a > 0 else accepted[v][1])
                    if ok and nominal > 0 and (best is None or nominal > best[0]):
                        best = (nominal, max(Q(0), nominal - actual) + e)
                if depth == 3:
                    continue
                for v, a in pol.items():
                    for ar in adjacent[v]:
                        scale = a / ar.p[(v,)]
                        new = pol.copy()
                        for mm, aa in ar.p.items():
                            if not mm:
                                continue
                            u = mm[0]
                            new[u] = new.get(u, Q(0)) - scale * aa
                            if not new[u]:
                                del new[u]
                        if len(new) <= 4:
                            queue.append(
                                (
                                    new,
                                    z + scale * (ar.side - ar.p.get((), 0)),
                                    err + abs(scale) * cap.residual(ar),
                                    depth + 1,
                                )
                            )
            if best:
                candidates.append((L, X, rr, aliasband, *best))
        # More than one possible retained loss is an ambiguous witness.
        if not candidates:
            continue
        L, X, r, RX, TL, Es = max(candidates, key=lambda item: (item[2], item[4]))
        try:
            BD = max(abs(x) for x in cap.box[D])
            BX = max(abs(x) for x in cap.box[X])
            nu = sum(max(Q(0), -cap.box[p["q"]][0]) for p in group)
            U = sum(p["qp"] for p in group)
            BQ = max(nu, U)
            Bs = []
            for p in group:
                ni = max(Q(0), -cap.box[p["q"]][0])
                k = p["k"]
                Bs.append(
                    max(
                        p["qp"] * (p["eh"] + p["el"]) + p["ep"] / (p["c"] * k),
                        p["beta"] / k + BD * ni,
                        p["beta"] / k + BD * max(ni, p["off"]),
                    )
                )
            C = max(U * (Es + r * RX * (BX + BQ)), nu * (BD + abs(TL) + r * nu * nu))
            As = sum(Bs) + C + r * nu**3
            U0 = sum(p["qu"] for p in group)
            if As > Q(5, 100) * (TL * U0 + r * U0**3):
                continue
            for j in range(9):
                t = j * U0 / 8
                co = defaultdict(Q)
                for p in group:
                    co[p["P"]] += 1 / p["k"]
                    co[p["q"]] -= TL + 3 * r * t * t
                output.append(export(co, -2 * r * t**3 - As, cap.box))
            stationcount += 1
        except (Refusal, TypeError):
            continue
    return tuple(output), dict(pumps=len(pumps), stations=stationcount)


def prepare(model, snapshot, variables, deadline):
    """One finite step before ordinary solving; never wraps either solve entry."""
    started = time.perf_counter()
    model._pump_floor_rows = ()
    model._pump_floor_columns = tuple(model._variables)
    model._pump_floor_premises = None
    # Per-solve marker state, shared by every model the rows are carried to:
    # whether a relaxation received rows, and which withheld lines were printed.
    model._pump_floor_report = dict(used=False, withheld=set())
    counts = dict(pumps=0, stations=0)
    reason = "no candidate"
    try:
        if snapshot is None or variables is None:
            raise Refusal("no verification snapshot")
        evaluator = snapshot[0]
        if type(evaluator).__name__ != "TapeNLPEvaluator":
            raise Refusal("unverified evaluator")
        if not screen(model, variables):
            raise Refusal("structural screen")
        if not preflight(model, evaluator, variables, deadline):
            raise Refusal("no cubic/head support")
        cap = Capture(model, evaluator, variables, Budget(deadline))
        certified, counts = derive(cap)
        if certified:
            model._pump_floor_premises = (
                cap.premises,
                np.array([float(np.asarray(v.lb)) for v in variables]),
                np.array([float(np.asarray(v.ub)) for v in variables]),
                cap.types,
            )
            model._pump_floor_rows = certified
            reason = "none"
    except (Refusal, Exhausted) as exc:
        reason = str(exc)
    elapsed = time.perf_counter() - started
    # acted=1 is printed by emit, when a relaxation first receives rows.
    marker(
        f"[feature] name=pumpfloors applicable={int(bool(counts['pumps']))} "
        f"acted=0 seconds={elapsed:.9f}"
    )
    marker(
        f"[pumpfloors] pumps={counts['pumps']} stations={counts['stations']} "
        f"rows={len(model._pump_floor_rows)} refusal={reason}"
    )
    if not model._pump_floor_rows:
        marker(f"[pumpfloors] refused: {reason}")
    model._pump_floor_counts = counts


def marker(line):
    """Print a marker line, only when ``DISCOPT_FEATURE_MARKERS=1`` (the benchmark harness)."""
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
        print(line, file=sys.stderr, flush=True)


def stored_side(constraint):
    """The stored side of a scalar row, as a value that later changes cannot alter."""
    return float(np.asarray(constraint.rhs, dtype=np.float64).reshape(-1)[0])


def covered(model):
    """None if the search of ``model`` still checks what the certificate used.

    The rows hold on every point that the checks of the certified model
    accept. A searched model is covered when it keeps the certified columns
    as a prefix, keeps every captured row as the same constraint with the
    same body, sense and side, and has no bound outside the captured box. It
    may add rows and columns, and tighten bounds, which only remove accepted
    points. A tracked rewrite of the search (a lift, a reformulation or a
    search copy) refuses, as does a rewrite that replaces a captured row or
    changes a column's type. Otherwise the reason it is not covered:
    ``lifted``, ``columns``, ``row``, ``bound`` or ``type``.
    """
    from discopt.solvers._publication import is_lifted

    columns = getattr(model, "_pump_floor_columns", ())
    premises = getattr(model, "_pump_floor_premises", None)
    if premises is None:
        return "row"
    if is_lifted():
        return "lifted"
    if len(model._variables) < len(columns) or any(
        a is not b for a, b in zip(columns, model._variables)
    ):
        return "columns"  # A rewrite changed column identities; never guess a remapping.
    rows, lower, upper, types = premises
    present = {id(c): c for c in model._constraints}
    for c, body, sense, rhs in rows:
        if present.get(id(c)) is not c or c.body is not body or c.sense != sense:
            return "row"
        if stored_side(c) != rhs:
            return "row"
    for v, lo, hi in zip(columns, lower, upper):
        if not (float(np.asarray(v.lb)) >= lo and float(np.asarray(v.ub)) <= hi):
            return "bound"
    # The bands charge binary snapping and integrality for the captured types.
    if any(v.var_type != t for v, t in zip(columns, types)):
        return "type"
    return None


def emit(ctx, model):
    if not getattr(model, "_pump_floor_rows", ()):
        return
    report = model._pump_floor_report
    reason = covered(model)
    if reason is not None:
        after_use = int(report["used"])
        if after_use not in report["withheld"]:
            report["withheld"].add(after_use)
            marker(f"[pumpfloors] refused: withheld reason={reason} after_use={after_use}")
        return
    added = 0
    for row, side in model._pump_floor_rows:
        before = len(ctx.rows)
        ctx.add_row({v: -a for v, a in row}, -side)
        if len(ctx.rows) != before + 1:
            continue  # The LP builder declined an oversized side; refuse this row.
        ctx.nonenvelope_rows.append(before)
        added += 1
    if added and not report["used"]:
        report["used"] = True
        marker("[feature] name=pumpfloors applicable=1 acted=1 seconds=0.000000000")


def carry(source, target):
    """Keep immutable rows only through an identity-preserving column prefix."""
    columns = getattr(source, "_pump_floor_columns", ())
    if len(target._variables) >= len(columns) and all(
        a is b for a, b in zip(columns, target._variables)
    ):
        target._pump_floor_rows = source._pump_floor_rows
        target._pump_floor_columns = columns
        target._pump_floor_premises = getattr(source, "_pump_floor_premises", None)
        target._pump_floor_report = source._pump_floor_report
