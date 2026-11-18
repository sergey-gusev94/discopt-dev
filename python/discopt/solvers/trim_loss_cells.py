"""Exact objective cells for interchangeable bounded integer pattern slots.

The original expression graph is retained for an independent witness check.
Recognition, the tolerance certificate, complete pattern enumeration and native
search share one work/time budget. Nothing is changed on a refusal.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
import functools
import inspect
import math
import os
import numpy as np
import time
import sys


class Refusal(Exception):
    """No certificate from this attempt."""


def _platform_contract(b):
    """Check the arithmetic contract, including EL9's glibc 2.34.

    glibc 2.34--2.39 dbl-64/e_pow.c bounds pow error by 0.54 ulp,
    including its no-FMA path; our per-operation allowance is 32 epsilon.
    Exact comparisons below are runtime probes, not substitutes for that bound.
    """
    import ctypes
    import platform

    b.charge(8192)
    try:
        libc = ctypes.CDLL(None)
        libc.gnu_get_libc_version.restype = ctypes.c_char_p
        version = libc.gnu_get_libc_version().decode("ascii").split(".")
        valid = len(version) == 2 and int(version[0]) == 2 and 34 <= int(version[1]) <= 39
        valid = valid and platform.machine() == "x86_64" and libc.fegetround() == 0
    except (AttributeError, OSError, ValueError):
        valid = False
    if not valid or sys.float_info.radix != 2 or sys.float_info.mant_dig != 53:
        raise Refusal("floating platform")
    tiny = math.ldexp(1.0, -1022)
    half = math.ldexp(1.0, -1023)
    if tiny * 0.5 != half or half * 2.0 != tiny:
        raise Refusal("gradual underflow")
    u = F(32, 2**52)
    for x in (tiny, 0.25, 1.0 - 2**-52, 2.0, 2.0**100, 2.0**500):
        q = F(x)
        root, square, sqroot = math.pow(x, 0.5), math.pow(x, 2.0), math.sqrt(x)
        if (
            not all(math.isfinite(v) for v in (root, square, sqroot))
            or min(root, sqroot) < 0
            or abs(F(root) ** 2 - q) > u * max(1, q)
            or abs(F(sqroot) ** 2 - q) > u * max(1, q)
            or abs(F(square) - q * q) > u * max(1, q * q)
            or math.pow(x, 1.0) != x
            or math.pow(x, 0.0) != 1.0
        ):
            raise Refusal("floating arithmetic probe")


class Budget:
    def __init__(self, remaining):
        self.start = time.perf_counter()
        self.share = min(5.0, max(0.0, float(remaining)) * 0.1)
        self.work = 0
        self.nodes = 0
        self.domains = 0

    def poll(self):
        if time.perf_counter() - self.start >= self.share:
            raise Refusal("budget")

    def charge(self, n=1):
        self.work += n
        if self.work > 10_000_000_000 or time.perf_counter() - self.start >= self.share:
            raise Refusal("budget")

    def exact(self, x):
        self.charge(4)
        x = F(x)
        if max(x.numerator.bit_length(), x.denominator.bit_length()) > 2048:
            raise Refusal("arithmetic")
        return x


def integer(x):
    x = F(x)
    if x.denominator != 1 or abs(x) >= 2**53:
        raise Refusal("integer data")
    return int(x)


def bound(x):
    x = float(x)
    if math.isnan(x):
        raise Refusal("NaN bound")
    return None if abs(x) >= 1e19 or math.isinf(x) else F(x)


@dataclass
class Row:
    expr: tuple
    linear: dict
    constant: F
    terms: list
    lhs: F | None
    rhs: F | None


@dataclass
class Count:
    x: int
    selectors: tuple
    values: tuple
    levels: tuple | None
    definition: int | None
    amo: int | None
    domain: dict | None = None


class Source:
    def __init__(self, model, b):
        from discopt.modeling.core import (
            Variable,
            Constant,
            BinaryOp,
            UnaryOp,
            FunctionCall,
            SumOverExpression,
            ObjectiveSense,
        )

        self.b = b
        self.variables = tuple(model._variables)
        if not 0 < len(self.variables) <= 20_000 or len(model._constraints) > 20_000:
            raise Refusal("size")
        if any(int(v.size) != 1 for v in self.variables):
            raise Refusal("array variables")
        if model._builder_linear_blocks:
            raise Refusal("builder rows")
        if model._objective is None or model._objective.sense != ObjectiveSense.MINIMIZE:
            raise Refusal("objective sense")
        # These sources are outside the scalar algebraic model proved here.
        for name in (
            "_disjunctions",
            "_indicator_constraints",
            "_sos_constraints",
            "_logical_constraints",
            "_complementarities",
        ):
            if getattr(model, name, None):
                raise Refusal("nonalgebraic rows")
        if len({v.name for v in self.variables}) != len(self.variables):
            raise Refusal("duplicate names")
        if getattr(model, "_gdp_factory_disjunctions", None) or getattr(
            model, "_gdp_factory_disjuncts", None
        ):
            raise Refusal("GDP factory state")
        if not any(v.var_type.value == "binary" for v in self.variables):
            raise Refusal("binary activation")
        _platform_contract(b)
        self.ids = {id(v): i for i, v in enumerate(self.variables)}
        b.charge(128 * len(self.variables))
        self.bounds = [(bound(v.lb), bound(v.ub)) for v in self.variables]
        self.types = [v.var_type.value for v in self.variables]

        def capture(e, depth=0):
            b.charge(128)
            b.nodes += 1
            if b.nodes > 200_000 or depth > 768:
                raise Refusal("expression budget")
            if type(e) is Variable:
                if id(e) not in self.ids:
                    raise Refusal("foreign variable")
                return ("v", self.ids[id(e)])
            if type(e) is Constant:
                if e.value.size != 1:
                    raise Refusal("array constant")
                return ("c", b.exact(float(e.value)))
            if type(e) is BinaryOp:
                if e.op not in ("+", "-", "*", "/", "**"):
                    raise Refusal("operator")
                return (e.op, capture(e.left, depth + 1), capture(e.right, depth + 1))
            if type(e) is UnaryOp and e.op in ("neg", "-"):
                return ("neg", capture(e.operand, depth + 1))
            if type(e) is FunctionCall and e.func_name == "sqrt" and len(e.args) == 1:
                return ("sqrt", capture(e.args[0], depth + 1))
            if type(e) is SumOverExpression:
                return ("sum", *(capture(t, depth + 1) for t in e.terms))
            raise Refusal("expression type")

        self.rows = []
        for c in model._constraints:
            if c.rhs != 0 or c.sense not in ("<=", ">=", "=="):
                raise Refusal("row sense")
            e = capture(c.body)
            a, constant, terms = self.split(e)
            lhs = -constant if c.sense in (">=", "==") else None
            rhs = -constant if c.sense in ("<=", "==") else None
            if lhs is not None:
                integer(lhs)
            if rhs is not None:
                integer(rhs)
            self.rows.append(Row(e, a, constant, terms, lhs, rhs))
        self.objective = capture(model._objective.expression)
        self.obj, self.offset, terms = self.split(self.objective)
        if terms:
            raise Refusal("nonlinear objective")

    def split(self, expr):
        """Split only additive/constant scaling nodes; preserve nonlinear terms."""
        a, terms, constant = {}, [], F(0)

        def walk(e, scale):
            nonlocal constant
            self.b.charge(48)
            op = e[0]
            if op == "c":
                constant += scale * e[1]
            elif op == "v":
                if e[1] in a:
                    raise Refusal("repeated affine column")
                a[e[1]] = scale
            elif op in ("+", "-", "sum"):
                for k, child in enumerate(e[1:]):
                    walk(child, -scale if op == "-" and k == 1 else scale)
            elif op == "neg":
                walk(e[1], -scale)
            elif op == "*" and (e[1][0] == "c" or e[2][0] == "c"):
                c, child = (e[1], e[2]) if e[1][0] == "c" else (e[2], e[1])
                # Even a zero-scaled unsupported term is visited and refused.
                walk(child, scale * c[1])
            else:
                terms.append((scale, e))

        walk(expr, F(1))
        return a, self.b.exact(constant), terms

    def evaluate(self, e, point):
        self.b.charge(64)
        op = e[0]
        if op == "v":
            return F(point[e[1]])
        if op == "c":
            return e[1]
        values = [self.evaluate(t, point) for t in e[1:]]
        if op in ("+", "sum"):
            value = sum(values, F(0))
        elif op == "-":
            value = values[0] - values[1]
        elif op == "neg":
            value = -values[0]
        elif op == "*":
            value = math.prod(values)
        elif op == "/":
            if not values[1]:
                raise Refusal("division domain")
            value = values[0] / values[1]
        elif op == "sqrt" or (op == "**" and values[1] == F(1, 2)):
            x = values[0]
            if x < 0:
                raise Refusal("root domain")
            n, d = math.isqrt(x.numerator), math.isqrt(x.denominator)
            if n * n != x.numerator or d * d != x.denominator:
                raise Refusal("nonrational root")
            value = F(n, d)
        elif op == "**" and values[1] in (0, 1, 2):
            value = values[0] ** int(values[1])
        else:
            raise Refusal("exact expression")
        return self.b.exact(value)

    def incidence(self, e):
        self.b.charge(16)
        if e[0] == "v":
            return {e[1]}
        if e[0] == "c":
            return set()
        out = set()
        for child in e[1:]:
            out.update(self.incidence(child))
        return out

    def check(self, point):
        if len(point) != len(self.variables):
            raise Refusal("lift size")
        for i, (x, (lo, hi)) in enumerate(zip(point, self.bounds)):
            self.b.charge(32)
            if F(float(x)) != x or (lo is not None and x < lo) or (hi is not None and x > hi):
                raise Refusal("lift bound")
            if self.types[i] != "continuous" and F(x).denominator != 1:
                raise Refusal("lift integrality")
        for row in self.rows:
            value = self.evaluate(row.expr, point)
            # Stored expressions include their original constant.
            if (row.lhs is not None and value < row.lhs + row.constant) or (
                row.rhs is not None and value > row.rhs + row.constant
            ):
                raise Refusal("original witness row")
        return self.evaluate(self.objective, point)


class Decoded:
    def __init__(self, source):
        self.s, self.b = source, source.b
        s, b = self.s, self.b
        self.counts, selector_owner, consumed = {}, {}, set()
        enclosing_domains = 0
        linear = [r for r, row in enumerate(s.rows) if not row.terms]
        # Defining equalities plus an actual at-most-one row, not a square
        # syntactic pattern. Count levels are recovered below from affine uses.
        for r in linear:
            b.charge(64 * (len(s.rows[r].linear) + 1))
            row = s.rows[r]
            if row.lhs is None or row.lhs != row.rhs:
                continue
            candidates = [x for x, c in row.linear.items() if c == 1 and s.types[x] != "binary"]
            if len(candidates) != 1:
                continue
            x = candidates[0]
            selectors = tuple(v for v in row.linear if v != x)
            if not selectors or any(s.types[v] != "binary" for v in selectors):
                continue
            b.charge(64 * len(linear) * (len(selectors) + 1))
            amo = []
            for t in linear:
                b.poll()
                if (
                    s.rows[t].rhs == 1
                    and s.rows[t].lhs is None
                    and s.rows[t].linear == {v: F(1) for v in selectors}
                ):
                    amo.append(t)
            if len(amo) != 1:
                continue
            if any(v in selector_owner for v in selectors) or x in self.counts:
                raise Refusal("shared encoding")
            enclosing_domains += len(selectors) + 1
            if enclosing_domains > 200_000:
                raise Refusal("domain enclosure budget")
            if s.types[x] == "continuous" and any(
                side is not None and side.denominator != 1 for side in s.bounds[x]
            ):
                raise Refusal("fractional image bound")
            values = (integer(row.rhs), *(integer(row.rhs - row.linear[v]) for v in selectors))
            for v in selectors:
                selector_owner[v] = x
            self.counts[x] = Count(x, selectors, values, None, r, amo[0])
            consumed.update((r, amo[0]))
        factors = set()
        for row in s.rows:
            for _, term in row.terms:
                factors.update(s.incidence(term))
        for x in factors:
            if x in self.counts:
                continue
            if x in selector_owner or s.types[x] == "continuous":
                raise Refusal("factor domain")
            lo, hi = s.bounds[x]
            if lo is None or hi is None:
                raise Refusal("unbounded direct count")
            lo, hi = integer(lo), integer(hi)
            if lo < 0 or hi - lo + 1 > 10_000 or hi < lo:
                raise Refusal("direct domain")
            enclosing_domains += hi - lo + 1
            if enclosing_domains > 200_000:
                raise Refusal("domain enclosure budget")
            self.counts[x] = Count(x, (), (), tuple(range(lo, hi + 1)), None, None)
        # Fixed conservative setup tariff covers scalar reads/copies,
        # comparisons and loop control in all incidence, ownership, definition,
        # and affine-use passes, including candidates subsequently rejected.
        b.charge(
            256 * (len(self.counts) + 1) * sum(len(r.linear) + len(r.terms) + 1 for r in s.rows)
        )
        # Lower links give the multiplicity count, including its offset. A
        # candidate is valid only when the matching upper link is also exact.
        multiplicities = {}
        for x, c in self.counts.items():
            b.poll()
            for r in linear:
                b.poll()
                if r in consumed:
                    continue
                row = s.rows[r]
                if row.lhs is not None or row.rhs is None:
                    continue
                owned = set(c.selectors) if c.selectors else {x}
                other = set(row.linear) - owned
                if len(other) != 1:
                    continue
                y = next(iter(other))
                if (
                    y in factors
                    or y in selector_owner
                    or s.types[y] != "binary"
                    or row.linear[y] != 1
                ):
                    continue
                if c.selectors:
                    levels = (
                        integer(row.rhs),
                        *(integer(row.rhs - row.linear.get(v, 0)) for v in c.selectors),
                    )
                else:
                    if row.linear.get(x) != -1 or row.rhs != 0:
                        continue
                    levels = c.levels
                if min(levels) < 0 or len(set(levels)) != len(levels):
                    continue
                old = c.levels
                c.levels = levels
                upper = []
                for t in linear:
                    b.poll()
                    if t in consumed or t == r:
                        continue
                    co, const = self.collapse(s.rows[t].linear, only={x})
                    if (
                        s.rows[t].lhs is None
                        and set(co) == {x, y}
                        and co[x] == 1
                        and co[y] <= -1
                        and s.rows[t].rhs == const
                    ):
                        integer(-co[y])
                        upper.append(t)
                if len(upper) == 1:
                    if x in multiplicities or any(v[0] == y for v in multiplicities.values()):
                        raise Refusal("shared activation")
                    multiplicities[x] = (y, r, upper[0])
                    consumed.update((r, upper[0]))
                    break
                c.levels = old
        if not multiplicities:
            raise Refusal("activation links")
        self.ms = list(multiplicities)
        self.ys = [multiplicities[x][0] for x in self.ms]
        self.items, self.demand_rows = [], []
        # The link roles disambiguate factors even with a single item. Infer
        # encoded content levels by a finite difference in multiplicity.
        for r, row in enumerate(s.rows):
            if not row.terms:
                continue
            if (row.lhs is None) == (row.rhs is None):
                raise Refusal("demand sides")
            sign = F(1) if row.lhs is not None else F(-1)
            side = row.lhs if sign == 1 else -row.rhs
            byslot = {}
            for coefficient, term in row.terms:
                vs = s.incidence(term)
                if len(vs) != 2 or not vs <= self.counts.keys():
                    raise Refusal("two-count term")
                mm = vs & multiplicities.keys()
                if len(mm) != 1:
                    raise Refusal("multiplicity role")
                m = next(iter(mm))
                a = next(iter(vs - {m}))
                if m in byslot:
                    raise Refusal("duplicate slot term")
                cm, ca = self.counts[m], self.counts[a]
                if cm.selectors:
                    mstates = [
                        st
                        for st in range(len(cm.values))
                        if self.state_valid(cm, self.state_point(cm, st))
                    ]
                else:
                    mstates = list(cm.levels)
                if len(mstates) < 2:
                    raise Refusal("constant multiplicity")
                m0, m1 = mstates[0], mstates[1]
                mu0, mu1 = self.level(cm, m0), self.level(cm, m1)
                if mu0 == mu1:
                    raise Refusal("multiplicity levels")
                astates = list(range(len(ca.values))) if ca.selectors else list(ca.levels)
                levels = []
                for av in astates:
                    vals = []
                    for mv in (m0, m1):
                        point = self.pair_values(cm, mv, ca, av)
                        value = coefficient * s.evaluate(term, point)
                        value += row.linear.get(cm.x, 0) * point[cm.x]
                        if cm.selectors and mv:
                            value += row.linear.get(cm.selectors[mv - 1], 0)
                        vals.append(value * sign)
                    levels.append(integer((vals[1] - vals[0]) / (mu1 - mu0)))
                if len(set(levels)) != len(levels) or min(levels) < 0:
                    raise Refusal("count levels")
                if ca.levels is not None and tuple(levels) != ca.levels:
                    raise Refusal("inconsistent count")
                ca.levels = tuple(levels)
                byslot[m] = (a, coefficient, term)
            if set(byslot) != set(self.ms):
                raise Refusal("missing slot")
            affine, constant = self.collapse(row.linear)
            if set(affine) - set(self.ms) - {v[0] for v in byslot.values()}:
                raise Refusal("unpaired affine use")
            shift = constant * sign
            for m, (a, coefficient, term) in byslot.items():
                cm, ca = self.counts[m], self.counts[a]
                mstates = (
                    [
                        st
                        for st in range(len(cm.values))
                        if self.state_valid(cm, self.state_point(cm, st))
                    ]
                    if cm.selectors
                    else cm.levels
                )
                astates = range(len(ca.values)) if ca.selectors else ca.levels
                kappa = None
                for mv, av in product(mstates, astates):
                    b.charge(64)
                    point = self.pair_values(cm, mv, ca, av)
                    mu, aa = self.level(cm, mv), self.level(ca, av)
                    value = (
                        sign
                        * (
                            coefficient * s.evaluate(term, point)
                            + affine.get(m, 0) * mu
                            + affine.get(a, 0) * aa
                        )
                        - mu * aa
                    )
                    integer(value)
                    if kappa is None:
                        kappa = value
                    elif value != kappa:
                        raise Refusal("finite grid identity")
                shift += kappa
            demand = max(0, integer(side - shift))
            self.items.append([byslot[m][0] for m in self.ms])
            self.demand_rows.append((r, demand))
            consumed.add(r)
        if not self.items or not any(d for _, d in self.demand_rows):
            raise Refusal("positive demand")
        all_contents = [x for item in self.items for x in item]
        if len(set(all_contents)) != len(all_contents) or set(all_contents) & set(self.ms):
            raise Refusal("shared content")
        if set(self.counts) != set(self.ms + all_contents):
            raise Refusal("unowned encoding")
        if any(c.levels is None for c in self.counts.values()):
            raise Refusal("undecoded level")
        owned = set(self.ys)
        for c in self.counts.values():
            owned.update(self.owned(c))
        if owned != set(range(len(s.variables))):
            raise Refusal("unowned variable")
        self.scalar_rows = {m: [] for m in self.ms}
        self.local_rows = [[] for _ in self.ms]
        for r, row in enumerate(s.rows):
            if r in consumed:
                continue
            if row.terms:
                raise Refusal("extra nonlinear row")
            co, constant = self.collapse(row.linear)
            self.integer_local(co, constant)
            if not co:
                raise Refusal("constant row")
            assigned = False
            for j, m in enumerate(self.ms):
                if set(co) <= {m, self.ys[j]}:
                    self.scalar_rows[m].append((r, co, constant))
                    assigned = True
                    break
                contents = {item[j] for item in self.items}
                if set(co) <= contents:
                    self.local_rows[j].append((r, co, constant))
                    assigned = True
                    break
            if not assigned:
                raise Refusal("cross-slot row")
        # Link rows are scalar restrictions too, as are every declared bound,
        # fixed selector and declared type in each uniquely encoded state.
        self.caps = []
        for j, m in enumerate(self.ms):
            y, r, t = multiplicities[m]
            for rowid in (r, t):
                co, constant = self.collapse(s.rows[rowid].linear)
                self.scalar_rows[m].append((rowid, co, constant))
            c = self.counts[m]
            states = range(len(c.values)) if c.selectors else c.levels
            admitted = []
            c.domain = {}
            for st in states:
                point = self.state_point(c, st)
                if not self.state_valid(c, point):
                    continue
                mu = self.level(c, st)
                c.domain[mu] = st
                for yy in (0, 1):
                    b.domains += 1
                    b.charge(128)
                    if b.domains > 200_000:
                        raise Refusal("domain budget")
                    if not self.in_bounds(y, F(yy)):
                        continue
                    values = {m: mu, y: yy}
                    if all(
                        self.linear_holds(rowid, co, constant, values)
                        for rowid, co, constant in self.scalar_rows[m]
                    ):
                        admitted.append((yy, mu))
            u = max((mu for yy, mu in admitted if yy), default=0)
            if sorted(admitted) != [(0, 0)] + [(1, v) for v in range(1, u + 1)] or u < 1:
                raise Refusal("multiplicity holes")
            c.domain = {value: state for value, state in c.domain.items() if value <= u}
            self.caps.append(u)
        for x in all_contents:
            c = self.counts[x]
            c.domain = {}
            states = range(len(c.values)) if c.selectors else c.levels
            for st in states:
                b.domains += 1
                b.charge(128)
                if b.domains > 200_000:
                    raise Refusal("domain budget")
                point = self.state_point(c, st)
                if self.state_valid(c, point):
                    c.domain[self.level(c, st)] = st
            if not c.domain:
                raise Refusal("empty content domain")
        co, self.offset = self.collapse(s.obj, constant=s.offset)
        if set(co) - set(self.ms + self.ys):
            raise Refusal("objective ownership")
        self.alpha = co.get(self.ms[0], F(0))
        if self.alpha <= 0 or any(co.get(m, 0) != self.alpha for m in self.ms):
            raise Refusal("roll cost")
        self.fees = [co.get(y, F(0)) for y in self.ys]
        b.charge(16 * len(self.ms) ** 2 + 16 * len(self.ms))
        self.order = sorted(range(len(self.ms)), key=lambda j: (-self.caps[j], self.fees[j]))
        if [self.fees[j] for j in self.order] != sorted(self.fees):
            raise Refusal("cap fee order")
        # A positive, common resource row makes prefix pruning valid in every
        # slot. All additional local rows and bounds are checked at every leaf.
        resources = []
        knives = []
        for j in range(len(self.ms)):
            rr = []
            qq = []
            for r, a, c in self.local_rows[j]:
                vector = [a.get(item[j], F(0)) for item in self.items]
                row = s.rows[r]
                if row.rhs is not None and all(v > 0 and F(v).denominator == 1 for v in vector):
                    side = integer(row.rhs - c)
                    if side >= 1:
                        rr.append((tuple(map(integer, vector)), side))
                    if set(vector) == {F(1)} and side >= 1:
                        qq.append(side)
            resources.append(set(rr))
            knives.append(set(qq))
        common = set.intersection(*resources)
        if not common:
            raise Refusal("common width")
        b.charge(64 * len(common) * (len(self.items) + 1))
        demand = [v for _, v in self.demand_rows]
        self.weights, self.width = max(
            common,
            key=lambda resource: (
                F(sum(w * v for w, v in zip(resource[0], demand)), resource[1]),
                resource,
            ),
        )
        common_knife = set.intersection(*knives)
        self.knife = min(common_knife) if common_knife else None
        self.patterns = []
        domains = [
            sorted(set().union(*(set(self.counts[item[j]].domain) for j in range(len(self.ms)))))
            for item in self.items
        ]
        b.charge(sum(16 * len(domain) ** 2 + 16 * len(domain) for domain in domains))
        pattern = []

        def visit(i, load, count):
            b.charge(64)
            if i > 768:
                raise Refusal("pattern stack budget")
            if load > self.width or (self.knife is not None and count > self.knife):
                return
            if i == len(domains):
                feasible = []
                for j in range(len(self.ms)):
                    b.charge(128 * len(pattern))
                    values = {item[j]: v for item, v in zip(self.items, pattern)}
                    ok = all(v in self.counts[x].domain for x, v in values.items()) and all(
                        self.linear_holds(r, a, c, values) for r, a, c in self.local_rows[j]
                    )
                    feasible.append(ok)
                if len(set(feasible)) != 1:
                    raise Refusal("heterogeneous patterns")
                if feasible[0]:
                    if (
                        2048 * b.nodes
                        + 128 * (len(self.patterns) + 1) * len(pattern)
                        + 256 * enclosing_domains
                        > 512 * 1024**2
                    ):
                        raise Refusal("pattern memory")
                    self.patterns.append(tuple(pattern))
                    if len(self.patterns) > 200_000:
                        raise Refusal("pattern budget")
                return
            for v in domains[i]:
                b.charge(32)
                pattern.append(v)
                visit(i + 1, load + self.weights[i] * v, count + v)
                pattern.pop()

        visit(0, 0, 0)
        if not self.patterns:
            raise Refusal("empty pattern pool")
        # 512 MiB is a common extra-storage cap. Python objects get an outward
        # fixed 128-byte tariff per scalar/node/entry, including hash storage.
        entries = (
            b.nodes
            + sum(len(p) for p in self.patterns)
            + sum(len(c.levels) for c in self.counts.values())
        )
        if entries * 128 > 512 * 1024**2:
            raise Refusal("memory")

    @staticmethod
    def owned(c):
        return (c.x, *c.selectors)

    @staticmethod
    def level(c, state):
        return c.levels[state] if c.selectors else state

    def state_point(self, c, state):
        self.b.charge(32 * (len(c.selectors) + 1))
        if not c.selectors:
            return {c.x: F(state)}
        return {
            c.x: F(c.values[state]),
            **{v: F(k + 1 == state) for k, v in enumerate(c.selectors)},
        }

    def pair_values(self, c, cs, a, aa):
        self.b.charge(32)
        return {
            c.x: F(c.values[cs] if c.selectors else cs),
            a.x: F(a.values[aa] if a.selectors else aa),
        }

    def in_bounds(self, x, value):
        lo, hi = self.s.bounds[x]
        return (lo is None or value >= lo) and (hi is None or value <= hi)

    def state_valid(self, c, point):
        for x, v in point.items():
            self.b.charge(32)
            if not self.in_bounds(x, v) or (self.s.types[x] != "continuous" and v.denominator != 1):
                return False
        return True

    def collapse(self, a, constant=F(0), only=None):
        a = dict(a)
        out = {}
        candidates = self.counts.items() if only is None else ((x, self.counts[x]) for x in only)
        for x, c in candidates:
            if not c.selectors:
                continue
            touched = any(v in a for v in self.owned(c))
            if not touched:
                continue
            if c.levels is None:
                raise Refusal("affine use before decoding")
            values = [
                a.get(x, 0) * val + (a.get(c.selectors[k - 1], 0) if k else 0)
                for k, val in enumerate(c.values)
            ]
            self.b.charge(64 * len(values))
            t = next((k for k in range(1, len(values)) if c.levels[k] != c.levels[0]), None)
            if t is None:
                raise Refusal("constant encoding")
            factor = F(values[t] - values[0], c.levels[t] - c.levels[0])
            shift = values[0] - factor * c.levels[0]
            if any(value != factor * level + shift for value, level in zip(values, c.levels)):
                raise Refusal("unmatched affine use")
            for v in self.owned(c):
                a.pop(v, None)
            if factor:
                out[x] = factor
            constant += shift
        for v, c in a.items():
            if c:
                out[v] = c
        return out, constant

    @staticmethod
    def integer_local(a, c):
        if F(c).denominator != 1 or any(F(v).denominator != 1 for v in a.values()):
            raise Refusal("noninteger local row")

    def linear_holds(self, r, a, c, values):
        self.integer_local(a, c)
        self.b.charge(64 * (len(a) + 1))
        value = sum((coef * values[x] for x, coef in a.items()), c)
        row = self.s.rows[r]
        return (row.lhs is None or value >= row.lhs) and (row.rhs is None or value <= row.rhs)

    def lift(self, columns):
        point = [F(0)] * len(self.s.variables)
        for rank, j in enumerate(self.order):
            mu, pattern = columns[rank] if rank < len(columns) else (0, self.patterns[0])
            point[self.ys[j]] = F(rank < len(columns))
            for x, v in [(self.ms[j], mu), *((item[j], p) for item, p in zip(self.items, pattern))]:
                c = self.counts[x]
                for col, value in self.state_point(c, c.domain[v]).items():
                    point[col] = value
        return point


def _root_bounds(x):
    # Normalize to [1/2, 4); integer sqrt brackets the result without
    # converting the radicand to double. Keep every temporary below 2048 bits.
    if x < 0:
        raise Refusal("root enclosure")
    if not x:
        return F(0), F(0)
    x = F(x)
    n, d = x.numerator, x.denominator
    precision = min(64, (2048 - max(n.bit_length(), d.bit_length()) - 4) // 2)
    if precision < 16:
        raise Refusal("root enclosure precision")
    exponent = 2 * ((n.bit_length() - d.bit_length()) // 2)
    shift = 2 * precision - exponent
    scaled = (n << shift) // d if shift >= 0 else n // (d << -shift)
    root = math.isqrt(scaled)
    shift = exponent // 2 - precision
    unit = F(2) ** shift
    lo, hi = root * unit, (root + 1) * unit
    if not lo * lo <= x < hi * hi:
        raise Refusal("root enclosure check")
    return lo, hi


def sqrt_up(x):
    return _root_bounds(x)[1]


def sqrt_down(x):
    return _root_bounds(x)[0]


class Certificate:
    """Original-model acceptance envelope for Discopt's snapped claim.

    verify_point judges rows and the objective after integer snapping. Integer
    source coordinates therefore have zero claim radius. Continuous definitions
    keep their native row allowance. The published bound additionally pays
    raw_shift for the objective at raw pre-snap integer coordinates.
    """

    def __init__(self, d):
        from discopt.validation.feasibility import ABS_TOL, INT_TOL, BOUND_REL_TOL

        self.d, self.s, self.b = d, d.s, d.b
        self.u = F(1, 2**52) * 32
        self.t = F(float(ABS_TOL))
        self.int_tol = F(float(INT_TOL))
        self.bound_rel = F(float(BOUND_REL_TOL))
        s, b = self.s, self.b
        self.eta = [F(0)] * len(s.variables)
        self.box = []
        for i, (lo, hi) in enumerate(s.bounds):
            b.charge(64)
            if s.types[i] != "continuous":
                if lo is None or hi is None:
                    raise Refusal("integer bound envelope")
                lo, hi = F(integer(lo)), F(integer(hi))
                if any(self.t + self.bound_rel * abs(v) >= 1 for v in (lo, hi)):
                    raise Refusal("integer bound tolerance")
                self.box.append((lo, hi))
            else:
                self.box.append(None)
        definitions = set()
        for c in d.counts.values():
            if not c.selectors:
                continue
            definitions.add(c.definition)
            if s.types[c.x] != "continuous":
                continue
            row = s.rows[c.definition]
            gs = [abs(row.linear[v]) for v in c.selectors]
            # Binary bounds hold exactly after snapping. The at-most-one row
            # has unit derivatives and integer activity; its acceptance plus
            # summation error is below one before any square cap is used.
            amo_margin = self.t + self.u * (4 * len(c.selectors) + 8) * (len(c.selectors) + 1)
            if amo_margin >= 1:
                raise Refusal("at-most-one acceptance")
            vals = [row.rhs] + [row.rhs - row.linear[v] for v in c.selectors]
            enclosing = max(abs(v) for v in vals)
            gamma = self.u * (4 * len(row.linear) + 8)
            if gamma + self.t >= 1:
                raise Refusal("definition evaluation")
            xmax = (enclosing + self.t * (max(gs, default=F(0)) + 1) + gamma * (enclosing + 1)) / (
                1 - self.t - gamma
            )
            tau = self.t * max(F(1), xmax, max(gs, default=F(0)))
            error = gamma * (2 * xmax + enclosing + 1)
            radius = b.exact(tau + error)
            self.eta[c.x] = radius
            lo, hi = s.bounds[c.x]
            lower = min(vals) - radius
            upper = max(vals) + radius
            if lo is not None:
                lower = max(lower, lo - (self.t + self.bound_rel * abs(lo)))
            if hi is not None:
                upper = min(upper, hi + (self.t + self.bound_rel * abs(hi)))
            self.box[c.x] = (lower, upper)
        if any(box is None for box in self.box):
            raise Refusal("continuous ownership")
        for i, ((lo, hi), radius) in enumerate(zip(s.bounds, self.eta)):
            for side in (lo, hi):
                if side is not None and radius + self.t + self.bound_rel * abs(side) >= 1:
                    raise Refusal("rounded bound margin")
        self.margins = []
        for r, row in enumerate(s.rows):
            lo, hi, error, variation, grad = self.enclose(row.expr)
            tau = self.t * max(F(1), grad)
            tau *= 1 + self.u * (b.nodes + 1)
            margin = b.exact(tau + error + variation)
            self.margins.append(margin)
            continuous_definition = r in definitions and any(
                c.definition == r and s.types[c.x] == "continuous" for c in d.counts.values()
            )
            if not continuous_definition and margin >= 1:
                raise Refusal("row acceptance margin")
        _, _, error, variation, _ = self.enclose(s.objective)
        self.delta = b.exact(error + variation)
        self.raw_shift = b.exact(
            sum(abs(v) * self.int_tol for x, v in s.obj.items() if s.types[x] != "continuous")
        )
        self.row_error = error

    def enclose(self, e):
        b = self.b
        b.charge(128)
        op = e[0]
        if op == "v":
            lo, hi = self.box[e[1]]
            return lo, hi, F(0), self.eta[e[1]], max(abs(lo), abs(hi))
        if op == "c":
            return e[1], e[1], F(0), F(0), F(0)
        args = [self.enclose(t) for t in e[1:]]
        if op in ("+", "-", "sum", "neg"):
            signs = [-1] if op == "neg" else ([1, -1] if op == "-" else [1] * len(args))
            lo = sum(v[0] if sign > 0 else -v[1] for sign, v in zip(signs, args))
            hi = sum(v[1] if sign > 0 else -v[0] for sign, v in zip(signs, args))
            error = sum(v[2] for v in args)
            variation = sum(v[3] for v in args)
            grad = sum(v[4] for v in args)
        elif op == "*":
            a, c = args
            values = [a[x] * c[y] for x in (0, 1) for y in (0, 1)]
            lo, hi = min(values), max(values)
            am = max(abs(a[0]), abs(a[1]))
            cm = max(abs(c[0]), abs(c[1]))
            error = am * c[2] + cm * a[2] + a[2] * c[2]
            variation = am * c[3] + cm * a[3] + a[3] * c[3]
            grad = cm * a[4] + am * c[4]
        elif op == "sqrt" or (op == "**" and e[2] == ("c", F(1, 2))):
            a = args[0]
            if a[0] < 0:
                raise Refusal("accepted root domain")
            lo, hi = sqrt_down(a[0]), sqrt_up(a[1])
            if a[0] > a[2]:
                lip = 1 / (2 * sqrt_down(a[0] - a[2]))
                error = lip * a[2]
                variation = lip * a[3]
                grad = lip * a[4]
            else:
                error = sqrt_up(a[2])
                variation = sqrt_up(a[3])
                argument = e[1]
                if argument[0] == "*" and argument[1][0] == argument[2][0] == "v":
                    # Weighted derivatives of sqrt(XY) sum to sqrt(XY),
                    # including its limiting zero-coordinate cases.
                    grad = 4 * hi
                elif a[4]:
                    raise Refusal("unbounded root derivative")
                else:
                    grad = F(0)
        elif op == "**" and e[2] == ("c", F(2)):
            return self.enclose(("*", e[1], e[1]))
        elif op == "/" and e[2][0] == "c" and e[2][1]:
            return self.enclose(("*", e[1], ("c", 1 / e[2][1])))
        else:
            raise Refusal("evaluation envelope")
        # Fixed outward floating-operation allowance; exact dyadic arithmetic
        # bounds both cancellation and subnormal absolute error.
        error = b.exact(error + self.u * max(F(1), abs(lo), abs(hi)))
        return lo, hi, error, b.exact(variation), grad


def down(x):
    x = F(x)
    value = float(x)
    if not math.isfinite(value):
        raise Refusal("bound conversion")
    while F(value) > x:
        value = math.nextafter(value, -math.inf)
    return math.nextafter(value, -math.inf)


def up(x):
    x = F(x)
    value = float(x)
    if not math.isfinite(value):
        raise Refusal("objective conversion")
    while F(value) < x:
        value = math.nextafter(value, math.inf)
    return math.nextafter(value, math.inf)


@dataclass
class Attempt:
    source: Source
    decoded: Decoded
    certificate: Certificate
    bound: float
    point: list | None
    upper: float | None
    verdicts: list
    outcome: str
    exact: F | None = None
    native: float | None = None


def _verification_budget(source):
    """Reserve tape construction and value checking, without a Jacobian build.

    The admitted nonlinear components have at most two owned factors. Tape
    variable sets reuse their last-use storage, and source.nodes counts every
    expression reference before DAG sharing. Allow 1 KiB extra per expanded
    entry for native expressions, tapes, sparse supports and work vectors.
    The 4096-unit tariff also covers sparse preprocessing of the slot/item
    graph; pattern depth is bounded below. Dense derivative evaluation refuses.
    """
    size = source.b.nodes + len(source.variables) + len(source.rows) + 1
    source.b.charge(32 * size)
    return 4096 * size, 1024 * size


def _native_witness(model, point):
    """Use the native checker without entering an unbudgeted Jacobian build."""
    import numpy as np
    from discopt._affine_evaluator import AffineEvaluator
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator, make_evaluator
    from discopt.validation.feasibility import (
        ABS_TOL,
        SMALL_ROW_ABS_FLOOR,
        _sense_str,
        _row_violation,
        verify_point,
    )

    x = np.asarray([float(v) for v in point], dtype=np.float64)
    evaluator = make_evaluator(model)
    if not isinstance(evaluator, (TapeNLPEvaluator, AffineEvaluator)):
        raise Refusal("native verification backend")
    values = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)
    for start, stop, row in evaluator.constraint_row_map():
        sense = _sense_str(row)
        rhs = float(getattr(row, "rhs", 0.0) or 0.0)
        if sense is None or values.ndim != 1 or stop > len(values):
            raise Refusal("native verification row map")
        for i in range(start, stop):
            residual = float(values[i]) - rhs
            if not math.isfinite(residual) or _row_violation(residual, sense) > min(
                float(ABS_TOL) * max(1.0, abs(rhs)), float(SMALL_ROW_ABS_FLOOR)
            ):
                raise Refusal("native verification gradient budget")
    return verify_point(model, x, with_objective=True, evaluator=evaluator)


def _structural_screen(model, b):
    """Necessary syntax tests before exact capture; passing proves nothing.

    Every continuous column must be a finite-table image: its defining
    equality has exactly one nonbinary column, and binary selectors. Counting
    and variable incidence suffice to rule out missing definitions. No numeric
    expression evaluation or model mutation is needed here.
    """
    from discopt.modeling.core import (
        Variable,
        BinaryOp,
        UnaryOp,
        FunctionCall,
        SumOverExpression,
        Constraint,
    )

    # Source already refuses these without traversing any expression.
    if not any(v.var_type.value == "binary" for v in model._variables):
        return
    if any(not isinstance(row, Constraint) for row in model._constraints):
        raise Refusal("structural screen: nonalgebraic row")

    def children(e):
        if type(e) is BinaryOp:
            return (e.left, e.right)
        if type(e) is UnaryOp:
            return (e.operand,)
        if type(e) is FunctionCall:
            return e.args
        if type(e) is SumOverExpression:
            return e.terms
        return ()

    needed = {id(v) for v in model._variables if v.var_type.value == "continuous"}
    if len(needed) > sum(c.sense == "==" for c in model._constraints):
        raise Refusal("structural screen: continuous encoding")
    visits = 0
    for i, row in enumerate(model._constraints):
        if not needed:
            break
        if i % 1024 == 0:
            b.charge(128 * 1024)
        if row.sense != "==":
            continue
        stack = [row.body]
        owner = None
        binary = False
        while stack:
            if visits % 1024 == 0:
                b.charge(128 * 1024)
            visits += 1
            if visits > 200_000:
                raise Refusal("structural screen: expression budget")
            e = stack.pop()
            if type(e) is Variable:
                if e.var_type.value == "binary":
                    binary = True
                elif owner is None:
                    owner = id(e)
                elif owner != id(e):
                    break
            else:
                kids = children(e)
                if visits + len(stack) + len(kids) > 200_000:
                    raise Refusal("structural screen: expression budget")
                stack.extend(kids)
        else:
            if binary:
                needed.discard(owner)
    if needed:
        raise Refusal("structural screen: continuous encoding")

    # Check Source.capture's existing syntax limits without exact arithmetic
    # or a graph copy. Start with the objective, which Source captures last.
    roots = [model._objective.expression] if model._objective is not None else []
    roots.extend(row.body for row in model._constraints)
    visits = 0
    for root in roots:
        stack = [(root, 0)]
        while stack:
            if visits % 1024 == 0:
                b.charge(128 * 1024)
            visits += 1
            e, depth = stack.pop()
            if depth > 768 or visits > 200_000:
                raise Refusal("structural screen: expression budget")
            kids = children(e)
            if visits + len(stack) + len(kids) > 200_000:
                raise Refusal("structural screen: expression budget")
            stack.extend((child, depth + 1) for child in kids)


def attempt(model, remaining, start=None):
    b = Budget(remaining)
    if start is not None:
        b.start = start
    if len(model._variables) > 20_000 or len(model._constraints) > 20_000:
        raise Refusal("size")
    b.charge(128 * (len(model._variables) + len(model._constraints) + 1))
    _structural_screen(model, b)
    s = Source(model, b)
    d = Decoded(s)
    certificate = Certificate(d)
    # Refusals need neither native-search nor witness-verification imports.
    from discopt._rust import trim_loss_search
    from discopt.validation.feasibility import has_declared_logic
    from discopt._tape_nlp_evaluator import tape_backend_requested

    if not tape_backend_requested():
        raise Refusal("native verification backend")

    if has_declared_logic(model):
        raise Refusal("declared logic")
    storage = (
        2048 * b.nodes
        + 128 * sum(map(len, d.patterns))
        + 256 * sum(len(c.levels) for c in d.counts.values())
    )
    reserve, verification_storage = _verification_budget(s)
    storage += verification_storage
    # Python Unicode and native UTF-8 names can both be retained during arena
    # lowering. This guard covers their copies as well as the numeric tape.
    for entry in (*model._variables, *model._constraints):
        name = getattr(entry, "name", None)
        if name is not None:
            if not isinstance(name, str):
                raise Refusal("native naming metadata")
            storage += 16 * len(name)
    if storage > 512 * 1024**2:
        raise Refusal("memory")
    pair = lambda q: (str(F(q).numerator), str(F(q).denominator))
    order = d.order
    b.charge(64 * (len(d.patterns) * len(d.weights) + len(order)))
    outcome, n, den, columns, verdicts, work = trim_loss_search(
        [d.caps[j] for j in order],
        list(d.weights),
        [v for _, v in d.demand_rows],
        d.patterns,
        d.width,
        d.knife,
        pair(d.offset),
        pair(d.alpha),
        [pair(d.fees[j]) for j in order],
        float(remaining),
        time.perf_counter() - b.start,
        b.work,
        storage,
        reserve,
        min(0.5, b.share * 0.1),
    )
    b.work = work
    b.charge()
    if outcome.startswith("refused") or not n:
        raise Refusal(outcome)
    z = F(int(n), int(den))
    # The published bound also pays raw_shift: a stored point keeps its
    # unsnapped integers, and the native objective is priced there.
    paid = down(z - certificate.delta - certificate.raw_shift)
    point = None
    upper = None
    native_price = None
    if outcome == "witness":
        point = d.lift(columns)
        exact = s.check(point)
        if exact != z:
            raise Refusal("witness objective")
        b.charge(reserve)
        native = _native_witness(model, point)
        if not native.ok or native.objective is None:
            raise Refusal("native witness check")
        if abs(F(float(native.objective)) - z) > certificate.row_error:
            raise Refusal("native objective error")
        upper = up(max(z, F(float(native.objective))))
        native_price = float(native.objective)
    b.charge()
    return Attempt(s, d, certificate, paid, point, upper, verdicts, outcome, z, native_price)


def _x(model, point):
    import numpy as np

    return {v.name: np.asarray(float(x)).reshape(v.shape) for v, x in zip(model._variables, point)}


def _closed(upper, bound, gap_tolerance, abs_gap_tolerance):
    from discopt.solver import _gap_values_converged

    return upper is not None and _gap_values_converged(
        upper,
        bound,
        float(gap_tolerance),
        1e-6 if abs_gap_tolerance is None else float(abs_gap_tolerance),
    )


def _gap(upper, bound):
    return None if upper is None else max(0.0, upper - bound) / max(abs(upper), abs(bound), 1e-10)


def _floor(q):
    """The largest binary64 at most ``q``."""
    value = float(q)
    while F(value) > q:
        value = math.nextafter(value, -math.inf)
    if not math.isfinite(value):
        raise Refusal("bound conversion")
    return value


def _known_prices(model, variables):
    """Prices of the model's earlier solved point: [] if none, None if unchecked.

    Both the returned price and, when the point is present, its verified price
    on the current model are kept. A point that cannot be verified is an
    incumbent no covered route checked: None. No attempt is made to tell a
    stale result from a current one; a stale price can only cause a refusal.
    """
    from discopt.validation.feasibility import verify_point

    old = getattr(model, "_last_solve_result", None)
    if old is None:
        return []
    prices = []
    returned = getattr(old, "objective", None)
    if returned is not None and math.isfinite(float(returned)):
        prices.append(F(float(returned)))
    x = getattr(old, "x", None)
    if x is None:
        return prices
    try:
        flat = np.asarray([float(np.asarray(x[v.name])) for v in variables])
        checked = verify_point(model, flat, with_objective=True)
    except (KeyError, TypeError, ValueError):
        return None
    if not checked.ok or checked.objective is None or not math.isfinite(checked.objective):
        return None
    prices.append(F(float(checked.objective)))
    return prices


def _exact_pair(a, abs_gap_tolerance, known):
    """The exact-optimum exception's (bound, objective), or None.

    The search proves z for every exactly feasible point. The witness is
    exactly feasible with value z and passed the native check with price v.
    Publish v and the largest binary64 at most z (or v if lower) only when
    both lie within epsilon = min(absolute gap tolerance, 1e-9) of z, compared
    exactly, and every known price lies at or above z - epsilon. The entry
    gate admits no initial point or warm start.
    """
    if a.point is None or a.exact is None or a.native is None or known is None:
        return None
    z, v = a.exact, a.native
    absolute = 1e-6 if abs_gap_tolerance is None else float(abs_gap_tolerance)
    epsilon = min(F(absolute), F(1, 10**9))
    if not math.isfinite(v) or abs(F(v) - z) > epsilon:
        return None
    if any(price < z - epsilon for price in known):
        return None
    lower = min(_floor(z), v)
    if F(v) - F(lower) > epsilon:
        return None
    return lower, v


def _direct(model, a, start, pair):
    from discopt.modeling.core import SolveResult

    bound, upper = pair
    result = SolveResult(
        status="optimal",
        objective=upper,
        bound=bound,
        gap=_gap(upper, bound),
        x=_x(model, a.point),
        wall_time=time.perf_counter() - start,
        node_count=0,
        gap_certified=True,
        bound_valid=True,
        bound_source="trim_loss_cells",
        algorithm_route="trim_loss_cells",
    )
    result._model = model
    for v, value in zip(model._variables, a.point):
        v.value = float(value)
    return result


def _report_crossing(reason):
    import logging

    logging.getLogger(__name__).warning("trim-loss-cells bound withheld: %s", reason)


def _refuse_merge(result, reason):
    """Publish nothing from the certificate; report why on the result."""
    _report_crossing(reason)
    if result.solver_stats is None:
        result.solver_stats = {}
    result.solver_stats["trim_loss_cells/refused"] = reason
    return result


def merge_bound(result, a, gap_tolerance, abs_gap_tolerance, model, declared=None, known=()):
    """Keep the independent certificate without certifying an invalid tree."""
    # An objective without its complete point is not an upper certificate.
    # Our own checked witness is independent.
    upper = getattr(result, "objective", None)
    point = getattr(result, "x", None)
    if (
        upper is None
        or not math.isfinite(float(upper))
        or not isinstance(point, dict)
        or any(v.name not in point for v in a.source.variables)
    ):
        # A bound used only at return covers the point the solve returns, so
        # it needs one: with no returned point and no checked witness of our
        # own, nothing is published and the ordinary result is left as it is.
        if a.upper is None:
            return _refuse_merge(result, "no point returned")
        upper = None
        result.objective = None
    # Earlier points' prices, checked at entry, also cap an inherited bound.
    lowest = min(known) if known else None
    if upper is not None:
        # The paid bound covers the verifier route, so the incumbent is judged
        # there, here, on the declared model, with its objective. The returned
        # and the verified prices are both compared. An incumbent below the bound
        # is a failure of the certificate's allowances: refuse and report it.
        from discopt.validation.feasibility import verify_point

        flat = np.asarray([float(np.asarray(point[v.name])) for v in a.source.variables])
        evaluator, variables = declared if declared is not None else (None, None)
        checked = verify_point(
            model, flat, with_objective=True, evaluator=evaluator, variables=variables
        )
        prices = [F(float(upper))]
        if checked.ok and checked.objective is not None:
            prices.append(F(float(checked.objective)))
        lowest = min(prices) if lowest is None else min(lowest, *prices)
        if min(prices) < F(a.bound):
            return _refuse_merge(result, "incumbent below the certified bound")
        if len(prices) == 1:
            return _refuse_merge(result, "incumbent fails the original-model check")
    bound = a.bound
    old = getattr(result, "bound", None)
    if (
        getattr(result, "bound_valid", False)
        and old is not None
        and math.isfinite(float(old))
        and old > bound
        and (lowest is None or F(float(old)) <= lowest)
        and (a.upper is None or old <= a.upper)
        and (a.native is None or F(float(old)) <= F(a.native))
    ):
        bound = float(old)
        source = result.bound_source
    else:
        source = "trim_loss_cells"
    if a.upper is not None and (upper is None or a.upper < float(upper)):
        upper = a.upper
        result.objective = upper
        result.x = {
            v.name: np.asarray(float(x)).reshape(v.shape)
            for v, x in zip(a.source.variables, a.point)
        }
        if result.status == "infeasible":
            result.status = "feasible"
    limit = None if upper is None else F(float(upper))
    if limit is not None and model is not None and isinstance(result.x, dict):
        from discopt.solvers._publication import _checked_price

        limit = min(limit, _checked_price(model, result)[0])
    if limit is not None and F(bound) > limit:
        # A bound above the checked incumbent contradicts its allowances: it is
        # refused, never capped or read as a closed gap. An earlier bound the
        # incumbent does not refute stays.
        old_valid = (
            getattr(result, "bound_valid", False)
            and old is not None
            and math.isfinite(float(old))
            and F(float(old)) <= limit
        )
        if not old_valid:
            result._set_bound(None, valid=False)
        if result.root_bound is not None and F(float(result.root_bound)) > limit:
            result.root_bound = result.root_gap = None
        result.gap = _gap(upper, result.bound) if old_valid else None
        result.gap_certified = False
        if result.status == "optimal":
            result.status = "feasible"
        result.solver_stats = dict(result.solver_stats or {})
        result.solver_stats["certificate/feature_bound_crossing"] = "trim-loss-cells"
        return result
    result._set_bound(bound, valid=True, source=source)
    if source == "trim_loss_cells" and model is not None:
        from discopt.solvers._publication import record_feature_bound

        record_feature_bound("trim-loss-cells", bound, model)
    result.gap = _gap(upper, bound)
    result.gap_certified = _closed(upper, bound, gap_tolerance, abs_gap_tolerance)
    if result.gap_certified:
        result.status = "optimal"
    elif result.status == "optimal":
        result.status = "feasible" if upper is not None else "unknown"
    return result


def step(model, fn, args, kwargs):
    """Return a result or reduced arguments before the ordinary solve starts."""
    start = time.perf_counter()
    # A cancelled ordinary continuation never reaches finish(). Its proof
    # belongs to that solve's original model, not to a later invocation.
    model.__dict__.pop("_trim_loss_pending", None)
    model.__dict__.pop("_trim_loss_prework", None)
    signature = inspect.signature(fn)
    bound = signature.bind_partial(model, *args, **kwargs)
    options = dict(bound.arguments)
    options.update(options.pop("kwargs", {}))
    allowed = {
        "model",
        "self",
        "time_limit",
        "gap_tolerance",
        "abs_gap_tolerance",
        "threads",
        "deterministic",
        "max_nodes",
        "verbose",
        "solver",
    }
    # Main's outer solve wrappers can forward the whole signature explicitly.
    # Ignore unsupported options only when they retain the solver's default;
    # leave the caller's actual arguments untouched for ordinary continuation.
    for name, parameter in signature.parameters.items():
        if name in allowed or name not in options or parameter.default is inspect.Parameter.empty:
            continue
        value = options[name]
        if value is parameter.default or (
            type(value) in (str, bool, int, float)
            and type(value) is type(parameter.default)
            and value == parameter.default
        ):
            options.pop(name)
    eligible = not (set(options) - allowed) and options.get("solver") in (None, "auto")
    remaining = options.get("time_limit", 3600.0)
    gap = options.get("gap_tolerance", 1e-4)
    absolute = options.get("abs_gap_tolerance")
    if (
        not isinstance(remaining, (int, float))
        or not math.isfinite(remaining)
        or remaining <= 0
        or not isinstance(gap, (int, float))
        or not math.isfinite(gap)
        or gap < 0
    ):
        eligible = False
    if absolute is not None and (
        not isinstance(absolute, (int, float)) or not math.isfinite(absolute) or absolute <= 0
    ):
        eligible = False
    if not isinstance(options.get("threads", 1), int) or options.get("threads", 1) < 1:
        eligible = False
    if not isinstance(options.get("deterministic", False), bool):
        eligible = False
    a = None
    result = None
    acted = 0
    attempted = False
    if eligible:
        try:
            a = attempt(model, remaining, start)
        except Exception as reason:
            if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
                print("[trim-loss-cells] refusal=" + str(reason), file=sys.stderr)
    if a is not None:
        # The exact-optimum exception first; otherwise the paid bound. Both
        # are compared with the prices of any earlier point of the model.
        # An unchecked earlier point, or one priced below the paid bound,
        # refuses the whole attempt: nothing is returned or queued. The time
        # the attempt took is still charged below.
        attempted = True
        known = _known_prices(model, a.source.variables)
        if known is None:
            _report_crossing("unchecked earlier point")
            a = None
        elif any(price < F(a.bound) for price in known):
            _report_crossing("known point below the certified bound")
            a = None
    if a is not None:
        from discopt.solvers._publication import recentred

        # Inside a recentred twin's solve only the paid pair may be published.
        pair = None if recentred(model) else _exact_pair(a, absolute, known)
        if pair is None or not _closed(pair[1], pair[0], gap, absolute):
            pair = None if a.upper is None else (a.bound, a.upper)
        if pair is not None and _closed(pair[1], pair[0], gap, absolute):
            from discopt.solvers._publication import record_feature_bound

            result = _direct(model, a, start, pair)
            record_feature_bound("trim-loss-cells", result.bound, model)
            acted = 1
        else:
            # No row is added: the paid bound covers only the verifier route, so
            # it is used only at return, beside an incumbent checked there on the
            # declared model snapshotted now.
            try:
                from discopt._tape_nlp_evaluator import make_evaluator
                from discopt.validation.feasibility import declared_variables

                declared = (make_evaluator(model), declared_variables(model))
            except Exception as reason:
                declared = None
                if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
                    print("[trim-loss-cells] refusal=" + str(reason), file=sys.stderr)
            if declared is not None:
                if a.point is not None:
                    for v, value in zip(model._variables, a.point):
                        v.value = float(value)
                model._trim_loss_pending = (a, gap, absolute, declared, known)
                acted = 1
    elapsed = time.perf_counter() - start
    if result is None and attempted and fn.__name__ == "solve":
        model._trim_loss_prework = elapsed
    elif result is None and attempted:
        # bind_partial includes the model argument. It is removed again below
        # because the pre-existing caller owns that argument and call frame.
        bound.arguments["time_limit"] = max(0.0, float(remaining) - elapsed)
        args = bound.args[1:]
        kwargs = bound.kwargs
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
        print(
            f"[feature] name=trim-loss-cells applicable={int(attempted)} acted={acted} seconds={elapsed:.9f}",
            file=sys.stderr,
        )
    return result, args, kwargs


def finish(model, result):
    """Merge an independent bound after the ordinary solve has returned."""
    pending = model.__dict__.pop("_trim_loss_pending", None)
    if pending is None:
        return result
    a, gap, absolute, declared, known = pending
    return merge_bound(result, a, gap, absolute, model, declared, known)
