"""Certified rectilinear location--allocation floors and finite partitions.

The recognizer owns a complete scalar row/column bijection. All computation is
private until a complete paid certificate or an exact-witness enclosure exists.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
import inspect
import math
import os
import sys
import time

import numpy as np

FLAG = "DISCOPT_LOCATION_ALLOCATION"
AVAILABLE = os.environ.get(FLAG, "1") == "1"
_U = 2.0 ** -53
_TINY = sys.float_info.min
# The tree compares against the stored binary64 threshold, not exact 1/10000.
_TREE_ABS_TOL = Q(1e-4)


class Refuse(Exception):
    pass


def require(ok, message="structure"):
    if not ok:
        raise Refuse(message)


def down(x):
    y = float(x)
    require(math.isfinite(y), "nonfinite")
    return math.nextafter(y, -math.inf) if Q(y) > x else y


def up(x):
    y = float(x)
    require(math.isfinite(y), "nonfinite")
    return math.nextafter(y, math.inf) if Q(y) < x else y


def positive_up(x):
    require(math.isfinite(x) and (x == 0 or x >= _TINY), "range")
    return math.nextafter(x, math.inf) if x else 0.0


class Work:
    def __init__(self, seconds=5.0):
        # Check the actual thread's rounding mode without changing caller state.
        require(sys.float_info.radix == 2 and sys.float_info.mant_dig == 53
                and 1.0 + _U == 1.0 and 1.0 - _U/2 == 1.0, "arithmetic mode")
        self.deadline = time.perf_counter() + seconds
        self.units = 0
        self.cap = 100_000

    def charge(self, count=1):
        self.units += count
        require(self.units <= self.cap, "work")
        require(time.perf_counter() < self.deadline, "deadline")

    def stage(self, cap):
        self.units = 0
        self.cap = cap
        self.charge(0)


@dataclass
class Row:
    terms: dict
    rhs: Q
    eq: bool
    magnitude: float
    error: float

    def reverse(self):
        require(self.eq)
        return Row({m: -c for m, c in self.terms.items()}, -self.rhs,
                   True, self.magnitude, self.error)

    @property
    def affine(self):
        return all(len(m) == 1 for m in self.terms)

    @property
    def a(self):
        require(self.affine)
        return {m[0]: c for m, c in self.terms.items()}


@dataclass
class Data:
    variables: list
    lower: list
    upper: list
    binary: set
    rows: list
    objective: dict
    objective_error: float


def capture(model, work):
    from discopt.modeling.core import (
        Variable, Constant, BinaryOp, UnaryOp, SumOverExpression, ObjectiveSense, Constraint,
    )
    require(model._objective is not None and model._objective.sense == ObjectiveSense.MINIMIZE)
    require(not model._num_builder_constraint_rows())
    require(all(type(row) is Constraint for row in model._constraints), "non-algebraic row")
    vs = list(model._variables)
    require(0 < len(vs) <= 4096 and 0 < len(model._constraints) <= 20_000)
    lower, upper, binary = [], [], set()
    for j, v in enumerate(vs):
        require(v.shape == () and v.size == 1)
        l, u = float(v.lb), float(v.ub)
        require(math.isfinite(l) and math.isfinite(u) and l <= u)
        require(v.var_type.value in ("continuous", "binary", "integer"))
        if v.var_type.value != "continuous":
            require(l == 0 and u == 1)
            binary.add(j)
        lower.append(Q(l)); upper.append(Q(u))
    # Most unrelated models fail the scalar finite-domain screen. Do not load
    # the native validation stack for a refusal that needs none of its rules.
    from discopt.validation.feasibility import BOUND_REL_TOL, ABS_TOL
    ids = {id(v): j for j, v in enumerate(vs)}
    mags = [positive_up(max(abs(float(l)), abs(float(u))) * (1+BOUND_REL_TOL) + max(ABS_TOL, float(_TREE_ABS_TOL)))
            for l, u in zip(lower, upper)]
    memo = {}

    def visit(root):
        stack = [(root, False)]
        while stack:
            node, ready = stack.pop()
            key = id(node)
            if key in memo:
                continue
            work.charge()
            if type(node) is Variable:
                require(key in ids)
                memo[key] = ({(ids[key],): Q(1)}, mags[ids[key]], 0.0)
                continue
            if type(node) is Constant:
                require(node.value.shape == ())
                v = float(node.value)
                require(math.isfinite(v) and (v == 0 or abs(v) >= _TINY))
                memo[key] = ({(): Q(v)} if v else {}, abs(v), 0.0)
                continue
            if type(node) is BinaryOp:
                require(node.op in ("+", "-", "*"))
                children = [node.left, node.right]
            elif type(node) is UnaryOp:
                require(node.op == "neg")
                children = [node.operand]
            elif type(node) is SumOverExpression:
                children = node.terms
                require(len(children) <= 4096)
            else:
                raise Refuse("expression")
            if not ready:
                work.charge(len(children))
                stack.append((node, True))
                stack.extend((c, False) for c in children if id(c) not in memo)
                continue
            args = [memo[id(c)] for c in children]
            out = defaultdict(Q)
            if type(node) is BinaryOp and node.op == "*":
                (a, ma, ea), (b, mb, eb) = args
                work.charge(len(a)*len(b))
                for ka, va in a.items():
                    for kb, vb in b.items():
                        mon = tuple(sorted(ka+kb))
                        require(len(mon) <= 3 and len(set(mon)) == len(mon))
                        out[mon] += va*vb
                mag = positive_up(ma*mb)
                err = positive_up(ma*eb + mb*ea + ea*eb + 4*_U*(ma+ea)*(mb+eb))
            else:
                mag = err = 0.0
                for k, (poly, mm, ee) in enumerate(args):
                    sign = -1 if (type(node) is UnaryOp or
                                  type(node) is BinaryOp and node.op == "-" and k == 1) else 1
                    work.charge(len(poly))
                    for mon, val in poly.items():
                        out[mon] += sign*val
                    mag = positive_up(mag+mm)
                    err = positive_up(err+ee+4*_U*(mag+err+ee))
            poly = {mon: val for mon, val in out.items() if val}
            require(len(poly) <= 4096)
            require(all(max(v.numerator.bit_length(), v.denominator.bit_length()) <= 4096
                        for v in poly.values()), "bits")
            memo[key] = (poly, mag, err)
        return memo[id(root)]

    obj, _, objerr = visit(model._objective.expression)
    require(obj and all(len(m) == 1 and c == 1 for m, c in obj.items()))
    rows = []
    for con in model._constraints:
        require(con.rhs == 0 and con.sense in (">=", "<=", "=="))
        p, mag, err = visit(con.body)
        p = dict(p)
        if all(len(mon) <= 1 for mon in p):
            stack, seen_columns = [con.body], set()
            while stack:
                node = stack.pop(); work.charge()
                if type(node) is Variable:
                    require(id(node) not in seen_columns, "repeated affine column")
                    seen_columns.add(id(node))
                elif type(node) is BinaryOp: stack.extend((node.left, node.right))
                elif type(node) is UnaryOp: stack.append(node.operand)
                elif type(node) is SumOverExpression: stack.extend(node.terms)
        sign = -1 if con.sense == "<=" else 1
        rhs = -sign*p.pop((), Q(0))
        rows.append(Row({m: sign*c for m, c in p.items()}, rhs, con.sense == "==", mag, err))
    return Data(vs, lower, upper, binary, rows, {m[0]: c for m, c in obj.items()}, objerr)


class Structure:
    def __init__(self, data, work):
        self.data, self.work = data, work
        self.used, self.roles = set(), set()
        self.rows = list(data.rows)
        self.incidence = defaultdict(list)
        for r, row in enumerate(self.rows):
            for mon in row.terms:
                for v in mon:
                    self.incidence[v].append(r)
        self._recognize()

    def take(self, r):
        require(r not in self.used, "duplicate row")
        self.used.add(r)

    def role(self, v):
        require(v not in self.roles, "alias")
        self.roles.add(v)

    def _recognize(self):
        d, rows, work = self.data, self.rows, self.work
        self.b = []
        self.simplex = []
        for r, row in enumerate(rows):
            work.charge()
            if row.eq and row.rhs < 0:
                rows[r] = row = row.reverse()
            if row.eq and row.rhs == 1 and row.affine and set(row.a.values()) == {Q(1)}:
                self.b.append(sorted(row.a)); self.simplex.append(r); self.take(r)
        require(self.b)
        self.n, self.K = len(self.b), len(self.b[0])
        # Necessary lower estimate for any coordinate table (m >= 1).
        require(0 < self.n < 25 and self.K > 0
                and self.n*self.n*(1 << self.n) < 50_000_000, "floor work")
        require(all(len(cs) == self.K for cs in self.b))
        ball = {v for cs in self.b for v in cs}
        require(len(ball) == self.n*self.K)
        require(all(d.lower[v] == 0 and d.upper[v] == 1 for v in ball))
        require(not (ball & d.binary) or ball <= d.binary)
        self.single = ball <= d.binary
        for v in ball: self.role(v)
        caps = [r for r, row in enumerate(rows) if r not in self.used and row.affine and
                not row.eq and set(row.a) <= ball and row.a and all(c < 0 for c in row.a.values())]
        require(len(caps) == self.K)
        self.capacity_rows = caps
        self.Q = -rows[caps[0]].rhs
        require(self.Q >= 0 and all(-rows[r].rhs == self.Q for r in caps))
        self.q, self.cols = [None]*self.n, {}
        for k, r in enumerate(caps):
            a = rows[r].a; self.take(r)
            require(len(a) == self.n)
            for c, cs in enumerate(self.b):
                matches = set(cs)&set(a); require(len(matches) == 1)
                b = matches.pop(); self.cols[b] = c, k
                q = -a[b]; require(q > 0 and (self.q[c] is None or self.q[c] == q))
                self.q[c] = q
        self.costs = {}
        carriers = set()
        for r, row in enumerate(rows):
            if row.affine: continue
            if row.eq and sum(c == -1 for m, c in row.terms.items() if len(m) == 1) == 1:
                row = row.reverse()
            linear = {m[0]: c for m, c in row.terms.items() if len(m) == 1}
            require(row.rhs == 0 and len(linear) == 1)
            o, coef = next(iter(linear.items())); require(coef == 1)
            rows[r] = row; self.take(r); carriers.add(o)
            for mon, value in row.terms.items():
                if len(mon) == 1: continue
                bs = ball&set(mon); require(len(bs) == 1 and value < 0)
                b = bs.pop(); require(b not in self.costs)
                self.costs[b] = (r, o, [x for x in mon if x != b], -value)
        require(set(self.costs) == ball)
        for cs in self.b:
            require(len({self.costs[b][0] for b in cs}) == (self.K if self.single else 1), "cost encoding")
        for cs in self.b:
            os = [self.costs[b][1] for b in cs]
            require(len(set(os)) == (self.K if self.single else 1))
        require(len(carriers) == self.n*(self.K if self.single else 1))
        self.links = {}
        for r, row in enumerate(rows):
            if r in self.used or not row.affine or row.eq or row.rhs != 0: continue
            a = row.a
            if len(a) != 2: continue
            pos = [v for v, c in a.items() if c == 1 and v in d.objective]
            neg = [v for v, c in a.items() if c == -1 and v in carriers]
            if len(pos) == len(neg) == 1:
                require(neg[0] not in self.links)
                self.links[neg[0]] = (pos[0], r); self.take(r)
        require(set(self.links) == carriers)
        require(len(d.objective) == self.n)
        for cs in self.b:
            require(len({self.links[self.costs[b][1]][0] for b in cs}) == 1)
        require({v for v, r in self.links.values()} == set(d.objective))
        self.distance, self.absolute = {}, {}
        self.ysets = defaultdict(set)
        axes = defaultdict(set)
        self.points = defaultdict(dict)
        self.gamma, self.weight = [None]*self.n, [None]*self.n
        for b, (cost, o, rest, gamma) in self.costs.items():
            c, k = self.cols[b]
            candidates = []
            for x in rest:
                for r in set(self.incidence[x]):
                    row = rows[r]
                    if r in self.used or not row.eq or row.rhs != 0 or not row.affine: continue
                    a = row.a
                    if a[x] == -1: row = row.reverse(); a = row.a
                    if a[x] == 1 and len(a) >= 2 and all(co == -1 for v, co in a.items() if v != x):
                        candidates.append((x, r, row))
            require(len(candidates) == 1)
            delta, dr, row = candidates[0]; rows[dr] = row; self.take(dr)
            self.distance[c, k] = (delta, dr)
            self.role(delta)
            w = next((x for x in rest if x != delta), None)
            require(len(rest) in (1, 2))
            if self.gamma[c] is not None:
                require((gamma, w) == (self.gamma[c], self.weight[c]))
            self.gamma[c], self.weight[c] = gamma, w
            for t in row.a:
                if t == delta: continue
                self.role(t)
                ars = []
                for r in set(self.incidence[t]):
                    rr = rows[r]
                    if r in self.used or rr.eq or rr.rhs is None or not rr.affine: continue
                    aa = rr.a
                    if len(aa) == 2 and aa.get(t) == 1:
                        y = next(v for v in aa if v != t)
                        if abs(aa[y]) == 1: ars.append((r, y, aa[y], rr.rhs/aa[y]))
                require(len(ars) in (1, 2))
                _, y, sign, point = ars[0]
                require(all((yy, pp) == (y, point) for _, yy, _, pp in ars))
                require(d.lower[y] <= point <= d.upper[y])
                if len(ars) == 1:
                    require((sign == -1 and point == d.lower[y]) or
                            (sign == 1 and point == d.upper[y]), "face")
                else: require({ss for _, _, ss, _ in ars} == {-1, 1})
                require(y not in self.points[c], "duplicate coordinate role")
                self.absolute[c, k, t] = ars
                self.ysets[k].add(y)
                axes[c, k].add(y)
                self.points[c][y] = point
                for r, *_ in ars: self.take(r)
        self.m = len(self.ysets[0]); require(self.m > 0)
        require(all(axes[c, k] == self.ysets[k]
                    for c in range(self.n) for k in range(self.K)), "coordinate incidence")
        self.y = {}
        for k in range(self.K):
            require(len(self.ysets[k]) == self.m)
            self.y[k] = sorted(self.ysets[k], key=lambda v: (
                d.lower[v], d.upper[v], tuple(self.points[c][v] for c in range(self.n))))
            for v in self.y[k]: self.role(v)
        self.a = [[self.points[c][v] for v in self.y[0]] for c in range(self.n)]
        require(all((d.lower[self.y[k][j]], d.upper[self.y[k][j]]) ==
                    (d.lower[self.y[0][j]], d.upper[self.y[0][j]]) and
                    all(self.points[c][self.y[k][j]] == self.a[c][j] for c in range(self.n))
                    for k in range(self.K) for j in range(self.m)))
        self.wrows, self.base, self.z = {}, [], set()
        for c, w in enumerate(self.weight):
            if w is None: self.base.append(Q(1)); continue
            if w in self.wrows:
                raise Refuse("shared weight")
            self.role(w)
            rr = []
            for r in set(self.incidence[w]):
                if r in self.used: continue
                row = rows[r]; require(row.affine)
                if row.eq and row.a[w] == -1: row = row.reverse(); rows[r] = row
                aa = row.a; require(aa[w] == 1)
                other = {v: -co for v, co in aa.items() if v != w}
                require(all(co >= 0 and v in d.binary for v, co in other.items()))
                if row.eq:
                    require(not rr and row.rhs >= 0)
                else: require(row.rhs == 0)
                rr.append(r); self.z.update(other); self.take(r)
            require(rr and (all(not rows[r].eq for r in rr) or len(rr) == 1))
            base = rows[rr[0]].rhs if rows[rr[0]].eq else d.lower[w]
            require(base >= 0 and d.lower[w] <= base)
            self.base.append(base); self.wrows[w] = rr
        self.cover, self.implications, chain = [], [], []
        self.cover_rows, self.implication_rows = [], []
        ys = {v for vs in self.y.values() for v in vs}
        for r, row in enumerate(rows):
            if r in self.used: continue
            require(row.affine and not row.eq)
            aa = row.a
            if set(aa) <= ys:
                require(row.rhs == 0 and len(aa) == 2 and set(aa.values()) == {-1, 1})
                chain.append((next(v for v in aa if aa[v] == 1), next(v for v in aa if aa[v] == -1)))
            else:
                require(set(aa) <= d.binary)
                self.z.update(aa)
                if row.rhs == 1 and set(aa.values()) == {1}:
                    self.cover.append(set(aa))
                    self.cover_rows.append(r)
                else:
                    require(row.rhs == 0 and len(aa) == 2 and set(aa.values()) == {-1, 1})
                    self.implications.append((next(v for v in aa if aa[v] == -1), next(v for v in aa if aa[v] == 1)))
                    self.implication_rows.append(r)
            self.take(r)
        require(not (self.z & ball))
        for z in self.z: self.role(z)
        require((ball if self.single else set()) | self.z == d.binary)
        self.chain = list(range(self.K))
        if chain:
            require(len(chain) == self.K-1)
            lookup = {v: (k, j) for k in range(self.K) for j, v in enumerate(self.y[k])}
            require(len({lookup[a][1] for a, b in chain} | {lookup[b][1] for a, b in chain}) == 1)
            edges = {lookup[a][0]: lookup[b][0] for a, b in chain}
            require(len(edges) == len(chain) and len(set(edges.values())) == len(chain))
            heads = set(range(self.K))-set(edges.values()); require(len(heads) == 1)
            self.chain = [heads.pop()]
            while self.chain[-1] in edges:
                self.chain.append(edges[self.chain[-1]]); require(len(self.chain) <= self.K)
            require(len(self.chain) == self.K)
        for v in carriers | set(d.objective): self.role(v)
        require(self.roles == set(range(len(d.variables))) and len(self.used) == len(rows))
        for (c, k), (delta, dr) in self.distance.items():
            aux = [delta] + [t for cc, kk, t in self.absolute if (cc, kk) == (c, k)]
            for v in aux: require(d.lower[v] == 0)
            o = self.costs[next(b for b in self.b[c] if self.cols[b][1] == k)][1]
            require(d.lower[o] == 0)
            if k:
                other_delta = self.distance[c, 0][0]
                require(d.upper[delta] == d.upper[other_delta])
                for cc, kk, t in self.absolute:
                    if (cc, kk) != (c, k):
                        continue
                    axis = self.y[k].index(self.absolute[cc, kk, t][0][1])
                    matching = [tt for (ccc, kkk, tt), ars in self.absolute.items()
                                if (ccc, kkk) == (c, 0) and ars[0][1] == self.y[0][axis]]
                    require(len(matching) == 1 and d.upper[t] == d.upper[matching[0]])
                if self.single:
                    other_b = next(b for b in self.b[c] if self.cols[b][1] == 0)
                    require(d.upper[o] == d.upper[self.costs[other_b][1]])
        require(all(d.lower[v] == 0 for v in d.objective))

    def weights(self, pattern, bits):
        out = []
        for c, w in enumerate(self.weight):
            value = self.base[c]
            if w is not None:
                rr = self.wrows[w]
                if self.rows[rr[0]].eq:
                    row = self.rows[rr[0]]
                    value = row.rhs + sum((-co for z, co in row.a.items()
                                           if z != w and pattern & bits[z]), Q(0))
                else:
                    value = max([value] + [-co for r in rr for z, co in self.rows[r].a.items()
                                           if z != w and pattern & bits[z]])
            out.append(self.gamma[c]*value)
        return out

    def patterns(self):
        bits = {v: 1 << j for j, v in enumerate(sorted(self.z))}
        closure = dict(bits)
        changed = True
        while changed:
            changed = False
            for a, b in self.implications:
                self.work.charge()
                new = closure[a] | closure[b]
                if new != closure[a]: closure[a] = new; changed = True
        cover = sorted(set(sum(bits[v] for v in r) for r in self.cover), key=int.bit_count)
        satisfied = {v: sum(1 << j for j, row in enumerate(cover) if closure[v] & row) for v in bits}
        full = (1 << len(cover))-1
        seen, leaves = set(), []
        def walk(p, sat):
            self.work.charge(1+len(leaves))
            if p in seen or any(x & p == x for x in leaves): return
            seen.add(p); require(len(seen) <= 100_000)
            if sat == full:
                leaves[:] = [x for x in leaves if x & p != p]
                leaves.append(p); return
            row = next(row for j, row in enumerate(cover) if not sat >> j & 1)
            for v in bits:
                if bits[v] & row: walk(p | closure[v], sat | satisfied[v])
        walk(0, 0)
        require(leaves)
        return sorted(leaves), bits

    def allowance(self):
        """Cover original verification, the unsnapped tree and linear checks."""
        from discopt.validation import feasibility as native
        tau, rel = Q(native.ABS_TOL), Q(native.BOUND_REL_TOL)
        d, rows = self.data, self.rows
        bt = lambda x: max(tau + rel*abs(x), _TREE_ABS_TOL)
        lower = [l-bt(l) for l in d.lower]
        upper = [u+bt(u) for u in d.upper]
        eta = []
        eps = Q(native.INT_TOL)
        magnitudes = [max(abs(l), abs(u)) for l, u in zip(lower, upper)]
        for row in rows:
            # For a degree<=3 program, |J_j*x_j| <= 3 times the
            # unreduced absolute-expression majorant. Factor four includes
            # the bounded native AD rounding (capture has <=100k visits).
            error = Q(row.error) + Q(1, 10**300)
            scale = max(Q(1), abs(row.rhs), 4*Q(row.magnitude))
            # verify_point evaluates a snapped copy but may retain unsnapped
            # values. Bound its displacement by the derivative of each stored
            # monomial over the expanded box. The tree checks the unsnapped
            # point with an absolute 1e-4 row threshold. The linear-matrix
            # threshold is dominated by the verifier term-scale envelope.
            shift = Q(0)
            for mon, coefficient in row.terms.items():
                self.work.charge(1+len(mon))
                for j, v in enumerate(mon):
                    if v in d.binary:
                        shift += abs(coefficient)*eps*math.prod(
                            magnitudes[w] for k, w in enumerate(mon) if k != j)
            eta.append(max(tau*scale + shift, _TREE_ABS_TOL) + error)
        require(all(eta[r] < 1 for r in self.simplex))
        require(all(eta[r]+len(rows[r].terms)*eps < 1 for r in self.cover_rows), "scenario band")
        require(all(eta[r]+2*eps < 1 for r in self.implication_rows), "scenario band")
        total = sum(self.q)
        qb = max(self.Q+eta[r]+eps*total for r in self.capacity_rows)
        max_simplex = max(eta[r] for r in self.simplex)
        qs = max((self.Q+eta[r]+bt(Q(0))*total)/(1-max_simplex)
                 for r in self.capacity_rows)
        loss = Q(0)
        for c, cs in enumerate(self.b):
            w, gamma = self.weight[c], self.gamma[c]
            if w is None:
                W = Omega = gamma; e = Q(0)
            else:
                rr = self.wrows[w]
                if rows[rr[0]].eq:
                    W = gamma*(self.base[c]+sum(-co for z, co in rows[rr[0]].a.items() if z != w))
                    e = gamma*eta[rr[0]]
                else:
                    W = gamma*max([self.base[c]] + [-co for r in rr for z, co in rows[r].a.items() if z != w])
                    e = gamma*max([bt(d.lower[w])] + [eta[r] for r in rr])
                Omega = gamma*upper[w]
                require(gamma*self.base[c]-e >= 0, "weight floor")
            diameter = sum(max(abs(a-d.lower[y]), abs(a-d.upper[y]))
                           for a, y in zip(self.a[c], self.y[0]))
            columns = []
            for b in cs:
                k = self.cols[b][1]
                delta, dr = self.distance[c, k]
                sigma = eta[dr] + sum(max([bt(Q(0))] + [eta[r] for r, *_ in ars])
                                     for (cc, kk, t), ars in self.absolute.items() if (cc, kk) == (c, k))
                cr, o, *_ = self.costs[b]
                lr = self.links[o][1]
                if self.single:
                    value = diameter*(eps*W+e)+Omega*(1+eps)*sigma+eta[cr]+eta[lr]
                else:
                    es, beta = eta[self.simplex[c]], bt(Q(0))
                    B = 1+es+self.K*beta
                    A = max(abs(lower[self.distance[c, kk][0]]) for kk in range(self.K))
                    A = max(A, max(abs(upper[self.distance[c, kk][0]]) for kk in range(self.K)))
                    value = diameter*(es*W+e)+Omega*(B*sigma+self.K*beta*A)+eta[cr]+eta[lr]
                columns.append(value)
            loss += max(columns)
        return qb if self.single else qs, loss+Q(d.objective_error)

    def witness(self, pattern, blocks, bits):
        """Construct binary64 values, then check those exact values, not rationals later rounded."""
        d = self.data
        weights = self.weights(pattern, bits)
        locations = []
        for block in blocks:
            members = [c for c in range(self.n) if block >> c & 1]
            loc = []
            for j in range(self.m):
                ordered = sorted(members, key=lambda c: self.a[c][j])
                total = sum(weights[c] for c in ordered)
                acc = Q(0)
                for c in ordered:
                    acc += weights[c]
                    if 2*acc >= total:
                        loc.append(self.a[c][j]); break
            locations.append((loc, block))
        if len(self.chain) > 1:
            # Any chain coordinate has a different position variable per facility.
            axis = 0
            for r in self.used:
                row = self.rows[r]
                if row.affine and not row.eq and row.rhs == 0 and len(row.a) == 2:
                    keys = set(row.a)
                    for j in range(self.m):
                        if keys <= {self.y[k][j] for k in range(self.K)}: axis = j
            locations.sort(key=lambda pair: pair[0][axis], reverse=True)
        locations += [(locations[-1][0], 0)]*(self.K-len(locations))
        x = [Q(0)]*len(d.variables)
        for z in self.z: x[z] = Q(bool(pattern & bits[z]))
        for c, w in enumerate(self.weight):
            if w is not None: x[w] = Q(float(weights[c]/self.gamma[c]))
        for position, k in enumerate(self.chain):
            loc, block = locations[position]
            for j, y in enumerate(self.y[k]): x[y] = Q(float(loc[j]))
            for b, (cc, kk) in self.cols.items():
                if kk == k: x[b] = Q(bool(block >> cc & 1))
        for (c, k, t), ars in self.absolute.items():
            _, y, _, a = ars[0]
            x[t] = Q(float(abs(x[y]-a)))
        for (c, k), (delta, dr) in self.distance.items():
            x[delta] = Q(float(sum(x[t] for cc, kk, t in self.absolute if (cc, kk) == (c, k))))
        for b, (cr, o, *_rest) in self.costs.items():
            row = self.rows[cr]
            value = row.rhs - sum(co*math.prod(x[v] for v in mon)
                                 for mon, co in row.terms.items() if mon != (o,))
            x[o] = Q(up(value))
        for o, (v, lr) in self.links.items(): x[v] = max(x[v], x[o])
        # Every coordinate now equals a submitted binary64 value.
        require(all(Q(float(v)) == v for v in x), "witness representation")
        for v, l, u in zip(x, d.lower, d.upper): require(l <= v <= u, "witness bound")
        for row in d.rows:
            self.work.charge(len(row.terms))
            value = sum(co*math.prod(x[v] for v in mon) for mon, co in row.terms.items())
            require(value == row.rhs if row.eq else value >= row.rhs, "witness row")
        return np.asarray(list(map(float, x))), sum(x[v] for v in d.objective)


def _normal_array(a):
    require(np.all(np.isfinite(a)) and np.all((a == 0) | (np.abs(a) >= _TINY)), "floating range")
    return a


def _lower_array(a):
    _normal_array(a)
    return np.maximum(0, np.nextafter(a, -np.inf))


def _costs(structure, member, weights):
    n, m = structure.n, structure.m
    structure.work.charge(m*n*n*(len(member)+1)+m*n*len(member)+2*m*len(member)+n)
    ww = np.array([down(x) for x in weights])
    value = np.zeros(len(member))
    for dist in structure.distances:
        terms = _normal_array(ww[None, :]*dist)
        sums = _normal_array(np.einsum("sc,jc->sj", member, terms, optimize=False))
        value += np.min(sums, axis=1)
    return _normal_array(value)


def _certified(value, n, m, k):
    require(math.isfinite(value) and value >= 0)
    r = 2*n+m+k+6
    require(r*_U <= 0.25)
    factor = down(Q(1)-2*r*Q(_U))
    return max(0.0, down(Q(factor)*Q(value)))


def _subsets(n):
    arrays = []
    for mask in range(1 << n):
        a, rest = [0], mask
        while rest:
            bit = rest & -rest
            a += [s | bit for s in a]
            rest ^= bit
        arrays.append(np.asarray(a, dtype=np.int32))
    return arrays


def floor(structure, capacity):
    s, work = structure, structure.work
    n, k, m = s.n, s.K, s.m
    require(n < 31 and k >= 1)
    N = 1 << n
    C = (k-2)*(3**n-1)//2+2**(n-1) if k >= 2 else 0
    estimate = (2*n+m*n*n+m*n+2*m+4)*N+m*n*n+2*C
    require(estimate+work.units < 50_000_000, "floor work")
    require(N*(16*n+64) < 48*1024*1024, "storage")
    # Reconstructed coordinates are rational sums of stored constants.
    # Difference them exactly before rounding; reuse this geometry for every
    # scenario rather than repeating rational preprocessing in the cost kernel.
    work.charge(m*n*n)
    s.distances = _normal_array(np.array([
        [[down(abs(a[j]-b[j])) for b in s.a] for a in s.a] for j in range(m)
    ]))
    masks = np.arange(N, dtype=np.int32)
    member = ((masks[:, None] >> np.arange(n)) & 1).astype(np.float64)
    work.charge(N*n)
    loads = np.zeros(N)
    for c, q in enumerate(s.q):
        # Lower load enclosures admit uncertain subsets instead of excluding them.
        loads = _lower_array(loads + member[:, c]*down(q))
    work.charge(N*n)
    allowed = loads <= up(capacity)
    bits = {v: 1 << j for j, v in enumerate(sorted(s.z))}
    costs = _costs(s, member, s.weights(0, bits))
    if s.single: costs[~allowed] = np.inf
    prev = costs.copy()
    split = n//2
    lo, hi = _subsets(split), _subsets(n-split)
    for layer in range(2, k+1):
        cur = np.full(N, np.inf); cur[0] = 0.0
        targets = range(1, N) if layer < k else (N-1,)
        for T in targets:
            anchor = T & -T; rest = T ^ anchor
            subs = (lo[rest & ((1 << split)-1)][:, None] |
                    (hi[rest >> split][None, :] << split)).ravel() | anchor
            work.charge(2*len(subs))
            cur[T] = np.min(costs[subs]+prev[T ^ subs])
        prev = cur
    require(math.isfinite(prev[N-1]), "no partitions")
    return _certified(float(prev[N-1]), n, m, k), member, loads, allowed


def partition_search(s, member, loads, allowed, capacity):
    work = s.work
    parts = []
    # Peak during packing includes list slots, tuple headers, integer objects
    # and the new int32 array. Later packed/index/gather arrays fit this bound.
    part_bytes = (sys.getsizeof((0,)*s.K)
                  + s.K*(sys.getsizeof((1 << s.n)-1)+4)+32)
    def walk(rem, blocks):
        work.charge()
        require((len(parts)+1)*part_bytes < 16*1024*1024, "partition storage")
        if rem == 0:
            parts.append(blocks+(0,)*(s.K-len(blocks))); return
        left = s.K-len(blocks)
        if left == 1:
            if allowed[rem]: parts.append(blocks+(rem,))
            return
        anchor = rem & -rem; sub = rem
        while sub:
            work.charge()
            if sub & anchor and allowed[sub] and loads[rem ^ sub] <= up((left-1)*capacity):
                walk(rem ^ sub, blocks+(sub,))
            sub = (sub-1) & rem
    walk((1 << s.n)-1, ())
    require(parts, "empty partitions")
    parts = np.asarray(parts, dtype=np.int32)
    blocks = np.unique(parts)
    block_member = member[blocks]
    reverse = np.zeros(1 << s.n, dtype=np.int32)
    reverse[blocks] = np.arange(len(blocks))
    index = reverse[parts]
    work.charge(len(blocks)*s.n+parts.size)
    patterns, bits = s.patterns()
    best, winner = math.inf, None
    for pattern in patterns:
        values = _costs(s, block_member, s.weights(pattern, bits))
        work.charge(len(parts)*(2*s.K+1))
        values = np.sum(values[index], axis=1)
        j = int(np.argmin(values))
        if values[j] < best:
            best = float(values[j])
            winner = (pattern, [int(x) for x in parts[j] if x], bits)
    return _certified(best, s.n, s.m, s.K), winner


def precision_certificate(lower, exact_value, native_value, incumbent, absolute, relative):
    """Check the refined protocol in the caller's unchanged objective units."""
    from discopt.solver import _gap_values_converged
    epsilon = min(Q(absolute), Q(1, 10**9))
    require(epsilon > 0)
    bound = min(lower, float(native_value))
    m = Q(bound)
    if incumbent is not None and math.isfinite(float(incumbent)):
        require(Q(float(incumbent)) >= m-epsilon, "incumbent below certificate")
    require(max(exact_value, Q(float(native_value)))-m <= epsilon, "objective enclosure")
    require(_gap_values_converged(float(native_value), bound, relative, absolute), "native comparison")
    return bound


class _Call:
    def __init__(self, model, args, kwargs, signature):
        from discopt.modeling.core import _SOLVE_DEPTH
        self.args, self.kwargs = (model,)+args, kwargs
        self.started = time.perf_counter()
        self.gate_started = self.started
        self.nested = _SOLVE_DEPTH.get() > 0
        self.depth = _SOLVE_DEPTH.set(_SOLVE_DEPTH.get()+1)
        self.model, self.signature = model, signature
        self.call = None
        self.result = None
        self.bound = None
        self.winner = None
        self.applicable = False
        self.acted = False
        self.elapsed = 0.0
        self.gate_seconds = 0.0
        self.reason = "screen"
        self.exact = False
        self.starts = []

    def exit(self):
        from discopt.modeling.core import _SOLVE_DEPTH
        _SOLVE_DEPTH.reset(self.depth)
        del self.depth  # The consumed ContextVar token is never retained.

    def finish(self):
        from discopt.modeling.core import _PREWORK
        result = self.result
        if self.bound is not None and not self.exact:
            # The paid route solves the caller's model unchanged. If its result
            # contradicts our certificate checks, return that ordinary result
            # unchanged and withdraw only this feature's bound.
            try:
                require(result.x is not None and result.objective is not None,
                        "post-solve-no-point")
                from discopt.validation.feasibility import verify_point
                from discopt.solvers._publication import starts_beat
                point = np.array([float(np.asarray(result.x[v.name])) for v in self.model._variables])
                verdict = verify_point(self.model, point, with_objective=True)
                require(verdict.ok and verdict.objective is not None, "post-solve-source-check")
                # A bound used only at return still refuses every crossing,
                # against both the published value and native source pricing.
                require(math.isfinite(float(result.objective)) and math.isfinite(float(verdict.objective))
                        and Q(float(result.objective)) >= Q(self.bound)
                        and Q(float(verdict.objective)) >= Q(self.bound),
                        "post-solve-incumbent-below-floor")
                require(not starts_beat(self.model, self.starts, self.bound),
                        "post-solve-known-point-below-floor")
            except Refuse as exc:
                self.bound = None
                self.reason = str(exc)
            except Exception:
                self.bound = None
                self.reason = "post-solve-internal-error"
        if self.bound is not None:
            if (not result.bound_valid or result.bound is None
                    or not math.isfinite(float(result.bound)) or result.bound < self.bound):
                result.bound = self.bound
                result.bound_valid = True
                result.bound_source = "root_relaxation"
            from discopt.solvers._gap import reported_gap
            if result.objective is not None:
                result.gap = reported_gap(float(result.objective), float(result.bound))
            if result.root_bound is None or result.root_bound < self.bound:
                result.root_bound = self.bound
            result.wall_time += self.elapsed
            result.python_time += self.elapsed
            _PREWORK.seconds += self.elapsed
            if result.solver_stats is None: result.solver_stats = {}
            result.solver_stats["location-allocation/lower"] = self.bound
            self.acted = True
            result._model = self.model
            from discopt._evaluator_cache import solution_state_fingerprint
            result._problem_fingerprint = solution_state_fingerprint(self.model)
            self.model._last_solve_result = result
        if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
            print(f"[feature] name=location-allocation applicable={int(self.applicable)} "
                  f"acted={int(self.acted)} seconds={self.gate_seconds:.9f}", file=sys.stderr)
            print(f"[location-allocation] stop={self.reason}", file=sys.stderr)
        return result


def _set_argument(state, name, value):
    """Change one option in its original positional/keyword form."""
    position = list(state.signature.parameters).index(name)
    if position < len(state.args):
        args = list(state.args)
        args[position] = value
        state.args = tuple(args)
    else:
        state.kwargs = {**state.kwargs, name:value}


def _prepare(state):
    from discopt.modeling.core import SolveResult, _PREWORK
    call = state.signature.bind(*state.args, **state.kwargs)
    call.apply_defaults()
    a = call.arguments
    # Caller-owned routes, seeds and callbacks are not intercepted. In particular
    # an initial_solution must never be clamped/rounded before our exact check.
    if a.get("kwargs") or any(a.get(k) is not None for k in (
        "initial_solution", "warm_start", "lazy_constraints", "incumbent_callback",
        "node_callback", "cut_callback", "solver", "debug", "tuning", "nlp_bb")):
        return
    if (any(a.get(k, False) for k in ("stream", "llm", "sensitivity", "gauss_newton"))
            or a.get("threads", 1) != 1 or a.get("partitions", 0) != 0
            or not a.get("verify_incumbent", True)):
        return
    from discopt.solver_tuning import current
    if a.get("deterministic", False) or current().deterministic:
        return
    try:
        limit, relative = float(a["time_limit"]), float(a["gap_tolerance"])
    except (TypeError, ValueError):
        return
    require(math.isfinite(limit) and limit > 0 and math.isfinite(relative) and relative >= 0, "budget")
    model = state.model
    # A cheap bounded domain screen precedes polynomial capture.
    require(0 < len(model._variables) <= 4096 and 0 < len(model._constraints) <= 20_000)
    total_budget = min(5.0, limit/10)
    # The ordinary solve also imports this verifier (and scipy.optimize via
    # validation's package initializer). Count only work after that shared
    # import in the activity marker; deadlines and route budgets still include
    # all time since solve entry, including the import.
    from discopt.validation.feasibility import verify_point
    state.gate_started = time.perf_counter()
    work = Work(0.9*total_budget)
    work.deadline = state.started + 0.9*total_budget
    work.charge(0)
    data = capture(model, work)
    s = Structure(data, work)
    from discopt.solver import _resolve_abs_gap_tolerance
    absolute = _resolve_abs_gap_tolerance(a.get("abs_gap_tolerance"))
    from discopt.solvers import _publication
    state.starts = _publication.start_points(model=model)
    state.applicable = True
    work.stage(50_000_000)
    capacity, error = s.allowance()
    raw, member, loads, allowed = floor(s, capacity)
    paid = down(Q(raw)-error)
    state.reason = "floor"
    candidate = None
    certificate = None
    if s.single:
        work.stage(500_000_000)
        try:
            bound, winner = partition_search(s, member, loads, allowed, capacity)
            paid = max(paid, down(Q(bound)-error))
            state.reason = "partitions"
            point, exact_value = s.witness(*winner)
            # This exact submitted-value check is before Model.solve's
            # validate_initial_solution path and all clamping/snapping there.
            verdict = verify_point(model, point, with_objective=True)
            require(verdict.ok and verdict.objective is not None, "native witness")
            # Feasibility is independent of objective precision: this exact,
            # natively checked point remains a valid primal heuristic if the
            # enclosure/guard fails. It fixes no variables and supplies no
            # unpaid bound; the unchanged source solve checks it normally.
            candidate = point
            prior = getattr(model, "_last_solve_result", None)
            incumbent = getattr(prior, "objective", None)
            transported = precision_certificate(bound, exact_value, verdict.objective,
                                                 incumbent, absolute, relative)
            published = _publication.exact_optimum(
                model, point, transported, stored=(exact_value, exact_value),
                gap_tolerance=relative, abs_gap_tolerance=absolute, starts=state.starts,
            )
            require(published is not None, "exact publication or known-point guard")
            work.charge()
            certificate = (published[1], point, published[0])
        except Refuse as exc:
            state.reason = str(exc)
    prior = getattr(model, "_last_solve_result", None)
    if getattr(prior, "objective", None) is not None:
        require(Q(float(prior.objective)) >= Q(paid), "incumbent below paid floor")
    require(not _publication.starts_beat(model, state.starts, paid), "known point below paid floor")
    if certificate is not None:
        bound, point, objective = certificate
        from discopt.solvers._gap import reported_gap
        state.result = SolveResult(
            status="optimal", termination="optimal",
            algorithm_route="location-allocation: optimal within objective-comparison precision",
            objective=objective, bound=bound, root_bound=bound, bound_valid=True,
            bound_source="root_relaxation", gap_certified=True,
            gap=reported_gap(objective, bound),
            x={v.name: np.asarray(point[j]) for j, v in enumerate(data.variables)},
            solver_stats={"location-allocation/precision": min(absolute, 1e-9)},
        )
        state.bound = bound
        state.exact = True
        state.reason = "optimal within objective-comparison precision"
    else:
        # A paid floor is reported after the ordinary solve. Adding a row
        # perturbs primal search without a measured dual benefit in this host.
        if candidate is not None:
            _set_argument(state, "initial_solution",
                          {v: float(candidate[j]) for j, v in enumerate(data.variables)})
        require(time.perf_counter()-state.started <= total_budget, "publication deadline")
        state.bound = paid
    state.model_data = data
    state.elapsed = time.perf_counter()-state.started
    _set_argument(state, "time_limit", max(0.0, limit-state.elapsed))
    _PREWORK.seconds = 0.0



def step(model, fn, args, kwargs):
    """Prepare in the existing owner frame; leave no extra live solve frame."""
    from discopt.modeling.core import _PREWORK, _SOLVE_DEPTH
    if (not AVAILABLE or os.environ.get(FLAG, "1") != "1"
            or fn.__name__ != "solve" or _SOLVE_DEPTH.get() > 1):
        return None, args, kwargs
    state = _Call(model, args, kwargs, inspect.signature(fn))
    prework = getattr(_PREWORK, 'seconds', 0.0)
    try:
        try:
            _prepare(state)
        except Exception as exc:
            state.reason = (str(exc) or type(exc).__name__) if isinstance(
                exc, (Refuse, MemoryError, RecursionError)) else 'internal-error'
            state.result = None
            state.bound = None
            state.elapsed = 0.0
            state.exact = False
            state.args, state.kwargs = (model,)+args, kwargs
            _PREWORK.seconds = prework
        state.gate_seconds = time.perf_counter()-state.gate_started
    finally:
        state.exit()
    model._location_allocation_pending_cache = state
    return state.result, state.args[1:], state.kwargs


def finish(model, result):
    """Publish after the owner restored the caller's model."""
    state = vars(model).pop('_location_allocation_pending_cache', None)
    if state is None:
        return result
    state.result = result
    return state.finish()


def abort(model):
    """Discard private state when an exception escapes this solve invocation."""
    state = vars(model).pop('_location_allocation_pending_cache', None)
    if state is not None:
        state.bound = None
        state.reason = "ordinary solve raised"
        state.result = None
        state.finish()
