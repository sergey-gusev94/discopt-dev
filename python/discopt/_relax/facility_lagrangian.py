"""Root pattern-master bound for one-hot concave facility blocks.

LP prices and columns are proposals. Only exact rational arithmetic and enclosed
square roots establish bounds and original-model witness certificates.
"""

from __future__ import annotations

import functools
import inspect
import math
import sys
import time
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isqrt

_NORMAL = 2.0**-1022
_UNDERFLOW = Q(1, 2**1022)


class Refuse(Exception):
    """Unsupported structure or an exhausted certificate budget."""


def require(condition):
    if not condition:
        raise Refuse("structure")


class Work:
    def __init__(self, deadline=math.inf):
        self.deadline = deadline
        self.visits = 0
        self.max_visits = 20_000_000

    def charge(self, n=1):
        self.visits += n
        if self.visits > self.max_visits:
            raise Refuse("work-visits")
        if time.perf_counter() >= self.deadline:
            raise Refuse("safety-cap")

    def walk(self, values):
        for value in values:
            self.charge()
            yield value

    def exact(self, x):
        self.charge()
        if max(x.numerator.bit_length(), x.denominator.bit_length()) > 4096:
            raise Refuse("arithmetic")
        return x


def root_box(x):
    require(x >= 0)
    if max(x.numerator.bit_length(), x.denominator.bit_length()) > 4096:
        raise Refuse("arithmetic")
    scale = 1 << 110
    m = isqrt((x.numerator << 220) // x.denominator)
    low = Q(m, scale)
    return low, low if low * low == x else Q(m + 1, scale)


def _real(x):
    require(getattr(x, "shape", ()) == ())
    try:
        value = float(x)
    except OverflowError as exc:
        raise Refuse("overflow") from exc
    require(math.isfinite(value))
    return value


def down(x):
    y = _real(x)
    y = math.nextafter(y, -math.inf) if Q(y) > x else y
    # Directed rounding past the largest finite value is no bound.
    require(math.isfinite(y))
    return y


def up(x):
    return -down(-x)


@dataclass(frozen=True)
class Row:
    terms: tuple
    sense: str
    rhs: Q

    @property
    def a(self):
        return dict(self.terms)


def row(a, sense, rhs):
    a = {k: Q(v) for k, v in a.items() if v}
    rhs = Q(rhs)
    if sense == ">=":
        a, sense, rhs = {k: -v for k, v in a.items()}, "<=", -rhs
    if sense == "==" and a and a[min(a)] < 0:
        a, rhs = {k: -v for k, v in a.items()}, -rhs
    return Row(tuple(sorted(a.items())), sense, rhs)


@dataclass
class Input:
    lower: list
    upper: list
    binary: set
    rows: list
    linear: dict
    roots: dict
    constant: Q = Q(0)
    # Per stored row: (|declared side|, sum of |constant leaves|, expression
    # nodes, absolute underflow error). None means synthetic data whose
    # stored side is the declared side.
    anchors: list | None = None
    # Expression nodes and sum of |constant leaves| of the objective, which
    # bound its native evaluation error. None means the captured constant.
    objective_nodes: int | None = None
    objective_constants: Q | None = None
    # Absolute underflow error of the objective's native evaluation.
    objective_tiny: Q = Q(0)


def capture(model, work):
    from discopt.constants import SENTINEL_THRESHOLD
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        FunctionCall,
        ObjectiveSense,
        SumOverExpression,
        UnaryOp,
        Variable,
        VarType,
    )
    from discopt.validation.feasibility import has_declared_logic

    require(not has_declared_logic(model))
    require(model._objective is not None and model._objective.sense == ObjectiveSense.MINIMIZE)
    vv = model._variables
    require(all(v.shape == () for v in vv))
    index = {id(v): i for i, v in enumerate(vv)}
    require(len(index) == len(vv))

    def expression(expr, allow_root=False):
        # Iterative traversal preserves each stored coefficient as an exact
        # dyadic number. Duplicate variable occurrences are refused, not merged.
        linear, roots, constant, pending = {}, {}, Q(0), [(expr, Q(1))]
        # Native evaluation rounds each constant leaf before any cancellation,
        # so its error scales with the leaves' magnitudes, not their sum.
        magnitude = [Q(0)]
        # Underflow: each operation may also lose an absolute _UNDERFLOW (the
        # smallest normal, which also covers flush-to-zero evaluators), scaled
        # by the constants applied after it, which are |factor| here.
        tiny = [Q(0)]
        count = 0
        while pending:
            node, factor = pending.pop()
            count += 1
            nodes[0] += 1
            work.charge()
            require(count <= 100_000)
            work.exact(factor)
            tiny[0] = work.exact(tiny[0] + _UNDERFLOW * abs(factor))
            kind = type(node)
            if kind is Variable:
                k = index.get(id(node))
                require(k is not None and k not in linear)
                linear[k] = factor
            elif kind is Constant:
                v = _real(node.value)
                require(math.isfinite(v) and (v == 0 or abs(v) >= _NORMAL))
                constant = work.exact(constant + factor * Q(v))
                magnitude[0] = work.exact(magnitude[0] + abs(factor * Q(v)))
            elif kind is UnaryOp and node.op == "neg":
                pending.append((node.operand, -factor))
            elif kind is SumOverExpression:
                pending.extend((c, factor) for c in node.terms)
            elif kind is BinaryOp and node.op in ("+", "-"):
                pending.append((node.left, factor))
                pending.append((node.right, factor if node.op == "+" else -factor))
            elif (
                kind is BinaryOp
                and node.op == "*"
                and (type(node.left) is Constant or type(node.right) is Constant)
            ):
                num, child = (
                    (node.left, node.right)
                    if type(node.left) is Constant
                    else (node.right, node.left)
                )
                v = _real(num.value)
                require(math.isfinite(v) and (v == 0 or abs(v) >= _NORMAL))
                pending.append((child, work.exact(factor * Q(v))))
            elif (
                allow_root
                and kind is FunctionCall
                and node.func_name == "sqrt"
                and len(node.args) == 1
            ):
                lin, rr, shift, spread, lost = expression(node.args[0])
                require(not rr and len(lin) == 1 and shift >= 0 and factor >= 0)
                # Error entering a root near zero grows like its square root;
                # admit only constant shifts that do not cancel.
                require(spread == shift)
                k, coeff = next(iter(lin.items()))
                require(coeff == 1 and k not in roots)
                roots[k] = (factor, shift)
                # An absolute error e in the argument moves the root by at most
                # sqrt(e).
                tiny[0] = work.exact(tiny[0] + factor * root_box(lost)[1])
            else:
                raise Refuse("expression")
        return linear, roots, constant, magnitude[0], tiny[0]

    nodes = [0]
    costs, roots, constant, objective_constants, objective_tiny = expression(
        model._objective.expression, True
    )
    objective_nodes = nodes[0]
    require(roots)
    rows = []
    anchors = []
    entries = 0
    for con in model._constraints:
        before = nodes[0]
        a, rr, offset, spread, lost = expression(con.body)
        require(not rr and con.sense in ("==", "<=", ">="))
        rhs = float(con.rhs)
        require(math.isfinite(rhs))
        side = Q(rhs) - offset
        require(abs(side) < Q(float(SENTINEL_THRESHOLD)))
        rows.append(row(a, con.sense, side))
        anchors.append((abs(Q(rhs)), spread, nodes[0] - before, lost))
        entries += len(a)
        require(entries <= 1_000_000)
    lower, upper, binary = [], [], set()
    for k, v in enumerate(vv):
        lo, hi = float(v.lb), float(v.ub)
        require(not math.isnan(lo) and not math.isnan(hi) and lo <= hi)
        lower.append(Q(lo) if math.isfinite(lo) else lo)
        upper.append(Q(hi) if math.isfinite(hi) else hi)
        if v.var_type in (VarType.BINARY, VarType.INTEGER):
            require(0 <= lo <= hi <= 1)
            binary.add(k)
        else:
            require(v.var_type == VarType.CONTINUOUS)
    return Input(
        lower,
        upper,
        binary,
        rows,
        costs,
        roots,
        constant,
        anchors,
        objective_nodes,
        objective_constants,
        objective_tiny,
    )


@dataclass
class Option:
    supplier: int | None
    ell: Q
    nu: Q
    fixed: Q
    alpha: dict  # item -> (lower, upper)
    weights: dict


@dataclass
class Block:
    y: int
    z: dict
    aggregate: int
    ell: int | None
    net: int | None
    options: list
    products: list
    flows: list
    ands: list
    closed: tuple


class Structure:
    def __init__(self, data, work):
        self.data, self.work = data, work
        self.used = set()
        self.index = {}
        self.incidence = [set() for _ in self.work.walk(data.lower)]
        for i, r in self.work.walk(enumerate(data.rows)):
            require(r not in self.index)
            self.index[r] = i
            for v, _ in self.work.walk(r.terms):
                self.incidence[v].add(i)
        self.cost = dict(data.linear)
        self.roles = set()
        self.blocks = []
        self.option_entries = 0
        self.items = []
        self._recognize()

    def coefficients(self, original_row):
        # Charge complete row copies and scans, not just the containing loop.
        self.work.charge(len(original_row.terms))
        return original_row.a

    def take(self, a, sense, rhs):
        r = row(a, sense, rhs)
        require(r in self.index)
        self.used.add(self.index[r])

    def role(self, v, lo=None, hi=None):
        require(v not in self.roles)
        self.roles.add(v)
        if lo is not None:
            require(self.data.lower[v] == lo)
        if hi is not None:
            require(self.data.upper[v] == hi)

    def linear(self, v):
        return self.cost.pop(v, Q(0))

    def allowed(self, v, value):
        return self.data.lower[v] <= value <= self.data.upper[v]

    def _recognize(self):
        d = self.data
        one = [
            i
            for i, r in self.work.walk(enumerate(d.rows))
            if r.sense == "=="
            and r.rhs == 1
            and r.terms
            and all(v in d.binary and c == 1 for v, c in self.work.walk(r.terms))
        ]
        require(one)
        self.used.update(one)
        assignments = [dict(d.rows[i].terms) for i in self.work.walk(one)]
        zall = set().union(*assignments)
        require(sum(map(len, assignments)) == len(zall))
        links = {}
        for z in self.work.walk(zall):
            choices = []
            for i in self.work.walk(self.incidence[z]):
                r = d.rows[i]
                a = self.coefficients(r)
                if r.sense == "<=" and r.rhs == 0 and len(a) == 2 and a[z] == 1:
                    y = next(v for v in self.work.walk(a) if v != z)
                    if y in d.binary and y not in zall and a[y] == -1:
                        choices.append(y)
            require(len(choices) == 1)
            links[z] = choices[0]
            self.take({z: 1, choices[0]: -1}, "<=", 0)
        ys = sorted(set(links.values()))
        for z in self.work.walk(zall):
            self.role(z)
        self.K = len(one)
        # Identify service attribute rows independently of facility order.
        attributes = []
        for assignment in self.work.walk(assignments):
            matches = []
            for a in self.work.walk(d.roots):
                for i in self.work.walk(self.incidence[a]):
                    r = d.rows[i]
                    co = self.coefficients(r)
                    if (
                        r.sense == "<="
                        and r.rhs == 0
                        and co[a] == -1
                        and set(assignment) <= set(co)
                    ):
                        matches.append((a, i))
            if matches:
                require(len(matches) == 1)
                attributes.append(matches[0])
        require(not attributes or len(attributes) == self.K)
        self.items = [a for a, _ in self.work.walk(attributes)]
        self.attribute_rows = [i for _, i in self.work.walk(attributes)]
        for a, i in self.work.walk(attributes):
            self.role(a)
            require(d.roots[a][0] >= 0 and d.lower[a] >= -d.roots[a][1])
            require(self.linear(a) == 0)
            self.used.add(i)
        for y in self.work.walk(ys):
            self.role(y)
            z = {
                k: next(v for v in self.work.walk(a) if links[v] == y)
                for k, a in self.work.walk(enumerate(assignments))
                if any(links[v] == y for v in self.work.walk(a))
            }
            require(
                all(
                    sum(links[v] == y for v in self.work.walk(a)) <= 1
                    for a in self.work.walk(assignments)
                )
            )
            f = self.linear(y)
            basecost = {k: self.linear(v) for k, v in self.work.walk(z.items())}
            suppliers = []
            for i in self.work.walk(self.incidence[y]):
                r = d.rows[i]
                a = self.coefficients(r)
                # Compare normalized equality, independent of leading sign.
                if r.sense == "==" and r.rhs == 0 and y in a:
                    aa = {v: -c / a[y] for v, c in self.work.walk(a.items()) if v != y}
                    if aa and all(
                        v in d.binary and v not in zall and v not in ys and c == 1
                        for v, c in self.work.walk(aa.items())
                    ):
                        require(not suppliers)
                        suppliers = sorted(aa)
                        self.used.add(i)
            for x in self.work.walk(suppliers):
                self.role(x)
            if not suppliers:
                suppliers = [None]
            product_list = []
            triplets = {}
            for zz in self.work.walk(z.values()):
                pp = []
                for ii in self.work.walk(self.incidence[zz]):
                    rr = d.rows[ii]
                    co = self.coefficients(rr)
                    if rr.sense != "<=" or rr.rhs or len(co) != 2 or co[zz] >= 0:
                        continue
                    w = next(v for v in self.work.walk(co) if v != zz)
                    if co[w] != 1 or w in d.binary:
                        continue
                    M = -co[zz]
                    for ei in self.work.walk(self.incidence[w]):
                        eq = d.rows[ei]
                        e = self.coefficients(eq)
                        if eq.sense != "==" or eq.rhs or len(e) != 3:
                            continue
                        for P in self.work.walk(e):
                            if P == w or e[P] != -e[w]:
                                continue
                            wp = next(v for v in self.work.walk(e) if v not in (P, w))
                            if e[wp] == e[w] and row({wp: 1, zz: M}, "<=", M) in self.index:
                                pp.append((P, zz, w, wp, M))
                triplets[zz] = pp

            def product(P, zz):
                matches = [p for p in self.work.walk(triplets[zz]) if p[0] == P]
                require(len(matches) == 1)
                pp = matches[0]
                _, _, w, wp, M = pp
                self.take({w: 1, wp: 1, P: -1}, "==", 0)
                self.take({w: 1, zz: -M}, "<=", 0)
                self.take({wp: 1, zz: M}, "<=", M)
                for v in self.work.walk((w, wp)):
                    self.role(v, 0)
                    require(self.linear(v) == 0)
                product_list.append(pp)
                return w

            ell = None
            net = None
            tw = {}
            travel = {}
            if attributes:
                for k, zz in self.work.walk(z.items()):
                    ar = self.coefficients(d.rows[attributes[k][1]])
                    travel[k] = ar[zz]
                    require(travel[k] >= 0)
                    matches = [p for p in self.work.walk(triplets[zz]) if ar.get(p[2]) == 1]
                    require(len(matches) == 1)
                    P = matches[0][0]
                    if ell is None:
                        ell = P
                        self.role(ell)
                        require(d.lower[ell] >= 0 and math.isfinite(d.upper[ell]))
                        require(self.linear(ell) == 0)
                    require(P == ell)
                    tw[k] = product(ell, zz)
            # Product identities were already indexed by their assignment.
            # Reuse that index instead of scanning every item's incidence for
            # every candidate aggregate of every facility.
            net_products = {
                p[2]
                for entries in self.work.walk(triplets.values())
                for p in self.work.walk(entries)
                if p[0] != ell
            }
            aggregate_candidates = []
            for s in self.work.walk(d.roots):
                if s in self.items:
                    continue
                for ri in self.work.walk(self.incidence[s]):
                    r = d.rows[ri]
                    a = self.coefficients(r)
                    if r.sense != "==" or r.rhs:
                        continue
                    a = {v: c / a[s] for v, c in self.work.walk(a.items())}
                    if (
                        not attributes
                        and all(a.get(v, 0) <= 0 for v in self.work.walk(z.values()))
                        and set(a) == {s} | set(z.values())
                    ):
                        aggregate_candidates.append((s, a, ri, "core"))
                    elif attributes and set(tw.values()) <= set(a):
                        aggregate_candidates.append((s, a, ri, "flow"))
                    elif attributes and net_products.intersection(a):
                        aggregate_candidates.append((s, a, ri, "product"))
            require(len(aggregate_candidates) == 1)
            s, aggregate, ri, kind = aggregate_candidates[0]
            aggregate_row = (ri, self.coefficients(d.rows[ri])[s])
            lead_row = None
            self.used.add(ri)
            self.role(s, 0)
            require(self.linear(s) == 0)
            q, eps = d.roots[s]
            flows, ands, lead, weights, transport = [], [], {}, {}, {}
            if kind == "core":
                require(suppliers == [None])
                weights = {k: -aggregate[v] for k, v in self.work.walk(z.items())}
                for k in self.work.walk(z):
                    transport[None, k] = Q(0)
                lead[None] = Q(0)
            elif kind == "product":
                possible = {
                    p[0]
                    for pp in self.work.walk(triplets.values())
                    for p in self.work.walk(pp)
                    if p[2] in aggregate and p[0] != ell
                }
                require(len(possible) == 1)
                net = possible.pop()
                self.role(net)
                require(d.lower[net] >= 0 and self.linear(net) == 0)
                expected = {s: Q(1)}
                for k, zz in self.work.walk(z.items()):
                    w = product(net, zz)
                    weights[k] = -aggregate.get(w, Q(0))
                    expected[w] = -weights[k]
                require(aggregate == expected)
                for ri in self.work.walk(self.incidence[net]):
                    r = d.rows[ri]
                    a = self.coefficients(r)
                    if (
                        r.sense == "<="
                        and r.rhs == 0
                        and a.get(net) == -1
                        and a.get(ell) == -1
                        and set(a) == {net, ell} | set(suppliers)
                    ):
                        require(not lead)
                        lead = {x: a[x] for x in self.work.walk(suppliers)}
                        lead_row = ri
                        self.used.add(ri)
                require(lead and all(T >= 0 for T in self.work.walk(lead.values())))
                for x in self.work.walk(suppliers):
                    for k, zz in self.work.walk(z.items()):
                        candidates = []
                        for ri in self.work.walk(self.incidence[zz]):
                            r = d.rows[ri]
                            a = self.coefficients(r)
                            if (
                                r.sense == "<="
                                and r.rhs == 1
                                and len(a) == 3
                                and a.get(x) == 1
                                and a[zz] == 1
                            ):
                                v = next(v for v in self.work.walk(a) if v not in (x, zz))
                                if a[v] == -1:
                                    candidates.append(v)
                        require(len(candidates) == 1)
                        v = candidates[0]
                        self.role(v, 0, 1)
                        self.take({v: 1, x: -1}, "<=", 0)
                        self.take({v: 1, zz: -1}, "<=", 0)
                        self.take({x: 1, zz: 1, v: -1}, "<=", 1)
                        transport[x, k] = self.linear(v)
                        ands.append((v, x, k))
            else:
                weights = {k: aggregate[tw[k]] for k in self.work.walk(z)}
                systems = []
                for ri in self.work.walk(self.incidence[next(iter(z.values()))]):
                    r = d.rows[ri]
                    a = self.coefficients(r)
                    if r.sense != "==" or r.rhs or not set(z.values()) <= set(a):
                        continue
                    if not all(
                        a[v] * a[next(iter(z.values()))] > 0 for v in self.work.walk(z.values())
                    ):
                        continue
                    # Normalize by the flow coefficient (all must be one).
                    ff = [v for v in self.work.walk(a) if v not in z.values()]
                    if len(ff) != len(suppliers) + 1 or not ff:
                        continue
                    scale = a[ff[0]]
                    aa = {v: c / scale for v, c in self.work.walk(a.items())}
                    if any(aa[v] != 1 for v in self.work.walk(ff)) or any(
                        aa[v] > 0 for v in self.work.walk(z.values())
                    ):
                        continue
                    mapping = {}
                    slack = []
                    for v in self.work.walk(ff):
                        matches = []
                        for x in self.work.walk(suppliers):
                            for ii in self.work.walk(self.incidence[v]):
                                rr = d.rows[ii]
                                co = self.coefficients(rr)
                                if (
                                    rr.sense == "<="
                                    and rr.rhs == 0
                                    and len(co) == 2
                                    and co.get(v) == 1
                                    and co.get(x, 0) < 0
                                ):
                                    matches.append((x, ii))
                        if matches:
                            require(len(matches) == 1 and matches[0][0] not in mapping)
                            mapping[matches[0][0]] = v
                            self.used.add(matches[0][1])
                        else:
                            slack.append(v)
                    require(set(mapping) == set(suppliers) and len(slack) == 1)
                    v = slack[0]
                    caps = [
                        ii
                        for ii in self.work.walk(self.incidence[v])
                        if d.rows[ii].sense == "<="
                        and len(d.rows[ii].terms) == 2
                        and self.coefficients(d.rows[ii]).get(v) == 1
                        and self.coefficients(d.rows[ii]).get(y) == d.rows[ii].rhs
                        and d.rows[ii].rhs >= 0
                    ]
                    require(len(caps) == 1)
                    self.used.add(caps[0])
                    self.used.add(ri)
                    ww = {k: -aa[zz] for k, zz in self.work.walk(z.items())}
                    systems.append((mapping, ww))
                    for v in self.work.walk(ff):
                        self.role(v, 0)
                        if v in slack:
                            require(self.linear(v) == 0)
                    for x, v in self.work.walk(mapping.items()):
                        c = self.linear(v)
                        flows.append((v, x, ww))
                        for k in self.work.walk(z):
                            transport[x, k] = transport.get((x, k), Q(0)) + c * ww[k]
                require(len(systems) == 2)
                variance = [
                    (mm, ww)
                    for mm, ww in self.work.walk(systems)
                    if set(mm.values()) <= set(aggregate)
                ]
                require(len(variance) == 1 and variance[0][1] == weights)
                mm, _ = variance[0]
                lead = {x: -aggregate[v] for x, v in self.work.walk(mm.items())}
                require(all(T >= 0 for T in self.work.walk(lead.values())))
                expected = (
                    {s: Q(1)}
                    | {tw[k]: weights[k] for k in self.work.walk(z)}
                    | {mm[x]: -lead[x] for x in self.work.walk(suppliers)}
                )
                require(aggregate == expected)
            require(all(w >= 0 for w in self.work.walk(weights.values())))
            # Product identities imply 0 <= P <= M even for an empty block.
            for P in self.work.walk({p[0] for p in self.work.walk(product_list)}):
                effective = min(
                    d.upper[P], *(M for PP, zz, w, wp, M in self.work.walk(product_list) if PP == P)
                )
                require(d.lower[P] <= effective)
                for PP, zz, w, wp, M in self.work.walk(product_list):
                    if PP == P:
                        require(d.upper[w] >= effective and d.upper[wp] >= effective)
            options = []
            opens = []
            for x in self.work.walk(suppliers):
                supplier_cost = self.linear(x) if x is not None else Q(0)
                if x is not None and not self.allowed(x, 1):
                    continue
                if any(
                    other is not None and other != x and not self.allowed(other, 0)
                    for other in self.work.walk(suppliers)
                ):
                    continue
                if not self.allowed(y, 1):
                    continue
                opens.append((x, f + supplier_cost))
                T = lead[x]
                if ell is None:
                    ends = [(Q(0), Q(1))]
                elif net is not None:
                    netup = min(
                        d.upper[net],
                        *(M for P, zz, w, wp, M in self.work.walk(product_list) if P == net),
                    )
                    ellup = min(
                        d.upper[ell],
                        *(M for P, zz, w, wp, M in self.work.walk(product_list) if P == ell),
                    )
                    a = max(d.lower[ell], T - netup)
                    b = min(ellup, max(a, T - d.lower[net]))
                    ends = (
                        []
                        if a > b
                        else [(e, max(d.lower[net], T - e)) for e in self.work.walk(sorted({a, b}))]
                    )
                else:
                    ellup = min(
                        d.upper[ell],
                        *(M for P, zz, w, wp, M in self.work.walk(product_list) if P == ell),
                    )
                    a, b = d.lower[ell], min(ellup, T)
                    ends = (
                        [(a, Q(0))]
                        if a > b
                        else [(e, T - e) for e in self.work.walk(sorted({a, b}))]
                    )
                for e, nu in self.work.walk(ends):
                    self.option_entries += len(z)
                    if self.option_entries > 1_000_000:
                        raise Refuse("option-storage")
                    alpha, ww = {}, {}
                    for k, zz in self.work.walk(z.items()):
                        if not self.allowed(zz, 1):
                            continue
                        if kind == "flow" and e > T and weights[k] > 0:
                            continue
                        lo = hi = basecost[k] + transport[x, k]
                        if ell is not None:
                            item = self.items[k]
                            cc, shift = d.roots[item]
                            require(d.lower[item] <= e + travel[k] <= d.upper[item])
                            rr = root_box(shift + e + travel[k])
                            lo += cc * rr[0]
                            hi += cc * rr[1]
                        alpha[k] = (lo, hi)
                        ww[k] = nu * weights[k]
                    forced = {k for k, zz in self.work.walk(z.items()) if not self.allowed(zz, 0)}
                    if not forced <= set(alpha):
                        continue
                    options.append(Option(x, e, nu, f + supplier_cost, alpha, ww))
            closed_ok = (
                self.allowed(y, 0)
                and all(self.allowed(v, 0) for v in self.work.walk(z.values()))
                and all(x is None or self.allowed(x, 0) for x in self.work.walk(suppliers))
            )
            if closed_ok:
                closed = root_box(eps)
                closed = (q * closed[0], q * closed[1])
            else:
                closed = None
            require(options or closed is not None)
            block = Block(y, z, s, ell, net, options, product_list, flows, ands, closed)
            block.travel = travel
            block.suppliers = suppliers
            # Recognized data for the paid bound (PaidProfile).
            block.kind, block.sigma, block.lead = kind, weights, lead
            block.aggregate_row, block.lead_row, block.opens = aggregate_row, lead_row, opens
            block.linear_alpha = {
                (x, k): basecost[k] + transport[x, k]
                for x, _ in self.work.walk(opens)
                for k in self.work.walk(z)
            }
            self.blocks.append(block)
        # Check the shared attribute rows including every facility's contribution.
        for k, (a, ri) in self.work.walk(enumerate(attributes)):
            expected = {a: -Q(1)}
            for b in self.work.walk(self.blocks):
                if k in b.z:
                    expected[b.z[k]] = b.travel[k]
                    pp = next(
                        p for p in self.work.walk(b.products) if p[0] == b.ell and p[1] == b.z[k]
                    )
                    expected[pp[2]] = Q(1)
            require(row(expected, "<=", 0) == d.rows[ri])
        # The implied at-least-one-open row is allowed but never needed.
        r = row({y: -1 for y in self.work.walk(ys)}, "<=", -1)
        if r in self.index:
            self.used.add(self.index[r])
        require(len(self.used) == len(d.rows) and not any(self.cost.values()))
        require(
            set(d.roots) == set(self.items) | {b.aggregate for b in self.work.walk(self.blocks)}
        )
        require(self.roles == set(range(len(d.lower))))
        require(
            d.binary
            <= {b.y for b in self.work.walk(self.blocks)}
            | zall
            | {
                x
                for b in self.work.walk(self.blocks)
                for x in self.work.walk(b.suppliers)
                if x is not None
            }
        )

    def price(self, b, o, prices):
        q, eps = self.data.roots[b.aggregate]
        return self.price_lower(
            b,
            o.fixed,
            {k: lo for k, (lo, _) in o.alpha.items()},
            o.weights,
            lambda u: q * root_box(eps + u)[0],
            prices,
        )

    def price_lower(self, b, fixed, alpha, weights, G, prices):
        """Least lower-evaluated prefix value of fixed + alpha(S) + G(weights(S)).

        G is a lower enclosure of a finite, concave, nondecreasing function on
        [0, inf) and the weights are nonnegative, so a prefix minimizes."""
        forced = {k for k, v in self.work.walk(b.z.items()) if not self.allowed(v, 0)}
        aa = {k: alpha[k] - prices[k] for k in self.work.walk(alpha)}

        def compare(k, other):
            bk, bl = weights[k], weights[other]
            if not bk or not bl:
                return (bk > 0) - (bl > 0) if bk != bl else k - other
            cross = self.work.exact(aa[k] * bl - aa[other] * bk)
            return (cross > 0) - (cross < 0) or k - other

        order = sorted(
            (k for k in self.work.walk(aa) if aa[k] < 0 and k not in forced),
            key=functools.cmp_to_key(compare),
        )
        av = fixed + sum((aa[k] for k in self.work.walk(forced)), Q(0))
        bv = sum((weights[k] for k in self.work.walk(forced)), Q(0))
        best = av + G(bv)
        selected = tuple(sorted(forced))
        chosen = set(forced)
        for k in self.work.walk(order):
            self.work.charge()
            av = self.work.exact(av + aa[k])
            bv = self.work.exact(bv + weights[k])
            chosen.add(k)
            value = av + G(bv)
            if value < best:
                best, selected = value, tuple(sorted(chosen))
        return best, selected

    def certify(self, prices):
        prices = [Q(float(v)) for v in self.work.walk(prices)]
        total = self.data.constant + sum(prices)
        for b in self.work.walk(self.blocks):
            choices = [] if b.closed is None else [b.closed[0]]
            choices.extend(self.price(b, o, prices)[0] for o in self.work.walk(b.options))
            total = self.work.exact(total + min(choices))
        return total

    def witness(self, patterns):
        d = self.data
        point = [Q(0)] * len(d.lower)
        for b, (option, selected) in self.work.walk(zip(self.blocks, patterns)):
            if option < 0:
                if b.ell is not None:
                    point[b.ell] = d.lower[b.ell]
                if b.net is not None:
                    point[b.net] = d.lower[b.net]
            else:
                o = b.options[option]
                point[b.y] = Q(1)
                if o.supplier is not None:
                    point[o.supplier] = Q(1)
                if b.ell is not None:
                    point[b.ell] = o.ell
                if b.net is not None:
                    point[b.net] = o.nu
                point[b.aggregate] = sum((o.weights[k] for k in self.work.walk(selected)), Q(0))
                for k in self.work.walk(selected):
                    point[b.z[k]] = Q(1)
                    if self.items:
                        point[self.items[k]] = o.ell + b.travel[k]
                for v, x, ww in self.work.walk(b.flows):
                    if x == o.supplier:
                        point[v] = sum((ww[k] for k in self.work.walk(selected)), Q(0))
                for v, x, k in self.work.walk(b.ands):
                    point[v] = Q(x == o.supplier and k in selected)
            for P, z, w, wp, M in self.work.walk(b.products):
                point[w] = point[P] * point[z]
                point[wp] = point[P] * (1 - point[z])
        require(all(lo <= v <= hi for lo, v, hi in self.work.walk(zip(d.lower, point, d.upper))))
        require(all(point[k] in (0, 1) for k in self.work.walk(d.binary)))
        for r in self.work.walk(d.rows):
            self.work.charge(len(r.terms))
            val = sum((c * point[k] for k, c in self.work.walk(r.terms)), Q(0))
            require(val == r.rhs if r.sense == "==" else val <= r.rhs)

        def objective(p):
            low = high = d.constant + sum(
                (c * p[k] for k, c in self.work.walk(d.linear.items())), Q(0)
            )
            for k, (q, eps) in self.work.walk(d.roots.items()):
                rr = root_box(eps + p[k])
                low += q * rr[0]
                high += q * rr[1]
            return low, high

        exact = objective(point)
        rounded = [Q(_real(v)) for v in self.work.walk(point)]
        # The original exact witness establishes feasibility; the host checks its
        # rounded representation separately using its ordinary acceptance rule.
        return point, exact, objective(rounded)


_U = Q(1, 2**53)
_SLACK = 1 + Q(1, 2**40)
_TINY = Q(1, 2**1074)


@functools.lru_cache(maxsize=256)
def _gamma(n):
    require(n * _U < Q(1, 8))
    return n * _U / (1 - n * _U)


def _ceil(x):
    """The least binary64 value at least x, as an exact short rational."""
    return Q(up(x))


def _lattice(values):
    """Largest delta with every value an integer multiple of delta."""
    values = [v for v in values if v]
    common = math.lcm(*(v.denominator for v in values))
    return Q(math.gcd(*(v.numerator * (common // v.denominator) for v in values)), common)


def _concave_root(q, eta, delta, weights, floor):
    """Lower enclosure of a concave nondecreasing G on [0, inf) with
    G(u) <= q*sqrt(max(0, eta - delta + u)) at every subset sum u of
    ``weights``; ``floor`` is a lower bound of the cost at every point.

    With d = delta - eta > 0, G is sqrt(u - d) from x0 on. Below x0 it is the
    line from (0, 0) to (x0, sqrt(x0 - d)) when the least positive weight w
    satisfies w >= 2d (x0 = w: no subset sum lies in (0, w), and the slope
    sqrt(x0 - d)/x0 >= 1/(2 sqrt(x0 - d)) keeps G concave), and otherwise the
    chord through (d, 0) and (2d, sqrt(d)) extended linearly (x0 = 2d)."""
    shift = eta - delta
    if shift >= 0:
        return lambda u: q * root_box(shift + u)[0]
    positive = [w for w in weights if w > 0]
    if not positive:
        return lambda u: floor
    d = _ceil(-shift)
    x0 = min(positive)
    if x0 >= 2 * d:
        r = root_box(x0 - d)[0]

        def G(u):
            return q * (root_box(u - d)[0] if u >= x0 else u * r / x0)

        return G
    r = root_box(d)[0]
    require(r > 0)

    def G(u):
        if u >= 2 * d:
            return q * root_box(u - d)[0]
        return q * (r + (u - 2 * d) / r)

    return G


class PaidProfile:
    """A Lagrangian lower model that holds at every point the host accepts.

    It covers the acceptance routes stated in the numerical-safety chapter:
    the original-model verifier (bounds within 1e-6 + 1e-4|b|, integrality
    within 1e-5, rows at the integer-rounded copy within
    1e-6*max(1, |b|, max_j |a_j x_j|)), the search tree's absolute row check
    (1e-4) and the matrix check (1e-6 + 1e-9*sum_j |a_j x_j|). Every allowance
    is a bound over the declared box expanded by its bound allowance.

    Let x be accepted and round its binaries. Every stored row whose variables
    are all binary keeps a positive rounding margin, so the rounded binaries
    satisfy the assignment, link and supplier rows exactly and form one pattern
    per facility, each item assigned once. The item multipliers therefore
    cancel exactly; no assignment-row allowance is paid. What the accepted
    point can gain against the exact pattern cost is paid as follows.

    - Linear costs: a variable at the rounded value 0 with a nonnegative cost
      loses at most its bound allowance (in ``penalty``); the larger loss at
      value 1 (1e-5 for a binary, the AND-row allowance for an AND variable) is
      paid in the price of the opening, supplier or item that sets it. A
      negative cost pays its whole deviation in ``penalty``.
    - Service time ell is clamped into its declared interval. Items pay the
      lower bound's allowance (their cost increases with ell), the aggregate
      the upper bound's (its argument T - ell decreases).
    - Item attributes: the attribute, product and integrality allowances lower
      a_k by at most delta_k below ell + t_jk. sqrt(A) - sqrt(max(0, A - delta))
      <= min(sqrt(delta), delta/sqrt(A0)) for A >= A0, a constant in
      ``penalty``.
    - Aggregate: s >= sigma(S)(T - ell - rho) - delta0 from the aggregate,
      lead and product rows, and s >= -beta(0) from its bound. On
      [ell_lo, top], top = min(ell_hi, T - rho), the price at ell_lo uses the
      concave minorant of the shifted root (``_concave_root``) with weights
      sigma_k(T - ell_lo - rho) >= 0. If eta >= delta0 the shifted root is
      concave in ell and top is priced the same way. Otherwise the bound is
      concave until the argument reaches the kink delta0 - eta and 0 after it,
      so the second price is 0 with items at the earliest such point. Beyond
      T - rho the floor sqrt(max(0, eta - beta(0))) applies, with items at
      max(ell_lo, T - rho); item costs only increase with ell.
    - The native objective's evaluation error, gamma_n times its magnitude
      over the box.

    The flow encoding, unbounded or sentinel bounds and any unrecognized cost
    refuse: the profile then publishes nothing."""

    def __init__(self, s):
        from discopt.constants import SENTINEL_THRESHOLD
        from discopt.solver import _SOURCE_ROW_TOL
        from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL, INT_TOL

        d, work = s.data, s.work
        self.s = s
        iota = Q(INT_TOL) * _SLACK
        sentinel = Q(float(SENTINEL_THRESHOLD))

        def beta(b):
            # The verifier's ABS_TOL + BOUND_REL_TOL*|b|, computed in binary64
            # (fl(b - tol) is off by up to an ulp of |b| + tol), and the matrix
            # check's ABS_TOL + 1e-9*|x|, which exceeds it near b = 0 by less
            # than 1e-14 (its 2*eps*|x| floor never exceeds BOUND_REL_TOL*|b|).
            tol = Q(ABS_TOL) + Q(BOUND_REL_TOL) * abs(b)
            return _ceil((tol + Q(1, 10**14)) * _SLACK + 4 * _U * (abs(b) + tol) + _TINY)

        betas = {}

        def bound_allowance(b):
            if b not in betas:
                betas[b] = beta(b)
            return betas[b]

        box = []
        for lo, hi in work.walk(zip(d.lower, d.upper)):
            require(lo != -math.inf and hi != math.inf)
            require(abs(lo) < sentinel and abs(hi) < sentinel)
            box.append(max(abs(lo) + bound_allowance(lo), abs(hi) + bound_allowance(hi)))
        for v in work.walk(d.binary):
            lo, hi = d.lower[v], d.upper[v]
            for value in (0, 1):
                # Pricing forbids the values outside the declared bounds; the
                # host also accepts values within the bound allowance.
                accepted = lo - beta(lo) - iota <= value <= hi + beta(hi) + iota
                require(accepted == s.allowed(v, value))
        anchors = d.anchors or [(abs(r.rhs), Q(0), len(r.terms), Q(0)) for r in d.rows]
        require(len(anchors) == len(d.rows))
        # Row allowances are upper bounds computed in binary64 with every
        # result rounded up: each operand is nonnegative, each product is moved
        # one ulp up and each sum is a correctly rounded fsum moved one ulp up.
        ceiling = [up(x) for x in work.walk(box)]
        integer = [k in d.binary for k in range(len(box))]

        def inc(x):
            # An infinite result is refused below (finite allowance required).
            return math.nextafter(x, math.inf)

        rounded = {}

        def cup(x):
            # Stored coefficients and sides repeat; convert each value once.
            # (Hashing a Fraction is slow; its reduced parts are a cheaper key.)
            key = (x.numerator, x.denominator)
            value = rounded.get(key)
            if value is None:
                value = rounded[key] = up(x)
            return value

        tree, absolute = up(Q(_SOURCE_ROW_TOL)), up(Q(ABS_TOL))
        matrix_abs, matrix_rel, int_tol = up(Q(1e-6)), up(Q(1e-9)), up(iota)
        widen = up(_SLACK)
        eps = []
        try:
            for r, (side, offset, count, lost) in work.walk(zip(d.rows, anchors)):
                work.charge(len(r.terms))
                coefficients = [cup(abs(c)) for _, c in r.terms]
                mags = [inc(c * ceiling[k]) for (k, _), c in zip(r.terms, coefficients)]
                total = inc(math.fsum(mags))
                scale = max([1.0, cup(side), cup(abs(r.rhs))] + mags)
                # The allowance holds at the point with its binaries rounded: the
                # verifier checks rows there, and the tree and matrix checks see the
                # unrounded binaries, which move the row by at most `integral`.
                integral = inc(
                    int_tol
                    * inc(math.fsum(c for (k, _), c in zip(r.terms, coefficients) if integer[k]))
                )
                threshold = max(
                    inc(absolute * scale),
                    inc(tree + integral),
                    inc(inc(matrix_abs + inc(matrix_rel * total)) + integral),
                )
                magnitude = inc(math.fsum([total, cup(side), cup(offset)]))
                rounding = inc(cup(_gamma(2 * max(count, len(r.terms)) + 8)) * magnitude)
                # Underflow losses, carried through later rounded operations.
                rounding = inc(rounding + inc(cup(lost) * 2))
                e = inc(inc(threshold * widen) + rounding)
                require(math.isfinite(e))
                e = Q(e)
                if r.terms and all(integer[k] for k, _ in r.terms):
                    # Lemma (rounding): the rounded binaries satisfy this row exactly.
                    require(e < _lattice([c for _, c in r.terms] + [r.rhs]))
                eps.append(e)
        except OverflowError as exc:
            # math.fsum raises on an intermediate overflow.
            raise Refuse("overflow") from exc

        def slack(P, zz, products):
            w, wp, M = next((w, wp, M) for PP, z, w, wp, M in products if (PP, z) == (P, zz))
            t1 = s.index[row({w: 1, wp: 1, P: -1}, "==", 0)]
            t3 = s.index[row({wp: 1, zz: M}, "<=", M)]
            # w >= P - wp - eps(t1) and wp <= M(1 - z) + eps(t3) = eps(t3) at z = 1.
            return eps[t1] + eps[t3]

        penalty = Q(0)
        zero = beta(Q(0))
        # Supplier-item AND variables v = x*z at the rounded binaries. The AND
        # rows bound |v - x*z| by their allowance (by iota if v is a rounded
        # binary). A nonnegative cost can lose more than v's bound allowance
        # only on a selected pair (x = z = 1); that part, ``selected``, is paid
        # in the item price of the pair and the rest in ``deviation``.
        deviation, selected = {}, {}
        for b in work.walk(s.blocks):
            for v, x, k in work.walk(b.ands):
                zz = b.z[k]
                rows = (
                    row({v: 1, x: -1}, "<=", 0),
                    row({v: 1, zz: -1}, "<=", 0),
                    row({x: 1, zz: 1, v: -1}, "<=", 1),
                )
                spread = max(eps[s.index[r]] for r in rows)
                c = d.linear.get(v, Q(0))
                if c >= 0:
                    deviation[v] = zero
                    drop = iota if v in d.binary else eps[s.index[rows[2]]]
                    selected[x, k] = c * max(Q(0), drop - zero)
                else:
                    deviation[v] = iota + spread

        def extra(v):
            # A binary at 0 with a nonnegative cost loses at most its bound
            # allowance (``deviation``); at 1 it loses up to iota.
            c = d.linear.get(v, Q(0))
            return c * (iota - zero) if c > 0 else Q(0)

        self.blocks = []
        for b in work.walk(s.blocks):
            q, eta = d.roots[b.aggregate]
            ri, cs = b.aggregate_row
            require(cs != 0)
            agg = eps[ri] / abs(cs)
            total = sum(b.sigma.values(), Q(0))
            floor = q * root_box(max(Q(0), eta - zero))[0]
            options = []
            if b.kind == "core":
                delta0 = agg
                for o in work.walk(b.options):
                    alpha = {k: lo - extra(b.z[k]) for k, (lo, _) in o.alpha.items()}
                    G = _concave_root(q, eta, delta0, o.weights.values(), floor)
                    options.append((o.fixed - extra(b.y), alpha, dict(o.weights), G))
            elif b.kind == "product":
                delta0 = agg + zero * total
                lo_ell, hi_ell = d.lower[b.ell], d.upper[b.ell]
                lead = eps[b.lead_row]
                product = max(
                    (slack(b.net, zz, b.products) for zz in work.walk(b.z.values())),
                    default=Q(0),
                )
                # ell exceeds its upper bound by at most beta(hi_ell), lowering T - ell.
                rho = _ceil(lead + product + beta(hi_ell))
                kink = _ceil(delta0 - eta) if delta0 > eta else None
                positive = [
                    b.sigma[k] for k, zz in b.z.items() if s.allowed(zz, 1) and b.sigma[k] > 0
                ]
                for x, fixed in work.walk(b.opens):
                    fixed -= extra(b.y) + extra(x)
                    T = b.lead[x]
                    top = min(hi_ell, T - rho)
                    # (endpoint, aggregate price): "root" prices the shifted root
                    # at the endpoint's weights, "zero" and "floor" a constant.
                    ends = []
                    if lo_ell <= top:
                        ends.append((lo_ell, "root"))
                        if kink is None:
                            # The shifted root is concave in ell on [lo, top].
                            ends.append((top, "root"))
                        elif positive:
                            # Below its kink, where sigma(S)(T - ell - rho) < kink,
                            # the aggregate bound is 0 and items only increase. That
                            # point is at least T - rho - kink/min(sigma) for every
                            # S with sigma(S) > 0; before it the bound is concave.
                            split = T - rho - kink / min(positive)
                            ends.append((max(lo_ell, min(top, split)), "zero"))
                    if lo_ell > top or T - rho < hi_ell:
                        ends.append((max(lo_ell, T - rho), "floor"))
                    for e, aggregate in work.walk(ends):
                        alpha = {}
                        for k, zz in work.walk(b.z.items()):
                            if s.allowed(zz, 1):
                                cc, eta_k = d.roots[s.items[k]]
                                item = cc * root_box(eta_k + e + b.travel[k])[0]
                                pair = b.linear_alpha[x, k] - selected.get((x, k), 0)
                                alpha[k] = pair - extra(zz) + item
                        if aggregate == "root":
                            weights = {k: b.sigma[k] * (T - e - rho) for k in alpha}
                            G = _concave_root(q, eta, delta0, weights.values(), floor)
                        else:
                            weights = {k: Q(0) for k in alpha}
                            value = floor if aggregate == "floor" else Q(0)
                            G = lambda u, value=value: value  # noqa: E731
                        options.append((fixed, alpha, weights, G))
            else:
                raise Refuse("paid-encoding")
            forced = {k for k, v in b.z.items() if not s.allowed(v, 0)}
            require(all(forced <= set(alpha) for _, alpha, _, _ in options))
            closed = floor if b.closed is not None else None
            require(options or closed is not None)
            self.blocks.append((b, closed, options))
        for k, a in work.walk(enumerate(s.items)):
            cc, eta = d.roots[a]
            owners = [b for b in s.blocks if k in b.z]
            spread = (len(owners) - 1) * zero + eps[s.attribute_rows[k]]
            worst = Q(0)
            for b in work.walk(owners):
                lo_ell = d.lower[b.ell]
                # ell lies at most beta(lo_ell) below its clamped value.
                delta = _ceil(spread + slack(b.ell, b.z[k], b.products) + beta(lo_ell))
                loss = root_box(delta)[1]
                low = root_box(eta + lo_ell + b.travel[k])[0]
                if low > 0:
                    loss = min(loss, delta / low)
                worst = max(worst, loss)
            penalty += cc * worst
        for v, c in work.walk(d.linear.items()):
            if v in deviation:
                penalty += abs(c) * deviation[v]
            elif v in d.binary:
                penalty += c * zero if c > 0 else -c * iota
            else:
                require(not c)
        constants = d.objective_constants
        magnitude = (abs(d.constant) if constants is None else constants) + sum(
            (abs(c) * box[v] for v, c in work.walk(d.linear.items())), Q(0)
        )
        magnitude += sum(
            (q * root_box(eta + box[v])[1] for v, (q, eta) in work.walk(d.roots.items())),
            Q(0),
        )
        nodes = d.objective_nodes or 4 * (len(d.linear) + 2 * len(d.roots) + 1)
        penalty += _gamma(2 * nodes + 16) * magnitude + 2 * d.objective_tiny
        self.penalty = _ceil(penalty)

    def certify(self, prices):
        s = self.s
        prices = [Q(float(v)) for v in s.work.walk(prices)]
        total = s.data.constant - self.penalty + sum(prices)
        for b, closed, options in s.work.walk(self.blocks):
            choices = [] if closed is None else [closed]
            choices.extend(
                s.price_lower(b, fixed, alpha, weights, G, prices)[0]
                for fixed, alpha, weights, G in s.work.walk(options)
            )
            total = s.work.exact(total + min(choices))
        return total


def master(structure, work):
    import highspy
    import numpy as np

    blocks, K = structure.blocks, structure.K
    J = len(blocks)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("parallel", "off")
    h.setOptionValue("simplex_strategy", 1)
    h.setOptionValue("simplex_max_concurrency", 1)
    h.setOptionValue("solver", "simplex")
    h.setOptionValue("dual_feasibility_tolerance", 1e-8)
    h.setOptionValue("primal_feasibility_tolerance", 1e-8)
    h.setOptionValue("simplex_iteration_limit", 1_000_000)
    h.addRows(
        J + K,
        np.ones(J + K),
        np.ones(J + K),
        0,
        np.zeros(J + K + 1, dtype=np.int32),
        np.array([], dtype=np.int32),
        np.array([], dtype=float),
    )
    columns = []
    seen = set()
    loaded = 0
    real_ids = []
    artificial_ids = None
    phase_one = False

    def add(j, oi, S):
        key = j, oi, tuple(sorted(S))
        if key in seen:
            return
        require(len(columns) < 100_000)
        seen.add(key)
        b = blocks[j]
        if oi < 0:
            cost = _real(b.closed[0])
        else:
            o = b.options[oi]
            q, eps = structure.data.roots[b.aggregate]
            cost = _real(o.fixed + sum((o.alpha[k][0] for k in S), Q(0))) + _real(q) * math.sqrt(
                _real(eps + sum((o.weights[k] for k in S), Q(0)))
            )
        columns.append((key, cost))

    for j, b in enumerate(blocks):
        if b.closed is not None:
            add(j, -1, ())
        for oi, o in enumerate(b.options):
            add(j, oi, tuple(o.alpha))
            add(j, oi, tuple(k for k, v in b.z.items() if not structure.allowed(v, 0)))
    # Phase I artificial columns are never eligible witnesses or certificates.
    # Numerical master infeasibility merely refuses proposals; zero prices still
    # give a separately certified bound.
    best = structure.certify([0.0] * K)
    prices = [0.0] * K
    patterns = None
    reason = "iterations"
    proposal = [
        [
            (
                np.array([_real(o.alpha[k][0]) for k in o.alpha]),
                np.array([_real(o.weights[k]) for k in o.alpha]),
                list(o.alpha),
            )
            for o in b.options
        ]
        for b in blocks
    ]

    def propose(j, oi, lam):
        b = blocks[j]
        o = b.options[oi]
        alpha, weights, keys = proposal[j][oi]
        aa = alpha - np.array([lam[k] for k in keys])
        forced = [i for i, k in enumerate(keys) if not structure.allowed(b.z[k], 0)]
        order = sorted(
            (i for i, k in enumerate(keys) if aa[i] < 0 and i not in forced),
            key=lambda i: -math.inf if weights[i] == 0 else aa[i] / weights[i],
        )
        work.charge(len(keys))
        av = np.r_[0, np.cumsum(aa[order])] + sum(aa[i] for i in forced)
        bv = np.r_[0, np.cumsum(weights[order])] + sum(weights[i] for i in forced)
        q, eps = structure.data.roots[b.aggregate]
        vals = _real(o.fixed) + av + _real(q) * np.sqrt(_real(eps) + bv)
        n = int(np.argmin(vals))
        return vals[n], tuple(keys[i] for i in forced + order[:n])

    checkpoint = list(prices)
    checkpoint_score = _real(best)
    final_deadline, final_visits = work.deadline, work.max_visits
    remaining = max(0.0, final_deadline - time.perf_counter())
    proposal_seconds = min(6.0, 0.6 * remaining)
    work.deadline = time.perf_counter() + proposal_seconds
    work.max_visits = work.visits + int(0.6 * max(0, final_visits - work.visits))
    weak_deadline = min(work.deadline, time.perf_counter() + 2.0)
    iteration = -1
    try:
        for iteration in range(1000):
            if checkpoint_score <= _real(best) and time.perf_counter() >= weak_deadline:
                reason = "weak-progress"
                break
            work.charge()
            pending = columns[loaded:]
            starts = [0]
            indices = []
            for (j, oi, S), c in pending:
                indices.extend([j] + [J + k for k in S])
                starts.append(len(indices))
            real_ids.extend(range(h.getNumCol(), h.getNumCol() + len(pending)))
            h.addCols(
                len(pending),
                np.zeros(len(pending)) if phase_one else np.array([c for _, c in pending]),
                np.zeros(len(pending)),
                np.full(len(pending), highspy.kHighsInf),
                len(indices),
                np.array(starts, dtype=np.int32),
                np.array(indices, dtype=np.int32),
                np.ones(len(indices)),
            )
            loaded = len(columns)
            h.setOptionValue(
                "time_limit",
                max(
                    0.001,
                    (
                        min(work.deadline, weak_deadline)
                        if checkpoint_score <= _real(best)
                        else work.deadline
                    )
                    - time.perf_counter(),
                ),
            )
            status = h.run()
            if (
                status == highspy.HighsStatus.kError
                and h.getModelStatus() == highspy.HighsModelStatus.kNotset
            ):
                # A different caller may already own HiGHS's global scheduler.
                # Borrow it for serial simplex without resetting or resizing it.
                h.setOptionValue("threads", 0)
                h.run()
            if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                if iteration == 0 and h.getModelStatus() == highspy.HighsModelStatus.kInfeasible:
                    artificial_ids = np.arange(h.getNumCol(), h.getNumCol() + J + K, dtype=np.int32)
                    h.changeColsCost(
                        len(real_ids), np.array(real_ids, dtype=np.int32), np.zeros(len(real_ids))
                    )
                    h.addCols(
                        J + K,
                        np.ones(J + K),
                        np.zeros(J + K),
                        np.full(J + K, highspy.kHighsInf),
                        J + K,
                        np.arange(J + K + 1, dtype=np.int32),
                        np.arange(J + K, dtype=np.int32),
                        np.ones(J + K),
                    )
                    phase_one = True
                    continue
                reason = "master-status"
                break
            sol = h.getSolution()
            if phase_one and sum(sol.col_value[i] for i in artificial_ids) <= 1e-7:
                h.changeColsBounds(J + K, artificial_ids, np.zeros(J + K), np.zeros(J + K))
                h.changeColsCost(
                    len(real_ids),
                    np.array(real_ids, dtype=np.int32),
                    np.array([c for _, c in columns]),
                )
                phase_one = False
                continue
            if phase_one:
                previous = len(columns)
                for j, b in enumerate(blocks):
                    for oi, o in enumerate(b.options):
                        selected = tuple(
                            k
                            for k in o.alpha
                            if sol.row_dual[J + k] > 0 or not structure.allowed(b.z[k], 0)
                        )
                        value = -sum(sol.row_dual[J + k] for k in selected)
                        work.charge(len(o.alpha))
                        if value < sol.row_dual[j] - 1e-7:
                            add(j, oi, selected)
                if len(columns) == previous:
                    reason = "phase-one-refusal"
                    break
                continue
            lam = sol.row_dual[J:]
            require(all(math.isfinite(v) for v in lam))
            prices = list(lam)
            real_values = [sol.col_value[i] for i in real_ids]
            positive = [columns[i][0] for i, v in enumerate(real_values) if v > 1e-7]
            if (
                len(positive) == J
                and all(abs(v - 1) < 1e-7 for v in real_values if v > 1e-7)
                and len({j for j, oi, S in positive}) == J
            ):
                patterns = [(oi, S) for j, oi, S in sorted(positive)]
            previous = len(columns)
            estimate = _real(structure.data.constant) + sum(lam)
            for j, b in enumerate(blocks):
                block_estimate = _real(b.closed[0]) if b.closed is not None else math.inf
                for oi, o in enumerate(b.options):
                    val, S = propose(j, oi, lam)
                    block_estimate = min(block_estimate, _real(val))
                    if _real(val) < sol.row_dual[j] - 1e-7:
                        add(j, oi, S)
                estimate += block_estimate
            # This ranking remains untrusted. Only the selected vector's exact
            # oracle certificate can be published after an incomplete master.
            if math.isfinite(estimate) and estimate > checkpoint_score:
                checkpoint = list(lam)
                checkpoint_score = estimate
            if iteration >= 63 and checkpoint_score <= _real(best):
                reason = "weak-progress"
                break
            if len(columns) == previous:
                reason = "converged"
                break
    except Refuse as exc:
        reason = str(exc)
    finally:
        work.deadline, work.max_visits = final_deadline, final_visits
    if reason != "converged":
        prices = checkpoint
    try:
        checked = structure.certify(prices)
    except Refuse as exc:
        reason = str(exc)
        checked = best
        prices = [0.0] * K
    if checked >= best:
        best = checked
    else:
        prices = [0.0] * K
    return (
        best,
        prices,
        patterns,
        {
            "stop": reason,
            "iterations": iteration + 1,
            "columns": len(columns),
            "phase_one": artificial_ids is not None,
        },
    )


def _incumbent_refusal(model, result, bound):
    """Why ``bound`` may not be published next to the host's incumbent, or None.

    The incumbent is rechecked by the native original-model verifier, a route
    the paid bound covers. An incumbent below the bound after that check is a
    contract failure and is reported, never hidden by capping the bound."""
    if result.objective is None:
        return None
    import numpy as np

    from discopt.validation.feasibility import verify_point

    try:
        point = np.array(
            [np.asarray(result.x[v.name], dtype=float).item() for v in model._variables]
        )
    except (KeyError, TypeError, ValueError):
        return "unchecked-incumbent"
    verdict = verify_point(model, point, with_objective=True)
    if not verdict.ok or verdict.objective is None:
        return "incumbent-fails-recheck"
    if min(float(verdict.objective), float(result.objective)) < bound:
        return "contract-failure: incumbent below paid bound"
    return None


def _known_beats(model, known, bound, epsilon=0):
    """Whether a known point may price below ``bound - epsilon``.

    The point of the model's last solve, read before the ordinary search replaced
    it, is a possible incumbent whether or not it is feasible. Pricing it may build
    an evaluator, possibly a JAX one that the binary64 checks refuse; whatever it
    attached to the model is removed again."""
    from discopt.solvers._publication import _drop_new_caches, starts_beat

    if not known:
        return False
    before = set(vars(model))
    try:
        return starts_beat(model, known, bound, epsilon=epsilon)
    finally:
        _drop_new_caches(model, before)


def _known_refusal(model, known, bound):
    """Why ``bound`` may not be published next to a known point, or None."""
    if _known_beats(model, known, bound):
        return "known point below paid bound"
    return None


def _retainable(result, bound):
    """Whether ``bound`` would replace the result's bound, before the guard."""
    if result.status not in (
        "time_limit",
        "node_limit",
        "feasible",
        "unknown",
        "no_feasible_point",
    ):
        return False
    previous = result.bound
    return not (
        result.bound_valid
        and previous is not None
        and math.isfinite(previous)
        and previous >= bound
    )


def retain_bound(result, bound):
    """Publish an independent proof without inventing an incumbent or a tree."""
    if not _retainable(result, bound):
        return False
    if result.objective is not None and (
        not math.isfinite(result.objective) or result.objective < bound
    ):
        return False
    from discopt.solvers._gap import reported_gap

    result._set_bound(bound, valid=True, source="root_relaxation")
    result.root_bound = bound
    result.gap = result.root_gap = reported_gap(result.objective, bound)
    result.gap_certified = False
    return True


def _potential(model):
    """A bounded pointer-only screen; no solve frame survives a refusal."""
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        FunctionCall,
        SumOverExpression,
        UnaryOp,
        Variable,
        VarType,
    )

    objective = getattr(model, "_objective", None)
    if objective is None:
        return False
    binary = False
    for count, var in enumerate(model._variables):
        if count >= 100_000:
            return False
        if var.var_type in (VarType.BINARY, VarType.INTEGER):
            binary = True
            break
    if not binary:
        return False
    pending = [objective.expression]
    visits = 0
    found = False
    while pending:
        visits += 1
        if visits > 100_000:
            return False
        node = pending.pop()
        kind = type(node)
        if kind in (Variable, Constant):
            continue
        if kind is BinaryOp and node.op in ("+", "-"):
            pending.extend((node.left, node.right))
        elif (
            kind is BinaryOp
            and node.op == "*"
            and (type(node.left) is Constant or type(node.right) is Constant)
        ):
            pending.append(node.right if type(node.left) is Constant else node.left)
        elif kind is UnaryOp and node.op == "neg":
            pending.append(node.operand)
        elif kind is SumOverExpression:
            if len(node.terms) + len(pending) + visits > 100_000:
                return False
            pending.extend(node.terms)
        elif kind is FunctionCall and node.func_name == "sqrt" and len(node.args) == 1:
            found = True
        else:
            return False
    return found


class _PreparedSolve:
    """One invocation only: no recognition or mutable model state is cached."""

    def __init__(self, args, kwargs):
        from discopt._relax import polar_pair
        from discopt.modeling.core import _SOLVE_DEPTH

        if polar_pair.AVAILABLE:
            # Before this feature's clock: polar-pair charges its own gate.
            polar_pair.begin(args[0])
        try:
            self.args, self.kwargs = args, kwargs
            self.started = time.perf_counter()
            self.nested = _SOLVE_DEPTH.get() > 0
            self.depth_token = _SOLVE_DEPTH.set(_SOLVE_DEPTH.get() + 1)
            self.call = None
            self.limit = None
            self.result = None
            self.exact = None  # binary64 exact-point certificate (statistics only)
            self.bound = None  # binary64 paid bound, published after an ordinary search
            self.known = []  # the points that are possible incumbents before the search
            self.applicable = False
            self.closed = False
            self.charged = False
            self.elapsed = 0.0
            from discopt import _dissection_layouts_entry

            if _dissection_layouts_entry.AVAILABLE:
                _dissection_layouts_entry.begin(args[0])
        except BaseException:
            # The caller never gets this object, so exit() will not close the scope.
            if hasattr(self, "depth_token"):
                _SOLVE_DEPTH.reset(self.depth_token)
            if polar_pair.AVAILABLE:
                polar_pair.end(args[0])
            raise

    def finish(self):
        from discopt.modeling.core import _PREWORK

        result = self.result
        acted = self.closed
        if not self.closed:
            if self.bound is not None and _retainable(result, self.bound):
                from discopt._relax import binary64

                started = time.perf_counter()
                # Again after the recheck, which may be what loads JAX.
                refusal = (
                    binary64.problem()
                    or _incumbent_refusal(self.args[0], result, self.bound)
                    or _known_refusal(self.args[0], self.known, self.bound)
                    or binary64.problem(self.args[0])
                )
                self.elapsed += time.perf_counter() - started
                if refusal is None:
                    acted = retain_bound(result, self.bound)
                else:
                    print(f"[facility-lagrangian] refused={refusal}", file=sys.stderr)
            if hasattr(result, "wall_time"):
                result.wall_time += self.elapsed
            if hasattr(result, "python_time"):
                result.python_time += self.elapsed
            if self.charged:
                _PREWORK.seconds += self.elapsed
        else:
            result.wall_time = result.python_time = self.elapsed
            _PREWORK.seconds = self.elapsed
        if self.exact is not None:
            if result.solver_stats is None:
                result.solver_stats = {}
            stats = result.solver_stats
            stats["facility-lagrangian/exact_lower"] = self.exact
            if self.bound is not None:
                stats["facility-lagrangian/paid_lower"] = self.bound
            if acted:
                # The bound this feature installed in the result.
                stats["facility-lagrangian/lower"] = result.bound
        print(
            f"[feature] name=facility-lagrangian applicable={int(self.applicable)} "
            f"acted={int(acted)} seconds={self.elapsed:.9f}",
            file=sys.stderr,
        )
        return result

    def exit(self):
        from discopt import _dissection_layouts_entry
        from discopt._relax import polar_pair
        from discopt.modeling.core import _SOLVE_DEPTH

        try:
            try:
                if not self.nested:
                    from discopt.solvers._publication import close_feature_bounds

                    close_feature_bounds(self.args[0])
            finally:
                if _dissection_layouts_entry.AVAILABLE:
                    _dissection_layouts_entry.end(self.args[0])
        finally:
            # The depth first: a failed polar marker write must not leave it set.
            _SOLVE_DEPTH.reset(self.depth_token)
            if polar_pair.AVAILABLE:
                polar_pair.end(self.args[0])


def _exact_optimum(structure, patterns, bound, call, absolute, start, known):
    """The exact-optimum exception of the numerical-safety chapter, or None.

    1. ``bound`` is the exact Lagrangian certificate for exactly feasible points.
    2. The witness satisfies every stored row and bound exactly, and its
       binary64 rounding passes the native original-model verifier.
    3. The native objective v of the stored witness, the exact witness value
       and the published bound lie within min(absolute gap tolerance, 1e-9) of
       the certificate, compared in exact arithmetic.
    4. The published pair passes the host's own gap test.
    5. The route runs before any search and refuses initial points and warm
       starts, so the only possible incumbent is the point of the model's last
       solve, ``known``; it refuses if that point may price below the
       certificate by more than the closing gap."""
    import numpy as np

    from discopt.modeling.core import SolveResult
    from discopt.solver import _gap_values_converged
    from discopt.solvers._gap import reported_gap
    from discopt.solvers._publication import recentred
    from discopt.validation.feasibility import verify_point

    model = call.arguments["self"]
    if recentred(model):
        return None
    rel = float(call.arguments.get("gap_tolerance", 1e-4))
    epsilon = min(Q(absolute), Q(1, 10**9))
    point, interval, submitted = structure.witness(patterns)
    if max(interval[1], submitted[1]) - bound > epsilon:
        return None
    model.validate()
    verdict = verify_point(model, np.array(list(map(float, point))), with_objective=True)
    structure.work.charge()
    if not (verdict.ok and verdict.objective is not None and math.isfinite(verdict.objective)):
        return None
    if _known_beats(model, known, bound, epsilon):
        return None
    from discopt._relax import binary64

    if binary64.problem(model) is not None:
        return None  # again: the check may have loaded JAX
    # Independently check that native objective evaluation agrees with the
    # captured original expression.
    magnitude = sum(
        (abs(c * Q(float(point[k]))) for k, c in structure.data.linear.items()),
        Q(0),
    )
    magnitude += sum(
        (q * root_box(eps + Q(float(point[k])))[1] for k, (q, eps) in structure.data.roots.items()),
        Q(0),
    )
    rounding = Q(100_000, 2**52) * max(Q(1), magnitude)
    native = Q(float(verdict.objective))
    require(submitted[0] - rounding <= native <= submitted[1] + rounding)
    objective = float(verdict.objective)
    lower = min(down(bound), objective)
    upper = max(interval[1], submitted[1], native)
    if upper - Q(lower) > epsilon or native < bound - epsilon:
        return None
    if not _gap_values_converged(objective, lower, rel, absolute):
        return None
    result = SolveResult(
        status="optimal",
        termination="optimal",
        algorithm_route="facility-lagrangian certificate",
        objective=objective,
        bound=lower,
        bound_valid=True,
        bound_source="root_relaxation",
        gap_certified=True,
        gap=reported_gap(objective, lower),
        root_bound=lower,
        x={v.name: np.asarray(float(point[k])) for k, v in enumerate(model._variables)},
        node_count=0,
        wall_time=time.perf_counter() - start,
        solver_stats={"facility-lagrangian/certified_gap": up(upper - Q(lower))},
    )
    result._model = model
    result._solve_options = dict(call.arguments)
    result._solve_options.pop("self", None)
    from discopt._evaluator_cache import solution_state_fingerprint

    result._problem_fingerprint = solution_state_fingerprint(model)
    model._last_solve_result = result
    return result


def _prepare(state):
    call = state.call
    model = call.arguments["self"]
    extra = call.arguments.get("kwargs", {})
    unsupported = (
        "lazy_constraints",
        "incumbent_callback",
        "node_callback",
        "cut_callback",
        "warm_start",
        "initial_solution",
        "initial_point",
        "decomposition",
        "decomposition_structure",
        "debug",
        "tuning",
    )
    if (
        any(call.arguments.get(k) is not None or extra.get(k) is not None for k in unsupported)
        or call.arguments.get("solver") is not None
        or extra.get("solver") is not None
        or call.arguments.get("threads", 1) != 1
        or call.arguments.get("stream", False)
        or call.arguments.get("sensitivity", False)
        or call.arguments.get("llm", False)
        or model._num_builder_constraint_rows()
    ):
        return
    try:
        limit = float(call.arguments["time_limit"])
        rel = float(call.arguments.get("gap_tolerance", 1e-4))
    except (TypeError, ValueError):
        return
    if not math.isfinite(limit) or limit < 0 or not math.isfinite(rel) or rel < 0:
        return
    from discopt.solver import _resolve_abs_gap_tolerance, solve_model_accepted_kwargs

    absolute = _resolve_abs_gap_tolerance(call.arguments.get("abs_gap_tolerance"))

    if set(extra) - set(solve_model_accepted_kwargs(None)):
        return
    state.call, state.limit = call, limit
    from discopt.solvers._publication import start_points

    # Initial points and warm starts are refused above; the last solve's point
    # remains, and the ordinary search replaces it.
    state.known = start_points(model=model)
    start = state.started
    work = Work(start + min(10.0, 0.2 * max(0.0, limit)))
    applicable = False
    master_seconds = 0.0
    master_started = None
    bound = None
    paid = None
    prices = None
    stats = {"stop": "structure"}
    result = None
    try:
        from discopt._relax import binary64

        # Every allowance and enclosure comparison assumes binary64 evaluation.
        reason = binary64.problem(model)
        if reason is not None:
            raise Refuse(reason)
        structure = Structure(capture(model, work), work)
        applicable = True
        prices = [0.0] * structure.K
        initial = structure.certify(prices)
        _real(initial)
        bound = initial
        master_started = time.perf_counter()
        best, prices, patterns, stats = master(structure, work)
        master_seconds = time.perf_counter() - master_started
        master_started = None
        _real(best)
        bound = max(bound, best)
        if patterns is not None:
            try:
                result = _exact_optimum(
                    structure, patterns, bound, call, absolute, start, state.known
                )
                if result is None:
                    stats["witness"] = "not-exact"
            except Refuse:
                stats["witness"] = "refused"
        if result is None:
            # Without the exact-optimum exception only a paid bound is published.
            try:
                profile = PaidProfile(structure)
                paid = max(profile.certify([0.0] * structure.K), profile.certify(prices))
                _real(paid)
            except Refuse as exc:
                stats["paid"] = str(exc)
                paid = None
    except Refuse as exc:
        stats["stop"] = str(exc)
    except MemoryError:
        structure = None
        stats["stop"] = "memory"
    if master_started is not None:
        master_seconds = time.perf_counter() - master_started
    # Publish binary64 values; a value that does not round to a finite one is
    # refused here rather than when the result is assembled.
    exact_lower = paid_lower = None
    try:
        if bound is not None:
            exact_lower = down(bound)
        if paid is not None:
            paid_lower = down(paid)
    except Refuse as exc:
        stats["paid"] = str(exc)
        if exact_lower is None:
            bound = None
    state.exact, state.bound = exact_lower, paid_lower
    state.result, state.applicable = result, applicable
    if bound is not None:
        print(f"[facility-lagrangian] master_seconds={master_seconds:.9f}", file=sys.stderr)
        published = paid_lower
        print(
            f"[facility-lagrangian] lower={published!r} exact={exact_lower!r} "
            f"prices={prices!r} stop={stats!r}",
            file=sys.stderr,
        )


def enabled_solve(original):
    """Replace the existing depth wrapper; never add a live ordinary-solve frame.

    Off selection returns the original callable before importing this module.
    On selection keeps that outer frame's locals, closure and stack footprint.
    All feature preparation returns before calling the unchanged ownership
    wrapper and solve body, including full-recognition and control refusals.
    """
    class Dispatch:
        def __init__(self):
            self.inner = original.__wrapped__
            self.signature = inspect.signature(original)

        def enter(self, model, args, kwargs):
            state = _PreparedSolve((model,) + args, kwargs)
            try:
                state.call = self.signature.bind(*state.args, **state.kwargs)
                state.call.apply_defaults()
                try:
                    limit = float(state.call.arguments["time_limit"])
                    if math.isfinite(limit) and limit >= 0:
                        state.limit = limit
                except (KeyError, TypeError, ValueError):
                    pass  # Preserve the ordinary entry's argument error.
                from discopt.solvers._publication import recentred

                if not state.nested and not recentred(model) and _potential(model):
                    _prepare(state)
                state.elapsed = time.perf_counter() - state.started
                state.closed = state.result is not None
                if state.limit is not None and state.exact is not None and not state.closed:
                    state.charged = True
                    state.call.arguments["time_limit"] = max(0.0, state.limit - state.elapsed)
                    state.args, state.kwargs = state.call.args, state.call.kwargs
                from discopt.modeling.core import _PREWORK

                # The ordinary body may return before starting its prework clock.
                _PREWORK.seconds = 0.0
                return state
            except BaseException:
                state.exit()
                raise

    dispatch = Dispatch()

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        token = dispatch.enter(self, args, kwargs)
        try:
            if token.result is None:
                token.result = dispatch.inner(*token.args, **token.kwargs)
            return token.finish()
        finally:
            token.exit()

    # CPython frame chunks depend on locals-plus and operand-stack slots, not
    # just frame count. Replacing the baseline's four-local depth wrapper must
    # preserve both. Padding unused stack capacity is safe; shrinking it is not.
    before, after = original.__code__, wrapper.__code__
    assert after.co_nlocals == before.co_nlocals
    assert len(after.co_freevars) == len(before.co_freevars)
    assert len(after.co_cellvars) == len(before.co_cellvars)
    assert after.co_stacksize <= before.co_stacksize
    wrapper.__code__ = after.replace(co_stacksize=before.co_stacksize)
    wrapper.__wrapped__ = original.__wrapped__
    return wrapper
