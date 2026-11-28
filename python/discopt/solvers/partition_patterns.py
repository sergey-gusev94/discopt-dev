"""Certified partition-pattern proof step and bound transport.

The source rows remain authoritative. The pool and cover search are private;
the native kernel returns only a bound on interruption, never a point.
Source-safe partial bounds reach the ordinary B&B root. All data
arithmetic uses the stored binary64 dyadics, with bounded exact integers.

The default-off entry is a completed step: it leaves no wrapper around ordinary
solves. Alias transport independently checks premises and objective units.
"""

from __future__ import annotations

import contextvars
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Model,
    ObjectiveSense,
    SolveResult,
    SumExpression,
    UnaryOp,
    Variable,
    VarType,
)


class Refusal(Exception):
    """No certificate; the source solve is still needed."""


class NumericalRefusal(Refusal):
    """A matched representation has an ambiguous final row test."""


# The Rust fractional-part test subtracts twice near one (x - floor(x)
# and 1 - tolerance). Each can round by up to 2**-54 on the binary box.
_PUBLICATION_DISPLACEMENT = Q(1e-5) + Q(1, 2**53)


class Budget:
    def __init__(self, seconds):
        self.start = time.perf_counter()
        self.deadline = self.start + min(30.0, max(0.0, seconds) / 2)
        self.work = 0
        self.validation_work = 0

    def check(self):
        if time.perf_counter() >= self.deadline:
            raise Refusal("deadline")

    def tick(self, amount=1):
        self.work += amount
        if self.work > 200_000 or time.perf_counter() >= self.deadline:
            raise Refusal("capture budget")

    def validate_tick(self):
        self.validation_work += 1
        if self.validation_work > 200_000 or time.perf_counter() >= self.deadline:
            raise Refusal("program validation budget")


def checked(q):
    if max(q.numerator.bit_length(), q.denominator.bit_length()) > 126:
        raise Refusal("coefficient range")
    return q


def scalar(x):
    a = np.asarray(x)
    if a.size != 1 or not math.isfinite(float(a.reshape(-1)[0])):
        raise Refusal("nonscalar or nonfinite source")
    return Q(float(a.reshape(-1)[0]))


def _program_range(root, owned, budget):
    # Bound every intermediate of the actual scalar source program, including
    # children later multiplied by zero. This prevents hidden overflow or
    # underflow from invalidating the forward-error contract.
    values = {}
    active = set()
    pending = [(root, False)]
    while pending:
        node, leaving = pending.pop()
        key = id(node)
        if not leaving:
            budget.validate_tick()
            if key in active:
                raise Refusal("cyclic source")
            if key in values:
                continue
            active.add(key)
            if type(node) in (Constant, Variable):
                children = ()
            elif type(node) is UnaryOp and node.op == "neg":
                children = (node.operand,)
            elif type(node) is SumExpression and node.axis is None:
                children = (node.operand,)
            elif type(node) is BinaryOp and node.op in ("+", "-", "*", "/", "**"):
                children = (node.left, node.right)
            else:
                raise Refusal("source atom")
            pending.append((node, True))
            pending.extend((c, False) for c in reversed(children))
            continue
        if type(node) is Constant:
            v = abs(checked(scalar(node.value)))
        elif type(node) is Variable:
            if key not in owned:
                raise Refusal("foreign variable")
            # A simple rational upper bound keeps intermediate range checks
            # within the bit budget even after squaring.
            v = Q(100_000, 99_999)
        elif type(node) in (UnaryOp, SumExpression):
            v = values[id(node.operand)]
        else:
            a, b = values[id(node.left)], values[id(node.right)]
            if node.op in ("+", "-"):
                v = a + b
            elif node.op == "*":
                v = a * b
            elif node.op == "/" and type(node.right) is Constant and b:
                v = a / b
            elif (
                node.op == "**"
                and type(node.right) is Constant
                and scalar(node.right.value) in (1, 2)
            ):
                v = a ** int(scalar(node.right.value))
            else:
                raise Refusal("source operator")
        values[key] = checked(v)
        active.remove(key)
    return values[id(root)]


def polynomial(root, owned, budget, carrier=None):
    """Expand a validated scalar sum/product program; retain raw error magnitudes.

    Monomials retain degrees before idempotence for sensitivity and roundoff.
    Every source reference is charged, including shared references.
    """
    _program_range(root, owned, budget)
    terms = [(Q(1), (), (root,))]
    result = {}
    magnitude = sensitivity = Q(0)
    visits = 0
    while terms:
        c, monomial, factors = terms.pop()
        while factors:
            budget.tick()
            visits += 1
            node, factors = factors[-1], factors[:-1]
            if type(node) is Constant:
                c = checked(c * scalar(node.value))
            elif type(node) is Variable and id(node) in owned:
                monomial += (owned[id(node)],)
                if len(monomial) > 2:
                    raise Refusal("degree")
            elif type(node) is UnaryOp and node.op == "neg":
                c = -c
                factors += (node.operand,)
            elif type(node) is SumExpression and node.axis is None:
                factors += (node.operand,)
            elif type(node) is BinaryOp:
                if node.op in ("+", "-"):
                    terms.append((c if node.op == "+" else -c, monomial, factors + (node.right,)))
                    factors += (node.left,)
                elif node.op == "*":
                    factors += (node.left, node.right)
                elif node.op == "/" and type(node.right) is Constant and scalar(node.right.value):
                    c = checked(c / scalar(node.right.value))
                    factors += (node.left,)
                elif (
                    node.op == "**"
                    and type(node.right) is Constant
                    and scalar(node.right.value) in (1, 2)
                ):
                    factors += (node.left,) * int(scalar(node.right.value))
                else:
                    raise Refusal("source operator")
            else:
                raise Refusal("source atom")
        if carrier is not None and carrier in monomial and len(monomial) > 1:
            raise Refusal("raw carrier product")
        if carrier is not None and monomial.count(carrier) > 1:
            raise Refusal("nonlinear carrier")
        key = tuple(sorted(set(monomial)))
        result[key] = checked(result.get(key, Q(0)) + c)
        magnitude += abs(c)
        sensitivity += abs(c) * len(monomial)
    result = {m: c for m, c in result.items() if c}
    return result, (magnitude, sensitivity, visits)


def allowance(raw, eta):
    m, h, visits = raw
    # Every admitted operation is a scalar binary64 sum/product/division by a
    # constant; degree <=2 and visits bounds every evaluation path's length.
    u = Q(1, 2**53)
    k = 4 * visits + 16
    if k * u >= 1:
        raise Refusal("evaluation range")
    m *= (1 + eta) ** 2
    h *= 1 + eta
    phi = k * u / (1 - k * u) * m
    tau = max(Q(1e-4), Q(1, 10**6) * max(1, h * (1 + eta)) / (1 - Q(1, 10**6)))
    return 2 * (tau + phi + eta * h)


def evaluate(poly, ones):
    return sum(c for m, c in poly.items() if all(v in ones for v in m))


def carrier_occurrences(root, carrier, budget):
    """Count raw uses, including uses later canceled or multiplied by zero."""
    pending = [root]
    count = 0
    while pending:
        budget.validate_tick()
        node = pending.pop()
        if node is carrier:
            count += 1
        elif type(node) is BinaryOp:
            pending.extend((node.left, node.right))
        elif type(node) in (UnaryOp, SumExpression):
            pending.append(node.operand)
    return count


def _constraint_body(row):
    """Reject non-algebraic stores before inspecting an expression body."""
    if type(row) is not Constraint or row.rhs != 0 or row.sense not in ("<=", ">=", "=="):
        raise Refusal("row side")
    return row.body


def source(model, budget, stats=None):
    if type(model) is not Model:
        raise Refusal("model type")
    for attr in (
        "_parameters",
        "_builder_linear_blocks",
        "_builder_linear_objective",
        "_builder_quadratic_objective",
        "_complementarities",
        "_gdp_factory_disjunctions",
        "_gdp_factory_disjuncts",
        "_atan2_preconditions",
        "_piecewise_domains",
    ):
        if getattr(model, attr, None):
            raise Refusal("unsupported source store")
    variables = list(model._variables)
    if not variables or model._objective is None or getattr(model, "_builder", None) is not None:
        raise Refusal("source ownership")
    fixed = {}
    carrier = None
    for i, v in enumerate(variables):
        budget.tick()
        if v.size != 1:
            raise Refusal("vector variables")
        lo, hi = float(np.asarray(v.lb).reshape(-1)[0]), float(np.asarray(v.ub).reshape(-1)[0])
        if (
            v.var_type in (VarType.BINARY, VarType.INTEGER)
            and lo in (0, 1)
            and hi in (0, 1)
            and lo <= hi
        ):
            if lo == hi:
                fixed[i] = int(lo)
        else:
            # A free scalar objective carrier is the sole continuous exception.
            if (
                carrier is not None
                or v.var_type != VarType.CONTINUOUS
                or not (np.isneginf(v.lb).all() and np.isposinf(v.ub).all())
            ):
                raise Refusal("domain")
            carrier = i
    if stats is not None:
        stats["domain_passed"] = True
    owned = {id(v): i for i, v in enumerate(variables)}
    # SOS, indicator and logical rows share this store with algebraic rows.
    # Validate the whole store before the raw-carrier ownership pass.
    for row in model._constraints:
        budget.tick()
        _constraint_body(row)
    rawowners = []
    if carrier is not None:
        variable = variables[carrier]
        if carrier_occurrences(model._objective.expression, variable, budget) != 1:
            raise Refusal("raw carrier objective ownership")
        for j, row in enumerate(model._constraints):
            uses = carrier_occurrences(row.body, variable, budget)
            if uses:
                if uses != 1:
                    raise Refusal("raw carrier row ownership")
                rawowners.append(j)
        if len(rawowners) != 1:
            raise Refusal("raw carrier row ownership")
    obj, objraw = polynomial(model._objective.expression, owned, budget, carrier)
    sign = 1 if model._objective.sense == ObjectiveSense.MINIMIZE else -1
    obj = {m: sign * c for m, c in obj.items()}
    original = []
    for row in model._constraints:
        p, raw = polynomial(row.body, owned, budget, carrier)
        original.append((p, row.sense, raw))
    binary_obj = obj
    carrier_lift = None
    if carrier is not None:
        a = obj.get((carrier,), 0)
        owners = [j for j, (p, _, _) in enumerate(original) if any(carrier in m for m in p)]
        if owners != rawowners:
            raise Refusal("raw carrier cancellation")
        if a == 0 or len(owners) != 1 or any(carrier in m and m != (carrier,) for m in obj):
            raise Refusal("carrier ownership")
        j = owners[0]
        p, sense, raw = original[j]
        b = p.get((carrier,), 0)
        if (
            not b
            or any(carrier in m and m != (carrier,) for m in p)
            or (sense == "<=" and a * b >= 0)
            or (sense == ">=" and a * b <= 0)
        ):
            raise Refusal("carrier direction")
        carrier_lift = {m: -c / b for m, c in p.items() if carrier not in m}
        binary_obj = {m: c for m, c in obj.items() if carrier not in m}
        for m, c in carrier_lift.items():
            binary_obj[m] = checked(binary_obj.get(m, 0) + a * c)
    rows = []
    margins = []
    for j, (p, sense, raw) in enumerate(original):
        if carrier is not None and j == owners[0]:
            continue
        af, ap = allowance(raw, Q(0)), allowance(raw, _PUBLICATION_DISPLACEMENT)
        if sense in ("<=", "=="):
            rows.append(p)
            margins.append((af, ap))
        if sense in (">=", "=="):
            rows.append({m: -c for m, c in p.items()})
            margins.append((af, ap))
    for i, value in fixed.items():
        rows.append({(i,): Q(1 if value == 0 else -1), (): Q(-value if value else 0)})
        margins.append((Q(1, 1000), Q(1, 1000)))
    return variables, binary_obj, rows, margins, original, obj, sign, carrier, carrier_lift, objraw


def pair_representation(nv, rows, budget=None):
    n = math.isqrt(2 * nv) + 1
    if n * (n - 1) // 2 != nv or n < 3 or n > 63:
        raise Refusal("pair cardinality")
    metric = {}
    for j, p in enumerate(rows):
        if budget is not None and j % 256 == 0:
            budget.check()
        nonconstant = {m[0]: c for m, c in p.items() if len(m) == 1}
        if len(p) == 3 and len(nonconstant) == 3 and sorted(nonconstant.values()) == [-1, -1, 1]:
            key = frozenset(nonconstant)
            metric.setdefault(key, {}).setdefault(
                next(v for v, c in nonconstant.items() if c == 1), []
            ).append(j)
    triples = [t for t, orientations in metric.items() if len(orientations) == 3]
    if len(triples) != math.comb(n, 3):
        raise Refusal("triangle orientations")
    adj = [set() for _ in range(nv)]
    for t in triples:
        for a, b in combinations(t, 2):
            adj[a].add(b)
            adj[b].add(a)
    # Recover endpoint stars as maximal cliques in a complete graph's line graph.
    # With >=5 endpoints the unique large clique is exposed by each adjacent pair.
    stars = set()
    if n >= 5:
        for t in triples:
            if budget is not None:
                budget.check()
            for a, b in combinations(t, 2):
                c = next(v for v in t if v not in (a, b))
                candidate = frozenset(({a, b} | (adj[a] & adj[b])) - {c})
                if len(candidate) == n - 1 and all(
                    v in adj[u] for u, v in combinations(candidate, 2)
                ):
                    stars.add(candidate)
        if len(stars) != n:
            raise Refusal("endpoint reconstruction")
        ends = {}
        for u, star in enumerate(sorted(stars, key=lambda s: tuple(sorted(s)))):
            for v in star:
                ends.setdefault(v, []).append(u)
        if any(len(e) != 2 for e in ends.values()) or len(ends) != nv:
            raise Refusal("pair bijection")
    else:
        # Tiny line-graph ambiguity: propose every endpoint labelling, then certify.
        from itertools import permutations

        canonical = list(combinations(range(n), 2))
        ends = None
        for perm in permutations(range(nv)):
            proposal = dict(zip(perm, canonical))
            implied = {
                frozenset(v for v, e in proposal.items() if set(e) <= set(t))
                for t in combinations(range(n), 3)
            }
            if implied == set(triples):
                ends = proposal
                break
        if ends is None:
            raise Refusal("small pair reconstruction")
    edge = {tuple(e): v for v, e in ends.items()}
    if set(edge) != set(combinations(range(n), 2)):
        raise Refusal("pair coverage")
    required = set()
    for a, b, c in combinations(range(n), 3):
        t = frozenset((edge[a, b], edge[a, c], edge[b, c]))
        if t not in metric or len(metric[t]) != 3:
            raise Refusal("triangle certificate")
        required.update(j for indices in metric[t].values() for j in indices)
    owners = {}
    for j, p in enumerate(rows):
        if budget is not None and j % 256 == 0:
            budget.check()
        if j in required:
            continue
        centre = set(range(n))
        for m in p:
            for v in m:
                centre.intersection_update(ends[v])
        if not centre:
            raise Refusal("nonstar row")
        owners[j] = min(centre)
    return n, ends, owners, required


def substitute(poly, maps):
    out = {}
    for m, c in poly.items():
        terms = {(): c}
        for v in m:
            temp = {}
            for a, x in terms.items():
                for b, y in maps[v].items():
                    key = tuple(sorted(set(a + b)))
                    temp[key] = checked(temp.get(key, 0) + x * y)
            terms = temp
        for m, c in terms.items():
            out[m] = checked(out.get(m, 0) + c)
    return {m: c for m, c in out.items() if c}


def block_representation(nv, obj, rows, budget=None):
    # Linking equalities are detected from their explicitly captured opposite sides.
    linking = []
    used = set()
    opposite = {tuple(sorted(p.items())): j for j, p in enumerate(rows)}
    for j, p in enumerate(rows):
        if budget is not None:
            budget.check()
        if p.get(()) != -1 or any(len(m) != 1 or c != 1 for m, c in p.items() if m):
            continue
        k = opposite.get(tuple(sorted((m, -c) for m, c in p.items())))
        if k is not None:
            linking.append(set(m[0] for m in p if m))
            used.update((j, k))
    if len(linking) > 63:
        raise Refusal("cover storage")
    if not linking:
        raise Refusal("no linking equalities")
    parent = list(range(nv))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(vs):
        if vs:
            first = min(vs)
            for v in vs:
                parent[find(v)] = find(first)

    for j, p in enumerate(rows):
        if budget is not None and j % 256 == 0:
            budget.check()
        if j not in used:
            join({v for m in p for v in m})
    for m in obj:
        join(set(m))
    blocks = {}
    for v in range(nv):
        blocks.setdefault(find(v), set()).add(v)
    blocks = list(blocks.values())
    private = [[] for _ in blocks]
    owner = {v: b for b, block in enumerate(blocks) for v in block}
    for j, p in enumerate(rows):
        if budget is not None and j % 256 == 0:
            budget.check()
        if j not in used:
            vs = {v for m in p for v in m}
            if not vs:
                if p.get((), 0) > 0:
                    raise Refusal("constant contradiction")
                continue
            private[owner[min(vs)]].append(j)
    for block, jj in zip(blocks, private):
        if budget is not None:
            budget.check()
        if len(block) > 1 and not jj:
            raise Refusal("row-free label block")
        if any(len(block & r) > 1 for r in linking):
            raise Refusal("linking row meets block twice")
    return blocks, private, linking, used


def integers(poly, n, denominator):
    a, q = [0] * n, [[0] * n for _ in range(n)]
    constant = 0
    for m, c in poly.items():
        v = checked(c * denominator)
        if v.denominator != 1:
            raise Refusal("integer conversion")
        v = int(v)
        if len(m) == 0:
            constant = v
        elif len(m) == 1:
            a[m[0]] = v
        else:
            q[m[0]][m[1]] = q[m[1]][m[0]] = v
    return constant, a, q


def attempt(
    model,
    seconds,
    *,
    stats=None,
    scan_only=False,
    search_limit=200_000_000,
    gap_tolerance=1e-4,
    abs_gap_tolerance=None,
):
    """A proved optimum, a bound certificate, or a refusal.

    The caller's gap tolerances decide publication as a proved optimum
    (:func:`discopt.solvers._publication.exact_optimum`). The caller admits no
    start point; the model's last solve, if any, is compared.
    """
    if stats is None:
        stats = {}
    from discopt._rust import PartitionPool

    budget = Budget(seconds)
    variables, obj, rows, margins, original, source_obj, sign, carrier, lift, _ = source(
        model, budget, stats
    )
    binaries = [i for i in range(len(variables)) if i != carrier]
    # Source extraction uses original indices. Compact them for recognition.
    compact = {v: i for i, v in enumerate(binaries)}
    maps = {v: {(i,): Q(1)} for v, i in compact.items()}
    obj = substitute(obj, maps)
    rows = [substitute(p, maps) for p in rows]
    kappa = obj.pop((), Q(0))
    denominator = math.lcm(*(c.denominator for c in obj.values())) if obj else 1
    groups = []
    publication_ok = True
    try:
        n, ends, owners, structural = pair_representation(len(binaries), rows, budget)
        publication_ok = all(margins[j][1] < 1 for j in structural)
        # Each star row becomes a polynomial in membership. With its owner in
        # the cluster, a missing endpoint variable is identically separated.
        transformed = []
        for j, u in owners.items():
            mapping = {}
            for v, endpoints in ends.items():
                if u not in endpoints:
                    continue
                w = next(w for w in endpoints if w != u)
                mapping[v] = {(): Q(1), (w,): Q(-1)}
            p = substitute(rows[j], mapping)
            transformed.append((1 << u, p, margins[j]))
        cost = {}
        for m, c in obj.items():
            centre = set(range(n))
            for v in m:
                centre.intersection_update(ends[v])
            if not centre:
                raise Refusal("objective privacy")
            if len(m) == 1:
                u, v = ends[m[0]]
                for key, val in [((u,), c / 2), ((v,), c / 2), (tuple(sorted((u, v))), -c)]:
                    cost[key] = cost.get(key, 0) + val
            else:
                u = min(centre)
                mapping = {v: {(): Q(1), (next(w for w in ends[v] if w != u),): Q(-1)} for v in m}
                p = substitute({m: c}, mapping)
                for key, val in p.items():
                    kk = tuple(sorted(set(key + (u,))))
                    if len(kk) > 3:
                        raise Refusal("part cost degree")
                    cost[kk] = cost.get(kk, 0) + val
        stats.update(applicable=True, kind="P")
        if not scan_only and any(margins[j][0] >= 1 for j in structural):
            raise NumericalRefusal("ambiguous triangle")
        groups.append((list(range(n)), [1 << i for i in range(n)], 0, 0, cost, transformed, True))
        kind = "P"
        back = ends
    except NumericalRefusal:
        stats.update(applicable=True, kind="P")
        raise
    except Refusal:
        blocks, private, linking, structural = block_representation(
            len(binaries), obj, rows, budget
        )
        stats.update(applicable=True, kind="E")
        publication_ok = all(margins[j][1] < 1 for j in structural)
        if not scan_only and any(margins[j][0] >= 1 for j in structural):
            raise Refusal("ambiguous linking row")
        linked = set().union(*linking)
        switches_by_block = []
        for block, jj in zip(blocks, private):
            budget.check()
            if len(block) > 63:
                raise Refusal("local pattern storage")
            keys = {tuple(sorted(rows[j].items())) for j in jj}
            switches = [
                sw
                for sw in sorted(block & linked)
                if all(
                    v == sw or tuple(sorted({(v,): Q(1), (sw,): Q(-1)}.items())) in keys
                    for v in block
                )
                and all(evaluate(rows[j], set()) <= 0 for j in jj)
            ]
            switches_by_block.append(switches[0] if switches else None)
        cover_size = len(linking) + sum(sw is None for sw in switches_by_block)
        if cover_size > 63:
            raise Refusal("cover storage")
        n = len(linking)
        back = []
        for block, jj, sw in zip(blocks, private, switches_by_block):
            budget.check()
            vs = sorted(block)
            mapping = {v: {(i,): Q(1)} for i, v in enumerate(vs)}
            transformed = [(0, substitute(rows[j], mapping), margins[j]) for j in jj]
            if sw is not None:
                switch_rows = [
                    j for v in vs if v != sw for j in jj if rows[j] == {(v,): Q(1), (sw,): Q(-1)}
                ]
                if not scan_only and any(margins[j][0] >= 1 for j in switch_rows):
                    raise Refusal("ambiguous switch")
                publication_ok &= all(margins[j][1] < 1 for j in switch_rows)
            if sw is not None:
                vs = [sw] + [v for v in vs if v != sw]
                mapping = {v: {(i,): Q(1)} for i, v in enumerate(vs)}
                transformed = [(0, substitute(rows[j], mapping), margins[j]) for j in jj]
            supports = [sum(1 << i for i, row in enumerate(linking) if v in row) for v in vs]
            extra = 0 if sw is not None else 1 << n
            if extra:
                n += 1
            cost = substitute({m: c for m, c in obj.items() if m and m[0] in block}, mapping)
            groups.append(
                (vs, supports, int(sw is not None), extra, cost, transformed, sw is not None)
            )
            back.append(vs)
        kind = "E"
    stats.update(applicable=True, kind=kind)
    if scan_only:
        return kind
    # All group costs share a common exact scale, including the P half costs.
    denominator = math.lcm(denominator, *(c.denominator for g in groups for c in g[4].values()))
    if sum(len(g[0]) ** 2 * (1 + len(g[5])) for g in groups) > 2_000_000:
        raise Refusal("dense row storage")
    remaining = budget.deadline - time.perf_counter()
    reserve = min(3.0, max(0.001, remaining / 10))
    if remaining <= reserve:
        raise Refusal("certification reserve")
    pool = PartitionPool(n, remaining - reserve)
    offsets = []
    enumeration_seconds = 0.0
    for vs, supports, fixed, extra, cost, transformed, omit in groups:
        if time.perf_counter() >= budget.deadline:
            raise Refusal("row conversion deadline")
        offsets.append(pool.summary()[0])
        native_rows = []
        for owner, p, (af, ap) in transformed:
            den = math.lcm(*(c.denominator for c in p.values())) if p else 1
            c, a, q = integers(p, len(vs), den)
            # The residual is integer in this row's scale. r > A is exactly
            # r > floor(A), including the strict equality/ambiguity boundary.
            native_rows.append((owner, c, a, q, math.floor(af * den), math.floor(ap * den)))
        quadratic = {m: c for m, c in cost.items() if len(m) <= 2}
        native_objective = integers(quadratic, len(vs), denominator)
        enumeration_started = time.perf_counter()
        pool.group(supports, fixed, extra, native_objective, native_rows, omit)
        cubics = [
            (sum(1 << i for i in m), int(checked(c * denominator)))
            for m, c in cost.items()
            if len(m) == 3
        ]
        if cubics:
            pool.add_cubic_costs(offsets[-1], cubics)
        enumeration_seconds += time.perf_counter() - enumeration_started
    summary = pool.summary()
    stats.update(columns=summary[0], enumeration_seconds=enumeration_seconds)
    if not summary[3]:
        raise Refusal("ambiguous final exclusion")
    proposals = []
    # LP output proposes multipliers only; prove() corrects them over every column.
    remaining = budget.deadline - time.perf_counter()
    proposal_seconds = min(7.5, max(0.0, remaining) / 4)
    proposal_until = time.perf_counter() + proposal_seconds
    if remaining > 0.01:
        try:
            rr, cc, costs = pool.matrix()
        except ValueError as e:
            if "LP storage" not in str(e):
                raise
        else:
            from scipy.optimize import linprog
            from scipy.sparse import csc_matrix

            matrix = csc_matrix((np.ones(len(rr)), (rr, cc)), shape=(n, len(costs)))
            import warnings

            from scipy.optimize import OptimizeWarning

            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Unrecognized options detected:.*threads.*",
                    category=OptimizeWarning,
                )
                lp = linprog(
                    costs,
                    A_eq=matrix,
                    b_eq=np.ones(n),
                    bounds=(0, None),
                    method="highs",
                    options={"time_limit": proposal_seconds, "threads": 1},
                )
            if lp.eqlin.marginals is not None and np.isfinite(lp.eqlin.marginals).all():
                proposals.append([round(float(v)) for v in lp.eqlin.marginals])
    proposals.append(pool.ascent(max(0.0, proposal_until - time.perf_counter())))
    search_started = time.perf_counter()
    complete, bound, winner, scans = pool.prove(proposals, search_limit)
    stats.update(search_scans=scans, search_seconds=time.perf_counter() - search_started)
    if not complete:
        if not publication_ok or not summary[4] or carrier is not None:
            raise Refusal("partial publication not certified")
        full_objective = dict(obj)
        full_objective[()] = kappa
        return BoundCertificate(
            kappa + Q(bound, denominator * 65536),
            tuple(v.name for v in variables),
            tuple(
                (_row_key(p, sense), allowance(raw, _PUBLICATION_DISPLACEMENT))
                for p, sense, raw in original
            ),
            full_objective,
            sign,
            budget.deadline,
            "bound-target" if pool.bound_from_target() else "bound-L",
            tuple(
                (i, int(scalar(v.lb)))
                for i, v in enumerate(variables)
                if scalar(v.lb) == scalar(v.ub)
            ),
        )
    selected = pool.winners(winner)
    ones = set()
    if kind == "P":
        labels = {
            v: j for j, (cover, _, _) in enumerate(selected) for v in range(n) if cover >> v & 1
        }
        ones = {v for v, (a, b) in back.items() if labels[a] != labels[b]}
    else:
        import bisect

        for index, (_, pattern, _) in zip(winner, selected):
            b = bisect.bisect_right(offsets, index) - 1
            ones.update(v for i, v in enumerate(back[b]) if pattern >> i & 1)
    original_ones = {binaries[i] for i in ones}
    values = [Q(int(i in original_ones)) for i in range(len(variables))]
    if carrier is not None:
        values[carrier] = evaluate(lift, original_ones)
        if Q(float(values[carrier])) != values[carrier]:
            raise Refusal("nonrepresentable carrier lift")
    for p, sense, _ in original:
        value = sum(c * math.prod(values[v] for v in m) for m, c in p.items())
        if (
            (sense == "<=" and value > 0)
            or (sense == ">=" and value < 0)
            or (sense == "==" and value != 0)
        ):
            raise Refusal("winner source row")
    exact_obj = sum(c * math.prod(values[v] for v in m) for m, c in source_obj.items())
    if exact_obj != kappa + Q(bound, denominator * 65536):
        raise Refusal("objective identity")
    from discopt.solvers._gap import reported_gap
    from discopt.solvers._publication import exact_optimum, start_points

    value = float(sign * exact_obj)
    if Q(value) != sign * exact_obj:
        raise Refusal("nonrepresentable objective")
    published = exact_optimum(
        model,
        [float(v) for v in values],
        value,
        stored=(sign * exact_obj, sign * exact_obj),  # the floats equal the exact point
        gap_tolerance=gap_tolerance,
        abs_gap_tolerance=abs_gap_tolerance,
        starts=start_points(None, None, model),
    )
    if published is None:
        raise Refusal("publication as a proved optimum")
    objective, bound = published
    if time.perf_counter() >= budget.deadline:
        raise Refusal("verification deadline")
    return SolveResult(
        status="optimal",
        objective=objective,
        bound=bound,
        gap=reported_gap(objective, bound),
        x={v.name: np.array(float(x)).reshape(v.shape) for v, x in zip(variables, values)},
        wall_time=time.perf_counter() - budget.start,
        node_count=0,
        gap_certified=True,
        bound_valid=True,
        bound_source="exact_search",
        algorithm_route="partition-patterns",
        solver_stats={
            "partitionpatterns/columns": summary[0],
            "partitionpatterns/search_scans": scans,
            "partitionpatterns/enumeration_seconds": enumeration_seconds,
            "partitionpatterns/search_seconds": stats["search_seconds"],
        },
        termination="gap",
    )


def _row_key(poly, sense):
    return sense, tuple(sorted(poly.items()))


@dataclass(frozen=True)
class BoundCertificate:
    exact: Q
    names: tuple
    rows: tuple
    objective: dict
    sign: int
    deadline: float = math.inf
    origin: str = "bound-L"
    fixings: tuple = ()


def _alias_maps(variables, original):
    """Certify unit binary identities independently of the alias proposal."""
    n = len(variables)
    parent = list(range(n))
    parity = [0] * n
    fixed = {}

    def find(i):
        if parent[i] != i:
            r, p = find(parent[i])
            parity[i] ^= p
            parent[i] = r
        return parent[i], parity[i]

    for i, v in enumerate(variables):
        if scalar(v.lb) == scalar(v.ub):
            fixed[i] = int(scalar(v.lb))
    for p, sense, raw in original:
        if (
            sense != "=="
            or any(len(m) > 1 for m in p)
            or allowance(raw, _PUBLICATION_DISPLACEMENT) >= 1
        ):
            continue
        terms = [(m[0], c) for m, c in p.items() if m]
        c = p.get((), Q(0))
        if len(terms) == 1:
            i, a = terms[0]
            if a not in (-1, 1) or -c / a not in (0, 1):
                continue
            r, b = find(i)
            value = int(-c / a) ^ b
            if r in fixed and fixed[r] != value:
                raise Refusal("conflicting identities")
            fixed[r] = value
        elif len(terms) == 2:
            (i, a), (j, b) = terms
            if a not in (-1, 1) or b not in (-1, 1):
                continue
            same = a == -b and c == 0
            opposite = a == b and c == -a
            if not (same or opposite):
                continue
            ri, pi = find(i)
            rj, pj = find(j)
            bit = int(opposite) ^ pi ^ pj
            if ri == rj:
                if bit:
                    raise Refusal("conflicting identities")
                continue
            if ri > rj:
                ri, rj = rj, ri
            if rj in fixed:
                value = fixed.pop(rj) ^ bit
                if ri in fixed and fixed[ri] != value:
                    raise Refusal("conflicting identities")
                fixed[ri] = value
            parent[rj] = ri
            parity[rj] = bit
    maps = {}
    for i in range(n):
        r, b = find(i)
        maps[i] = (
            {(): Q(fixed[r] ^ b)} if r in fixed else {(): Q(1), (r,): Q(-1)} if b else {(r,): Q(1)}
        )
    return maps


def _down(q):
    value = float(q)
    if not math.isfinite(value) or abs(value) >= 1e18:
        raise Refusal("bound range")
    if Q(value) > q:
        value = math.nextafter(value, -math.inf)
    return value


def transported_bound(model, certificate):
    """Map a full-objective certificate through independently checked unit aliases.

    Premise rows must retain their rounded polynomials and stay within their
    certified publication allowances. Unit identities hold at rounded binaries,
    where quotient objectives must coincide. The live objective gets its own
    near-integral allowance.
    """
    budget = Budget(4.0)
    budget.deadline = min(budget.deadline, certificate.deadline)
    budget.check()
    variables, obj, _, _, original, _, sign, carrier, _, objective_raw = source(model, budget)
    if (
        carrier is not None
        or sign != certificate.sign
        or tuple(v.name for v in variables) != certificate.names
    ):
        raise Refusal("bound coordinate or sense mapping")
    for i, value in certificate.fixings:
        if scalar(variables[i].lb) != value or scalar(variables[i].ub) != value:
            raise Refusal("bound fixing changed")
    certified = defaultdict(list)
    for key, row_allowance in certificate.rows:
        certified[key].append(row_allowance)
    available = defaultdict(list)
    for p, sense, raw in original:
        key = _row_key(p, sense)
        if key in certified:
            available[key].append(allowance(raw, _PUBLICATION_DISPLACEMENT))
    for key, bounds in certified.items():
        live = available[key]
        if len(live) != len(bounds) or max(live) > min(bounds):
            raise Refusal("bound premises changed")
    maps = _alias_maps(variables, original)
    if substitute(certificate.objective, maps) != substitute(obj, maps):
        raise Refusal("bound objective mapping")
    # Charge the unreduced objective of this model. The quotient identity
    # holds at rounded binaries, where idempotence and cancellation are valid.
    magnitude, sensitivity, visits = objective_raw
    eta = _PUBLICATION_DISPLACEMENT
    ku = Q(4 * visits + 16, 2**53)
    if ku >= 1:
        raise Refusal("objective evaluation allowance")
    safe = (
        certificate.exact
        - eta * sensitivity * (1 + eta)
        - ku / (1 - ku) * magnitude * (1 + eta) ** 2
    )
    return _down(safe)


_SEARCH_LIMIT = 200_000_000
_BINDING = "_partition_pattern_certificate"
_ACTIVE_REQUEST = contextvars.ContextVar("partition_patterns_request", default=None)


class _PartialBoundUse:
    def __init__(self, starts):
        self.starts = starts
        self.seeds = []
        self.unseeded = False

    def __deepcopy__(self, memo):
        # An alias clone remaps its own bound but belongs to the same solve.
        # Keep the seed tokens shared and leave the live trees out of the copy.
        return self


def _emit(state):
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") != "1":
        return
    print(
        "[feature] name=partitionpatterns applicable=%d acted=%d seconds=%.9f"
        % (state.get("applicable", False), state.get("acted", False), state["seconds"]),
        flush=True,
    )
    print(
        "[partitionpatterns] outcome=%s columns=%s scans=%s seeds=%s reason=%s"
        % (
            state.get("outcome", "refused"),
            state.get("columns", 0),
            state.get("search_scans", 0),
            state.get("seeded", 0),
            state.get("reason", "none"),
        ),
        flush=True,
    )
    if state.get("applicable"):
        print(
            "[partitionpatterns] enumeration=%.9f search=%.9f"
            % (state.get("enumeration_seconds", 0.0), state.get("search_seconds", 0.0)),
            flush=True,
        )


def _fingerprint(model):
    return (
        id(model._objective.expression),
        tuple(id(_constraint_body(r)) for r in model._constraints),
        tuple(
            (float(np.asarray(v.lb).reshape(-1)[0]), float(np.asarray(v.ub).reshape(-1)[0]))
            for v in model._variables
        ),
    )


def _partial_bound_problem(model):
    from discopt._relax import binary64
    from discopt.solvers._float_environment import standard_float_environment

    if not standard_float_environment():
        return "floating-point environment"
    return binary64.problem(model)


def enter(entry):
    """A completed step: no feature frame surrounds the ordinary solve."""
    from discopt import debug
    from discopt.solvers._publication import recentred, start_points, starts_beat

    if getattr(debug._TLS, "depth", 0) != 1 or _ACTIVE_REQUEST.get() is not None:
        return None
    model = entry["model"]
    if hasattr(model, "__dict__") and _BINDING in model.__dict__:
        return None
    state = dict(applicable=False, acted=False, seconds=0.0, outcome="refused")
    _ACTIVE_REQUEST.set((model, state))
    blocked = (
        "solver",
        "initial_point",
        "warm_start",
        "lazy_constraints",
        "incumbent_callback",
        "node_callback",
        "cut_callback",
        "decomposition",
        "decomposition_structure",
        "highs_options",
        "pounce_scaling",
        "nlp_bb",
        "ipopt_options",
        "pounce_options",
    )
    started = time.perf_counter()
    state["start"] = started
    try:
        if (
            any(entry.get(k) is not None for k in blocked)
            or entry.get("kwargs")
            or not entry.get("presolve", True)
        ):
            raise Refusal("unsupported options")
        if recentred(model):
            raise Refusal("recentred model")
        starts = start_points(entry.get("initial_point"), entry.get("warm_start"), model)
        result = attempt(
            model,
            float(entry["time_limit"]),
            stats=state,
            search_limit=_SEARCH_LIMIT,
            gap_tolerance=entry.get("gap_tolerance", 1e-4),
            abs_gap_tolerance=entry.get("abs_gap_tolerance"),
        )
        if isinstance(result, BoundCertificate):
            if (reason := _partial_bound_problem(model)) is not None:
                raise Refusal(reason)
            safe = transported_bound(model, result)
            if starts_beat(model, starts, result.sign * safe):
                raise Refusal("known point below the bound")
            state.update(
                safe=safe,
                certificate=result,
                fingerprint=_fingerprint(model),
                outcome=result.origin,
                use=_PartialBoundUse(starts),
            )
            model.__dict__[_BINDING] = state
            return None
        state.update(outcome="proof-finish", acted=True)
        return result
    except (Refusal, ValueError, OverflowError) as exc:
        state["reason"] = str(exc)
        return None
    finally:
        state["seconds"] = time.perf_counter() - started
        remaining = max(0.0, float(entry["time_limit"]) - state["seconds"])
        if state["acted"] or "use" in state:
            entry["time_limit"] = remaining
        if "use" not in state:
            _emit(state)


def _mapped_bound(model, state):
    fingerprint = _fingerprint(model)
    if fingerprint == state["fingerprint"]:
        return state["safe"]
    value = transported_bound(model, state["certificate"])
    state.update(fingerprint=fingerprint, safe=value)
    return value


def seed_tree(tree, model):
    state = model.__dict__.get(_BINDING)
    if state is None:
        return
    from discopt.solvers._publication import is_lifted, seed_feature_bound

    use = state["use"]
    if is_lifted() or _partial_bound_problem(model) is not None:
        use.unseeded = True
        return
    try:
        value = _mapped_bound(model, state)
    except (Refusal, ValueError, OverflowError):
        use.unseeded = True
        return
    seed = seed_feature_bound("partition-patterns", model, tree, value, starts=use.starts)
    if seed is None:
        use.unseeded = True
    else:
        use.seeds.append(seed)


def finish(result, args, kwargs):
    model = args[0] if args else kwargs.get("model")
    if model is None:
        return result
    from discopt import debug

    if getattr(debug._TLS, "depth", 0) != 0:
        return result
    active = _ACTIVE_REQUEST.get()
    if active is not None and active[0] is model:
        result.wall_time = max(
            float(result.wall_time or 0), time.perf_counter() - active[1]["start"]
        )
        _ACTIVE_REQUEST.set(None)
    if not hasattr(model, "__dict__"):
        return result
    state = model.__dict__.pop(_BINDING, None)
    if state is None:
        return result
    result.wall_time = max(float(result.wall_time or 0), time.perf_counter() - state["start"])
    use = state["use"]
    seeds = use.seeds
    crossed = any(seed.crossed for seed in seeds)
    reason = None
    state.update(acted=bool(seeds), seeded=len(seeds))
    if not seeds:
        state.update(outcome="refused", reason="bound was not seeded")
    elif crossed:
        state.update(outcome="withdrawn", reason="seed crossed incumbent")
    else:
        reason = "a tree was not seeded" if use.unseeded else _partial_bound_problem(model)
        if reason is not None:
            state.update(outcome="withdrawn", reason=reason)
    _emit(state)
    if not seeds:
        return result
    result.solver_stats = dict(result.solver_stats or {})
    result.solver_stats["partitionpatterns/root_seeds"] = len(seeds)
    if crossed or reason is not None:
        return result
    try:
        safe = _mapped_bound(model, state)
    except (Refusal, ValueError, OverflowError):
        return result
    cert = state["certificate"]
    value = safe * cert.sign
    if (
        not result.bound_valid
        or result.bound is None
        or cert.sign * value > cert.sign * result.bound
    ):
        from discopt.solvers._publication import record_feature_bound

        result._set_bound(value, valid=True, source="root_relaxation")
        record_feature_bound("partition-patterns", value, model)
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
        print(
            "[partitionpatterns] outcome=%s seeds=%d exact=%s safe=%.17g"
            % (cert.origin, state.get("seeded", 0), str(cert.exact), safe),
            flush=True,
        )
    return result


def abort(args, kwargs):
    model = args[0] if args else kwargs.get("model")
    from discopt import debug

    if getattr(debug._TLS, "depth", 0) != 0:
        return
    active = _ACTIVE_REQUEST.get()
    if active is not None and active[0] is model:
        _ACTIVE_REQUEST.set(None)
    if model is not None and hasattr(model, "__dict__"):
        model.__dict__.pop(_BINDING, None)


def clock_start(model):
    # A pending seed's preparation was already debited from the entry arguments.
    return time.perf_counter()
