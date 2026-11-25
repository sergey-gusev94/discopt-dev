"""Bounded exact geometry and certificates for affine multiple-choice rows.

All input floats are interpreted as their stored dyadic values. LP solvers and
model names have no role in authorizing rows. This module has no model side effects.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations
from math import comb, inf, isfinite, nextafter

# Native _FEAS_SUM_FLOOR is twice binary64 epsilon: 4 times unit roundoff.
_BOUND_SLOPE = Q(1e-9) + Q(1, 2**51)


class Refusal(Exception):
    """No certificate; callers must leave their input and budgets alone."""


class Work:
    def __init__(self, limit=4_000_000, deadline=inf):
        self.left = limit
        self.deadline = deadline

    def charge(self, n=1):
        self.left -= n
        if self.left < 0 or time.monotonic() >= self.deadline:
            raise Refusal("work/deadline")

    def number(self, x):
        self.charge()
        if x.numerator.bit_length() > 4096 or x.denominator.bit_length() > 4096:
            raise Refusal("rational bit limit")
        return x


def rational(x):
    if not isfinite(float(x)):
        raise Refusal("nonfinite coefficient")
    return Q(float(x))


def upper(x):
    f = float(x)
    if not isfinite(f):
        raise Refusal("coefficient overflow")
    f = nextafter(f, inf) if Q(f) < x else f
    if not isfinite(f) or Q(f) < x:
        raise Refusal("outward conversion")
    return f


def dot(a, b, work):
    work.charge(len(a))
    return work.number(sum((x * y for x, y in zip(a, b)), Q(0)))


def inverse(matrix, work):
    n = len(matrix)
    a = [list(row) + [Q(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for j in range(n):
        p = next((i for i in range(j, n) if a[i][j]), None)
        if p is None:
            return None
        a[j], a[p] = a[p], a[j]
        t = a[j][j]
        a[j] = [work.number(x / t) for x in a[j]]
        for i in range(n):
            if i != j and a[i][j]:
                t = a[i][j]
                a[i] = [work.number(x - t * y) for x, y in zip(a[i], a[j])]
    return [row[n:] for row in a]


def rank(rows, work):
    if not rows:
        return 0
    a = [list(row) for row in rows]
    k = 0
    for j in range(len(a[0])):
        p = next((i for i in range(k, len(a)) if a[i][j]), None)
        if p is None:
            continue
        a[k], a[p] = a[p], a[k]
        t = a[k][j]
        a[k] = [work.number(x / t) for x in a[k]]
        for i in range(k + 1, len(a)):
            t = a[i][j]
            if t:
                a[i] = [work.number(x - t * y) for x, y in zip(a[i], a[k])]
        k += 1
        if k == len(a):
            break
    return k


def coordinates(equalities, rhs, n, work):
    """x=x0+N*t with t equal to a fixed set of original free columns."""
    a = [list(row) + [b] for row, b in zip(equalities, rhs)]
    pivots = []
    k = 0
    for j in range(n):
        p = next((i for i in range(k, len(a)) if a[i][j]), None)
        if p is None:
            continue
        a[k], a[p] = a[p], a[k]
        t = a[k][j]
        a[k] = [work.number(x / t) for x in a[k]]
        for i in range(len(a)):
            if i != k and a[i][j]:
                t = a[i][j]
                a[i] = [work.number(x - t * y) for x, y in zip(a[i], a[k])]
        pivots.append(j)
        k += 1
        if k == len(a):
            break
    if any(not any(row[:n]) and row[n] for row in a):
        raise Refusal("inconsistent equalities")
    free = [j for j in range(n) if j not in pivots]
    x0 = [Q(0)] * n
    N = [[Q(0)] * len(free) for _ in range(n)]
    for j, v in enumerate(free):
        N[v][j] = Q(1)
    for i, v in enumerate(pivots):
        x0[v] = a[i][-1]
        for j, f in enumerate(free):
            N[v][j] = -a[i][f]
    return x0, N, free


def normalized(v, line=False):
    p = next((x for x in v if x), None)
    if p is None:
        return None
    s = p if line else abs(p)
    return tuple(x / s for x in v)


def polytope(A, b, d, work):
    """Enumerate every nominal vertex, refusing a capped enumeration."""
    rows = {}
    for a, v in zip(A, b):
        work.charge(len(a))
        p = next((x for x in a if x), None)
        if p is None:
            if v < 0:
                raise Refusal("empty nominal option")
            continue
        scale = abs(p)
        key = tuple(x / scale for x in a)
        rows[key] = min(rows.get(key, v / scale), v / scale)
    a, bb = list(rows), list(rows.values())
    if d == 0:
        return [()], a, bb
    if len(a) < d or comb(len(a), d) > 50_000:
        raise Refusal("vertex basis budget")
    points = set()
    # Enumerate boundedly; a basis is never accepted without exact checks.
    for ix in combinations(range(len(a)), d):
        work.charge()
        inv = inverse([a[i] for i in ix], work)
        if inv is None:
            continue
        point = tuple(dot(row, [bb[i] for i in ix], work) for row in inv)
        if all(dot(row, point, work) <= v for row, v in zip(a, bb)):
            points.add(point)
    if not points:
        raise Refusal("empty or unrecognized option")
    return sorted(points), a, bb


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def normals(points, d, work):
    directions = set()
    for pp in points:
        if comb(len(pp), 2) > 8192:
            raise Refusal("vertex pairs")
        for p, q in combinations(pp, 2):
            work.charge(d)
            v = normalized([x - y for x, y in zip(q, p)], True)
            if v:
                directions.add(v)
            if len(directions) > 128:
                raise Refusal("direction budget")
    D = sorted(directions)
    r = rank(D, work)
    E = [tuple(Q(i == j) for j in range(d)) for i in range(d)]
    candidates = set(E + D)
    if d == 2:
        candidates.update((-v[1], v[0]) for v in D)
    else:
        for u, v in combinations(D + E, 2):
            work.charge(3)
            w = normalized(cross(u, v), True)
            if w:
                candidates.add(w)
        if r == 2:
            u, v = next((u, v) for u, v in combinations(D, 2) if any(cross(u, v)))
            w = cross(u, v)
            candidates.update(cross(w, u) for u in D)
    # Orthogonal and facet directions are tested exactly. Arbitrary redundant
    # candidates are valid but are not called facets.
    out = set()
    for n in sorted(candidates):
        if not any(n):
            continue
        for sign in [1, -1]:
            c = normalized([sign * x for x in n])
            if c is None:
                continue
            orth = not any(dot(c, u, work) for u in D)
            if orth:
                out.add(c)
                continue
            if rank(D + [c], work) != r:  # c not in L (standard coordinates)
                continue
            faces = []
            for pp in points:
                vals = [dot(c, p, work) for p in pp]
                face = [p for p, v in zip(pp, vals) if v == max(vals)]
                faces.extend(tuple(x - y for x, y in zip(p, face[0])) for p in face[1:])
            if rank(faces, work) == r - 1:
                out.add(c)
    if len(out) > 256:
        raise Refusal("normal budget")
    return sorted(out)


@dataclass(frozen=True)
class Row:
    a: dict[int, Q]
    b: Q
    # Literal evaluation majorant and counted operations, BEFORE simplification.
    magnitude: dict[int, Q]
    constant_magnitude: Q = Q(0)
    operations: int = 1
    # Absolute underflow error, propagated through the literal AST.
    underflow: Q = Q(0)


@dataclass
class Component:
    variables: list[int]
    selectors: list[int]
    null: bool
    A: list[list[Q]]
    C: list[list[Q]]
    b: list[Q]
    source: list[Row | None]
    points: list[list[tuple[Q, ...]]]
    fullpoints: list[list[tuple[Q, ...]]]
    candidates: list[tuple[Q, ...]]
    x0: list[Q]
    N: list[list[Q]]
    free: list[int]
    depth: Q
    comparison: list[tuple[Q, ...]]
    group_rows: list[Row]


def selector_row(row, binary):
    """Whether a row is c * (sum of 2 to 32 binary columns) <= c with c > 0."""
    if not 2 <= len(row.a) <= 32 or not set(row.a) <= binary:
        return False
    coef = next(iter(row.a.values()))
    return coef > 0 and all(v == coef for v in row.a.values()) and row.b == coef


def components(rows, lb, ub, integer, work):
    """Find exact selector groups; component limits are structural work guards."""
    binary = {i for i in integer if lb[i] == 0 and ub[i] == 1}
    groups = {}
    incidence = {}
    row_keys = set()
    for i, row in enumerate(rows):
        work.charge(2 * len(row.a) + 1)
        row_keys.add((tuple(sorted(row.a.items())), row.b))
        for v in row.a:
            incidence.setdefault(v, []).append(i)
        if selector_row(row, binary):
            groups[tuple(sorted(row.a))] = None

    def has_opposite(row):
        work.charge(len(row.a) + 1)
        return (tuple((i, -v) for i, v in sorted(row.a.items())), -row.b) in row_keys

    for G in groups:
        gs = set(G)
        group_rows = []
        for j in incidence[G[0]]:
            work.charge(len(rows[j].a) + 1)
            if set(rows[j].a) == gs and len(set(rows[j].a.values())) == 1:
                group_rows.append(rows[j])
        positive = next(
            r
            for r in group_rows
            if next(iter(r.a.values())) > 0 and r.b == next(iter(r.a.values()))
        )
        eq = has_opposite(positive)
        if not eq and len(G) == 32:
            continue  # The null alternative counts toward the 32-option cap.

        work.charge(sum(len(incidence[v]) for v in G) + 1)
        incident = sorted(set(j for v in G for j in incidence[v]))
        opts = set()
        block = set()
        for j in incident:
            work.charge(2 * len(rows[j].a) + 1)
            cols = set(rows[j].a)
            if cols & integer <= gs and cols - integer:
                opts.add(j)
                block.update(cols - integer)
        if not block:
            continue
        pure = set()
        for v in block:
            for j in incidence[v]:
                work.charge(len(rows[j].a) + 1)
                if set(rows[j].a) <= block:
                    pure.add(j)
        parent = {v: v for v in block}

        def root(v):
            while parent[v] != v:
                work.charge()
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        all_rows = opts | pure
        for j in sorted(all_rows):
            work.charge(len(rows[j].a) + 1)
            vv = [v for v in rows[j].a if v in block]
            for v in vv[1:]:
                parent[root(v)] = root(vv[0])
        groups_x = {}
        for v in block:
            groups_x.setdefault(root(v), []).append(v)
        for B in groups_x.values():
            if len(B) > 8:
                continue
            try:
                B = sorted(B)
                work.charge(sum(len(incidence[v]) for v in B))
                rr = sorted(set(j for v in B for j in incidence[v] if j in all_rows))
                A = []
                C = []
                b = []
                source = []
                equalities = []
                sides = []
                for j in rr:
                    row = rows[j]
                    work.charge(len(row.a) + len(B) + len(G) + 1)
                    aa = [row.a.get(v, Q(0)) for v in B]
                    cc = [row.a.get(v, Q(0)) for v in G]
                    A.append(aa)
                    C.append(cc)
                    b.append(row.b)
                    source.append(row)
                    if not any(cc) and has_opposite(row):
                        equalities.append(aa)
                        sides.append(row.b)
                for j, v in enumerate(B):
                    for sign, side in [(1, ub[v]), (-1, None if lb[v] is None else -lb[v])]:
                        if side is not None:
                            A.append([Q(sign if i == j else 0) for i in range(len(B))])
                            C.append([Q(0)] * len(G))
                            b.append(side)
                            source.append(None)
                x0, N, free = coordinates(equalities, sides, len(B), work)
                d = len(free)
                if d not in [2, 3]:
                    continue
                reduced = [
                    [dot(aa, [N[i][j] for i in range(len(B))], work) for j in range(d)] for aa in A
                ]
                base = [v - dot(aa, x0, work) for aa, v in zip(A, b)]
                opt_sides = [[v - cc[k] for v, cc in zip(base, C)] for k in range(len(G))]
                if not eq:
                    opt_sides.append(base)
                pp = [polytope(reduced, bb, d, work)[0] for bb in opt_sides]
                fullpoints = [
                    [tuple(x + dot(row, p, work) for x, row in zip(x0, N)) for p in pts]
                    for pts in pp
                ]
                dirs = normals(pp, d, work)
                K = len(pp)
                ra = list(reduced)
                rb = [v - sum(cc, Q(0)) / K for v, cc in zip(base, C)]
                # Full projection onto (all selectors, one original continuous column).
                for j in range(len(B)):
                    lo = sum(min(p[j] for p in pts) for pts in fullpoints) / K
                    hi = sum(max(p[j] for p in pts) for pts in fullpoints) / K
                    ra.extend([N[j], [-v for v in N[j]]])
                    rb.extend([hi - x0[j], x0[j] - lo])
                rp = polytope(ra, rb, d, work)[0]
                depth = Q(0)
                for n in dirs:
                    h = [max(dot(n, p, work) for p in pts) for pts in pp]
                    width = max(h) - min(dot(n, p, work) for pts in pp for p in pts)
                    gap = max(dot(n, p, work) for p in rp) - sum(h) / K
                    if gap > max(Q(1, 10**6), width / 20):
                        depth = max(depth, gap)
                if depth:
                    yield Component(
                        B,
                        list(G),
                        not eq,
                        A,
                        C,
                        b,
                        source,
                        pp,
                        fullpoints,
                        dirs,
                        x0,
                        N,
                        free,
                        depth,
                        [tuple(x + dot(row, p, work) for x, row in zip(x0, N)) for p in rp],
                        group_rows,
                    )
            except Refusal as exc:
                # A bad option invalidates this component, not independent
                # components already certified or still to be inspected.
                if str(exc) in ("work/deadline", "rational bit limit"):
                    raise


def support_dual(A, b, points, n, work):
    """Return an independently exact nonnegative dual, never a numeric guess."""
    vals = [dot(n, p, work) for p in points]
    p = points[vals.index(max(vals))]
    active = [i for i, (a, v) in enumerate(zip(A, b)) if dot(a, p, work) == v]
    m = len(n)
    if len(active) < m or comb(len(active), m) > 50_000:
        raise Refusal("dual basis budget")
    for ix in combinations(active, m):
        inv = inverse([[A[i][j] for i in ix] for j in range(m)], work)
        if inv is None:
            continue
        lam = [dot(row, n, work) for row in inv]
        if min(lam) >= 0:
            # Independent identity, not reliance on the basis solver's result.
            if any(
                sum(multiplier * A[i][j] for multiplier, i in zip(lam, ix)) != n[j]
                for j in range(m)
            ):
                raise Refusal("dual identity")
            return [(i, multiplier) for i, multiplier in zip(ix, lam) if multiplier]
    raise Refusal("no exact support certificate")


def discopt_certificate(comp, work):
    n = len(comp.variables)
    K = len(comp.fullpoints)
    eps = rational(1e-5)
    unit = Q(1, 2**53)
    alpha = []
    beta = []
    for aa, cc, side, row in zip(comp.A, comp.C, comp.b, comp.source):
        if row is None:
            alpha.append(max(rational(1e-4), Q(1, 10**6) + abs(side) * rational(1e-4)))
            beta.append(_BOUND_SLOPE)
        else:
            magx = sum(row.magnitude.get(i, Q(0)) for i in comp.variables)
            magy = sum(row.magnitude.get(i, Q(0)) for i in comp.selectors)
            ops = 4 * row.operations + 8
            gamma = ops * unit / (1 - ops * unit)
            fixed = row.constant_magnitude + (1 + eps) * magy
            alpha.append(
                max(rational(1e-4), max(1, abs(side)) / 10**6)
                + eps * sum(abs(v) for v in cc)
                + (Q(1, 10**6) + gamma) * fixed
                + row.underflow + Q(ops, 2**1074)
            )
            beta.append((Q(1, 10**6) + gamma) * magx)
    opts = [[v - cc[k] for v, cc in zip(comp.b, comp.C)] for k in range(len(comp.selectors))]
    if comp.null:
        opts.append(comp.b)
    B = Q(0)
    q = Q(0)
    for bb, points in zip(opts, comp.fullpoints):
        for j in range(n):
            for sign in [1, -1]:
                nn = [Q(sign if i == j else 0) for i in range(n)]
                lam = support_dual(comp.A, bb, points, nn, work)
                B = max(B, sum(multiplier * (bb[i] + alpha[i]) for i, multiplier in lam))
                q = max(q, sum(multiplier * beta[i] for i, multiplier in lam))
    if q >= 1:
        raise Refusal("no enclosing box")
    radius = work.number(B / (1 - q))
    delta = [work.number(a + b * radius) for a, b in zip(alpha, beta)]
    tau_group = Q(0)
    for row in comp.group_rows:
        a = abs(next(iter(row.a.values())))
        ops = 4 * row.operations + 8
        gamma = ops * unit / (1 - ops * unit)
        literal = row.constant_magnitude + (1 + eps) * sum(row.magnitude.values())
        tau_group = max(
            tau_group,
            (
                max(rational(1e-4), max(1, abs(row.b)) / 10**6)
                + (Q(1, 10**6) + gamma) * literal
                + row.underflow + Q(ops, 2**1074)
            )
            / a,
        )
    if (len(comp.selectors) * eps + tau_group) >= 1:
        raise Refusal("selector ambiguity")
    cuts = []
    deep = False
    for direction in comp.candidates:
        normal = [Q(0)] * n
        for j, i in enumerate(comp.free):
            normal[i] = Q(float(direction[j]))
        # Rescale the normal first; its dyadic stored value is what is certified.
        size = max(abs(v) for v in normal)
        _, exponent = __import__("math").frexp(float(size))
        scale = Q(2) ** (-exponent)
        normal = [Q(float(v * scale)) for v in normal]
        hh = []
        for bb, points in zip(opts, comp.fullpoints):
            lam = support_dual(comp.A, bb, points, normal, work)
            hh.append(Q(upper(sum(multiplier * (bb[i] + delta[i]) for i, multiplier in lam))))
        allowance = eps * sum(abs(h) for h in hh)
        coeff = {i: v for i, v in zip(comp.variables, normal) if v}
        rhs = Q(0)
        if comp.null:
            rhs = hh[-1]
            ds = [Q(float(h - hh[-1])) for h in hh[:-1]]
            allowance = eps * sum(abs(v) for v in ds) + (1 + eps) * sum(
                abs(d - (h - hh[-1])) for d, h in zip(ds, hh[:-1])
            )
        else:
            ds = hh
        for i, h in zip(comp.selectors, ds):
            if h:
                coeff[i] = -h
        # Certify the finally stored literal row, including subtraction of
        # its finally stored side. Solve the error inequality before rounding up.
        base = rhs + allowance
        ops = 4 * len(coeff) + 8
        gamma = ops * unit / (1 - ops * unit)
        mag = sum(abs(v) * radius for i, v in coeff.items() if i in comp.variables)
        mag += sum(abs(v) * (1 + eps) for i, v in coeff.items() if i in comp.selectors)
        largest = max([abs(v) for v in coeff.values()] + [abs(base), gamma * mag])
        _, exponent = __import__("math").frexp(float(largest))
        sc = Q(2) ** (-exponent)
        original = coeff
        coeff = {i: Q(float(v * sc)) for i, v in original.items()}
        if any(v / sc != original[i] for i, v in coeff.items()):
            raise Refusal("inexact scaling")
        base *= sc
        mag *= sc
        phi = (gamma * (mag + abs(base)) + Q(ops, 2**1074)) / (1 - gamma)
        side = upper(base + phi)
        nonzero = [abs(v) for v in coeff.values() if v]
        if not nonzero or max(nonzero) / min(nonzero) > 10**9:
            raise Refusal("row dynamism")
        nx = [coeff.get(i, Q(0)) for i in comp.variables]
        hbar = -sum((coeff.get(i, Q(0)) for i in comp.selectors), Q(0)) / K
        gap = max(dot(nx, p, work) for p in comp.comparison) - hbar - Q(side)
        vals = [dot(nx, p, work) for pts in comp.fullpoints for p in pts]
        width = max(vals) - min(vals)
        deep = deep or gap > max(Q(1, 10**6), width / 20)
        cuts.append(({i: float(v) for i, v in coeff.items()}, side))
    if not deep:
        raise Refusal("numerically shallow")
    return cuts, dict(radius=float(radius), q=float(q), normals=len(cuts))
