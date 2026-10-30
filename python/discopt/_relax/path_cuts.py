"""Bounded JC02 fan separation for the native spatial root.

Discovery is incomplete. Exact dyadic scalar pricing and directed physical-row
export alone authorize rows; compact PSD/RLT or triple laws are never assumed.
See docs/dev/quadratic-path-cuts.md for the proof and source contract.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction as F
from itertools import product

MAX_ORIGINALS = 32
MAX_COLUMNS = 1024
MAX_PATHS = 128
MAX_PROPOSALS = 32
MAX_ROWS = 8
MAX_BITS = 4096
MAX_SECONDS = 1.0
MAX_U = 8


def _bounded(q):
    if q.numerator.bit_length() > MAX_BITS or q.denominator.bit_length() > MAX_BITS:
        raise ArithmeticError("path rational cap")
    return q


def _f(x):
    return _bounded(F(float(x)))


def _down(q):
    x = float(q)
    if not math.isfinite(x):
        raise ArithmeticError("path export overflow")
    return math.nextafter(x, -math.inf) if F(x) > q else x


def _source(spec):
    """Identity map only: bare original squares and unit original products."""
    n, nc = int(spec["n_orig"]), int(spec["n_cols"])
    if not 4 <= n <= MAX_ORIGINALS or not n <= nc <= MAX_COLUMNS:
        return None
    sq, edges = {}, {}
    if len(spec["term_kind"]) > MAX_COLUMNS or len(spec["blf_w"]) > MAX_COLUMNS:
        return None
    for kind, i, out, p in zip(
        spec["term_kind"], spec["term_i"], spec["term_out"], spec["term_p"], strict=True
    ):
        if kind == 1 and p == 2 and 0 <= i < n and n <= out < nc:
            sq.setdefault(int(i), int(out))
    for k, out in enumerate(spec["blf_w"]):
        a, az = spec["blf_a_ptr"][k : k + 2]
        b, bz = spec["blf_b_ptr"][k : k + 2]
        if az - a != 1 or bz - b != 1:
            continue
        i, j = int(spec["blf_a_cols"][a]), int(spec["blf_b_cols"][b])
        if not (0 <= i < n and 0 <= j < n and i != j and n <= out < nc):
            continue
        if (
            spec["blf_a_coeffs"][a] != 1
            or spec["blf_b_coeffs"][b] != 1
            or spec["blf_a_const"][k] != 0
            or spec["blf_b_const"][k] != 0
        ):
            continue
        edges.setdefault(tuple(sorted((i, j))), int(out))
    outputs = list(sq.values()) + list(edges.values())
    if len(outputs) != len(set(outputs)):
        return None
    lo, hi = spec["global_lo"], spec["global_hi"]
    bounds = {}
    for i in sorted(sq):
        lower, u = float(lo[i]), float(hi[i])
        # The LP's 1e20 infinity sentinel is not a finite source range.
        if math.isfinite(lower) and math.isfinite(u) and -1e19 < lower < u < 1e19:
            bounds[i] = (_f(lower), _f(u))
    integer = spec["integrality"]
    nonbinary = {i for i in bounds if not integer[i] or bounds[i] != (0, 1)}
    if not nonbinary:
        return None  # binary-tree redundancy, before adjacency/path discovery
    adj = {i: sorted(j for j in bounds if tuple(sorted((i, j))) in edges) for i in bounds}
    nonbinary_neighbors = {i: [j for j in adj[i] if j in nonbinary] for i in adj}
    can_host = {i for i in adj if i in nonbinary or nonbinary_neighbors[i]}
    paths = []
    for b in adj:
        for d in adj[b]:
            if b not in can_host and d not in can_host:
                continue  # no nonbinary role can occur on this middle edge
            for i in adj[b]:
                right = (
                    adj[d]
                    if i in nonbinary or b in nonbinary or d in nonbinary
                    else nonbinary_neighbors[d]
                )
                for j in right:
                    p = (i, b, d, j)
                    if len(set(p)) != 4 or p > p[::-1]:
                        continue
                    paths.append(p)
                    if len(paths) == MAX_PATHS:
                        return nc, sq, edges, bounds, paths
    return (nc, sq, edges, bounds, paths) if paths else None


def _moments(source, x, path, flags):
    _, sq, edges, bounds, _ = source
    m, q, prod = [], [], []
    for i, reflected in zip(path, flags, strict=True):
        lower, u = bounds[i]
        w = u - lower
        mean = _bounded((_f(x[i]) - lower) / w)
        second = _bounded((_f(x[sq[i]]) - 2 * lower * _f(x[i]) + lower * lower) / (w * w))
        m.append(1 - mean if reflected else mean)
        q.append(1 - 2 * mean + second if reflected else second)
    for k in range(3):
        i, j = path[k : k + 2]
        lower, u = bounds[i]
        a, b = bounds[j]
        # Literal ell = c + t*w_original, including normalization offsets.
        ti = F(-1 if flags[k] else 1) / (u - lower)
        tj = F(-1 if flags[k + 1] else 1) / (b - a)
        ci = F(flags[k]) - ti * lower
        cj = F(flags[k + 1]) - tj * a
        prod.append(
            _bounded(
                ci * cj
                + ci * tj * _f(x[j])
                + ti * cj * _f(x[i])
                + ti * tj * _f(x[edges[tuple(sorted((i, j)))]])
            )
        )
    return m, q, prod


def _price(m, q, p):
    """Complete raw uniform-U pricing on [0, MAX_U], any finite query."""
    A = _bounded(sum(q) - 2 * p[0] + 2 * p[1] - 2 * p[2])
    D = _bounded(m[0] - m[1] - m[2] + m[3])
    candidates = [F(0), F(MAX_U), F(3)]
    if A > 0 and 0 < -D / A < MAX_U:
        candidates.append(_bounded(-D / A))
    u = min(candidates, key=lambda v: 1 + A * v * v + 2 * D * v)
    return u, _bounded(1 + A * u * u + 2 * D * u)


def _export(source, path, flags, U, x):
    """Return <= row, with graph reserve and final square recession check."""
    _, sq, edges, bounds, _ = source
    coeff, ranges, squares = {}, {}, set()
    constant = F(1)

    def add(col, a, interval):
        coeff[col] = _bounded(coeff.get(col, F(0)) + a)
        if col in ranges and ranges[col] != interval:
            raise ArithmeticError("aliased carrier")
        ranges[col] = interval

    literals = []
    for role, (i, f) in enumerate(zip(path, flags, strict=True)):
        lower, h = bounds[i]
        w = h - lower
        t = F(-1 if f else 1) / w
        c = F(f) - t * lower
        literals.append((c, t))
        # U² ell² + 2U*(+,-,-,+) ell.
        linear = 2 * U * (1 if role in (0, 3) else -1)
        constant += U * U * c * c + linear * c
        add(i, 2 * U * U * c * t + linear * t, (lower, h))
        sl = F(0) if lower <= 0 <= h else min(lower * lower, h * h)
        add(sq[i], U * U * t * t, (sl, max(lower * lower, h * h)))
        squares.add(sq[i])
    for k, sign in enumerate((-1, 1, -1)):
        i, j = path[k : k + 2]
        ci, ti = literals[k]
        cj, tj = literals[k + 1]
        a = 2 * sign * U * U
        constant += a * ci * cj
        add(i, a * ti * cj, bounds[i])
        add(j, a * ci * tj, bounds[j])
        corners = [v * w for v in bounds[i] for w in bounds[j]]
        add(edges[tuple(sorted((i, j)))], a * ti * tj, (min(corners), max(corners)))
    # Coalesce before conversion. Scale down only, keeping coefficients <= 1.
    scale = max([F(1), abs(constant)] + [abs(a) for a in coeff.values()])
    exact = {i: _bounded(a / scale) for i, a in coeff.items() if a}
    rhs = _bounded(-constant / scale)
    rounded = {i: float(a) for i, a in exact.items()}
    if any(not math.isfinite(a) or a == 0 for a in rounded.values()):
        return None
    if any(rounded.get(i, 0) < 0 for i in squares):
        return None
    reserve = sum(
        min((F(rounded[i]) - a) * ranges[i][0], (F(rounded[i]) - a) * ranges[i][1])
        for i, a in exact.items()
    )
    b = _down(_bounded(rhs + reserve))
    lhs = _bounded(sum(F(a) * _f(x[i]) for i, a in rounded.items()))
    # A conservative absolute+relative acceptance margin, evaluated exactly.
    activity = sum(abs(F(a) * _f(x[i])) for i, a in rounded.items())
    if F(b) - lhs <= F(1, 1000000) * (1 + activity + abs(F(b))):
        return None
    cols = sorted(rounded)
    return cols, [-rounded[i] for i in cols], -b


def make_separator(spec, deadline=None):
    """Bind a one-shot callback to this spec's box and carrier identities."""
    try:
        source = _source(spec)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, ArithmeticError):
        return None
    if source is None:
        return None
    used = False

    def separate(query):
        nonlocal used
        if used:
            return []
        used = True
        end = time.perf_counter() + MAX_SECONDS
        if deadline is not None:
            end = min(end, deadline)
        rows = []
        seen = set()
        try:
            if len(query) != source[0] or not all(math.isfinite(float(v)) for v in query):
                return []
            # Bounded exact proposals; no global nonviolation claim.
            proposals = []
            for path in source[4]:
                if time.perf_counter() >= end:
                    break
                for flags in product((0, 1), repeat=4):
                    m, q, p = _moments(source, query, path, flags)
                    # Exact scalar stage is already cheap at this fixed cap.
                    u, value = _price(m, q, p)
                    if value < 0:
                        proposals.append((value / (1 + 8 * u + 10 * u * u), path, flags, u))
                if len(proposals) >= MAX_PROPOSALS:
                    break
            for _, path, flags, u in sorted(proposals)[:MAX_PROPOSALS]:
                if len(rows) == MAX_ROWS or time.perf_counter() >= end:
                    break
                row = _export(source, path, flags, u, query)
                if row is not None:
                    key = (tuple(row[0]), tuple(row[1]), row[2])
                    if key not in seen:
                        seen.add(key)
                        rows.append(row)
        except (ValueError, OverflowError, ArithmeticError):
            # Every returned row was fully certified before the refusal.
            pass
        return rows

    return separate
