"""Bounded JC03 root separation on authenticated native graph carriers.

Stored floats are exact dyadics here. Discovery is bounded; each proposed
embedding is repriced over all scales, then exported with a directed reserve.
Only this module constructs proof rows. It never publishes a no-cut certificate.
"""

from __future__ import annotations

import logging
import math
import time
from fractions import Fraction as Q

# Fixed production budgets, not an interface for unbounded parameter search.
MAX_ORIGINAL = 32
MAX_COLUMNS = 1024
MAX_CENTERS = 8
MAX_LEAVES = 16
MAX_EMBEDDINGS = 256
MAX_ROWS = 8
MAX_BITS = 4096
MAX_SECONDS = 1.0
BANDS = ((1, 2, 3, 4), (1, 2, 4, 6), (1, 3, 4, 6))
SAMPLES = tuple(Q(k, 8) for k in range(9))


class _Refuse(Exception):
    pass


def _q(value):
    if not math.isfinite(value):
        raise _Refuse
    return _check(Q(float(value)))


def _check(value):
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_BITS:
        raise _Refuse
    return value


def _form(bands):
    A, B, C, D = map(Q, bands)
    mu = (B * D - A * C) / (B - A + D - C)
    w1, w2 = (C - mu) / (C - A), (mu - A) / (C - A)
    v1, v2 = (D - mu) / (D - B), (mu - B) / (D - B)
    return ((A + C) * mu - A * C, -mu, Q(1)), (
        (w1, -w1 * A, w1),
        (w2, -w2 * C, w2),
        (v1, v1 * B, -v1),
        (v2, v2 * D, -v2),
    )


def _sum(*terms):
    out = {}
    for scale, term in terms:
        for col, value in term.items():
            out[col] = _check(out.get(col, Q(0)) + scale * value)
    return {col: v for col, v in out.items() if v}


def _eval(row, point):
    return _check(sum((v * (1 if col == -1 else point[col]) for col, v in row.items()), Q(0)))


def _reprice(hub, roles, literals, assignment):
    """Exact five-cell quadratic minimization for one fixed four-role embedding."""
    lines = []
    knots = {Q(0), Q(1)}
    for (d, e, f), idx in zip(roles, assignment):
        A, B, D = literals[idx]
        if D <= 0:  # bounded policy; zero/negative-square theorem not implemented
            raise _Refuse
        a, b = _check(e * A), _check(f * B - e * A)
        lines.append((a, b, _check(d * D)))
        if b and 0 < -a / b < 1:
            knots.add(_check(-a / b))
    knots = sorted(knots)
    candidates = set(knots)
    for lo, hi in zip(knots, knots[1:]):
        c0, c1, c2 = hub
        mid = (lo + hi) / 2
        for a, b, D in lines:
            if a + b * mid < 0:
                c0 = _check(c0 - a * a / D)
                c1 = _check(c1 - 2 * a * b / D)
                c2 = _check(c2 - b * b / D)
        if c2 > 0:
            vertex = _check(-c1 / (2 * c2))
            if lo < vertex < hi:
                candidates.add(vertex)

    def value(x):
        return _check(
            hub[0]
            + hub[1] * x
            + hub[2] * x * x
            - sum(min(Q(0), a + b * x) ** 2 / D for a, b, D in lines)
        )

    x = min(candidates, key=lambda x: (value(x), x))
    if value(x) >= 0:
        return None
    gamma = tuple(_check(max(Q(0), -a - b * x) / D) for a, b, D in lines)
    return 1 - x, x, gamma


def _export(row, point, ranges, square_cols):
    """Graph-first >= row; nonnegative physical diagonals extend to square rays."""
    if not row or any(row.get(c, 0) < 0 for c in square_cols):
        raise _Refuse
    scale = max(abs(v) for v in row.values())
    row = {k: _check(v / scale) for k, v in row.items()}
    if _eval(row, point) >= 0:
        return None
    coeff = {k: float(v) for k, v in row.items() if k != -1}
    if not coeff or any(not math.isfinite(v) for v in coeff.values()):
        raise _Refuse
    if any(coeff.get(c, 0) < 0 for c in square_cols):
        raise _Refuse
    # RHS decreases by the worst coefficient-conversion error on the GRAPH box.
    rhs = -row.get(-1, Q(0))
    for k, v in coeff.items():
        error = Q(v) - row[k]
        lo, hi = ranges[k]
        rhs = _check(rhs + min(error * lo, error * hi))
    try:
        floating_rhs = float(rhs)
    except OverflowError:
        raise _Refuse from None
    if not math.isfinite(floating_rhs):
        raise _Refuse
    if Q(floating_rhs) > rhs:
        floating_rhs = math.nextafter(floating_rhs, -math.inf)
    if not math.isfinite(floating_rhs):
        raise _Refuse
    violation = Q(floating_rhs) - sum(Q(v) * point[k] for k, v in coeff.items())
    # Native row tolerance is 1e-6. Keep a substantial scaled activity reserve.
    activity = 1 + sum(abs(Q(v) * point[k]) for k, v in coeff.items())
    if violation <= Q(1, 100000) * activity:
        return None
    nonzero = [abs(v) for v in coeff.values() if v]
    if not nonzero or min(nonzero) < 1e-10:
        return None
    cols = sorted(coeff)
    # Native fixed rows use <=. Negation is exact for finite binary64 values.
    return cols, [-coeff[k] for k in cols], -floating_rhs


def make_separator(spec, deadline=None):
    """Capture a single spec's column ownership and root box, or refuse.

    Only bare power-two and unit, zero-offset, single-original products are
    admitted. No inferred equality from an estimator, affine product, binary
    surrogate, or a source polynomial. All output columns must be disjoint.
    The callback and rows belong to this native solve, including a cutoff box.
    """
    try:
        n, nc = int(spec["n_orig"]), int(spec["n_cols"])
        if not 5 <= n <= MAX_ORIGINAL or nc > MAX_COLUMNS:
            return None
        lo, hi = list(map(_q, spec["global_lo"][:n])), list(map(_q, spec["global_hi"][:n]))
        # Each native descriptor owns one output. Refuse aliasing even with an
        # unsupported term; otherwise a square column could have two meanings.
        outputs = [int(c) for c in spec["term_out"]] + [int(c) for c in spec["blf_w"]]
        if len(outputs) > MAX_COLUMNS or len(set(outputs)) != len(outputs):
            return None
        squares, edges, owned = {}, {}, set()

        def own(col):
            col = int(col)
            if not n <= col < nc or col in owned:
                raise _Refuse
            owned.add(col)
            return col

        for kind, i, out, power in zip(
            spec["term_kind"], spec["term_i"], spec["term_out"], spec["term_p"]
        ):
            if int(kind) == 1 and int(power) == 2 and 0 <= int(i) < n:
                i = int(i)
                if i in squares:
                    raise _Refuse
                squares[i] = own(out)
        for z, out in enumerate(spec["blf_w"]):
            ap, bp = spec["blf_a_ptr"], spec["blf_b_ptr"]
            aa, ab, ba, bb = int(ap[z]), int(ap[z + 1]), int(bp[z]), int(bp[z + 1])
            if ab - aa != 1 or bb - ba != 1:
                continue
            if (
                spec["blf_a_coeffs"][aa] != 1
                or spec["blf_b_coeffs"][ba] != 1
                or spec["blf_a_const"][z] != 0
                or spec["blf_b_const"][z] != 0
            ):
                continue
            i, j = int(spec["blf_a_cols"][aa]), int(spec["blf_b_cols"][ba])
            if i == j or not 0 <= min(i, j) <= max(i, j) < n:
                continue
            key = tuple(sorted((i, j)))
            if key in edges:
                raise _Refuse
            edges[key] = own(out)
        eligible = [i for i in sorted(squares) if lo[i] < hi[i]]
        centers = []
        for i in eligible:
            leaves = [j for j in eligible if j != i and tuple(sorted((i, j))) in edges]
            # Full binary edge marginals already give the exact retained hull.
            if len(leaves) >= 4 and not all(
                spec["integrality"][j] and lo[j] == 0 and hi[j] == 1 for j in [i] + leaves
            ):
                centers.append((i, leaves[:MAX_LEAVES]))
        if not centers:
            return None
        ranges = {i: (lo[i], hi[i]) for i in eligible}
        means, seconds, products = {}, {}, {}
        for i in eligible:
            w = _check(hi[i] - lo[i])
            means[i] = {i: 1 / w, -1: -lo[i] / w}
            seconds[i] = {
                squares[i]: 1 / (w * w),
                i: -2 * lo[i] / (w * w),
                -1: lo[i] * lo[i] / (w * w),
            }
            ranges[squares[i]] = (
                Q(0) if lo[i] <= 0 <= hi[i] else min(lo[i] ** 2, hi[i] ** 2),
                max(lo[i] ** 2, hi[i] ** 2),
            )
        for (i, j), col in edges.items():
            if i not in means or j not in means:
                continue
            w = _check((hi[i] - lo[i]) * (hi[j] - lo[j]))
            products[i, j] = {col: 1 / w, i: -lo[j] / w, j: -lo[i] / w, -1: lo[i] * lo[j] / w}
            values = [a * b for a in (lo[i], hi[i]) for b in (lo[j], hi[j])]
            ranges[col] = min(values), max(values)
        for row in [*means.values(), *seconds.values(), *products.values()]:
            for v in row.values():
                _check(v)
    except _Refuse:
        return None
    used = False

    def separate(values):
        nonlocal used
        if used:
            return []
        used = True
        stop = time.perf_counter() + MAX_SECONDS
        if deadline is not None:
            stop = min(stop, deadline)
        rows, seen_rows, attempts = [], set(), 0
        try:
            point = list(map(_q, values[:nc]))
            if len(point) != nc:
                return []
            one = {-1: Q(1)}
            for center, leaves in centers[:MAX_CENTERS]:
                p0, u0 = means[center], seconds[center]
                for reverse in (False, True):
                    p = _sum((1, one), (-1, p0)) if reverse else p0
                    u = _sum((1, one), (-2, p0), (1, u0)) if reverse else u0
                    for constant in (False, True):
                        maps, literals = [], []
                        for leaf in leaves:
                            m, qq = means[leaf], seconds[leaf]
                            vv = products[tuple(sorted((center, leaf)))]
                            v = _sum((1, m), (-1, vv)) if reverse else vv
                            for neg in (False, True):
                                ell = _sum((1, one), (-1, m)) if neg else m
                                dd = _sum((1, one), (-2, m), (1, qq)) if neg else qq
                                bb = _sum((1, p), (-1, v)) if neg else v
                                aa = ell if constant else _sum((1, ell), (-1, bb))
                                query = tuple(_eval(z, point) for z in (aa, bb, dd))
                                if query[2] > 0:
                                    maps.append((aa, bb, dd))
                                    literals.append(query)
                        if not maps:
                            continue
                        Hrr = one if constant else _sum((1, one), (-2, p), (1, u))
                        Hrs = p if constant else _sum((1, p), (-1, u))
                        for bands in BANDS:
                            (a, b, c), roles = _form(bands)
                            hrr, hrs, hss = (_eval(z, point) for z in (Hrr, Hrs, u))
                            hub = (
                                a * hrr,
                                -2 * a * hrr + 2 * b * hrs,
                                a * hrr - 2 * b * hrs + c * hss,
                            )
                            seen = set()
                            for x in SAMPLES:
                                if attempts >= MAX_EMBEDDINGS or time.perf_counter() >= stop:
                                    return rows
                                ass = tuple(
                                    max(
                                        range(len(literals)),
                                        key=lambda k: _check(
                                            max(
                                                Q(0),
                                                -e * (1 - x) * literals[k][0]
                                                - f * x * literals[k][1],
                                            )
                                            ** 2
                                            / (d * literals[k][2])
                                        ),
                                    )
                                    for d, e, f in roles
                                )
                                if ass in seen:
                                    continue
                                seen.add(ass)
                                attempts += 1
                                scales = _reprice(hub, roles, literals, ass)
                                if scales is None:
                                    continue
                                alpha, beta, gamma = scales
                                row = _sum(
                                    (a * alpha**2, Hrr),
                                    (2 * b * alpha * beta, Hrs),
                                    (c * beta**2, u),
                                )
                                for (d, e, f), k, g in zip(roles, ass, gamma):
                                    aa, bb, dd = maps[k]
                                    row = _sum(
                                        (1, row),
                                        (d * g * g, dd),
                                        (2 * e * alpha * g, aa),
                                        (2 * f * beta * g, bb),
                                    )
                                exported = _export(row, point, ranges, set(squares.values()))
                                if exported is not None:
                                    key = tuple(exported[0]), tuple(exported[1]), exported[2]
                                    if key not in seen_rows:
                                        rows.append(exported)
                                        seen_rows.add(key)

                                        def strength(r):
                                            cols, coeffs, rhs = r
                                            return _check(
                                                (
                                                    sum(
                                                        Q(a) * point[k]
                                                        for k, a in zip(cols, coeffs)
                                                    )
                                                    - Q(rhs)
                                                )
                                                / (
                                                    1
                                                    + sum(
                                                        abs(Q(a) * point[k])
                                                        for k, a in zip(cols, coeffs)
                                                    )
                                                )
                                            )

                                        rows.sort(key=strength, reverse=True)
                                        del rows[MAX_ROWS:]
        except _Refuse:
            # Valid earlier rows survive a later arithmetic or export refusal.
            return rows
        return rows

    def logged_separate(values):
        rows = separate(values)
        if rows:
            logging.getLogger(__name__).info("Book cuts: exported %d native root rows", len(rows))
        return rows

    return logged_separate
