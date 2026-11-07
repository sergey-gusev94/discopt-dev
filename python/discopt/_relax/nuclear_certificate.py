"""Containing peaking certificates for typed, copied, and discretionary reloads.

All coefficients mean their stored binary64 values. Proposals are untrusted;
only the final rational signed-knapsack inequality authorizes a bound. No
model identifiers, recorded matrices or calibration numbers are inputs.
"""

from __future__ import annotations

import math
from fractions import Fraction as Q
from functools import reduce
from math import gcd, lcm


class Refuse(Exception):
    """No certificate was established; continue ordinary optimization."""


def upper(x):
    """Enclose above, keeping numerical intermediates dyadic and small."""
    y = float(x)
    if not math.isfinite(y) or abs(y) > 1e20:
        raise Refuse
    if Q(y) < x:
        y = math.nextafter(y, math.inf)
    return Q(y)


def lower(x):
    return -upper(-x)


def spacing(values):
    den = lcm(*(v.denominator for v in values))
    return Q(reduce(gcd, (abs(int(v * den)) for v in values)), den)


def support_point(coeff, weights, lo, hi, mass_lo, mass_hi, work):
    """An exact maximizing vertex of a signed box with a mass interval."""
    work.charge(8 * len(coeff))
    point = list(lo)
    base = sum(v * x for v, x in zip(weights, lo))
    need = max(Q(0), mass_lo - base)
    room = min(sum(v * (b - a) for v, a, b in zip(weights, lo, hi)), mass_hi - base)
    if need > room or room < 0 or any(a > b for a, b in zip(lo, hi)):
        raise Refuse
    used = Q(0)
    for j in sorted(range(len(coeff)), key=lambda j: coeff[j] / weights[j], reverse=True):
        take = min(weights[j] * (hi[j] - lo[j]), max(Q(0), (room if coeff[j] > 0 else need) - used))
        point[j] += take / weights[j]
        used += take
    if used < need:
        raise Refuse
    return point


class Certificate:
    def __init__(
        self,
        weights,
        matrix,
        lo,
        hi,
        mass_lo,
        mass_hi,
        fuel,
        error0,
        error1,
        flux_slack,
        fuel_slack,
        work,
    ):
        self.v, self.g, self.lo, self.hi = weights, matrix, lo, hi
        self.nlo, self.nhi, self.fuel, self.work = mass_lo, mass_hi, fuel, work
        self.e = error0
        self.s = [(fuel + fuel_slack) * flux_slack + fuel * x for x in error1]

    def maximize(self, h):
        p = support_point(h, self.v, self.lo, self.hi, self.nlo, self.nhi, self.work)
        return sum(x * c for x, c in zip(p, h)), p

    def vector_bound(self, vector):
        self.work.charge(len(vector) ** 2)
        y = [Q(float(x)) for x in vector]
        if any(x < 0 for x in y) or not any(y):
            raise Refuse
        debit = sum(x * s for x, s in zip(y, self.s))
        reserve = -self.maximize([-x for x in y])[0] - debit
        if reserve <= 0:
            raise Refuse
        numerator = [
            self.fuel * sum(y[i] * row.get(j, Q(0)) for i, row in enumerate(self.g))
            for j in range(len(y))
        ]
        error = self.fuel * sum(x * e for x, e in zip(y, self.e))
        bound = Q(0)
        # Finite Dinkelbach steps; no LP value, eigenvalue or arbitrary seed.
        for _ in range(128):
            score, point = self.maximize([c - bound * x for c, x in zip(numerator, y)])
            residual = score + error + bound * debit
            if residual <= 0:
                return upper(bound)
            den = sum(x * p for x, p in zip(y, point)) - debit
            if den <= 0:
                raise Refuse
            next_bound = upper((sum(c * p for c, p in zip(numerator, point)) + error) / den)
            if next_bound <= bound:
                raise Refuse
            bound = next_bound
        raise Refuse

    def bound(self):
        import numpy as np

        n = len(self.v)
        y = np.ones(n, dtype=float) / n
        for _ in range(256):
            self.work.charge(n + sum(map(len, self.g)))
            z = y.copy()
            for i, row in enumerate(self.g):
                for j, g in row.items():
                    z[j] += float(g) * y[i]
            total = float(z.sum())
            if not math.isfinite(total) or total <= 0:
                raise Refuse
            y = z / total
        try:
            perron = self.vector_bound(y)
        except Refuse:
            perron = None
        try:
            weighted = self.vector_bound(self.v)
        except Refuse:
            weighted = None
        available = [b for b in (perron, weighted) if b is not None]
        if not available:
            raise Refuse
        best = min(available)
        if weighted is not None and (perron is None or weighted < perron):
            try:
                best = self._proposal_lp(best)
            except (Refuse, ValueError, TypeError, OverflowError, MemoryError, ImportError):
                # The optional proposer cannot invalidate a completed certificate.
                pass
        return best

    def _proposal_lp(self, incumbent):
        """LP feasibility proposes y only. An exact certificate is mandatory."""
        import time
        import warnings

        import numpy as np
        from scipy.optimize import OptimizeWarning, linprog

        from discopt.solver import _role2_deadline_inf

        n = len(self.v)
        # The support dual includes both mass endpoints, and signed lower bounds.
        # Variables: y(n), price, positive residual(n), mass-price epigraph.
        g = np.zeros((n, n))
        for i, row in enumerate(self.g):
            for j, a in row.items():
                g[i, j] = float(a)
        w = np.asarray(list(map(float, self.v)))
        low = np.asarray(list(map(float, self.lo)))
        width = np.asarray([float(b - a) for a, b in zip(self.lo, self.hi)])
        lo_mass = float(self.nlo - sum(v * x for v, x in zip(self.v, self.lo)))
        hi_mass = float(self.nhi - sum(v * x for v, x in zip(self.v, self.lo)))
        eq = np.r_[np.ones(n), 0.0, np.zeros(n + 1)][None, :]
        bounds = [(1e-9, None)] * n + [(None, None)] + [(0, None)] * n + [(None, None)]
        left, right = 0.0, float(incumbent)
        stop = min(self.work.deadline, _role2_deadline_inf(time.perf_counter() + 1.0))
        for _ in range(32):
            if time.perf_counter() >= stop:
                break
            self.work.charge(n * n)
            trial = (left + right) / 2
            a = float(self.fuel) * g.T - trial * np.eye(n)
            rows = np.hstack([a, -w[:, None], -np.eye(n), np.zeros((n, 1))])
            row_lo = np.r_[np.zeros(n), lo_mass, np.zeros(n), -1.0]
            row_hi = np.r_[np.zeros(n), hi_mass, np.zeros(n), -1.0]
            objective_row = np.r_[
                a.T @ low
                + float(self.fuel) * np.asarray(list(map(float, self.e)))
                + trial * np.asarray(list(map(float, self.s))),
                0.0,
                width,
                1.0,
            ]
            with warnings.catch_warnings():
                # HiGHS accepts this forwarded option; keep all other warnings.
                warnings.filterwarnings(
                    "ignore",
                    message=r"Unrecognized options detected:.*threads.*",
                    category=OptimizeWarning,
                )
                result = linprog(
                    np.zeros(2 * n + 2),
                    A_ub=np.vstack([rows, row_lo, row_hi, objective_row]),
                    b_ub=np.zeros(n + 3),
                    A_eq=eq,
                    b_eq=[1.0],
                    bounds=bounds,
                    method="highs-ds",
                    options={
                        "maxiter": 10000,
                        "threads": 1,
                        "time_limit": max(0.001, stop - time.perf_counter()),
                    },
                )
            if result.success:
                try:
                    certified = self.vector_bound(result.x[:n])
                except Refuse:
                    left = trial
                    continue
                incumbent = min(incumbent, certified)
                right = min(trial, float(certified))
            else:
                left = trial
        return incumbent


def publication(data, profile, work):
    """Solve the reviewed uniform fuel bounds, then the terminal certificate."""
    n, nt = data.n, data.nt
    fresh, weights = data.fresh, data.weights[-1]
    eps_n = [r.band(r.rhs) for r in data.norm]
    boxes = []
    for t in range(nt):
        work.charge(20 * n)
        en, tn = eps_n[t]
        if tn >= 1:
            raise Refuse
        cap = []
        for i, r in enumerate(data.peaks[t]):
            ep, tp = r.band(next(iter(r.terms.values())))
            if tp >= 1:
                raise Refuse
            cap.append(upper(((1 + tp) * data.cap[t][i] + ep) / (1 - tp)))
        ww = data.weights[t]
        positive = sum(v * max(Q(0), c) for v, c in zip(ww, cap))
        negative = upper(max(Q(0), ((1 + tn) * positive - 1 + en + tn) / (1 - tn)))
        low = [lower(-negative / v) for v in ww]
        boxes.append((low, cap, [max(abs(a), abs(b)) for a, b in zip(low, cap)]))
    dk = max(max(Q(0), -profile.floor(data.lower[k])) for chain in data.chains for k in chain)
    dp = max(max(Q(0), -profile.floor(data.lower[p])) for group in data.flux for p in group)
    q, debit, anchor = Q(1), Q(0), max(fresh, dk)
    for t in range(nt - 1):
        rates, lows, powers = data.rates[t], boxes[t][0], boxes[t][2]
        qs, es = [], []
        for i in range(n):
            eb, tb = data.burns[t][i].band(data.burns[t][i].terms[(data.chains[i][t + 1],)])
            if tb >= 1:
                raise Refuse
            a, p = rates[i], powers[i]
            qs.append(upper((1 + tb + a * dp) / (1 - tb)))
            es.append(upper((eb + tb * a * p) / (1 - tb)))
            anchor = max(anchor, upper((a * (-lows[i]) + eb + tb * (dk + a * p)) / (1 - tb)))
        q, debit = upper(max(qs) * q), upper(max(qs) * debit + max(es))
    reload_bands = [r.band(r.terms[(data.chains[i][0],)]) for i, r in enumerate(data.reload)]
    if any(t >= 1 for _, t in reload_bands):
        raise Refuse
    # Lattice checks are on each actually used selector equation, including copies.
    for row in data.selector_rows:
        if not row.rhs:
            raise Refuse
        scale = row.rhs
        en, tn = row.band(scale)
        coeff = {k: c / scale for k, c in row.terms.items()}
        error = en + tn * (1 + sum(abs(c) * (1 + data.distance[k[0]]) for k, c in coeff.items()))
        error += sum(abs(c) * data.distance[k[0]] for k, c in coeff.items())
        if error >= spacing([Q(1)] + list(coeff.values())):
            raise Refuse
    condition = Q(0)
    if data.kind == 1:
        ar = max(upper(e / (1 - t)) for e, t in reload_bands)
        br = max(
            upper((2 * t + (1 + t) * sum(data.distance[y] for y in data.selectors[i])) / (1 - t))
            for i, (e, t) in enumerate(reload_bands)
        )
        aa = ba = Q(0)
        for h, row in data.averages.items():
            ea, ta = row.band(row.terms[(h,)])
            if ta >= 1:
                raise Refuse
            leak = sum(
                weights[i] * data.distance[y] for i, y in enumerate(data.average_selectors[h])
            )
            aa = max(aa, upper(ea / (1 - ta)))
            ba = max(ba, upper((2 * ta + (1 + ta) * leak) / (1 - ta)))
        mult, off = upper(q * (1 + br)), upper(q * ar + debit)
        edge0 = upper(q * ar + debit + aa + ba * off)
        edge1 = upper(q * br + ba * mult)
        series = Q(0)
        power = Q(1)
        for _ in range(data.depth - 1):
            series = upper(series + power)
            power = upper(power * q)
        condition = upper(series * edge1)
        if condition >= 1:
            raise Refuse
        old_cap = upper((power * anchor + series * edge0) / (1 - condition))
        fuel = upper(mult * old_cap + off)
        dr, da = upper(ar + br * old_cap), upper(aa + ba * fuel)
        loss = Q(0)
        for t in range(nt - 1):
            step = Q(0)
            for i in range(n):
                r = data.burns[t][i]
                eb, tb = r.band(r.terms[(data.chains[i][t + 1],)])
                a = data.rates[t][i]
                step = max(
                    step, upper(a * boxes[t][1][i] + eb + tb * (2 * fuel + a * boxes[t][2][i]))
                )
            loss = upper(loss + step)
        floor = max(
            min(profile.floor(data.lower[k]) for chain in data.chains for k in chain),
            lower(fresh - data.depth * (dr + loss) - (data.depth - 1) * da),
        )
    elif data.kind == 2:
        floor = min(profile.floor(data.lower[k]) for chain in data.chains for k in chain)
        if floor <= 0:
            raise Refuse
        partial = []
        for i in range(n):
            qq, ee = Q(1), Q(0)
            trajectory = [(qq, ee)]
            for t in range(nt - 1):
                r = data.burns[t][i]
                eb, tb = r.band(r.terms[(data.chains[i][t + 1],)])
                factor = upper(
                    (1 + tb - data.rates[t][i] * profile.floor(data.lower[data.flux[t][i]]))
                    / (1 - tb)
                )
                if factor < 0:
                    raise Refuse
                ee = upper(factor * ee + (eb + tb * data.rates[t][i] * boxes[t][2][i]) / (1 - tb))
                qq = upper(factor * qq)
                trajectory.append((qq, ee))
            partial.append(trajectory)
        donors = data.donors
        q2 = max((partial[j][-1][0] for j in donors), default=Q(0))
        e2 = max((partial[j][-1][1] for j in donors), default=Q(0))
        gg = hh = Q(0)
        for i, (er, tr) in enumerate(reload_bands):
            node = data.node_rows[i]
            en, tn = node.band(node.rhs)
            if tn >= 1:
                raise Refuse
            distance = sum(data.distance[y] for y in data.selectors[i])
            negative = sum(data.negative[y] for y in data.selectors[i])
            alias_difference = 2 * sum(
                max(Q(0), data.distance[y] - profile.integral) for y in data.selectors[i]
            )
            mass = min(
                1 + distance, upper((1 + en + tn + 2 * negative) / (1 - tn) + alias_difference)
            )
            gg = max(gg, upper((1 + tr) * mass / (1 - tr)))
            hh = max(hh, upper(er / (1 - tr)))
        condition = upper(gg * q2)
        if condition >= 1:
            raise Refuse
        initial = max(upper(gg * fresh + hh), upper((gg * e2 + hh) / (1 - condition)))
        fuel = max(upper(qq * initial + ee) for trajectory in partial for qq, ee in trajectory)
    else:
        initial = Q(0)
        for i, (er, tr) in enumerate(reload_bands):
            fresh_selector = data.fresh_selectors[i]
            chis, errors, negs = [], [], []
            for y, z, row in data.amount_rows[i]:
                ez, tz = row.band(row.terms[(z,)])
                if tz >= 1:
                    raise Refuse
                chis.append(upper((1 + tz) / (1 - tz)))
                errors.append(upper((fresh * (1 + tz) * data.distance[y] + ez) / (1 - tz)))
                negs.append(max(Q(0), -profile.floor(data.lower[z])))
            total = upper(
                fresh * max([Q(1)] + chis) + fresh * data.distance[fresh_selector] + sum(errors)
            )
            initial = max(
                initial,
                upper(
                    (
                        (1 + tr) * total
                        + er
                        + 2 * tr * (fresh * data.negative[fresh_selector] + sum(negs))
                    )
                    / (1 - tr)
                ),
            )
        fuel = upper(q * max(anchor, initial) + debit)
        floor = min(profile.floor(data.lower[k]) for chain in data.chains for k in chain)
    if floor <= 0 or fuel < 0:
        raise Refuse
    low = [max(endpoint, lower(-fuel * dp)) for endpoint in boxes[-1][0]]
    cap = boxes[-1][1]
    powers = [max(abs(a), abs(b)) for a, b in zip(low, cap)]
    en, tn = eps_n[-1]
    eta = upper(en + tn * (1 + sum(v * p for v, p in zip(weights, powers))))
    error0, error1 = [], []
    for i, row in enumerate(data.eigen):
        key = tuple(sorted([data.target, data.flux[-1][i]]))
        ee, te = row.band(row.terms[key])
        error0.append(upper(ee + te * sum(g * powers[j] for j, g in data.matrix[i].items())))
        error1.append(upper(te * max(dp, abs(cap[i]) / floor)))
    certificate = Certificate(
        weights,
        data.matrix,
        low,
        cap,
        lower(1 - eta),
        upper(1 + eta),
        fuel,
        error0,
        error1,
        dp,
        dk,
        work,
    )
    bound = certificate.bound()
    return bound, {
        "formulation": data.kind,
        "fuel_upper": float(fuel),
        "fuel_lower": float(floor),
        "condition": float(condition),
    }
