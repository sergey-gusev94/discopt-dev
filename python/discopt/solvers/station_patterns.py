"""Exact station-pattern proofs for shared-service assignment models.

The model class: items assigned to stations by binaries, exclusive capacity
modes per station with selector binaries and utilizations, one service
variable per station, the M/M/1 capacity law in one of its four stored forms,
and an affine objective. Recognition proves the class on the stored rows read
as exact rationals; anything else declines.

Every feasible point is a choice of one station pattern (mode, item subset)
per station, and each pattern has an exact cost. Floating master LPs and
floating pricing only choose item prices and propose patterns. The proof is
exact: rational prices, exact pricing of every station, complete lists of
the patterns below the reduced-cost gap, and an exact-cover search over them.
It returns either the proved optimum with an exactly feasible witness or
nothing; it never returns a partial bound. Publication goes through
:func:`discopt.solvers._publication.exact_optimum`.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass
from fractions import Fraction as Q

from discopt._feature_markers import feature_marker

NAME = "shared-service-models"

#: Cooperative deadline of the whole attempt, capped by the remaining time.
SECONDS = 2.0
#: Work limits: setup units, search nodes, proposal rounds, retained patterns.
SETUP_LIMIT = 2_000_000
NODE_LIMIT = 2_000_000
PROPOSAL_NODES = 1_500_000
ROUNDS = 128
MAX_PATTERNS = 100_000
MAX_ITEMS = 128
#: Exact supports per mode, at the loads C(1 - 2^(-h/4)).
SUPPORTS = 24
#: Search nodes of the pool start (switch ``DISCOPT_SHARED_SERVICE_MODELS_POOL``,
#: on by default, ``=0`` turns it off), at most. With the pool start, the setup
#: budget also doubles.
POOL_NODES = NODE_LIMIT // 20


class Refuse(Exception):
    """Outside the class, or out of budget: publish nothing."""


def require(ok, reason):
    if not ok:
        raise Refuse(reason)


class Work:
    """Setup units, search nodes and the deadline of one attempt."""

    def __init__(self, deadline, pool=False):
        self.deadline = deadline
        self.setup = 0
        self.nodes = 0
        self.pool = pool
        self.setup_limit = 2 * SETUP_LIMIT if pool else SETUP_LIMIT

    def charge(self, count=1):
        self.setup += count
        require(self.setup <= self.setup_limit, "setup budget")
        require(time.perf_counter() < self.deadline, "deadline")

    def tick(self, count=1):
        self.nodes += count
        require(self.nodes <= NODE_LIMIT, "node budget")
        if count > 1 or not self.nodes & 127:
            require(time.perf_counter() < self.deadline, "deadline")


@dataclass
class Mode:
    t: int
    y: int
    K: Q
    b: Q
    c: Q
    alpha: Q
    upper: Q  # least of the off-link ceiling and the utilization's upper bound


@dataclass
class Station:
    s: int
    F: Q
    lo: Q
    hi: Q | None
    z: list
    d: list
    a: list
    modes: list


@dataclass
class Source:
    stations: list
    items: int
    offset: Q
    rows: list  # (polynomial, denominator, sense) of every stored row, exact
    objective: dict
    columns: int


def _sense(con):
    return getattr(con.sense, "value", con.sense)


def _pair(a, b):
    return tuple(sorted((a, b)))


def capture(model):
    """Recognize the complete model class on the stored rows, or refuse.

    Every row and every column must have exactly one role. The source parser's
    declines, including its operation budget, are refusals.
    """
    from discopt._relax.shared_service import Decline

    try:
        return _capture(model)
    except Decline as exc:
        raise Refuse("source structure") from exc


def _capture(model):
    from discopt._relax.shared_service import Parser, _discover
    from discopt.modeling.core import Constraint, ObjectiveSense, VarType
    from discopt.solvers._publication import _SIDE_SEMANTICS
    from discopt.validation.feasibility import has_declared_logic

    vs = model._variables
    require(model._objective is not None, "objective")
    require(model._objective.sense == ObjectiveSense.MINIMIZE, "objective sense")
    # Rows, objectives or values outside the expression graph.
    require(not any(getattr(model, name, None) for name in _SIDE_SEMANTICS), "source layout")
    require(all(v.shape == () for v in vs), "scalar columns")
    require(not has_declared_logic(model), "declared logic")
    groups, _, proof = _discover(model)
    require(groups and proof is not None, "capacity structure")
    parser = Parser(model)
    objective, den = parser.expression(model._objective.expression)
    require(den == {(): Q(1)} and all(len(k) <= 1 for k in objective), "linear objective")
    rows = []
    for con in model._constraints:
        parser.charge()
        require(type(con) is Constraint and con.rhs == 0, "source row")
        p, den = parser.expression(con.body)
        sense = _sense(con)
        require(sense in ("==", "<=", ">="), "row sense")
        rows.append((p, den, con, sense))
    binary = {
        j
        for j, v in enumerate(vs)
        if v.var_type in (VarType.BINARY, VarType.INTEGER) and float(v.lb) == 0 and float(v.ub) == 1
    }
    affine = []
    for p, den, con, sense in rows:
        parser.charge(1 + len(p))
        if den == {(): Q(1)} and all(len(k) <= 1 for k in p):
            affine.append((p, con, sense))
    items, item_of, used = [], {}, set()
    for p, con, sense in affine:
        terms = {k[0]: a for k, a in p.items() if k}
        if sense != "==" or not terms or not all(j in binary for j in terms):
            continue
        a = next(iter(terms.values()))
        if a <= 0 or p.get((), 0) != -a or any(v != a for v in terms.values()):
            continue
        for j in terms:
            require(j not in item_of, "assignment overlap")
            item_of[j] = len(items)
        items.append(p)
        used.add(id(con))
    require(items, "assignments")
    require(len(items) <= MAX_ITEMS, "item count")
    stations, roles = [], set()
    capacities, links, packs = proof
    for group in groups:
        parser.charge(1 + len(group))
        s = group[0].service
        require(
            vs[s].var_type == VarType.CONTINUOUS
            and s not in roles
            and float(vs[s].lb) >= 0
            and objective.get((s,), 0) > 0,
            "service ownership",
        )
        roles.add(s)
        modes = []
        for m in group:
            require(
                vs[m.load].var_type == VarType.CONTINUOUS
                and m.load not in roles
                and m.indicator not in roles
                and m.indicator in binary
                and float(vs[m.load].lb) == 0
                and objective.get((m.load,), 0) == 0,
                "mode ownership",
            )
            roles.update((m.load, m.indicator))
            p, den, con, sign, q = capacities[m]
            st = _pair(s, m.load)
            forms = (
                {st: q, (m.load,): q * m.c, (s,): -q * m.alpha},
                {st: q, (m.load,): q * m.c, _pair(s, m.indicator): -q * m.alpha},
                {st: q, _pair(m.load, m.indicator): q * m.c, _pair(s, m.indicator): -q * m.alpha},
            )
            require(p in forms and _sense(con) != "==", "capacity identity")
            link, lc, _ = links[(m.load, m.indicator)]
            require(set(link) == {(m.load,), (m.indicator,)} and _sense(lc) != "==", "off link")
            ceiling = -link[(m.indicator,)] / link[(m.load,)]
            ub = float(vs[m.load].ub)
            upper = min(Q(ub), ceiling) if math.isfinite(ub) else ceiling
            require(ceiling > 0 and upper > 0, "utilization bound")
            modes.append(
                Mode(
                    m.load,
                    m.indicator,
                    Q(0),
                    objective.get((m.indicator,), Q(0)),
                    m.c,
                    m.alpha,
                    upper,
                )
            )
            used.update((id(con), id(lc)))
        pack, pc, _ = packs[group]
        a = -pack.get((), Q(0))
        require(
            a > 0 and pack == {(): -a, **{(m.y,): a for m in modes}} and _sense(pc) != "==",
            "packing identity",
        )
        used.add(id(pc))
        ts = {m.t for m in modes}
        loads = []
        for p, con, sense in affine:
            parser.charge(1 + len(p))
            sign = -1 if sense == ">=" else 1
            p = {k: sign * a for k, a in p.items()}
            if p.get((), 0) != 0:
                continue
            neg = {k[0] for k, a in p.items() if k and a < 0}
            pos = {k[0] for k, a in p.items() if k and a > 0}
            if neg == ts and pos and pos <= item_of.keys():
                loads.append((p, con))
        require(len(loads) == 1, "station load")
        load, lc = loads[0]
        z, d, a = [None] * len(items), [Q(0)] * len(items), [Q(0)] * len(items)
        for key, v in load.items():
            j = key[0]
            if v > 0:
                i = item_of[j]
                require(z[i] is None and j not in roles, "assignment alias")
                z[i], d[i], a[i] = j, v, objective.get((j,), Q(0))
                roles.add(j)
            else:
                for m in modes:
                    if m.t == j:
                        m.K = -v
        require(all(j is not None for j in z), "complete station assignments")
        used.add(id(lc))
        hi = float(vs[s].ub)
        stations.append(
            Station(
                s,
                objective[(s,)],
                Q(float(vs[s].lb)),
                Q(hi) if math.isfinite(hi) else None,
                z,
                d,
                a,
                modes,
            )
        )
    for i, p in enumerate(items):
        require(len(p) == len(stations) + 1, "assignment row identity")
        for st in stations:
            require((st.z[i],) in p, "assignment row identity")
    require(len(roles) == len(vs) and len(used) == len(rows), "complete ownership")
    return Source(
        stations,
        len(items),
        objective.get((), Q(0)),
        [(p, den, sense) for p, den, _, sense in rows],
        objective,
        len(vs),
    )


# --- Exact station costs -----------------------------------------------------------


def cost(st, mode, chosen):
    """The exact cost of pattern (mode, chosen), or None if it is infeasible.

    ``mode`` -1 is the closed pattern. Lemma ssm:lem-value of the chapter.
    """
    a = sum((st.a[i] for i in chosen), Q(0))
    if mode < 0:
        return st.F * st.lo if not chosen else None
    m = st.modes[mode]
    D = sum((st.d[i] for i in chosen), Q(0))
    C = m.K * m.alpha
    if D >= C or D > m.K * m.upper:
        return None
    service = max(st.lo, m.c * D / (C - D))
    if st.hi is not None and service > st.hi:
        return None
    return m.b + a + st.F * service


def point(source, choice):
    """The exactly feasible point of a pattern choice, by Lemma ssm:lem-value."""
    x = [Q(0)] * source.columns
    for st, (k, chosen) in zip(source.stations, choice):
        x[st.s] = st.lo
        for i in chosen:
            x[st.z[i]] = Q(1)
        if k >= 0:
            m = st.modes[k]
            D = sum((st.d[i] for i in chosen), Q(0))
            x[m.y] = Q(1)
            x[m.t] = D / m.K
            x[st.s] = max(st.lo, m.c * D / (m.K * m.alpha - D))
    return x


def _greedy(source, work):
    """Assign items by decreasing demand, each at its cheapest increase."""
    stations = source.stations
    chosen = [(-1, ()) for _ in stations]
    costs = [cost(st, -1, ()) for st in stations]
    for i in sorted(range(source.items), key=lambda i: stations[0].d[i], reverse=True):
        best = None
        for j, st in enumerate(stations):
            subset = chosen[j][1] + (i,)
            for k in range(len(st.modes)):
                work.tick()
                v = cost(st, k, subset)
                if v is not None and (best is None or v - costs[j] < best[0]):
                    best = (v - costs[j], j, k, v)
        require(best is not None, "greedy cover")
        _, j, k, v = best
        chosen[j] = (k, tuple(sorted(chosen[j][1] + (i,))))
        costs[j] = v
    return chosen, source.offset + sum(costs)


# --- Mode data shared by the searches ---------------------------------------------------


def _load_cap(st, m):
    """The largest feasible load of mode ``m``, or None if no load is feasible.

    Service grows with the load, so the service ceiling is a load ceiling.
    """
    cap = m.K * m.upper
    if st.hi is not None:
        if st.lo > st.hi:
            return None
        C = m.K * m.alpha
        cap = min(cap, st.hi * C / (m.c + st.hi))
    return cap


def _remaining(work):
    seconds = work.deadline - time.perf_counter()
    require(seconds > 0, "deadline")
    return seconds


# --- Floating proposals (no proof authority) ----------------------------------------


def _propose(st, pi, work):
    """The pattern of least floating reduced cost that a floating search finds."""
    from discopt._rust import service_propose

    n = len(pi)
    best_value, best = float(st.F * st.lo), (-1, ())
    d = [float(v) for v in st.d]
    q = [float(a) - p for a, p in zip(st.a, pi)]
    for k, m in enumerate(st.modes):
        work.charge(72 * n + 32)
        cap = _load_cap(st, m)
        if cap is None:
            continue
        subset, nodes = service_propose(
            d,
            q,
            float(st.F * m.c),
            float(m.K * m.alpha),
            float(cap),
            float(m.b),
            float(st.F * st.lo),
            best_value,
            _remaining(work),
            NODE_LIMIT - work.nodes,
        )
        work.tick(nodes)
        if subset is None:
            continue
        exact = cost(st, k, subset)
        if exact is not None:
            value = float(exact) - sum(pi[i] for i in subset)
            if value < best_value:
                best_value, best = value, (k, tuple(sorted(subset)))
    return best


def _prices(source, chosen, work):
    """Item prices from a restricted master LP grown by floating proposals."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import csc_matrix

    stations, n = source.stations, source.items
    pool = {(j, k, subset): cost(stations[j], k, subset) for j, (k, subset) in enumerate(chosen)}
    for j, st in enumerate(stations):
        work.charge(n + 1)
        pool[(j, -1, ())] = cost(st, -1, ())
        for i in range(n):
            for k in range(len(st.modes)):
                value = cost(st, k, (i,))
                if value is not None:
                    pool[(j, k, (i,))] = value
    pi = None
    for _ in range(ROUNDS):
        # With the pool start, proposals also stop at three quarters of the
        # setup budget, leaving the rest to the exact phase.
        if pi is not None and (
            work.nodes >= PROPOSAL_NODES or work.pool and work.setup >= work.setup_limit * 3 // 4
        ):
            break
        keys = sorted(pool)
        work.charge(len(keys) * (n + 2))
        rows, cols = [], []
        for col, (j, _, subset) in enumerate(keys):
            rows.append(n + j)
            cols.append(col)
            rows.extend(subset)
            cols.extend([col] * len(subset))
        A = csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(n + len(stations), len(keys)))
        iterations = work.setup_limit - work.setup
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = linprog(
                [float(pool[key]) for key in keys],
                A_eq=A,
                b_eq=np.ones(n + len(stations)),
                bounds=(0, None),
                method="highs-ds",
                options={
                    "time_limit": _remaining(work),
                    "parallel": False,
                    "maxiter": max(1, iterations),
                },
            )
        used = getattr(result, "nit", None)
        require(isinstance(used, (int, np.integer)) and used >= 0, "LP iteration count")
        work.charge(int(used))
        require(result.success, "proposal LP")
        pi = [float(v) for v in result.eqlin.marginals[:n]]
        require(all(math.isfinite(v) for v in pi), "proposal prices")
        old = len(pool)
        for j, st in enumerate(stations):
            k, subset = _propose(st, pi, work)
            if (j, k, subset) not in pool:
                pool[(j, k, subset)] = cost(st, k, subset)
        require(len(pool) <= MAX_PATTERNS, "pattern storage")
        if len(pool) == old:
            break
    require(pi is not None, "proposal prices")
    return [Q(v) for v in pi], pool


def _pool_start(source, pool, pi, chosen, upper, work):
    """The cheapest choice among the proposal patterns, if cheaper than ``chosen``.

    The patterns are priced exactly at the final item prices, and the exact
    cover kernel searches them within ``POOL_NODES`` nodes; an unfinished
    search keeps the cheapest choice it found. The choice only lowers the
    upper bound that sets the list thresholds; it proves nothing.
    """
    from discopt._rust import service_cover

    stations, n = source.stations, source.items
    keys = sorted(pool)
    work.charge(len(keys) * (n + 1))
    reduced = [pool[key] - sum((pi[i] for i in key[2]), Q(0)) for key in keys]
    mu = [None] * len(stations)
    for (j, _, _), value in zip(keys, reduced):
        if mu[j] is None or value < mu[j]:
            mu[j] = value
    lower = source.offset + sum(pi, Q(0)) + sum(mu, Q(0))
    if lower >= upper:
        return chosen, upper
    patterns = []
    for (j, _, items), value in zip(keys, reduced):
        e = value - mu[j]
        patterns.append((j, list(items), str(e.numerator), str(e.denominator)))
    gap = upper - lower
    answer, nodes, _ = service_cover(
        n,
        len(stations),
        patterns,
        (str(gap.numerator), str(gap.denominator)),
        _remaining(work),
        min(POOL_NODES, NODE_LIMIT - work.nodes - 1),
    )
    work.tick(nodes)
    if answer is None:
        return chosen, upper
    num, den, picks = answer
    winner = [keys[p] for p in picks]
    require(sorted(j for j, _, _ in winner) == list(range(len(stations))), "pool cover")
    require(sorted(i for _, _, items in winner for i in items) == list(range(n)), "pool cover")
    value = source.offset + sum((cost(stations[j], k, items) for j, k, items in winner), Q(0))
    require(value == lower + Q(int(num), int(den)) and value < upper, "pool cover")
    return [(k, items) for _, k, items in sorted(winner)], value


# --- Exact pricing and threshold lists ------------------------------------------------


def _scaled(values):
    """Integers over one common positive denominator, as decimal strings."""
    den = 1
    for v in values:
        den = math.lcm(den, v.denominator)
    require(den.bit_length() < 4096, "support precision")
    return [str(v.numerator * (den // v.denominator)) for v in values], str(den)


class _Station:
    """Exact reduced costs of one station's patterns at fixed prices.

    Item costs and loads are integer numerators over common denominators, so a
    pattern costs a few rational operations instead of one per item.
    """

    def __init__(self, st, pi):
        self.st = st
        q = [a - p for a, p in zip(st.a, pi)]
        self.qd = math.lcm(*(v.denominator for v in q))
        self.dd = math.lcm(*(v.denominator for v in st.d))
        require(self.qd.bit_length() < 4096 and self.dd.bit_length() < 4096, "price precision")
        self.qn = [v.numerator * (self.qd // v.denominator) for v in q]
        self.dn = [v.numerator * (self.dd // v.denominator) for v in st.d]

    def reduced(self, k, items):
        """The exact reduced cost of pattern (k, items), or None if it is infeasible."""
        st = self.st
        value = Q(sum(self.qn[i] for i in items), self.qd)
        if k < 0:
            return st.F * st.lo + value if not items else None
        m = st.modes[k]
        D = Q(sum(self.dn[i] for i in items), self.dd)
        C = m.K * m.alpha
        if D >= C or D > m.K * m.upper:
            return None
        service = max(st.lo, m.c * D / (C - D))
        if st.hi is not None and service > st.hi:
            return None
        return m.b + value + st.F * service

    def search(self, k, work):
        """The exact kernel data of mode ``k``, or None if it has no feasible load.

        Items are ordered by reduced cost per unit load. Each support is a
        tangent of the convex service cost at a rational load, or its floor,
        read as a linear lower bound on the reduced cost of every subset of
        smaller load than the pole (equation ssm:price of the chapter).
        """
        st, m = self.st, self.st.modes[k]
        n = len(self.qn)
        cap = _load_cap(st, m)
        if cap is None:
            return None
        work.charge(72 * n + 32)
        qn, qd, dn, dd = self.qn, self.qd, self.dn, self.dd
        order = sorted(range(n), key=lambda i: Q(qn[i] * dd, dn[i] * qd))
        C = m.K * m.alpha
        floor = st.F * st.lo
        supports = []
        for h in range(SUPPORTS):
            x = Q(float(C) * (1 - 0.5 ** (h / 4)))
            if not x < C:
                continue
            g = st.F * m.c * C / (C - x) ** 2
            v = st.F * m.c * x / (C - x)
            if v < floor:
                v, g = floor, Q(0)
            work.charge(3 * n + 4)
            # term_i = q_i + g d_i over the denominator qd * gd * dd.
            constant = m.b + v - g * x
            base = qd * g.denominator * dd
            den = math.lcm(base, constant.denominator)
            require(den.bit_length() < 4096, "support precision")
            scale = den // base
            gq = g.numerator * qd
            gd = g.denominator * dd
            terms = [str((qn[i] * gd + gq * dn[i]) * scale) for i in order]
            supports.append(
                (str(constant.numerator * (den // constant.denominator)), str(den), terms)
            )
        unit = math.lcm(C.denominator, cap.denominator, dd)
        weights = [str(dn[i] * (unit // dd)) for i in order]
        capacity = C.numerator * (unit // C.denominator)
        top = cap.numerator * (unit // cap.denominator)
        fixed, den = _scaled([m.b, floor, st.F * m.c, Q(1, qd)])
        q = [str(qn[i] * int(fixed[3])) for i in order]
        return order, weights, str(capacity), str(top), supports, (*fixed[:3], den, q)


def _search(exact, k, work, limit, listing):
    """Run the exact kernel on mode ``k``; returns (value, subsets as item lists)."""
    from discopt._rust import service_price

    data = exact.search(k, work)
    if data is None:
        return limit, []
    order, weights, capacity, cap, supports, leaf = data
    num, den, found, nodes, complete = service_price(
        weights,
        capacity,
        cap,
        supports,
        leaf,
        (str(limit.numerator), str(limit.denominator)),
        listing,
        MAX_PATTERNS,
        _remaining(work),
        NODE_LIMIT - work.nodes,
    )
    work.tick(nodes)
    require(complete, "exact search incomplete")
    return Q(int(num), int(den)), [tuple(sorted(order[p] for p in subset)) for subset in found]


def _reduced(exact, k, items):
    value = exact.reduced(k, items)
    require(value is not None, "kernel pattern feasibility")
    return value


def _station_minimum(exact, work):
    """The exact least reduced cost over all patterns of the station."""
    best = exact.reduced(-1, ())
    for k in range(len(exact.st.modes)):
        value, found = _search(exact, k, work, best, listing=False)
        if found:
            require(len(found) == 1 and _reduced(exact, k, found[0]) == value, "kernel minimum")
            best = value
        else:
            require(value == best, "kernel minimum")
    return best


def _station_list(exact, threshold, work):
    """Every pattern of the station with reduced cost below ``threshold``.

    Returns (mode, items, reduced cost) triples.
    """
    closed = exact.reduced(-1, ())
    listed = [(-1, (), closed)] if closed < threshold else []
    for k in range(len(exact.st.modes)):
        _, found = _search(exact, k, work, threshold, listing=True)
        for items in found:
            value = _reduced(exact, k, items)
            require(value < threshold, "kernel listing")
            listed.append((k, items, value))
        require(len(listed) <= MAX_PATTERNS, "pattern storage")
    return listed


# --- The cover search -----------------------------------------------------------------


def _restrict_common(pool, stations, items, work):
    """Remove patterns that conflict with items common to a station's whole list.

    If every listed pattern of station j contains item i, every cover assigns
    i to j, so patterns of other stations that contain i are dropped; this is
    repeated until nothing changes. Every cover of the lists survives. Returns
    False if some station has no pattern left or two stations share a common
    item, which the listed start choice rules out.
    """
    while True:
        owner = [-1] * items
        for j in range(stations):
            own = [p for p in pool if p[0] == j]
            if not own:
                return False
            work.tick(len(own))
            common = set(own[0][2]).intersection(*(p[2] for p in own))
            for i in common:
                if owner[i] not in (-1, j):
                    return False
                owner[i] = j
        work.tick(len(pool))
        kept = [p for p in pool if all(owner[i] in (-1, p[0]) for i in p[2])]
        if len(kept) == len(pool):
            return True
        pool[:] = kept


def prove(source, work):
    """Return ``(optimum, choice)`` with the choice as (mode, items) per station.

    Theorem ssm:thm-certificate of the chapter. Raises Refuse otherwise.
    """
    from discopt._rust import service_cover

    stations, n = source.stations, source.items
    require(0 < n <= MAX_ITEMS and stations, "model size")
    chosen, upper = _greedy(source, work)
    pi, pool = _prices(source, chosen, work)
    if work.pool:
        chosen, upper = _pool_start(source, pool, pi, chosen, upper, work)
    # Release the proposal patterns before the lists grow.
    del pool
    exact = [_Station(st, pi) for st in stations]
    mu = [_station_minimum(e, work) for e in exact]
    lower = source.offset + sum(pi, Q(0)) + sum(mu, Q(0))
    require(lower <= upper, "price check")
    # Lists cover every strict improvement; the incumbent covers ties.
    reduced = {(j, k, items): _reduced(exact[j], k, items) for j, (k, items) in enumerate(chosen)}
    for j in range(len(stations)):
        for k, items, value in _station_list(exact[j], upper - lower + mu[j], work):
            reduced[(j, k, items)] = value
        require(len(reduced) <= MAX_PATTERNS, "pattern storage")
    pool = sorted(reduced)
    require(_restrict_common(pool, len(stations), n, work), "list restriction")
    patterns = []
    for j, k, items in pool:
        e = reduced[(j, k, items)] - mu[j]
        require(e >= 0, "price certificate")
        patterns.append((j, list(items), str(e.numerator), str(e.denominator)))
    gap = upper - lower
    work.charge(len(patterns) * (n + 1))
    answer, nodes, complete = service_cover(
        n,
        len(stations),
        patterns,
        (str(gap.numerator), str(gap.denominator)),
        _remaining(work),
        NODE_LIMIT - work.nodes,
    )
    work.tick(nodes)
    require(complete, "cover search incomplete")
    if answer is not None:
        num, den, picks = answer
        winner = [pool[p] for p in picks]
        require(sorted(j for j, _, _ in winner) == list(range(len(stations))), "kernel cover")
        require(
            sorted(i for _, _, items in winner for i in items) == list(range(n)), "kernel cover"
        )
        value = source.offset + sum((cost(stations[j], k, items) for j, k, items in winner), Q(0))
        require(value == lower + Q(int(num), int(den)) and value < upper, "kernel cover")
        chosen = [(k, items) for _, k, items in sorted(winner)]
        upper = value
    return upper, chosen


# --- Checks and publication -------------------------------------------------------------


def _evaluate(poly, x):
    total = Q(0)
    for key, coefficient in poly.items():
        term = coefficient
        for j in key:
            term *= x[j]
        total += term
    return total


def check_witness(model, source, x, optimum):
    """Whether the rational point satisfies every stored row and bound exactly,
    is integral where required, and has the exact objective ``optimum``."""
    from discopt.modeling.core import VarType

    vs = model._variables
    if len(x) != len(vs):
        return False
    for v, value in zip(vs, x):
        lb, ub = float(v.lb), float(v.ub)
        if math.isfinite(lb) and value < Q(lb) or math.isfinite(ub) and value > Q(ub):
            return False
        if v.var_type in (VarType.BINARY, VarType.INTEGER) and value.denominator != 1:
            return False
    for poly, den, sense in source.rows:
        denominator = _evaluate(den, x)
        if denominator <= 0:
            return False
        value = _evaluate(poly, x)
        if {"==": value != 0, "<=": value > 0, ">=": value < 0}[sense]:
            return False
    return _evaluate(source.objective, x) == optimum


def _down(value):
    """The largest binary64 number at most ``value``."""
    encoded = float(value)
    require(math.isfinite(encoded), "finite optimum")
    if Q(encoded) > value:
        encoded = math.nextafter(encoded, -math.inf)
    return encoded


#: The options this entry honours. An explicit start point of either entry
#: (``initial_point``, ``initial_solution``, ``warm_start``) defers to the
#: ordinary route, which validates and uses it.
_OPTIONS = {
    "time_limit",
    "gap_tolerance",
    "abs_gap_tolerance",
    "threads",
    "deterministic",
    "max_nodes",  # a root proof uses no search nodes
}


def _valid_options(kwargs):
    """Whether the ordinary route would accept these option values.

    Anything it might reject defers to it, so this entry never answers a call
    that the switched-off solver refuses.
    """
    from discopt.solver import _validate_solve_budgets

    max_nodes = kwargs.get("max_nodes", 1)
    if (
        type(max_nodes) is not int
        or max_nodes <= 0
        or type(kwargs.get("threads", 1)) is not int
        or type(kwargs.get("deterministic", False)) is not bool
    ):
        return False
    try:
        _validate_solve_budgets(kwargs.get("gap_tolerance", 1e-4), kwargs.get("time_limit", 3600.0))
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def try_solve(model, args, kwargs):
    """Return a proved optimum of the caller's model as a SolveResult, or None.

    Runs in the outermost solve owner, before any step changes the model. A
    refusal changes nothing except that, once the model class was recognized,
    the attempt's time is deducted from ``kwargs["time_limit"]``. Reports the
    marker line: applicable means the model class was recognized, acted means
    a proved optimum is returned.
    """
    from discopt.modeling.core import _SOLVE_DEPTH
    from discopt.solver_tuning import _env_flag
    from discopt.solvers import _publication

    if (
        args
        or set(kwargs) - _OPTIONS
        or not _valid_options(kwargs)
        or _SOLVE_DEPTH.get() > 1
        or _publication.recentred(model)
    ):
        return None
    started = time.perf_counter()
    matched = []
    result = None
    try:
        time_limit = float(kwargs.get("time_limit", 3600.0))
        gap_tolerance = float(kwargs.get("gap_tolerance", 1e-4))
        abs_gap_tolerance = kwargs.get("abs_gap_tolerance")
        if math.isfinite(time_limit) and time_limit > 0:
            # Deterministic mode drops this wall sub-budget and keeps the work
            # limits; the caller's time limit still stops the attempt.
            deterministic = kwargs.get("deterministic", False) or _env_flag(
                "DISCOPT_DETERMINISTIC", default=False
            )
            allowance = time_limit if deterministic else min(SECONDS, time_limit)
            # The point of the model's last solve, if it is unchanged since.
            starts = _publication.start_points(model=model)
            result = _attempt(
                model,
                started,
                allowance,
                time_limit,
                gap_tolerance,
                abs_gap_tolerance,
                starts,
                matched,
            )
    except (TypeError, ValueError, OverflowError):
        result = None
    elapsed = time.perf_counter() - started
    if result is not None:
        from discopt._evaluator_cache import solution_state_fingerprint

        _publication.record_feature_bound(NAME, result.bound, model)
        result._model = model
        result._problem_fingerprint = solution_state_fingerprint(model)
        model._last_solve_result = result
    elif matched:
        kwargs["time_limit"] = max(0.001, float(kwargs.get("time_limit", 3600.0)) - elapsed)
    feature_marker(NAME, applicable=matched, acted=result is not None, seconds=elapsed)
    return result


def _attempt(
    model, started, allowance, time_limit, gap_tolerance, abs_gap_tolerance, starts, matched
):
    import numpy as np

    from discopt.modeling.core import SolveResult
    from discopt.solver_tuning import _env_flag
    from discopt.solvers._gap import reported_gap
    from discopt.solvers._publication import closing_epsilon, exact_optimum

    pool = _env_flag("DISCOPT_SHARED_SERVICE_MODELS_POOL", default=True)
    work = Work(started + allowance, pool=pool)
    try:
        source = capture(model)
        matched.append(True)
        optimum, choice = prove(source, work)
        x = point(source, choice)
        require(check_witness(model, source, x, optimum), "exact witness")
        require(time.perf_counter() < work.deadline, "deadline")
    except (
        Refuse,
        ArithmeticError,
        LookupError,
        TypeError,
        ValueError,
        AttributeError,
        RecursionError,
    ):
        # Rust kernels raise ValueError on inputs outside their contract.
        return None
    flat = np.asarray([float(v) for v in x])
    # Binary64 sums can round the stored point's objective onto the optimum;
    # its exact objective must be within the closing epsilon as well.
    stored = _evaluate(source.objective, [Q(float(v)) for v in flat])
    if abs(stored - optimum) > closing_epsilon(abs_gap_tolerance):
        return None
    published = exact_optimum(
        model,
        flat,
        _down(optimum),
        stored=(stored, stored),
        gap_tolerance=gap_tolerance,
        abs_gap_tolerance=abs_gap_tolerance,
        exact=optimum,
        starts=starts,
    )
    if published is None:
        return None
    objective, bound = published
    from discopt.solver import _resolve_abs_gap_tolerance

    gap = reported_gap(objective, bound, abs_tol=_resolve_abs_gap_tolerance(abs_gap_tolerance))
    wall = time.perf_counter() - started
    if gap is None or wall >= time_limit:
        return None
    return SolveResult(
        status="optimal",
        objective=objective,
        bound=bound,
        gap=gap,
        x={v.name: np.asarray(value) for v, value in zip(model._variables, flat)},
        wall_time=wall,
        node_count=0,
        python_time=wall,
        gap_certified=True,
        bound_valid=True,
        bound_source="exact_search",
        termination="exhausted",
        algorithm_route="shared-service-models: exact station-pattern proof",
        solver_stats={
            "shared_service_models/nodes": work.nodes,
            "shared_service_models/setup": work.setup,
        },
    )
