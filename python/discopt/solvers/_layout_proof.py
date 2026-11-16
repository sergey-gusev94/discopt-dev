"""Bounded packing certificates. Floating LPs propose; integer arithmetic proves.

The proof covers an outward envelope of declared publication checks, including
positive slack. No incumbent, original row or ordinary solver option is changed.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from fractions import Fraction as Q

RHO = Q(1, 8192)
ROW_BITS = 32
DUAL_BITS = 24
MAX_WORK = 1 << 20
CAPTURE_WORK = 65536
MAX_BITS = 4096
CLOCK = time.perf_counter


class Refuse(Exception):
    pass


class Budget:
    def __init__(self, deadline, limit=MAX_WORK):
        self.deadline = deadline
        self.limit = limit
        self.work = 0

    def charge(self, n=1):
        self.work += n
        if self.work > self.limit or CLOCK() >= self.deadline:
            raise Refuse("work or time limit")

    def number(self, x):
        self.charge()
        x = Q(x)
        if max(x.numerator.bit_length(), x.denominator.bit_length()) > MAX_BITS:
            raise Refuse("arithmetic size")
        return x


@dataclass(frozen=True)
class Row:
    terms: tuple[tuple[int, Q], ...]
    rhs: Q


@dataclass(frozen=True)
class Source:
    bounds: tuple[tuple[Q | None, Q | None], ...]
    integers: frozenset[int]
    rows: tuple[Row, ...]
    areas: tuple[tuple[int, int, Q], ...]  # denominator, other dimension, area
    objective: tuple[tuple[int, Q], ...]


@dataclass
class Envelope:
    bounds: list
    cost: list
    rows: list
    groups: list
    centres: list
    dimensions: list
    distance_loss: Q
    margin: Q
    original_columns: list
    distance_columns: list


def padded(value):
    return RHO * (1 + abs(value)) / (1 - RHO)


def outward(value, up, bits=ROW_BITS):
    scaled = value * (1 << bits)
    k = (
        -((-scaled.numerator) // scaled.denominator)
        if up
        else scaled.numerator // scaled.denominator
    )
    return Q(k, 1 << bits)


def rounded_row(row, box):
    terms = tuple((i, Q(round(a * (1 << ROW_BITS)), 1 << ROW_BITS)) for i, a in row.terms)
    correction = sum(
        max((b - a) * box[i][0], (b - a) * box[i][1]) for (i, a), (_, b) in zip(row.terms, terms)
    )
    return Row(terms, outward(row.rhs + correction, True))


def envelope(source, eta, budget):
    """Derive every relaxation from the source. No zero-slack premise is used."""
    original = [dict(r.terms) for r in source.rows]
    fixed = {i: lo for i, (lo, u) in enumerate(source.bounds) if lo is not None and lo == u}
    cells = {}
    for denominator, other, area in source.areas:
        budget.charge()
        key = tuple(sorted((denominator, other)))
        if area <= 0 or (key in cells and cells[key] != area):
            raise Refuse("positive common room area")
        cells[key] = area
    rooms = sorted(cells)
    dims = {i for pair in rooms for i in pair}
    if not rooms or len(dims) != 2 * len(rooms) or dims & source.integers:
        raise Refuse("private continuous dimensions")
    walls = {}
    for side in dims:
        lo, u = source.bounds[side]
        if lo is None or u is None or lo <= 0 or u < lo:
            raise Refuse("positive finite dimension bounds")
        candidates = []
        for k, (row, terms) in enumerate(zip(source.rows, original)):
            budget.charge()
            if terms.get(side) != Q(1, 2):
                continue
            free = {i: c for i, c in terms.items() if i not in fixed}
            if len(free) != 2:
                continue
            centre = next(i for i in free if i != side)
            if centre in dims or centre in source.integers or free[centre] != 1:
                continue
            lower = [
                j
                for j, r in enumerate(source.rows)
                if r.rhs == 0 and dict(r.terms) == {side: Q(1, 2), centre: Q(-1)}
            ]
            budget.charge(len(source.rows))
            if len(lower) != 1:
                continue
            refs = set(terms) & set(fixed)
            if len(refs) > 1 or (refs and (terms[next(iter(refs))] != -1 or row.rhs != 0)):
                continue
            outline = row.rhs - sum(terms[i] * fixed[i] for i in refs)
            if outline <= 0:
                continue
            upper = outline + padded(outline) if refs else outline
            candidates.append((centre, outline, upper, lower[0], k))
        if len(candidates) != 1:
            raise Refuse("four container rows")
        walls[side] = candidates[0]
    pairs = {}
    horizontal = set()
    for k, terms in enumerate(original):
        budget.charge(len(terms) + 1)
        codes = frozenset(set(terms) & source.integers)
        dd = set(terms) & dims
        if len(codes) == 2 and len(dd) == 2 and len(terms) == 6:
            pairs.setdefault(codes, []).append(k)
            if source.rows[k].rhs == 0 and all(terms[b] < 0 for b in codes):
                horizontal.update(dd)
    if any(len(set(room) & horizontal) != 1 for room in rooms):
        raise Refuse("axis incidence")
    oriented = [tuple(sorted(p, key=lambda i: 0 if i in horizontal else 1)) for p in rooms]
    if any(len({walls[p[a]][1] for p in oriented}) != 1 for a in (0, 1)):
        raise Refuse("one common fixed outline")
    geom = [i for p in oriented for i in p] + [walls[i][0] for p in oriented for i in p]
    if len(set(geom)) != len(geom) or set(geom) & source.integers:
        raise Refuse("private geometry roles")
    index = {i: j for j, i in enumerate(geom)}
    dimensions = [tuple(index[i] for i in p) for p in oriented]
    centres = [tuple(index[walls[i][0]] for i in p) for p in oriented]
    box = []
    for i in geom[: 2 * len(rooms)]:
        lo, u = source.bounds[i]
        box.append((lo - padded(lo), u + padded(u)))
    if any(lo <= 0 for lo, u in box):
        raise Refuse("positive widened dimensions")
    for p in oriented:
        for side in p:
            v = box[index[side]][1]
            upper = walls[side][2]
            reach = (upper + v / 2 + RHO * (1 + upper + v / 2)) / (1 - RHO)
            box.append((-reach, reach))
    magnitude = {i: max(abs(lo), abs(u)) for i, (lo, u) in zip(geom, box)}
    for i in source.integers:
        lo, u = source.bounds[i]
        if lo is None or u is None or math.ceil(lo - padded(lo) - eta) < 0:
            raise Refuse("bounded nonnegative encodings")
        magnitude[i] = max(abs(lo - padded(lo)), abs(u + padded(u)))
    magnitude.update({i: abs(v) + padded(v) for i, v in fixed.items()})

    def allowance(k, binary=False):
        row = source.rows[k]
        budget.charge(len(row.terms) + 1)
        return RHO * (
            1
            + abs(row.rhs)
            + sum(
                abs(c) * ((1 + eta) if binary and i in source.integers else magnitude[i])
                for i, c in row.terms
            )
        )

    rows = []
    used = set()
    groups = []
    encoding_owners = {}
    margin = None
    for side in geom[: 2 * len(rooms)]:
        centre, outline, upper, left, right = walls[side]
        w, x = index[side], index[centre]
        rows.extend(
            [
                Row(((w, Q(1, 2)), (x, Q(-1))), allowance(left)),
                Row(((w, Q(1, 2)), (x, Q(1))), upper + allowance(right)),
            ]
        )
        used.update((left, right))
    area_rows = []
    for den, other, a in source.areas:
        w, h = index[den], index[other]
        lo, u = box[w]
        L, U = box[h]
        tau = RHO * (1 + a / lo + U)
        area_rows.append((w, h, a, tau))
    for _ in range(4):
        for w, h, a, tau in area_rows:
            budget.charge(4)
            lo, u = box[w]
            box[w] = (max(lo, a / (box[h][1] + tau)), u)
    for w, h, a, tau in area_rows:
        lo, u = box[w]
        for k in range(13):
            budget.charge(8)
            t = lo + (u - lo) * Q(k, 12)
            rows.append(Row(((w, -a / (t * t)), (h, Q(-1))), tau - 2 * a / t))
    if len(pairs) != len(rooms) * (len(rooms) - 1) // 2:
        raise Refuse("complete pair cover")
    seen_pairs = set()
    for codes, ks in pairs.items():
        if len(ks) != 4 or any(i in encoding_owners for i in codes):
            raise Refuse("private four-row codes")
        owners = [
            i
            for i, p in enumerate(oriented)
            if set(p) & set().union(*(set(original[k]) for k in ks))
        ]
        if len(owners) != 2:
            raise Refuse("two-room pair")
        i, j = owners
        if (i, j) in seen_pairs:
            raise Refuse("distinct room pairs")
        seen_pairs.add((i, j))
        wi, hi = oriented[i]
        wj, hj = oriented[j]
        Xi, Yi = geom[centres[i][0]], geom[centres[i][1]]
        Xj, Yj = geom[centres[j][0]], geom[centres[j][1]]
        M = []
        for side in (wi, hi):
            values = {abs(original[k][b]) for k in ks if side in original[k] for b in codes}
            if len(values) != 1 or next(iter(values)) <= 0:
                raise Refuse("axis big-M coefficient")
            M.append(next(iter(values)))
        valid = False
        for b1, b2 in (tuple(codes), tuple(reversed(tuple(codes)))):
            W, H = M
            expected = [
                ({wi: Q(1, 2), wj: Q(1, 2), Xi: -1, Xj: 1, b1: -W, b2: -W}, Q(0)),
                ({wi: Q(1, 2), wj: Q(1, 2), Xi: 1, Xj: -1, b1: -W, b2: W}, W),
                ({hi: Q(1, 2), hj: Q(1, 2), Yi: -1, Yj: 1, b1: H, b2: -H}, H),
                ({hi: Q(1, 2), hj: Q(1, 2), Yi: 1, Yj: -1, b1: H, b2: H}, 2 * H),
            ]
            if all(
                any(original[k] == r and source.rows[k].rhs == rhs for k in ks)
                for r, rhs in expected
            ):
                valid = True
                break
        if not valid:
            raise Refuse("four-code pattern")
        directions = []
        for axis, big in enumerate(M):
            w, v = dimensions[i][axis], dimensions[j][axis]
            x, y = centres[i][axis], centres[j][axis]
            sr = [k for k in ks if geom[w] in original[k]]
            wall_error = sum(allowance(walls[geom[t]][p]) for t in (w, v) for p in (3, 4))
            upper = max(walls[geom[t]][2] for t in (w, v))
            check = min(
                box[w][0] + box[v][0] + big - upper - wall_error - allowance(k) - 2 * big * eta
                for k in sr
            )
            if check <= 0:
                raise Refuse("finite-tolerance tiling margin")
            margin = check if margin is None else min(margin, check)
            slack = max(allowance(k, True) for k in sr) + 2 * big * eta
            directions.extend(
                [
                    Row(((w, Q(1, 2)), (v, Q(1, 2)), (x, Q(-1)), (y, Q(1))), slack),
                    Row(((w, Q(1, 2)), (v, Q(1, 2)), (x, Q(1)), (y, Q(-1))), slack),
                ]
            )
        groups.append((i, j, tuple(directions)))
        used.update(ks)
        encoding_owners.update({b: codes for b in codes})
    cc = {x for p in centres for x in p}
    original_centres = {geom[x] for x in cc}
    distances = {}
    distance_rows = set()
    for k, (terms, row) in enumerate(zip(original, source.rows)):
        if len(terms) != 3 or row.rhs != 0:
            continue
        pp = set(terms) & original_centres
        extra = set(terms) - pp
        if len(pp) != 2 or len(extra) != 1:
            continue
        D = next(iter(extra))
        if (
            D in index
            or D in source.integers
            or D in fixed
            or terms[D] != -1
            or sorted(terms[i] for i in pp) != [-1, 1]
        ):
            continue
        distances.setdefault(D, []).append((k, tuple(sorted(pp))))
    for D, items in distances.items():
        if (
            len(items) != 2
            or items[0][1] != items[1][1]
            or any(original[items[0][0]][j] != -original[items[1][0]][j] for j in items[0][1])
        ):
            raise Refuse("two opposite distance rows")
        distance_rows.update(k for k, p in items)
    roles = set(geom) | source.integers | set(distances) | set(fixed)
    if roles != set(range(len(source.bounds))) or set(dict(source.objective)) - set(distances):
        raise Refuse("complete role ownership")
    for k, (terms, row) in enumerate(zip(original, source.rows)):
        budget.charge(len(terms) + 1)
        if k in used or k in distance_rows:
            continue
        cols = set(terms)
        if cols <= set(geom) | set(fixed):
            constant = sum(
                min(
                    c * (source.bounds[v][0] - padded(source.bounds[v][0])),
                    c * (source.bounds[v][1] + padded(source.bounds[v][1])),
                )
                for v, c in terms.items()
                if v in fixed
            )
            rows.append(
                Row(
                    tuple((index[v], c) for v, c in terms.items() if v not in fixed),
                    row.rhs + allowance(k) - constant,
                )
            )
        elif any(cols <= set(codes) for codes in pairs):
            pass  # Restrictive encoding side rows are safely omitted.
        elif (
            len(cols & set(distances)) == 1
            and len(cols & dims) == 2
            and len(cols & source.integers) == 1
            and not cols & original_centres
        ):
            pass  # Optional distance strengthening is safely omitted.
        else:
            raise Refuse("unknown role row")
    cost = [Q(0)] * len(box)
    loss = Q(0)
    distance_columns = []
    for D, c in source.objective:
        if c <= 0:
            raise Refuse("positive distance cost")
        pair = distances[D][0][1]
        x, y = (index[v] for v in pair)
        reach = max(map(abs, box[x])) + max(map(abs, box[y]))
        tau = RHO * (1 + 2 * reach) / (1 - RHO)
        col = len(box)
        box.append((Q(0), reach))
        cost.append(c)
        loss += c * tau
        rows.extend(
            [
                Row(((x, Q(1)), (y, Q(-1)), (col, Q(-1))), Q(0)),
                Row(((x, Q(-1)), (y, Q(1)), (col, Q(-1))), Q(0)),
            ]
        )
        distance_columns.append((frozenset((x, y)), col))
    for i, j, ds in groups:
        cols = [
            next(
                (D for p, D in distance_columns if p == frozenset((centres[i][a], centres[j][a]))),
                None,
            )
            for a in (0, 1)
        ]
        if None not in cols:
            s = [
                (box[dimensions[i][a]][0] + box[dimensions[j][a]][0]) / 2 - ds[2 * a].rhs
                for a in (0, 1)
            ]
            budget.charge(8)
            rows.append(Row(((cols[0], Q(-1)), (cols[1], Q(-1))), -max(Q(0), min(s))))
    box = [(outward(lo, False), outward(u, True)) for lo, u in box]
    for lo, u in box:
        budget.number(lo)
        budget.number(u)
    rounded = []
    for r in rows:
        budget.charge(3 * len(r.terms) + 3)
        rr = rounded_row(r, box)
        for i, a in rr.terms:
            budget.number(a)
        budget.number(rr.rhs)
        rounded.append(rr)
    new_groups = []
    for i, j, ds in groups:
        new_groups.append(tuple(rounded_row(r, box) for r in ds))
    return Envelope(
        box, cost, rounded, new_groups, centres, dimensions, loss, margin, geom, distance_columns
    )


class Checker:
    """Exact dyadic Lagrangian checks, without repeated rational gcd operations."""

    def __init__(self, env, budget):
        self.budget = budget
        self.bits = max(
            ROW_BITS + DUAL_BITS, max((c.denominator.bit_length() - 1 for c in env.cost), default=0)
        )
        self.cost = [int(c * (1 << self.bits)) for c in env.cost]
        self.box = [(int(lo * (1 << ROW_BITS)), int(u * (1 << ROW_BITS))) for lo, u in env.bounds]
        self.rows = []
        for r in env.rows + [r for ds in env.groups for r in ds]:
            budget.charge(len(r.terms) + 1)
            self.rows.append(
                (
                    tuple((j, int(a * (1 << ROW_BITS))) for j, a in r.terms),
                    int(r.rhs * (1 << ROW_BITS)),
                )
            )
        self.root_count = len(env.rows)
        self.denominator = 1 << (self.bits + ROW_BITS)

    def check(self, dual, active, contradiction=False):
        if len(dual) != len(self.rows):
            raise Refuse("LP proposal dimensions")
        residual = [0] * len(self.cost) if contradiction else list(self.cost)
        total = 0
        shift = self.bits - ROW_BITS - DUAL_BITS
        self.budget.charge(len(residual))
        for k in active:
            self.budget.charge()
            v = float(dual[k])
            if not math.isfinite(v):
                raise Refuse("nonfinite LP proposal")
            if v >= 0:
                continue
            multiplier = max(0, round(-v * (1 << DUAL_BITS)))
            if not multiplier:
                continue
            terms, rhs = self.rows[k]
            total -= (multiplier * rhs) << (shift + ROW_BITS)
            for j, a in terms:
                self.budget.charge(2)
                residual[j] += (multiplier * a) << shift
        for z, (lo, u) in zip(residual, self.box):
            self.budget.charge(2)
            total += min(z * lo, z * u)
        if total.bit_length() > MAX_BITS:
            raise Refuse("certificate size")
        return total


def search(env, budget):
    """Return a complete frontier bound even when stopped between LP calls."""
    import highspy
    import numpy as np

    checker = Checker(env, budget)
    rows = env.rows + [r for ds in env.groups for r in ds]
    start = [0]
    columns = []
    values = []
    for row in rows:
        budget.charge(len(row.terms) + 1)
        for j, a in row.terms:
            columns.append(j)
            values.append(float(a))
        start.append(len(columns))
    lp = highspy.HighsLp()
    lp.num_col_ = len(env.bounds)
    lp.num_row_ = len(rows)
    lp.col_cost_ = list(map(float, env.cost))
    lp.col_lower_ = [float(lo) for lo, u in env.bounds]
    lp.col_upper_ = [float(u) for lo, u in env.bounds]
    lp.row_lower_ = [-highspy.kHighsInf] * len(rows)
    lp.row_upper_ = [
        float(r.rhs) if k < checker.root_count else highspy.kHighsInf for k, r in enumerate(rows)
    ]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = start
    lp.a_matrix_.index_ = columns
    lp.a_matrix_.value_ = values
    proposal = highspy.Highs()
    proposal.setOptionValue("output_flag", False)
    # Keep the backend's process-wide scheduler convention: never pin a
    # nonzero thread count here. Only this proposal instance is made serial.
    proposal.setOptionValue("parallel", "off")
    proposal.setOptionValue("presolve", "off")
    proposal.setOptionValue("solver", "simplex")
    proposal.setOptionValue("simplex_iteration_limit", 10000)
    proposal.passModel(lp)
    roots = tuple(range(checker.root_count))
    previous = ()
    serial = 0
    calls = 0
    queue = []
    terminal = []
    # A box-only bound is valid before any successful LP proposal.
    initial = sum(min(c * lo, c * u) for c, (lo, u) in zip(env.cost, env.bounds))
    initial_int = int(initial * checker.denominator)
    heapq.heappush(queue, (initial_int, 0, ()))
    try:
        while queue and len(queue) < 65536:
            if budget.work > budget.limit - CAPTURE_WORK or CLOCK() >= budget.deadline - 0.05:
                break
            inherited, token, path = queue[0]  # Remains covered until this node is settled.
            selected = tuple(checker.root_count + 4 * g + v for g, v in path)
            changed = tuple(set(previous) | set(selected))
            budget.charge(len(changed) + len(path) + 1)
            if changed:
                indices = np.asarray(changed, dtype=np.int32)
                upper = np.asarray(
                    [float(rows[k].rhs) if k in selected else highspy.kHighsInf for k in changed]
                )
                proposal.changeRowsBounds(
                    len(changed), indices, np.full(len(changed), -highspy.kHighsInf), upper
                )
            previous = selected
            proposal.setOptionValue("time_limit", max(0.001, budget.deadline - CLOCK() - 0.05))
            proposal.run()
            calls += 1
            budget.charge(max(1, int(proposal.getInfo().simplex_iteration_count)))
            active = roots + selected
            status = proposal.getModelStatus()
            try:
                if status == highspy.HighsModelStatus.kInfeasible:
                    _, available, ray = proposal.getDualRay()
                    if available and checker.check(ray, active, True) > 0:
                        heapq.heappop(queue)
                        continue
                    terminal.append(inherited)
                    heapq.heappop(queue)
                    continue
                sol = proposal.getSolution()
                if (
                    not sol.dual_valid
                    or not sol.value_valid
                    or len(sol.col_value) != len(env.bounds)
                    or any(not math.isfinite(float(v)) for v in sol.col_value)
                ):
                    terminal.append(inherited)
                    heapq.heappop(queue)
                    continue
                value = max(inherited, checker.check(sol.row_dual, active))
            except Refuse:
                break  # The current inherited bound is still in the queue.
            assigned = {g for g, v in path}
            choice = None
            best = -math.inf
            for g, ds in enumerate(env.groups):
                if g in assigned:
                    continue
                budget.charge(14)
                wx, vx = ds[0].terms[0][0], ds[0].terms[1][0]
                xx, yx = ds[0].terms[2][0], ds[0].terms[3][0]
                wy, vy = ds[2].terms[0][0], ds[2].terms[1][0]
                xy, yy = ds[2].terms[2][0], ds[2].terms[3][0]
                violation = min(
                    (sol.col_value[wx] + sol.col_value[vx]) / 2
                    - abs(sol.col_value[xx] - sol.col_value[yx])
                    - float(ds[0].rhs),
                    (sol.col_value[wy] + sol.col_value[vy]) / 2
                    - abs(sol.col_value[xy] - sol.col_value[yy])
                    - float(ds[2].rhs),
                )
                if violation > best:
                    best = violation
                    choice = g
            budget.charge(4 * (len(path) + 2) if choice is not None else 1)
            heapq.heappop(queue)
            if choice is None:
                terminal.append(value)
            else:
                for direction in range(4):
                    serial += 1
                    heapq.heappush(queue, (value, serial, path + ((choice, direction),)))
    except Refuse:
        pass  # Every pending node still has its last certified bound.
    lower = min(terminal + [q[0] for q in queue]) if terminal or queue else initial_int
    geometric = Q(lower, checker.denominator)
    reserve = Q(1, 1 << 40)
    paid = (
        (1 - reserve) * (geometric - env.distance_loss)
        - 2 * reserve * env.distance_loss
        - Q(1, 1 << 1000)
        - Q(1, 10**8)  # Strictly separate a paid floor from the 1e-9 exception.
    )
    return paid, calls, len(queue)
