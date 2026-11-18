"""Original-space mixing certificates (DISCOPT_MIX_FIX, default off).

No zero substitution is permitted. All algebra below is rational; adapters must
supply original-row residual bands on an enclosing original declared box.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from fractions import Fraction as Q
import math
import os
import sys
import time


class Refusal(Exception):
    """The complete certificate cannot be established within its contract."""


@dataclass
class Budget:
    remaining: int = 1 << 22
    deadline: float = math.inf

    def charge(self, count=1, *values):
        self.remaining -= count
        if self.remaining < 0 or time.monotonic() >= self.deadline:
            raise Refusal("work limit")
        for value in values:
            if value.numerator.bit_length() > 4096 or value.denominator.bit_length() > 4096:
                raise Refusal("rational operand limit")

    def total(self, values):
        """Accumulate exact values without growing an unchecked denominator."""
        result = Q(0)
        for value in values:
            self.charge(1, value)
            result += value
            self.charge(0, result)
        return result


@dataclass
class Row:
    # Polynomial body, including the constant monomial (). Finite sides only.
    terms: dict[tuple[int, ...], Q]
    lower: Q | None
    upper: Q | None
    error: Q

    @property
    def equality(self):
        return self.lower is not None and self.lower == self.upper

    @property
    def affine(self):
        return all(len(term) <= 1 for term in self.terms)

    def sides(self):
        if self.upper is not None:
            yield 1, self.upper - self.terms.get((), 0)
        if self.lower is not None:
            yield -1, self.terms.get((), 0) - self.lower


@dataclass(frozen=True)
class Gate:
    literal: int
    capacity: Q
    row: int
    scale: Q


@dataclass
class Group:
    source: int | None
    factor: Q
    members: dict[int, Q] = field(default_factory=dict)
    constant: Q = Q(0)
    gamma: Q = Q(0)


@dataclass
class Record:
    quality: int
    stock: dict[int, Q]
    groups: list[Group]
    mass: int
    volume: int
    volume_scale: Q
    beta: Q = Q(0)
    witnesses: dict[int, tuple[Q, Q]] = field(default_factory=dict)


@dataclass
class Problem:
    rows: list[Row]
    lower: list[Q]
    upper: list[Q]
    # Native containing box, never presolve-tightened bounds.
    box_lower: list[Q]
    box_upper: list[Q]
    binaries: set[int]
    binary_distance: Q


@dataclass
class Certificate:
    caps: dict[int, Q] = field(default_factory=dict)
    contradictions: list[dict] = field(default_factory=list)
    records: int = 0


def _clean(terms):
    return {term: value for term, value in terms.items() if value}


def _source_range(group, lower, upper):
    if group.source is None:
        return group.factor, group.factor
    a, b = group.factor * lower[group.source], group.factor * upper[group.source]
    return min(a, b), max(a, b)


class Certifier:
    def __init__(self, problem, budget):
        self.p = problem
        self.budget = budget
        self.gates = {}
        self.specifications = defaultdict(list)
        self.packing = {}
        self.equalities = defaultdict(set)
        self.records = []
        self.deficits = {}
        self.by_quality = defaultdict(list)
        self.slack = [max(Q(0), -value) for value in problem.box_lower]

    def index(self):
        p = self.p
        for i, row in enumerate(p.rows):
            self.budget.charge(len(row.terms))
            if not row.affine:
                continue
            coefficients = {term[0]: value for term, value in row.terms.items() if term}
            if row.equality:
                for j in coefficients:
                    self.equalities[j].add(i)
            for sign, side in row.sides():
                if len(coefficients) != 2:
                    continue
                a = {j: sign * v for j, v in coefficients.items()}
                if side == 1 and all(j in p.binaries and v == 1 for j, v in a.items()):
                    self.packing.setdefault(frozenset(a), i)
                for z in a.keys() & p.binaries:
                    x = next(j for j in a if j != z)
                    if a[x] > 0 and a[z] < 0 and side == 0 and p.lower[x] >= 0:
                        self.gates.setdefault(x, Gate(z, -a[z] / a[x], i, abs(a[x])))
                    if x not in p.binaries:
                        self.specifications[z].append((x, a[x], a[z], side, i))

    def off(self, column):
        p = self.p
        if p.upper[column] == 0:
            return max(Q(0), p.box_upper[column])
        gate = self.gates.get(column)
        if gate is None:
            raise Refusal("ungated member")
        return gate.capacity * p.binary_distance + p.rows[gate.row].error / gate.scale

    def _record(self, mass, quality, stock, volume):
        p = self.p
        r, e = p.rows[mass], p.rows[volume]
        self.budget.charge(4 * len(e.terms) + 3 * len(r.terms) + len(stock))
        ec = {term[0]: value for term, value in e.terms.items() if term}
        if quality in ec:
            return None
        pivot = next(iter(stock))
        scale = stock[pivot] / ec[pivot]
        if any(scale * ec.get(j, 0) != value for j, value in stock.items()):
            return None
        weights = {j: -scale * value for j, value in ec.items() if j not in stock}
        if any(p.lower[j] < 0 for j in weights):
            return None
        rhs = {term: -value for term, value in r.terms.items() if term and quality not in term}
        incidence = defaultdict(list)
        for term, value in rhs.items():
            for j in term:
                if j in weights:
                    incidence[j].append((term, value))
        assigned = set()
        groups = {}
        for j, weight in weights.items():
            self.budget.charge(len(incidence[j]) + 1)
            occurrences = incidence[j]
            if len(occurrences) > 1:
                return None
            source, factor = None, Q(0)
            if occurrences:
                term, value = occurrences[0]
                assigned.add(term)
                if len(term) == 2:
                    if term[0] == term[1]:
                        return None
                    source = term[1] if term[0] == j else term[0]
                    if source in ec:
                        return None
                factor = value / weight
            key = source, factor
            groups.setdefault(key, Group(source, factor)).members[j] = weight
        if assigned != rhs.keys():
            return None
        econstant = scale * (e.lower - e.terms.get((), 0))
        rconstant = r.lower - r.terms.get((), 0)
        if not econstant and rconstant:
            return None
        if econstant:
            key = None, rconstant / econstant
            groups.setdefault(key, Group(*key)).constant = econstant
        negative = [g for g in groups.values() if any(a < 0 for a in g.members.values())]
        if len(negative) > 1 or any(g.constant < 0 for g in groups.values()):
            return None
        if negative:
            special = negative[0]
            if any(g.constant and g is not special for g in groups.values()):
                return None
            for o, coefficient in special.members.items():
                if coefficient >= 0:
                    continue
                for group in groups.values():
                    if group is special:
                        continue
                    for w, a in group.members.items():
                        self.budget.charge()
                        if a <= 0 or p.upper[o] == 0 or p.upper[w] == 0:
                            continue
                        go, gw = self.gates.get(o), self.gates.get(w)
                        if go is None or gw is None:
                            return None
                        pair = frozenset((go.literal, gw.literal))
                        if len(pair) != 2 or pair not in self.packing:
                            return None
                        if p.rows[self.packing[pair]].error + 2 * p.binary_distance >= 1:
                            return None
        record = Record(quality, stock, list(groups.values()), mass, volume, scale)
        self.budget.charge(sum(5 * len(g.members) for g in groups.values()) + len(stock))
        record.beta = self.budget.total(a * self.slack[j] for j, a in stock.items())
        for group in record.groups:
            positive_slack = self.budget.total(a * self.slack[j] for j, a in group.members.items() if a > 0)
            if group not in negative:
                group.gamma = positive_slack
            else:
                try:
                    self.budget.charge(sum(len(g.members) for g in record.groups))
                    off_negative = positive_slack + self.budget.total(-a * self.off(j) for j, a in group.members.items() if a < 0)
                    off_other = abs(scale) * e.error + record.beta + self.budget.total(
                        a * self.off(j) for other in record.groups if other is not group
                        for j, a in other.members.items() if a > 0
                    )
                except Refusal:
                    return None
                group.gamma = max(off_negative, off_other)
        for group in record.groups:
            self.budget.charge(0, group.factor, group.constant, group.gamma, *group.members.values())
        record.witnesses = {j: (1 / a, Q(0)) for j, a in stock.items()}
        return record

    def recognize(self):
        for i, row in enumerate(self.p.rows):
            if row.affine or not row.equality:
                continue
            variables = {j for term in row.terms if len(term) == 2 for j in term}
            for x in sorted(variables):
                self.budget.charge(len(row.terms))
                # Orient the mass row so the pivot partners have positive coefficients.
                partners = {term[1] if term[0] == x else term[0]: a
                            for term, a in row.terms.items() if len(term) == 2 and x in term}
                if (x,) in row.terms or x in partners or not partners:
                    continue
                if any(self.p.lower[j] < 0 for j in partners):
                    continue
                signs = {a > 0 for a in partners.values()}
                if len(signs) != 1:
                    continue
                sign = 1 if next(iter(signs)) else -1
                oriented = Row({t: sign * a for t, a in row.terms.items()},
                               sign * row.lower, sign * row.upper, row.error)
                self.p.rows[i] = oriented
                stock = {j: sign * a for j, a in partners.items()}
                candidates = set.intersection(*(self.equalities[j] for j in stock))
                for ei in sorted(candidates):
                    self.budget.charge()
                    record = self._record(i, x, stock, ei)
                    if record is not None:
                        self.by_quality[x].append(len(self.records))
                        self.records.append(record)
                self.p.rows[i] = row
                # Keep normalized mass residual scale one; later only error is used.
        # Quantitative vanishing, owned by each conditional event separately.
        source_groups = defaultdict(list)
        for other in self.records:
            for group in other.groups:
                if group.source is not None and not group.constant:
                    source_groups[group.source].append(group)
        for record in self.records:
            changed = True
            while changed:
                changed = False
                for group in source_groups[record.quality]:
                    self.budget.charge(len(group.members))
                    if group.source != record.quality or group.constant:
                        continue
                    positive = [(j, a) for j, a in group.members.items() if a > 0]
                    if not all(j in record.witnesses for j, _ in positive):
                        continue
                    for j, a in group.members.items():
                        self.budget.charge(3 * len(group.members) + 1)
                        if a >= 0 or j in record.witnesses:
                            continue
                        kappa = self.budget.total(v * record.witnesses[w][0] for w, v in positive) / -a
                        eta = (group.gamma + self.budget.total(v * record.witnesses[w][1] for w, v in positive)
                               + self.budget.total(-v * self.slack[w] for w, v in group.members.items() if v < 0 and w != j)) / -a
                        self.budget.charge(1, kappa, eta)
                        record.witnesses[j] = kappa, eta
                        changed = True
    def hulls(self):
        p = self.p
        hulls = [(p.lower[r.quality], p.upper[r.quality]) for r in self.records]
        for _ in range(100):
            updated = []
            for record, (lower, upper) in zip(self.records, hulls):
                sources = []
                for group in record.groups:
                    self.budget.charge(len(group.members))
                    if not group.constant and not any(a > 0 and p.upper[j] > 0 for j, a in group.members.items()):
                        continue
                    gl, gu = _source_range(group, p.lower, p.upper)
                    if group.source is not None:
                        ul, uu = p.lower[group.source], p.upper[group.source]
                        for parent in self.by_quality[group.source]:
                            self.budget.charge(len(group.members) + 1)
                            if all(j in self.records[parent].witnesses for j, a in group.members.items() if a > 0):
                                ul, uu = max(ul, hulls[parent][0]), min(uu, hulls[parent][1])
                        gl, gu = sorted((group.factor * ul, group.factor * uu))
                    self.budget.charge(0, gl, gu)
                    sources.append((gl, gu))
                if sources:
                    lower = max(lower, min(lo for lo, _ in sources))
                    upper = min(upper, max(hi for _, hi in sources))
                self.budget.charge(0, lower, upper)
                updated.append((lower, upper))
            if updated == hulls:
                break
            hulls = updated
        return hulls

    def deficit(self, index, threshold, sign, visiting=frozenset()):
        key = index, threshold, sign
        if key not in self.deficits:
            self.deficits[key] = self._deficit(index, threshold, sign, visiting)
        return self.deficits[key]

    def _deficit(self, index, threshold, sign, visiting):
        p, r = self.p, self.records[index]
        self.budget.charge(1, threshold)
        radius = max(Q(0), threshold - min(sign * p.box_lower[r.quality], sign * p.box_upper[r.quality]))
        self.budget.charge(len(r.stock) + len(visiting))
        stock_max = self.budget.total(a * (p.box_upper[j] + self.slack[j]) for j, a in r.stock.items())
        box = radius * stock_max
        # Every truncated dependency uses the enclosing box, independently of
        # caller stack depth. No deeper hull inference is needed for validity.
        if index in visiting or len(visiting) >= 64:
            return box
        result = p.rows[r.mass].error + abs(threshold * r.volume_scale) * p.rows[r.volume].error + radius * r.beta
        for group in r.groups:
            self.budget.charge(len(group.members))
            lo, hi = _source_range(group, p.box_lower, p.box_upper)
            lo, hi = sorted((sign * lo, sign * hi))
            source_radius, excess = max(Q(0), threshold - lo), max(Q(0), hi - threshold)
            weight_max = max(Q(0), group.constant + self.budget.total(a * (p.box_upper[j] if a > 0 else p.box_lower[j]) for j, a in group.members.items()))
            incoming = source_radius * weight_max
            if group.source is not None and group.factor:
                factor = sign * group.factor
                for parent in self.by_quality[group.source]:
                    self.budget.charge(4 * len(group.members) + len(visiting) + 1)
                    witness = self.records[parent].witnesses
                    if not all(j in witness for j, a in group.members.items() if a > 0):
                        continue
                    kappa = self.budget.total(a * witness[j][0] for j, a in group.members.items() if a > 0)
                    eta = self.budget.total(a * witness[j][1] for j, a in group.members.items() if a > 0) + self.budget.total(-a * self.slack[j] for j, a in group.members.items() if a < 0)
                    upstream = self.deficit(parent, threshold / abs(factor), 1 if factor > 0 else -1, visiting | {index})
                    incoming = min(incoming, abs(factor) * kappa * upstream + source_radius * eta)
            result += incoming + excess * group.gamma
            self.budget.charge(1, result)
        return min(box, result)

    def certify(self):
        self.index()
        self.recognize()
        hulls = self.hulls()
        result = Certificate(records=len(self.records))
        targets = []
        for k, record in enumerate(self.records):
            for w, (kappa, eta) in record.witnesses.items():
                gate = self.gates.get(w)
                if gate is None:
                    continue
                # R1: only specifications on this SAME chosen literal can split.
                for x, a, b, side, si in self.specifications[gate.literal]:
                    self.budget.charge()
                    if x != record.quality:
                        continue
                    threshold = hulls[k][0] if a > 0 else -hulls[k][1]
                    sign = 1 if a > 0 else -1
                    top = (side - b + abs(b) * self.p.binary_distance + self.p.rows[si].error) / abs(a)
                    gap = threshold - top
                    if gap <= 0:
                        continue
                    deficit = self.deficit(k, threshold, sign)
                    cap = max(self.off(w), kappa * deficit / gap + eta)
                    self.budget.charge(1, cap)
                    if cap < self.p.upper[w]:
                        result.caps[w] = min(cap, result.caps.get(w, cap))
                    targets.append((k, w, threshold, sign, top))
        self.networks(targets, result)
        return result

    def networks(self, targets, result):
        """Cancel each internal deficit once and compare with inventory demand."""
        p = self.p
        attempted = set()
        adjacency = defaultdict(set)
        for k, r in enumerate(self.records):
            for group in r.groups:
                for parent in self.by_quality[group.source]:
                    adjacency[k].add(parent)
                    adjacency[parent].add(k)
        for seed, _, threshold, sign, _ in targets:
            component = {seed}
            pending = [seed]
            while pending:
                k = pending.pop()
                self.budget.charge(len(adjacency[k]))
                for neighbor in adjacency[k] - component:
                    component.add(neighbor)
                    pending.append(neighbor)
            key = frozenset(component), threshold, sign
            if key in attempted:
                continue
            attempted.add(key)
            qualities = {self.records[k].quality for k in component}
            if len(qualities) != len(component):
                continue
            error = Q(0)
            outgoing = defaultdict(lambda: defaultdict(Q))
            valid = True
            for k in component:
                r = self.records[k]
                radius = max(Q(0), threshold - min(sign * p.box_lower[r.quality], sign * p.box_upper[r.quality]))
                error += p.rows[r.mass].error + abs(threshold * r.volume_scale) * p.rows[r.volume].error + radius * r.beta
                self.budget.charge(1, error)
                for group in r.groups:
                    self.budget.charge(len(group.members))
                    lo, hi = _source_range(group, p.box_lower, p.box_upper)
                    lo, hi = sorted((sign * lo, sign * hi))
                    source_radius = max(Q(0), threshold - lo)
                    excess = max(Q(0), hi - threshold)
                    internal = group.source in qualities
                    if internal:
                        if group.factor != 1 or group.constant:
                            valid = False
                            break
                        for j, a in group.members.items():
                            outgoing[group.source][j] += a
                            self.budget.charge(1, outgoing[group.source][j])
                    elif source_radius:
                        valid = False
                        break
                    error += (excess + (source_radius if internal else 0)) * group.gamma
                    self.budget.charge(1, error)
                if not valid:
                    break
            if not valid:
                continue
            sinks = {}
            for k in component:
                r = self.records[k]
                remainder = _clean({j: r.stock.get(j, 0) - outgoing[r.quality].get(j, 0)
                                    for j in r.stock.keys() | outgoing[r.quality].keys()})
                if any(a <= 0 for a in remainder.values()):
                    valid = False
                    break
                radius = max(Q(0), threshold - min(sign * p.box_lower[r.quality], sign * p.box_upper[r.quality]))
                for j, a in remainder.items():
                    if j in sinks:
                        valid = False
                        break
                    sinks[j] = r.quality, a
                    error += radius * a * self.slack[j]
                    self.budget.charge(1, error)
            if not valid:
                continue
            gaps = {}
            for k, w, _, s, top in targets:
                if k in component and s == sign and w in sinks and sinks[w] == (self.records[k].quality, 1) and threshold > top:
                    gaps[w] = max(gaps.get(w, 0), threshold - top)
            if not gaps:
                continue
            upper = error / min(gaps.values()) + self.budget.total(self.off(w) for w in gaps)
            self.budget.charge(1, upper)
            lower = self.inventory_lower(set(gaps), result.caps)
            if lower is not None:
                self.budget.charge(1, lower)
            if lower is not None and lower > upper:
                result.contradictions.append(dict(upper=upper, lower=lower, margin=lower - upper,
                                                  threshold=threshold, sign=sign, records=len(component),
                                                  deliveries=tuple(sorted(gaps)), error=error, gap=min(gaps.values()),
                                                  component=tuple(sorted(component)),
                                                  edge_partition={x: dict(a) for x,a in outgoing.items()},
                                                  sinks=sinks, off={w: self.off(w) for w in gaps},
                                                  record_premises=[asdict(self.records[k]) for k in sorted(component)]))

    def inventory_lower(self, deliveries, caps):
        """Sum inventory identities and enclose EVERY remaining product inflow."""
        aggregate = defaultdict(Q)
        side, error = Q(0), Q(0)
        seen = set()
        volume_rows = {record.volume for record in self.records}
        for i, row in enumerate(self.p.rows):
            self.budget.charge(len(row.terms))
            if i in volume_rows:
                continue
            if not row.affine or not row.equality:
                continue
            coefficients = {t[0]: a for t, a in row.terms.items() if t}
            selected = deliveries & coefficients.keys()
            if not selected:
                continue
            scale = -1 / coefficients[next(iter(selected))]
            if any(scale * coefficients[w] != -1 for w in selected) or selected & seen:
                return None
            seen.update(selected)
            for j, a in coefficients.items():
                aggregate[j] += scale * a
                self.budget.charge(1, aggregate[j])
            side += scale * (row.lower - row.terms.get((), 0))
            error += abs(scale) * row.error
            self.budget.charge(1, side, error)
        if seen != deliveries or any(aggregate[w] != -1 for w in deliveries):
            return None
        lower = -side - error
        self.budget.charge(1, lower)
        for j, a in aggregate.items():
            if j in deliveries:
                continue
            endpoint = self.p.box_lower[j] if a >= 0 else min(self.p.box_upper[j], caps.get(j, self.p.box_upper[j]))
            lower += a * endpoint
            self.budget.charge(1, lower)
        return lower


def upward(value):
    """A binary64 upper endpoint containing an exact rational cap."""
    result = float(value)
    if not math.isfinite(result):
        raise Refusal("nonfinite installation")
    result = math.nextafter(result, math.inf) if Q(result) < value else result
    if not math.isfinite(result) or Q(result) < value:
        raise Refusal("uncertified outward conversion")
    return result


def native_endpoints(variable):
    """Exact binary64 thresholds used by check_variable_bounds, as rationals."""
    import numpy as np
    from discopt.validation import feasibility as feasibility

    lower, upper = np.float64(variable.lb), np.float64(variable.ub)
    low_tol = feasibility.ABS_TOL + feasibility.BOUND_REL_TOL * np.abs(lower)
    high_tol = feasibility.ABS_TOL + feasibility.BOUND_REL_TOL * np.abs(upper)
    low, high = float(lower - low_tol), float(upper + high_tol)
    if not math.isfinite(low) or not math.isfinite(high):
        raise Refusal('nonfinite native endpoint comparison')
    return Q(low), Q(high)


def screen(model, budget):
    """Cheap necessary conditions, before walking any expression DAG."""
    from discopt.modeling.core import VarType

    variables = model._variables
    budget.charge(len(variables))
    if len(variables) > 32768 or any(v.shape != () for v in variables):
        raise Refusal("unsupported variable shape or size")
    if not any(v.var_type in (VarType.BINARY, VarType.INTEGER) for v in variables):
        raise Refusal("no discrete columns")
    if len(model._constraints) > 32768:
        raise Refusal("row limit")


def structural_screen(model, budget):
    """Refuse absent syntactic witnesses without expanding a polynomial.

    A certificate needs a binary/continuous two-column affine row and a
    bilinear equality involving a candidate continuous column. This deliberately
    incomplete screen grants no authority: capture and certification still check
    every premise. Builder rows and more elaborate encodings may refuse.
    """
    from discopt.modeling.core import BinaryOp, Constant, Constraint, UnaryOp, Variable, VarType

    binaries = {id(v) for v in model._variables
                if v.var_type == VarType.BINARY or
                v.var_type == VarType.INTEGER and float(v.lb) == 0 and float(v.ub) == 1}
    continuous = {id(v) for v in model._variables if v.var_type == VarType.CONTINUOUS}
    if not binaries or not continuous:
        raise Refusal('no binary/continuous columns')
    # A separate, deterministic allowance bounds screening even on long DAGs.
    work = 1 << 17

    def visit():
        nonlocal work
        work -= 1
        budget.charge()
        if work < 0:
            raise Refusal('structural screen work limit')

    candidates = set()
    for row in model._constraints:
        visit()
        if type(row) is not Constraint or row.sense == '==':
            continue
        pending = [row.body]
        columns = set()
        # Only small affine rows can witness a gate/specification here. Rejecting
        # a long or unsupported row here does not reject any solver point.
        for _ in range(64):
            if not pending:
                break
            visit()
            node = pending.pop()
            if type(node) is Variable:
                columns.add(id(node))
                if len(columns) > 2:
                    break
            elif type(node) is Constant:
                continue
            elif type(node) is UnaryOp and node.op == 'neg':
                pending.append(node.operand)
            elif type(node) is BinaryOp and node.op in ('+', '-'):
                pending.extend((node.left, node.right))
            elif type(node) is BinaryOp and node.op == '*':
                if type(node.left) is Constant:
                    pending.append(node.right)
                elif type(node.right) is Constant:
                    pending.append(node.left)
                else:
                    break
            else:
                break
        else:
            continue
        if not pending and len(columns) == 2 and columns & binaries and columns & continuous:
            candidates.update(columns & continuous)
    if not candidates:
        raise Refusal('no mixed two-column affine row')
    for row in model._constraints:
        visit()
        if type(row) is not Constraint or row.sense != '==':
            continue
        pending = [row.body]
        seen = set()
        while pending:
            visit()
            node = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if type(node) is BinaryOp:
                if (node.op == '*' and type(node.left) is Variable
                        and type(node.right) is Variable
                        and id(node.left) != id(node.right)
                        and id(node.left) in continuous and id(node.right) in continuous
                        and (id(node.left) in candidates or id(node.right) in candidates)):
                    return
                pending.extend((node.left, node.right))
            elif type(node) is UnaryOp:
                pending.append(node.operand)
    raise Refusal('no candidate bilinear balance')


def source_map_screen(model, budget):
    """Admit only sums of scaled atoms and direct, distinct-variable products.

    These tapes have no division, powers, calls, repeated-factor products or
    non-atomic product factors for factorable reformulation to lift. Unlike the
    general reformulation detector this walk never distributes expressions.
    """
    from discopt.modeling.core import BinaryOp, Constant, Constraint, UnaryOp, Variable

    pending = [c.body for c in model._constraints if type(c) is Constraint]
    if model._objective is not None:
        pending.append(model._objective.expression)
    seen = set()
    while pending:
        budget.charge()
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if len(seen) > 1 << 18:
            raise Refusal('source map screen work limit')
        if type(node) in (Variable, Constant):
            continue
        if type(node) is UnaryOp and node.op == 'neg':
            pending.append(node.operand)
        elif type(node) is BinaryOp and node.op in ('+', '-', '*'):
            if (node.op == '*' and type(node.left) is not Constant
                    and type(node.right) is not Constant
                    and not (type(node.left) is Variable and type(node.right) is Variable
                             and node.left is not node.right)):
                raise Refusal('factorable source map not certified')
            pending.extend((node.left, node.right))
        else:
            raise Refusal('unsupported source map tape')


def capture(model, budget):
    """Capture scalar algebra before presolve; refuse unsupported evaluator programs.

    Decimal reconstruction is only a candidate decomposition. Its exact error
    against the binary64 polynomial is paid on the native containing box.
    """
    import numpy as np
    from discopt.modeling.core import BinaryOp, Constant, Constraint, UnaryOp, Variable, VarType

    from discopt.validation import feasibility
    tolerances = ((feasibility.ABS_TOL, 1e-6),
                  (feasibility.BOUND_REL_TOL, 1e-4), (feasibility.INT_TOL, 1e-5))
    if any(not math.isfinite(value) or value < 0 or value > maximum
           for value, maximum in tolerances):
        raise Refusal("unsupported native acceptance tolerance")
    if sys.float_info.mant_dig != 53 or sys.float_info.radix != 2:
        raise Refusal("unsupported floating-point format")
    screen(model, budget)
    variables = model._variables
    ids = {id(v): j for j, v in enumerate(variables)}
    lower, upper, box_lower, box_upper = [], [], [], []
    binaries = set()
    guard = Q(1, 10**12)
    for j, v in enumerate(variables):
        lo, hi = float(v.lb), float(v.ub)
        if not math.isfinite(lo) or not math.isfinite(hi) or max(abs(lo), abs(hi)) >= 1e20:
            raise Refusal("unbounded declared box")
        lower.append(Q(lo))
        upper.append(Q(hi))
        native_lo, native_hi = native_endpoints(v)
        box_lower.append(min(native_lo, Q(lo) - Q(1, 10**4) * (1 + abs(Q(lo))) - guard))
        box_upper.append(max(native_hi, Q(hi) + Q(1, 10**4) * (1 + abs(Q(hi))) + guard))
        if v.var_type == VarType.BINARY or v.var_type == VarType.INTEGER and lo == 0 and hi == 1:
            binaries.add(j)
    magnitude = [max(abs(lo), abs(hi)) for lo, hi in zip(box_lower, box_upper)]

    def combine(left, right, operation):
        budget.charge(len(left) * len(right) if operation == '*' else len(left) + len(right))
        result = defaultdict(Q)
        if operation == '*':
            for a, av in left.items():
                for b, bv in right.items():
                    budget.charge(0)
                    term = tuple(sorted(a + b))
                    if len(term) > 2:
                        raise Refusal("degree exceeds two")
                    result[term] += av * bv
        else:
            result.update(left)
            for term, value in right.items():
                budget.charge(0)
                result[term] += value if operation == '+' else -value
        budget.charge(0, *result.values())
        if len(result) > 1 << 18:
            raise Refusal("polynomial storage limit")
        return _clean(result)

    def expand(root):
        # Iterative postorder avoids Python recursion limits and charges references.
        cache = {}
        stack = [(root, False)]
        visits = 0
        while stack:
            node, ready = stack.pop()
            visits += 1
            budget.charge()
            if visits > 4096:
                raise Refusal("row evaluator work limit")
            key = id(node)
            if key in cache:
                continue
            if type(node) is Variable:
                if key not in ids:
                    raise Refusal("foreign variable")
                j = ids[key]
                cache[key] = {(j,): Q(1)}, {(j,): Q(1)}, magnitude[j], magnitude[j]
            elif type(node) is Constant:
                if np.asarray(node.value).shape != ():
                    raise Refusal("nonscalar constant")
                value = float(node.value)
                if not math.isfinite(value):
                    raise Refusal("nonfinite constant")
                cache[key] = {(): Q(str(value))}, {(): Q(value)}, abs(Q(value)), Q(0)
            elif type(node) is UnaryOp and node.op == 'neg':
                if not ready:
                    stack.extend(((node, True), (node.operand, False)))
                    continue
                candidate, native, majorant, gradient = cache[id(node.operand)]
                cache[key] = ({t: -a for t, a in candidate.items()},
                              {t: -a for t, a in native.items()}, majorant, gradient)
            elif type(node) is BinaryOp and node.op in ('+', '-', '*'):
                if not ready:
                    stack.extend(((node, True), (node.right, False), (node.left, False)))
                    continue
                a, an, am, ag = cache[id(node.left)]
                b, bn, bm, bg = cache[id(node.right)]
                majorant = am * bm if node.op == '*' else am + bm
                gradient = am * bg + bm * ag if node.op == '*' else ag + bg
                cache[key] = combine(a, b, node.op), combine(an, bn, node.op), majorant, gradient
            else:
                raise Refusal("unsupported evaluator operation")
            budget.charge(0, cache[key][2], cache[key][3])
            if cache[key][2] > 10**100:
                raise Refusal("evaluator magnitude limit")
        return (*cache[id(root)], visits)

    constraints = list(model._constraints)
    if len(constraints) > 32768:
        raise Refusal("row limit")
    # Recover builder rows read-only, just as the declared verifier does.
    constraints += model._builder_linear_constraints()
    if len(constraints) > 32768:
        raise Refusal("row limit")
    if model._objective is not None:
        # The objective is a route screen, never a premise row. Determine its
        # degree without copying a growing polynomial at each addition.
        degrees = {}
        pending = [(model._objective.expression, False)]
        while pending:
            node, ready = pending.pop()
            budget.charge()
            key = id(node)
            if key in degrees:
                continue
            if type(node) is Variable and key in ids:
                degrees[key] = 1
            elif type(node) is Constant and np.asarray(node.value).shape == ():
                if not math.isfinite(float(node.value)):
                    raise Refusal("nonfinite objective constant")
                degrees[key] = 0
            elif type(node) is UnaryOp and node.op == 'neg':
                if not ready:
                    pending.extend(((node, True), (node.operand, False)))
                    continue
                degrees[key] = degrees[id(node.operand)]
            elif type(node) is BinaryOp and node.op in ('+', '-', '*'):
                if not ready:
                    pending.extend(((node, True), (node.right, False), (node.left, False)))
                    continue
                a, b = degrees[id(node.left)], degrees[id(node.right)]
                degrees[key] = a + b if node.op == '*' else max(a, b)
            else:
                raise Refusal("unsupported objective route")
            if degrees[key] > 1:
                raise Refusal("nonaffine objective route")
    if getattr(model, '_builder_quadratic_objective', None) is not None:
        raise Refusal("quadratic builder objective route")
    rows = []
    for constraint in constraints:
        if type(constraint) is not Constraint:
            raise Refusal("nonalgebraic constraint")
        terms, native, majorant, gradient, visits = expand(constraint.body)
        if constraint.rhs != 0:
            raise Refusal("nonzero native RHS")
        reconstruction = Q(0)
        for term in terms.keys() | native.keys():
            bound = Q(1)
            for j in term:
                bound *= magnitude[j]
            reconstruction += abs(terms.get(term, 0) - native.get(term, 0)) * bound
        scale = max(Q(1), abs(terms.get((), 0)), gradient)
        # The supported +,-,* tape and its degree-two reverse derivatives use
        # fewer than 32 operations per captured reference. No cancellation is
        # discarded in majorant/gradient. Reserve the second tau for arithmetic.
        count = 32 * visits
        gamma = Q(count, 2**53 - count)
        rounding = gamma * max(Q(1), majorant, gradient) + guard
        if rounding >= Q(1, 10**6) * scale:
            raise Refusal("uncertified evaluator arithmetic")
        error = Q(1, 10**4) + Q(2, 10**6) * scale + reconstruction
        lower_side = Q(0) if constraint.sense in ('==', '>=') else None
        upper_side = Q(0) if constraint.sense in ('==', '<=') else None
        if lower_side is None and upper_side is None:
            raise Refusal("unknown row sense")
        rows.append(Row(terms, lower_side, upper_side, error))
    return Problem(rows, lower, upper, box_lower, box_upper, binaries, Q(1, 10**5) + guard)


def installable(variable, cap):
    """Keep a positive interval, including through the scalar fixed-column test."""
    from discopt.modeling.core import VarType

    if variable.var_type != VarType.CONTINUOUS:
        return False
    lower = float(variable.lb)
    upper = upward(cap)
    # Narrow-interval handling in downstream scalar relaxations uses 1e-12.
    # Refuse that range; no tolerance-sized positive interval becomes zero here.
    return upper > lower + 1e-12 and upper < float(variable.ub)


def _discard_native_caps():
    return None


@dataclass
class NativeCaps:
    """A certificate awaiting an unchanged native-kernel model and unit column map."""

    model: object
    problem: Problem
    caps: dict[int, Q]
    budget: Budget
    seconds_remaining: float = math.inf
    variables: tuple = field(init=False)
    types: tuple = field(init=False)
    rows: tuple = field(init=False)
    objective: object = field(init=False)

    def __post_init__(self):
        self.variables = tuple(self.model._variables)
        self.types = tuple(v.var_type for v in self.variables)
        self.rows = tuple((c, c.body, c.sense, c.rhs) for c in self.model._constraints)
        self.objective = self.model._objective.expression if self.model._objective else None

    def __reduce__(self):
        # Runtime authority is not transferred through pickle either.
        return _discard_native_caps, ()

    def __deepcopy__(self, memo):
        # A clone must not acquire its source's authority to publish a cap.
        return self

    def owns(self, model):
        self.budget.charge(len(self.variables) + len(self.rows))
        if model is not self.model or getattr(model, '_builder_linear_blocks', None):
            return False
        if len(model._variables) != len(self.variables) or len(model._constraints) != len(self.rows):
            return False
        if (model._objective.expression if model._objective else None) is not self.objective:
            return False
        for j, (current, original) in enumerate(zip(model._variables, self.variables)):
            if current is not original or current.var_type != self.types[j]:
                return False
            if (not math.isfinite(float(current.lb)) or not math.isfinite(float(current.ub))
                    or Q(float(current.lb)) < self.problem.lower[j]
                    or Q(float(current.ub)) > self.problem.upper[j]):
                return False
        return all(c is old and c.body is body and c.sense == sense and c.rhs == rhs
                   for c, (old, body, sense, rhs) in zip(model._constraints, self.rows))


def marker(applicable, acted, seconds):
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "0":
        return
    print(f'[feature] name=mixfix applicable={int(applicable)} '
          f'acted={int(acted)} seconds={seconds:.9f}', file=sys.stderr, flush=True)


def prepare_native(model, lb, ub, n_vars, source=None):
    """Return a private native model and box, or the original arguments."""
    import numpy as np

    state = model.__dict__.pop('_mixfix_pending_native', None)
    if state is None:
        return model, ub
    start = time.monotonic()
    candidate = None
    try:
        state.budget.deadline = start + state.seconds_remaining
        state.budget.charge(0)
        if source is not None or not state.owns(model):
            raise Refusal('native premise ownership or source map')
        lower = np.asarray(lb, dtype=np.float64)
        upper = np.asarray(ub, dtype=np.float64)
        if (n_vars != len(state.variables) or lower.shape != (len(state.variables),)
                or upper.shape != lower.shape or not np.all(np.isfinite(lower))
                or not np.all(np.isfinite(upper))):
            raise Refusal('native column map')
        installed = {j: upward(cap) for j, cap in state.caps.items()
                     if installable(model._variables[j], cap)
                     and upward(cap) > lower[j] + 1e-12 and upward(cap) < upper[j]}
        if not installed:
            raise Refusal('native box already contains the caps')
        candidate = model.clone()
        state.budget.charge(0)
        capped_upper = upper.copy()
        for j, cap in installed.items():
            candidate._variables[j].ub = cap
            capped_upper[j] = cap
            if candidate._variables[j].is_fixed:
                raise Refusal('positive cap became fixed')
        for j, variable in enumerate(candidate._variables):
            state.budget.charge()
            low, high = native_endpoints(variable)
            if low < state.problem.box_lower[j] or high > state.problem.box_upper[j]:
                raise Refusal('native incumbent box exceeds the certified box')
    except Exception:
        candidate = None
    finally:
        marker(True, candidate is not None, time.monotonic() - start)
    return (model, ub) if candidate is None else (candidate, capped_upper)


def prepare(model, options):
    """Finish preparation before ordinary solving; never keep an entry wrapper.

    Return a complete result or a refusal/cap plan with the remaining budget.
    A pending plan belongs to this model and is consumed by its first native
    attempt. Any later solve clears an unused plan before doing new work.
    """
    from discopt.modeling.core import (
        SolveResult, _SOLVE_DEPTH, _SOLVE_OWNED_MODELS, solve_entry_box,
    )

    start = time.monotonic()
    try:
        limit = float(options.get('time_limit', 3600))
    except Exception:
        marker(False, False, time.monotonic() - start)
        return None, options.get('time_limit', 3600)
    applicable = False
    proof = None
    state = None
    try:
        # Nested solves can see a parent's presolved box. They cannot recapture
        # it as an original declared box, even when they reuse the same model.
        if _SOLVE_DEPTH.get() > 1:
            raise Refusal('nested solve')
        entry = solve_entry_box(model)
        if len(_SOLVE_OWNED_MODELS.get()) > 1:
            raise Refusal('nested owned model')
        if entry is not None:
            if model.__dict__.get('_mixfix_seen_entry') is entry:
                raise Refusal('already prepared this solve entry')
            # Existing ownership contexts cross copied worker contexts. A stack
            # walk cannot detect a parent suspended on another thread.
            model._mixfix_seen_entry = entry
        model.__dict__.pop('_mixfix_pending_native', None)
        for name in ('lazy_constraints', 'incumbent_callback', 'node_callback',
                     'cut_callback', 'decomposition', 'decomposition_structure'):
            if options.get(name) is not None:
                raise Refusal('unsupported callback or decomposition')
        if options.get('solver') not in (None, 'bb'):
            raise Refusal('external or separately routed backend')
        if (options.get('presolve_polynomial') or options.get('presolve_reverse_ad')
                or options.get('skip_convex_check') or options.get('nlp_bb') is True):
            raise Refusal('unsupported rewrite or forced route')
        # Preparation and native admission together may consume at most 10%
        # of the supplied solve budget. Ordinary solving between the two steps
        # does not consume this allowance; its own remaining time still does.
        allowance = max(0.0, limit) * 0.1
        budget = Budget(deadline=start + allowance)
        screen(model, budget)
        structural_screen(model, budget)
        if entry is not None:
            budget.charge(len(model._variables))
            if any(float(v.lb) != float(entry[0][j]) or float(v.ub) != float(entry[1][j])
                   for j, v in enumerate(model._variables)):
                raise Refusal('working box differs from solve entry')
        source_map_screen(model, budget)
        budget.charge(0)
        # Only a published contradiction or a ready native-cap plan admits
        # this feature. Capture without a usable plan is still a refusal.
        problem = capture(model, budget)
        proof = Certifier(problem, budget).certify()
        applicable = bool(proof.contradictions)
        if proof.caps and not proof.contradictions and any(
            installable(model._variables[j], cap) for j, cap in proof.caps.items()
        ):
            applicable = True
            state = NativeCaps(model, problem, proof.caps, budget)
        elapsed = time.monotonic() - start
        if proof is not None and proof.contradictions:
            from discopt.solvers._publication import start_points

            # This runs before any search, so the caller's start points and
            # the model's last solve are the only possible incumbents.
            # Infeasibility is never published against one, feasible or not.
            if start_points(options.get('initial_point'), options.get('warm_start'), model):
                raise Refusal('start point supplied')
            from discopt.solver import _presolve_infeasible_fields
            certificate = proof.contradictions[0]
            summary = (f'mixfix summary upper={upward(certificate["upper"]):.17g} '
                  f'lower={float(certificate["lower"]):.17g} '
                  f'records={certificate["records"]}')
            details = 'mixfix exact certificate ' + repr(certificate)
            premises = 'mixfix exact premises ' + repr(asdict(problem))
            result = SolveResult(status='infeasible', gap_certified=True,
                                 **_presolve_infeasible_fields('mixfix'))
            budget.charge(0)
            print(summary, file=sys.stderr, flush=True)
            print(details, file=sys.stderr, flush=True)
            print(premises, file=sys.stderr, flush=True)
            elapsed = time.monotonic() - start
            budget.charge(0)
            marker(True, True, elapsed)
            return result, max(0.0, limit - elapsed)
        if state is not None:
            budget.charge(0)
            elapsed = time.monotonic() - start
            state.seconds_remaining = max(0.0, allowance - elapsed)
            model._mixfix_pending_native = state
        marker(applicable, False, elapsed)
        return None, (max(0.0, limit - elapsed) if state is not None
                      else options.get('time_limit', 3600))
    except Exception:
        if state is not None and model.__dict__.get('_mixfix_pending_native') is state:
            model.__dict__.pop('_mixfix_pending_native', None)
        marker(False, False, time.monotonic() - start)
        return None, options.get('time_limit', 3600)
