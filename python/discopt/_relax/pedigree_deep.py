"""Rounded deep-pedigree relaxation, with a checked returning MILP pre-step.

Only the original binaries are integral. Every stored coefficient is either
kept exactly or covered by the coefficient perturbation. The source model is
never rewritten. All construction remains private until admission.
"""

from __future__ import annotations

import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np

from discopt import _pedigree_features

from . import pedigree_lifting as legacy
from .pedigree_lifting import (
    BinaryOp,
    Constant,
    IndexExpression,
    ObjectiveSense,
    Plan,
    Refuse,
    SumExpression,
    UnaryOp,
    Unfinished,
    Variable,
    VarType,
    exact,
    up,
)

GRID = 4096
DEN = 1024
MAX_NEW_ROWS = 6000
MAX_ROWS = 8192
MAX_NONZEROS = 1_000_000
MAX_BYTES = 128 * 1024**2
# Bound pending traversal entries before allocating them. The reservation is
# part of every staged-storage check, including while a generator is suspended.
# 256 bytes per entry covers tuples, coefficient floats and list over-allocation.
MAX_PENDING_TERMS = 8192
TRAVERSAL_RESERVE = 256 * MAX_PENDING_TERMS
CLOCK_BACKSTOP = 120


class PointRefusal(Refuse):
    """A final original point failed; it may expose a missing lattice cell."""

    def __init__(self, point, value):
        super().__init__(f"original quadratic not exactly satisfied: {float(value):.12g}")
        self.point = point


@dataclass
class Pricing:
    factor: object
    selected: list
    y: dict
    w: dict
    retained: dict


class BestChecked:
    """DISCOPT_PEDIGREE_DEEP_BEST_CHECKED=1: one prepare() call's carried pair.

    point is (z, r), the lowest exact objective of any backend incumbent, in
    any round, whose rounding r passed every exact original row and the packed
    quadratic; a later failing or unreadable point never clears it. lower is
    (L, E, A) of the largest paid bound of a completed round. Each round's
    bound is valid: pricing only adds valid chords, so every round relaxes
    the same original set. Nothing is passed into the backend.
    """

    def __init__(self):
        self.point = None
        self.lower = None
        self.nodes = 0  # of the last backend solve
        self.g = None

    def offer(self, z, r):
        if self.point is None or z < self.point[0]:
            self.point = (z, np.array(r, dtype=float))

    def close_round(self, p, options, raw, reported, dual, g):
        """The end of one round: the pair to publish, or a refusal."""
        self.g = g
        r = legacy.backend_incumbent(p, raw, reported, dual)
        z, E = legacy.incumbent_objective(p, r, reported)
        L, A = legacy.backend_bound(p, z, E, dual, g)
        if self.lower is None or L > self.lower[0]:
            self.lower = (L, E, A)
        failure = None
        try:
            legacy.exact_check(p, r)
        except Refuse as exc:
            failure = exc
        else:
            self.offer(z, r)
        if self.point is None:
            raise failure
        z_c, r_c = self.point
        L, E, A = self.lower
        if L > z_c:
            raise Refuse("contract failure: paid bound above the checked incumbent")
        if failure is not None and not legacy.paid_gap_closed(z_c, L, options):
            if isinstance(failure, PointRefusal):
                raise failure  # prices as on main
            # Another original row failed: there is nothing to price, and the
            # loop exit publishes the carried pair as feasible.
            raise Unfinished(str(failure)) from failure
        return r_c, z_c, L, E, A

    def publish(self, model, p, options, deadline):
        """The carried pair when a later round or its pricing is unfinished."""
        if self.point is None or self.lower is None:
            return None
        z_c, r_c = self.point
        L, E, A = self.lower
        if L > z_c:
            raise Refuse("contract failure: paid bound above the checked incumbent")
        stopped = "time_limit" if time.perf_counter() >= deadline else "unresolved"
        return legacy.publish(model, p, options, r_c, z_c, L, E, A, self.g, self.nodes, stopped)


class Budget:
    def __init__(self, deadline):
        self.deadline = deadline
        self.visits = self.terms = self.work = self.pairs = 0
        self.weight = Q(0)  # underflow scaling of the last terms() walk, upward

    def charge(self, n=1):
        self.work += n
        if self.work > 128_000_000 or time.perf_counter() > self.deadline:
            reason = (
                f"deep work or construction deadline: work={self.work}, visits={self.visits}, "
                f"remaining={self.deadline - time.perf_counter():.3f}"
            )
            raise Unfinished(reason)

    def visit(self):
        self.visits += 1
        if self.visits > 8_000_000:
            raise Refuse("deep expression visits")
        if self.visits % 256 == 1:
            self.charge(256)


def _scalar_float(value):
    if isinstance(value, np.ndarray):
        if value.shape != ():
            raise Refuse("non-scalar literal")
        value = value.item()
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise Refuse("numeric literal") from exc
    if not math.isfinite(value):
        raise Refuse("nonfinite literal")
    numerator, denominator = value.as_integer_ratio()
    if max(numerator.bit_length(), denominator.bit_length()) > 256:
        raise Refuse("numeric literal bit ceiling")
    return value


def _multiply(a, b):
    if a == 1:
        return b
    if b == 1:
        return a
    c = a * b
    if not math.isfinite(c) or Q(c) != Q(a) * Q(b):
        raise Refuse("nonrepresentable combined coefficient")
    return c


def _coordinate(refs, variable, index):
    try:
        return refs[(id(variable), index)]
    except KeyError as exc:
        raise Refuse("missing variable incidence") from exc


def terms(root, refs, budget):
    """Iterative scalar-term walk; no intermediate million-entry rational map."""
    if getattr(root, "shape", None) != ():
        raise Refuse("non-scalar expression")
    stack = [(root, 1.0)]
    # Underflow scaling, as in legacy.capture; float products of constants may
    # round down, so each factor is counted twice.
    weight, operations = 0.0, 0
    while stack:
        node, coef = stack.pop()
        budget.visit()
        weight += 2 * abs(coef)
        operations += 1
        if isinstance(node, BinaryOp) and node.op in ("+", "-"):
            if len(stack) + 2 > MAX_PENDING_TERMS:
                raise Refuse("deep pending expression stack")
            stack.append((node.left, coef))
            stack.append((node.right, coef if node.op == "+" else -coef))
            continue
        if isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((node.operand, -coef))
            continue
        if isinstance(node, SumExpression) and getattr(node.operand, "shape", None) == ():
            stack.append((node.operand, coef))
            continue
        if isinstance(node, BinaryOp) and node.op == "*":
            if isinstance(node.left, Constant):
                stack.append((node.right, _multiply(coef, _scalar_float(node.left.value))))
                continue
            if isinstance(node.right, Constant):
                stack.append((node.left, _multiply(coef, _scalar_float(node.right.value))))
                continue
        todo, factors = [node], []
        outer, product, count = 2 * abs(coef), 1.0, 0
        while todo:
            a = todo.pop()
            budget.visit()
            count += 1
            if isinstance(a, Constant):
                product *= max(1.0, abs(_scalar_float(a.value)))
                coef = _multiply(coef, _scalar_float(a.value))
            elif isinstance(a, Variable) and getattr(a, "shape", None) == ():
                factors.append(_coordinate(refs, a, 0))
            elif (
                isinstance(a, IndexExpression)
                and isinstance(a.base, Variable)
                and len(a.base.shape) == 1
                and isinstance(a.index, (int, np.integer))
            ):
                j = int(a.index)
                if not -a.base.size <= j < a.base.size:
                    raise Refuse("index range")
                factors.append(_coordinate(refs, a.base, j % a.base.size))
            elif isinstance(a, BinaryOp) and a.op == "*":
                todo.extend((a.left, a.right))
            elif (
                isinstance(a, BinaryOp)
                and a.op == "**"
                and isinstance(a.right, Constant)
                and exact(a.right.value) == 2
            ):
                todo.extend((a.left, a.left))
            else:
                raise Refuse("unsupported scalar term")
            if len(factors) > 2 or len(todo) > 8:
                raise Refuse("term degree")
        # Factors of at least one first; the possibly tiny outer factor last.
        weight += count * 2.0 ** len(factors) * product * outer
        operations += count + 4
        if coef:
            if not math.isfinite(coef) or not 2.0**-80 <= abs(coef) <= 2.0**40:
                raise Refuse("coefficient arithmetic range")
            key = tuple(sorted(factors))
            if len(key) == 2:
                budget.terms += 1
                if budget.terms > 1_000_000:
                    raise Refuse("deep term ceiling")
            yield key, coef
    budget.weight = legacy.weight_bound(weight, operations)


@dataclass
class Quadratic:
    matrix: np.ndarray
    side: Q

    def value(self, r):
        # Sum exact binary64 coefficients using a common binary denominator.
        ids = [i for i, v in enumerate(r) if v]
        common = 1 << 160
        value = 0
        for ip, i in enumerate(ids):
            numerator, denominator = float(self.matrix[i, i]).as_integer_ratio()
            value += numerator << (160 - denominator.bit_length() + 1)
            for j in ids[ip + 1 :]:
                numerator, denominator = float(self.matrix[i, j]).as_integer_ratio()
                value += 2 * (numerator << (160 - denominator.bit_length() + 1))
        return Q(value, common)

    def feasible(self, r):
        return self.value(r) <= self.side


@dataclass
class Factor:
    parents: list
    order: list
    weights: np.ndarray
    diagonal: list
    epsilon_minus: Q
    height: list
    denominators: list
    units: list


def _verify_factor(k, parents, scale_q, budget):
    """Authorize every proposed factor entry independently of leaf search."""
    n = len(k)
    # B=2(I-P): check the full upper triangle, including zeros. Exact
    # symmetry proves the lower triangle without repeating the arithmetic.
    pa = np.array([ps[0] if ps else n for ps in parents])
    pb = np.array([ps[1] if ps else n for ps in parents])
    diagonal_q = []
    suffix_width = np.cumsum([1 + len(ps) for ps in parents][::-1])[::-1]
    for i, ps in enumerate(parents):
        budget.charge((1 + len(ps)) * n + int(suffix_width[i]))
        row = 2 * k[i].astype(np.int64)
        for p in ps:
            row -= k[p]
        ext = np.append(row, 0)
        checked = 2 * row[i:] - ext[pa[i:]] - ext[pb[i:]]
        d = int(checked[0])
        checked[0] = 0
        if d <= 0 or np.any(checked):
            raise Refuse("exact pedigree factor certificate")
        diagonal_q.append(legacy.bounded(scale_q * d / (4 * GRID)))
    return diagonal_q


def _aggregate_weights(parents, order, budget):
    n = len(parents)
    budget.charge(n * n)
    t = np.zeros((n, n), dtype=np.int32)
    for i in order:
        budget.charge(n)
        t[i, i] = DEN
        if parents[i]:
            p, q = parents[i]
            total = t[p].astype(np.int64) + t[q]
            if np.any(total % 2) or np.max(total) > 2 * DEN:
                raise Refuse("aggregate denominator ceiling")
            t[i] += (total // 2).astype(np.int32)
    return t


def recognize(a, selected, budget):
    """Propose by bounded leaf peeling; authorize only by a full exact identity."""
    n = len(a)
    if n == 0 or TRAVERSAL_RESERVE + n * n * 24 + 16 * budget.terms > MAX_BYTES:
        raise Refuse("deep staged storage")
    budget.charge(2 * n * n)
    diagonal = np.diag(a)
    if (
        not np.array_equal(a, a.T)
        or np.any(diagonal <= 0)
        or np.any(a < 0)
        or not np.any(a - np.diag(diagonal))
    ):
        raise Refuse("nonnegative quadratic with explicit diagonals required")
    scale = float(diagonal.min())
    proposed = np.rint(a * (GRID / scale))
    largest = float(proposed.max())
    if not np.isfinite(proposed).all() or largest > np.iinfo(np.int32).max or largest < 0:
        raise Refuse("dyadic proposal range")
    k = proposed.astype(np.int32)
    del proposed
    # Integer dot products stay exact, with no int64 overflow in fingerprints.
    prime = 2**31 - 1
    if n * int(largest) * prime >= 2**63 or 36 * int(largest) >= 2**63:
        raise Refuse("integer arithmetic range")
    weights = np.array([pow(37, j, prime) for j in range(n)], dtype=np.int64)
    hashes = (k @ weights) % prime
    candidates = []
    for i in range(n):
        budget.charge(n)
        candidates.append(
            np.flatnonzero((2 * k[i].astype(np.int64) >= np.diag(k)) & (np.arange(n) != i)).tolist()
        )
    alive = np.ones(n, dtype=bool)
    queue = deque(range(n))
    queued = set(range(n))
    parents, deletion = [None] * n, []
    while queue:
        i = queue.popleft()
        queued.discard(i)
        if not alive[i]:
            continue
        budget.charge(n)
        active_ids = np.flatnonzero(alive)
        h = [v for v in candidates[i] if alive[v]]
        found = None
        if k[i, i] == GRID and np.count_nonzero(k[i, active_ids]) == 1:
            found = ()
        else:
            for ip, p in enumerate(h):
                for q in h[ip + 1 :]:
                    budget.pairs += 1
                    budget.charge()
                    if budget.pairs > 2_000_000:
                        raise Refuse("parent-pair ceiling")
                    if int(k[p, q]) != 2 * (int(k[i, i]) - GRID):
                        continue
                    residual = 2 * int(k[i, i]) - int(k[p, i]) - int(k[q, i])
                    if (
                        2 * int(hashes[i])
                        - int(hashes[p])
                        - int(hashes[q])
                        - residual * int(weights[i])
                    ) % prime:
                        continue
                    budget.charge(len(active_ids))
                    difference = (
                        2 * k[i, active_ids].astype(np.int64) - k[p, active_ids] - k[q, active_ids]
                    )
                    if np.any(difference[active_ids != i]):
                        continue
                    found = (p, q)
                    break
                if found is not None:
                    break
        if found is None:
            continue
        parents[i] = found
        deletion.append(i)
        alive[i] = False
        budget.charge(n)
        hashes = (hashes - k[:, i].astype(np.int64) * int(weights[i])) % prime
        for p in found:
            if p not in queued:
                queue.append(p)
                queued.add(p)
    if len(deletion) != n:
        raise Refuse("no complete acyclic parent proposal")
    order = deletion[::-1]
    scale_q = Q(scale)
    diagonal_q = _verify_factor(k, parents, scale_q, budget)
    t = _aggregate_weights(parents, order, budget)
    budget.charge(n * n)
    height = t[np.asarray(selected, dtype=bool)].sum(axis=0, dtype=np.int64)
    denominators, units = [], []
    for j in range(n):
        budget.charge(n)
        entries = t[np.asarray(selected, dtype=bool), j]
        gcd = math.gcd(DEN, int(np.gcd.reduce(entries, initial=0)))
        denominators.append(DEN // gcd)
        ids = np.flatnonzero(entries)
        source_ids = np.flatnonzero(selected)
        units.append(int(source_ids[ids[0]]) if len(ids) == 1 and entries[ids[0]] == DEN else None)
    # The capture range and binary64 mantissa bound give a common dyadic
    # denominator. Integer accumulation avoids a rational object per term.
    precision = 160
    common = 1 << precision
    scale_int = scale_q * common / GRID
    if scale_int.denominator != 1:
        raise Refuse("perturbation arithmetic range")
    scale_int = scale_int.numerator
    epsilon_numerator = 0
    source_ids = np.flatnonzero(selected)
    for ip, i in enumerate(source_ids):
        budget.charge(len(source_ids) - ip)
        for j in source_ids[ip:]:
            numerator, denominator = float(a[i, j]).as_integer_ratio()
            shift = precision - (denominator.bit_length() - 1)
            if shift < 0:
                raise Refuse("perturbation denominator range")
            error = scale_int * int(k[i, j]) - (numerator << shift)
            if error > 0:
                epsilon_numerator += error * (1 if i == j else 2)
    eps = legacy.bounded(Q(epsilon_numerator, common))
    return Factor(
        parents, order, t, diagonal_q, eps, [Q(int(v), DEN) for v in height], denominators, units
    )


def _positive_sum_upper(values):
    values = np.asarray(values, dtype=float)
    value = float(values.sum())
    nu = Q(values.size + 4, 2**53)
    if nu >= 1 or not math.isfinite(value):
        raise Refuse("evaluation arithmetic range")
    return Q(up(Q(value) / (1 - nu) + Q(values.size + 4, 2**100)))


def acceptance_charge(a, selected, visits, side, raw_side=None, constant=Q(0), weight=Q(0)):
    """Declared verifier: binaries snap before evaluation; fixed zeros do not.

    ``weight`` (the row's underflow scaling, accumulated by terms()) scales the absolute
    2^-1022 an operation may lose to underflow, including flush-to-zero."""
    from discopt.validation import feasibility

    if feasibility.ABS_TOL != 1e-6 or feasibility.INT_TOL != 1e-5:
        raise Refuse("unsupported declared acceptance profile")
    e = Q(feasibility.ABS_TOL)
    mask = np.asarray(selected, dtype=bool)
    fixed = ~mask
    sf = _positive_sum_upper(a[np.ix_(fixed, mask)])
    ff = _positive_sum_upper(a[np.ix_(fixed, fixed)])
    b = np.where(mask, 1.0, float(e))
    magnitude = Q(up(_positive_sum_upper((a @ b) * b) / (1 - Q(2 * len(a) + 8, 2**53))))
    g = a @ b * 2
    gamma_j = Q(16 * visits + 32 * len(a) + 16, 2**53)
    jacobian = Q(up(Q(float(np.max(g * b))) / (1 - gamma_j) + Q(1, 2**80)))
    tau = Q(up(e * max(Q(1), abs(side), abs(side if raw_side is None else raw_side), jacobian)))
    nu = Q(16 * visits + 16, 2**53)
    if nu >= Q(1, 2):
        raise Refuse("evaluator operation count")
    beta = Q(
        up(
            nu
            / (1 - nu)
            * (magnitude + abs(constant) + abs(side if raw_side is None else raw_side))
            + Q(4 * visits + 16, 2**100)
        )
    )
    # Rounded up to a short rational (bounded() limits coefficient sizes).
    underflow = max(Q(1, 2**200), Q(up(4 * Q(1, 2**1022) * weight)))
    return legacy.bounded(tau + beta + underflow + 2 * e * sf + e * e * ff)


def _affine_guard(poly, side, sense, selected, visits, weight=Q(0)):
    """Prove the copied row exact at restored selections by an integer margin.

    ``weight`` (the row's underflow scaling, accumulated by terms()) scales the absolute
    2^-1022 an operation may lose to underflow, including flush-to-zero."""
    if side.denominator != 1 or any(v.denominator != 1 for v in poly.values()):
        raise Refuse("deep affine integer grid")
    e = Q(1e-6)
    magnitude = sum(abs(v) * (1 if not key or selected[key[0]] else e) for key, v in poly.items())
    fixed = sum(abs(v) * e for key, v in poly.items() if key and not selected[key[0]])
    gradients = max(
        [abs(v) * (1 if selected[key[0]] else e) for key, v in poly.items() if key] + [Q(0)]
    )
    tau = Q(up(e * max(Q(1), abs(side), gradients)))
    nu = Q(16 * visits + 16, 2**53)
    if (
        nu >= Q(1, 2)
        or fixed
        + tau
        + nu / (1 - nu) * (magnitude + abs(side))
        + Q(4 * visits + 16, 2**100)
        + 4 * Q(1, 2**1022) * weight
        >= 1
    ):
        raise Refuse("deep affine acceptance margin")
    return ({key[0]: value for key, value in poly.items() if key}, side - poly.get((), 0), sense)


def plan(model, deadline):
    budget = Budget(min(deadline, time.perf_counter() + CLOCK_BACKSTOP))
    if not isinstance(model, legacy.Model):
        raise Refuse("deep model type")
    if len(model._constraints) > MAX_ROWS:
        raise Refuse("deep source row ceiling")
    refs, lower, upper, selected = {}, [], [], []
    total = 0
    for v in model._variables:
        budget.charge()
        if not isinstance(v, Variable):
            raise Refuse("deep variable type")
        total += v.size
        if total > 1_000_000 or TRAVERSAL_RESERVE + total * total * 24 > MAX_BYTES:
            raise Refuse("deep variable/storage ceiling")
        for j in range(v.size):
            budget.charge()
            lo, hi = float(np.asarray(v.lb).flat[j]), float(np.asarray(v.ub).flat[j])
            binary = v.var_type in (VarType.BINARY, VarType.INTEGER) and lo == 0 and hi == 1
            if not binary and not lo == hi == 0:
                raise Refuse("deep domains")
            if (id(v), j) in refs:
                raise Refuse("duplicate variable coordinate")
            refs[(id(v), j)] = len(lower)
            lower.append(lo)
            upper.append(hi)
            selected.append(binary)
    # Legacy loads this shared module for domain-admissible models. Refuse
    # other domains before importing setup that ordinary solving also pays.
    from .binary_multilinear_reform import _model_carries_unsupported_state

    # The shared state predicate scans this already bounded row list.
    budget.charge(len(model._constraints) + 1)
    if _model_carries_unsupported_state(model) or getattr(model, "_complementarities", ()):
        raise Refuse("deep unsupported model state")
    if model._objective is None:
        raise Refuse("deep objective required")
    objective = {}
    visits = budget.visits
    for key, c in terms(model._objective.expression, refs, budget):
        if len(key) > 1:
            raise Refuse("deep linear objective required")
        if key and not selected[key[0]]:
            raise Refuse("objective on a fixed coordinate")
        if key in objective:
            raise Refuse("repeated objective term")
        objective[key] = legacy.bounded(Q(c))
    # Repeated terms are refused, so the captured coefficients bound the
    # native evaluation's magnitude (legacy.paid charges its error).
    objective_magnitude = sum((abs(v) for v in objective.values()), Q(0))
    objective_visits = budget.visits - visits
    objective_weight = budget.weight
    originals, affine = [], []
    affine_nonzeros = 0

    def staging(extra=0):
        # Includes both original-row dictionaries, bounded rational payloads,
        # and room for every optional new row. Opaque backend memory is bounded
        # separately by row/nonzero ceilings and the caller's process limit.
        if (
            affine_nonzeros + extra > MAX_NONZEROS
            or TRAVERSAL_RESERVE
            + total * total * 24
            + budget.terms * 16
            + 512 * (total + len(originals) + MAX_NEW_ROWS + affine_nonzeros + extra)
            > MAX_BYTES
        ):
            raise Refuse("deep staged row/nonzero storage")

    a, theta, qvisits, raw_side, constant = None, None, 0, None, Q(0)
    qweight = Q(0)
    for constraint in model._constraints:
        if np.ndim(constraint.rhs) != 0 or not hasattr(constraint, "body"):
            raise Refuse("deep scalar algebraic rows required")
        before = budget.visits
        poly, matrix = {}, None
        for key, c in terms(constraint.body, refs, budget):
            if len(key) == 2:
                if matrix is None:
                    if a is not None or constraint.sense != "<=":
                        raise Refuse("one quadratic upper row required")
                    budget.charge(total * total)
                    matrix = np.zeros((total, total))
                i, j = key
                if c < 0 or matrix[i, j] != 0:
                    raise Refuse("positive unique quadratic terms required")
                matrix[i, j] = matrix[j, i] = c if i == j else c / 2
            else:
                if key in poly:
                    raise Refuse("repeated affine or constant term")
                staging(len(poly) + int(key not in poly))
                poly[key] = legacy.bounded(poly.get(key, Q(0)) + Q(c))
        side = exact(constraint.rhs)
        if matrix is not None:
            if any(value for key, value in poly.items() if key):
                raise Refuse("pure quadratic row required")
            constant = poly.get((), Q(0))
            raw_side = side
            a, theta, qvisits = matrix, side - constant, budget.visits - before
            qweight = budget.weight
        else:
            affine_nonzeros += len(poly)
            staging()
            affine.append(
                _affine_guard(
                    poly,
                    side,
                    constraint.sense,
                    selected,
                    budget.visits - before,
                    budget.weight,
                )
            )
            originals.append((poly, side, constraint.sense))
    if a is None:
        raise Refuse("deep quadratic row required")
    staging()
    factor = recognize(a, selected, budget)
    budget.charge(3 * total * total)
    gamma = acceptance_charge(a, selected, qvisits, theta, raw_side, constant, qweight)
    normalized_objective = {
        key: value * (-1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1)
        for key, value in objective.items()
    }
    rows, lo, hi, history, pricing = separate(
        factor, selected, normalized_objective, affine, theta + factor.epsilon_minus + gamma, budget
    )
    p = Plan(
        rows,
        lower + lo,
        upper + hi,
        {},
        originals,
        objective,
        model._objective.sense == ObjectiveSense.MAXIMIZE,
        total,
        Q(0),
        Quadratic(a, theta),
        objective_magnitude,
        objective_visits,
        objective_weight,
    )
    p.deep_budget = budget
    p.deep_gamma = gamma
    p.deep_epsilon = factor.epsilon_minus
    p.deep_history = history
    p.deep_pricing = pricing
    p.deep_copied_rows = len(affine)
    # History contains optimal LPs only. Reserve one slot for a final failed
    # private LP; the cold loop always permits its first MILP, including after
    # 31 successful root solves. Either path uses at most 32 solves in total.
    p.deep_rounds_left = 31 - len(history)
    factor.weights = np.empty((0, 0), dtype=np.int32)
    return p


def separate(factor, selected, objective, affine, side, budget):
    """Build sparse definitions and freeze a quota-bounded root chord subset."""
    import highspy

    budget.charge()
    h = highspy.Highs()
    if h.version() != "1.15.1":
        raise Refuse("uncertified HiGHS cutoff adapter version")
    for key, value in [
        ("output_flag", False),
        ("threads", 1),
        ("presolve", "off"),
        ("solver", "simplex"),
    ]:
        if h.setOptionValue(key, value) != highspy.HighsStatus.kOk:
            raise Refuse("deep LP options")
    n = len(selected)
    rows, lower, upper, history = [], [], [], []
    nonzeros = sum(bool(key) for key in objective) + 1  # final objective definition
    new_rows = 1  # reserve that definition against both row ceilings
    original_count = len(affine)
    yi, wi, active, seen = {}, {}, [], {}
    children = [[] for _ in range(n)]
    for c, ps in enumerate(factor.parents):
        for p in ps:
            children[p].append(c)

    def variable(lo, hi):
        budget.charge()
        column = n + len(lower)
        lower.append(-up(-lo))
        upper.append(up(hi))
        return column

    for k in factor.order:
        if factor.height[k] and factor.units[k] is None:
            yi[k] = variable(Q(0), factor.height[k])
            wi[k] = variable(Q(0), factor.diagonal[k] * factor.height[k] ** 2)
            active.append(k)
            seen[k] = set()
    mandatory = len(active) * 3 + 2
    if mandatory > MAX_NEW_ROWS or mandatory + original_count > MAX_ROWS:
        raise Refuse("mandatory deep rows exceed ceiling")
    for i in range(n):
        budget.charge()
        h.addVar(0, 1 if selected[i] else 0)
    for lo, hi in zip(lower, upper):
        budget.charge()
        h.addVar(lo, hi)
    for key, value in objective.items():
        budget.charge()
        if key:
            h.changeColCost(key[0], float(value))

    def add(row, rhs, sense, original=False):
        nonlocal nonzeros, new_rows
        budget.charge(len(row) + 1)
        if (
            new_rows + int(not original) > MAX_NEW_ROWS
            or len(rows) + 2 > MAX_ROWS
            or nonzeros + len(row) > MAX_NONZEROS
        ):
            raise Refuse("deep row/nonzero ceiling")
        rr, cc = [], []
        for i, value in row.items():
            val = float(value)
            if not math.isfinite(val) or Q(val) != value:
                raise Refuse("deep LP row export")
            rr.append(i)
            cc.append(val)
        low = -highspy.kHighsInf if sense == "<=" else -up(-rhs)
        high = highspy.kHighsInf if sense == ">=" else up(rhs)
        if (
            h.addRow(low, high, len(rr), np.array(rr, dtype=np.int32), np.array(cc))
            != highspy.HighsStatus.kOk
        ):
            raise Refuse("deep LP row")
        rows.append((row, rhs, sense))
        new_rows += int(not original)
        nonzeros += len(row)

    for row, rhs, sense in affine:
        add(row, rhs, sense, True)
    for k in active:
        row = {yi[k]: Q(2)}
        if selected[k]:
            row[k] = Q(-2)
        for child in children[k]:
            col = yi.get(child, factor.units[child])
            if col is not None:
                row[col] = row.get(col, Q(0)) - 1
        add(row, Q(0), "==")
    row = {wi[k]: Q(1) for k in active}
    for k, i in enumerate(factor.units):
        if i is not None:
            row[i] = row.get(i, Q(0)) + factor.diagonal[k]
    add(row, side, "<=")

    def chord(k, j):
        if j in seen[k]:
            return
        d = factor.denominators[k]
        a = factor.diagonal[k]
        add({yi[k]: a * Q(2 * j + 1, d), wi[k]: Q(-1)}, a * Q(j * (j + 1), d * d), "<=")
        seen[k].add(j)

    for k in active:
        end = int(factor.height[k] * factor.denominators[k])
        chord(k, 0)
        chord(k, end - 1)
    iterations = 0
    for round_ in range(31):
        remaining = budget.deadline - time.perf_counter()
        if remaining <= 0 or iterations >= 50_000:
            break
        h.setOptionValue("time_limit", remaining)
        h.setOptionValue("simplex_iteration_limit", 50_000 - iterations)
        h.run()
        iterations += h.getInfo().simplex_iteration_count
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            break
        x = h.getSolution().col_value
        proposals = []
        for k in active:
            budget.charge()
            d = factor.denominators[k]
            end = int(factor.height[k] * d)
            j = max(0, min(end - 1, math.floor(d * x[yi[k]])))
            a = float(factor.diagonal[k])
            violation = a * ((2 * j + 1) * x[yi[k]] / d - j * (j + 1) / (d * d)) - x[wi[k]]
            if j not in seen[k] and violation > 1e-8:
                proposals.append((violation, k, j))
        history.append((round_, len(rows) + 1, h.getObjectiveValue(), iterations))
        if not proposals:
            break
        stopped = False
        for _, k, j in sorted(proposals, reverse=True):
            if new_rows >= MAX_NEW_ROWS or len(rows) + 1 >= MAX_ROWS or nonzeros + 2 > MAX_NONZEROS:
                stopped = True
                break
            chord(k, j)
        if stopped:
            break
    return rows, lower, upper, history, Pricing(factor, selected, yi, wi, seen)


def _marker(applicable, acted, elapsed):
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
        print(
            f"[feature] name=pedigree-deep applicable={int(applicable)} acted={int(acted)} "
            f"seconds={elapsed:.9f}",
            file=sys.stderr,
        )


def prepare(signature, args, kwargs):
    """Returning pre-step; startup-off stays unavailable, refusal is nonmutating."""
    from discopt.solvers._publication import recentred

    if os.environ.get("DISCOPT_PEDIGREE_GRID", "0") == "1":
        from .pedigree_grid import marker

        # Every solve passes here; the certificate runs only inside publish().
        marker(False, False, 0.0)
    # Both pedigree routes share this entry step.
    if recentred(args[0] if args else kwargs.get("model")):
        return None, args, kwargs
    if _pedigree_features.LEGACY and os.environ.get("DISCOPT_PEDIGREE_LIFTING", "1") == "1":
        result, next_args, next_kwargs = legacy.prepare(signature, args, kwargs)
        if result is not None or next_args is not args or next_kwargs is not kwargs:
            if _pedigree_features.DEEP and os.environ.get("DISCOPT_PEDIGREE_DEEP", "1") == "1":
                _marker(False, False, 0.0)
            return result, next_args, next_kwargs
    if not _pedigree_features.DEEP or os.environ.get("DISCOPT_PEDIGREE_DEEP", "1") != "1":
        return None, args, kwargs
    started = time.perf_counter()
    bound = signature.bind(*args, **kwargs)
    explicit = dict(bound.arguments)
    bound.apply_defaults()
    options = bound.arguments
    model = options["model"]
    limit = float(options.get("time_limit", 3600))
    deadline = started + limit
    incompatible = (
        "solver",
        "warm_start",
        "initial_point",
        "lazy_constraints",
        "incumbent_callback",
        "node_callback",
        "cut_callback",
        "highs_options",
        "decomposition",
    )
    applicable = acted = False
    if any(options.get(k) is not None for k in incompatible):
        _marker(False, False, time.perf_counter() - started)
        return None, args, kwargs
    try:
        p = plan(model, deadline)
        resolved = legacy.resolved_options(options, explicit, limit)
        applicable = True
        p.deep_budget.deadline = deadline
        if os.environ.get("DISCOPT_PEDIGREE_DEEP_BEST_CHECKED", "1") == "1":
            p.deep_carry = BestChecked()
        mip_rounds = 0
        while True:
            p.deep_rounds_left -= 1
            mip_rounds += 1
            try:
                try:
                    result = legacy.attempt(model, p, resolved, deadline)
                    acted = result is not None
                    break
                except PointRefusal as failed:
                    if p.deep_rounds_left <= 0 or not price_point(p, failed.point, deadline):
                        raise
            except (PointRefusal, Unfinished):
                # An unpriceable point, the round quota, the budget, the
                # deadline, a round without incumbent or a final point that
                # fails an affine original row: the carried pair.
                carry = getattr(p, "deep_carry", None)
                result = None if carry is None else carry.publish(model, p, resolved, deadline)
                if result is None:
                    raise
                acted = True
                break
        if "pedigree-grid/q" not in result.solver_stats:  # keep the grid certificate's route
            result.algorithm_route = "pedigree-lifting: checked deep lattice MILP"
        result.solver_stats.update(
            {
                "pedigree-deep/Gamma_q": up(p.deep_gamma),
                "pedigree-deep/epsilon_minus": up(p.deep_epsilon),
                "pedigree-deep/mip_rounds": mip_rounds,
                "pedigree-deep/new_rows": len(p.rows) + 1 - p.deep_copied_rows,
            }
        )
    except Refuse as exc:
        result = None
        if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1" or str(exc).startswith(
            "contract failure"
        ):
            # A contract failure is reported whether or not markers are on.
            print(f"[pedigree-deep] refused: {exc}", file=sys.stderr)
    elapsed = time.perf_counter() - started
    _marker(applicable, acted, elapsed)
    if result is not None:
        result.wall_time = elapsed
        return result, args, kwargs
    if not applicable:
        return None, args, kwargs
    args, kwargs = legacy.resolved_arguments(signature, args, kwargs, resolved)
    remaining = max(0.0, limit - elapsed)
    if len(args) > 1:
        args = (args[0], remaining, *args[2:])
    else:
        kwargs = {**kwargs, "time_limit": remaining}
    return None, args, kwargs


def price_point(p, point, deadline):
    """Add missing tight integer cells; every repeated MILP is cold and fresh.

    This refines the same relaxed side, without a second primal model or an
    imported incumbent/cutoff. A full-envelope point that fails still falls back.
    """
    p.deep_budget.deadline = deadline
    p.deep_budget.charge(p.n + sum(len(ps) for ps in p.deep_pricing.factor.parents))
    pricing = p.deep_pricing
    f = pricing.factor
    n = p.n
    y = [Q(int(point[i])) if pricing.selected[i] else Q(0) for i in range(n)]
    for c in reversed(f.order):
        for parent in f.parents[c]:
            y[parent] += y[c] / 2
    proposals = []
    for k in pricing.y:
        p.deep_budget.charge(1 + len(pricing.retained[k]))
        d = f.denominators[k]
        z = y[k] * d
        if z.denominator != 1:
            raise Refuse("integer pricing lattice")
        end = int(f.height[k] * d)
        j = max(0, min(end - 1, int(z)))
        square = f.diagonal[k] * y[k] ** 2
        envelope = max(
            [Q(0)]
            + [
                f.diagonal[k] * (Q(2 * a + 1, d) * y[k] - Q(a * (a + 1), d * d))
                for a in pricing.retained[k]
            ]
        )
        if envelope < square and j not in pricing.retained[k]:
            proposals.append((square - envelope, k, j))
    p.deep_budget.charge(len(p.rows))
    nonzeros = sum(len(row) for row, _, _ in p.rows) + sum(bool(key) for key in p.objective) + 1
    added = 0
    for _, k, j in sorted(proposals, reverse=True):
        if (
            len(p.rows) + 1 - p.deep_copied_rows >= MAX_NEW_ROWS
            or len(p.rows) + 1 >= MAX_ROWS
            or nonzeros + 2 > MAX_NONZEROS
            or time.perf_counter() >= deadline
        ):
            break
        d = f.denominators[k]
        a = f.diagonal[k]
        p.rows.append(
            (
                {pricing.y[k]: a * Q(2 * j + 1, d), pricing.w[k]: Q(-1)},
                a * Q(j * (j + 1), d * d),
                "<=",
            )
        )
        pricing.retained[k].add(j)
        added += 1
        nonzeros += 2
    return added > 0


def install_checked_gap_stop(h, p, options, g):
    """Only stop; never repair, import or reject a backend incumbent.

    The returned point is checked again by the ordinary final adapter. A cached
    valid point is useful only while it is still the backend's best objective.
    With p.deep_carry (DISCOPT_PEDIGREE_DEEP_BEST_CHECKED=1) the stop instead
    tests the paid gap of the carried checked point against the bound of
    backend_bound on the backend's current incumbent, so it stops only where
    the round would publish a finished result.
    """
    from discopt.solvers._gap import reported_gap

    carry = getattr(p, "deep_carry", None)
    terms = []  # _paid_terms(p), computed once on first use
    cached = []
    flip = -1 if p.maximize else 1
    box_lower = flip * p.objective.get((), Q(0)) + sum(
        min(Q(0), flip * v) for key, v in p.objective.items() if key
    )
    absolute = options.get("abs_gap_tolerance")
    absolute = 1e-6 if absolute is None else absolute
    relative = options.get("gap_tolerance", 1e-4)

    def stop(event):
        if not cached or (carry is not None and carry.point is None):
            return
        z, error, reported = cached[0]
        best = float(event.data_out.mip_primal_bound)
        dual = float(event.data_out.mip_dual_bound)
        if (
            not math.isfinite(best)
            or not math.isfinite(dual)
            or abs(best - reported) > 8 * math.ulp(max(1.0, abs(best)))
        ):
            return
        if dual > best + 1e-6 * max(1.0, abs(best)):
            return
        if carry is not None:
            try:
                if not terms:
                    terms.append(legacy._paid_terms(p))
                lower = legacy.backend_bound(p, z, error, dual, g, terms[0])[0]
            except Refuse:
                return
            if carry.lower is not None:
                lower = max(lower, carry.lower[0])
            z_c = carry.point[0]
            if lower <= z_c and legacy.paid_gap_closed(z_c, lower, options):
                event.interrupt()
            return
        # A stopping rule only: the published bound pays its allowance and the
        # final status uses the host's gap test on that pair, so stopping on
        # the unpaid gap can end a solve as feasible but never misreports it.
        lower = min(Q(dual), z - error - Q(g))
        if z - lower <= exact(absolute) or reported_gap(float(z), -up(-lower)) <= relative:
            event.interrupt()

    def improving(event):
        cached.clear()
        try:
            reported = float(event.data_out.mip_primal_bound)
            dual = float(event.data_out.mip_dual_bound)
            # Cache a checked point even before the backend has its first dual.
            # The interrupt test itself still requires the current backend bound.
            check_bound = min(float(box_lower), dual) if math.isfinite(dual) else float(box_lower)
            raw = np.asarray(event.data_out.mip_solution)
            if carry is None:
                _, z, _, error, _ = legacy.final_check(p, raw, reported, check_bound, g)
            else:
                # The latest incumbent bounds the pruning threshold whether or
                # not it passes; only a passing one joins the carried pair.
                r = legacy.backend_incumbent(p, raw, reported, check_bound)
                z, error = legacy.incumbent_objective(p, r, reported)
        except (Refuse, ValueError, IndexError, OverflowError):
            return
        cached.append((z, error, reported))
        if carry is not None:
            try:
                legacy.exact_check(p, r)
            except Refuse:
                pass
            else:
                carry.offer(z, r)
        stop(event)

    h.cbMipImprovingSolution.subscribe(improving)
    h.cbMipInterrupt.subscribe(stop)
