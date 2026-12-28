"""Certified partial reductions of scalar binary quadratic models.

Endpoint rows give identities on every feasible point. Strict spin reductions
instead retain every optimum of a row-free binary cube. The latter are model
transformations, never globally valid cuts. Both routes use an exact quotient
objective on a private model with the original coordinates and all source rows.
No result is published until the original point and objective have been checked.

Endpoint identities come from exact tests on stored binary64 values, while the
solver accepts points within a tolerance. Every binary point an identity removes
misses its row by at least the smallest other coefficient. If that is not more
than a margin covering the solver's tolerances, the whole attempt refuses.

The transformed model has the original's optimal value: the endpoint identities hold
at every feasible point, strict reductions keep every optimum, and the quotient
objective equals the original one wherever the relations hold. Its valid dual bound
is therefore a bound for the original.

A transformed result is published as it is only when its point passes the original
model's own verifier and its objective equals the exact value. An objective within
binary64 rounding of it refuses: the result is published with the original's
objective, and certified again at the caller's tolerances. A result that shows the
transformed solve misbehaved (an objective beyond rounding, a row missed beyond the
margin, a broken relation) is rejected and loses its bound. Unless the restated
result certifies, the ordinary solve runs on the remaining budget and the two are
merged.
"""

from __future__ import annotations

import contextvars
import heapq
import logging
import math
import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from discopt import _boolean_levels_entry
from discopt._feature_markers import feature_marker
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Model,
    Objective,
    ObjectiveSense,
    SolveResult,
    SumExpression,
    UnaryOp,
    Variable,
    VarType,
)

#: Set during an attempt. ``solve_model`` tries aliases only in the outermost solve on
#: a thread; this also covers a nested solve moved to a deep-recursion worker thread,
#: which copies the context but starts its own solve depth.
_ACTIVE = contextvars.ContextVar("discopt_binary_aliases_active", default=False)
_PREFIX = "binary_aliases/"
logger = logging.getLogger(__name__)
#: Statuses a transformed result with a point is published under as it is. Any
#: other leaves the original to the fallback, with the point and bound kept.
_PUBLISHED_STATUSES = ("optimal", "feasible", "time_limit", "node_limit")
Poly = dict[tuple[int, ...], Fraction]
Relation = tuple[int, int | None, int]

#: The solver accepts a row violated by at most the larger of an absolute 1e-4
#: (``_check_constraint_feasibility``) and 1e-6 of the row's scale at the snapped
#: integer point (``verify_point``); the margin bounds it by their sum.
_ABSOLUTE_TOLERANCE = Fraction(1, 10_000)
_RELATIVE_TOLERANCE = Fraction(1, 1_000_000)
#: Distance from an integer at which the solver counts a coordinate as integral:
#: the exact value of the binary64 ``1e-5`` the verifier and the tree compare with,
#: which lies above 1/100000.
_INTEGRALITY_TOLERANCE = Fraction(1e-5)
#: Doubling covers floating-point rounding in the solver's own evaluation.
_MARGIN_FACTOR = 2


class _Refusal(Exception):
    """An expected, atomic failure to establish this transformation's contract."""


class _Budget:
    def __init__(self, started: float, time_limit: float):
        # A bounded 5% preparation allocation includes validation and the cold
        # private clone, not just the sparse proof kernel. The 3s ceiling covers
        # the measured 35k-term source/copy work within the fixed work caps.
        self.deadline = started + min(3.0, 0.05 * time_limit)
        self.operations = 0
        self.frames = 0

    def tick(self, count: int = 1):
        self.operations += count
        if self.operations > 2_000_000 or time.perf_counter() >= self.deadline:
            raise _Refusal("preparation budget")

    def number(self, value: Fraction | int) -> Fraction | int:
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 512:
            raise _Refusal("coefficient size")
        return value


def _scalar(value) -> Fraction:
    a = np.asarray(value)
    if a.size != 1:
        raise _Refusal("nonscalar value")
    f = float(a.reshape(-1)[0])
    if not math.isfinite(f):
        raise _Refusal("nonfinite value")
    return Fraction(f)


def _add(poly: Poly, key: tuple[int, ...], value: Fraction, budget: _Budget):
    budget.tick()
    value = budget.number(poly.get(key, Fraction(0)) + value)
    if value:
        poly[key] = value
    else:
        poly.pop(key, None)
    if len(poly) > 80_000:
        raise _Refusal("term budget")


def _validate_sources(roots, owned: dict[int, int], budget: _Budget):
    # Validate every source child BEFORE algebraic zero cancellation or binary
    # idempotence. In particular 0*log(x), foreign leaves and cycles cannot hide.
    states: dict[int, int] = {}
    for root in roots:
        stack = [(root, False)]
        while stack:
            node, leaving = stack.pop()
            ident = id(node)
            if leaving:
                states[ident] = 2
                continue
            budget.tick()
            budget.frames += 1
            if budget.frames > 300_000:
                raise _Refusal("source frame budget")
            state = states.get(ident, 0)
            if state == 1:
                raise _Refusal("cyclic source")
            if state == 2:
                continue
            states[ident] = 1
            if type(node) is Constant:
                budget.number(_scalar(node.value))
                children = ()
            elif type(node) is Variable:
                if ident not in owned:
                    raise _Refusal("foreign variable")
                children = ()
            elif type(node) is BinaryOp and node.op in ("+", "-", "*", "/", "**"):
                children = (node.left, node.right)
                if node.op == "/":
                    if type(node.right) is not Constant or not _scalar(node.right.value):
                        raise _Refusal("nonconstant or zero divisor")
                elif node.op == "**":
                    if type(node.right) is not Constant or _scalar(node.right.value) not in (
                        0,
                        1,
                        2,
                    ):
                        raise _Refusal("unsupported power")
            elif type(node) is UnaryOp and node.op == "neg":
                children = (node.operand,)
            elif type(node) is SumExpression and node.axis is None:
                children = (node.operand,)
            else:
                raise _Refusal("unsupported source atom")
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(children))


def _polynomial(
    root, owned: dict[int, int], budget: _Budget, raw: list | None = None, size: list | None = None
) -> Poly:
    """Expand the source into an idempotent polynomial.

    ``raw`` gets the source's scale before ``x*x == x`` and cancellation: the sum
    over expanded products of ``|coefficient| * max(1, degree)``. At any point of
    the [0, 1] cube it bounds the terms' total magnitude and ``|J x|``. ``size``
    gets the number of nodes the expansion visits, which is at least the number of
    summed products and the operations along any path of the source, the sum of
    the products' ``|coefficient|``, and the same sum weighted by degree (so a
    constant counts zero), both in binary64, and, exactly, the degree-weighted sum
    over the products with a repeated factor, which ``x*x == x`` changes off the
    binary points. With ``size``, the expansion refuses
    unless the sum over products of their constants of magnitude above 1 stays
    below 2**500: on the cube that bounds the magnitude of every intermediate
    value of the stored expression, however its products are ordered, so native
    evaluation neither overflows nor amplifies an underflow beyond 2**500.
    """
    # Distribute using an explicit work stack, rather than copying a growing
    # polynomial for every prefix of the long sums reconstructed from .nl.
    out: Poly = {}
    scale = Fraction(0)
    visits, magnitude, weighted, large = 0, 0.0, 0.0, 0.0
    repeated = Fraction(0)
    pending = [(Fraction(1), (), (root,), 0, 1.0)]
    while pending:
        coefficient, indices, factors, degree, big = pending.pop()
        while factors:
            budget.tick()
            visits += 1
            node, factors = factors[-1], factors[:-1]
            if type(node) is Constant:
                value = _scalar(node.value)
                coefficient = budget.number(coefficient * value)
                big *= max(1.0, abs(float(value)))
            elif type(node) is Variable:
                degree += 1
                indices = tuple(sorted(set((*indices, owned[id(node)]))))
                if len(indices) > 2:
                    raise _Refusal("nonquadratic source")
            elif type(node) is UnaryOp:
                coefficient = -coefficient
                factors += (node.operand,)
            elif type(node) is SumExpression:
                factors += (node.operand,)
            elif node.op in ("+", "-"):
                pending.append(
                    (
                        coefficient if node.op == "+" else -coefficient,
                        indices,
                        factors + (node.right,),
                        degree,
                        big,
                    )
                )
                factors += (node.left,)
            elif node.op == "*":
                factors += (node.left, node.right)
            elif node.op == "/":
                value = _scalar(node.right.value)
                coefficient = budget.number(coefficient / value)
                big *= max(1.0, 1.0 / abs(float(value))) if value else math.inf
                factors += (node.left,)
            else:  # validated integer power, including the already-validated x**0
                factors += (node.left,) * int(_scalar(node.right.value))
        # Every movement bound here, including the objective's, assumes degree <= 64.
        if degree > 64:
            raise _Refusal("source degree")
        _add(out, indices, coefficient, budget)
        if size is not None:
            magnitude += abs(float(coefficient))
            weighted += abs(float(coefficient)) * degree
            large += big
            if not large <= 2.0**500:
                raise _Refusal("source evaluation range")
            if degree > len(indices):
                repeated = budget.number(repeated + abs(coefficient) * degree)
        if raw is not None:
            scale = budget.number(scale + abs(coefficient) * max(1, degree))
    if raw is not None:
        raw.append(scale)
    if size is not None:
        size.append((visits, magnitude, weighted, repeated))
    return out


class _Aliases:
    """Parity union-find: xi = xroot xor parity, with exact root fixings."""

    def __init__(self, n: int, fixed: dict[int, int]):
        self.parent = list(range(n))
        self.parity = [0] * n
        self.fixed = dict(fixed)

    def find(self, i: int) -> tuple[int, int]:
        path, parity, node = [], 0, i
        while self.parent[node] != node:
            path.append((node, parity))
            parity ^= self.parity[node]
            node = self.parent[node]
        for child, prefix in path:
            self.parent[child], self.parity[child] = node, parity ^ prefix
        return node, parity

    def add(self, relation: Relation) -> bool:
        i, j, bit = relation
        ri, pi = self.find(i)
        if j is None:
            value = bit ^ pi
            if ri in self.fixed and self.fixed[ri] != value:
                raise _Refusal("inconsistent certified relations")
            changed = ri not in self.fixed
            self.fixed[ri] = value
            return changed
        rj, pj = self.find(j)
        parity = bit ^ pi ^ pj
        if ri == rj:
            if parity:
                raise _Refusal("inconsistent certified relations")
            return False
        if ri > rj:
            ri, rj = rj, ri
        # x_rj = x_ri xor parity (symmetric for a Boolean identity).
        if rj in self.fixed:
            value = self.fixed.pop(rj) ^ parity
            if ri in self.fixed and self.fixed[ri] != value:
                raise _Refusal("inconsistent certified relations")
            self.fixed[ri] = value
        self.parent[rj], self.parity[rj] = ri, parity
        return True

    def expression(self, i: int) -> Poly:
        root, parity = self.find(i)
        if root in self.fixed:
            value = self.fixed[root] ^ parity
            return {(): Fraction(value)} if value else {}
        return {(): Fraction(1), (root,): Fraction(-1)} if parity else {(root,): Fraction(1)}


def _quotient(poly: Poly, aliases: _Aliases, budget: _Budget) -> Poly:
    # Resolve the coordinate maps once. Each degree-two monomial then creates
    # at most four terms; do not allocate intermediate dictionaries per factor.
    maps = []
    for i in range(len(aliases.parent)):
        root, parity = aliases.find(i)
        if root in aliases.fixed:
            maps.append((None, 0, aliases.fixed[root] ^ parity))
        else:
            maps.append((root, -1 if parity else 1, parity))
    out: Poly = {}
    for monomial, value in poly.items():
        if not monomial:
            _add(out, (), value, budget)
            continue
        i, a, b = maps[monomial[0]]
        if len(monomial) == 1:
            if a:
                _add(out, (i,), value if a == 1 else -value, budget)
            if b:
                _add(out, (), value, budget)
            continue
        j, c, d = maps[monomial[1]]
        if a and c:
            key = (i,) if i == j else (min(i, j), max(i, j))
            _add(out, key, value if a == c else -value, budget)
        if a and d:
            _add(out, (i,), value if a == 1 else -value, budget)
        if b and c:
            _add(out, (j,), value if c == 1 else -value, budget)
        if b and d:
            _add(out, (), value, budget)
    return out


def _margin(scale: Fraction, budget: _Budget) -> Fraction:
    """A row violation above this at a binary point cannot come from the solver's tolerances.

    ``scale`` is the source row's scale from :func:`_polynomial`, measured before
    idempotence and cancellation, which can hide large terms the solver evaluates.
    It bounds the row's terms and ``|J x|`` on the cube. A coordinate within the
    integrality tolerance ``eps`` moves a product of degree ``d <= 64`` by at most
    ``2*d*eps`` times its coefficient, so the movement is at most ``2*eps*scale``.
    """
    tolerance = _ABSOLUTE_TOLERANCE + _RELATIVE_TOLERANCE * (1 + scale)
    return budget.number(_MARGIN_FACTOR * (tolerance + 2 * _INTEGRALITY_TOLERANCE * scale))


def _lattice_step(poly: Poly) -> Fraction:
    """The least nonzero |value| of ``poly`` at a binary point can be no smaller."""
    terms = [value for value in poly.values() if value]
    if not terms:
        return Fraction(0)
    denominator = math.lcm(*(value.denominator for value in terms))
    return Fraction(
        math.gcd(*(int(value * denominator) for value in terms)), denominator
    )


def _rows_exact_at_bits(rows, margins) -> bool:
    """Whether every binary point within its margin of a row satisfies it exactly.

    A rounded accepted point misses each row by at most its margin. When the
    row's values at binary points are multiples of a step above that margin,
    the miss is zero, so the point lies in the private model's exact feasible
    set, which the private search bounds.
    """
    return all(_lattice_step(poly) > margin for (poly, _), margin in zip(rows, margins))


def _native_rounding(size: tuple) -> Fraction:
    """The error of native evaluation of the source objective at a binary point.

    Each of at most ``operations`` operations errs by at most ``2**-52`` times the
    sum of the products' ``|coefficient|``. Each operation's underflow, at most
    ``2**-1022`` even flushed to zero, grows by at most ``2**500`` (see
    :func:`_polynomial`).
    """
    operations, magnitude = size[0], size[1]
    return Fraction(operations) * (Fraction(magnitude) / 2**52 + Fraction(1, 2**522))


def _dominance_shift(size: tuple) -> Fraction:
    """How far below a binary point the solver may price an accepted point near it.

    ``size`` is the objective's from :func:`_polynomial`. Its degree-weighted sum
    is taken before ``x*x == x`` and cancellation; a coordinate within the
    integrality tolerance moves a product of degree ``d <= 64`` by at most
    ``d * eps * (1 + eps)**(d - 1) <= 2 * d * eps`` times its coefficient, so the
    objective by at most ``2 * eps`` times that sum. Constants do not move.
    Native evaluation errs by at most ``operations * 2**-52 * magnitude`` at a
    binary point, and the near point's products exceed
    it by a factor below 1.001. Doubling the sum covers that error at both
    points, priced with the source objective, and the binary64 rounding of the
    two sums. How the private model prices the kept point belongs to the
    transfer of its results, not to this reduction.
    """
    return 2 * (2 * _INTEGRALITY_TOLERANCE * Fraction(size[2]) + _native_rounding(size))


def _transfer_allowance(
    size: tuple, objective: Poly, aliases: _Aliases, budget: _Budget
) -> Fraction:
    """How far the original may price a covered point below its rounding.

    The private bound ``B`` covers the quotient ``Q`` at the binary points ``r``
    that keep every relation (and, for endpoint rows, pass the row-lattice gate),
    where ``Q(r) = P(r) = F(r)``: ``P`` is the idempotent ``objective`` and ``F``
    the source. A covered point ``y`` is a point the original accepts whose
    rounding ``r`` is such a point; it lies within ``eps``, the integrality
    tolerance, of ``r`` in every coordinate. The original prices ``y`` by ``F``,
    so the transfer pays how far ``F(y)`` may lie below ``F(r)`` (above, for a
    maximization; the bound below is symmetric).

    ``F(y) - F(r) = [P(y) - P(r)] + [(F - P)(y)]``. ``P`` is multilinear of degree
    at most two, so with ``t = y - r``, exactly,
    ``P(y) - P(r) = sum_a t_a dP/dx_a(r) + sum_ab P_ab t_a t_b``. Each
    ``dP/dx_a(r)`` is affine in the free roots once the relations and fixings are
    substituted, so its largest magnitude over the binary points that keep them
    is exact. ``F - P`` vanishes at ``r`` and is nonzero only on products with a
    repeated factor; each moves by at most ``2 * d * eps`` times its coefficient
    in both forms (:func:`_dominance_shift`). Native evaluation of the source at
    ``y`` errs by at most twice its error at a binary point, which covers the
    factor below 1.001 by which the products of a near point exceed it. The payer
    adds the private objective's rounding band.

    An accepted point ``y`` whose rounding breaks a strict relation made with
    the per-test margin of :func:`_strict_relations` is covered in two steps.
    First, exactly: let ``y*`` be a point with ``y``'s magnitudes and a sign
    vector minimizing ``P`` at those magnitudes. It keeps every relation, so
    ``P(y) >= P(y*)``, and ``y*`` lies within ``eps`` of a binary point ``r*``
    that keeps the relations, so the same expansion bounds ``P(r*) - P(y*)``.
    Second, the native evaluation error at ``y`` itself, which the rounding
    term pays as for any covered point. That margin is used only when
    ``F = P`` on the box. With the global margin, such a point prices above a
    kept binary point.

    The allowance never exceeds :func:`_dominance_shift`, which bounds how far
    any accepted point prices below its rounding, and is that value when the
    common denominator exceeds the size limit.
    """
    shift = _dominance_shift(size)
    # Scale to integers.
    scale = 1
    for value in objective.values():
        budget.tick()
        scale = math.lcm(scale, value.denominator)
        if scale.bit_length() > 512:
            return shift
    maps = []
    for i in range(len(aliases.parent)):
        root, parity = aliases.find(i)
        if root in aliases.fixed:
            maps.append((None, 0, aliases.fixed[root] ^ parity))
        else:
            maps.append((root, -1 if parity else 1, parity))
    constant: dict[int, int] = {}
    weights: dict[int, dict[int, int]] = {}
    pairs = 0

    def slope(i: int, value: int, j: int | None) -> None:
        # Adds value * x_j (value when j is None) at the rounded point to dP/dx_i.
        budget.tick()
        if j is None:
            constant[i] = constant.get(i, 0) + value
            return
        root, sign, offset = maps[j]
        if offset:
            constant[i] = constant.get(i, 0) + value
        if sign:
            row = weights.setdefault(i, {})
            row[root] = row.get(root, 0) + sign * value

    for key, value in objective.items():
        if not key:
            continue
        value = value.numerator * (scale // value.denominator)
        if len(key) == 1:
            slope(key[0], value, None)
        else:
            i, j = key
            slope(i, value, j)
            slope(j, value, i)
            pairs = budget.number(pairs + abs(value))
    total = 0
    for i in set(constant) | set(weights):
        budget.tick()
        base = constant.get(i, 0)
        row = weights.get(i, {}).values()
        high = base + sum(w for w in row if w > 0)
        low = base + sum(w for w in row if w < 0)
        total = budget.number(total + max(high, -low))
    eps = _INTEGRALITY_TOLERANCE
    return min(
        shift,
        eps * Fraction(total, scale)
        + eps * eps * Fraction(pairs, scale)
        + 4 * eps * size[3]
        + 2 * _native_rounding(size),
    )


def _objective_bands(size: tuple, objective: Poly, quotient: Poly) -> tuple:
    """Two bands for a binary64 objective value at a binary point, exact as Fractions.

    Rounding: evaluating an expression of at most ``n`` operations along any path,
    with inputs of exact 0s and 1s, errs by at most ``n * 2**-52`` times its value
    with every constant made positive, which at a binary point is at most the sum
    of the expanded products' ``|coefficient|``. ``n`` is what the expansion of the
    source visits, or three operations per quotient term for the transformed solve.

    Tolerance: the row margin for the objective's scale, beyond which no tolerance
    of the solver explains a reported value.
    """
    operations = max(size[0], 3 * len(quotient) + 1)
    magnitude = max(size[1], math.fsum(abs(float(value)) for value in quotient.values()))
    rounding = Fraction(operations * 2.0**-52 * magnitude)
    scale = math.fsum(abs(float(value)) * max(1, len(key)) for key, value in objective.items())
    tolerance = float(_ABSOLUTE_TOLERANCE) + float(_RELATIVE_TOLERANCE) * (1 + scale)
    margin = Fraction(_MARGIN_FACTOR * (tolerance + 2 * float(_INTEGRALITY_TOLERANCE) * scale))
    return rounding, max(margin, rounding)


def _endpoint_relations(rows, scales, fixed, budget) -> list[Relation]:
    relations: list[Relation] = []
    for (source, sense), scale in zip(rows, scales, strict=True):
        if sense != "==" or any(len(key) > 1 for key in source):
            continue
        constant = source.get((), Fraction(0))
        coefficients = {}
        for key, value in source.items():
            budget.tick()
            if key:
                i = key[0]
                if i in fixed:
                    constant = budget.number(constant + value * fixed[i])
                else:
                    coefficients[i] = value
        if len(coefficients) < 2:
            continue
        total_abs = total_lo = total_hi = Fraction(0)
        for value in coefficients.values():
            budget.tick(3)
            total_abs = budget.number(total_abs + abs(value))
            total_lo = budget.number(total_lo + min(0, value))
            total_hi = budget.number(total_hi + max(0, value))
        for selector, a in sorted(coefficients.items()):
            budget.tick(4)
            if budget.number(2 * abs(a)) != total_abs:
                continue
            lo = budget.number(total_lo - min(0, a))
            hi = budget.number(total_hi - max(0, a))
            b = -constant
            opposite = budget.number(b - a)
            if lo == hi or {b, opposite} != {lo, hi}:
                continue
            # A binary point off these identities moves the other terms away from
            # their endpoint, so it misses the row by at least the smallest of them.
            smallest = min(abs(value) for i, value in coefficients.items() if i != selector)
            if smallest <= _margin(scale, budget):
                raise _Refusal("row inside the solver tolerance")
            # At xs=0, all other terms must attain the endpoint b. Their
            # signs then determine xi(0); at xs=1 every participating bit flips.
            for i, value in sorted(coefficients.items()):
                budget.tick()
                if i != selector:
                    at_zero = int((b == hi) == (value > 0))
                    relations.append((i, selector, at_zero))
            break
    return relations


def _strict_relations(
    poly: dict[tuple[int, ...], Fraction],
    n: int,
    fixed: dict[int, int],
    budget,
    shift: Fraction = Fraction(0),
    eps: Fraction | None = None,
) -> list[tuple[int, int | None, int]]:
    """Return chronological original-coordinate identities for cube minimizers.

    ``poly`` is an already idempotent, minimization-oriented quadratic with
    declared fixed bits already substituted.  Admission must establish a full
    binary cube with no side constraints.  The caller must compose relation
    chains: a target coordinate may itself be eliminated later.

    With z_i = 2*x_i - 1, 4*F = constant + sum(H_i*z_i)
    + sum(q_ij*z_i*z_j), where H_i = 2*a_i + sum_j(q_ij).
    Strict field or bond dominance gives a strictly improving single-spin
    flip at every violating point.  Each reduction therefore retains every
    minimizer.  Sparse substitutions preserve that claim inductively.

    The solver also accepts points within the integrality tolerance of a
    binary point, so each test must hold with a margin. Two margins are used.

    With ``eps``, each test gets the same per-test widening as SCIP, with
    delta also on fields. A coordinate within ``eps`` of a bit has the spin
    z_i = s_i*m_i, with a sign s_i and a magnitude m_i in [1 - 2*eps, 1 + 2*eps].
    For fixed magnitudes, 4*F is exactly the spin model with fields H_i*m_i and
    couplings q_ij*m_i*m_j, and after the substitutions each reduced field or
    coupling is a signed sum of such terms. It lies within
    delta = (1 + 2*eps)**2 - 1 times its weight of its nominal value, where the
    weight sums the magnitudes of the original H and q folded into it. A test
    therefore passes only when it holds by more than delta times the
    coordinate's field weight plus its edge weights: then the flip improves F
    for every magnitude vector, and induction over the reductions holds as for
    the nominal cube. So at any magnitudes, every sign vector that minimizes F
    keeps every relation. For an accepted point ``y``, let ``y*`` be a point
    with ``y``'s magnitudes and a sign vector minimizing F at those magnitudes;
    it keeps every relation, ``F(y) >= F(y*)`` exactly, and ``y*`` lies within
    ``eps`` of a binary point that keeps the relations, which the transfer
    pays for (:func:`_transfer_allowance`). An edge whose nominal value cancels
    keeps its weight, so it stays. The argument needs free coordinates whose
    spins all move: ``fixed`` must be empty, since a substituted declared bit
    hides contributions that move off the bit. The caller also keeps ``F``
    equal to the source off the binary points, with no product with a
    repeated factor.

    The comparison products are held to the size limit of every other number.

    Without ``eps``, a reduction is made only when the flip improves ``F`` by
    more than ``shift``. A point the solver accepts near a removed binary
    point prices at most ``shift`` below it (see :func:`_dominance_shift`), so
    it is no better than the kept point the flips reach.
    """
    widen = eps is not None
    if widen and (fixed or shift):
        raise ValueError("the per-test margin needs free coordinates and no global margin")
    # All dominance tests are homogeneous. A common positive exact scale lets
    # the hot sparse kernel use integers instead of allocating a Fraction for
    # every field/edge comparison. This is exact, including divided literals.
    scale = 1
    for term, value in poly.items():
        budget.tick()
        if term:
            scale = math.lcm(scale, value.denominator)
            budget.number(scale)
    zero = 0
    # A margin m in these integer units (``scale`` times 4F's coefficients)
    # is an improvement of F by m / (2 * scale).
    need = 2 * scale * shift
    if widen:
        # A test value v passes when v * den > num * (field weight + edge weights).
        widening = (1 + 2 * eps) ** 2 - 1
        num, den = widening.numerator, widening.denominator

    def checked(value: int) -> int:
        budget.number(value)
        return value

    field = {i: zero for i in range(n) if i not in fixed}
    adjacent: dict[int, dict[int, int]] = {i: {} for i in field}
    radius = {i: zero for i in field}

    for term, value in poly.items():
        budget.tick()
        if not term or not value:
            continue
        value = checked(value.numerator * (scale // value.denominator))
        if len(term) > 2 or any(i not in field for i in term):
            raise ValueError("strict kernel requires a fixed-substituted quadratic")
        if len(term) == 1:
            i = term[0]
            field[i] = checked(field[i] + checked(2 * value))
            continue
        i, j = term
        if i == j:
            raise ValueError("strict kernel requires an idempotent polynomial")
        # Combining here also handles callers that supplied both pair orders.
        combined = checked(adjacent[i].get(j, zero) + value)
        if combined:
            adjacent[i][j] = adjacent[j][i] = combined
        else:
            adjacent[i].pop(j, None)
            adjacent[j].pop(i, None)

    # Charge each directed incidence once; no fields are rebuilt thereafter.
    for i in field:
        for value in adjacent[i].values():
            budget.tick()
            field[i] = checked(field[i] + value)
            radius[i] = checked(radius[i] + abs(value))

    if widen:
        # The weights of the field, of each edge and of all edges at a coordinate.
        field_weight = {i: abs(value) for i, value in field.items()}
        weights = {i: {j: abs(value) for j, value in row.items()} for i, row in adjacent.items()}
        edge_weight = dict(radius)

    dirty = list(field)
    heapq.heapify(dirty)
    queued = set(field)
    relations: list[tuple[int, int | None, int]] = []

    def changed(i: int) -> None:
        if i not in queued:
            budget.tick()
            heapq.heappush(dirty, i)
            queued.add(i)

    while dirty:
        budget.tick()
        i = heapq.heappop(dirty)
        queued.remove(i)
        if i not in field:
            continue
        hi = field[i]
        if widen:
            # The scaled products are held to the same size limit as every number.
            margin = checked(num * checked(field_weight[i] + edge_weight[i]))
            passes = checked(checked(abs(hi) - radius[i]) * den) > margin
        else:
            passes = abs(hi) - radius[i] > need
        if passes:
            # z_i = -sign(H_i).  Constants need not be accumulated because
            # the caller reconstructs the original objective quotient.
            spin = -1 if hi > 0 else 1
            relations.append((i, None, (spin + 1) // 2))
            incident = adjacent.pop(i)
            del field[i]
            del radius[i]
            if widen:
                incident_weights = weights.pop(i)
                del field_weight[i]
                del edge_weight[i]
            for k in sorted(incident):
                budget.tick()
                weight = incident[k]
                del adjacent[k][i]
                radius[k] = checked(radius[k] - abs(weight))
                field[k] = checked(field[k] + spin * weight)
                if widen:
                    # The edge becomes part of k's field.
                    w = incident_weights[k]
                    del weights[k][i]
                    field_weight[k] = checked(field_weight[k] + w)
                    edge_weight[k] = checked(edge_weight[k] - w)
                changed(k)
            continue

        # Only the largest incident magnitude can satisfy strict bond
        # dominance.  Coordinate tie-breaking and the dirty heap are stable;
        # each sparse scan is charged rather than hidden behind a policy cap.
        best_j = None
        best_abs = zero
        for j, weight in adjacent[i].items():
            budget.tick()
            magnitude = abs(weight)
            if magnitude > best_abs or (magnitude == best_abs and (best_j is None or j < best_j)):
                best_j, best_abs = j, magnitude
        if best_j is None:
            continue
        remainder = checked(radius[i] - best_abs)
        if widen:
            if checked(checked(best_abs - checked(abs(hi) + remainder)) * den) <= margin:
                continue
        elif best_abs - checked(abs(hi) + remainder) <= need:
            continue

        j = best_j
        spin = -1 if adjacent[i][j] > 0 else 1
        relations.append((i, j, int(spin < 0)))
        incident = adjacent.pop(i)
        del field[i]
        del radius[i]
        field[j] = checked(field[j] + spin * hi)
        if widen:
            incident_weights = weights.pop(i)
            field_weight[j] = checked(field_weight[j] + field_weight.pop(i))
            del edge_weight[i]
        for k in sorted(incident):
            budget.tick()
            weight = incident[k]
            del adjacent[k][i]
            radius[k] = checked(radius[k] - abs(weight))
            if widen:
                w = incident_weights[k]
                del weights[k][i]
            changed(k)
            if k == j:
                # q_ij*z_i*z_j becomes the irrelevant constant spin*q_ij.
                if widen:
                    edge_weight[j] = checked(edge_weight[j] - w)
                continue
            previous = adjacent[j].get(k, zero)
            combined = checked(previous + spin * weight)
            delta = checked(abs(combined) - abs(previous))
            radius[j] = checked(radius[j] + delta)
            radius[k] = checked(radius[k] + delta)
            if combined or widen:
                adjacent[j][k] = adjacent[k][j] = combined
            else:
                adjacent[j].pop(k, None)
                adjacent[k].pop(j, None)
            if widen:
                # The edge i-k moves to j-k: k's edge weight is unchanged.
                total = checked(weights[j].get(k, zero) + w)
                weights[j][k] = weights[k][j] = total
                edge_weight[j] = checked(edge_weight[j] + w)
            changed(k)
        changed(j)

    return relations


@dataclass
class Plan:
    model: Model
    stats: dict
    kind: str
    source_objective: Poly
    quotient: Poly
    relations: list[Relation]
    rows: list[tuple[Poly, str]]
    fixed: dict[int, int]
    #: Per row, the violation above which the solver rejects a binary point.
    margins: list[Fraction]
    #: The largest rounding error of a binary64 objective value at a binary point.
    objective_rounding: Fraction
    #: The objective error above which no solver tolerance explains a reported value.
    objective_margin: Fraction
    #: How far the original may price an accepted point below its rounding, a
    #: binary point the private bound covers (:func:`_transfer_allowance`); a
    #: transferred bound pays it.
    transfer_allowance: Fraction = Fraction(0)
    #: Whether the private search's bounds cover every binary point an accepted
    #: point rounds to: always for a strict cube, and for endpoint rows only when
    #: each row's lattice step exceeds its margin (:func:`_rows_exact_at_bits`).
    transfers_bounds: bool = True


def _exact_float(value: Fraction) -> float:
    try:
        f = float(value)
    except OverflowError:
        raise _Refusal("unrepresentable quotient coefficient") from None
    if not math.isfinite(f) or Fraction(f) != value:
        raise _Refusal("unrepresentable quotient coefficient")
    return f


def _expression(poly: Poly, variables):
    terms = []
    for key, coefficient in sorted(poly.items()):
        term = Constant(_exact_float(coefficient))
        for i in key:
            term = term * variables[i]
        terms.append(term)
    if not terms:
        return Constant(0.0)
    while len(terms) > 1:
        terms = [
            terms[i] + terms[i + 1] if i + 1 < len(terms) else terms[i]
            for i in range(0, len(terms), 2)
        ]
    return terms[0]


def _prepare(
    model: Model, *, time_limit: float, started: float, admitted: list | None = None
) -> Plan | None:
    """Build the plan. Appends to ``admitted`` once the source is captured."""
    budget = _Budget(started, time_limit)
    if type(model) is not Model or not model._objective:
        raise _Refusal("unsupported model")
    if model._objective.sense not in (ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE):
        raise _Refusal("unsupported objective sense")
    # These stores have authority beyond the plain DAG. Do not silently omit
    # builder rows/objectives, parameters or disjunctive/logical restrictions.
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
            raise _Refusal("unsupported source store")
    if getattr(model._objective, "_is_placeholder", False):
        raise _Refusal("builder objective")
    variables = model._variables
    if not variables or len(variables) > 2048:
        raise _Refusal("coordinate budget")
    owned, fixed, names = {}, {}, set()
    for i, variable in enumerate(variables):
        budget.tick()
        if (
            type(variable) is not Variable
            or variable.model is not model
            or variable.size != 1
            or variable.shape not in ((), (1,))
            or variable.var_type not in (VarType.BINARY, VarType.INTEGER)
            or variable.name in names
            or variable._index != i
        ):
            raise _Refusal("unsupported coordinate")
        lo, hi = _scalar(variable.lb), _scalar(variable.ub)
        if lo > hi or lo not in (0, 1) or hi not in (0, 1):
            raise _Refusal("not a binary cube domain")
        if lo == hi:
            fixed[i] = int(lo)
        owned[id(variable)] = i
        names.add(variable.name)
    constraints = model._constraints
    if any(
        type(row) is not Constraint or row.sense not in ("==", "<=", ">=") or _scalar(row.rhs) != 0
        for row in constraints
    ):
        raise _Refusal("unsupported row")
    roots = [model._objective.expression] + [row.body for row in constraints]
    _validate_sources(roots, owned, budget)
    objective_size: list[tuple] = []
    objective = _polynomial(roots[0], owned, budget, size=objective_size)
    scales: list[Fraction] = []
    rows = [(_polynomial(row.body, owned, budget, scales), row.sense) for row in constraints]
    if admitted is not None:
        admitted.append(True)
    aliases = _Aliases(len(variables), fixed)
    shift = _dominance_shift(objective_size[0])
    if rows:
        kind = "endpoint"
        proposed = _endpoint_relations(rows, scales, fixed, budget)
    else:
        kind = "strict"
        cube_objective = _quotient(objective, aliases, budget) if fixed else objective
        sign = -1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1
        # The per-test margin needs free coordinates and a source equal to its
        # idempotent form on the box; otherwise the global margin applies.
        local = not fixed and objective_size[0][3] == 0
        proposed = _strict_relations(
            {k: sign * v for k, v in cube_objective.items()},
            len(variables),
            fixed,
            budget,
            Fraction(0) if local else shift,
            _INTEGRALITY_TOLERANCE if local else None,
        )
    relations = [relation for relation in proposed if aliases.add(relation)]
    if not relations:
        return None
    quotient = _quotient(objective, aliases, budget)
    if quotient == objective:
        return None
    # Representation, source and work checks all precede private model creation.
    for value in quotient.values():
        _exact_float(value)
    budget.tick()
    transformed = model.clone()
    for attr in ("_source_nl_path", "_source_nl_sha256", "_nl_repr", "_last_solve_result"):
        transformed.__dict__.pop(attr, None)
    transformed._objective = Objective(
        _expression(quotient, transformed._variables), model._objective.sense
    )
    transformed._constraints = [
        Constraint(row.body, row.sense, 0.0, row.name) for row in transformed._constraints
    ]
    for i, j, bit in relations:
        rhs = (
            Constant(float(bit))
            if j is None
            else (1 - transformed._variables[j] if bit else transformed._variables[j])
        )
        transformed._constraints.append(Constraint(transformed._variables[i] - rhs, "=="))
    budget.tick()
    stats = {
        _PREFIX + "activated": 1,
        _PREFIX + "kind": kind,
        _PREFIX + "aliases": sum(j is not None for _, j, _ in relations),
        _PREFIX + "fixings": sum(j is None for _, j, _ in relations),
        _PREFIX + "terms_before": len(objective),
        _PREFIX + "terms_after": len(quotient),
    }
    margins = [_margin(scale, budget) for scale in scales]
    return Plan(
        transformed,
        stats,
        kind,
        objective,
        quotient,
        relations,
        rows,
        fixed,
        margins,
        *_objective_bands(objective_size[0], objective, quotient),
        _transfer_allowance(objective_size[0], objective, aliases, budget),
        kind == "strict" or _rows_exact_at_bits(rows, margins),
    )


def prepare(model: Model, *, time_limit: float = 60.0, started: float | None = None) -> Plan | None:
    """Prepare atomically; an unsupported or interrupted proof changes nothing."""
    if not math.isfinite(time_limit) or time_limit <= 0:
        return None
    try:
        return _prepare(
            model,
            time_limit=time_limit,
            started=time.perf_counter() if started is None else started,
        )
    except _Refusal:
        return None


def _evaluate(poly: Poly, bits: list[int]) -> Fraction:
    total = Fraction(0)
    for key, value in poly.items():
        if all(bits[i] for i in key):
            total += value
            if max(total.numerator.bit_length(), total.denominator.bit_length()) > 512:
                raise _Refusal("incumbent coefficient size")
    return total


@dataclass
class _Judgement:
    """The verdict on a transformed result.

    "accept": publish it as it is. "refuse": it is sound, but cannot be published as
    it is; its bound holds. "reject": the transformed solve misbehaved, so neither
    its bound nor its claims are used.
    """

    outcome: str
    reason: str | None = None
    #: The original objective at the result's point, when Discopt's own verifier
    #: accepts that point on the original model, whatever the outcome.
    objective: float | None = None


def _past(bound: float, objective: float, maximize: bool) -> bool:
    """Whether a dual bound lies past an incumbent's objective, by any amount."""
    return float(bound) < objective if maximize else float(bound) > objective


def _bits(original: Model, result: SolveResult) -> list[int] | str:
    """The result's point as exact bits, or why it is not one."""
    bits = []
    for variable in original._variables:
        if variable.name not in result.x:
            return "incomplete point"
        try:
            value = _scalar(result.x[variable.name])
        except (TypeError, ValueError, _Refusal):
            return "nonfinite or nonscalar point"
        if value not in (0, 1):
            return "nonbinary point"
        bits.append(int(value))
    return bits


def _verified_objective(original: Model, result: SolveResult) -> float | None:
    """The original objective at the result's point, if the ordinary verifier accepts it.

    This is the check and the evaluator ``Model.solve`` applies to every published
    point, so a point is kept only when the ordinary solve could have published it.
    """
    try:
        from discopt._affine_evaluator import post_solve_evaluator
        from discopt.validation.feasibility import verify_point

        point = np.concatenate(
            [
                np.atleast_1d(np.asarray(result.x[variable.name], dtype=np.float64)).ravel()
                for variable in original._variables
            ]
        )
        verdict = verify_point(
            original, point, with_objective=True, evaluator=post_solve_evaluator(original)
        )
    except Exception:
        return None
    if not verdict.ok or verdict.objective is None or not math.isfinite(verdict.objective):
        return None
    return float(verdict.objective)


def _judge(plan: Plan, original: Model, result: SolveResult) -> _Judgement:
    if not isinstance(result, SolveResult):
        return _Judgement("reject", "non-result")
    try:
        return _verdict(plan, original, result)
    except _Refusal as exc:
        return _Judgement("refuse", str(exc))


def _verdict(plan: Plan, original: Model, result: SolveResult) -> _Judgement:
    status = result.status
    if "unbounded" in status or (plan.kind == "strict" and status == "infeasible"):
        return _Judgement("reject", "impossible cube status")
    finite_objective = result.objective is not None and math.isfinite(float(result.objective))
    if result.objective is not None and not finite_objective:
        return _Judgement("reject", "nonfinite objective")
    if result.bound_valid and (result.bound is None or not math.isfinite(float(result.bound))):
        return _Judgement("reject", "nonfinite valid bound")
    if status == "infeasible" and (result.objective is not None or result.x is not None):
        return _Judgement("reject", "infeasible incumbent")
    if result.objective is None and result.x is None:
        # A budget exit claims nothing beyond its bound, which is paid. The
        # private model's infeasibility carries no certificate over the
        # original's acceptance relaxation, so the ordinary solve decides.
        # Any other exit without a point leaves the original unsolved, and the
        # fallback runs.
        if status == "infeasible":
            return _Judgement("refuse", "infeasibility is not transferred")
        if status in ("time_limit", "node_limit"):
            return _Judgement("accept")
        if status in ("optimal", "feasible", "local_optimal"):
            return _Judgement("reject", "missing incumbent")
        return _Judgement("refuse", f"no incumbent at status {status}")
    if not finite_objective or not isinstance(result.x, dict):
        return _Judgement("reject", "missing incumbent")
    bits = _bits(original, result)
    if isinstance(bits, str):
        return _Judgement("refuse", bits)
    if any(bits[i] != value for i, value in plan.fixed.items()):
        return _Judgement("reject", "declared fixed domain")
    # The transformed solve judged every source row with the solver's tolerance, so a
    # miss beyond the margin is its error. A smaller one is for the verifier below.
    for (poly, sense), margin in zip(plan.rows, plan.margins, strict=True):
        value = _evaluate(poly, bits)
        violation = abs(value) if sense == "==" else value if sense == "<=" else -value
        if violation > margin:
            return _Judgement("reject", "original row")
    for i, j, bit in plan.relations:
        if bits[i] != (bit if j is None else bits[j] ^ bit):
            return _Judgement("reject", "certified relation")
    exact = _evaluate(plan.source_objective, bits)
    if exact != _evaluate(plan.quotient, bits):
        return _Judgement("reject", "exact quotient objective")
    objective = _verified_objective(original, result)
    error = abs(Fraction(float(result.objective)) - exact)
    if error > plan.objective_margin:
        return _Judgement("reject", "reported objective", objective)
    if objective is None:
        return _Judgement("refuse", "original feasibility")
    if abs(Fraction(objective) - exact) > plan.objective_rounding:
        return _Judgement("refuse", "original objective")
    if error > plan.objective_rounding:
        # An unrounded point or an epigraph column, within the solver's tolerance.
        return _Judgement("refuse", "reported objective", objective)
    if error or Fraction(objective) != exact:
        # Within binary64 rounding: published with the original's own objective.
        return _Judgement("refuse", "objective rounding", objective)
    if result.bound_valid and _past(result.bound, objective, _is_maximize(original)):
        return _Judgement("reject", "bound past incumbent", objective)
    if status not in _PUBLISHED_STATUSES:
        return _Judgement("refuse", f"status {status}", objective)
    return _Judgement("accept", objective=objective)


def _is_maximize(model: Model) -> bool:
    return model._objective.sense == ObjectiveSense.MAXIMIZE


def _clear_private_state(result: SolveResult) -> None:
    # Quotient multipliers do not represent original objective/row KKT
    # multipliers, even though primal coordinates are unchanged.
    result.constraint_duals = None
    result.bound_duals_lower = None
    result.bound_duals_upper = None
    result.kkt = None
    result.pounce_qp_iterate = None
    result.infeasibility_certificate = None


def _payer(plan: Plan, original: Model):
    """The payment of :func:`_pay_bound` as a function of a bound, rounded outward."""
    maximize = _is_maximize(original)
    payment = plan.transfer_allowance + plan.objective_rounding

    def paid(value):
        if not plan.transfers_bounds:
            return None  # the private bounds do not cover every rounded point
        if value is None or not math.isfinite(float(value)):
            return None
        exact = Fraction(float(value)) + (payment if maximize else -payment)
        out = float(exact)
        if math.isfinite(out) and maximize and Fraction(out) < exact:
            out = math.nextafter(out, math.inf)
        if math.isfinite(out) and not maximize and Fraction(out) > exact:
            out = math.nextafter(out, -math.inf)
        return out if math.isfinite(out) else None

    return paid


def _pay_bound(result: SolveResult, plan: Plan, original: Model, tolerances: tuple) -> None:
    """Lower (raise, for a maximization) the transferred bound by what it does not cover.

    The private search bounds the quotient at the binary points that keep the
    relations, where it equals the source objective. A point the original accepts
    whose rounding is such a point may price up to ``plan.transfer_allowance``
    below its rounding, and the private search's own pricing errs by up to
    ``plan.objective_rounding``. A point whose rounding breaks a strict relation
    is covered by the margin of :func:`_strict_relations`: with the per-test
    margin, its exact price is no lower than that of a point within the
    integrality tolerance of a kept binary point, and the allowance covers that
    point's displacement and the native evaluation error at the original point
    (:func:`_transfer_allowance`); with the global margin it prices above a
    kept binary point. With endpoint
    rows a bound is transferred only when no accepted point rounds to one
    (:func:`_rows_exact_at_bits`). The paid bound is rounded outward, and the
    certificate is decided again at the caller's tolerances.
    """
    from discopt.solver import _gap_criterion
    from discopt.solvers._gap import reported_gap

    paid = _payer(plan, original)

    if result.bound_valid and result.bound is not None:
        bound = paid(result.bound)
        result._set_bound(bound, valid=bound is not None, source=result.bound_source)
    else:
        result._set_bound(None, valid=False)
    _pay_root_bound(result, paid, _is_maximize(original))
    result.gap = reported_gap(result.objective, result.bound)
    if result.gap_certified:
        closed = result.objective is not None and result.bound is not None
        if closed:
            low, high = sorted((float(result.objective), float(result.bound)))
            closed = _gap_criterion(high, low, *tolerances) is not None
        if not closed:
            result.gap_certified = False
            if result.status == "optimal":
                result.status = "feasible" if result.objective is not None else "unknown"


def _pay_root_bound(result: SolveResult, paid, maximize: bool) -> None:
    """Pay the private root bound, which the result also reports, and its gap.

    A root bound past the incumbent is the private search's error: it is
    dropped before the payment could hide it, as the main bound is.
    """
    root = result.root_bound
    if root is not None and result.objective is not None and _past(
        root, float(result.objective), maximize
    ):
        root = None
    result.root_bound = None if root is None else paid(root)
    result.root_gap = _root_gap(result.objective, result.root_bound)


def _root_gap(objective, root_bound) -> float | None:
    """``SolveResult.root_gap``: the root bound's relative gap to the incumbent."""
    if objective is None or root_bound is None:
        return None
    objective = float(objective)
    return abs(objective - root_bound) / max(1.0, abs(objective))


def _withhold_bounds(
    result: SolveResult, original: Model, starts: list, *, register: bool = True
) -> str | None:
    """Withdraw the result's transferred bounds unless they may be published.

    The payments assume binary64 evaluation, which is checked again here: the
    solves may have loaded JAX or cached an evaluator of unknown precision on
    the original. A known point of the original (``starts``) priced past a
    bound refutes it. With ``register``, each bound that stays is registered
    for the final incumbent check; outside an open record nothing is
    registered, and the bounds are withdrawn. A recheck of bounds registered
    before passes ``register=False``. Returns why they were withdrawn, or None.
    """
    from discopt._relax import binary64
    from discopt.solvers._gap import reported_gap
    from discopt.solvers._publication import record_feature_bound, starts_beat

    bounds = [
        value
        for value in (result.bound if result.bound_valid else None, result.root_bound)
        if value is not None
    ]
    if not bounds:
        return None
    reason = binary64.problem()
    if reason is None and any(starts_beat(original, starts, value) for value in bounds):
        reason = "known point past the paid bound"
    reason = reason or binary64.problem(original)
    if reason is None:
        if not register or all(
            record_feature_bound("binary-aliases", value, original) for value in bounds
        ):
            return None
        reason = "bound not registered"
    result._set_bound(None, valid=False)
    result.root_bound = result.root_gap = None
    result.gap = reported_gap(result.objective, None)
    if result.gap_certified:
        result.gap_certified = False
        if result.status == "optimal":
            result.status = "feasible" if result.objective is not None else "unknown"
    return reason


def _restate(
    transformed: SolveResult,
    original: Model,
    judgement: _Judgement,
    tolerances: tuple,
    plan: Plan,
) -> SolveResult:
    """The transformed result, keeping only what the judgement trusts.

    The point stays when the original's verifier accepted it, with the original
    objective. The bound stays on a refusal, paid (:func:`_pay_bound`): the
    transformed model has the original's optimal value (module docstring). The
    certificate is decided again on the restated pair, at the caller's tolerances.
    """
    from discopt.solver import _gap_criterion
    from discopt.solvers._gap import reported_gap

    result = transformed
    _clear_private_state(result)
    maximize = _is_maximize(original)
    if judgement.objective is None:
        result.x, result.objective = None, None
    else:
        result.x = {
            variable.name: np.array(result.x[variable.name], dtype=float)
            for variable in original._variables
        }
        result.objective = judgement.objective
    bound = result.bound if result.bound_valid else None
    if judgement.outcome == "reject":
        bound = result.root_bound = result.root_gap = None
    if bound is not None and (
        not math.isfinite(float(bound))
        or (result.objective is not None and _past(bound, result.objective, maximize))
    ):
        bound = None
    # A bound past the incumbent is an error of the private search: it is
    # dropped before, not after, the payment could hide it.
    if bound is None:
        result._set_bound(None, valid=False)
        _pay_root_bound(result, _payer(plan, original), _is_maximize(original))
    else:
        result.gap_certified = False
        _pay_bound(result, plan, original, tolerances)
        bound = result.bound if result.bound_valid else None
    result.gap = reported_gap(result.objective, bound)
    result.gap_certified = False
    # Uncertified, it takes the status of how the attempt ends (``_finish``).
    result.status = "feasible" if result.objective is not None else "unknown"
    if result.objective is not None and bound is not None:
        low, high = sorted((float(result.objective), float(bound)))
        if _gap_criterion(high, low, *tolerances) is not None:
            result.status, result.gap_certified = "optimal", True
    return result


def _merge(kept: SolveResult, fallback, original: Model):
    """The fallback, improved by the kept incumbent and bound where they are better.

    The route merge tolerates a bound a little past the incumbent; the merged pair
    may not be past it at all, as for the kept pair.
    """
    if not isinstance(fallback, SolveResult) or (kept.objective is None and kept.bound is None):
        return fallback
    from discopt.solver import _merge_route_and_fallback

    fallback_status = fallback.status
    maximize = _is_maximize(original)
    merged = _merge_route_and_fallback(kept, fallback, maximize)
    if (
        merged.objective is not None
        and merged.bound is not None
        and _past(merged.bound, merged.objective, maximize)
    ):
        merged._set_bound(None, valid=False)
        merged.gap, merged.gap_certified = None, False
    root = fallback.root_bound
    if merged is kept and kept.root_bound is None and root is not None:
        # The kept root bound was withdrawn or never existed. The fallback's root
        # bound was proved on the original: it is reported with its own time and a
        # gap against the incumbent that won, unless it is past that incumbent.
        root = float(root)
        if merged.objective is None or not _past(root, float(merged.objective), maximize):
            merged.root_bound, merged.root_time = root, fallback.root_time
            merged.root_gap = _root_gap(merged.objective, root)
    if merged.objective is not None and not merged.gap_certified:
        # The attempt ended where the fallback ended, but holds an incumbent.
        merged.status = (
            "feasible" if fallback_status in ("optimal", "infeasible") else fallback_status
        )
    return merged


def _compatible(values: dict) -> bool:
    # Invalid calls and explicit alternative algorithms retain their ordinary
    # validation. Warm starts/streams/callbacks have contracts beyond this pass,
    # and HiGHS options would be scoped once more by each nested solve.
    excluded = (
        "solver",
        "decomposition",
        "decomposition_structure",
        "gdp_options",
        "lazy_constraints",
        "incumbent_callback",
        "node_callback",
        "cut_callback",
        "warm_start",
        "initial_point",
        "pounce_scaling",
        "milp_backend",
        "highs_options",
    )
    if any(values.get(name) is not None for name in excluded) or not values.get("presolve", True):
        return False
    # ``tuning`` never arrives here: ``solve_model``'s scope takes it, and the caller
    # checks for an explicit one. Any other extra is an unknown option.
    if values.get("kwargs"):
        return False
    if (
        values.get("subnlp_backend", "auto") != "auto"
        or values.get("nlp_solver", "pounce") != "pounce"
    ):
        return False
    limit, nodes = values.get("time_limit"), values.get("max_nodes")
    extension = values.get("incumbent_time_extension", 0)
    return (
        isinstance(limit, (int, float))
        and not isinstance(limit, bool)
        and math.isfinite(limit)
        and limit > 0
        and type(nodes) is int
        and nodes > 0
        and isinstance(extension, (int, float))
        and math.isfinite(extension)
        and extension >= 0
    )


def _call(solve, entry: dict, started: float, **changes):
    """Re-enter the public solve with the caller's arguments and ``changes``."""
    offset = time.perf_counter() - started
    arguments = {name: value for name, value in entry.items() if name != "kwargs"}
    result = solve(**{**arguments, **changes})
    if isinstance(result, SolveResult) and result.root_time is not None:
        result.root_time += offset
    return result


def _counters(result) -> tuple:
    """A phase's work counters, read before any merge adds one phase's to another's."""
    lp = (result.solver_stats or {}).get("lp/iters")
    return result.node_count, result.mip_count, lp


def _finish(result, started, phases, stats, original, *, changed=False):
    """Publish ``result`` as the whole attempt: its model, clock and work counters.

    ``phases`` holds each solve's :func:`_counters`, so the counters are summed
    here and only here. The layer buckets (rust, pounce, python, jax) are stamped
    afterwards by the enclosing solve's ``_stamp_layer_timing``, over the whole
    attempt.
    """
    if not isinstance(result, SolveResult):
        return result
    result._model = original
    if changed and getattr(result, "_problem_fingerprint", None) is not None:
        from discopt._evaluator_cache import solution_state_fingerprint

        result._problem_fingerprint = solution_state_fingerprint(original)
    result.wall_time = time.perf_counter() - started
    nodes = [phase[0] for phase in phases]
    if all(type(n) is int and n >= 0 for n in nodes):
        result.node_count = sum(nodes)
    elif phases:
        result.node_count = None
    result.mip_count = sum(phase[1] or 0 for phase in phases)
    result.solver_stats = {**(result.solver_stats or {}), **stats}
    lp = [phase[2] for phase in phases if phase[2] is not None]
    if lp:
        result.solver_stats["lp/iters"] = sum(lp)
    return result


def solve_with_binary_aliases(entry: dict, solve, abs_gap_tolerance: float) -> SolveResult | None:
    """Solve ``entry["model"]`` through binary aliases, or leave the solve to the caller.

    ``entry`` holds ``solve_model``'s arguments as it received them, and ``solve`` is
    the public ``solve_model``. The transformed solve and any fallback re-enter it
    with the caller's options, as the lift race does. ``abs_gap_tolerance`` is the
    caller's resolved absolute gap tolerance. ``None`` means that no transformed
    solve ran: the caller continues its ordinary solve with ``entry`` unchanged
    when preparation found no plan. Preparation time is charged only after a
    plan is admitted.
    """
    started = time.perf_counter()
    if _ACTIVE.get() or not _compatible(entry):
        return None
    from discopt.solver import _DEFAULT_MAX_NODES

    original = entry["model"]
    limit = float(entry["time_limit"])
    tolerances = (float(entry["gap_tolerance"]), float(abs_gap_tolerance))
    admitted: list[bool] = []
    acted = False
    gate_seconds = 0.0
    token = _ACTIVE.set(True)
    try:
        from discopt._relax import binary64

        # Every payment and rounding band assumes binary64 evaluation.
        if binary64.problem(original) is not None:
            return None
        try:
            plan = _prepare(original, time_limit=limit, started=started, admitted=admitted)
        except _Refusal:
            plan = None
        except Exception:
            logger.debug("binary aliases: preparation failed; solving the original", exc_info=True)
            plan = None
        gate_seconds = time.perf_counter() - started
        if plan is None:
            return None
        # This plan takes over before the ordinary solve clock starts. Its
        # transformed solve and fallback share any prior Boolean attempt.
        started = _boolean_levels_entry.clock_start(original, started)
        remaining = limit - (time.perf_counter() - started)
        if remaining <= 0:
            # No transformed solve has started. The ordinary solve keeps its own
            # zero-budget termination.
            entry["time_limit"] = 0.0
            entry["incumbent_time_extension"] = 0.0
            return None
        stats = dict(plan.stats)
        from discopt.solvers._publication import start_points

        # The possible incumbents a transferred bound is checked against: caller
        # start points are not admitted, so only the last solve's point remains.
        starts = start_points(model=original)
        # The solve is changed from here on, even if its result is not accepted.
        acted = True
        transformed = _call(solve, entry, started, model=plan.model, time_limit=remaining)
        judging = time.perf_counter()
        judgement = _judge(plan, original, transformed)
        if judgement.outcome == "accept":
            _clear_private_state(transformed)
            certified = transformed.gap_certified
            _pay_bound(transformed, plan, original, tolerances)
            withheld = _withhold_bounds(transformed, original, starts)
            if withheld:
                stats[_PREFIX + "withheld"] = withheld
            phases = [_counters(transformed)]
            if transformed.gap_certified or not (certified or withheld):
                gate_seconds += time.perf_counter() - judging
                return _finish(transformed, started, phases, stats, original, changed=True)
            # A withdrawn bound, or a paid bound that no longer closes the gap:
            # search on with the remaining budget, as on a refusal.
            if not withheld:
                stats[_PREFIX + "refused"] = "paid bound does not close the gap"
            kept = transformed
        else:
            stats[_PREFIX + ("rejected" if judgement.outcome == "reject" else "refused")] = (
                judgement.reason
            )
            if isinstance(transformed, SolveResult):
                phases = [_counters(transformed)]
                kept = _restate(transformed, original, judgement, tolerances, plan)
                withheld = _withhold_bounds(kept, original, starts)
                if withheld:
                    stats[_PREFIX + "withheld"] = withheld
            else:
                phases, kept = [], SolveResult("unknown", gap_certified=False)
        gate_seconds += time.perf_counter() - judging
        if kept.gap_certified:
            return _finish(kept, started, phases, stats, original, changed=True)
        # As in the lift race, ``max_nodes`` is one budget only when the caller set
        # it, and the default is passed on unchanged. A phase that did not count its
        # nodes is taken to have used the caller's budget.
        max_nodes = entry["max_nodes"]
        capped = max_nodes != _DEFAULT_MAX_NODES
        nodes = getattr(transformed, "node_count", None)
        if not (type(nodes) is int and nodes >= 0):
            nodes = max_nodes
        remaining = limit - (time.perf_counter() - started)
        if remaining <= 0 or (capped and nodes >= max_nodes):
            kept.status = "time_limit" if remaining <= 0 else "node_limit"
            return _finish(kept, started, phases, stats, original, changed=True)
        stats[_PREFIX + "fallback"] = 1
        fallback = _call(
            solve,
            entry,
            started,
            time_limit=remaining,
            max_nodes=max_nodes - nodes if capped else max_nodes,
        )
        if isinstance(fallback, SolveResult):
            phases.append(_counters(fallback))
        # The fallback may have loaded JAX or cached an evaluator on the original:
        # check the kept bounds again before they join its result.
        checking = time.perf_counter()
        withheld = _withhold_bounds(kept, original, starts, register=False)
        gate_seconds += time.perf_counter() - checking
        if withheld:
            stats[_PREFIX + "withheld"] = withheld
        result = _merge(kept, fallback, original)
        return _finish(result, started, phases, stats, original, changed=result is not fallback)
    finally:
        _ACTIVE.reset(token)
        # Applicable: the source was captured. Acted: the transformed model was
        # solved. Seconds: preparation and judging, not the solves.
        feature_marker("binary-aliases", applicable=admitted, acted=acted, seconds=gate_seconds)
