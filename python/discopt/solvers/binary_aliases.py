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
is therefore a bound for the original. A transformed result is judged like a row:
an objective that equals the exact value is published, one off by more than the
margin is rejected, and one in between refuses the attempt. A result that is not
published still keeps what it proved: its bound and any incumbent feasible for the
original, merged with an ordinary fallback solve when budget remains.
"""

from __future__ import annotations

import contextvars
import heapq
import math
import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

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
Poly = dict[tuple[int, ...], Fraction]
Relation = tuple[int, int | None, int]

#: The solver accepts a row violated by at most the larger of an absolute 1e-4
#: (``_check_constraint_feasibility``) and 1e-6 of the row's scale at the snapped
#: integer point (``verify_point``); the margin bounds it by their sum.
_ABSOLUTE_TOLERANCE = Fraction(1, 10_000)
_RELATIVE_TOLERANCE = Fraction(1, 1_000_000)
#: Distance from an integer at which the solver counts a coordinate as integral.
_INTEGRALITY_TOLERANCE = Fraction(1, 100_000)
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


def _polynomial(root, owned: dict[int, int], budget: _Budget, raw: list | None = None) -> Poly:
    """Expand the source into an idempotent polynomial.

    ``raw`` gets the source's scale before ``x*x == x`` and cancellation: the sum
    over expanded products of ``|coefficient| * max(1, degree)``. At any point of
    the [0, 1] cube it bounds the terms' total magnitude and ``|J x|``.
    """
    # Distribute using an explicit work stack, rather than copying a growing
    # polynomial for every prefix of the long sums reconstructed from .nl.
    out: Poly = {}
    scale = Fraction(0)
    pending = [(Fraction(1), (), (root,), 0)]
    while pending:
        coefficient, indices, factors, degree = pending.pop()
        while factors:
            budget.tick()
            node, factors = factors[-1], factors[:-1]
            if type(node) is Constant:
                coefficient = budget.number(coefficient * _scalar(node.value))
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
                    )
                )
                factors += (node.left,)
            elif node.op == "*":
                factors += (node.left, node.right)
            elif node.op == "/":
                coefficient = budget.number(coefficient / _scalar(node.right.value))
                factors += (node.left,)
            else:  # validated integer power, including the already-validated x**0
                factors += (node.left,) * int(_scalar(node.right.value))
        _add(out, indices, coefficient, budget)
        if raw is not None:
            if degree > 64:
                raise _Refusal("source degree")
            scale = budget.number(scale + abs(coefficient) * max(1, degree))
    if raw is not None:
        raw.append(scale)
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
    """A miss above this at a binary point cannot come from the solver's tolerances.

    It bounds both a row violation the solver still accepts and the error in an
    objective value the solver reports.

    ``scale`` is the source row's scale from :func:`_polynomial`, measured before
    idempotence and cancellation, which can hide large terms the solver evaluates.
    It bounds the row's terms and ``|J x|`` on the cube. A coordinate within the
    integrality tolerance ``eps`` moves a product of degree ``d <= 64`` by at most
    ``2*d*eps`` times its coefficient, so the movement is at most ``2*eps*scale``.
    """
    tolerance = _ABSOLUTE_TOLERANCE + _RELATIVE_TOLERANCE * (1 + scale)
    return budget.number(_MARGIN_FACTOR * (tolerance + 2 * _INTEGRALITY_TOLERANCE * scale))


def _objective_margin(objective: Poly) -> Fraction:
    """:func:`_margin` for the objective, with its scale summed in binary64.

    The exact scale can need rationals past the coefficient budget. Its rounding
    only moves a result between rejection and refusal, which keep the same results.
    """
    scale = math.fsum(abs(float(value)) * max(1, len(key)) for key, value in objective.items())
    tolerance = float(_ABSOLUTE_TOLERANCE) + float(_RELATIVE_TOLERANCE) * (1 + scale)
    return Fraction(_MARGIN_FACTOR * (tolerance + 2 * float(_INTEGRALITY_TOLERANCE) * scale))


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
    """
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
        if abs(hi) > radius[i]:
            # z_i = -sign(H_i).  Constants need not be accumulated because
            # the caller reconstructs the original objective quotient.
            spin = -1 if hi > 0 else 1
            relations.append((i, None, (spin + 1) // 2))
            incident = adjacent.pop(i)
            del field[i]
            del radius[i]
            for k in sorted(incident):
                budget.tick()
                weight = incident[k]
                del adjacent[k][i]
                radius[k] = checked(radius[k] - abs(weight))
                field[k] = checked(field[k] + spin * weight)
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
        if best_abs <= checked(abs(hi) + remainder):
            continue

        j = best_j
        spin = -1 if adjacent[i][j] > 0 else 1
        relations.append((i, j, int(spin < 0)))
        incident = adjacent.pop(i)
        del field[i]
        del radius[i]
        field[j] = checked(field[j] + spin * hi)
        for k in sorted(incident):
            budget.tick()
            weight = incident[k]
            del adjacent[k][i]
            radius[k] = checked(radius[k] - abs(weight))
            changed(k)
            if k == j:
                # q_ij*z_i*z_j becomes the irrelevant constant spin*q_ij.
                continue
            previous = adjacent[j].get(k, zero)
            combined = checked(previous + spin * weight)
            delta = checked(abs(combined) - abs(previous))
            radius[j] = checked(radius[j] + delta)
            radius[k] = checked(radius[k] + delta)
            if combined:
                adjacent[j][k] = adjacent[k][j] = combined
            else:
                adjacent[j].pop(k, None)
                adjacent[k].pop(j, None)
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
    #: The objective's error above which a reported value is wrong.
    objective_margin: Fraction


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
    objective = _polynomial(roots[0], owned, budget)
    scales: list[Fraction] = []
    rows = [(_polynomial(row.body, owned, budget, scales), row.sense) for row in constraints]
    if admitted is not None:
        admitted.append(True)
    aliases = _Aliases(len(variables), fixed)
    if rows:
        kind = "endpoint"
        proposed = _endpoint_relations(rows, scales, fixed, budget)
    else:
        kind = "strict"
        cube_objective = _quotient(objective, aliases, budget) if fixed else objective
        sign = -1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1
        proposed = _strict_relations(
            {k: sign * v for k, v in cube_objective.items()}, len(variables), fixed, budget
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
        _objective_margin(objective),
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
    """The verdict on a transformed result, and what it proved for the original model."""

    #: "accept" publishes the result; "reject" and "refuse" keep only what it proved.
    outcome: str
    reason: str | None = None
    #: The incumbent's point and its original objective, when the point is feasible
    #: for the original model, whatever the outcome.
    bits: list[int] | None = None
    objective: float | None = None


def _point(plan: Plan, original: Model, result: SolveResult) -> list[int] | str:
    """The incumbent as a point feasible for the original model, or why it is not one."""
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
    if any(bits[i] != value for i, value in plan.fixed.items()):
        return "declared fixed domain"
    # The transformed solve kept every source row and judged it with the solver's
    # tolerance. Reject only a clear miss, so a decimal row such as
    # 0.1u + 0.2v <= 0.3 at u = v = 1 does not cost a second solve.
    for (poly, sense), margin in zip(plan.rows, plan.margins, strict=True):
        value = _evaluate(poly, bits)
        violation = abs(value) if sense == "==" else value if sense == "<=" else -value
        if violation > margin:
            return "original row"
    return bits


def _public_objective(original: Model, bits: list[int]) -> float | None:
    """The original objective at ``bits`` from the evaluator ``Model.solve`` reconciles with."""
    try:
        from discopt._affine_evaluator import post_solve_evaluator

        evaluator = post_solve_evaluator(original)
        value = float(evaluator.evaluate_objective(np.asarray(bits, dtype=float)))
        if getattr(evaluator, "_negate", False):
            value = -value
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _compare(value: Fraction, exact: Fraction, margin: Fraction) -> str:
    """Equal: "accept". Apart by more than ``margin``: "reject". Otherwise "refuse"."""
    if value == exact:
        return "accept"
    return "reject" if abs(value - exact) > margin else "refuse"


def _judge(plan: Plan, original: Model, result: SolveResult) -> _Judgement:
    if not isinstance(result, SolveResult):
        return _Judgement("reject", "non-result")
    try:
        point = _point(plan, original, result) if isinstance(result.x, dict) else None
        bits = point if isinstance(point, list) else None
        public = None if bits is None else _public_objective(original, bits)
        kept = {"bits": bits, "objective": public} if public is not None else {}
        outcome, reason = _verdict(plan, original, result, point, public)
    except _Refusal as exc:
        return _Judgement("refuse", str(exc))
    return _Judgement(outcome, reason, **kept)


def _verdict(plan, original, result, point, public) -> tuple[str, str | None]:
    if "unbounded" in result.status or (plan.kind == "strict" and result.status == "infeasible"):
        return "reject", "impossible cube status"
    finite_objective = result.objective is not None and math.isfinite(float(result.objective))
    if result.objective is not None and not finite_objective:
        return "reject", "nonfinite objective"
    if result.bound_valid and (result.bound is None or not math.isfinite(float(result.bound))):
        return "reject", "nonfinite valid bound"
    if result.status == "infeasible" and (finite_objective or result.x is not None):
        return "reject", "infeasible incumbent"
    needs_point = (
        finite_objective
        or result.x is not None
        or result.status in ("optimal", "feasible", "local_optimal")
    )
    if not needs_point:
        return "accept", None
    if not finite_objective or point is None:
        return "reject", "missing incumbent"
    if isinstance(point, str):
        return "reject", point
    for i, j, bit in plan.relations:
        if point[i] != (bit if j is None else point[j] ^ bit):
            return "reject", "certified relation"
    exact = _evaluate(plan.source_objective, point)
    if exact != _evaluate(plan.quotient, point):
        return "reject", "exact quotient objective"
    # The solver sums the objective in binary64, and Model.solve later reads it
    # from the public evaluator. Publish only when both equal the exact value.
    outcome = _compare(Fraction(float(result.objective)), exact, plan.objective_margin)
    if outcome != "accept":
        return outcome, "reported objective"
    if public is None:
        return "refuse", "original public objective"
    outcome = _compare(Fraction(public), exact, plan.objective_margin)
    if outcome != "accept":
        return outcome, "original public objective"
    if result.bound_valid and result.bound is not None:
        if original._objective.sense == ObjectiveSense.MAXIMIZE:
            if float(result.bound) < public:
                return "reject", "bound below maximum incumbent"
        elif float(result.bound) > public:
            return "reject", "bound above minimum incumbent"
    return "accept", None


def _is_maximize(model: Model) -> bool:
    return model._objective.sense == ObjectiveSense.MAXIMIZE


def _kept(original: Model, transformed, judgement: _Judgement, status: str) -> SolveResult:
    """What a transformed solve that was not accepted still proved for the original.

    The transformed model has the original's optimal value (module docstring), so its
    valid dual bound holds for the original. A bound past the kept incumbent is
    evidently wrong and is dropped, as in the route merge.
    """
    kept = SolveResult(status, gap_certified=False)
    if judgement.objective is not None:
        kept.status = "feasible"
        kept.objective = judgement.objective
        # The values were checked to be exactly 0 or 1; keep their shapes.
        kept.x = {
            variable.name: np.array(transformed.x[variable.name], dtype=float)
            for variable in original._variables
        }
    bound = getattr(transformed, "bound", None)
    if (
        isinstance(transformed, SolveResult)
        and transformed.bound_valid
        and bound is not None
        and math.isfinite(float(bound))
    ):
        from discopt.solver import _bound_crosses_objective
        from discopt.solvers._gap import reported_gap

        if not _bound_crosses_objective(float(bound), kept.objective, _is_maximize(original)):
            kept._set_bound(float(bound), valid=True, source=transformed.bound_source)
            kept.gap = reported_gap(kept.objective, kept.bound)
    return kept


def _merge(kept: SolveResult, fallback, original: Model):
    """The fallback, improved by the kept incumbent and bound where they are better."""
    if not isinstance(fallback, SolveResult) or (kept.objective is None and kept.bound is None):
        return fallback
    from discopt.solver import _merge_route_and_fallback

    return _merge_route_and_fallback(kept, fallback, _is_maximize(original))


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


def _finish(result, started, phases, stats, original, *, changed_model=False):
    # The layer buckets (rust, pounce, python, jax) are stamped afterwards by the
    # enclosing solve's ``_stamp_layer_timing``, over the whole attempt.
    if not isinstance(result, SolveResult):
        return result
    result._model = original
    if changed_model and getattr(result, "_problem_fingerprint", None) is not None:
        from discopt._evaluator_cache import solution_state_fingerprint

        result._problem_fingerprint = solution_state_fingerprint(original)
    result.wall_time = time.perf_counter() - started
    if all(type(r.node_count) is int and r.node_count >= 0 for r in phases):
        result.node_count = sum(r.node_count for r in phases)
    elif phases:
        result.node_count = None
    result.mip_count = sum((r.mip_count or 0) for r in phases)
    result.solver_stats = {**(result.solver_stats or {}), **stats}
    return result


def solve_with_binary_aliases(entry: dict, solve) -> SolveResult | None:
    """Solve ``entry["model"]`` through binary aliases, or leave the solve to the caller.

    ``entry`` holds ``solve_model``'s arguments as it received them, and ``solve`` is
    the public ``solve_model``. The transformed solve and any fallback re-enter it
    with the caller's options, as the lift race does. ``None`` means that no
    transformed solve ran: the caller continues its ordinary solve, and ``entry``
    then holds the budgets left after the gate.
    """
    started = time.perf_counter()
    if _ACTIVE.get() or not _compatible(entry):
        return None
    original = entry["model"]
    limit = float(entry["time_limit"])
    admitted: list[bool] = []
    acted = False
    gate_seconds = 0.0
    token = _ACTIVE.set(True)
    try:
        try:
            plan = _prepare(original, time_limit=limit, started=started, admitted=admitted)
        except _Refusal:
            plan = None
        gate_seconds = time.perf_counter() - started
        remaining = limit - gate_seconds
        if remaining <= 0:
            # No transformed solve has started. The ordinary solve keeps its own
            # early validation and zero-budget termination.
            entry["time_limit"] = 0.0
            entry["incumbent_time_extension"] = 0.0
            return None
        if plan is None:
            entry["time_limit"] = remaining
            return None
        stats = dict(plan.stats)
        # The solve is changed from here on, even if its result is not accepted.
        acted = True
        transformed = _call(solve, entry, started, model=plan.model, time_limit=remaining)
        judging = time.perf_counter()
        judgement = _judge(plan, original, transformed)
        gate_seconds += time.perf_counter() - judging
        if judgement.outcome == "accept":
            # Quotient multipliers do not represent original objective/row KKT
            # multipliers, even though primal coordinates are unchanged.
            transformed.constraint_duals = None
            transformed.bound_duals_lower = None
            transformed.bound_duals_upper = None
            transformed.kkt = None
            transformed.pounce_qp_iterate = None
            transformed.infeasibility_certificate = None
            return _finish(transformed, started, [transformed], stats, original, changed_model=True)
        stats[_PREFIX + ("rejected" if judgement.outcome == "reject" else "refused")] = (
            judgement.reason
        )
        phases = [transformed] if isinstance(transformed, SolveResult) else []
        remaining = limit - (time.perf_counter() - started)
        kept = _kept(
            original, transformed, judgement, "time_limit" if remaining <= 0 else "node_limit"
        )
        nodes = getattr(transformed, "node_count", None)
        if remaining <= 0 or type(nodes) is not int or nodes < 0 or nodes >= entry["max_nodes"]:
            return _finish(kept, started, phases, stats, original)
        stats[_PREFIX + "fallback"] = 1
        fallback = _call(
            solve, entry, started, time_limit=remaining, max_nodes=entry["max_nodes"] - nodes
        )
        if isinstance(fallback, SolveResult):
            phases.append(fallback)
        return _finish(_merge(kept, fallback, original), started, phases, stats, original)
    finally:
        _ACTIVE.reset(token)
        # Applicable: the source was captured. Acted: the transformed model was
        # solved. Seconds: preparation and judging, not the solves.
        feature_marker("binary-aliases", applicable=admitted, acted=acted, seconds=gate_seconds)
