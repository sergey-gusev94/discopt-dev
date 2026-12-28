"""Bounded exact minimization of small-frontier Boolean polynomials.

This optional root method never changes a model. It either finds the complete
unconstrained Boolean optimum, verifies an attaining original-model point, and
returns it, or declines. In particular, a dominance reduction of an objective
is never imposed on a problem with additional constraints.

All source constants are their exact binary64 rationals. Polynomial expansion,
strict quadratic dominance, min-sum elimination and traceback use exact integer
arithmetic after a common scaling. Work, storage and wall budgets cause refusal,
not a partial certificate.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from discopt._feature_markers import feature_marker
from discopt.constants import SENTINEL_THRESHOLD
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    IndexExpression,
    Model,
    ObjectiveSense,
    SolveResult,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

_MAX_VARIABLES = 512
_MAX_TERMS = 40_000
_MAX_BITS = 512
_MAX_WORK = 2_000_000
_MAX_FRONTIER = 16
_MAX_CELLS = 300_000
_MAX_SOURCE_PENDING = 80_000


class _Decline(Exception):
    """Unsupported source or exhausted optional work allowance."""


@dataclass
class _Budget:
    deadline: float | None = None
    work: int = 0

    def charge(self, amount: int = 1) -> None:
        self.work += amount
        if self.work > _MAX_WORK:
            raise _Decline("work limit")
        # A zero charge polls the deadline at an explicit loop boundary.
        if (amount == 0 or self.work % 256 < amount) and self.deadline is not None:
            if time.perf_counter() >= self.deadline:
                raise _Decline("deadline")


def _algebraic_source(model, budget, *, max_rows=None):
    count = len(model._constraints)
    if max_rows is not None and count > max_rows:
        return False
    budget.charge(0)
    # Count iteration and row predicates before entering either scan. This also
    # refuses enormous row lists without touching a row or allocating a snapshot.
    budget.charge(2 * count)
    if (
        model._objective is None
        or getattr(model, "_builder_linear_blocks", None)
        or model._builder_linear_objective is not None
        or model._builder_quadratic_objective is not None
        or model._complementarities
    ):
        return False
    for row in model._constraints:
        budget.charge()
        if type(row) is not Constraint or row.rhs != 0:
            return False
    return True


def _rational(value: float) -> Fraction:
    value = float(value)
    if not math.isfinite(value):
        raise _Decline("nonfinite source constant")
    result = Fraction(value)
    _check_bits(result)
    return result


def _check_bits(value: Fraction | int) -> None:
    if isinstance(value, Fraction):
        bits = max(value.numerator.bit_length(), value.denominator.bit_length())
    else:
        bits = abs(value).bit_length()
    if bits > _MAX_BITS:
        raise _Decline("coefficient bit limit")


def _add(poly: dict, mask: int, value) -> None:
    value += poly.get(mask, 0)
    _check_bits(value)
    if value:
        poly[mask] = value
        if len(poly) > _MAX_TERMS:
            raise _Decline("term limit")
    else:
        poly.pop(mask, None)


class _Source:
    def __init__(self, model: Model, budget: _Budget, *, max_variables=None):
        self.budget = budget
        self.columns: dict[tuple[int, int], int] = {}
        self.fixed: dict[int, int] = {}
        self.variables = []
        self.auxiliary: int | None = None
        limit = _MAX_VARIABLES if max_variables is None else max_variables
        for variable in model._variables:
            budget.charge()
            if variable.size > limit - len(self.variables):
                raise _Decline("variable limit")
            budget.charge(variable.size)
            lo = np.asarray(variable.lb).reshape(-1)
            hi = np.asarray(variable.ub).reshape(-1)
            for element in range(variable.size):
                index = len(self.variables)
                if index >= (_MAX_VARIABLES if max_variables is None else max_variables):
                    raise _Decline("variable limit")
                self.columns[id(variable), element] = index
                self.variables.append((variable, element))
                if variable.var_type in (VarType.BINARY, VarType.INTEGER):
                    if not (math.isfinite(lo[element]) and math.isfinite(hi[element])):
                        raise _Decline("unbounded discrete variable")
                    lower, upper = math.ceil(lo[element]), math.floor(hi[element])
                    if lower < 0 or upper > 1 or lower > upper:
                        raise _Decline("non-Boolean domain")
                    if lower == upper:
                        self.fixed[index] = lower
                elif (
                    variable.var_type == VarType.CONTINUOUS
                    and variable.size == 1
                    and math.isinf(lo[element])
                    and lo[element] < 0
                    and math.isinf(hi[element])
                    and hi[element] > 0
                    and self.auxiliary is None
                ):
                    self.auxiliary = index
                else:
                    raise _Decline("non-Boolean variable")

    def column(self, node) -> int:
        if type(node) is Variable and node.size == 1:
            key = id(node), 0
        elif type(node) is IndexExpression and type(node.base) is Variable:
            base = node.base
            try:
                element = np.arange(base.size).reshape(base.shape)[node.index]
            except (IndexError, TypeError, ValueError):
                raise _Decline("unsupported variable index") from None
            if np.ndim(element) != 0:
                raise _Decline("nonscalar variable index")
            key = id(base), int(element)
        else:
            raise _Decline("nonscalar variable")
        if key not in self.columns:
            raise _Decline("undeclared variable")
        return self.columns[key]

    def children(self, node) -> tuple | list:
        kind = type(node)
        if kind is Constant:
            if node.value.size != 1:
                raise _Decline("nonscalar constant")
            _rational(node.value.reshape(()))
            return ()
        if kind in (Variable, IndexExpression):
            self.column(node)
            return ()
        if kind is UnaryOp and node.op == "neg":
            return (node.operand,)
        if kind is BinaryOp:
            if node.op in ("+", "-", "*"):
                return node.left, node.right
            if node.op == "/":
                if type(node.right) is not Constant or node.right.value.size != 1:
                    raise _Decline("division by nonconstant")
                if not _rational(node.right.value.reshape(())):
                    raise _Decline("division by zero")
                return node.left, node.right
            if node.op == "**":
                if type(node.right) is not Constant or node.right.value.size != 1:
                    raise _Decline("nonconstant exponent")
                power = _rational(node.right.value.reshape(()))
                if power.denominator != 1 or not 0 <= power <= 8:
                    raise _Decline("unsupported exponent")
                return node.left, node.right
        if kind is SumOverExpression:
            if len(node.terms) > _MAX_TERMS:
                raise _Decline("sum storage limit")
            return node.terms
        if kind is SumExpression and getattr(node.operand, "_shape", None) == ():
            return (node.operand,)
        raise _Decline("unsupported expression")

    def polynomial(self, root) -> dict[int, Fraction]:
        # Validate every child before simplification: zero factors and powers
        # must not erase the domain restriction of an unsupported expression.
        # Active/complete marks distinguish shared children from cycles. Charge
        # all edges, including repeated references, before queuing their frames.
        states = {}
        pending = [(root, False)]
        while pending:
            node, complete = pending.pop()
            key = id(node)
            if complete:
                states[key] = 2
                continue
            state = states.get(key, 0)
            if state == 2:
                continue
            if state == 1:
                raise _Decline("cyclic expression")
            self.budget.charge()
            children = self.children(node)
            self.budget.charge(len(children))
            if len(pending) + len(children) + 1 > _MAX_SOURCE_PENDING:
                raise _Decline("source pending storage limit")
            states[key] = 1
            pending.append((node, True))
            pending.extend((child, False) for child in reversed(children))
        result: dict[int, Fraction] = {}
        # Streaming distribution avoids copying each growing prefix of a wide
        # left-associated sum. Pending factors share the unchanged expression DAG.
        stack = [(Fraction(1), 0, (root,))]
        while stack:
            coefficient, mask, factors = stack.pop()
            while factors:
                self.budget.charge()
                node, factors = factors[-1], factors[:-1]
                kind = type(node)
                if kind is Constant:
                    coefficient *= _rational(node.value.reshape(()))
                elif kind in (Variable, IndexExpression):
                    index = self.column(node)
                    if index in self.fixed:
                        coefficient *= self.fixed[index]
                    else:
                        if index == self.auxiliary and mask & (1 << index):
                            raise _Decline("nonlinear objective variable")
                        mask |= 1 << index
                elif kind is UnaryOp:
                    coefficient = -coefficient
                    factors += (node.operand,)
                elif kind is SumOverExpression:
                    self.budget.charge(len(node.terms))
                    if len(stack) + len(node.terms) > _MAX_TERMS:
                        raise _Decline("expansion storage limit")
                    if not node.terms:
                        coefficient = Fraction(0)
                    else:
                        for term in node.terms[1:]:
                            stack.append((coefficient, mask, factors + (term,)))
                        factors += (node.terms[0],)
                elif kind is SumExpression:
                    factors += (node.operand,)
                elif node.op in ("+", "-"):
                    sign = 1 if node.op == "+" else -1
                    stack.append((coefficient * sign, mask, factors + (node.right,)))
                    factors += (node.left,)
                elif node.op == "*":
                    factors += node.left, node.right
                elif node.op == "/":
                    coefficient /= _rational(node.right.value.reshape(()))
                    factors += (node.left,)
                else:  # validated nonnegative integral power
                    factors += (node.left,) * int(node.right.value.reshape(()))
                _check_bits(coefficient)
                if len(stack) > _MAX_TERMS or len(factors) > 128:
                    raise _Decline("expansion storage limit")
            _add(result, mask, coefficient)
        return result


def _substitute(poly: dict[int, int], index: int, other: int | None, value: int) -> dict[int, int]:
    """Replace x[index] by value, x[other], or 1-x[other]."""
    result: dict[int, int] = {}
    bit = 1 << index
    for mask, coefficient in poly.items():
        if not mask & bit:
            _add(result, mask, coefficient)
            continue
        mask ^= bit
        if other is None:
            _add(result, mask, coefficient * value)
        elif value == 0:
            _add(result, mask | (1 << other), coefficient)
        else:
            _add(result, mask, coefficient)
            _add(result, mask | (1 << other), -coefficient)
    return result


def _quadratic_choice(field, edges):
    chosen = None
    for index in sorted(edges):
        h = field.get(index, 0)
        radius = sum(abs(c) for c in edges[index].values())
        if abs(h) > radius:
            chosen = index, None, int(h < 0)
            break
        for other, coefficient in sorted(edges[index].items()):
            if abs(coefficient) > abs(h) + radius - abs(coefficient):
                chosen = index, other, int(coefficient > 0)
                break
        if chosen is not None:
            break
    return chosen


def _quadratic_reduce(poly: dict[int, int], budget: _Budget):
    trace = []
    if any(mask.bit_count() > 2 for mask in poly):
        return poly, trace
    while True:
        field: dict[int, int] = {}
        edges: dict[int, dict[int, int]] = {}
        for mask, coefficient in poly.items():
            budget.charge()
            if not mask:
                continue
            first = (mask & -mask).bit_length() - 1
            if mask.bit_count() == 1:
                field[first] = field.get(first, 0) + 2 * coefficient
                edges.setdefault(first, {})
            else:
                second = (mask ^ (1 << first)).bit_length() - 1
                field[first] = field.get(first, 0) + coefficient
                field[second] = field.get(second, 0) + coefficient
                edges.setdefault(first, {})[second] = coefficient
                edges.setdefault(second, {})[first] = coefficient
        chosen = _quadratic_choice(field, edges)
        if chosen is None:
            return poly, trace
        index, other, value = chosen
        budget.charge(len(poly))
        poly = _substitute(poly, index, other, value)
        trace.append(chosen)


def _bits(mask: int) -> tuple[int, ...]:
    result = []
    while mask:
        bit = mask & -mask
        result.append(bit.bit_length() - 1)
        mask ^= bit
    return tuple(result)


def solve_polynomial(poly: dict[int, int], n: int, *, budget: _Budget | None = None):
    """Return the exact minimum and witness, or raise ``_Decline`` at a cap.

    A monomial key is a bitmask of its variables; costs are arbitrary exact
    integers. This internal kernel has no side-constraint or bound authority.
    """
    budget = budget or _Budget()
    if not 0 <= n <= _MAX_VARIABLES or any(mask < 0 or mask >> n for mask in poly):
        raise _Decline("invalid variable index")
    poly = {mask: value for mask, value in poly.items() if value}
    for coefficient in poly.values():
        _check_bits(coefficient)
    if any(mask.bit_count() > _MAX_FRONTIER + 1 for mask in poly):
        raise _Decline("frontier limit")
    source = dict(poly)
    poly, reductions = _quadratic_reduce(poly, budget)
    constant = poly.pop(0, 0)
    # Each factor is (ordered scope, complete table). A monomial's table has
    # one nonzero entry, so retain its compact form until its bucket is used.
    factors = []
    for mask, coefficient in poly.items():
        budget.charge(mask.bit_count())
        factors.append((_bits(mask), coefficient))
    trace = []
    cells = 0
    max_frontier = 0
    while factors:
        adjacency: dict[int, set[int]] = {}
        for scope, _ in factors:
            budget.charge(len(scope) ** 2)
            for index in scope:
                adjacency.setdefault(index, set()).update(j for j in scope if j != index)
        # Minimum degree is deterministic, cheap and respects a sparse chain.
        index = min(adjacency, key=lambda i: (len(adjacency[i]), i))
        neighbors = tuple(sorted(adjacency[index]))
        width = len(neighbors)
        if width > _MAX_FRONTIER:
            raise _Decline("frontier limit")
        size = 1 << width
        cells += size
        if cells > _MAX_CELLS:
            raise _Decline("table storage limit")
        max_frontier = max(max_frontier, width)
        local = {variable: bit for bit, variable in enumerate(neighbors)}
        selected, remaining = [], []
        for scope, values in factors:
            if index in scope:
                selected.append((scope, values))
            else:
                remaining.append((scope, values))
        # Convert every factor to two tables on the common live frontier.
        # Gray-code traversal updates one projected bit per step.
        terms = []
        for scope, values in selected:
            projections = [(local[v], bit) for bit, v in enumerate(scope) if v != index]
            pivot = scope.index(index)
            terms.append((values, projections, pivot, len(scope)))
        table = [0] * size
        choices = bytearray(size)
        projected = [0] * len(terms)
        last_gray = 0
        for step in range(size):
            budget.charge(len(terms))
            gray = step ^ (step >> 1)
            changed = gray ^ last_gray
            if changed:
                changed_bit = changed.bit_length() - 1
                for term_index, (_, projections, _, _) in enumerate(terms):
                    for original_bit, factor_bit in projections:
                        if original_bit == changed_bit:
                            projected[term_index] ^= 1 << factor_bit
                            break
            costs = [0, 0]
            for term_index, (values, _, pivot, degree) in enumerate(terms):
                base = projected[term_index]
                if type(values) is int:
                    full = (1 << degree) - 1
                    if base == full:
                        costs[0] += values
                    if base | (1 << pivot) == full:
                        costs[1] += values
                else:
                    costs[0] += values[base]
                    costs[1] += values[base | (1 << pivot)]
            choose = int(costs[1] < costs[0])
            choices[gray] = choose
            table[gray] = costs[choose]
            _check_bits(table[gray])
            last_gray = gray
        trace.append((index, neighbors, choices))
        if neighbors:
            remaining.append((neighbors, table))
        else:
            constant += table[0]
            _check_bits(constant)
        factors = remaining
    assignment = 0
    for index, neighbors, choices in reversed(trace):
        state = sum(((assignment >> variable) & 1) << bit for bit, variable in enumerate(neighbors))
        assignment |= int(choices[state]) << index
    for index, other, value in reversed(reductions):
        bit = value if other is None else ((assignment >> other) & 1) ^ value
        assignment |= bit << index
    actual = sum(coefficient for mask, coefficient in source.items() if assignment & mask == mask)
    if actual != constant:
        raise RuntimeError("Boolean exact traceback disagrees with source")
    return (
        constant,
        assignment,
        {
            "boolean_exact/reductions": len(reductions),
            "boolean_exact/eliminations": len(trace),
            "boolean_exact/frontier": max_frontier,
            "boolean_exact/cells": cells,
            "boolean_exact/work": budget.work,
        },
    )


def _evaluate(poly, assignment, budget: _Budget, *, omit: int | None = None):
    value = Fraction(0)
    for mask, coefficient in poly.items():
        budget.charge()
        if mask != omit and assignment & mask == mask:
            value += coefficient
            _check_bits(value)
    return value


def _float_exact(value: Fraction) -> float:
    result = float(value)
    if not math.isfinite(result) or Fraction(result) != value:
        raise _Decline("witness value is not exactly representable")
    return result


def _proved_result(published, packed, started, route, stats, gap_tolerance, abs_gap_tolerance):
    """Both exact routes can return before the ordinary solve stamps the gap."""
    from discopt.solver import _gap_criterion, _resolve_abs_gap_tolerance
    from discopt.solvers._gap import reported_gap

    objective, bound = published
    tolerances = float(gap_tolerance), _resolve_abs_gap_tolerance(abs_gap_tolerance)
    stats["gap_criterion"] = _gap_criterion(max(published), min(published), *tolerances)
    result = SolveResult(
        status="optimal",
        objective=objective,
        bound=bound,
        gap=reported_gap(objective, bound, abs_tol=tolerances[1]),
        x=packed,
        wall_time=time.perf_counter() - started,
        node_count=0,
        gap_certified=True,
        bound_valid=True,
        bound_source="exact_search",
        algorithm_route=route,
        solver_stats=stats,
        termination="gap",
    )
    result._judged_gap_tolerances = tolerances
    return result


def try_solve_boolean(
    model: Model,
    *,
    deadline: float | None = None,
    emit_marker=True,
    activity=None,
    gap_tolerance: float = 1e-4,
    abs_gap_tolerance: float | None = None,
    starts=(),
) -> SolveResult | None:
    """Try a complete source-checked Boolean solve without changing ``model``.

    The caller's gap tolerances and start points decide publication as a
    proved optimum (:func:`discopt.solvers._publication.exact_optimum`).
    Prints the feature's marker line: applicable means the source was admitted,
    acted means a verified result is returned.
    """
    started = time.perf_counter()
    admitted: list[bool] = []
    result = None
    try:
        result = _try_solve_boolean(
            model, deadline, admitted, gap_tolerance, abs_gap_tolerance, starts
        )
        return result
    finally:
        if activity is not None:
            activity["applicable"] = bool(admitted) or activity.get("applicable", False)
        if emit_marker:
            feature_marker(
                "boolean-exact",
                applicable=admitted,
                acted=result is not None,
                seconds=time.perf_counter() - started,
            )


def _try_solve_boolean(
    model: Model,
    deadline: float | None,
    admitted: list[bool],
    gap_tolerance: float,
    abs_gap_tolerance: float | None,
    starts,
) -> SolveResult | None:
    """The attempt itself. Appends to ``admitted`` once the source is captured.

    Supports scalar polynomial syntax and scalar indices into variable arrays;
    an optional free continuous objective variable must occur linearly in the
    objective and in its sole defining equality or binding one-sided row.
    Builder-only rows/objectives and logical constraints are deliberately refused.
    """
    started = time.perf_counter()
    if deadline is not None and started >= deadline:
        return None
    budget = _Budget(deadline)
    try:
        if not _algebraic_source(model, budget):
            return None
        source = _Source(model, budget)
        objective = source.polynomial(model._objective.expression)
        rows = [(source.polynomial(row.body), row.sense) for row in model._constraints]
        admitted.append(True)
        sign = -1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1
        aux_value = None
        if source.auxiliary is not None:
            bit = 1 << source.auxiliary
            if len(rows) != 1 or any(mask not in (0, bit) for mask in objective):
                raise _Decline("objective-variable source")
            cost = objective.get(bit, 0)
            row, sense = rows[0]
            coefficient = row.get(bit, 0)
            if not cost or not coefficient or any(mask & bit and mask != bit for mask in row):
                raise _Decline("nonlinear objective variable")
            derivative = sign * cost / coefficient
            _check_bits(derivative)
            if (
                sense not in ("==", "<=", ">=")
                or (sense == "<=" and derivative >= 0)
                or (sense == ">=" and derivative <= 0)
            ):
                raise _Decline("nonbinding objective row")
            budget.charge(len(row))
            rest = {mask: value for mask, value in row.items() if mask != bit}
            aux_value = rest, coefficient
            factor = -cost / coefficient
            reduced = {}
            for mask, value in rest.items():
                budget.charge()
                _add(reduced, mask, factor * value)
            _add(reduced, 0, objective.get(0, 0))
        else:
            reduced = objective
        if not any(mask.bit_count() >= 2 for mask in reduced):
            raise _Decline("linear objective")
        denominator = 1
        for coefficient in reduced.values():
            budget.charge()
            denominator = math.lcm(denominator, coefficient.denominator)
            _check_bits(denominator)
        scaled = {}
        for mask, value in reduced.items():
            budget.charge()
            coefficient = int(value * denominator) * sign
            _check_bits(coefficient)
            scaled[mask] = coefficient
        minimum, assignment, stats = solve_polynomial(scaled, len(source.variables), budget=budget)
        for index, value in source.fixed.items():
            assignment |= value << index
        values = [Fraction((assignment >> i) & 1) for i in range(len(source.variables))]
        if aux_value is not None:
            rest, coefficient = aux_value
            values[source.auxiliary] = -_evaluate(rest, assignment, budget) / coefficient
            _check_bits(values[source.auxiliary])
        # A complete unconstrained optimum is a lower bound for any side rows.
        # Publish only when THIS attainer satisfies every exact original row.
        for row, sense in rows:
            if source.auxiliary is None:
                residual = _evaluate(row, assignment, budget)
            else:
                bit = 1 << source.auxiliary
                residual = _evaluate(row, assignment, budget, omit=bit)
                term = row.get(bit, 0) * values[source.auxiliary]
                _check_bits(term)
                residual += term
                _check_bits(residual)
            if (
                (sense == "==" and residual != 0)
                or (sense == "<=" and residual > 0)
                or (sense == ">=" and residual < 0)
                or sense not in ("==", "<=", ">=")
            ):
                raise _Decline("unconstrained attainer violates a source row")
        objective_value = Fraction(sign * minimum, denominator)
        objective_float = _float_exact(objective_value)
        if abs(objective_float) >= SENTINEL_THRESHOLD:
            raise _Decline("objective outside public bound range")
        packed = {}
        offset = 0
        for variable in model._variables:
            packed[variable.name] = np.array(
                [_float_exact(v) for v in values[offset : offset + variable.size]]
            ).reshape(variable.shape)
            offset += variable.size
        from discopt.solvers._publication import exact_optimum

        published = exact_optimum(
            model,
            [_float_exact(v) for v in values],
            objective_float,
            stored=(objective_value, objective_value),  # the floats equal the exact point
            gap_tolerance=gap_tolerance,
            abs_gap_tolerance=abs_gap_tolerance,
            starts=starts,
        )
        if published is None:
            raise _Decline("publication as a proved optimum")
        if deadline is not None and time.perf_counter() >= deadline:
            return None
        stats["boolean_exact/activated"] = 1
        stats["boolean_exact/terms"] = len(scaled)
        return _proved_result(
            published, packed, started, "exact-boolean", stats, gap_tolerance, abs_gap_tolerance
        )
    except _Decline:
        return None
