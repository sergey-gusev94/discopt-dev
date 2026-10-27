"""Bounded exact quadratic optimization on one binary cardinality slice.

The optional solver owns the complete original model. It refuses unsupported
semantics and never modifies a model on either success or refusal.
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from discopt.constants import SENTINEL_THRESHOLD
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    IndexExpression,
    MatMulExpression,
    Model,
    ObjectiveSense,
    SolveResult,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

_MAX_COLUMNS = 121
_MAX_COVER = 10
_MAX_WORK = 3_000_000
_MAX_TERMS = 8192
_MAX_CELLS = 16384
_MAX_BITS = 512
logger = logging.getLogger(__name__)


class Decline(Exception):
    """The optional exact route has insufficient authority or budget."""


class Budget:
    def __init__(self, deadline=math.inf, limit=_MAX_WORK):
        self.deadline = deadline
        self.limit = limit
        self.used = 0
        self.next_clock = 0

    def tick(self, amount=1):
        self.used += amount
        if self.used > self.limit:
            raise Decline("work limit")
        if self.used >= self.next_clock:
            self.next_clock = self.used + 256
            if time.perf_counter() >= self.deadline:
                raise Decline("deadline")

    def finish(self):
        if time.perf_counter() >= self.deadline:
            raise Decline("deadline")


def _bounded(value):
    if value.numerator.bit_length() + value.denominator.bit_length() > _MAX_BITS:
        raise Decline("coefficient size")
    return value


def _scalar(poly):
    result = np.empty((), dtype=object)
    result[()] = poly
    return result


class Quadratic:
    """Closed polynomial grammar with bounded iterative DAG evaluation.

    Array operations retain the modeling layer's broadcasting and indexing.
    Every operand is audited even under multiplication or exponentiation by
    zero. Cached polynomials are immutable, so cache reads require no copying.
    """

    def __init__(self, variables, auxiliary, budget):
        self.budget = budget
        self.auxiliary = auxiliary
        self.values = {}
        self.cells = 0
        self.terms = 0
        self.variables = {}
        offset = 0
        for variable in variables:
            value = np.empty(variable.shape, dtype=object)
            for local in range(variable.size):
                value.flat[local] = {1 << (offset + local): Fraction(1)}
            self.variables[id(variable)] = value
            offset += variable.size

    def add(self, first, second, scale=1):
        self.budget.tick(len(first) + len(second) + 1)
        result = dict(first)
        for mask, coefficient in second.items():
            value = _bounded(result.get(mask, Fraction(0)) + scale * coefficient)
            if value:
                result[mask] = value
            else:
                result.pop(mask, None)
        if len(result) > _MAX_TERMS:
            raise Decline("polynomial size")
        return result

    def multiply(self, first, second):
        self.budget.tick(len(first) * len(second) + 1)
        result = {}
        for a, x in first.items():
            for b, y in second.items():
                mask = a | b
                if mask.bit_count() > 2 or (
                    self.auxiliary is not None and mask & (1 << self.auxiliary) and a and b
                ):
                    raise Decline("nonquadratic or nonlinear objective carrier")
                value = _bounded(result.get(mask, Fraction(0)) + x * y)
                if value:
                    result[mask] = value
                else:
                    result.pop(mask, None)
        if len(result) > _MAX_TERMS:
            raise Decline("polynomial size")
        return result

    def elementwise(self, first, second, operation):
        shape = np.broadcast_shapes(first.shape, second.shape)
        if math.prod(shape) > _MAX_CELLS:
            raise Decline("array size")
        first, second = np.broadcast_arrays(first, second)
        result = np.empty(shape, dtype=object)
        for index in np.ndindex(shape):
            result[index] = operation(first[index], second[index])
        return result

    def children(self, expression):
        kind = type(expression)
        if kind in (Variable, Constant):
            return ()
        if kind is BinaryOp and expression.op in ("+", "-", "*", "/", "**"):
            if expression.op in ("/", "**") and type(expression.right) is not Constant:
                raise Decline("literal scalar denominator or power required")
            return (expression.left, expression.right)
        if kind is MatMulExpression:
            return (expression.left, expression.right)
        if kind is UnaryOp and expression.op in ("neg", "-"):
            return (expression.operand,)
        if kind in (SumExpression,):
            return (expression.operand,)
        if kind is IndexExpression:
            pending = [expression.index]
            while pending:
                index = pending.pop()
                if index is None or index is Ellipsis or isinstance(index, (int, np.integer)):
                    continue
                if isinstance(index, tuple) and len(index) <= 2:
                    pending.extend(index)
                elif isinstance(index, slice) and all(
                    part is None or isinstance(part, (int, np.integer))
                    for part in (index.start, index.stop, index.step)
                ):
                    continue
                else:
                    raise Decline("unsupported index")
            return (expression.base,)
        if kind is SumOverExpression:
            return expression.terms
        raise Decline("unsupported expression or domain")

    def parse(self, root):
        pending = [(root, False)]
        active = set()
        while pending:
            self.budget.tick()
            expression, ready = pending.pop()
            key = id(expression)
            if key in self.values:
                continue
            if not ready:
                if key in active or len(active) > 256 or len(self.values) > 50000:
                    raise Decline("cyclic, deep, or large expression")
                children = self.children(expression)
                if len(children) > 50000 or len(pending) + len(children) > 50000:
                    raise Decline("expression fanout")
                active.add(key)
                pending.append((expression, True))
                pending.extend((child, False) for child in reversed(children))
                continue
            active.remove(key)
            kind = type(expression)
            if kind is Variable:
                if key not in self.variables:
                    raise Decline("foreign variable")
                value = self.variables[key]
            elif kind is Constant:
                data = np.asarray(expression.value)
                if data.dtype.kind not in "biuf" or data.size > _MAX_CELLS:
                    raise Decline("constant array")
                value = np.empty(data.shape, dtype=object)
                for index in np.ndindex(data.shape):
                    number = float(data[index])
                    if not math.isfinite(number):
                        raise Decline("nonfinite constant")
                    coefficient = _bounded(Fraction(number))
                    value[index] = {0: coefficient} if coefficient else {}
            elif kind is IndexExpression:
                value = np.asarray(self.values[id(expression.base)][expression.index], dtype=object)
                if value.shape == () and isinstance(value.item(), dict):
                    value = _scalar(value.item())
            elif kind is UnaryOp:
                value = self.elementwise(
                    _scalar({}),
                    self.values[id(expression.operand)],
                    lambda a, b: self.add(a, b, -1),
                )
            elif kind in (SumExpression, SumOverExpression):
                if kind is SumExpression:
                    source = self.values[id(expression.operand)]
                    if expression.axis is not None:
                        raise Decline("only complete sums supported")
                    terms = source.flat
                else:
                    terms = []
                    for child in expression.terms:
                        child_value = self.values[id(child)]
                        if child_value.shape != ():
                            raise Decline("scalar indexed sum required")
                        terms.append(child_value.item())
                total = {}
                for term in terms:
                    total = self.add(total, term)
                value = _scalar(total)
            elif kind is MatMulExpression:
                left, right = self.values[id(expression.left)], self.values[id(expression.right)]
                if left.ndim not in (1, 2) or right.ndim not in (1, 2):
                    raise Decline("vector or matrix product required")
                matrix_left = left.reshape(1, -1) if left.ndim == 1 else left
                matrix_right = right.reshape(-1, 1) if right.ndim == 1 else right
                if matrix_left.shape[1] != matrix_right.shape[0]:
                    raise Decline("matrix dimensions")
                shape = (matrix_left.shape[0], matrix_right.shape[1])
                if math.prod(shape) > _MAX_CELLS:
                    raise Decline("matrix size")
                value = np.empty(shape, dtype=object)
                for i, j in np.ndindex(shape):
                    total = {}
                    for k in range(matrix_left.shape[1]):
                        total = self.add(
                            total, self.multiply(matrix_left[i, k], matrix_right[k, j])
                        )
                    value[i, j] = total
                if left.ndim == right.ndim == 1:
                    value = value.reshape(())
                elif left.ndim == 1 or right.ndim == 1:
                    value = value.reshape(-1)
            else:
                first, second = self.values[id(expression.left)], self.values[id(expression.right)]
                operation = expression.op
                if operation == "+":
                    value = self.elementwise(first, second, self.add)
                elif operation == "-":
                    value = self.elementwise(first, second, lambda a, b: self.add(a, b, -1))
                elif operation == "*":
                    value = self.elementwise(first, second, self.multiply)
                else:
                    if second.shape != () or any(second.item().keys() - {0}):
                        raise Decline("scalar constant operand")
                    number = second.item().get(0, Fraction(0))
                    if operation == "/":
                        if not number:
                            raise Decline("zero denominator")
                        value = self.elementwise(first, _scalar({0: 1 / number}), self.multiply)
                    elif number == 0:
                        value = self.elementwise(first, _scalar({0: Fraction(1)}), lambda a, b: b)
                    elif number == 1:
                        value = first
                    elif number == 2:
                        value = self.elementwise(first, first, self.multiply)
                    else:
                        raise Decline("powers zero, one, or two required")
            self.cells += value.size
            self.terms += sum(len(poly) for poly in value.flat)
            if self.cells > 100000 or self.terms > 150000:
                raise Decline("cached expression storage")
            self.values[key] = value
        result = self.values[id(root)]
        if result.shape != ():
            raise Decline("scalar objective and rows required")
        return result.item()


def _cover(edges, remaining, budget):
    """Complete bounded vertex-cover search with a matching lower bound."""
    budget.tick(len(edges) + 1)
    if not edges:
        return ()
    if not remaining:
        return None
    matched = set()
    degrees = {}
    for first, second in edges:
        degrees[first] = degrees.get(first, 0) + 1
        degrees[second] = degrees.get(second, 0) + 1
        if first not in matched and second not in matched:
            matched.update((first, second))
            if len(matched) // 2 > remaining:
                return None
    first, second = edges[0]
    for vertex in sorted((first, second), key=lambda v: (-degrees[v], v)):
        reduced = tuple(edge for edge in edges if vertex not in edge)
        found = _cover(reduced, remaining - 1, budget)
        if found is not None:
            return (vertex, *found)
    return None


@dataclass(frozen=True)
class Optimum:
    value: int
    assignment: tuple[int, ...]
    cover: tuple[int, ...]


def minimize(linear, pairs, constant, count, budget):
    """Minimize an integer quadratic on the complete binary count slice."""
    n = len(linear)
    if not 2 <= n <= 120 or not 0 <= count <= n:
        raise Decline("binary count scope")

    def replay(point):
        return (
            constant
            + sum(a * point[i] for i, a in enumerate(linear))
            + sum(value * point[i] * point[j] for (i, j), value in pairs.items())
        )

    if count in (0, n):
        budget.tick(len(pairs) + n)
        point = (int(count == n),) * n
        budget.finish()
        return Optimum(replay(point), point, ())
    anchors = itertools.combinations(range(min(n, 13)), 3)
    # Sparse quadratics often need no weak-sum subtraction. Dense ones get
    # anchor proposals first, avoiding an unnecessarily large zero-gauge core.
    proposals = (
        itertools.chain((None,), anchors)
        if len(pairs) <= 2 * n
        else itertools.chain(anchors, (None,))
    )
    for anchors in proposals:
        budget.tick(n * n)
        potential = [0] * n
        if anchors is not None:
            a, b, c = anchors
            potential[a] = (
                pairs.get(tuple(sorted((a, b))), 0)
                + pairs.get(tuple(sorted((a, c))), 0)
                - pairs.get(tuple(sorted((b, c))), 0)
            )
            for i in range(n):
                if i != a:
                    potential[i] = 2 * pairs.get(tuple(sorted((a, i))), 0) - potential[a]
        residual = {}
        for i, j in itertools.combinations(range(n), 2):
            value = 2 * pairs.get((i, j), 0) - potential[i] - potential[j]
            if value:
                residual[i, j] = value
        budget.tick(len(residual) + 1)
        matching = set()
        for first, second in residual:
            if first not in matching and second not in matching:
                matching.update((first, second))
        lower = len(matching) // 2
        cover = None
        # Minimum cover among this proposal's admitted covers avoids spending
        # 2^10 assignments on a star that only needs one fixed coordinate.
        for size in range(lower, _MAX_COVER + 1):
            cover = _cover(tuple(residual), size, budget)
            if cover is not None:
                break
        if cover is None:
            continue
        independent = tuple(i for i in range(n) if i not in cover)
        adjusted = [2 * linear[i] + (count - 1) * potential[i] for i in range(n)]
        best = None
        for bits in itertools.product((0, 1), repeat=len(cover)):
            budget.tick(4 * len(residual) + n * (2 * len(cover) + n.bit_length() + 4))
            need = count - sum(bits)
            if not 0 <= need <= len(independent):
                continue
            chosen = dict(zip(cover, bits))
            cost = 2 * constant + sum(adjusted[i] * chosen[i] for i in cover)
            cost += sum(
                value * chosen[i] * chosen[j]
                for (i, j), value in residual.items()
                if i in chosen and j in chosen
            )
            scores = []
            for i in independent:
                score = adjusted[i] + sum(
                    residual.get(tuple(sorted((i, j))), 0) * chosen[j] for j in cover
                )
                scores.append((score, i))
            selected = sorted(scores)[:need]
            cost += sum(score for score, _ in selected)
            point = tuple(chosen.get(i, 0) for i in range(n))
            point = list(point)
            for _, i in selected:
                point[i] = 1
            if cost % 2:
                raise RuntimeError("cardinality source replay mismatch")
            candidate = (cost // 2, tuple(point))
            if best is None or candidate < best:
                best = candidate
        if best is None:
            raise RuntimeError("nonempty count slice lost by core enumeration")
        budget.tick(len(pairs) + n)
        if replay(best[1]) != best[0]:
            raise RuntimeError("cardinality source replay mismatch")
        budget.finish()
        return Optimum(best[0], best[1], tuple(cover))
    raise Decline("no bounded residual cover")


def _evaluate(polynomial, point):
    result = Fraction(0)
    for mask, coefficient in polynomial.items():
        value = coefficient
        while mask:
            bit = mask & -mask
            value *= point[bit.bit_length() - 1]
            mask ^= bit
        result += value
    return result


@dataclass
class Source:
    signature: tuple
    binary: tuple
    auxiliary: int | None
    count: int
    objective: dict
    minimized: dict
    rows: tuple
    sign: int


def _capture(model, budget):
    if (
        type(model) is not Model
        or model._objective is None
        or getattr(model._objective, "_is_placeholder", False)
    ):
        raise Decline("ordinary declared model required")
    if getattr(model, "_builder", None) is not None:
        raise Decline("builder model")
    if model._objective.sense not in (ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE):
        raise Decline("objective sense")
    for name in (
        "_builder_linear_blocks",
        "_builder_linear_objective",
        "_builder_quadratic_objective",
        "_complementarities",
        "_gdp_factory_disjunctions",
        "_gdp_factory_disjuncts",
        "_atan2_preconditions",
        "_piecewise_domains",
        "_ro_sign_preconditions",
    ):
        if getattr(model, name, None):
            raise Decline("additional source semantics")
    columns = sum(v.size for v in model._variables)
    if not 2 <= columns <= _MAX_COLUMNS or len(model._constraints) not in (1, 2):
        raise Decline("source dimensions")
    binary = []
    auxiliary = None
    layout = []
    offset = 0
    names = set()
    for variable in model._variables:
        if type(variable) is not Variable or variable.model is not model or variable.name in names:
            raise Decline("variable identity")
        names.add(variable.name)
        lb, ub = np.asarray(variable.lb), np.asarray(variable.ub)
        if (
            lb.shape != tuple(variable.shape)
            or ub.shape != tuple(variable.shape)
            or np.any(np.isnan(lb))
            or np.any(np.isnan(ub))
            or np.any(lb > ub)
        ):
            raise Decline("variable bounds")
        if (
            variable.var_type in (VarType.INTEGER, VarType.BINARY)
            and np.all(lb == 0)
            and np.all(ub == 1)
        ):
            binary.extend(range(offset, offset + variable.size))
        elif variable.var_type is VarType.CONTINUOUS and variable.size == 1 and auxiliary is None:
            auxiliary = offset
        else:
            raise Decline("full binary domains and sole scalar carrier required")
        layout.append(
            (
                id(variable),
                variable.name,
                variable.var_type.value,
                tuple(variable.shape),
                tuple(lb.reshape(-1)),
                tuple(ub.reshape(-1)),
            )
        )
        offset += variable.size
    if not 2 <= len(binary) <= 120 or len(model._constraints) != (1 if auxiliary is None else 2):
        raise Decline("complete source rows")
    parser = Quadratic(model._variables, auxiliary, budget)
    objective = parser.parse(model._objective.expression)
    sign = 1 if model._objective.sense is ObjectiveSense.MINIMIZE else -1
    rows = []
    cardinality = None
    remaining = None
    for row in model._constraints:
        if type(row) is not Constraint or row.rhs != 0 or row.sense not in ("==", "<=", ">="):
            raise Decline("normalized algebraic source rows required")
        polynomial = parser.parse(row.body)
        rows.append((polynomial, row.sense))
        coefficients = [polynomial.get(1 << i, Fraction(0)) for i in binary]
        if (
            row.sense == "=="
            and coefficients[0]
            and len(set(coefficients)) == 1
            and set(polynomial) <= {0, *(1 << i for i in binary)}
        ):
            count = -polynomial.get(0, Fraction(0)) / coefficients[0]
            if cardinality is not None or count.denominator != 1 or not 0 <= count <= len(binary):
                raise Decline("integer full-variable cardinality required")
            cardinality = int(count)
        elif remaining is None:
            remaining = (polynomial, row.sense)
        else:
            raise Decline("additional row")
    if cardinality is None:
        raise Decline("missing cardinality row")
    if auxiliary is None:
        minimized = {mask: sign * value for mask, value in objective.items()}
    else:
        carrier = objective.get(1 << auxiliary, Fraction(0))
        if carrier not in (-1, 1) or set(objective) - {0, 1 << auxiliary} or remaining is None:
            raise Decline("unit objective carrier required")
        polynomial, sense = remaining
        row_carrier = polynomial.get(1 << auxiliary, Fraction(0))
        if (
            row_carrier not in (-1, 1)
            or (sense == "<=" and sign * carrier * row_carrier > 0)
            or (sense == ">=" and sign * carrier * row_carrier < 0)
        ):
            raise Decline("finite improving epigraph side required")
        minimized = {
            mask: -sign * carrier * row_carrier * value
            for mask, value in polynomial.items()
            if mask != 1 << auxiliary
        }
        minimized[0] = minimized.get(0, 0) + sign * objective.get(0, 0)
    if any(mask & (1 << auxiliary) for mask in minimized) if auxiliary is not None else False:
        raise Decline("nonlinear carrier")
    budget.tick(columns + sum(len(poly) * max(1, len(poly).bit_length()) for poly, _ in rows))
    budget.tick(len(objective) * max(1, len(objective).bit_length()))
    signature = (
        tuple(layout),
        model._objective.sense.value,
        tuple(sorted(objective.items())),
        tuple(
            (id(row), row.sense, row.rhs, tuple(sorted(poly.items())))
            for row, (poly, _) in zip(model._constraints, rows)
        ),
    )
    return Source(
        signature, tuple(binary), auxiliary, cardinality, objective, minimized, tuple(rows), sign
    )


def solve_cardinality_core(model, *, started, deadline):
    """A complete checked original optimum, or ``None`` with the model untouched."""
    if (
        type(model) is not Model
        or not 1 <= len(model._constraints) <= 2
        or sum(v.size for v in model._variables) > _MAX_COLUMNS
    ):
        return None
    budget = Budget(deadline)
    try:
        source = _capture(model, budget)
        denominator = 1
        for value in source.minimized.values():
            if value.denominator & (value.denominator - 1):
                raise Decline("dyadic coefficients required")
            denominator = max(denominator, value.denominator)
        if denominator.bit_length() > 129:
            raise Decline("dyadic scale")
        normalized = {mask: int(value * denominator) for mask, value in source.minimized.items()}
        if sum(abs(value) for value in normalized.values()).bit_length() > 256:
            raise Decline("normalized magnitude")
        position = {column: i for i, column in enumerate(source.binary)}
        linear = [0] * len(source.binary)
        pairs = {}
        for mask, coefficient in normalized.items():
            support = [position[i] for i in source.binary if mask & (1 << i)]
            if len(support) == 1:
                linear[support[0]] = coefficient
            elif len(support) == 2:
                pairs[tuple(support)] = coefficient
        optimum = minimize(linear, pairs, normalized.get(0, 0), source.count, budget)
        point = [Fraction(0)] * sum(v.size for v in model._variables)
        for column, value in zip(source.binary, optimum.assignment):
            point[column] = Fraction(value)
        exact = Fraction(optimum.value, denominator)
        if source.auxiliary is not None:
            point[source.auxiliary] = (exact - source.sign * source.objective.get(0, 0)) / (
                source.sign * source.objective[1 << source.auxiliary]
            )
        if _capture(model, budget).signature != source.signature:
            raise Decline("source changed")
        budget.tick(sum(len(poly) for poly, _ in source.rows) + len(source.objective))
        offset = 0
        for variable in model._variables:
            for lower, upper in zip(variable.lb.reshape(-1), variable.ub.reshape(-1)):
                if (math.isfinite(float(lower)) and point[offset] < Fraction(float(lower))) or (
                    math.isfinite(float(upper)) and point[offset] > Fraction(float(upper))
                ):
                    raise Decline("unrestricted attainer violates original box")
                offset += 1
        for polynomial, sense in source.rows:
            value = _evaluate(polynomial, point)
            if (
                (sense == "==" and value != 0)
                or (sense == "<=" and value > 0)
                or (sense == ">=" and value < 0)
            ):
                raise RuntimeError("original cardinality source witness rejected")
        if source.sign * _evaluate(source.objective, point) != exact:
            raise RuntimeError("original objective replay mismatch")
        floating = np.asarray([float(value) for value in point], dtype=float)
        if not all(
            math.isfinite(float(value)) and Fraction(float(value)) == value
            for value in (*point, exact)
        ):
            raise Decline("exact publication is not representable")
        from discopt.validation.feasibility import verify_point

        verdict = verify_point(model, floating, with_objective=True)
        if not verdict.ok or not math.isfinite(float(verdict.objective)):
            raise Decline("original numerical verification")
        original_value = source.sign * float(exact)
        if abs(original_value) >= SENTINEL_THRESHOLD:
            raise Decline("objective outside public bound range")
        if abs(float(verdict.objective) - original_value) > 1e-9 * max(1.0, abs(original_value)):
            raise Decline("numerical objective discrepancy")
        budget.finish()
        values = {}
        offset = 0
        for variable in model._variables:
            values[variable.name] = floating[offset : offset + variable.size].reshape(
                variable.shape
            )
            offset += variable.size
        wall = time.perf_counter() - started
        return SolveResult(
            status="optimal",
            objective=original_value,
            bound=original_value,
            gap=0.0,
            x=values,
            wall_time=wall,
            python_time=wall,
            node_count=0,
            bound_valid=True,
            gap_certified=True,
            bound_source="exact_search",
            termination="exhausted",
            algorithm_route="cardinality-core: exact weak-sum residual cover",
            solver_stats={
                "cardinality_core/solved": 1,
                "cardinality_core/cover": len(optimum.cover),
                "cardinality_core/work": budget.used,
            },
        )
    except (Decline, ArithmeticError, ValueError, TypeError, IndexError, KeyError) as exc:
        logger.debug("cardinality core declined: %s", exc)
        return None
