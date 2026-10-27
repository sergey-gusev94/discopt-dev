"""Exact bounded binary optimization retaining one signed resource total.

Terms are charged when their last variable is introduced.  Forgotten variables
cannot affect a future term, but their resource contributions stay in the table.
An exhausted allowance declines the whole attempt; it yields no partial bound.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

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

_MAX_WORK = 4_000_000
_MAX_TERMS = 4096
_MAX_ABS_SUM = 1 << 46
_MAX_BYTES = 24 * 1024 * 1024
_INF = 1 << 62


class _Decline(Exception):
    pass


@dataclass
class _Budget:
    deadline: float | None = None
    work: int = 0

    def charge(self, amount=1):
        self.work += amount
        if self.work > _MAX_WORK:
            raise _Decline("work allowance")
        if self.deadline is not None and (self.work % 128 < amount):
            self.check()

    def check(self):
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise _Decline("deadline")


def _integer(value):
    value = float(value)
    if not math.isfinite(value) or not value.is_integer() or abs(value) >= _MAX_ABS_SUM:
        raise _Decline("literal integer range")
    return int(value)


def _put(poly, mask, value):
    value += poly.get(mask, 0)
    if abs(value) >= _MAX_ABS_SUM:
        raise _Decline("coefficient range")
    if value:
        poly[mask] = value
    else:
        poly.pop(mask, None)
    if len(poly) > _MAX_TERMS:
        raise _Decline("term storage")


class _Source:
    def __init__(self, model, budget):
        self.budget = budget
        self.columns = {}
        self.layouts = {}
        self.variables = []
        self.auxiliary = None
        binarycount = 0
        for var in model._variables:
            if (
                type(var) is not Variable
                or type(var.size) is not int
                or not 1 <= var.size <= 65
                or len(self.variables) + var.size > 65
            ):
                raise _Decline("declared column count")
            lower, upper = var.lb, var.ub
            if (
                type(lower) is not np.ndarray
                or type(upper) is not np.ndarray
                or lower.size != var.size
                or upper.size != var.size
                or lower.shape != var.shape
                or upper.shape != var.shape
                or lower.dtype.kind not in "fiu"
                or upper.dtype.kind not in "fiu"
            ):
                raise _Decline("declared bound layout")
            for element, (lo, hi) in enumerate(zip(np.ravel(lower), np.ravel(upper))):
                index = len(self.variables)
                if var.var_type in (VarType.BINARY, VarType.INTEGER) and lo == 0 and hi == 1:
                    binarycount += 1
                    if binarycount > 64:
                        raise _Decline("binary count")
                elif (
                    var.var_type is VarType.CONTINUOUS
                    and var.size == 1
                    and lo == -math.inf
                    and hi == math.inf
                    and self.auxiliary is None
                ):
                    self.auxiliary = index
                else:
                    raise _Decline("declared variable scope")
                self.columns[id(var), element] = index
                self.variables.append((var, element))
            self.layouts[id(var)] = (var.size, var.shape)
        if not self.variables or len(self.variables) - (self.auxiliary is not None) > 64:
            raise _Decline("binary count")

    def column(self, node):
        if type(node) is Variable and node.size == 1:
            key = id(node), 0
        elif type(node) is IndexExpression and type(node.base) is Variable:
            layout = self.layouts.get(id(node.base))
            if layout is None or (node.base.size, node.base.shape) != layout:
                raise _Decline("undeclared variable base")
            shape = layout[1]
            coordinates = node.index if type(node.index) is tuple else (node.index,)
            if len(coordinates) != len(shape):
                raise _Decline("full scalar index required")
            element = 0
            for coordinate, extent in zip(coordinates, shape):
                # NumPy advanced indices can allocate an enormous result even
                # for a tiny declared base. Accept only scalar integer syntax,
                # before any indexing; bool has different NumPy semantics.
                if type(coordinate) is not int and not isinstance(coordinate, np.integer):
                    raise _Decline("scalar integer index required")
                coordinate = int(coordinate)
                if coordinate < 0:
                    coordinate += extent
                if not 0 <= coordinate < extent:
                    raise _Decline("index outside declared shape")
                element = element * extent + coordinate
            key = id(node.base), element
        else:
            raise _Decline("scalar variable required")
        if key not in self.columns:
            raise _Decline("undeclared variable")
        return self.columns[key]

    def polynomial(self, root):
        # Postorder visits every operand before algebraic cancellation.  Exact
        # class tests exclude arbitrary custom expression evaluation semantics.
        cache = {}
        cachecells = 0
        active = set()
        pending = [(root, False)]
        while pending:
            self.budget.charge()
            if cachecells > 32768 or len(cache) > 32768:
                raise _Decline("cached source storage")
            node, done = pending.pop()
            key = id(node)
            if key in cache:
                continue
            kind = type(node)
            if not done:
                if key in active:
                    raise _Decline("cyclic source")
                if len(active) > 512 or len(pending) > 8192 or len(cache) > 32768:
                    raise _Decline("source storage")
                if kind is Constant:
                    if node.value.size != 1:
                        raise _Decline("scalar literal required")
                    cache[key] = {0: _integer(node.value.reshape(()))}
                    cachecells += 1
                    continue
                if kind in (Variable, IndexExpression):
                    cache[key] = {1 << self.column(node): 1}
                    cachecells += 1
                    continue
                if kind is UnaryOp and node.op == "neg":
                    children = [node.operand]
                elif kind is SumOverExpression:
                    children = node.terms
                elif kind is SumExpression and type(node.operand) is Variable:
                    var = node.operand
                    layout = self.layouts.get(id(var))
                    if layout is None or (var.size, var.shape) != layout:
                        raise _Decline("undeclared sum base")
                    if node.axis is not None or any(
                        (id(var), j) not in self.columns for j in range(var.size)
                    ):
                        raise _Decline("sum scope")
                    cache[key] = {1 << self.columns[id(var), j]: 1 for j in range(var.size)}
                    cachecells += var.size
                    continue
                elif kind is SumExpression and getattr(node.operand, "_shape", None) == ():
                    children = [node.operand]
                elif kind is BinaryOp and node.op in ("+", "-", "*", "**"):
                    if node.op == "**":
                        if type(node.right) is not Constant or node.right.value.size != 1:
                            raise _Decline("literal exponent required")
                        power = _integer(node.right.value.reshape(()))
                        if not 0 <= power <= 4:
                            raise _Decline("power range")
                    children = [node.left, node.right]
                else:
                    raise _Decline("polynomial grammar")
                self.budget.charge(len(children))
                if len(pending) + len(children) + 1 > 8192:
                    raise _Decline("source pending storage")
                active.add(key)
                pending.append((node, True))
                pending.extend((child, False) for child in reversed(children))
                continue
            active.remove(key)
            result = {}
            if kind is UnaryOp:
                children = [(cache[id(node.operand)], -1)]
            elif kind in (SumExpression, SumOverExpression):
                children = [
                    (cache[id(child)], 1)
                    for child in ([node.operand] if kind is SumExpression else node.terms)
                ]
            elif node.op in ("+", "-"):
                children = [
                    (cache[id(node.left)], 1),
                    (cache[id(node.right)], 1 if node.op == "+" else -1),
                ]
            else:
                factors = (
                    [cache[id(node.left)], cache[id(node.right)]]
                    if node.op == "*"
                    else [cache[id(node.left)]] * _integer(node.right.value.reshape(()))
                )
                result = {0: 1}
                for factor in factors:
                    product = {}
                    self.budget.charge(len(result) * len(factor))
                    for left, a in result.items():
                        for right, b in factor.items():
                            if self.auxiliary is not None and left & right & (1 << self.auxiliary):
                                raise _Decline("nonlinear carrier")
                            mask = left | right
                            if mask.bit_count() > 4:
                                raise _Decline("degree")
                            _put(product, mask, a * b)
                    result = product
                children = []
            for child, sign in children:
                self.budget.charge(len(child))
                for mask, value in child.items():
                    _put(result, mask, sign * value)
            if sum(abs(v) for v in result.values()) >= _MAX_ABS_SUM:
                raise _Decline("polynomial magnitude")
            cache[key] = result
            cachecells += len(result)
            if cachecells > 32768 or len(cache) > 32768:
                raise _Decline("cached term storage")
        return cache[id(root)]


def _evaluate(poly, witness):
    return sum(value for mask, value in poly.items() if witness & mask == mask)


def solve_count_polynomial(poly, weights, lower, upper, *, budget=None):
    """Return the exact constrained minimum and a packed original witness.

    Resource bounds apply only at the final table: signed prefix totals may
    leave the final interval and return to it.  An empty table proves infeasible.
    """
    budget = budget or _Budget()
    budget.check()
    n = len(weights)
    if not 1 <= n <= 64 or any(type(w) is not int for w in weights):
        raise _Decline("resource weights")
    if sum(abs(w) for w in weights) > 256 or not any(weights):
        raise _Decline("resource span")
    if type(lower) is not int or type(upper) is not int or lower > upper:
        raise _Decline("resource interval")
    if (
        len(poly) > _MAX_TERMS
        or any(
            type(mask) is not int
            or type(c) is not int
            or mask < 0
            or mask >> n
            or mask.bit_count() > 4
            for mask, c in poly.items()
        )
        or sum(abs(c) for c in poly.values()) >= _MAX_ABS_SUM
    ):
        raise _Decline("objective range")
    lastuse = list(range(n))
    stages = [[] for _ in weights]
    for mask, value in poly.items():
        budget.charge(n + 1)
        if mask:
            last = mask.bit_length() - 1
            stages[last].append((mask, value))
            for j in range(last):
                if mask & (1 << j):
                    lastuse[j] = max(lastuse[j], last)
    frontier = []
    plans = []
    prefixlo = prefixhi = 0
    estimate = 0
    width = 0
    for i, weight in enumerate(weights):
        newfrontier = [j for j in frontier + [i] if lastuse[j] > i]
        width = max(width, len(frontier), len(newfrontier))
        if width > 11:
            raise _Decline("separator width")
        size = 1 << len(frontier)
        newlo, newhi = prefixlo + min(0, weight), prefixhi + max(0, weight)
        estimate += (
            2 * size * (prefixhi - prefixlo + 1 + len(stages[i]) + len(newfrontier) + len(frontier))
        )
        bytes_ = (
            16 * (size * (prefixhi - prefixlo + 1) + (1 << len(newfrontier)) * (newhi - newlo + 1))
            + 32 * size
        )
        if estimate > _MAX_WORK or bytes_ > _MAX_BYTES:
            raise _Decline("DP allowance")
        plans.append((frontier, newfrontier, prefixlo, prefixhi, newlo, newhi))
        frontier, prefixlo, prefixhi = newfrontier, newlo, newhi
    budget.charge(estimate)
    costs = np.array([[poly.get(0, 0)]], dtype=np.int64)
    witnesses = np.zeros((1, 1), dtype=np.uint64)
    for i, plan in enumerate(plans):
        budget.check()
        old, new, lo, hi, newlo, newhi = plan
        nextcosts = np.full((1 << len(new), newhi - newlo + 1), _INF, dtype=np.int64)
        nextwitnesses = np.zeros(nextcosts.shape, dtype=np.uint64)
        for state in range(1 << len(old)):
            budget.check()
            bits = sum(((state >> p) & 1) << j for p, j in enumerate(old))
            for bit in (0, 1):
                joint = bits | (bit << i)
                dest = sum(((joint >> j) & 1) << p for p, j in enumerate(new))
                local = sum(c for mask, c in stages[i] if joint & mask == mask)
                shift = bit * weights[i]
                for col in range(hi - lo + 1):
                    if col % 128 == 0:
                        budget.check()
                    value = int(costs[state, col])
                    if value == _INF:
                        continue
                    target = lo + col + shift - newlo
                    candidate = value + local
                    if candidate < nextcosts[dest, target]:
                        nextcosts[dest, target] = candidate
                        nextwitnesses[dest, target] = int(witnesses[state, col]) | (bit << i)
        costs, witnesses = nextcosts, nextwitnesses
    first, last = max(lower, prefixlo), min(upper, prefixhi)
    if first > last:
        return None
    col = min(range(first - prefixlo, last - prefixlo + 1), key=lambda j: int(costs[0, j]))
    if costs[0, col] == _INF:
        return None
    minimum, witness = int(costs[0, col]), int(witnesses[0, col])
    total = sum(w for i, w in enumerate(weights) if witness & (1 << i))
    if not lower <= total <= upper or _evaluate(poly, witness) != minimum:
        raise RuntimeError("count-frontier witness replay disagrees")
    budget.check()
    return (
        minimum,
        witness,
        {"count_frontier/separator": width, "count_frontier/planned_ops": estimate},
    )


def try_solve_count_frontier(model: Model, *, deadline=None):
    """Recognize a complete original-source problem or leave it untouched."""
    from discopt.validation.feasibility import has_declared_logic, verify_point

    budget = _Budget(deadline)
    try:
        budget.check()
        if (
            model._objective is None
            or model._num_builder_constraint_rows()
            or model._builder_linear_objective is not None
            or model._builder_quadratic_objective is not None
            or model._complementarities
            or has_declared_logic(model)
            or not 1 <= len(model._constraints) <= 3
            or any(type(row) is not Constraint or row.rhs != 0 for row in model._constraints)
        ):
            return None
        source = _Source(model, budget)
        objective = source.polynomial(model._objective.expression)
        originalrows = [(source.polynomial(row.body), row.sense) for row in model._constraints]
        rows = list(originalrows)
        auxdata = None
        if source.auxiliary is not None:
            auxbit = 1 << source.auxiliary
            if (
                any(mask not in (0, auxbit) for mask in objective)
                or abs(objective.get(auxbit, 0)) != 1
            ):
                raise _Decline("unit objective carrier")
            candidates = [(i, row, sense) for i, (row, sense) in enumerate(rows) if auxbit in row]
            if len(candidates) != 1:
                raise _Decline("carrier row")
            index, row, sense = candidates[0]
            a = row[auxbit]
            sign = -1 if model._objective.sense is ObjectiveSense.MAXIMIZE else 1
            if abs(a) != 1 or any(mask & auxbit and mask != auxbit for mask in row):
                raise _Decline("carrier coefficient")
            derivative = sign * objective[auxbit] * a
            if (
                sense != "=="
                and not (sense == "<=" and derivative < 0)
                and not (sense == ">=" and derivative > 0)
            ):
                raise _Decline("carrier orientation")
            rest = {mask: c for mask, c in row.items() if mask != auxbit}
            auxdata = rest, a
            constant = objective.get(0, 0)
            objective = {mask: -objective[auxbit] * a * c for mask, c in rest.items()}
            _put(objective, 0, constant)
            rows.pop(index)
        if not 1 <= len(rows) <= 2 or any(mask.bit_count() > 1 for row, _ in rows for mask in row):
            raise _Decline("one linear resource required")
        binaries = [i for i in range(len(source.variables)) if i != source.auxiliary]
        remap = {old: new for new, old in enumerate(binaries)}

        def compact(poly):
            result = {}
            for mask, value in poly.items():
                budget.charge()
                newmask = sum(1 << new for old, new in remap.items() if mask & (1 << old))
                if source.auxiliary is not None and mask & (1 << source.auxiliary):
                    raise _Decline("resource carrier")
                result[newmask] = value
            return result

        canonical = None
        lower, upper = -256, 256
        for row, sense in rows:
            row = compact(row)
            weights = [row.get(1 << i, 0) for i in range(len(binaries))]
            divisor = math.gcd(*weights)
            if not divisor:
                raise _Decline("empty resource")
            # Primitive row normalization preserves exactly the same integer
            # totals; bounds are rounded inward using integer arithmetic.
            direction = 1 if next(w for w in weights if w) > 0 else -1
            primitive = [direction * w // divisor for w in weights]
            if canonical is not None and primitive != canonical:
                raise _Decline("independent resource rows")
            canonical = primitive
            rhs = -row.get(0, 0)
            if direction < 0:
                rhs = -rhs
                sense = {"<=": ">=", ">=": "<=", "==": "=="}.get(sense)
            if sense in ("<=", "=="):
                upper = min(upper, rhs // divisor)
            if sense in (">=", "=="):
                lower = max(lower, -((-rhs) // divisor))
            if sense not in ("<=", ">=", "=="):
                raise _Decline("resource sense")
        if lower > upper:
            raise _Decline("inconsistent resource sides")
        sign = -1 if model._objective.sense is ObjectiveSense.MAXIMIZE else 1
        poly = {mask: sign * c for mask, c in compact(objective).items()}
        if not any(mask.bit_count() >= 2 for mask in poly):
            raise _Decline("nonlinear objective required")
        answer = solve_count_polynomial(poly, canonical, lower, upper, budget=budget)
        if answer is None:
            # No infeasibility publication: the ordinary solver retains its
            # usual result contract, while completed feasible proofs use this path.
            return None
        minimum, witness, stats = answer
        values = [0] * len(source.variables)
        for new, old in enumerate(binaries):
            values[old] = (witness >> new) & 1
        originalmask = sum(value << i for i, value in enumerate(values))
        if auxdata is not None:
            rest, a = auxdata
            values[source.auxiliary] = -a * _evaluate(rest, originalmask)
        for row, sense in originalrows:
            residual = 0
            for mask, c in row.items():
                budget.charge(len(values) + 1)
                product = c
                for i in range(len(values)):
                    if mask & (1 << i):
                        product *= values[i]
                residual += product
            if (
                (sense == "==" and residual != 0)
                or (sense == "<=" and residual > 0)
                or (sense == ">=" and residual < 0)
            ):
                raise _Decline("original row replay")
        flat = np.array(values, dtype=float)
        checked = verify_point(model, flat, with_objective=True)
        expected = sign * minimum
        if not checked.ok or checked.objective != expected:
            raise _Decline("original point/reporting guard")
        budget.check()
        packed = {}
        for i, (var, _) in enumerate(source.variables):
            if var.name not in packed:
                packed[var.name] = np.empty(var.shape)
            packed[var.name].reshape(-1)[source.variables[i][1]] = values[i]
        stats["count_frontier/activated"] = 1
        return SolveResult(
            status="optimal",
            objective=float(expected),
            bound=float(expected),
            gap=0.0,
            x=packed,
            node_count=0,
            gap_certified=True,
            bound_valid=True,
            bound_source="exact_search",
            algorithm_route="count-frontier",
            solver_stats=stats,
            termination="gap",
        )
    except _Decline:
        return None
