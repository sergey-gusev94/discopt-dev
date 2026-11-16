"""Declared-model adapter for tolerance-paid packing bounds.

Only Model.solve's guarded default path is admitted. The ordinary solver sees
its original rows; a verified floor is reported after its incumbent checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction as Q

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Model,
    ObjectiveSense,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

from ._layout_proof import (
    CAPTURE_WORK,
    CLOCK,
    MAX_WORK,
    RHO,
    Budget,
    Refuse,
    Row,
    Source,
    envelope,
    search,
)


@dataclass
class Analysis:
    applicable: bool = False
    floor: Q | None = None
    signature: tuple = ()
    work: int = 0
    seconds: float = 0.0
    calls: int = 0
    frontier: int = 0
    margin: Q | None = None
    reason: str = ""


def _number(x, budget):
    value = float(x)
    if not math.isfinite(value):
        raise Refuse("nonfinite stored number")
    return budget.number(Q(value))


def tolerances():
    from discopt.validation import feasibility as f

    # The comparison constants are binary64 numbers, not exact decimal literals.
    absolute = Q(math.nextafter(float(f.ABS_TOL), math.inf))
    relative = Q(math.nextafter(float(f.BOUND_REL_TOL), math.inf))
    integer = Q(math.nextafter(float(f.INT_TOL), math.inf))
    if not (0 < absolute < RHO and 0 < relative < RHO and 0 < integer < Q(1, 4)):
        raise Refuse("unsupported publication tolerances")
    return absolute, relative, integer


def capture(model, budget):
    """Capture scalar affine/reciprocal programs without materializing any rows."""
    if (
        type(model) is not Model
        or model._objective is None
        or model._objective.sense != ObjectiveSense.MINIMIZE
        or model._parameters
        or model._num_builder_constraint_rows()
        or getattr(model, "_builder_linear_objective", None) is not None
        or getattr(model, "_builder_quadratic_objective", None) is not None
        or any(
            getattr(model, k, None)
            for k in ("_complementarities", "_gdp_factory_disjunctions", "_gdp_factory_disjuncts")
        )
    ):
        raise Refuse("scalar declared algebraic scope")
    if len(model._variables) + len(model._constraints) > CAPTURE_WORK:
        raise Refuse("capture storage limit")
    variables = tuple(model._variables)
    indices = {id(v): i for i, v in enumerate(variables)}
    if len(indices) != len(variables) or len({v.name for v in variables}) != len(variables):
        raise Refuse("unique declared columns")
    bounds = []
    integers = set()
    for i, v in enumerate(variables):
        budget.charge()
        if type(v) is not Variable or v.shape != () or v.model is not model:
            raise Refuse("scalar variable identity")
        lo, hi = float(v.lb), float(v.ub)
        if math.isnan(lo) or math.isnan(hi) or lo > hi:
            raise Refuse("invalid bounds")
        bounds.append(
            (
                None if lo == -math.inf else _number(lo, budget),
                None if hi == math.inf else _number(hi, budget),
            )
        )
        if v.var_type in (VarType.INTEGER, VarType.BINARY):
            integers.add(i)
        elif v.var_type != VarType.CONTINUOUS:
            raise Refuse("variable type")
    if not integers:
        raise Refuse("integer pair encodings required")
    memo = {}
    visiting = set()

    # Each value is (constant, sparse linear, sparse reciprocal, leaf counts,
    # absolute distributed constant magnitude). Counts precede cancellation.
    def parse(node, depth=0):
        budget.charge()
        if depth > 128 or getattr(node, "shape", ()) != ():
            raise Refuse("expression depth or shape")
        key = id(node)
        if key in memo:
            return memo[key]
        if key in visiting:
            raise Refuse("cyclic expression")
        visiting.add(key)
        if type(node) is Constant:
            c = _number(node.value, budget)
            out = (c, {}, {}, {}, abs(c))
        elif type(node) is Variable:
            if key not in indices:
                raise Refuse("foreign variable")
            i = indices[key]
            out = (Q(0), {i: Q(1)}, {}, {i: 1}, Q(0))
        elif type(node) is UnaryOp and node.op in ("neg", "-"):
            a, lin, inv, cnt, mag = parse(node.operand, depth + 1)
            budget.charge(len(lin) + len(inv))
            out = (-a, {i: -c for i, c in lin.items()}, {i: -c for i, c in inv.items()}, cnt, mag)
        elif type(node) is SumOverExpression or (type(node) is BinaryOp and node.op in ("+", "-")):
            children = node.terms if type(node) is SumOverExpression else (node.left, node.right)
            a = Q(0)
            lin = {}
            inv = {}
            cnt = {}
            mag = Q(0)
            for j, child in enumerate(children):
                b, ll, ii, cc, mm = parse(child, depth + 1)
                sign = -1 if type(node) is BinaryOp and node.op == "-" and j == 1 else 1
                a += sign * b
                mag += mm
                for target, part in ((lin, ll), (inv, ii)):
                    for i, c in part.items():
                        budget.charge()
                        target[i] = budget.number(target.get(i, Q(0)) + sign * c)
                for i, n in cc.items():
                    budget.charge()
                    cnt[i] = cnt.get(i, 0) + n
            out = (
                a,
                {i: c for i, c in lin.items() if c},
                {i: c for i, c in inv.items() if c},
                cnt,
                mag,
            )
        elif type(node) is BinaryOp and node.op in ("*", "/"):
            left = parse(node.left, depth + 1)
            right = parse(node.right, depth + 1)
            left_const = not left[1] and not left[2] and not left[3]
            right_const = not right[1] and not right[2] and not right[3]
            if node.op == "/" and type(node.left) is Constant and type(node.right) is Variable:
                i = indices[id(node.right)]
                if left[4] != abs(left[0]):
                    raise Refuse("constant cancellation")
                out = (Q(0), {}, {i: left[0]}, {i: 1}, Q(0))
            else:
                if node.op == "/" and right_const and right[0] != 0:
                    factor = 1 / right[0]
                    part = left
                elif node.op == "*" and left_const:
                    factor = left[0]
                    part = right
                elif node.op == "*" and right_const:
                    factor = right[0]
                    part = left
                else:
                    raise Refuse("affine or literal reciprocal required")
                if (left_const and left[4] != abs(left[0])) or (
                    right_const and right[4] != abs(right[0])
                ):
                    raise Refuse("constant cancellation")
                a, lin, inv, cnt, mag = part
                if factor not in (Q(-1), Q(1)) and (
                    a or inv or any(c not in (Q(-1), Q(1)) for c in lin.values())
                ):
                    raise Refuse("nested scaling program")
                budget.charge(len(lin) + len(inv) + 1)
                out = (
                    budget.number(a * factor),
                    {i: budget.number(c * factor) for i, c in lin.items()},
                    {i: budget.number(c * factor) for i, c in inv.items()},
                    cnt,
                    mag * abs(factor),
                )
        else:
            raise Refuse("unsupported stored expression")
        visiting.remove(key)
        memo[key] = out
        return out

    rows = []
    areas = []
    for con in model._constraints:
        budget.charge()
        if type(con) is not Constraint or con.sense not in ("<=", ">=", "=="):
            raise Refuse("scalar algebraic rows required")
        constant, lin, inv, counts, mag = parse(con.body)
        if any(n > 1 for n in counts.values()) or mag != abs(constant):
            raise Refuse("repeated columns or constant cancellation")
        rhs = _number(con.rhs, budget) - constant
        if inv:
            if con.sense != "<=" or rhs != 0 or len(inv) != 1 or len(lin) != 1:
                raise Refuse("one reciprocal area row")
            w, a = next(iter(inv.items()))
            h, c = next(iter(lin.items()))
            if a <= 0 or c != -1 or w == h:
                raise Refuse("positive reciprocal area")
            areas.append((w, h, a))
        else:
            if con.sense in ("<=", "=="):
                rows.append(Row(tuple(sorted(lin.items())), rhs))
            if con.sense in (">=", "=="):
                rows.append(Row(tuple((i, -c) for i, c in sorted(lin.items())), -rhs))
    constant, linear, inv, counts, mag = parse(model._objective.expression)
    if constant or inv or not linear or any(c <= 0 for c in linear.values()):
        raise Refuse("zero-offset positive linear distance objective")
    # Its native evaluation must be a positive weighted sum, not algebraic cancellation.
    objective_ops = 0

    def positive(node):
        nonlocal objective_ops
        objective_ops += 1
        budget.charge()
        if objective_ops > 128:
            raise Refuse("objective rounding program limit")
        if type(node) is Constant:
            return _number(node.value, budget) >= 0
        if type(node) is Variable:
            return id(node) in indices
        if type(node) is SumOverExpression:
            return all(positive(c) for c in node.terms)
        if type(node) is BinaryOp:
            if node.op == "+":
                return positive(node.left) and positive(node.right)
            if node.op == "-" and type(node.right) is Constant and float(node.right.value) == 0:
                return positive(node.left)
            if node.op == "*":
                return (
                    type(node.left) is Constant
                    and float(node.left.value) > 0
                    and type(node.right) is Variable
                ) or (
                    type(node.right) is Constant
                    and float(node.right.value) > 0
                    and type(node.left) is Variable
                )
        return False

    if not positive(model._objective.expression):
        raise Refuse("objective evaluation program")
    if not areas:
        raise Refuse("no reciprocal rooms")
    return Source(
        tuple(bounds), frozenset(integers), tuple(rows), tuple(areas), tuple(sorted(linear.items()))
    )


def fingerprint(model, budget):
    """Check the frozen source programs without repeating symbolic expansion."""
    variables = tuple(
        (id(v), v.name, v.var_type, v.shape, float(v.lb), float(v.ub)) for v in model._variables
    )
    rows = tuple((id(c), id(c.body), c.sense, float(c.rhs)) for c in model._constraints)
    pending = [model._objective.expression] + [c.body for c in model._constraints]
    seen = set()
    nodes = []
    while pending:
        budget.charge()
        node = pending.pop()
        key = id(node)
        if key in seen:
            continue
        seen.add(key)
        if type(node) is Constant:
            part = (key, "constant", float(node.value))
            children = ()
        elif type(node) is Variable:
            part = (key, "variable")
            children = ()
        elif type(node) is BinaryOp:
            part = (key, node.op, id(node.left), id(node.right))
            children = (node.left, node.right)
        elif type(node) is UnaryOp:
            part = (key, node.op, id(node.operand))
            children = (node.operand,)
        elif type(node) is SumOverExpression:
            part = (key, "sum", tuple(id(c) for c in node.terms))
            children = node.terms
        else:
            raise Refuse("source program changed")
        budget.charge(len(children))
        pending.extend(children)
        nodes.append(part)
    return (
        variables,
        rows,
        model._objective.sense,
        id(model._objective.expression),
        tuple(nodes),
        tolerances(),
    )


def analyze(model, seconds=5.0, limit=MAX_WORK):
    started = CLOCK()
    report = Analysis()
    budget = Budget(started + max(0.0, min(5.0, seconds)), limit)
    try:
        absolute, relative, eta = tolerances()
        budget.limit = min(limit, CAPTURE_WORK)
        source = capture(model, budget)
        budget.limit = limit
        if budget.work > CAPTURE_WORK:
            raise Refuse("capture work")
        env = envelope(source, eta, budget)
        report.applicable = True
        report.signature = fingerprint(model, budget)
        report.margin = env.margin
        lower, calls, frontier = search(env, budget)
        old = getattr(model, "_last_solve_result", None)
        if (
            old is not None
            and old.objective is not None
            and math.isfinite(float(old.objective))
            and Q(float(old.objective)) < lower
        ):
            raise Refuse("incumbent below the certificate")
        if lower <= -env.distance_loss:
            raise Refuse("no nontrivial floor")
        report.floor = lower
        report.calls = calls
        report.frontier = frontier
    except (Refuse, MemoryError, OverflowError, ValueError) as exc:
        report.reason = str(exc)
    report.work = budget.work
    report.seconds = max(0.0, CLOCK() - started)
    return report


def downward(value):
    f = float(value)
    if not math.isfinite(f):
        raise Refuse("nonfinite objective conversion")
    return math.nextafter(f, -math.inf) if Q(f) > value else f
