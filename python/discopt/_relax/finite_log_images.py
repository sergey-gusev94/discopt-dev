"""Bounded integer affine-log images, lowered to a conservative MILP.

Every original feasible integer point has a selector lift.  Table costs round
*down*, so a lower bound on this MILP remains a lower bound on the original
objective.  Incumbents and the final optimality gap are checked on the original
source; the table solver's rounded objective is never published as its value.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from fractions import Fraction

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    FunctionCall,
    Model,
    ObjectiveSense,
    SolveResult,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

Q = Fraction


class _Refusal(ValueError):
    """The source is outside this deliberately small exact grammar."""


@dataclass(frozen=True)
class _Table:
    weight: Q
    argument: tuple[Q, ...]
    link: tuple[int, ...]
    values: tuple[tuple[int, Q, float], ...]


@dataclass(frozen=True)
class _Plan:
    variables: tuple
    bounds: tuple[tuple[int, int], ...]
    rows: tuple
    linear: tuple[Q, ...]
    tables: tuple[_Table, ...]


@dataclass(frozen=True)
class _LPData:
    costs: tuple[Q, ...]
    lower: tuple[Q, ...]
    upper: tuple[Q, ...]
    # Sparse coefficients, lower side (or None), upper side (or None).
    rows: tuple


def _number(value) -> Q:
    a = np.asarray(value)
    if a.shape != () or a.dtype.kind not in "biuf" or not math.isfinite(float(a)):
        raise _Refusal("scalar finite binary64 number required")
    return _small(Q(float(a)))


def _small(value: Q) -> Q:
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 512:
        raise _Refusal("rational size limit")
    return value


def _native(value: Q) -> float:
    try:
        f = float(value)
    except OverflowError as exc:
        raise _Refusal("native coefficient overflow") from exc
    if not math.isfinite(f) or Q(f) != value:
        raise _Refusal("exact binary64 coefficient required")
    return f


def _floor_float(value: Q) -> float:
    try:
        f = float(value)
    except OverflowError as exc:
        raise _Refusal("table coefficient overflow") from exc
    if not math.isfinite(f):
        raise _Refusal("finite table coefficient required")
    if Q(f) > value:
        f = math.nextafter(f, -math.inf)
    if not math.isfinite(f):
        raise _Refusal("finite table coefficient required")
    return f


def _log_interval(value: Q) -> tuple[Q, Q]:
    """Enclose log of an exact rational using Decimal's correctly rounded ln.

    Directed rational-to-decimal division brackets the argument.  Decimal.ln
    is correctly rounded to nearest, so one adjacent decimal in each direction
    brackets each logarithm, regardless of the division rounding mode.
    """
    if value <= 0:
        raise _Refusal("strict logarithm domain")
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_FLOOR
        lo = Decimal(value.numerator) / Decimal(value.denominator)
        ctx.rounding = ROUND_CEILING
        hi = Decimal(value.numerator) / Decimal(value.denominator)
        # log(1) is exactly zero. Its decimal predecessor has exponent Emin,
        # which would otherwise create a needlessly enormous rational.
        lower = Q(0) if lo == 1 else Q(lo.ln().next_minus())
        upper = Q(0) if hi == 1 else Q(hi.ln().next_plus())
        return lower, upper


def _weighted_log(value: Q, weight: Q) -> tuple[Q, Q]:
    lo, hi = _log_interval(value)
    return (weight * lo, weight * hi) if weight >= 0 else (weight * hi, weight * lo)


def _plan(model: Model, *, deadline=None) -> _Plan:
    variables = tuple(model._variables)
    if not 1 <= len(variables) <= 32 or model._objective is None:
        raise _Refusal("small nonempty model required")
    if len({v.name for v in variables}) != len(variables):
        raise _Refusal("distinct original column names required")
    if model._objective.sense != ObjectiveSense.MINIMIZE or model._parameters:
        raise _Refusal("parameter-free minimization required")
    if any(
        getattr(model, name, None)
        for name in (
            "_disjunctions",
            "_logical_constraints",
            "_sos_constraints",
            "_builder_linear_blocks",
            "_complementarities",
            "_builder_linear_objective",
            "_builder_quadratic_objective",
        )
    ):
        raise _Refusal("ordinary rows required")
    bounds = []
    positions = {}
    for i, v in enumerate(variables):
        if (
            type(v) is not Variable
            or v.shape != ()
            or v.var_type
            not in (
                VarType.INTEGER,
                VarType.BINARY,
            )
        ):
            raise _Refusal("declared scalar integer columns required")
        lo, hi = _number(v.lb), _number(v.ub)
        if lo.denominator != 1 or hi.denominator != 1 or not lo <= hi <= lo + 16:
            raise _Refusal("small integral declared boxes required")
        bounds.append((int(lo), int(hi)))
        positions[id(v)] = i
    n = len(variables)
    zero = (Q(0),) * (n + 1)
    visited = 0
    memo = {}

    def add(a, b):
        logs = a[1] + b[1]
        if len(logs) > 16:
            raise _Refusal("log term limit")
        return tuple(_small(x + y) for x, y in zip(a[0], b[0])), logs

    def scale(a, weight):
        return (
            tuple(_small(weight * x) for x in a[0]),
            tuple((_small(weight * w), arg) for w, arg in a[1]),
        )

    def scalar(a):
        if a[1] or any(a[0][:-1]):
            raise _Refusal("literal scalar factor required")
        return a[0][-1]

    def walk(e, depth=0):
        nonlocal visited
        visited += 1
        if visited > 4096 or depth > 128:
            raise _Refusal("source traversal limit")
        if deadline is not None and visited % 64 == 1 and time.perf_counter() >= deadline:
            raise _Refusal("solve deadline reached")
        if id(e) not in memo:
            memo[id(e)] = visit(e, depth)
        return memo[id(e)]

    def visit(e, depth):
        if type(e) is Constant:
            return zero[:-1] + (_number(e.value),), ()
        if type(e) is Variable and id(e) in positions:
            return tuple(Q(i == positions[id(e)]) for i in range(n)) + (Q(0),), ()
        if type(e) is SumOverExpression:
            result = zero, ()
            for term in e.terms:
                result = add(result, walk(term, depth + 1))
            return result
        if type(e) is UnaryOp and e.op == "neg":
            return scale(walk(e.operand, depth + 1), Q(-1))
        if type(e) is FunctionCall and e.func_name == "log" and len(e.args) == 1:
            argument, logs = walk(e.args[0], depth + 1)
            if logs:
                raise _Refusal("affine logarithm argument required")
            return zero, ((Q(1), argument),)
        if type(e) is not BinaryOp:
            raise _Refusal("unsupported source expression")
        # Visit both sides before zero multiplication or exponent simplification:
        # a hidden log/divisor domain remains a restriction of the original.
        left, right = walk(e.left, depth + 1), walk(e.right, depth + 1)
        if e.op == "+":
            return add(left, right)
        if e.op == "-":
            return add(left, scale(right, Q(-1)))
        if e.op == "*":
            if not left[1] and not any(left[0][:-1]):
                return scale(right, scalar(left))
            return scale(left, scalar(right))
        if e.op == "/":
            denominator = scalar(right)
            if not denominator:
                raise _Refusal("zero divisor")
            return scale(left, _small(1 / denominator))
        if e.op == "**":
            exponent = scalar(right)
            if exponent == 1:
                return left
            if exponent == 0:
                return add((zero[:-1] + (Q(1),), ()), scale(left, Q(0)))
        raise _Refusal("unsupported source operation")

    linear, logs = walk(model._objective.expression)
    if not logs:
        raise _Refusal("no affine logarithm objective")
    rows = []
    if len(model._constraints) > 256:
        raise _Refusal("row limit")
    for row in model._constraints:
        if type(row) is not Constraint or row.rhs != 0 or row.sense not in ("<=", ">=", "=="):
            raise _Refusal("ordinary normalized row required")
        form, row_logs = walk(row.body)
        if row_logs:
            raise _Refusal("affine rows required")
        rows.append((row.sense, form))
    for q in (*linear, *(q for _, row in rows for q in row)):
        _native(q)
    tables = []
    selectors = 0
    crosses_domain = False
    for weight, argument in logs:
        if deadline is not None and time.perf_counter() >= deadline:
            raise _Refusal("solve deadline reached")
        # Integer-affine image normalized to a small exact integral link.
        denominator = math.lcm(*(q.denominator for q in argument[:-1]))
        if denominator.bit_length() > 512:
            raise _Refusal("link denominator limit")
        integers = tuple(int(q * denominator) for q in argument[:-1])
        divisor = math.gcd(*integers) or 1
        link = tuple(q // divisor for q in integers)
        step = _small(Q(divisor, denominator))
        reachable = {0}
        for a, (lo, hi) in zip(link, bounds):
            if not a:
                continue
            if len(reachable) * (hi - lo + 1) > 2048:
                raise _Refusal("image convolution limit")
            reachable = {old + a * x for old in reachable for x in range(lo, hi + 1)}
            if len(reachable) > 64:
                raise _Refusal("image size limit")
        values = []
        for index in sorted(reachable):
            if deadline is not None and time.perf_counter() >= deadline:
                raise _Refusal("solve deadline reached")
            value = _small(argument[-1] + step * index)
            if value <= 0:
                crosses_domain = True
                continue
            lower, _ = _weighted_log(value, weight)
            _native(Q(index))
            values.append((index, value, _floor_float(lower)))
        if not values:
            raise _Refusal("no positive finite image")
        for a in link:
            _native(Q(a))
        selectors += len(values)
        if selectors > 256:
            raise _Refusal("selector limit")
        tables.append(_Table(weight, argument, link, tuple(values)))
    # The archive's all-positive controls lose to ordinary solving.  Restrict
    # this feature to a log image whose declared box crosses its strict domain.
    if not crosses_domain:
        raise _Refusal("no strict-domain image opportunity")
    return _Plan(variables, tuple(bounds), tuple(rows), linear, tuple(tables))


def _lift(plan: _Plan) -> tuple[Model, Q, Q, _LPData]:
    m = Model("finite-log-image")
    x = [m.integer(v.name, lb=lo, ub=hi) for v, (lo, hi) in zip(plan.variables, plan.bounds)]
    lower = [Q(lo) for lo, _ in plan.bounds]
    upper = [Q(hi) for _, hi in plan.bounds]
    rows = []

    def affine(row):
        value = Constant(_native(row[-1]))
        for a, v in zip(row[:-1], x):
            if a:
                value = value + _native(a) * v
        return value

    for sense, row in plan.rows:
        expression = affine(row)
        m.subject_to(
            expression <= 0
            if sense == "<="
            else expression >= 0
            if sense == ">="
            else expression == 0
        )
        coefficients = tuple((i, a) for i, a in enumerate(row[:-1]) if a)
        rows.append(
            (coefficients, -row[-1] if sense != "<=" else None, -row[-1] if sense != ">=" else None)
        )
    # Native MILP dual tolerances are absolute. Preserve tiny source costs by
    # normalizing every objective coefficient by one exact power of two. Each
    # table's common cost is constant because its selectors sum to one; remove
    # it and round the differences down. Refuse a wide coefficient range
    # rather than let normalization erase a meaningful small cost.
    references = [min(Q(cost) for _, _, cost in table.values) for table in plan.tables]
    offset = plan.linear[-1] + sum(references)
    shifted = [
        tuple(_floor_float(Q(cost) - reference) for _, _, cost in table.values)
        for table, reference in zip(plan.tables, references)
    ]
    costs = [abs(q) for q in plan.linear[:-1] if q]
    costs.extend(Q(cost) for group in shifted for cost in group if cost)
    scale = Q(1)
    if costs:
        largest = max(costs)
        if min(costs) * 1_000_000 < largest:
            raise _Refusal("objective coefficient range")
        _, exponent = math.frexp(float(largest))
        scale = Q(2) ** (1 - exponent)
    objective = Constant(0.0)
    native_costs = [_small(q * scale) for q in plan.linear[:-1]]
    for q, v in zip(plan.linear[:-1], x):
        if q:
            objective = objective + _native(q * scale) * v
    for j, (table, group_costs) in enumerate(zip(plan.tables, shifted)):
        start = len(lower)
        names = []
        for i in range(len(table.values)):
            name = f"_log_image_{j}_{i}"
            while name in m._names:
                name = "_" + name
            names.append(m.binary(name))
        y = names
        lower.extend(Q(0) for _ in y)
        upper.extend(Q(1) for _ in y)
        native_costs.extend(Q(_native(Q(cost) * scale)) for cost in group_costs)
        rows.append((tuple((start + i, Q(1)) for i in range(len(y))), Q(1), Q(1)))
        link = tuple((i, Q(a)) for i, a in enumerate(table.link) if a)
        link += tuple(
            (start + i, -Q(index)) for i, (index, _, _) in enumerate(table.values) if index
        )
        rows.append((link, Q(0), Q(0)))
        m.subject_to(sum(y) == 1)
        m.subject_to(
            sum(a * v for a, v in zip(table.link, x))
            == sum(index * v for (index, _, _), v in zip(table.values, y))
        )
        objective = objective + sum(_native(Q(cost) * scale) * v for cost, v in zip(group_costs, y))
    m.minimize(objective)
    return m, scale, offset, _LPData(tuple(native_costs), tuple(lower), tuple(upper), tuple(rows))


def _candidate(plan: _Plan, values) -> tuple[dict, Q, Q]:
    point = []
    result = {}
    for v, (lo, hi) in zip(plan.variables, plan.bounds):
        raw = float(np.asarray(values[v.name]))
        if not math.isfinite(raw) or abs(raw - round(raw)) > 1e-6:
            raise _Refusal("nonintegral lifted point")
        value = round(raw)
        if not lo <= value <= hi:
            raise _Refusal("point outside original box")
        point.append(value)
        result[v.name] = np.array(float(value))

    def evaluate(row):
        return row[-1] + sum(a * v for a, v in zip(row[:-1], point))

    for sense, row in plan.rows:
        value = evaluate(row)
        if (
            (sense == "==" and value != 0)
            or (sense == "<=" and value > 0)
            or (sense == ">=" and value < 0)
        ):
            raise _Refusal("lifted point violates exact original row")
    lo = hi = evaluate(plan.linear)
    for table in plan.tables:
        a, b = _weighted_log(evaluate(table.argument), table.weight)
        lo, hi = lo + a, hi + b
    return result, lo, hi


def _dual_bound(data: _LPData, multipliers, *, deadline=None) -> Q:
    """Exact boxed Lagrangian bound for ANY finite row multipliers.

    For l <= A*x <= u, y>=0 uses y*(l-A*x), and y<0 uses
    y*(u-A*x). These terms are nonpositive at every feasible point.
    Minimize their sum with c*x over each finite column box exactly.
    Missing, nonfinite, or sign-incompatible multipliers become zero.
    """
    residual = list(data.costs)
    constant = Q(0)
    for i, (coefficients, lo, hi) in enumerate(data.rows):
        if deadline is not None and time.perf_counter() >= deadline:
            break  # Unvisited rows have multiplier zero: still a valid bound.
        value = float(multipliers[i]) if i < len(multipliers) else 0.0
        if not math.isfinite(value):
            continue
        y = Q(value)
        side = lo if y >= 0 else hi
        if side is None:
            continue
        constant += y * side
        for column, a in coefficients:
            residual[column] -= y * a
    return constant + sum(
        min(r * lo, r * hi) for r, lo, hi in zip(residual, data.lower, data.upper)
    )


def _lp_probe(data: _LPData, *, deadline):
    """Ask HiGHS for suggestions; independently validate all bound authority."""
    from highspy import Highs, HighsLp, HighsStatus, MatrixFormat

    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        return _dual_bound(data, ()), None, 0
    lp = HighsLp()
    lp.num_col_ = len(data.costs)
    lp.num_row_ = len(data.rows)
    lp.col_cost_ = [float(q) for q in data.costs]
    lp.col_lower_ = [float(q) for q in data.lower]
    lp.col_upper_ = [float(q) for q in data.upper]
    lp.row_lower_ = [-math.inf if lo is None else float(lo) for _, lo, _ in data.rows]
    lp.row_upper_ = [math.inf if hi is None else float(hi) for _, _, hi in data.rows]
    lp.a_matrix_.format_ = MatrixFormat.kRowwise
    starts, indices, values = [0], [], []
    for coefficients, _, _ in data.rows:
        for column, a in coefficients:
            indices.append(column)
            values.append(_native(a))
        starts.append(len(indices))
    lp.a_matrix_.start_ = starts
    lp.a_matrix_.index_ = indices
    lp.a_matrix_.value_ = values
    highs = Highs()
    highs.setOptionValue("output_flag", False)
    highs.setOptionValue("threads", 1)
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        return _dual_bound(data, ()), None, 0
    highs.setOptionValue("time_limit", remaining)
    if highs.passModel(lp) == HighsStatus.kError:
        return _dual_bound(data, ()), None, 0
    highs.run()
    solution = highs.getSolution()
    duals = solution.row_dual if solution.dual_valid else ()
    bound = _dual_bound(data, duals, deadline=deadline)
    point = solution.col_value if solution.value_valid else None
    return bound, point, highs.getInfo().simplex_iteration_count


def try_solve(model, *, time_limit, max_nodes, gap_tolerance, abs_gap_tolerance, t_start):
    """Return only independently certified original-source results."""
    deadline = t_start + float(time_limit)
    if time.perf_counter() >= deadline:
        return None
    try:
        plan = _plan(model, deadline=deadline)
        lifted, scale, offset, data = _lift(plan)
        lower, lp_point, lp_iterations = _lp_probe(data, deadline=deadline)
    except (_Refusal, OverflowError, RecursionError):
        return None
    from discopt.solver import _solve_milp_highs
    from discopt.solvers._gap import reported_gap

    lower = lower / scale + offset
    absolute = Q(1e-6 if abs_gap_tolerance is None else abs_gap_tolerance)
    relative = Q(gap_tolerance)
    stats = {
        "finite_log_images/tables": len(plan.tables),
        "finite_log_images/selectors": sum(len(t.values) for t in plan.tables),
        "finite_log_images/objective_scale": float(scale),
        "finite_log_images/lp_iterations": max(0, lp_iterations),
        "finite_log_images/exact_dual_bound": 1,
    }

    def publish(values, nodes, extra_stats=None):
        if time.perf_counter() >= deadline:
            return None
        try:
            point, lo, hi = _candidate(plan, values)
            objective = float((lo + hi) / 2)
            bound = _floor_float(lower)
            if not math.isfinite(objective):
                return None
        except (_Refusal, KeyError, OverflowError, ValueError):
            return None
        # Model.solve re-evaluates the original DAG in float64 on publication.
        # Refuse a point whose cancellation would overwrite the rigorous value
        # outside the caller's requested accuracy, even if the proof is sound.
        from discopt.validation.feasibility import verify_point

        flat = np.array([float(point[v.name]) for v in plan.variables])
        check = verify_point(model, flat, with_objective=True)
        if not check.ok or check.objective is None or not math.isfinite(check.objective):
            return None
        numeric = Q(check.objective)
        discrepancy = max(Q(0), lo - numeric, numeric - hi)
        reporting_allowance = max(absolute, relative * max(abs(lo), abs(hi), Q(1e-10)))
        if discrepancy > reporting_allowance:
            return None
        # Compare exact original intervals with the actual downward-published
        # bound. No native tree bound or rounded objective can close this gap.
        distance = hi - Q(bound)
        denominator = max(abs(hi), abs(Q(bound)), Q(1e-10))
        closed = (
            time.perf_counter() < deadline
            and distance >= 0
            and (distance <= absolute or distance <= relative * denominator)
        )
        result = SolveResult(
            status="optimal" if closed else "feasible",
            objective=objective,
            bound=bound,
            x=point,
            bound_valid=True,
            bound_source="root_relaxation",
            gap=reported_gap(objective, bound, abs_tol=float(absolute)),
            gap_certified=closed,
            wall_time=time.perf_counter() - t_start,
            node_count=nodes,
            solver_stats={**(extra_stats or {}), **stats},
            algorithm_route="finite-log-image validated LP/MILP",
        )
        return result, hi

    best = None
    if lp_point is not None and len(lp_point) == len(data.costs):
        best = publish({v.name: np.array(lp_point[i]) for i, v in enumerate(plan.variables)}, 0)
        if best is not None and best[0].gap_certified:
            return best[0]

    # A complete small box is a second exact certificate, useful when rounded
    # table costs cannot resolve close original objective values. Its bound is
    # used only after every original point has been checked.
    size = math.prod(hi - lo + 1 for lo, hi in plan.bounds)
    if size <= 256 and all(abs(lo) <= 2**40 and abs(hi) <= 2**40 for lo, hi in plan.bounds):
        from itertools import product

        exhaustive_lower = None
        exhaustive_best = None
        complete = True
        for coordinates in product(*(range(lo, hi + 1) for lo, hi in plan.bounds)):
            if time.perf_counter() >= deadline:
                complete = False
                break
            values = {v.name: np.array(float(x)) for v, x in zip(plan.variables, coordinates)}
            try:
                _, lo, hi = _candidate(plan, values)
            except _Refusal:
                continue  # Exact original row, box, or log-domain rejection.
            exhaustive_lower = lo if exhaustive_lower is None else min(exhaustive_lower, lo)
            reportable = publish(values, 0)
            if reportable is not None and (exhaustive_best is None or hi < exhaustive_best[1]):
                exhaustive_best = values, hi
        if complete:
            stats["finite_log_images/enumerated_points"] = size
            if exhaustive_lower is None:
                return SolveResult(
                    status="infeasible",
                    gap_certified=True,
                    wall_time=time.perf_counter() - t_start,
                    solver_stats=stats,
                    algorithm_route="finite-log-image finite certificate",
                )
            lower = max(lower, exhaustive_lower)
            if exhaustive_best is not None:
                candidate = publish(exhaustive_best[0], 0)
                if candidate is not None:
                    best = candidate
                if best is not None and best[0].gap_certified:
                    return best[0]

    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        return None if best is None else best[0]
    try:
        native_absolute = float(absolute * scale)
    except OverflowError:
        return None if best is None else best[0]
    if not math.isfinite(native_absolute):
        return None if best is None else best[0]
    answer = _solve_milp_highs(
        lifted,
        time_limit=time_limit,
        max_nodes=max_nodes,
        gap_tolerance=gap_tolerance,
        abs_gap_tolerance=native_absolute,
        t_start=t_start,
    )
    # The MIP engine is a primal heuristic here. Its tree bound, optimality and
    # infeasibility claims never supply authority for the original model.
    if answer is None or answer.status in ("error", "unbounded", "infeasible"):
        return None if best is None else best[0]
    stats["finite_log_images/native_status"] = answer.status
    if answer.x is not None:
        candidate = publish(answer.x, answer.node_count, answer.solver_stats)
        if candidate is not None and (best is None or candidate[1] <= best[1]):
            best = candidate
    if best is not None:
        best[0].wall_time = time.perf_counter() - t_start
        return best[0]
    if answer.status not in ("time_limit", "node_limit", "iteration_limit"):
        return None
    try:
        bound = _floor_float(lower)
    except _Refusal:
        return None
    return SolveResult(
        status=answer.status,
        bound=bound,
        bound_valid=True,
        bound_source="root_relaxation",
        wall_time=time.perf_counter() - t_start,
        node_count=answer.node_count,
        solver_stats=stats,
        algorithm_route="finite-log-image validated LP/MILP",
    )
