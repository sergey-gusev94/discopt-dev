"""Complete exact optimization of binary quadratic interaction-count forests.

The optional route preserves the source model. It proves an original feasible
attainer of the unconstrained objective minimum or declines without a bound.
"""

import math
import time
from fractions import Fraction


class _Decline(Exception):
    pass


def default_route(arguments, solve):
    """Keep explicit algorithm and callback requests on their owning route.

    Read the solve signature rather than duplicate its option defaults. Newly
    added options therefore cannot silently be ignored by this shortcut.
    """
    import inspect

    parameters = inspect.signature(solve).parameters
    controls = {
        "model",
        "time_limit",
        "gap_tolerance",
        "abs_gap_tolerance",
        "threads",
        "deterministic",
        "max_nodes",
        "incumbent_time_extension",
    }
    for name, value in arguments.items():
        if name in controls:
            continue
        if name == "kwargs":
            if value:
                return False
            continue
        default = parameters[name].default
        if value is default:
            continue
        if type(default) in (bool, int, float, str) and type(value) is type(default):
            if value == default:
                continue
        return False
    return True


class _Work:
    def __init__(self, deadline, limit=262_144):
        self.deadline = deadline
        self.limit = limit
        self.operations = 0

    def check(self, *values):
        self.operations += 1
        if self.operations > self.limit or time.perf_counter() >= self.deadline:
            raise _Decline
        for value in values:
            if max(value.numerator.bit_length(), value.denominator.bit_length()) > 4096:
                raise _Decline

    def charge_fanout(self, count):
        """Admit all operand edges before copying or scheduling them."""
        self.check()
        if count > self.limit - self.operations:
            raise _Decline
        self.operations += count


def _scalar(value):
    if getattr(value, "shape", ()) != ():
        raise _Decline
    value = float(value)
    if not math.isfinite(value):
        raise _Decline
    return Fraction(value)


def _polynomial(expression, variables, work):
    """Capture a domain-safe Boolean quadratic without expanding sum prefixes.

    Additive DAG edges propagate exact scalar weights before monomials are
    accumulated. Shared additive subgraphs therefore stay linear in their DAG
    size, and a long expanded quadratic sum does not retain every prefix map.
    Both operands are validated even when their coefficient later cancels.
    """
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        SumExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    index = {id(variable): i for i, variable in enumerate(variables)}
    children = {}
    nodes = {}
    active = set()
    stack = [(expression, False)]
    while stack:
        node, ready = stack.pop()
        identity = id(node)
        if identity in children:
            continue
        work.check()
        if ready:
            children[identity] = nodes[identity][1]
            active.remove(identity)
            continue
        if identity in active:
            raise _Decline
        active.add(identity)
        kind = type(node)
        if kind is BinaryOp:
            if node.op not in ("+", "-", "*", "/", "**"):
                raise _Decline
            operands = (node.left, node.right)
        elif kind is UnaryOp:
            if node.op != "neg":
                raise _Decline
            operands = (node.operand,)
        elif kind is SumExpression:
            if node.axis is not None:
                raise _Decline
            operands = (node.operand,)
        elif kind is SumOverExpression:
            if type(node.terms) not in (list, tuple):
                raise _Decline
            work.charge_fanout(len(node.terms))
            operands = tuple(node.terms)
        elif kind in (Variable, Constant):
            operands = ()
        else:
            raise _Decline
        if kind is Variable and identity not in index:
            raise _Decline
        if kind is Constant:
            work.check(_scalar(node.value))
        nodes[identity] = (node, operands)
        if kind is not SumOverExpression:
            work.charge_fanout(len(operands))
        stack.append((node, True))
        stack.extend((operand, False) for operand in reversed(operands))

    cache = {}

    def multiply(left, right):
        result = {}
        for a, x in left.items():
            for b, y in right.items():
                key = tuple(sorted(set(a + b)))
                if len(key) > 2:
                    raise _Decline
                result[key] = result.get(key, Fraction(0)) + x * y
                work.check(result[key])
        return {key: value for key, value in result.items() if value}

    def capture(root, depth=0):
        identity = id(root)
        if identity in cache:
            return cache[identity]
        if depth > 128:
            raise _Decline
        # Only additive children enter this local topological walk. Products
        # request the complete captured polynomial of their operands below.
        order = []
        seen = set()
        pending = [(root, False)]
        while pending:
            node, ready = pending.pop()
            key = id(node)
            if ready:
                order.append(node)
                continue
            if key in seen:
                continue
            work.check()
            seen.add(key)
            pending.append((node, True))
            additive = (
                type(node) in (UnaryOp, SumExpression, SumOverExpression)
                or type(node) is BinaryOp
                and node.op in ("+", "-")
            )
            if additive:
                work.charge_fanout(len(children[key]))
                pending.extend((child, False) for child in reversed(children[key]))
        weights = {identity: Fraction(1)}
        result = {}
        for node in reversed(order):
            coefficient = weights.get(id(node), Fraction(0))
            work.check(coefficient)
            kind = type(node)
            if (
                kind in (UnaryOp, SumExpression, SumOverExpression)
                or kind is BinaryOp
                and node.op in ("+", "-")
            ):
                for i, child in enumerate(children[id(node)]):
                    sign = (
                        -1
                        if kind is UnaryOp or (kind is BinaryOp and node.op == "-" and i == 1)
                        else 1
                    )
                    key = id(child)
                    weights[key] = weights.get(key, Fraction(0)) + sign * coefficient
                    work.check(weights[key])
                continue
            if kind is Constant:
                value = _scalar(node.value)
                polynomial = {(): value} if value else {}
            elif kind is Variable:
                polynomial = {(index[id(node)],): Fraction(1)}
            else:
                left = capture(node.left, depth + 1)
                right = capture(node.right, depth + 1)
                if node.op == "*":
                    polynomial = multiply(left, right)
                elif node.op == "/":
                    if set(right) != {()} or not right[()]:
                        raise _Decline
                    polynomial = {key: value / right[()] for key, value in left.items()}
                else:
                    power = right.get((), Fraction(0))
                    if any(key for key in right) or power not in (0, 1, 2):
                        raise _Decline
                    polynomial = {(): Fraction(1)} if power == 0 else left
                    if power == 2:
                        polynomial = multiply(left, left)
            for key, value in polynomial.items():
                result[key] = result.get(key, Fraction(0)) + coefficient * value
                work.check(result[key])
        cache[identity] = {key: value for key, value in result.items() if value}
        return cache[identity]

    return capture(expression)


def _capture(model, work):
    from discopt.modeling.core import Constraint, ObjectiveSense, VarType

    variables = tuple(model._variables)
    if not 1 <= len(variables) <= 128 or len(model._constraints) > 128:
        raise _Decline
    if model._objective is None or getattr(model._objective, "_is_placeholder", False):
        raise _Decline
    if (
        model._num_builder_constraint_rows()
        or model._complementarities
        or model._gdp_factory_disjunctions
        or model._gdp_factory_disjuncts
    ):
        raise _Decline
    descriptor = []
    for variable in variables:
        if variable.shape != () or variable.var_type not in (VarType.INTEGER, VarType.BINARY):
            raise _Decline
        lower, upper = _scalar(variable.lb), _scalar(variable.ub)
        lo, hi = math.ceil(lower), math.floor(upper)
        if variable.var_type is VarType.BINARY:
            lo, hi = max(0, lo), min(1, hi)
        if (lo, hi) != (0, 1):
            raise _Decline
        descriptor.append((id(variable), variable.name, variable.var_type, lower, upper))
    if model._objective.sense not in (ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE):
        raise _Decline
    sign = 1 if model._objective.sense is ObjectiveSense.MINIMIZE else -1
    objective = {
        key: sign * value
        for key, value in _polynomial(model._objective.expression, variables, work).items()
    }
    rows = []
    for row in model._constraints:
        if type(row) is not Constraint or row.sense not in ("<=", ">=", "=="):
            raise _Decline
        polynomial = _polynomial(row.body, variables, work)
        polynomial[()] = polynomial.get((), Fraction(0)) - _scalar(row.rhs)
        rows.append((polynomial, row.sense))
    return tuple(descriptor), objective, rows, sign


def _evaluate(polynomial, point, work):
    value = Fraction(0)
    for key, coefficient in polynomial.items():
        if all(point[index] for index in key):
            value += coefficient
            work.check(value)
    return value


def _forest(weights, work):
    """Return parent-first traversal, or refuse a nonzero interaction cycle."""
    size = len(weights)
    parents = [-2] * size
    order = []
    for root in range(size):
        if parents[root] != -2:
            continue
        parents[root] = -1
        stack = [root]
        while stack:
            vertex = stack.pop()
            order.append(vertex)
            for neighbor, weight in enumerate(weights[vertex]):
                work.check()
                if not weight or neighbor == parents[vertex]:
                    continue
                if parents[neighbor] != -2:
                    raise _Decline
                parents[neighbor] = vertex
                stack.append(neighbor)
    return parents, order


def _types(weights, work):
    """Group vertices with identical interactions outside their mutual pair."""
    groups = []
    n = len(weights)
    for vertex in range(n):
        for group in groups:
            representative = group[0]
            same = True
            for other in range(n):
                work.check()
                if other not in (vertex, representative):
                    if weights[vertex][other] != weights[representative][other]:
                        same = False
                        break
            if same:
                group.append(vertex)
                break
        else:
            if len(groups) == 8:
                raise _Decline
            groups.append([vertex])
    return groups


def _minimize(objective, n, work):
    """Exact count reduction followed by complete forest dynamic programming."""
    # Polynomial capture uses exact Fractions. Clear their common rational scale
    # once so the message recurrence uses only exact integer arithmetic.
    denominator = 1
    for coefficient in objective.values():
        denominator = math.lcm(denominator, coefficient.denominator)
        work.check(Fraction(denominator))
    constant = int(objective.get((), Fraction(0)) * denominator)
    unary = [int(objective.get((i,), Fraction(0)) * denominator) for i in range(n)]
    weights = [[0] * n for _ in range(n)]
    for key, coefficient in objective.items():
        work.check(coefficient)
        if len(key) == 2:
            i, j = key
            weights[i][j] = weights[j][i] = int(coefficient * denominator)

    # Ordinary sparse forests need no compression and retain unequal costs.
    try:
        _forest(weights, work)
        groups = [[i] for i in range(n)]
    except _Decline:
        # A cycle is an admission failure of this first route. Resource
        # exhaustion remains a failure of the whole attempt at the next check.
        work.check()
        groups = _types(weights, work)
    m = len(groups)
    internal = [0] * m
    quotient = [[0] * m for _ in range(m)]
    members = []
    for group in groups:
        members.append(sorted(group, key=lambda vertex: (unary[vertex], vertex)))
    for g, group in enumerate(groups):
        if len(group) >= 2:
            internal[g] = weights[group[0]][group[1]]
        for i, vertex in enumerate(group):
            for other in group[i + 1 :]:
                work.check()
                if weights[vertex][other] != internal[g]:
                    raise _Decline
        for h in range(g + 1, m):
            expected = weights[group[0]][groups[h][0]]
            for vertex in group:
                for other in groups[h]:
                    work.check()
                    if weights[vertex][other] != expected:
                        raise _Decline
            quotient[g][h] = quotient[h][g] = expected
    parents, order = _forest(quotient, work)
    tables = []
    for g, ordered in enumerate(members):
        prefix = 0
        table = [0]
        for count, vertex in enumerate(ordered, start=1):
            prefix += unary[vertex]
            value = prefix + internal[g] * count * (count - 1) // 2
            work.check(Fraction(value))
            table.append(value)
        tables.append(table)
    choices = {}
    message_entries = 0
    for g in reversed(order):
        parent = parents[g]
        if parent < 0:
            continue
        edge = quotient[g][parent]
        argmins = []
        for count in range(len(tables[parent])):
            best, chosen = None, None
            for child_count, child_value in enumerate(tables[g]):
                candidate = child_value + edge * count * child_count
                work.check(Fraction(candidate))
                message_entries += 1
                if best is None or candidate < best:
                    best, chosen = candidate, child_count
            tables[parent][count] += best
            work.check(Fraction(tables[parent][count]))
            argmins.append(chosen)
        choices[g] = argmins
    counts = [0] * m
    optimum = constant
    for g in order:
        if parents[g] < 0:
            counts[g] = min(range(len(tables[g])), key=lambda k: (tables[g][k], k))
            optimum += tables[g][counts[g]]
        else:
            counts[g] = choices[g][counts[parents[g]]]
    point = [0] * n
    for ordered, count in zip(members, counts):
        for vertex in ordered[:count]:
            point[vertex] = 1
    exact = Fraction(optimum, denominator)
    work.check(exact)
    if _evaluate(objective, point, work) != exact:
        raise _Decline
    return exact, tuple(point), m, message_entries


def _rounded(value, upward):
    rounded = float(value)
    if not math.isfinite(rounded):
        raise _Decline
    inward = Fraction(rounded) < value if upward else Fraction(rounded) > value
    if inward:
        rounded = math.nextafter(rounded, math.inf if upward else -math.inf)
    if not math.isfinite(rounded):
        raise _Decline
    return rounded


def try_solve(model, *, time_limit, gap_tolerance, abs_gap_tolerance):
    """Publish only an original feasible attainer of a complete exact optimum.

    Prints the feature's marker line: applicable means the source was captured,
    acted means a result is returned.
    """
    started = time.perf_counter()
    admitted: list[bool] = []
    result = None
    try:
        result = _try_solve(model, time_limit, gap_tolerance, abs_gap_tolerance, admitted)
        return result
    finally:
        print(
            f"[feature] name=binary-count-forest applicable={int(bool(admitted))} "
            f"acted={int(result is not None)} seconds={time.perf_counter() - started:.6f}",
            flush=True,
        )


def _try_solve(model, time_limit, gap_tolerance, abs_gap_tolerance, admitted):
    """The attempt itself. Appends to ``admitted`` once the source is captured."""
    import numpy as np

    from discopt.modeling.core import SolveResult
    from discopt.solvers._gap import BOUND_INF, reported_gap

    started = time.perf_counter()
    work = _Work(started + min(0.5, max(0.0, time_limit)))
    try:
        source = _capture(model, work)
        admitted.append(True)
        descriptor, objective, rows, sign = source
        value, point, types, messages = _minimize(objective, len(descriptor), work)
        for polynomial, sense in rows:
            lhs = _evaluate(polynomial, point, work)
            if (
                (sense == "<=" and lhs > 0)
                or (sense == ">=" and lhs < 0)
                or (sense == "==" and lhs != 0)
            ):
                raise _Decline
        if _capture(model, work) != source:
            raise _Decline
        primal = _rounded(sign * value, upward=sign == 1)
        bound = _rounded(sign * value, upward=sign == -1)
        if max(abs(primal), abs(bound)) >= BOUND_INF:
            raise _Decline
        difference = abs(primal - bound)
        if (
            difference > abs_gap_tolerance
            and difference / max(abs(primal), abs(bound), 1e-10) > gap_tolerance
        ):
            raise _Decline
        work.check()
    except (_Decline, ValueError, OverflowError, ZeroDivisionError):
        return None
    elapsed = time.perf_counter() - started
    return SolveResult(
        status="optimal",
        objective=primal,
        bound=bound,
        gap=reported_gap(primal, bound, abs_tol=abs_gap_tolerance),
        x={variable[1]: np.asarray(float(x)) for variable, x in zip(descriptor, point)},
        wall_time=elapsed,
        python_time=elapsed,
        node_count=0,
        bound_valid=True,
        gap_certified=True,
        bound_source="exact_search",
        algorithm_route="binary-count-forest",
        termination="exhausted",
        solver_stats={
            "binary_count_forest/closed": 1,
            "binary_count_forest/types": types,
            "binary_count_forest/message_entries": messages,
            "binary_count_forest/operations": work.operations,
        },
    )
