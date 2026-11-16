"""Complete exact quadratic certificates on budgeted thin level graphs.

Source capture and exact witness checking live here. The Rust kernel independently
checks its orders, integer arithmetic, two passes, storage and traceback. Refusal
never changes a model or the caller's time and route arguments.
"""

from fractions import Fraction
from collections import deque
import math
import time
import sys
import numpy as np
from discopt.modeling.core import (
    Constraint,
    ObjectiveSense,
    SolveResult,
    VarType,
    Constant,
    Variable,
    IndexExpression,
    UnaryOp,
    BinaryOp,
    SumExpression,
    SumOverExpression,
)
from discopt.solvers.boolean_exact import (
    _Source,
    _Budget,
    _Decline,
    _rational,
    _float_exact,
    _check_bits,
    _bits,
    _quadratic_choice,
)


def _metadata_bytes(roots, limit=2**25):
    """Charge owned Python containers before allocating native tables."""
    pending = list(roots)
    seen = set()
    total = 0
    while pending:
        obj = pending.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        total += sys.getsizeof(obj)
        if total > limit:
            raise _Decline("Python metadata budget")
        if isinstance(obj, dict):
            pending.extend(obj.keys())
            pending.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            pending.extend(obj)
        elif isinstance(obj, Fraction):
            pending.extend((obj.numerator, obj.denominator))
    return total


def folding_allowance(diagonal, radii):
    """Exact discrepancy payment for raw Boolean squares, before folding."""
    return sum(abs(Fraction(c)) * Fraction(r) * (1 + Fraction(r)) for c, r in zip(diagonal, radii))


def _bfs(graph, seeds, budget):
    distances = [-1] * len(graph)
    queue = deque(seeds)
    for v in seeds:
        distances[v] = 0
    while queue:
        v = queue.popleft()
        for u in graph[v]:
            budget.charge()
            if distances[u] < 0:
                distances[u] = distances[v] + 1
                queue.append(u)
    return distances


def _orders(graph, budget):
    degree = min(map(len, graph))
    ends = [i for i, g in enumerate(graph) if len(g) == degree]
    first = _bfs(graph, [ends[0]], budget)
    if -1 in first:
        raise _Decline("disconnected graph")
    far = max(ends, key=lambda v: (first[v], -v))
    last = _bfs(graph, [far], budget)
    seeds = [i for i in ends if first[i] < last[i]] or [ends[0]]
    depth = _bfs(graph, seeds, budget)
    layers = [[] for _ in range(max(depth) + 1)]
    for i, neighbors in enumerate(graph):
        layers[depth[i]].append(i)
        before = after = 0
        for j in neighbors:
            budget.charge()
            if abs(depth[i] - depth[j]) != 1:
                raise _Decline("internal edge")
            if depth[j] < depth[i]:
                before += 1
            else:
                after += 1
        if before > 2 or after > 2:
            raise _Decline("thick slot")

    def closing(layers):
        order = list(layers[0])
        for a, b in zip(layers, layers[1:]):
            old = set(a)
            new = set(b)
            vertices = old | new
            slot = {v: graph[v] & vertices for v in vertices}
            budget.charge(sum(map(len, slot.values())) + len(vertices))
            components = []
            while vertices:
                seed = min(vertices)
                todo = [seed]
                component = {seed}
                for v in todo:
                    for u in slot[v]:
                        if u not in component:
                            component.add(u)
                            todo.append(u)
                vertices -= component
                components.append(
                    (len(component & new) - len(component & old), min(component), component)
                )
            for _, _, component in sorted(components):
                endpoints = [v for v in component if len(slot[v]) < 2]
                start = min([v for v in endpoints if v in old] or endpoints or component)
                seen = set()
                v = start
                while v not in seen:
                    seen.add(v)
                    if v in new:
                        order.append(v)
                    adjacent = slot[v] - seen
                    if not adjacent:
                        break
                    v = min(adjacent)
        return order

    return closing(layers), closing(list(reversed(layers)))


def _profile(graph, order, budget, *, counts=True):
    if sorted(order) != list(range(len(graph))):
        raise _Decline("permutation")
    pos = {v: i for i, v in enumerate(order)}
    last = [max([pos[i]] + [pos[j] for j in graph[i]]) for i in range(len(graph))]
    active = []
    width = trace = 0
    for i, v in enumerate(order):
        active.append(v)
        dimension = len(active)
        if counts and dimension >= 30:
            raise _Decline("width")
        budget.charge(len(active))
        active = [j for j in active if last[j] > i]
        if counts:
            trace += (1 << dimension) - (1 << len(active))
        width = max(width, len(active))
    return width, trace


def _minimum_degree_wider(graph, width, budget):
    adjacency = {i: set(a) for i, a in enumerate(graph)}
    while adjacency:
        budget.charge(len(adjacency))
        v = min(adjacency, key=lambda u: (len(adjacency[u]), u))
        neighbors = adjacency.pop(v)
        if len(neighbors) > width:
            return True
        budget.charge(len(neighbors) ** 2)
        for u in neighbors:
            adjacency[u].discard(v)
            adjacency[u].update(neighbors - {u})
    return False


def _exact_tree(source, root, values, budget):
    cache = {}
    pending = [(root, False)]
    visiting = set()
    while pending:
        node, finish = pending.pop()
        key = id(node)
        budget.charge()
        if key in cache:
            continue
        if not finish:
            if key in visiting:
                raise _Decline("cyclic source")
            visiting.add(key)
            children = source.children(node)
            pending.append((node, True))
            pending.extend((c, False) for c in reversed(children))
            continue
        visiting.remove(key)
        kind = type(node)
        if kind is Constant:
            value = _rational(node.value.reshape(()))
        elif kind in (Variable, IndexExpression):
            value = values[source.column(node)]
        elif kind is UnaryOp:
            value = -cache[id(node.operand)]
        elif kind is SumExpression:
            value = cache[id(node.operand)]
        elif kind is SumOverExpression:
            value = sum(cache[id(c)] for c in node.terms)
        else:
            a, b = cache[id(node.left)], cache[id(node.right)]
            if node.op == "+":
                value = a + b
            elif node.op == "-":
                value = a - b
            elif node.op == "*":
                value = a * b
            elif node.op == "/":
                value = a / b
            elif node.op == "**":
                value = a ** int(b)
            else:
                raise _Decline("point grammar")
        _check_bits(value)
        cache[key] = value
    return cache[id(root)]


def _supported_source(model):
    from discopt.validation.feasibility import has_declared_logic

    return not (
        model._objective is None
        or model._num_builder_constraint_rows()
        or model._builder_linear_objective is not None
        or model._builder_quadratic_objective is not None
        or model._complementarities
        or has_declared_logic(model)
        or any(type(r) is not Constraint or r.rhs != 0 for r in model._constraints)
    )


def try_solve_levels(model, *, deadline, activity=None, max_action_seconds=300.0):
    """Return only a source-checked complete result; no partial publication."""
    if activity is None:
        activity = {}
    started = time.perf_counter()
    try:
        from discopt.validation.feasibility import verify_point

        if not _supported_source(model):
            return None
        objective_sense = model._objective.sense
        gate_seconds = min(0.6, 0.01 * max(0, deadline - started))
        budget = _Budget(min(deadline, started + gate_seconds))
        source = _Source(model, budget, max_variables=40001)
        declaration = tuple(
            (id(v), v.shape, v.var_type, np.asarray(v.lb).tobytes(), np.asarray(v.ub).tobytes())
            for v in model._variables
        )
        row_owners = tuple(id(row) for row in model._constraints)
        if source.fixed:
            raise _Decline("restricted domain")
        for variable in model._variables:
            if variable.var_type in (VarType.BINARY, VarType.INTEGER) and (
                np.any(np.asarray(variable.lb) != 0) or np.any(np.asarray(variable.ub) != 1)
            ):
                raise _Decline("full box required")
        objective = source.polynomial(model._objective.expression)
        rows = [(source.polynomial(r.body), r.sense) for r in model._constraints]
        sign = -1 if objective_sense == ObjectiveSense.MAXIMIZE else 1
        carrier = None
        if source.auxiliary is not None:
            bit = 1 << source.auxiliary
            if len(rows) != 1 or any(m not in (0, bit) for m in objective):
                raise _Decline("carrier scope")
            cost = objective.get(bit, 0)
            row, sense = rows[0]
            a = row.get(bit, 0)
            if abs(cost) != 1 or abs(a) != 1 or any(m & bit and m != bit for m in row):
                raise _Decline("unit carrier")
            slope = sign * cost / a
            if (
                sense not in ("==", "<=", ">=")
                or (sense == "<=" and slope >= 0)
                or (sense == ">=" and slope <= 0)
            ):
                raise _Decline("carrier orientation")
            carrier = ({m: c for m, c in row.items() if m != bit}, a)
            reduced = {m: -sign * cost * c / a for m, c in carrier[0].items()}
            reduced[0] = reduced.get(0, 0) + sign * objective.get(0, 0)
        else:
            if rows:
                raise _Decline("side rows")
            reduced = {m: sign * c for m, c in objective.items()}
        if any(m.bit_count() > 2 for m in reduced):
            raise _Decline("degree")
        coordinates = [i for i in range(len(source.variables)) if i != source.auxiliary]
        remap = {v: i for i, v in enumerate(coordinates)}
        n = len(coordinates)
        if n < 2:
            raise _Decline("no graph")
        graph = [set() for _ in coordinates]
        fields = [Fraction(0) for _ in coordinates]
        edges = []
        constant = reduced.get(0, Fraction(0))
        original_span = 1
        for mask, c in reduced.items():
            budget.charge()
            indices = [remap[i] for i in _bits(mask)]
            budget.charge(len(indices))
            if not indices:
                continue
            original_span = max(original_span, max(indices) - min(indices) + 1)
            if len(indices) == 1:
                i = indices[0]
                fields[i] += c / 2
                constant += c / 2
            else:
                i, j = indices
                graph[i].add(j)
                graph[j].add(i)
                fields[i] += c / 4
                fields[j] += c / 4
                constant += c / 4
                edges.append((i, j, c / 4))
        if not edges:
            raise _Decline("linear")
        first, second = _orders(graph, budget)
        w1, t1 = _profile(graph, first, budget)
        w2, t2 = _profile(graph, second, budget)
        own, _ = _profile(graph, list(range(n)), budget, counts=False)
        if w1 >= own:
            raise _Decline("original order comparison")
        # Compare with the same unreduced graph only when the legacy strict
        # dominance rules leave it unchanged. Scaling all spin costs is immaterial.
        legacy_edges = {i: {} for i in range(n)}
        for i, j, c in edges:
            budget.charge()
            legacy_edges[i][j] = legacy_edges[j][i] = c
        if _quadratic_choice(dict(enumerate(fields)), legacy_edges) is not None:
            raise _Decline("legacy reduction comparison")
        del legacy_edges
        if not _minimum_degree_wider(graph, w1, budget):
            raise _Decline("minimum degree comparison")
        denominator = 1
        for q in fields + [c for _, _, c in edges]:
            denominator = math.lcm(denominator, q.denominator)
            _check_bits(denominator)
        integer_fields = [int(q * denominator) for q in fields]
        integer_edges = [(i, j, int(q * denominator)) for i, j, q in edges]
        # Reconstruct the entire Boolean polynomial from the actual native arrays.
        # Matching one recovered point alone cannot certify an objective extractor.
        restored = {0: constant}

        def add(mask, value):
            budget.charge()
            value += restored.get(mask, 0)
            _check_bits(value)
            if value:
                restored[mask] = value
            else:
                restored.pop(mask, None)

        for i, h in enumerate(integer_fields):
            h = Fraction(h, denominator)
            add(0, -h)
            add(1 << coordinates[i], 2 * h)
        for i, j, c in integer_edges:
            c = Fraction(c, denominator)
            add(0, c)
            add(1 << coordinates[i], -2 * c)
            add(1 << coordinates[j], -2 * c)
            add((1 << coordinates[i]) | (1 << coordinates[j]), 4 * c)
        if restored != {m: c for m, c in reduced.items() if c}:
            raise _Decline("native array identity")
        radius = sum(map(abs, integer_fields)) + sum(abs(c) for _, _, c in integer_edges)
        if radius * 3 > 2**31 - 1:
            raise _Decline("integer range")
        flip = not any(integer_fields)
        entry = 2 if 3 * radius <= 32767 else 4
        l1 = (t1 - 1) // 2 if flip else t1
        l2 = (t2 - 1) // 2 if flip else t2
        memory = 2 * entry * (1 << (max(w1, w2) - int(flip))) + ((l1 + 63) // 64) * 8 + 2**26
        if memory > 2**30 or l1 + l2 > 8 * (2**30 - 2**26):
            raise _Decline("resources")
        _metadata_bytes(
            [
                source.columns,
                source.fixed,
                source.variables,
                objective,
                rows,
                carrier,
                reduced,
                coordinates,
                remap,
                graph,
                fields,
                edges,
                first,
                second,
                integer_fields,
                integer_edges,
                declaration,
                row_owners,
                restored,
            ]
        )
        activity["applicable"] = True
        from discopt._rust import boolean_levels_solve

        remaining = deadline - time.perf_counter()
        action_started = time.perf_counter()
        action_seconds = min(300.0, max_action_seconds, remaining / 2)
        answer = boolean_levels_solve(integer_fields, integer_edges, first, second, action_seconds)
        if answer is None:
            return None
        if not _supported_source(model) or model._objective.sense != objective_sense:
            raise _Decline("source metadata changed during native work")
        optimum, point, width, used_flip, allocated = answer
        check_budget = _Budget(min(deadline, action_started + action_seconds))
        minimum = constant + Fraction(optimum, denominator)
        minimum_float = _float_exact(minimum)
        values = [Fraction(0)] * len(source.variables)
        for i, b in zip(coordinates, point):
            values[i] = Fraction(b)
        if carrier is not None:
            rest, a = carrier
            values[source.auxiliary] = (
                -sum(
                    c * math.prod(values[i] for i in range(len(values)) if mask & (1 << i))
                    for mask, c in rest.items()
                )
                / a
            )
        for row in model._constraints:
            residual = _exact_tree(source, row.body, values, check_budget)
            if (
                (row.sense == "==" and residual != 0)
                or (row.sense == "<=" and residual > 0)
                or (row.sense == ">=" and residual < 0)
            ):
                raise _Decline("exact original row")
        actual = _exact_tree(source, model._objective.expression, values, check_budget)
        if sign * actual != minimum:
            raise _Decline("exact source objective")
        if declaration != tuple(
            (id(v), v.shape, v.var_type, np.asarray(v.lb).tobytes(), np.asarray(v.ub).tobytes())
            for v in model._variables
        ) or row_owners != tuple(id(row) for row in model._constraints):
            raise _Decline("declaration changed during native work")
        fresh = _Source(model, check_budget, max_variables=40001)
        if (
            fresh.polynomial(model._objective.expression) != objective
            or [(fresh.polynomial(r.body), r.sense) for r in model._constraints] != rows
        ):
            raise _Decline("source changed during native work")
        flat = np.array([_float_exact(v) for v in values])
        native = verify_point(model, flat, with_objective=True)
        if not native.ok:
            raise _Decline("native original check")
        if time.perf_counter() >= check_budget.deadline:
            raise _Decline("check deadline")
        packed = {}
        offset = 0
        for variable in model._variables:
            packed[variable.name] = (
                flat[offset : offset + variable.size].reshape(variable.shape).copy()
            )
            offset += variable.size
        return SolveResult(
            status="optimal",
            objective=sign * minimum_float,
            bound=sign * minimum_float,
            gap=0.0,
            x=packed,
            wall_time=time.perf_counter() - started,
            node_count=0,
            gap_certified=True,
            bound_valid=True,
            bound_source="exact_search",
            algorithm_route="exact-boolean-levels",
            termination="gap",
            solver_stats={
                "boolean_exact/levels": 1,
                "boolean_exact/frontier": width,
                "boolean_exact/flip": int(used_flip),
                "boolean_exact/bytes": allocated,
            },
        )
    except (_Decline, MemoryError, OverflowError, ValueError, ArithmeticError):
        return None
