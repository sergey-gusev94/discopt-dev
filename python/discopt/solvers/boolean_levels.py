"""Complete exact quadratic certificates on budgeted thin level graphs.

Source capture and exact witness checking live here. The Rust kernel independently
checks its orders, integer arithmetic, two passes, storage and traceback. Refusal
never changes a model or the caller's time and route arguments.
"""

import math
import sys
import time
from collections import deque
from fractions import Fraction

import numpy as np

from discopt import _timing
from discopt._boolean_levels_entry import polynomial_deadline, record_polynomial
from discopt.modeling.core import (
    Constant,
    IndexExpression,
    ObjectiveSense,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)
from discopt.solvers.boolean_exact import (
    _algebraic_source,
    _bits,
    _Budget,
    _check_bits,
    _Decline,
    _float_exact,
    _MAX_VARIABLES,
    _proved_result,
    _quadratic_choice,
    _rational,
    _Source,
    try_solve_boolean,
)


def _metadata_bytes(roots, budget, limit=2**25):
    """Charge owned Python containers before allocating native tables."""
    pending = list(roots)
    seen = set()
    total = 0
    while pending:
        budget.charge()
        obj = pending.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        total += sys.getsizeof(obj)
        if total > limit:
            raise _Decline("Python metadata budget")
        if isinstance(obj, dict):
            budget.charge(2 * len(obj))
            pending.extend(obj.keys())
            pending.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            budget.charge(len(obj))
            pending.extend(obj)
        elif isinstance(obj, Fraction):
            pending.extend((obj.numerator, obj.denominator))
    return total


def _declaration_snapshot(model, budget, limit=2**25):
    """Reserve snapshot containers and bound bytes before allocating copies."""
    n = len(model._variables)
    rows = len(model._constraints)
    if rows > 1:
        raise _Decline("side rows")
    pointer = np.dtype(np.intp).itemsize
    # During tuple conversion both the temporary list and tuple are live.
    reserved = sys.getsizeof([]) + 2 * sys.getsizeof(()) + 2 * n * pointer
    reserved += rows * (pointer + sys.getsizeof(sys.maxsize))
    if reserved > limit:
        raise _Decline("snapshot storage")
    budget.charge(n + rows)
    budget.charge(0)
    snapshot = [None] * n
    for i, variable in enumerate(model._variables):
        budget.charge()
        bounds = (variable.lb, variable.ub)
        if any(not isinstance(b, (np.ndarray, float, int, np.number)) for b in bounds):
            raise _Decline("bound storage")
        lo, hi = map(np.asarray, bounds)
        budget.charge(lo.size + hi.size)
        reserved += (
            sys.getsizeof((None,) * 5)
            + sys.getsizeof(id(variable))
            + sys.getsizeof(variable.shape)
            + len(variable.shape) * sys.getsizeof(sys.maxsize)
            + 2 * sys.getsizeof(b"")
            + lo.nbytes
            + hi.nbytes
        )
        if reserved > limit:
            raise _Decline("snapshot storage")
        snapshot[i] = (id(variable), variable.shape, variable.var_type, lo.tobytes(), hi.tobytes())
    owners = tuple(id(row) for row in model._constraints)
    return tuple(snapshot), owners


def _bfs(graph, seeds, budget):
    budget.charge(len(graph) + len(seeds))
    distances = [-1] * len(graph)
    queue = deque(seeds)
    for v in seeds:
        distances[v] = 0
    while queue:
        budget.charge()
        v = queue.popleft()
        for u in graph[v]:
            budget.charge()
            if distances[u] < 0:
                distances[u] = distances[v] + 1
                queue.append(u)
    return distances


def _orders(graph, budget):
    budget.charge(2 * len(graph))
    degree = min(map(len, graph))
    ends = [i for i, g in enumerate(graph) if len(g) == degree]
    first = _bfs(graph, [ends[0]], budget)
    if -1 in first:
        raise _Decline("disconnected graph")
    far = max(ends, key=lambda v: (first[v], -v))
    last = _bfs(graph, [far], budget)
    budget.charge(len(ends))
    seeds = [i for i in ends if first[i] < last[i]] or [ends[0]]
    depth = _bfs(graph, seeds, budget)
    budget.charge(2 * len(graph))
    layers = [[] for _ in range(max(depth) + 1)]
    for i, neighbors in enumerate(graph):
        budget.charge()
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
            budget.charge(2 * (len(a) + len(b)))
            old = set(a)
            new = set(b)
            vertices = old | new
            slot = {}
            for v in vertices:
                budget.charge(1 + len(graph[v]))
                slot[v] = graph[v] & vertices
            components = []
            while vertices:
                budget.charge(len(vertices))
                budget.charge(0)
                seed = min(vertices)
                todo = [seed]
                component = {seed}
                for v in todo:
                    budget.charge(1 + len(slot[v]))
                    for u in slot[v]:
                        if u not in component:
                            component.add(u)
                            todo.append(u)
                budget.charge(3 * len(component))
                vertices -= component
                components.append(
                    (len(component & new) - len(component & old), min(component), component)
                )
            budget.charge(len(components) * max(1, len(components).bit_length()))
            for _, _, component in sorted(components):
                budget.charge(3 * len(component))
                budget.charge(0)
                endpoints = [v for v in component if len(slot[v]) < 2]
                start = min([v for v in endpoints if v in old] or endpoints or component)
                seen = set()
                v = start
                while v not in seen:
                    budget.charge(1 + len(slot[v]))
                    budget.charge(0)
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
    budget.charge(
        len(order) * max(1, len(order).bit_length()) + 3 * len(graph) + sum(map(len, graph))
    )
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
    budget.charge(len(graph) + sum(map(len, graph)))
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


def _reducible(fields, edges, budget):
    # The common positive scale preserves the strict spin comparisons.
    budget.charge(len(fields) + 2 * len(edges))
    adjacency = {i: {} for i in range(len(fields))}
    for i, j, c in edges:
        adjacency[i][j] = adjacency[j][i] = c
    return _quadratic_choice(dict(enumerate(fields)), adjacency) is not None


def try_solve_levels(
    model,
    *,
    deadline,
    activity=None,
    max_action_seconds=300.0,
    gap_tolerance=1e-4,
    abs_gap_tolerance=None,
):
    """Return a complete proof from generic elimination or the native level passes.

    The caller's gap tolerances decide publication as a proved optimum
    (:func:`discopt.solvers._publication.exact_optimum`). The caller admits no
    start point; the model's last solve, if any, is compared.
    """
    if len(model._constraints) > 1:
        return None
    if activity is None:
        activity = {}
    started = time.perf_counter()
    try:
        # Static admission uses the private integer-work and storage caps.
        # The clock only aborts an unfinished attempt, with a tenth of the
        # half-time allowance reserved for returning to the ordinary solve.
        backstop = started + 0.9 * min(300.0, max(0.0, (deadline - started) / 2))
        budget = _Budget(backstop)
        if not _algebraic_source(model, budget, max_rows=1):
            return None
        objective_sense = model._objective.sense
        source = _Source(model, budget, max_variables=40001)
        declaration, row_owners = _declaration_snapshot(model, budget)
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
        # Compare both orders on the original graph. A strict reduction
        # alone does not mean the fallback fits its work or storage limits.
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
            ],
            budget,
        )
        # A strict reduction may collapse even a wide graph. Give the bounded
        # generic proof one chance, including the carrier in its column limit.
        # A refusal leaves the original graph and the level backstop intact.
        if len(source.variables) <= _MAX_VARIABLES and _reducible(
            integer_fields, integer_edges, budget
        ):
            from discopt.solvers._publication import start_points

            model.validate()
            before = time.perf_counter()
            cutoff = min(
                backstop, before + max_action_seconds, polynomial_deadline(deadline - started)
            )
            # Recognition or collecting starts can consume the entire allowance.
            starts = start_points(model=model) if before < cutoff else ()
            launch = time.perf_counter()
            if launch < cutoff:
                polynomial = {}
                result = try_solve_boolean(
                    model,
                    deadline=cutoff,
                    activity=polynomial,
                    gap_tolerance=gap_tolerance,
                    abs_gap_tolerance=abs_gap_tolerance,
                    starts=starts,
                )
                activity["polynomial_seconds"] = time.perf_counter() - launch
                if result is not None:
                    return result
                # Only a generic proof that reached this source replaces main's try.
                if polynomial["applicable"]:
                    record_polynomial(model)
            max_action_seconds = max(0.0, max_action_seconds - (time.perf_counter() - before))

        activity["applicable"] = True
        from discopt._rust import boolean_levels_solve

        action_seconds = min(max_action_seconds, max(0.0, backstop - time.perf_counter()))
        if action_seconds <= 0:
            return None
        with _timing.charge("rust"):
            answer = boolean_levels_solve(
                integer_fields, integer_edges, first, second, action_seconds
            )
        if answer is None:
            return None
        check_budget = _Budget(backstop)
        if (
            not _algebraic_source(model, check_budget, max_rows=1)
            or model._objective.sense != objective_sense
        ):
            raise _Decline("source metadata changed during native work")
        optimum, point, width, used_flip, allocated = answer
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
        fresh_declaration, fresh_owners = _declaration_snapshot(model, check_budget)
        if declaration != fresh_declaration or row_owners != fresh_owners:
            raise _Decline("declaration changed during native work")
        fresh = _Source(model, check_budget, max_variables=40001)
        if (
            fresh.polynomial(model._objective.expression) != objective
            or [(fresh.polynomial(r.body), r.sense) for r in model._constraints] != rows
        ):
            raise _Decline("source changed during native work")
        flat = np.array([_float_exact(v) for v in values])
        # This entry precedes Model.solve's normal validation. Preserve its
        # declaration contract (including unique names before packing x).
        # Failed declarations refuse here and raise on the ordinary path.
        model.validate()
        shared_started = time.perf_counter()
        # Ordinary solving imports both modules the publication check uses.
        import discopt.solver  # noqa: F401
        import discopt.validation.feasibility  # noqa: F401
        from discopt.solvers._publication import exact_optimum, start_points

        activity["shared_import_seconds"] = time.perf_counter() - shared_started
        published = exact_optimum(
            model,
            flat,
            sign * minimum_float,
            stored=(actual, actual),  # flat equals the exact point
            gap_tolerance=gap_tolerance,
            abs_gap_tolerance=abs_gap_tolerance,
            starts=start_points(None, None, model),
        )
        if published is None:
            raise _Decline("publication as a proved optimum")
        if time.perf_counter() >= check_budget.deadline:
            raise _Decline("check deadline")
        packed = {}
        offset = 0
        for variable in model._variables:
            packed[variable.name] = (
                flat[offset : offset + variable.size].reshape(variable.shape).copy()
            )
            offset += variable.size
        stats = {
            "boolean_exact/levels": 1,
            "boolean_exact/frontier": width,
            "boolean_exact/flip": int(used_flip),
            "boolean_exact/bytes": allocated,
        }
        return _proved_result(
            published, packed, started, "exact-boolean-levels", stats,
            gap_tolerance, abs_gap_tolerance,
        )
    except (_Decline, MemoryError, OverflowError, ValueError, ArithmeticError):
        return None
