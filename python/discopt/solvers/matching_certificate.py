"""Exact sparse matching-polynomial bounds with feasible attainment.

This root method proves a bound on the whole supported source model. A bounded
matching search only proposes an attainer; failure is always a safe refusal.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import permutations

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Model,
    ObjectiveSense,
    SolveResult,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)


class _Decline(Exception):
    pass


class _Budget:
    def __init__(self, deadline, work=2_000_000):
        self.deadline, self.left, self.used = deadline, work, 0

    def charge(self, n=1):
        self.left -= n
        self.used += n
        if self.left < 0 or time.perf_counter() >= self.deadline:
            raise _Decline("matching certificate work/deadline")

    def rational(self, x):
        self.charge()
        if max(x.numerator.bit_length(), x.denominator.bit_length()) > 256:
            raise _Decline("matching coefficient bit limit")
        return x


def _parity(order):
    return sum(a > b for i, a in enumerate(order) for b in order[i + 1 :]) % 2


def _evaluate(poly, bits, continuous, budget):
    result = F(0)
    for key, coefficient in poly.items():
        budget.charge()
        if (key & bits) == (key & ~continuous[0]):
            # The separate carrier bit is never a Boolean coordinate.
            result = budget.rational(
                result + coefficient * (continuous[1] if key & continuous[0] else 1)
            )
    return result


def _parser(model, variables, complements, budget, *, affine=False):
    indices = {id(v): i for i, v in enumerate(variables)}
    carrier = next((1 << i for i, v in enumerate(variables) if v.var_type == VarType.CONTINUOUS), 0)
    memo = {}

    def checked(p):
        if len(p) > 4096 or any(k.bit_count() > 6 for k in p):
            raise _Decline("matching polynomial size")
        if affine and any(k.bit_count() > 1 for k in p):
            raise _Decline("affine guidance only")
        return {k: budget.rational(c) for k, c in p.items() if c}

    def accumulate(out, b, sign=1):
        for k, c in b.items():
            out[k] = budget.rational(out.get(k, F(0)) + sign * c)
            if not out[k]:
                del out[k]
        if len(out) > 4096:
            raise _Decline("matching polynomial size")

    def multiply(a, b):
        if len(a) * len(b) > 16384:
            raise _Decline("matching product size")
        out = {}
        for k, c in a.items():
            for other, d in b.items():
                budget.charge()
                if k & other & carrier:
                    raise _Decline("nonlinear objective carrier")
                out[k | other] = budget.rational(out.get(k | other, F(0)) + budget.rational(c * d))
        return checked(out)

    def parse(node, depth=0):
        budget.charge()
        if depth > 128 or len(memo) > 8192:
            raise _Decline("matching expression graph")
        if id(node) in memo:
            return memo[id(node)]
        if type(node) is Constant:
            if node.value.shape != () or not math.isfinite(float(node.value)):
                raise _Decline("finite scalar constant")
            p = {0: F(float(node.value))}
        elif type(node) is Variable:
            if id(node) not in indices or node.model is not model:
                raise _Decline("owned original variable")
            i = indices[id(node)]
            p = {0: F(1), 1 << i: F(-1)} if complements >> i & 1 else {1 << i: F(1)}
        elif type(node) is UnaryOp and node.op == "neg":
            p = {k: -c for k, c in parse(node.operand, depth + 1).items()}
        elif type(node) is SumOverExpression or type(node) is BinaryOp and node.op in ("+", "-"):
            # Natural permutation sums can have hundreds of left-associated
            # additions. Flatten only addition iteratively; multiplication and
            # all unsupported operators still pass through the eager parser.
            pending = [(node, 1)]
            p = {}
            expanded = 0
            while pending:
                budget.charge()
                expanded += 1
                if expanded > 8192:
                    raise _Decline("additive graph limit")
                child, sign = pending.pop()
                if id(child) in memo:
                    accumulate(p, memo[id(child)], sign)
                elif type(child) is SumOverExpression:
                    if len(pending) + len(child.terms) > 8192:
                        raise _Decline("additive child limit")
                    pending.extend((term, sign) for term in child.terms)
                elif type(child) is BinaryOp and child.op in ("+", "-"):
                    pending.append((child.left, sign))
                    pending.append((child.right, sign if child.op == "+" else -sign))
                else:
                    accumulate(p, parse(child, depth + 1), sign)
        elif type(node) is BinaryOp:
            a, b = parse(node.left, depth + 1), parse(node.right, depth + 1)
            if node.op == "*":
                p = multiply(a, b)
            elif node.op == "/":
                if set(b) != {0} or b[0] == 0:
                    raise _Decline("only nonzero constant denominators")
                p = {k: c / b[0] for k, c in a.items()}
            elif node.op == "**":
                e = b.get(0, F(0))
                if set(b) - {0} or e.denominator != 1 or not 0 <= e <= 6:
                    raise _Decline("bounded nonnegative integer powers")
                p = {0: F(1)}
                for _ in range(int(e)):
                    p = multiply(p, a)
            else:
                raise _Decline("unsupported source operator")
        else:
            raise _Decline("unsupported original source")
        p = checked(p)
        memo[id(node)] = p
        return p

    return parse


def _rows(model):
    for row in model._constraints:
        if (
            type(row) is not Constraint
            or row.sense not in ("<=", ">=", "==")
            or float(row.rhs) != 0
        ):
            raise _Decline("original scalar rows")
        yield row


def _metadata(model):
    if (
        type(model) is not Model
        or model._objective is None
        or model._parameters
        or not 16 <= len(model._variables) <= 37
        or not 1 <= len(model._constraints) <= 16
        or model._num_builder_constraint_rows()
        or getattr(model, "_builder_quadratic_objective", None) is not None
        or getattr(model, "_builder_linear_objective", None) is not None
        or any(
            getattr(model, x, None)
            for x in (
                "_complementarities",
                "_gdp_factory_disjunctions",
                "_gdp_factory_disjuncts",
            )
        )
    ):
        raise _Decline("small original algebraic model required")
    variables = tuple(model._variables)
    binaries = [
        i for i, v in enumerate(variables) if v.var_type in (VarType.BINARY, VarType.INTEGER)
    ]
    r = math.isqrt(len(binaries))
    if r not in (4, 5, 6) or r * r != len(binaries) or len(variables) - len(binaries) > 1:
        raise _Decline("square Boolean grid of order four to six")
    for v in variables:
        if type(v) is not Variable or v.model is not model or v.shape != ():
            raise _Decline("owned scalar variables")
        if v.var_type in (VarType.BINARY, VarType.INTEGER):
            if float(v.lb) != 0 or float(v.ub) != 1:
                raise _Decline("full Boolean boxes")
        elif (
            v.var_type != VarType.CONTINUOUS
            or math.isnan(float(v.lb))
            or math.isnan(float(v.ub))
            or v.lb > v.ub
        ):
            raise _Decline("scalar objective carrier box")
    if len({v.name for v in variables}) != len(variables):
        raise _Decline("unique original names")
    signature = tuple((id(v), v.name, v.var_type, float(v.lb), float(v.ub)) for v in variables)
    return variables, binaries, r, signature


def _cardinality(poly, sense):
    """Return literal bits, complement mask and integer interval for one row."""
    coefficients = {k: c for k, c in poly.items() if k}
    if not coefficients or any(k.bit_count() != 1 for k in coefficients):
        return None
    magnitude = abs(next(iter(coefficients.values())))
    if any(abs(c) != magnitude for c in coefficients.values()):
        return None
    # A >= row is oriented to an upper bound; an equality keeps either sign.
    sign = -1 if sense == ">=" else 1
    complement = sum(k for k, c in coefficients.items() if sign * c < 0)
    rhs = -sign * poly.get(0, F(0)) / magnitude + complement.bit_count()
    lo, hi = (math.ceil(rhs), math.floor(rhs)) if sense == "==" else (0, math.floor(rhs))
    return sum(coefficients), complement, lo, hi


@dataclass
class _Source:
    variables: tuple
    binary_mask: int
    carrier: int
    sign: int
    complements: int
    r: int
    lower_count: int
    upper_count: int
    objective: dict
    rows: list
    polynomial: dict
    carrier_coefficient: F
    carrier_constant: F
    signature: tuple


def _capture(model, budget, count_index=None):
    variables, binaries, r, signature = _metadata(model)
    binary_mask = sum(1 << i for i in binaries)
    rows = list(_rows(model))
    if count_index is None:
        affine = _parser(model, variables, 0, budget, affine=True)
        for j, row in enumerate(rows):
            try:
                card = _cardinality(affine(row.body), row.sense)
            except _Decline:
                continue
            if (
                card is not None
                and card[0] == binary_mask
                and 0 <= card[3] <= r + 5
                and card[2] <= card[3]
            ):
                count_index = j
                break
        if count_index is None:
            raise _Decline("signed full-count upper bound required")
    affine = _parser(model, variables, 0, budget, affine=True)
    card = _cardinality(affine(rows[count_index].body), rows[count_index].sense)
    if card is None or card[0] != binary_mask or not 0 <= card[3] <= r + 5 or card[2] > card[3]:
        raise _Decline("count source changed")
    _, h, lower, upper = card
    parse = _parser(model, variables, h, budget)
    sign = -1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1
    objective = {k: sign * c for k, c in parse(model._objective.expression).items()}
    parsed_rows = [(parse(row.body), row.sense) for row in rows]
    carrier = next((1 << i for i, v in enumerate(variables) if v.var_type == VarType.CONTINUOUS), 0)
    beta, constant = F(0), objective.get(0, F(0))
    polynomial = objective
    if carrier:
        if set(objective) - {0, carrier} or not objective.get(carrier):
            raise _Decline("bare affine objective carrier")
        beta = objective[carrier]
        polynomial = None
        if any(k & carrier and k != carrier for poly, _ in parsed_rows for k in poly):
            raise _Decline("carrier used nonlinearly")
        for poly, sense in parsed_rows:
            a = poly.get(carrier, F(0))
            orientation = -1 if sense == ">=" else 1
            if a and (sense == "==" or beta * a * orientation < 0):
                polynomial = {k: -beta * c / a for k, c in poly.items() if k != carrier}
                polynomial[0] = polynomial.get(0, F(0)) + constant
                polynomial = {k: budget.rational(c) for k, c in polynomial.items() if c}
                break
        if polynomial is None:
            raise _Decline("enforcing objective row required")
    source = _Source(
        variables,
        binary_mask,
        carrier,
        sign,
        h,
        r,
        lower,
        upper,
        objective,
        parsed_rows,
        polynomial,
        beta,
        constant,
        (signature, count_index),
    )
    return source


def _grid(polynomial, binary_mask, r, budget):
    supports = set(polynomial) - {0}
    if len(supports) != math.factorial(r) or any(
        k.bit_count() != r or k & ~binary_mask for k in supports
    ):
        raise _Decline("complete homogeneous permutation support")
    cells = [1 << i for i in range(binary_mask.bit_length()) if binary_mask >> i & 1]
    incompatible = {a: {b for b in cells if a != b} for a in cells}
    for key in supports:
        budget.charge(r * r)
        present = [a for a in cells if key & a]
        for a in present:
            incompatible[a].difference_update(present)
    first = cells[0]
    if len(incompatible[first]) != 2 * r - 2:
        raise _Decline("rook incompatibility graph")
    next_cell = min(incompatible[first])
    row0 = sorted({first, next_cell} | (incompatible[first] & incompatible[next_cell]))
    if len(row0) != r:
        raise _Decline("rook first row")
    columns = [
        sorted({a} | {b for b in cells if b not in row0 and a in incompatible[b]}) for a in row0
    ]
    if any(len(c) != r for c in columns) or len(set().union(*map(set, columns))) != r * r:
        raise _Decline("rook column partition")
    grid = []
    for a in columns[0]:
        row = [a]
        for column in columns[1:]:
            candidates = [b for b in column if b in incompatible[a]]
            if len(candidates) != 1:
                raise _Decline("rook row partition")
            row.append(candidates[0])
        grid.append(row)
    terms = {}
    for p in permutations(range(r)):
        budget.charge()
        key = sum(grid[i][p[i]] for i in range(r))
        if key not in supports:
            raise _Decline("full grid identity")
        terms[p] = polynomial[key]
    if len({a for row in grid for a in row}) != r * r:
        raise _Decline("grid bijection")
    return grid, terms


def _bound(source, terms):
    c = source.polynomial.get(0, F(0))
    e = source.upper_count - source.r
    if e < 0:
        return c, "permanent", 0
    first = next(iter(terms))
    scale = terms[first] * (-1 if _parity(first) else 1)
    if all(v == scale * (-1 if _parity(p) else 1) for p, v in terms.items()):
        return c - abs(scale) * (1, 1, 1, 2, 2, 3)[e], "determinant", scale
    negative = sorted(v for v in terms.values() if v < 0)
    p = (1, 1, 2, 2, 4, 4)[e]
    return c + sum(negative[:p]), "permanent", p


def _pad(matrix, target):
    """Add acyclic inter-component edges without changing matching support."""
    r = len(matrix)
    reach = [[bool(matrix[i][j]) or i == j for j in range(r)] for i in range(r)]
    for k in range(r):
        for i in range(r):
            for j in range(r):
                reach[i][j] |= reach[i][k] and reach[k][j]
    components = []
    for i in range(r):
        if not any(i in c for c in components):
            components.append([j for j in range(r) if reach[i][j] and reach[j][i]])
    # Used only for identity plus disjoint cycles, or matching-union seeds that
    # have a supported diagonal. A topological order keeps existing edges forward.
    order = []
    while components:
        candidates = [
            c for c in components if not any(reach[d[0]][c[0]] for d in components if d != c)
        ]
        if not candidates:
            return None
        c = min(candidates)
        order.append(c)
        components.remove(c)
    result = [list(row) for row in matrix]
    missing = target - sum(map(sum, result))
    if missing < 0:
        return None
    for i, component in enumerate(order):
        for later in order[i + 1 :]:
            for a in component:
                for b in later:
                    if missing and not result[a][b]:
                        result[a][b] = 1
                        missing -= 1
    return result if missing == 0 else None


def _seeds(source, kind, parameter, terms):
    r, upper = source.r, source.upper_count
    if upper < r or kind == "permanent" and not any(c < 0 for c in terms.values()):
        # A zero row forbids every matching, for any attainable count in scope.
        target = max(0, source.lower_count)
        a = [[int(i * r + j < target) for j in range(r)] for i in range(r)]
        if target <= r * (r - 1):
            yield a
        return
    a = [[int(i == j) for j in range(r)] for i in range(r)]
    if kind == "determinant":
        e = upper - r
        if e in (3, 4):
            a[0][1] = a[1][2] = a[2][0] = 1
        elif e == 5:
            a[0][1] = a[1][2] = a[2][0] = a[1][3] = a[3][0] = 1
    else:
        if parameter >= 2:
            a[0][1] = a[1][0] = 1
        if parameter >= 4:
            a[2][3] = a[3][2] = 1
    target = max(source.lower_count, sum(map(sum, a)))
    a = _pad(a, target)
    if a is not None and target <= upper:
        if kind == "determinant" and parameter > 0:
            a[0], a[1] = a[1], a[0]
        yield a
    if kind == "permanent":
        # A distinct weighted seed uses the union of the cheapest whole terms.
        chosen = sorted((c, p) for p, c in terms.items() if c < 0)[:parameter]
        a = [[0] * r for _ in range(r)]
        for _, p in chosen:
            for i, j in enumerate(p):
                a[i][j] = 1
        if chosen:
            # Normalize one supported matching to the diagonal for SCC padding.
            p = chosen[0][1]
            normalized = [[a[i][p[j]] for j in range(r)] for i in range(r)]
            target = max(source.lower_count, sum(map(sum, a)))
            normalized = _pad(normalized, target)
            if normalized is not None and target <= upper:
                a = [[0] * r for _ in range(r)]
                for i in range(r):
                    for j in range(r):
                        a[i][p[j]] = normalized[i][j]
                yield a


def _guidance(source):
    unary = {}
    resources = []
    for poly, sense in source.rows:
        if any(k & source.carrier for k in poly):
            continue
        card = _cardinality(poly, sense)
        if card is None:
            continue
        mask, h, lo, hi = card
        if mask.bit_count() == 1:
            unary[mask] = unary.get(mask, {0, 1}) & {b for b in (0, 1) if lo <= (b ^ bool(h)) <= hi}
        elif mask != source.binary_mask and len(resources) < 2:
            resources.append(card)
    return unary, resources


def _matching(matrix, grid, row_order, parity, unary, resources, budget):
    """Subset/parity/resource matching; one predecessor per sufficient state."""
    r = len(matrix)
    edges = {}
    for j in range(r):
        for k in range(r):
            values = {grid[i][j]: matrix[row_order[i]][k] for i in range(r)}
            if any(b not in unary.get(cell, {0, 1}) for cell, b in values.items()):
                continue
            labels = tuple(
                sum(b ^ bool(h & cell) for cell, b in values.items() if mask & cell)
                for mask, h, _, _ in resources
            )
            edges[j, k] = labels
    layers = [{(0, 0, (0,) * len(resources)): None}]
    stored = 1
    for j in range(r):
        layer = {}
        for state in layers[-1]:
            mask, p, totals = state
            for k in range(r):
                budget.charge()
                if mask >> k & 1 or (j, k) not in edges:
                    continue
                new_totals = tuple(a + b for a, b in zip(totals, edges[j, k]))
                if any(t > resource[3] for t, resource in zip(new_totals, resources)):
                    continue
                new = (mask | 1 << k, p ^ ((mask >> (k + 1)).bit_count() % 2), new_totals)
                if new not in layer:
                    layer[new] = (state, k)
                    stored += 1
                    if stored > 50_000:
                        raise _Decline("matching state cap")
        layers.append(layer)
        if not layer:
            return None
    terminal = next(
        (
            s
            for s in layers[-1]
            if (parity is None or s[1] == parity)
            and all(q[2] <= t <= q[3] for t, q in zip(s[2], resources))
        ),
        None,
    )
    if terminal is None:
        return None
    result = []
    for j in range(r, 0, -1):
        terminal, k = layers[j][terminal]
        result.append(k)
    return tuple(reversed(result))


def _feasible(source, bits, tau, budget):
    for i, variable in enumerate(source.variables):
        value = (
            tau
            if source.carrier == 1 << i
            else int(bool(bits >> i & 1)) ^ bool(source.complements >> i & 1)
        )
        if value < float(variable.lb) or value > float(variable.ub):
            return False
    for poly, sense in source.rows:
        value = _evaluate(poly, bits, (source.carrier, tau), budget)
        if (
            sense == "=="
            and value != 0
            or sense == "<="
            and value > 0
            or sense == ">="
            and value < 0
        ):
            return False
    return True


def prove(model, *, deadline):
    """Return an exact global bound and attaining original point, or decline."""
    budget = _Budget(deadline)
    try:
        source = _capture(model, budget)
        grid, terms = _grid(source.polynomial, source.binary_mask, source.r, budget)
        bound, kind, parameter = _bound(source, terms)
        bound = budget.rational(bound)
        tau = (
            (bound - source.carrier_constant) / source.carrier_coefficient
            if source.carrier
            else F(0)
        )
        tau = budget.rational(tau)
        unary, resources = _guidance(source)
        for matrix in _seeds(source, kind, parameter, terms):
            for row_order in permutations(range(source.r)):
                budget.charge()
                parity = _parity(row_order) if kind == "determinant" else None
                columns = _matching(matrix, grid, row_order, parity, unary, resources, budget)
                if columns is None:
                    continue
                bits = sum(
                    grid[i][j]
                    for i in range(source.r)
                    for j in range(source.r)
                    if matrix[row_order[i]][columns[j]]
                )
                if _evaluate(source.polynomial, bits, (0, F(0)), budget) != bound:
                    continue
                if not _feasible(source, bits, tau, budget):
                    continue
                if _evaluate(source.objective, bits, (source.carrier, tau), budget) != bound:
                    continue
                fresh = _capture(model, budget, source.signature[1])
                if fresh != source:
                    return None
                point = tuple(
                    tau
                    if source.carrier == 1 << i
                    else F(int(bool(bits >> i & 1)) ^ bool(source.complements >> i & 1))
                    for i in range(len(source.variables))
                )
                budget.charge()
                return source.sign, bound, point, kind, budget.used
    except (_Decline, ZeroDivisionError, OverflowError, RecursionError):
        return None
    return None


def _outward(value, upwards):
    result = float(value)
    if not math.isfinite(result):
        raise _Decline("finite bound transport")
    if F(result) < value if upwards else F(result) > value:
        result = math.nextafter(result, math.inf if upwards else -math.inf)
    return result


def solve(model, *, solve_started, time_limit, gap_tolerance, abs_gap_tolerance):
    allowance = min(2.0, max(0.0, float(time_limit) - (time.perf_counter() - solve_started)))
    if allowance <= 0:
        return None
    answer = prove(model, deadline=time.perf_counter() + allowance)
    if answer is None:
        return None
    sign, bound, point, kind, work = answer
    try:
        if any(F(float(x)) != x for x in point):
            return None
        import numpy as np

        from discopt.solvers._gap import reported_gap
        from discopt.validation.feasibility import verify_point

        flat = np.asarray([float(x) for x in point])
        check = verify_point(model, flat, with_objective=True)
        if not check.ok or not math.isclose(
            check.objective, float(sign * bound), rel_tol=1e-9, abs_tol=1e-9
        ):
            return None
        objective, dual = _outward(sign * bound, sign > 0), _outward(sign * bound, sign < 0)
        gap = reported_gap(objective, dual, abs_tol=abs_gap_tolerance)
        if gap is None or abs(objective - dual) > abs_gap_tolerance and gap > gap_tolerance:
            return None
        wall = time.perf_counter() - solve_started
        if wall >= time_limit:
            return None
        return SolveResult(
            status="optimal",
            objective=objective,
            bound=dual,
            gap=gap,
            x={v.name: np.asarray(x) for v, x in zip(model._variables, flat)},
            wall_time=wall,
            python_time=wall,
            node_count=0,
            termination="exhausted",
            gap_certified=True,
            bound_valid=True,
            bound_source="exact_search",
            algorithm_route="matching-certificate:" + kind,
            solver_stats={"matching_certificate/activated": 1, "matching_certificate/work": work},
        )
    except (_Decline, OverflowError):
        return None
