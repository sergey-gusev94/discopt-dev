"""Bounded exact elimination for a complete one-hot Potts model.

This module is loaded only by the opt-in solve route.  Recognition covers all
original columns and rows; a partial or unfinished calculation publishes nothing.
The arithmetic treats each source binary64 constant as its exact rational value.
"""

from __future__ import annotations

import itertools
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
    IndexExpression,
    ObjectiveSense,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

#: The clock the allowance is measured on; tests may replace it.
_clock = time.perf_counter


class _Decline(Exception):
    """The source or the remaining bounded work is outside this exact route."""


class _Work:
    def __init__(self, deadline):
        self.deadline = deadline
        self.operations = 0

    def charge(self, count=1):
        self.operations += count
        if self.operations > 200_000 or _clock() >= self.deadline:
            raise _Decline

    def number(self, value):
        if value.numerator.bit_length() > 256 or value.denominator.bit_length() > 256:
            raise _Decline
        return value


def _add(left, right, work, sign=1):
    result = left.copy()
    for key, value in right.items():
        work.charge()
        value = work.number(result.get(key, Fraction()) + sign * value)
        if value:
            result[key] = value
        else:
            result.pop(key, None)
    if len(result) > 4096:
        raise _Decline
    return result


def _multiply(left, right, work):
    result = {}
    for a, ca in left.items():
        for b, cb in right.items():
            work.charge()
            key = tuple(sorted(set(a).union(b)))
            if len(key) > 2:
                raise _Decline
            value = work.number(result.get(key, Fraction()) + ca * cb)
            if value:
                result[key] = value
            else:
                result.pop(key, None)
    if len(result) > 4096:
        raise _Decline
    return result


class _Parser:
    def __init__(self, variables, work):
        self.work = work
        self.offsets = {}
        offset = 0
        for variable in variables:
            self.offsets[id(variable)] = offset
            offset += variable.size
        self.memo = {}

    def expression(self, node, depth=0):
        self.work.charge()
        if depth > 512:
            raise _Decline
        if id(node) in self.memo:
            return self.memo[id(node)]
        kind = type(node)
        if kind is Variable:
            if id(node) not in self.offsets:
                raise _Decline
            result = np.empty(node.shape, dtype=object)
            for flat, index in enumerate(np.ndindex(node.shape)):
                result[index] = {(self.offsets[id(node)] + flat,): Fraction(1)}
        elif kind is Constant:
            source = np.asarray(node.value)
            if source.size > 384 or source.dtype.kind not in "fiu":
                raise _Decline
            result = np.empty(source.shape, dtype=object)
            for index in np.ndindex(source.shape):
                number = float(source[index])
                if not math.isfinite(number):
                    raise _Decline
                exact = self.work.number(Fraction(number))
                result[index] = {(): exact} if exact else {}
        elif kind is IndexExpression:
            base = self.expression(node.base, depth + 1)
            index = node.index if isinstance(node.index, tuple) else (node.index,)
            if not index or any(
                isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in index
            ):
                raise _Decline
            try:
                result = np.asarray(base[tuple(int(i) for i in index)], dtype=object)
            except (IndexError, TypeError):
                raise _Decline from None
            # A scalar polynomial is a dict, which np.asarray preserves as one
            # scalar object rather than interpreting its keys as array elements.
        elif kind is UnaryOp and node.op == "neg":
            operand = self.expression(node.operand, depth + 1)
            result = np.empty(operand.shape, dtype=object)
            for index in np.ndindex(operand.shape):
                result[index] = {key: -value for key, value in operand[index].items()}
        elif kind is SumExpression and node.axis is None:
            operand = self.expression(node.operand, depth + 1)
            total = {}
            for index in np.ndindex(operand.shape):
                total = _add(total, operand[index], self.work)
            result = np.empty((), dtype=object)
            result[()] = total
        elif kind is SumOverExpression:
            total = {}
            for term in node.terms:
                value = self.expression(term, depth + 1)
                if value.shape != ():
                    raise _Decline
                total = _add(total, value.item(), self.work)
            result = np.empty((), dtype=object)
            result[()] = total
        elif kind is BinaryOp and node.op in ("+", "-", "*", "/", "**"):
            # Validate BOTH operands even if a subsequent product is zero or
            # exponent is zero. Hidden domains (0*log(x), log(x)**0) cannot vanish.
            left = self.expression(node.left, depth + 1)
            right = self.expression(node.right, depth + 1)
            try:
                left, right = np.broadcast_arrays(left, right)
            except ValueError:
                raise _Decline from None
            if left.size > 384:
                raise _Decline
            result = np.empty(left.shape, dtype=object)
            for index in np.ndindex(left.shape):
                a, b = left[index], right[index]
                if node.op in ("+", "-"):
                    value = _add(a, b, self.work, 1 if node.op == "+" else -1)
                elif node.op == "*":
                    value = _multiply(a, b, self.work)
                elif node.op == "/":
                    if set(b) != {()} or not b[()]:
                        raise _Decline
                    value = {
                        key: self.work.number(coefficient / b[()]) for key, coefficient in a.items()
                    }
                else:
                    if b == {}:
                        exponent = 0
                    elif set(b) == {()} and b[()] in (1, 2):
                        exponent = int(b[()])
                    else:
                        raise _Decline
                    value = {(): Fraction(1)} if exponent == 0 else a
                    if exponent == 2:
                        value = _multiply(a, a, self.work)
                result[index] = value
        else:
            raise _Decline
        self.memo[id(node)] = result
        return result

    def scalar(self, node):
        result = self.expression(node)
        if result.shape != ():
            raise _Decline
        return result.item()


@dataclass(frozen=True)
class _Source:
    columns: tuple
    objective: tuple
    rows: tuple
    groups: tuple
    sign: int


def _capture(model, work):
    variables = tuple(model._variables)
    size = sum(variable.size for variable in variables)
    if not 4 <= size <= 384 or not 2 <= len(model._constraints) <= 128:
        raise _Decline
    if (
        model._has_builder_only_rows()
        or model._complementarities
        or model._gdp_factory_disjunctions
        or model._gdp_factory_disjuncts
        or model._objective is None
    ):
        raise _Decline
    if len({v.name for v in variables}) != len(variables):
        raise _Decline
    columns = []
    for variable in variables:
        work.charge(variable.size)
        if (
            type(variable) is not Variable
            or variable.model is not model
            or variable.var_type not in (VarType.BINARY, VarType.INTEGER)
            or not np.all(variable.lb == 0)
            or not np.all(variable.ub == 1)
        ):
            raise _Decline
        columns.append(
            (
                id(variable),
                variable.name,
                tuple(variable.shape),
                variable.var_type,
                np.asarray(variable.lb).tobytes(),
                np.asarray(variable.ub).tobytes(),
            )
        )
    sense = model._objective.sense
    if sense not in (ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE):
        raise _Decline
    parser = _Parser(variables, work)
    objective = parser.scalar(model._objective_expression())
    groups, rows, covered = [], [], set()
    for row in model._constraints:
        if type(row) is not Constraint or row.sense != "==" or row.rhs != 0:
            raise _Decline
        polynomial = parser.scalar(row.body)
        if any(len(key) > 1 for key in polynomial):
            raise _Decline
        members = sorted(key[0] for key in polynomial if key)
        if not 2 <= len(members) <= 8 or covered.intersection(members):
            raise _Decline
        coefficient = polynomial[(members[0],)]
        if polynomial.get((), Fraction()) != -coefficient or any(
            polynomial[(member,)] != coefficient for member in members
        ):
            raise _Decline
        groups.append(tuple(members))
        covered.update(members)
        rows.append(tuple(sorted(polynomial.items())))
    if covered != set(range(size)) or len({len(group) for group in groups}) != 1:
        raise _Decline
    groups.sort()
    return _Source(
        tuple(columns),
        tuple(sorted(objective.items())),
        tuple(rows),
        tuple(groups),
        -1 if sense == ObjectiveSense.MAXIMIZE else 1,
    )


def _potts(source, work):
    groups, sign = source.groups, source.sign
    labels = len(groups[0])
    locations = {column: (g, a) for g, group in enumerate(groups) for a, column in enumerate(group)}
    constant = Fraction()
    unary = [[Fraction() for _ in group] for group in groups]
    matrices = {}
    for key, raw_coefficient in source.objective:
        work.charge()
        coefficient = sign * raw_coefficient
        if not key:
            constant += coefficient
        elif len(key) == 1:
            g, a = locations[key[0]]
            unary[g][a] += coefficient
        else:
            (g, a), (h, b) = (locations[column] for column in key)
            if g == h:
                # Distinct members of a one-hot group cannot both be one.
                continue
            if g > h:
                g, h, a, b = h, g, b, a
            matrix = matrices.setdefault(
                (g, h), [[Fraction() for _ in range(labels)] for _ in range(labels)]
            )
            matrix[a][b] += coefficient
    edges = {}
    for (g, h), matrix in matrices.items():
        work.charge(labels * labels)
        residual = matrix[1][1] - matrix[1][0] - matrix[0][1] + matrix[0][0]
        weight = residual / 2
        for a in range(labels):
            for b in range(labels):
                expected = weight * (int(a == b) - int(a == 0) - int(b == 0) + 1)
                actual = matrix[a][b] - matrix[a][0] - matrix[0][b] + matrix[0][0]
                if actual != expected:
                    raise _Decline
        constant += -matrix[0][0] + weight
        for a in range(labels):
            unary[g][a] += matrix[a][0] - weight * int(a == 0)
            unary[h][a] += matrix[0][a] - weight * int(a == 0)
        if weight:
            edges[(g, h)] = weight
    # A common exact rational scale makes the elimination loop integer-only.
    denominator = 1
    for value in itertools.chain((constant,), itertools.chain.from_iterable(unary), edges.values()):
        work.number(value)
        denominator = math.lcm(denominator, value.denominator)
        if denominator.bit_length() > 256:
            raise _Decline

    def scaled(value):
        result = int(value * denominator)
        if result.bit_length() > 512:
            raise _Decline
        return result

    return (
        scaled(constant),
        [[scaled(value) for value in row] for row in unary],
        {edge: scaled(value) for edge, value in edges.items()},
        denominator,
    )


def _eliminate(unary, edges, work):
    """Min-fill bucket elimination and reverse reconstruction; all costs integers."""
    count, labels = len(unary), len(unary[0])
    factors = [((g,), list(cost)) for g, cost in enumerate(unary)]
    factors += [
        (edge, [weight * int(a == b) for a in range(labels) for b in range(labels)])
        for edge, weight in edges.items()
    ]
    live, trace, constant, max_width, transitions = set(range(count)), [], 0, 0, 0
    while live:
        work.charge()
        scopes = {v: set() for v in live}
        adjacency = {v: set() for v in live}
        work.charge(sum(len(scope) ** 2 for scope, _ in factors))
        for scope, _ in factors:
            for v in scope:
                scopes[v].update(scope)
                adjacency[v].update(set(scope) - {v})
        work.charge(
            sum(len(neighbors) * (len(neighbors) - 1) // 2 for neighbors in adjacency.values())
        )

        def priority(v):
            neighbors = sorted(scopes[v] - {v})
            fill = sum(b not in adjacency[a] for a, b in itertools.combinations(neighbors, 2))
            return fill, len(neighbors), v

        vertex = min(live, key=priority)
        neighbors = tuple(sorted(scopes[vertex] - {vertex}))
        entries = labels ** len(neighbors)
        required = entries * labels
        if entries > 16_384 or transitions + required > 100_000:
            raise _Decline
        max_width = max(max_width, len(neighbors))
        selected = [(scope, values) for scope, values in factors if vertex in scope]
        factors = [(scope, values) for scope, values in factors if vertex not in scope]
        positions = {v: i for i, v in enumerate(neighbors)}
        table, choices = [], []
        for assignment in itertools.product(range(labels), repeat=len(neighbors)):
            best, choice = None, 0
            for label in range(labels):
                work.charge()
                cost = 0
                for scope, values in selected:
                    slot = 0
                    for v in scope:
                        slot = slot * labels + (label if v == vertex else assignment[positions[v]])
                    cost += values[slot]
                if cost.bit_length() > 512:
                    raise _Decline
                if best is None or cost < best:
                    best, choice = cost, label
            table.append(best)
            choices.append(choice)
        transitions += required
        trace.append((vertex, neighbors, choices))
        live.remove(vertex)
        if neighbors:
            factors.append((neighbors, table))
        else:
            constant += table[0]
    assignment = [0] * count
    for vertex, neighbors, choices in reversed(trace):
        slot = 0
        for neighbor in neighbors:
            slot = slot * labels + assignment[neighbor]
        assignment[vertex] = choices[slot]
    return (
        constant,
        assignment,
        {
            "potts/eliminations": count,
            "potts/transitions": transitions,
            "potts/max_width": max_width,
            "potts/color_symmetry": 0,
        },
    )


#: The most patterns one NumPy block of an elimination step holds: a quarter of
#: the 16384-pattern limit, so a step at that limit runs in four blocks with
#: deadline reads between them.
_BLOCK = 16_384 // 4


def _canonical(colors):
    names = {}
    pattern = []
    for color in colors:
        if color not in names:
            names[color] = len(names)
        pattern.append(names[color])
    return tuple(pattern), tuple(names)


def _symmetric_plan(count, labels, scopes, work):
    """Fix the min-fill order and refuse an oversized elimination before any table.

    The order, tie-break and charges are those of the elimination itself, which
    depend only on factor scopes. Each step has exactly as many boundary patterns
    and transitions as restricted-growth strings of its width allow, so the
    pattern and transition limits are checked here exactly.
    """
    # by_colors[k] counts the patterns of the current width that use k names.
    by_colors, width_counts = [1], [(1, 1)]
    live, steps, transitions = set(range(count)), [], 0
    scopes = list(scopes)
    while live:
        work.charge()
        adjacency = {v: set() for v in live}
        work.charge(sum(len(scope) ** 2 for scope in scopes))
        for scope in scopes:
            for v in scope:
                adjacency[v].update(set(scope) - {v})
        work.charge(sum(len(ns) * (len(ns) - 1) // 2 for ns in adjacency.values()))

        def priority(v):
            neighbors = sorted(adjacency[v])
            fill = sum(b not in adjacency[a] for a, b in itertools.combinations(neighbors, 2))
            return fill, len(neighbors), v

        vertex = min(live, key=priority)
        neighbors = tuple(sorted(adjacency[vertex]))
        while len(width_counts) <= len(neighbors):
            following = [0] * min(labels + 1, len(by_colors) + 1)
            for k, number in enumerate(by_colors):
                following[k] += k * number
                if k < labels:
                    following[k + 1] += number
            by_colors = following
            width_counts.append(
                (sum(by_colors), sum(n * min(labels, k + 1) for k, n in enumerate(by_colors)))
            )
        patterns, required = width_counts[len(neighbors)]
        transitions += required
        # The arguments name the limit and the step, for tests and diagnosis.
        if patterns > 16_384:
            raise _Decline("patterns", len(steps))
        if transitions > 100_000:
            raise _Decline("transitions", len(steps))
        steps.append((vertex, neighbors))
        scopes = [scope for scope in scopes if vertex not in scope]
        live.remove(vertex)
        if neighbors:
            scopes.append(neighbors)
    return steps, transitions


def _renamed(colors, labels):
    """Rename each row's colors 0, 1, ... in order of first occurrence (int64 rows)."""
    rows = np.arange(len(colors))
    names = np.full((len(colors), labels), -1, dtype=np.int64)
    following = np.zeros(len(colors), dtype=np.int64)
    result = np.empty_like(colors)
    for j in range(colors.shape[1]):
        column = colors[:, j]
        name = names[rows, column]
        new = name < 0
        name[new] = following[new]
        names[rows[new], column[new]] = following[new]
        following += new
        result[:, j] = name
    return result


def _symmetric_eliminate(unary, edges, work):
    """Eliminate color orbits when all unary costs are label-independent.

    Only equality patterns matter. Boundary patterns are restricted-growth
    strings, using at most the available number of labels. An eliminated vertex
    either uses one boundary color or one as-yet-unused color. The order is
    planned first, so a model beyond the fixed limits builds no table.

    The patterns of a step are handled as NumPy arrays of small integers, in
    blocks of at most ``_BLOCK`` patterns. A factor's patterns are keyed by their
    base-``labels`` code, in increasing order. Costs stay exact Python integers
    in object arrays. New patterns are generated and charged in slices of at most
    256; a block's table work is charged per 256 patterns once the block is
    computed. The charges equal those of a pattern-by-pattern count.
    """
    count, labels = len(unary), len(unary[0])
    constant = sum(row[0] for row in unary)
    # A factor is (scope, codes, costs): the codes of its scope's patterns in
    # increasing order, and their costs. An edge has patterns (0, 0) and (0, 1).
    factors = [
        (edge, np.array([0, 1], dtype=np.int64), np.array([weight, 0], dtype=object))
        for edge, weight in edges.items()
    ]
    steps, transitions = _symmetric_plan(count, labels, [scope for scope, _, _ in factors], work)
    trace, max_width, limit = [], 0, 1 << 512

    def charge(counts):
        for first in range(0, len(counts), 256):
            work.charge(int(counts[first : first + 256].sum()))

    # Each width's patterns, in the order of the earlier generator, which is
    # increasing code order, with the number of names each one uses.
    pattern_cache = {0: (np.zeros((1, 0), dtype=np.int64), np.zeros(1, dtype=np.int64))}

    def patterns(width):
        if width not in pattern_cache:
            previous, used = patterns(width - 1)
            options = np.minimum(labels, used + 1)
            rows, names = [], []
            # Slices of at most 256 new patterns, each charged, and the deadline
            # read, as soon as it is built.
            for first in range(0, len(previous), 256 // labels):
                some = options[first : first + 256 // labels]
                parent = first + np.repeat(np.arange(len(some)), some)
                color = np.arange(len(parent)) - np.repeat(np.cumsum(some) - some, some)
                rows.append(np.hstack([previous[parent], color[:, None]]))
                names.append(np.maximum(used[parent], color + 1))
                work.charge(len(parent))
            pattern_cache[width] = (np.vstack(rows), np.concatenate(names))
        return pattern_cache[width]

    def codes_of(rows):
        return rows @ (labels ** np.arange(rows.shape[1] - 1, -1, -1, dtype=np.int64))

    for vertex, neighbors in steps:
        max_width = max(max_width, len(neighbors))
        selected = [factor for factor in factors if vertex in factor[0]]
        factors = [factor for factor in factors if vertex not in factor[0]]
        positions = {v: i for i, v in enumerate(neighbors)}
        terms = [
            (scope.index(vertex), [positions[v] for v in scope if v != vertex], codes, costs)
            for scope, codes, costs in selected
        ]
        assignments, used = patterns(len(neighbors))
        options = np.minimum(labels, used + 1)
        table = np.empty(len(assignments), dtype=object)
        choices = np.zeros(len(assignments), dtype=np.int64)
        for first in range(0, len(assignments), _BLOCK):
            block = assignments[first : first + _BLOCK]
            allowed = options[first : first + _BLOCK]
            total = [np.zeros(len(block), dtype=object) for _ in range(labels)]
            for at, others, codes, costs in terms:
                boundary = block[:, others]
                for color in range(labels):
                    keys = codes_of(_renamed(np.insert(boundary, at, color, axis=1), labels))
                    found = np.searchsorted(codes, keys)
                    if np.any(found >= len(codes)) or np.any(codes[found] != keys):
                        raise _Decline
                    total[color] = total[color] + costs[found]
            best, choice = total[0].copy(), np.zeros(len(block), dtype=np.int64)
            for color in range(1, labels):
                better = (color < allowed) & (total[color] < best).astype(bool)
                best[better] = total[color][better]
                choice[better] = color
            # The first minimum is kept: a later color must be strictly smaller.
            for color in range(labels):
                magnitudes = np.abs(total[color][color < allowed])
                if len(magnitudes) and max(magnitudes) >= limit:
                    raise _Decline
            table[first : first + _BLOCK], choices[first : first + _BLOCK] = best, choice
            charge(allowed)
        codes = codes_of(assignments)
        trace.append((vertex, neighbors, codes, choices))
        if neighbors:
            factors.append((neighbors, codes, table))
        else:
            constant += table[0]
    assignment = [0] * count
    for vertex, neighbors, codes, choices in reversed(trace):
        pattern, actual = _canonical(assignment[v] for v in neighbors)
        code = 0
        for name in pattern:
            code = code * labels + name
        color = int(choices[np.searchsorted(codes, code)])
        assignment[vertex] = (
            actual[color]
            if color < len(actual)
            else next(a for a in range(labels) if a not in actual)
        )
    return (
        constant,
        assignment,
        {
            "potts/eliminations": count,
            "potts/transitions": transitions,
            "potts/max_width": max_width,
            "potts/color_symmetry": 1,
        },
    )


@dataclass(frozen=True)
class PottsProof:
    value: float  # the witness's native objective
    bound: float
    point: tuple
    stats: dict


def certify(model, *, deadline, starts=tuple, gap_tolerance=1e-4, abs_gap_tolerance=None):
    """Return a completed source-owned exact optimum or None; never a partial bound.

    ``starts`` returns the possible incumbents before search
    (:func:`discopt.solvers._publication.start_points`); it is called only once a
    completed proof needs its publication check. The tolerances are the solve's.
    The optimum is published only through
    :func:`discopt.solvers._publication.exact_optimum`, and only if the whole
    attempt, that check included, ends before ``deadline``.

    Prints the feature's marker line when ``DISCOPT_FEATURE_MARKERS=1``: applicable
    means the source has the Potts form, acted means a proof is returned.
    """
    started = time.perf_counter()
    admitted: list[bool] = []
    proof = None
    try:
        proof = _certify(model, deadline, admitted, starts, gap_tolerance, abs_gap_tolerance)
        return proof
    finally:
        feature_marker(
            "potts-elimination",
            applicable=admitted,
            acted=proof is not None,
            seconds=time.perf_counter() - started,
        )


def _certify(model, deadline, admitted, starts, gap_tolerance, abs_gap_tolerance):
    """The attempt itself. Appends to ``admitted`` once the Potts form is read."""
    work = _Work(deadline)
    try:
        source = _capture(model, work)
        constant, unary, edges, denominator = _potts(source, work)
        admitted.append(True)
        if all(len(set(row)) == 1 for row in unary):
            cost, colors, stats = _symmetric_eliminate(unary, edges, work)
        else:
            cost, colors, stats = _eliminate(unary, edges, work)
        normalized_value = Fraction(constant + cost, denominator)
        point = [0] * sum(v.size for v in model._variables)
        for group, label in zip(source.groups, colors):
            point[group[label]] = 1

        def evaluate(polynomial):
            total = Fraction()
            for key, coefficient in polynomial:
                work.charge()
                if all(point[column] for column in key):
                    total += coefficient
            return total

        value = evaluate(source.objective)
        if value * source.sign != normalized_value or any(evaluate(row) for row in source.rows):
            raise _Decline
        numerical_value = float(value)
        if not math.isfinite(numerical_value) or Fraction(numerical_value) != value:
            raise _Decline
        # Re-read the source before publication, including every original row and
        # bound. A changed source cannot borrow an earlier optimum or witness.
        if _capture(model, work) != source:
            raise _Decline
        work.charge()
    except (ArithmeticError, _Decline):
        return None
    # The exact value is an optimum of the parsed source. It is published only if
    # Discopt's own evaluator prices the witness within the closing gap of it and no
    # known point prices below it. The witness is stored exactly (0 or 1), so its
    # stored objective is the exact value itself.
    from discopt.solvers._publication import _drop_new_caches, exact_optimum

    if _clock() >= deadline:
        return None
    before = set(vars(model))
    try:
        published = exact_optimum(
            model,
            np.asarray(point, dtype=np.float64),
            numerical_value,
            stored=(value, value),
            gap_tolerance=float(gap_tolerance),
            abs_gap_tolerance=abs_gap_tolerance,
            exact=value,
            starts=starts(),
        )
    except Exception:  # noqa: BLE001 - any failure leaves the ordinary solve
        published = None
    if published is not None and _clock() >= deadline:
        # The check finished after the allowance; publish nothing.
        _drop_new_caches(model, before)
        published = None
    if published is None:
        return None
    objective, bound = published
    stats["potts/activated"] = 1
    return PottsProof(objective, bound, tuple(point), stats)
