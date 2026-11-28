"""Complete bounded Boolean search after an exact reflection section.

This optional original-model route owns no partial bound or changed domain.
Every source constant is its exact binary64 value. A refusal leaves the model
unchanged; only a fully searched section and exact original attainer return.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np

from discopt._feature_markers import feature_marker
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    Model,
    Objective,
    ObjectiveSense,
    SolveResult,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)
from discopt.solvers._gap import BOUND_INF

_MASS = 1 << 30
_BYTES = 160 << 20
_SEMANTICS = (
    "_parameters",
    "_builder",
    "_builder_linear_blocks",
    "_builder_linear_objective",
    "_builder_quadratic_objective",
    "_complementarities",
    "_gdp_factory_disjunctions",
    "_gdp_factory_disjuncts",
    "_atan2_preconditions",
    "_piecewise_domains",
    "_ro_sign_preconditions",
)


class Refusal(Exception):
    """Unsupported input or incomplete optional work supplies no certificate."""


@dataclass
class Budget:
    deadline: float | None = None
    source: int = 0
    pivots: int = 0
    search: int = 0

    def check(self):
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise Refusal("deadline")

    def charge(self, amount=1, kind="source"):
        if amount < 0:
            raise Refusal("invalid work charge")
        value = getattr(self, kind) + amount
        setattr(self, kind, value)
        limit = {"source": 3_000_000, "pivots": 150_000_000, "search": 2_000_000_000}[kind]
        if value > limit:
            raise Refusal(kind + " allowance")
        self.check()


class Reader:
    """Bounded scalar DAG expansion, retaining every operand's domain."""

    def __init__(self, variables, budget, carrier):
        self.columns = {id(v): i for i, v in enumerate(variables)}
        self.budget = budget
        self.memo = {}
        self.records = 0
        self.carrier_bit = 0 if carrier is None else 1 << carrier

    def rational(self, value):
        self.budget.charge()
        value = Q(value)
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 512:
            raise Refusal("coefficient bits")
        return value

    def add(self, result, mask, value):
        self.budget.charge()
        value = self.rational(result.get(mask, 0) + value)
        if value:
            result[mask] = value
            if len(result) > 20_000:
                raise Refusal("polynomial terms")
        else:
            result.pop(mask, None)

    def literal(self, node):
        if type(node) is not Constant or node.shape != ():
            raise Refusal("literal scalar required")
        value = float(node.value)
        if not math.isfinite(value):
            raise Refusal("nonfinite literal")
        return self.rational(value)

    def read(self, root):
        stack = [(root, False, 0)]
        active = set()
        while stack:
            self.budget.charge()
            node, ready, depth = stack.pop()
            key = id(node)
            if key in self.memo:
                continue
            if depth > 128 or len(self.memo) + len(active) > 200_000:
                raise Refusal("expression allowance")
            kind = type(node)
            shape = getattr(node, "shape", None)
            if shape != () and not (
                shape is None and kind in (BinaryOp, UnaryOp, SumOverExpression)
            ):
                raise Refusal("scalar source required")
            if kind is Constant:
                result = {0: self.literal(node)}
            elif kind is Variable:
                if key not in self.columns:
                    raise Refusal("foreign variable")
                result = {1 << self.columns[key]: Q(1)}
            else:
                if kind is BinaryOp and node.op in ("+", "-", "*", "/", "**"):
                    children = (node.left, node.right)
                    if node.op == "/" and self.literal(node.right) == 0:
                        raise Refusal("zero divisor")
                    if node.op == "**" and self.literal(node.right) not in (0, 1, 2, 3, 4):
                        raise Refusal("polynomial power required")
                elif kind is UnaryOp and node.op == "neg":
                    children = (node.operand,)
                elif kind is SumOverExpression:
                    children = node.terms
                else:
                    raise Refusal("polynomial syntax required")
                if len(children) > 4096:
                    raise Refusal("source fanout")
                if not ready:
                    if key in active:
                        raise Refusal("cyclic expression")
                    active.add(key)
                    if len(stack) + len(children) > 200_000:
                        raise Refusal("pending expression storage")
                    self.budget.charge(len(children))
                    stack.append((node, True, depth))
                    stack.extend((child, False, depth + 1) for child in reversed(children))
                    continue
                active.remove(key)
                if kind is SumOverExpression:
                    result = {}
                    for child in children:
                        for mask, coefficient in self.memo[id(child)].items():
                            self.add(result, mask, coefficient)
                elif kind is UnaryOp:
                    result = {mask: -c for mask, c in self.memo[id(node.operand)].items()}
                else:
                    left, right = (self.memo[id(child)] for child in children)
                    if node.op in ("+", "-"):
                        self.budget.charge(len(left))
                        result = dict(left)
                        for mask, coefficient in right.items():
                            self.add(result, mask, coefficient if node.op == "+" else -coefficient)
                    elif node.op == "/":
                        result = {
                            mask: self.rational(c / self.literal(node.right))
                            for mask, c in left.items()
                        }
                    else:
                        if node.op == "*":
                            factors = (left, right)
                        else:
                            factors = (left,) * int(self.literal(node.right))
                        result = {0: Q(1)}
                        for factor in factors:
                            product = {}
                            for a, ca in result.items():
                                for b, cb in factor.items():
                                    if (a & self.carrier_bit and b) or (b & self.carrier_bit and a):
                                        raise Refusal("nonlinear continuous carrier")
                                    # Repeated binary factors are reduced only after
                                    # capture verified every column's full domain.
                                    self.add(product, a | b, self.rational(ca * cb))
                            result = product
            self.records += len(result)
            if self.records > 500_000:
                raise Refusal("cached polynomial storage")
            self.memo[key] = result
        return self.memo[id(root)]


def _capture(model, budget):
    if (
        type(model) is not Model
        or type(model._objective) is not Objective
        or model._objective.sense not in (ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE)
    ):
        raise Refusal("original model required")
    if any(getattr(model, name, None) for name in _SEMANTICS):
        raise Refusal("additional model semantics")
    if model._num_builder_constraint_rows() or len(model._constraints) > 1:
        raise Refusal("original row scope")
    if not 25 <= len(model._variables) <= 37:
        raise Refusal("column scope")
    variables = tuple(model._variables)
    if not 25 <= len(variables) <= 37 or len({v.name for v in variables}) != len(variables):
        raise Refusal("column scope")
    carrier = None
    descriptors = []
    for i, variable in enumerate(variables):
        budget.charge()
        if type(variable) is not Variable or variable.model is not model or variable.shape != ():
            raise Refusal("owned scalar columns required")
        lower, upper = float(variable.lb), float(variable.ub)
        if variable.var_type in (VarType.BINARY, VarType.INTEGER) and (lower, upper) == (0, 1):
            pass
        elif (
            variable.var_type == VarType.CONTINUOUS
            and carrier is None
            and lower == -math.inf
            and upper == math.inf
        ):
            carrier = i
        else:
            raise Refusal("full Boolean domains and free carrier required")
        descriptors.append((id(variable), variable.name, variable.var_type, lower, upper))
    if not 25 <= len(variables) - int(carrier is not None) <= 36:
        raise Refusal("binary dimension")
    # The reader never applies Boolean idempotence to the continuous carrier:
    # it is rejected below if any expression operation can multiply it.
    reader = Reader(variables, budget, carrier)
    original = reader.read(model._objective.expression)
    rows = []
    row_descriptors = []
    for row in model._constraints:
        if type(row) is not Constraint or row.sense not in ("<=", ">=", "==") or row.rhs != 0:
            raise Refusal("ordinary normalized row required")
        body = reader.read(row.body)
        rows.append((body, row.sense))
        row_descriptors.append((id(row), id(row.body), row.sense, row.rhs))
    sign = -1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1
    relation = None
    if carrier is None:
        if rows:
            raise Refusal("reflection section cannot drop side rows")
        polynomial = {mask: sign * value for mask, value in original.items()}
    else:
        bit = 1 << carrier
        if len(rows) != 1 or set(original) - {0, bit} or abs(original.get(bit, 0)) != 1:
            raise Refusal("isolated unit objective carrier required")
        body, sense = rows[0]
        coefficient = body.get(bit, 0)
        if abs(coefficient) != 1 or any(mask & bit and mask != bit for mask in body):
            raise Refusal("unit affine carrier row required")
        derivative = sign * original[bit] / coefficient
        if (sense == "<=" and derivative >= 0) or (sense == ">=" and derivative <= 0):
            raise Refusal("nonbinding objective carrier")
        rest = {mask: value for mask, value in body.items() if mask != bit}
        relation = (rest, coefficient)
        factor = -sign * original[bit] / coefficient
        polynomial = {mask: factor * value for mask, value in rest.items()}
        polynomial[0] = polynomial.get(0, 0) + sign * original.get(0, 0)
    binary = tuple(i for i in range(len(variables)) if i != carrier)
    compressed = {}
    for mask, coefficient in polynomial.items():
        budget.charge()
        if coefficient.denominator != 1 or mask.bit_count() > 4:
            raise Refusal("integer degree-four source required")
        compact = sum(1 << j for j, i in enumerate(binary) if mask >> i & 1)
        if coefficient:
            compressed[compact] = int(coefficient)
    snapshot = (
        tuple(descriptors),
        id(model._objective),
        id(model._objective.expression),
        model._objective.sense,
        tuple(row_descriptors),
        original,
        rows,
        compressed,
    )
    return variables, binary, carrier, relation, sign, snapshot


def _reflection_basis(polynomial, n, budget):
    walsh = {}
    for mask, coefficient in polynomial.items():
        budget.charge()
        value = coefficient * (16 >> mask.bit_count())
        subset = mask
        while True:
            budget.charge()
            walsh[subset] = walsh.get(subset, 0) + (-value if subset.bit_count() % 2 else value)
            if not subset:
                break
            subset = (subset - 1) & mask
    rows = {}
    for mask, coefficient in walsh.items():
        if not coefficient:
            continue
        budget.charge()
        row = mask
        while row:
            budget.charge()
            pivot = row.bit_length() - 1
            if pivot in rows:
                row ^= rows[pivot]
            else:
                rows[pivot] = row
                break
    free = [i for i in range(n) if i not in rows]
    if not 1 <= len(free) <= 3:
        raise Refusal("reflection dimension")
    basis = []
    for column in free:
        vector = 1 << column
        for pivot in sorted(rows):
            if (rows[pivot] & vector).bit_count() % 2:
                vector |= 1 << pivot
        # Recheck every nonzero Fourier character, rather than trusting row
        # reduction or an empirical objective comparison.
        budget.charge(len(walsh))
        if any(
            coefficient and (mask & vector).bit_count() % 2 for mask, coefficient in walsh.items()
        ):
            raise ArithmeticError("reflection basis failed original Fourier equations")
        basis.append(vector)
    return basis


def _rank(columns):
    rows = {}
    for column in columns:
        while column:
            pivot = column.bit_length() - 1
            if pivot in rows:
                column ^= rows[pivot]
            else:
                rows[pivot] = column
                break
    return len(rows)


def _section(polynomial, n, basis, budget):
    keys = np.array([mask for mask in polynomial if mask], dtype=np.uint64)
    if not keys.size:
        raise Refusal("nonconstant objective required")
    lower = np.array([(int(mask) & -int(mask)).bit_length() - 1 for mask in keys], dtype=np.int8)
    upper = np.array([int(mask).bit_length() - 1 for mask in keys], dtype=np.int8)
    span = upper - lower + 1
    columns = [sum(((row >> i) & 1) << j for j, row in enumerate(basis)) for i in range(n)]
    best = None
    for pivots in itertools.combinations(range(n), len(basis)):
        budget.charge(1, "pivots")
        if _rank(columns[i] for i in pivots) != len(basis):
            continue
        budget.charge(len(keys), "pivots")
        mask = sum(1 << i for i in pivots)
        live = (keys & np.uint64(mask)) == 0
        lengths = span.copy()
        for pivot in pivots:
            lengths -= (lower < pivot) & (pivot < upper)
        candidate = (int(lengths[live].max(initial=0)), int(np.count_nonzero(live)), pivots)
        if best is None or candidate < best:
            best = candidate
    if best is None or best[0] > 24:
        raise Refusal("reduced reach")
    pivots = best[2]
    keep = tuple(i for i in range(n) if i not in pivots)
    pivot_mask = sum(1 << i for i in pivots)
    result = {}
    for mask, coefficient in polynomial.items():
        budget.charge()
        if not mask & pivot_mask:
            reduced = sum(1 << j for j, i in enumerate(keep) if mask >> i & 1)
            result[reduced] = coefficient
    actual = max((m.bit_length() - (m & -m).bit_length() + 1 for m in result if m), default=0)
    if actual != best[0]:
        raise ArithmeticError("section reach reconstruction failed")
    return result, keep, pivots, actual


def _zeta(table, width, budget):
    for bit in range(width):
        budget.charge(table.size // 2, "search")
        step = 1 << bit
        view = table.reshape(-1, 2 * step)
        np.add(view[:, :step], view[:, step:], out=view[:, step:])


def _window(polynomial, n, width, budget):
    """Complete sliding-window minimization with one packed bit per decision."""
    if n == 0:
        return polynomial.get(0, 0), [], {"bytes": 0, "reach": 0}
    retained = min(max(width - 1, 1), n)
    size = 1 << retained
    trace_bytes = (n - retained) * ((size + 7) // 8)
    needed = 3 * size * 4 + size + trace_bytes
    if needed > _BYTES:
        raise Refusal("DP memory")
    groups = [[] for _ in range(n)]
    current = np.zeros(size, dtype=np.int32)
    for mask, coefficient in polynomial.items():
        budget.charge()
        if not mask or mask.bit_length() <= retained:
            current[mask] += coefficient
        else:
            groups[mask.bit_length() - 1].append((mask, coefficient))
    _zeta(current, retained, budget)
    traces = []
    for index in range(retained, n):
        budget.check()
        stage = np.zeros(size, dtype=np.int32)
        offset = index - retained
        for mask, coefficient in groups[index]:
            budget.charge()
            if mask & ((1 << offset) - 1):
                raise ArithmeticError("forgotten source factor")
            local = (mask ^ (1 << index)) >> offset
            stage[local] += coefficient
        _zeta(stage, retained, budget)
        following = np.empty(size, dtype=np.int32)
        choices = np.empty(size, dtype=np.bool_)
        half = size // 2
        budget.charge(3 * size, "search")
        np.minimum(current[::2], current[1::2], out=following[:half])
        np.less(current[1::2], current[::2], out=choices[:half])
        np.add(stage, current, out=stage)
        np.minimum(stage[::2], stage[1::2], out=following[half:])
        np.less(stage[1::2], stage[::2], out=choices[half:])
        traces.append(np.packbits(choices, bitorder="little"))
        del choices, stage
        current = following
    state = int(np.argmin(current))
    value = int(current[state])
    point = [0] * n
    for bit in range(retained):
        point[n - retained + bit] = (state >> bit) & 1
    for index in range(n - 1, retained - 1, -1):
        budget.charge()
        trace = traces[index - retained]
        oldest = (int(trace[state >> 3]) >> (state & 7)) & 1
        point[index - retained] = oldest
        state = ((state & ((1 << (retained - 1)) - 1)) << 1) | oldest
    budget.check()
    return value, point, {"bytes": needed, "reach": width}


def minimize(polynomial, n, budget=None, *, production=True):
    """Exact kernel; small dimensions are exposed only to independent tests."""
    budget = budget or Budget()
    budget.check()
    if not (25 <= n <= 36 if production else 1 <= n <= 36):
        raise Refusal("binary dimension")
    if len(polynomial) > 20_000 or any(
        type(mask) is not int
        or mask < 0
        or mask >> n
        or type(c) is not int
        or mask.bit_count() > 4
        or abs(c) >= _MASS
        for mask, c in polynomial.items()
    ):
        raise Refusal("integer degree-four source")
    if sum(abs(c) for c in polynomial.values()) >= _MASS:
        raise Refusal("source mass")
    if (
        production
        and max(
            (m.bit_length() - (m & -m).bit_length() + 1 for m, c in polynomial.items() if m and c),
            default=0,
        )
        <= 16
    ):
        raise Refusal("ordinary small-reach source")
    basis = _reflection_basis(polynomial, n, budget)
    reduced, keep, pivots, width = _section(polynomial, n, basis, budget)
    value, compressed, stats = _window(reduced, len(keep), width, budget)
    point = [0] * n
    for index, original in enumerate(keep):
        point[original] = compressed[index]
    assignment = sum(bit << i for i, bit in enumerate(point))
    replay = sum(c for mask, c in polynomial.items() if assignment & mask == mask)
    budget.charge(len(polynomial))
    if replay != value:
        raise ArithmeticError("original objective does not attain section minimum")
    return value, point, dict(stats, pivots=pivots, reflections=len(basis))


def try_reflection_rescue(
    model, *, started, deadline, gap_tolerance=1e-4, abs_gap_tolerance=None, starts=()
):
    """Return a checked exact result, or decline without modifying ``model``.

    The caller's gap tolerances decide publication as a proved optimum
    (:func:`discopt.solvers._publication.exact_optimum`). The caller admits no
    start point; ``starts`` holds the model's last solve, if any. Prints the feature's marker line:
    applicable means the source was captured, acted means a checked result is
    returned.
    """
    gate_started = time.perf_counter()
    captured = []
    result = None
    try:
        result = _try_reflection_rescue(
            model, started, deadline, captured, gap_tolerance, abs_gap_tolerance, starts
        )
        return result
    finally:
        feature_marker(
            "reflection-rescue",
            applicable=captured,
            acted=result is not None,
            seconds=time.perf_counter() - gate_started,
        )


def _try_reflection_rescue(
    model, started, deadline, captured, gap_tolerance, abs_gap_tolerance, starts
):
    budget = Budget(deadline)
    try:
        variables, binary, carrier, relation, sign, snapshot = _capture(model, budget)
        captured.append(True)
        polynomial = snapshot[-1]
        value, bits, stats = minimize(polynomial, len(binary), budget)
        point = [Q(0)] * len(variables)
        for index, column in enumerate(binary):
            point[column] = Q(bits[index])

        def evaluate(poly):
            result = Q(0)
            for mask, coefficient in poly.items():
                budget.charge()
                term = coefficient
                while mask:
                    budget.charge()
                    bit = mask & -mask
                    term *= point[bit.bit_length() - 1]
                    mask ^= bit
                    if max(term.numerator.bit_length(), term.denominator.bit_length()) > 1024:
                        raise Refusal("point evaluation arithmetic")
                result += term
                if max(result.numerator.bit_length(), result.denominator.bit_length()) > 1024:
                    raise Refusal("point evaluation arithmetic")
            return result

        if carrier is not None:
            rest, coefficient = relation
            point[carrier] = -evaluate(rest) / coefficient
        original, rows = snapshot[-3:-1]
        for row, sense in rows:
            residual = evaluate(row)
            if (
                (sense == "==" and residual != 0)
                or (sense == "<=" and residual > 0)
                or (sense == ">=" and residual < 0)
            ):
                raise ArithmeticError("original row does not contain attaining point")
        exact = evaluate(original)
        if sign * exact != value:
            raise ArithmeticError("original objective disagrees with complete proof")
        output = float(exact)
        if not math.isfinite(output) or abs(output) >= BOUND_INF or Q(output) != exact:
            raise Refusal("public objective representation")
        floats = [float(v) for v in point]
        if any(not math.isfinite(v) or Q(v) != exact_v for v, exact_v in zip(floats, point)):
            raise Refusal("public point representation")
        if _capture(model, budget)[-1] != snapshot:
            raise Refusal("original source changed")
        from discopt.solvers._gap import reported_gap
        from discopt.solvers._publication import exact_optimum

        published = exact_optimum(
            model,
            floats,
            output,
            stored=(exact, exact),  # the floats equal the exact point
            gap_tolerance=gap_tolerance,
            abs_gap_tolerance=abs_gap_tolerance,
            starts=starts,
        )
        if published is None:
            raise Refusal("publication as a proved optimum")
        objective, bound = published
        budget.check()
        elapsed = time.perf_counter() - started
        return SolveResult(
            status="optimal",
            objective=objective,
            bound=bound,
            gap=reported_gap(objective, bound),
            x={v.name: np.asarray(floats[i]) for i, v in enumerate(variables)},
            wall_time=elapsed,
            python_time=elapsed,
            node_count=0,
            gap_certified=True,
            bound_valid=True,
            bound_source="exact_search",
            termination="exhausted",
            algorithm_route="reflection-rescue: exact Boolean section",
            solver_stats={
                "reflection_rescue/solved": 1,
                "reflection_rescue/reflections": stats["reflections"],
                "reflection_rescue/reach": stats["reach"],
                "reflection_rescue/dp_bytes": stats["bytes"],
            },
        )
    except Refusal:
        return None
