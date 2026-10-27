"""Exact three-candidate optimization on a dense binary resource image.

An original affine capacity supplies the resource direction. Exact quadratic
recomposition and carry-fee bounds retain every minimizing resource in a small
interval, without enumerating the image. The optional result is published only
when its point attains that bound in every original row. See docs/dev/resource-band.md.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction as Q
from math import gcd

import numpy as np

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

# These stores contain semantics outside the scalar original row inventory.
_EXTRA_SEMANTICS = (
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


class _Decline(Exception):
    """Unsupported source or exhausted allowance, without any authority."""


class _Reader:
    """Bounded exact scalar polynomial DAG capture, including erased operands."""

    def __init__(self, variables, deadline):
        self.columns = {id(v): i for i, v in enumerate(variables)}
        self.deadline = deadline
        self.work = 0
        self.records = 0
        self.edges = 0
        self.polys = {}
        self.nodes = {}

    def step(self, amount=1):
        self.work += amount
        if self.work > 200_000 or time.perf_counter() >= self.deadline:
            raise _Decline("work or deadline")

    def exact(self, value):
        self.step()
        value = Q(value)
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 512:
            raise _Decline("exact arithmetic size")
        return value

    @staticmethod
    def children(node):
        kind = type(node)
        if kind is BinaryOp and node.op in ("+", "-", "*", "/", "**"):
            return node.left, node.right
        if kind is UnaryOp and node.op == "neg":
            return (node.operand,)
        if kind is SumOverExpression and type(node.terms) in (list, tuple):
            if len(node.terms) <= 1024:
                return tuple(node.terms)
        if kind in (Constant, Variable):
            return ()
        raise _Decline("scalar polynomial syntax or fanout")

    def signature(self, node):
        kind = type(node)
        children = self.children(node)  # Cap fanout before making a signature.
        if kind is Constant:
            if (
                type(node.value) is not np.ndarray
                or node.value.shape != ()
                or node.value.dtype != np.float64
            ):
                raise _Decline("scalar literal")
            value = float(node.value)
            if not math.isfinite(value):
                raise _Decline("finite literal")
            return kind, value.hex()
        if kind is Variable:
            return (
                kind,
                node.shape,
                id(node.model),
                node.name,
                node.var_type,
                float(node.lb),
                float(node.ub),
                node._index,
            )
        # Never ask a shared DAG to recursively infer its shape. Every leaf is
        # checked scalar, and only scalar-preserving arithmetic is supported.
        return kind, getattr(node, "op", None), tuple(id(v) for v in children)

    def merge(self, terms):
        result = {}
        for polynomial, scale in terms:
            for key, value in polynomial.items():
                self.step()
                result[key] = self.exact(result.get(key, Q(0)) + value * scale)
        return {key: value for key, value in result.items() if value}

    def product(self, left, right):
        result = {}
        for a, av in left.items():
            for b, bv in right.items():
                self.step()
                key = tuple(sorted(set(a + b)))  # All declared coordinates binary.
                if len(key) > 2:
                    raise _Decline("quadratic binary polynomial required")
                result[key] = self.exact(result.get(key, Q(0)) + av * bv)
        return {key: value for key, value in result.items() if value}

    def polynomial(self, root):
        visiting = set()
        stack = [(root, False)]
        while stack:
            self.step()
            node, ready = stack.pop()
            key = id(node)
            if key in self.polys:
                continue
            if not ready:
                if key in visiting or len(self.nodes) >= 4096:
                    raise _Decline("cyclic or oversized source DAG")
                signature = self.signature(node)
                self.nodes[key] = node, signature
                children = self.children(node)
                self.edges += len(children)
                if self.edges > 8192:
                    raise _Decline("source edge allowance")
                if type(node) is Constant:
                    result = {(): self.exact(float(node.value))}
                elif type(node) is Variable:
                    if key not in self.columns:
                        raise _Decline("foreign variable")
                    result = {(self.columns[key],): Q(1)}
                else:
                    # Reject nonliteral divisions/exponents before combining;
                    # every other operand is still parsed even under zero.
                    if type(node) is BinaryOp and node.op in ("/", "**"):
                        if type(node.right) is not Constant or node.right.value.shape != ():
                            raise _Decline("literal denominator or exponent required")
                    visiting.add(key)
                    stack.append((node, True))
                    stack.extend((child, False) for child in reversed(children))
                    continue
            else:
                visiting.remove(key)
                if self.signature(node) != self.nodes[key][1]:
                    raise _Decline("source changed during capture")
                if type(node) is SumOverExpression:
                    result = self.merge((self.polys[id(v)], Q(1)) for v in node.terms)
                elif type(node) is UnaryOp:
                    result = self.merge(((self.polys[id(node.operand)], Q(-1)),))
                else:
                    left, right = self.polys[id(node.left)], self.polys[id(node.right)]
                    if node.op in ("+", "-"):
                        result = self.merge(((left, Q(1)), (right, Q(1 if node.op == "+" else -1))))
                    elif node.op == "*":
                        result = self.product(left, right)
                    elif node.op == "/":
                        divisor = right.get((), Q(0))
                        if not divisor:
                            raise _Decline("zero divisor")
                        result = self.merge(((left, self.exact(1 / divisor)),))
                    else:
                        exponent = right.get((), Q(0))
                        if exponent not in (0, 1, 2):
                            raise _Decline("quadratic literal exponent")
                        result = (
                            {(): Q(1)}
                            if exponent == 0
                            else left.copy()
                            if exponent == 1
                            else self.product(left, left)
                        )
            self.records += len(result)
            if len(result) > 1024 or self.records > 65_536:
                raise _Decline("polynomial storage")
            self.polys[key] = result
        return self.polys[id(root)]

    def unchanged(self):
        for node, signature in self.nodes.values():
            self.step()
            if self.signature(node) != signature:
                raise _Decline("changed expression source")


def _metadata(model):
    if (
        type(model) is not Model
        or type(model._objective) is not Objective
        or getattr(model._objective, "_is_placeholder", False)
        or not 2 <= len(model._variables) <= 32
        or not 1 <= len(model._constraints) <= 64
        or any(getattr(model, name, None) for name in _EXTRA_SEMANTICS)
    ):
        raise _Decline("whole scalar source required")
    if model._objective.sense not in (ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE):
        raise _Decline("objective sense")
    columns = []
    names = set()
    for i, v in enumerate(model._variables):
        if (
            type(v) is not Variable
            or v.shape != ()
            or v.model is not model
            or v._index != i
            or v.var_type not in (VarType.BINARY, VarType.INTEGER)
            or float(v.lb) != 0
            or float(v.ub) != 1
            or v.name in names
        ):
            raise _Decline("complete declared binary coordinates required")
        names.add(v.name)
        columns.append((id(v), v.name, v.var_type, float(v.lb), float(v.ub)))
    rows = []
    for row in model._constraints:
        if type(row) is not Constraint or row.sense not in ("<=", ">=", "==") or row.rhs != 0:
            raise _Decline("ordinary original rows required")
        rows.append((id(row), id(row.body), row.sense, row.rhs))
    return (
        tuple(columns),
        tuple(rows),
        (id(model._objective), id(model._objective.expression), model._objective.sense),
    )


def _capacity(poly, sense, n, reader):
    if any(len(key) > 1 for key in poly):
        return None
    sign = -1 if sense == ">=" else 1
    coefficients = [poly.get((i,), Q(0)) * sign for i in range(n)]
    if sense == "==" and all(c <= 0 for c in coefficients):
        sign = -sign
        coefficients = [-c for c in coefficients]
    if any(c < 0 for c in coefficients) or not any(coefficients):
        return None
    scale = 1
    for coefficient in coefficients:
        scale = int(
            reader.exact(scale // gcd(scale, coefficient.denominator) * coefficient.denominator)
        )
    weights = [int(reader.exact(c * scale)) for c in coefficients]
    divisor = gcd(*weights)
    weights = tuple(w // divisor for w in weights)
    # Rounding DOWN an exact rational upper bound is valid because this resource
    # is integral at every admitted point; no equality equivalence is claimed.
    capacity = int(reader.exact(-sign * poly.get((), Q(0)) * scale / divisor) // 1)
    if not 0 <= capacity <= 1_000_000 or any(w > capacity for w in weights):
        return None
    return weights, capacity


def _resource_objective(poly, weights, reader):
    positive = [i for i, w in enumerate(weights) if w]
    if len(positive) < 2:
        return None
    i, j = positive[:2]
    curvature = reader.exact(poly.get((i, j), Q(0)) / (2 * weights[i] * weights[j]))
    if curvature <= 0:
        return None
    for i in range(len(weights)):
        for j in range(i + 1, len(weights)):
            reader.step()
            if poly.get((i, j), Q(0)) != reader.exact(2 * curvature * weights[i] * weights[j]):
                return None
    fees = tuple(
        reader.exact(poly.get((i,), Q(0)) - curvature * w * w) for i, w in enumerate(weights)
    )
    return curvature, fees, poly.get((), Q(0))


def _band_optimum(weights, capacity, curvature, fees, constant, reader):
    """Return an exact value and original mask, or decline before enumeration."""
    groups = {}
    zero_mask = 0
    for i, weight in enumerate(weights):
        reader.step()
        if weight:
            groups.setdefault(weight, []).append(i)
        elif fees[i] < 0:
            zero_mask |= 1 << i
    ordered = []
    total = 0
    base = min(groups)
    lower_fee = Q(0)
    for weight in sorted(groups):
        reader.step()
        if weight != base + total:
            raise _Decline("non-dense mixed radix")
        indices = tuple(sorted(groups[weight], key=lambda i: (fees[i], i)))
        group_fee = reader.exact(sum((fees[i] for i in indices), Q(0)))
        ordered.append((weight, indices, lower_fee))
        lower_fee = reader.exact(lower_fee + group_fee)
        total += weight * len(indices)
    last = min(capacity // base, total // base)
    if last == 0:
        return (
            reader.exact(
                constant + sum(fees[i] for i in range(len(weights)) if zero_mask >> i & 1)
            ),
            zero_mask,
            1,
            1,
        )

    def extrema(lo, hi):
        smallest = largest = None
        for weight, indices, lower in ordered:
            reader.step()
            period, radix = weight // base, len(indices) + 1
            first, end = (lo + period) // period, hi // period
            if first > end:
                continue
            qa, ra = divmod(first, radix)
            qb, rb = divmod(end, radix)
            if qa == qb:
                low, high = max(1, ra), rb
            else:
                low = 1 if qb - qa >= 2 or rb >= 1 else max(1, ra)
                high = radix - 1
            if low <= high:
                a, b = (
                    reader.exact(fees[indices[low - 1]] - lower),
                    reader.exact(fees[indices[high - 1]] - lower),
                )
                smallest = a if smallest is None else min(smallest, a)
                largest = b if largest is None else max(largest, b)
        if smallest is None:
            raise ArithmeticError("nonempty dense interval has no edge")
        return smallest, largest

    step = reader.exact(2 * curvature * base * base)
    offset = reader.exact(curvature * base * base)
    lo, hi = 0, last
    passes = 0
    for _ in range(2):
        minimum, maximum = extrema(lo, hi)
        lo_new = int(-(reader.exact(offset + maximum) // step))
        hi_new = int(reader.exact(-offset - minimum) // step) + 1
        lo, hi = min(hi, max(lo, lo_new)), min(hi, max(lo, hi_new))
        passes += 1
        if hi - lo < 3:
            break
    if hi - lo >= 3:
        raise _Decline("more than three resource candidates")
    best = None
    for ordinal in range(lo, hi + 1):  # Gate above proves at most three iterations.
        reader.step()
        quotient, mask = ordinal, zero_mask
        for _, indices, _ in ordered:
            quotient, count = divmod(quotient, len(indices) + 1)
            for i in indices[:count]:
                mask |= 1 << i
        resource = sum(w for i, w in enumerate(weights) if mask >> i & 1)
        value = reader.exact(
            constant
            + curvature * resource * resource
            + sum(fees[i] for i in range(len(weights)) if mask >> i & 1)
        )
        proposal = value, mask
        if best is None or proposal < best:
            best = proposal
    return *best, passes, hi - lo + 1


def solve_resource_band(model, *, started, deadline):
    """Prove a complete original optimum, or leave the ordinary solver alone."""
    try:
        original_metadata = _metadata(model)
        reader = _Reader(model._variables, deadline)
        original = reader.polynomial(model._objective.expression)
        sign = 1 if model._objective.sense is ObjectiveSense.MINIMIZE else -1
        normalized = {k: reader.exact(sign * v) for k, v in original.items()}
        rows = [(row.sense, reader.polynomial(row.body)) for row in model._constraints]
        attempts = 0
        for sense, polynomial in rows:
            reader.step()
            premise = _capacity(polynomial, sense, len(model._variables), reader)
            if premise is None:
                continue
            attempts += 1
            if attempts > 4:
                raise _Decline("capacity attempt allowance")
            weights, capacity = premise
            objective = _resource_objective(normalized, weights, reader)
            if objective is None:
                continue
            curvature, fees, constant = objective
            try:
                value, mask, passes, candidates = _band_optimum(
                    weights, capacity, curvature, fees, constant, reader
                )
            except _Decline:
                # A non-dense direction or wide band does not rule out another
                # checked capacity. A spent shared budget still aborts here.
                reader.step()
                continue
            point = tuple((mask >> i) & 1 for i in range(len(weights)))

            def evaluate(poly):
                answer = Q(0)
                for key, coefficient in poly.items():
                    reader.step()
                    if all(point[i] for i in key):
                        answer = reader.exact(answer + coefficient)
                return answer

            # This is a containing resource relaxation, not every original row.
            # A valid relaxed minimum alone never produces a partial certificate.
            feasible = True
            for row_sense, poly in rows:
                activity = evaluate(poly)
                feasible &= (
                    activity <= 0
                    if row_sense == "<="
                    else activity >= 0
                    if row_sense == ">="
                    else activity == 0
                )
            if not feasible:
                continue
            if evaluate(normalized) != value:
                raise ArithmeticError("resource bound and original attainer disagree")
            exact_objective = evaluate(original)
            floating = float(exact_objective)
            if (
                not math.isfinite(floating)
                or abs(floating) >= BOUND_INF
                or Q(floating) != exact_objective
            ):
                raise _Decline("exact objective cannot be published in binary64")
            reader.unchanged()
            if _metadata(model) != original_metadata:
                raise _Decline("original source ownership changed")
            reader.step()
            elapsed = time.perf_counter() - started
            return SolveResult(
                status="optimal",
                objective=floating,
                bound=floating,
                gap=0.0,
                x={
                    v.name: np.asarray(point[i], dtype=float)
                    for i, v in enumerate(model._variables)
                },
                wall_time=elapsed,
                python_time=elapsed,
                node_count=0,
                bound_valid=True,
                bound_source="exact_search",
                gap_certified=True,
                termination="exhausted",
                algorithm_route="resource-band: exact dense binary image",
                solver_stats={
                    "resource_band/solved": 1,
                    "resource_band/passes": passes,
                    "resource_band/candidates": candidates,
                    "resource_band/work": reader.work,
                },
            )
        return None
    except _Decline:
        return None
