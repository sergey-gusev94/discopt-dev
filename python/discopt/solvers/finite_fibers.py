"""Bounded exact optimization over finite images and rational fibers.

This optional root method reads the original scalar model. It either proves a
complete optimum and checks an original-model witness, or returns ``None``.
It never publishes a result from an interrupted enumeration.

The exact tests read stored binary64 values, while the solver accepts points
within a tolerance, so ``0.1 * 3 <= 0.3`` is false here and true there. Every
test that can exclude a point has three outcomes. Satisfied exactly: the point
may be accepted. Violated by more than a margin that covers the solver's
tolerances: the point may be excluded. Anything in between: the whole attempt
refuses and changes nothing. This covers rows at a point, false constant
equalities, quadratic fibers and bounds. Interval pruning judges a box, not a
point: it removes a value only if the whole box clearly misses the row, and
otherwise keeps the value for the point tests to decide.

A continuous column is completed exactly from its equality, while the solver's
value only has to satisfy that row within its margin. Each completed column
therefore has a radius, which is that margin carried through earlier columns'
radii and divided by the column's coefficient, and the tests above add it in.
The objective reads a column's exact value. Those radii are too wide to judge it,
since their scale exceeds the gap tolerance, so it gets a second radius from
rounding alone. A result refuses if that moves the objective by more than the gap
tolerance, or by more than the winner's lead over another candidate.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product

from discopt._feature_markers import feature_marker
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
from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL

#: Share of ``max(1, |rhs|, max|J x|)`` that ``_check_constraint_feasibility`` accepts.
_POINT_TOLERANCE = Fraction(1, 10_000)
#: Distance from an integer at which the solver counts a coordinate as integral.
_INTEGRALITY_TOLERANCE = Fraction(1, 100_000)
#: Doubling covers floating-point rounding in the solver's own evaluation.
_MARGIN_FACTOR = 2
#: A bound missed by at most this could still be rounded onto an integer: the
#: solver rounds an integer column's bounds with an absolute tolerance of 1e-5.
_BOUND_MARGIN = _MARGIN_FACTOR * (_POINT_TOLERANCE + _INTEGRALITY_TOLERANCE)
_NO_RADII: dict = {}
#: Stands in for ``_POINT_TOLERANCE`` in the radius that covers rounding alone.
_ROUNDING = Fraction(1, 2**52)


class _Decline(Exception):
    pass


class _Budget:
    def __init__(self, deadline, max_work=2_000_000):
        self.deadline = deadline
        self.remaining = max_work
        self.work = 0

    def charge(self, amount=1):
        self.remaining -= amount
        self.work += amount
        if self.remaining < 0 or (self.work & 63) == 0 and time.perf_counter() >= self.deadline:
            raise _Decline("finite proof resource limit")

    def rational(self, value):
        self.charge()
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 4096:
            raise _Decline("exact coefficient bit limit")
        return value

    def multiply(self, left, right):
        return self.rational(left * right)


@dataclass(frozen=True)
class _Polynomial:
    terms: tuple
    scale: int

    @classmethod
    def from_rationals(cls, values, budget):
        scale = 1
        for coefficient in values.values():
            budget.charge()
            # Check the common representation incrementally: individual small
            # denominators can otherwise create an enormous common scale.
            scale = scale // math.gcd(scale, coefficient.denominator) * coefficient.denominator
            if scale.bit_length() > 4096:
                raise _Decline("common polynomial scale bit limit")
        terms = []
        for key, coefficient in sorted(values.items()):
            if coefficient:
                integer = budget.rational(
                    coefficient.numerator * (scale // coefficient.denominator)
                )
                terms.append((key, integer))
        return cls(tuple(terms), scale)

    def evaluate(self, values, budget):
        total = 0
        for powers, coefficient in self.terms:
            budget.charge()
            for i, exponent in enumerate(powers):
                if exponent:
                    coefficient = budget.multiply(coefficient, values[i] ** exponent)
            total = budget.rational(total + coefficient)
        return Fraction(total, self.scale) if isinstance(total, int) else total / self.scale


@dataclass(frozen=True)
class _Source:
    variables: tuple = field(compare=False)
    identity: tuple
    bounds: tuple
    integer: tuple
    objective: _Polynomial
    rows: tuple
    domains: tuple
    sign: int


def _capture(model, budget):
    if (
        type(model) is not Model
        or model._objective is None
        or model._parameters
        or not 1 <= len(model._variables) <= 40
        or len(model._constraints) > 32
        or any(v.shape != () for v in model._variables)
        or model._num_builder_constraint_rows()
        or getattr(model, "_builder_quadratic_objective", None) is not None
        or getattr(model, "_builder_linear_objective", None) is not None
        or any(
            getattr(model, name, None)
            for name in (
                "_complementarities",
                "_gdp_factory_disjunctions",
                "_gdp_factory_disjuncts",
            )
        )
    ):
        raise _Decline("original scalar algebraic scope")
    variables = tuple(model._variables)
    identity = tuple((id(v), v.name, v.var_type) for v in variables)
    if len({v.name for v in variables}) != len(variables):
        raise _Decline("unique variable names required")
    indices = {id(v): i for i, v in enumerate(variables)}
    n = len(variables)
    zero = (0,) * n
    bounds = []
    integer = []
    for i, v in enumerate(variables):
        if type(v) is not Variable or v.model is not model:
            raise _Decline("original variable identity")
        lo, hi = float(v.lb), float(v.ub)
        if math.isnan(lo) or math.isnan(hi) or lo > hi:
            raise _Decline("invalid original box")
        bounds.append((lo, hi))
        if v.var_type in (VarType.INTEGER, VarType.BINARY):
            if not math.isfinite(lo) or not math.isfinite(hi) or max(abs(lo), abs(hi)) > 1e6:
                raise _Decline("finite integer box required")
            integer.append(i)
        elif v.var_type != VarType.CONTINUOUS:
            raise _Decline("variable type")
    if not integer:
        raise _Decline("nonempty finite integer core required")
    memo = {}
    domain_checks = []

    def checked(poly):
        if len(poly) > 512 or any(sum(abs(e) for e in k) > 16 for k in poly):
            raise _Decline("sparse Laurent degree or term limit")
        return {k: budget.rational(c) for k, c in poly.items() if c}

    def add(a, b, sign=1):
        out = dict(a)
        for k, c in b.items():
            out[k] = out.get(k, 0) + sign * c
        return checked(out)

    def multiply(a, b):
        if len(a) * len(b) > 4096:
            raise _Decline("polynomial product limit")
        out = {}
        for k, c in a.items():
            for other, d in b.items():
                budget.charge()
                key = tuple(x + y for x, y in zip(k, other))
                out[key] = out.get(key, 0) + c * d
        return checked(out)

    def parse(node, depth=0):
        budget.charge()
        if depth > 128 or len(memo) > 4096:
            raise _Decline("expression graph limit")
        if id(node) in memo:
            return memo[id(node)]
        if type(node) is Constant:
            if node.value.shape != () or not math.isfinite(float(node.value)):
                raise _Decline("finite scalar constant required")
            result = {zero: Fraction(float(node.value))}
        elif type(node) is Variable:
            if id(node) not in indices:
                raise _Decline("foreign variable")
            powers = list(zero)
            powers[indices[id(node)]] = 1
            result = {tuple(powers): Fraction(1)}
        elif type(node) is UnaryOp and node.op == "neg":
            result = {k: -c for k, c in parse(node.operand, depth + 1).items()}
        elif type(node) is SumOverExpression:
            result = {}
            for child in node.terms:
                result = add(result, parse(child, depth + 1))
        elif type(node) is BinaryOp:
            # Parse both children before simplification: zero coefficients and
            # zero powers must never hide unsupported or undefined operators.
            left, right = parse(node.left, depth + 1), parse(node.right, depth + 1)
            if node.op in ("+", "-"):
                result = add(left, right, 1 if node.op == "+" else -1)
            elif node.op == "*":
                result = multiply(left, right)
            elif node.op == "/":
                if len(right) != 1:
                    raise _Decline("denominator must be one nonzero monomial")
                ((powers, coefficient),) = right.items()
                domain_checks.append(_Polynomial.from_rationals(right, budget))
                result = checked(
                    {
                        tuple(x - y for x, y in zip(k, powers)): c / coefficient
                        for k, c in left.items()
                    }
                )
            elif node.op == "**":
                if set(right) - {zero} or right.get(zero, 0).denominator != 1:
                    raise _Decline("integer constant power required")
                exponent = int(right.get(zero, 0))
                if abs(exponent) > 8:
                    raise _Decline("power limit")
                if exponent < 0:
                    if len(left) != 1:
                        raise _Decline("negative power requires a monomial")
                    ((powers, coefficient),) = left.items()
                    domain_checks.append(_Polynomial.from_rationals(left, budget))
                    result = checked({tuple(exponent * e for e in powers): coefficient**exponent})
                else:
                    result = {zero: Fraction(1)}
                    for _ in range(exponent):
                        result = multiply(result, left)
            else:
                raise _Decline("unsupported binary operator")
        else:
            raise _Decline("unsupported original expression")
        result = checked(result)
        memo[id(node)] = result
        return result

    sign = -1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1
    objective = _Polynomial.from_rationals(
        {k: sign * c for k, c in parse(model._objective.expression).items()}, budget
    )
    rows = []
    for row in model._constraints:
        if (
            type(row) is not Constraint
            or row.sense not in ("<=", ">=", "==")
            or float(row.rhs) != 0
        ):
            raise _Decline("original scalar algebraic rows required")
        rows.append((_Polynomial.from_rationals(parse(row.body), budget), row.sense))
    if all(
        all(min(k) >= 0 and sum(k) <= 1 for k, _ in polynomial.terms)
        for polynomial in (objective, *(p for p, _ in rows))
    ):
        raise _Decline("linear models retain their LP or MILP solver")
    return _Source(
        variables,
        identity,
        tuple(bounds),
        tuple(integer),
        objective,
        tuple(rows),
        tuple(domain_checks),
        sign,
    )


def _violation(value, sense):
    return value if sense == "<=" else -value if sense == ">=" else abs(value)


def _term_reach(
    coefficient, powers, magnitudes, radii, budget, integrality=_INTEGRALITY_TOLERANCE
):
    """A term's size at ``magnitudes``, and the most it reaches if its coordinates move.

    A coordinate moves by ``integrality`` plus its radius in ``radii``.
    """
    term = near = Fraction(abs(coefficient))
    for i, exponent in enumerate(powers):
        if not exponent:
            continue
        budget.charge()
        reach = integrality + radii.get(i, 0)
        step = reach if exponent > 0 else -reach
        if exponent < 0 and magnitudes[i] <= reach:
            raise _Decline("coordinate inside its tolerance of a pole")
        term = budget.rational(term * magnitudes[i] ** exponent)
        near = budget.rational(near * (magnitudes[i] + step) ** exponent)
    return term, near


def _margin(
    poly,
    magnitudes,
    budget,
    radii=_NO_RADII,
    tolerance=_POINT_TOLERANCE,
    integrality=_INTEGRALITY_TOLERANCE,
):
    """A larger violation means the solver rejects the point too, in ``poly``'s scaled units.

    ``magnitudes`` holds the largest ``|x_i|`` being judged, for every coordinate a
    term uses. The margin covers the solver's scaled tolerance there, and how far
    the row can move for coordinates within the integrality tolerance and ``radii``.
    """
    largest = Fraction(poly.scale)
    jacobian_times_point = moved = Fraction(0)
    for powers, coefficient in poly.terms:
        term, near = _term_reach(coefficient, powers, magnitudes, radii, budget, integrality)
        degree = sum(abs(exponent) for exponent in powers)
        if degree:
            jacobian_times_point = budget.rational(jacobian_times_point + degree * term)
        else:
            largest = max(largest, term)
        moved = budget.rational(moved + near - term)
    return _MARGIN_FACTOR * (tolerance * max(largest, jacobian_times_point) + moved)


def _interval(poly, box, budget):
    """Termwise exact interval; dependency only makes the interval wider."""
    lower = upper = 0
    for powers, coefficient in poly.terms:
        a = b = coefficient
        for i, exponent in enumerate(powers):
            if not exponent:
                continue
            budget.charge()
            lo, hi = box[i]
            if lo is None or hi is None or exponent < 0:
                raise _Decline("interval scope")
            ends = lo**exponent, hi**exponent
            p, q = min(ends), max(ends)
            budget.rational(p)
            budget.rational(q)
            if exponent % 2 == 0 and lo <= 0 <= hi:
                p = 0
            a, b = min(a * p, a * q, b * p, b * q), max(a * p, a * q, b * p, b * q)
            budget.rational(a)
            budget.rational(b)
        lower = budget.rational(lower + a)
        upper = budget.rational(upper + b)
    return lower, upper


def _row_possible(poly, sense, box, budget):
    """False only if every point of the box clearly misses the row."""
    lo, hi = _interval(poly, box, budget)
    miss = lo if sense == "<=" else -hi if sense == ">=" else max(lo, -hi)
    if miss <= 0:
        return True
    magnitudes = [None if b is None else max(abs(b[0]), abs(b[1])) for b in box]
    return miss <= _margin(poly, magnitudes, budget)


def _bound_allowance(bound):
    """How far outside ``bound`` Discopt may still accept an integer.

    The larger of the search's allowance (:data:`_BOUND_MARGIN`) and the
    verifier's, ``ABS_TOL + BOUND_REL_TOL * |bound|``, with the integrality
    tolerance added and doubled, as :data:`_BOUND_MARGIN` is, to cover the
    verifier's binary64 arithmetic. When ``|bound|`` is about 5e3 or more, the
    allowance reaches 1 and every integer bound refuses.
    """
    verifier = Fraction(ABS_TOL) + Fraction(BOUND_REL_TOL) * abs(Fraction(bound))
    verifier = _MARGIN_FACTOR * (verifier + _INTEGRALITY_TOLERANCE)
    return max(_BOUND_MARGIN, verifier)


def _integer_range(lo, hi):
    """The integers in a box, refusing if one just outside could still be accepted."""
    lower, upper = math.ceil(lo), math.floor(hi)
    if Fraction(lo) - (lower - 1) <= _bound_allowance(lo) or (upper + 1) - Fraction(
        hi
    ) <= _bound_allowance(hi):
        raise _Decline("integer bound inside the solver tolerance")
    return lower, upper


def _integer_ranges(source):
    domains = {}
    fixed = {}
    for i, ((lo, hi), v) in enumerate(zip(source.bounds, source.variables)):
        if lo == hi:
            fixed[i] = Fraction(lo)
            if i in source.integer and (
                lo != math.floor(lo) or v.var_type == VarType.BINARY and lo not in (0, 1)
            ):
                raise _Decline("empty fixed integer domain")
            if i in source.integer:
                _integer_range(lo, hi)  # a neighbouring integer may be accepted
        elif i in source.integer:
            lo, hi = _integer_range(lo, hi)
            if v.var_type == VarType.BINARY:
                lo, hi = max(0, lo), min(1, hi)
            if lo > hi:
                raise _Decline("empty integer box")
            domains[i] = (lo, hi)
    return domains, fixed


def _decode_images(source, domains, fixed, budget):
    """Compress private binary encodings and integer copies of image columns."""
    removed = set()
    decoders = []
    rows = list(source.rows)
    for ri, (poly, sense) in enumerate(source.rows):
        if sense != "==" or any(sum(k) not in (0, 1) or min(k) < 0 for k, _ in poly.terms):
            continue
        linear = {k.index(1): Fraction(c, poly.scale) for k, c in poly.terms if sum(k) == 1}
        constant = next((Fraction(c, poly.scale) for k, c in poly.terms if not any(k)), Fraction(0))
        ys = [i for i in linear if i not in source.integer and i not in fixed]
        if len(ys) != 1 or constant:
            continue
        y = ys[0]
        if y in domains:
            # One image owner per projected column. A second equality is a
            # real coupling row and must retain its own original domain.
            continue
        children = sorted(set(linear) - {y})
        if not children or any(i not in domains or i in removed for i in children):
            continue
        # Encoding columns must be private to this one equality.
        others = [
            source.objective,
            *source.domains,
            *(p for rj, (p, _) in enumerate(source.rows) if rj != ri),
        ]
        if any(any(k[i] for i in children) for p in others for k, _ in p.terms):
            continue
        weights = {i: -linear[i] / linear[y] for i in children}
        if len(children) == 1 and next(iter(weights.values())) == 1:
            child = children[0]
            lo, hi = domains[child]
            decoder = ("copy", y, (child,))
        elif all(
            source.variables[i].var_type == VarType.BINARY and domains[i] == (0, 1)
            for i in children
        ) and sorted(weights.values()) == [Fraction(2**k) for k in range(len(children))]:
            lo, hi = 0, 2 ** len(children) - 1
            decoder = ("bits", y, tuple(sorted(children, key=weights.get)))
        else:
            continue
        lower, upper = source.bounds[y]
        if not math.isfinite(lower) or not math.isfinite(upper):
            continue
        image_lo, image_hi = _integer_range(lower, upper)
        lo, hi = max(lo, image_lo), min(hi, image_hi)
        if lo > hi:
            raise _Decline("empty image domain")
        for child in children:
            del domains[child]
        domains[y] = (lo, hi)
        removed.update(children)
        rows[ri] = None
        decoders.append(decoder)
    return [r for r in rows if r is not None], removed, decoders


def _radius(poly, i, a, magnitudes, radii, budget, tolerance, integrality):
    """How far a column's value can be from the exact solution of its row, ``a`` its coefficient."""
    # The coefficient itself can move with the other coordinates.
    spread = 0
    for powers, c in poly.terms:
        if powers[i]:
            others = powers[:i] + (0,) + powers[i + 1 :]
            term, near = _term_reach(c, others, magnitudes, radii, budget, integrality)
            spread = budget.rational(spread + near - term)
    if abs(a) <= spread:
        raise _Decline("coefficient inside its own uncertainty")
    margin = _margin(poly, magnitudes, budget, radii, tolerance, integrality)
    return budget.rational(margin / (abs(a) - spread))


def _complete(values, source, rows, removed, decoders, budget):
    """Return the full point, and how far the solver's value of each completed column can be.

    The last result holds the distance from rounding alone, for judging the objective.
    """
    remaining = set(range(len(source.variables))) - values.keys() - removed
    radii = {}
    rounding = {}
    while remaining:
        progress = False
        for poly, sense in rows:
            if sense != "==":
                continue
            coefficient = {}
            for powers, c in poly.terms:
                rest = []
                for i, exponent in enumerate(powers):
                    if i in values:
                        if exponent:
                            c = budget.multiply(c, values[i] ** exponent)
                    elif exponent:
                        rest.append((i, exponent))
                key = tuple(rest)
                coefficient[key] = budget.rational(coefficient.get(key, 0) + c)
                budget.charge()
            coefficient = {k: c for k, c in coefficient.items() if c}
            support = {i for key in coefficient for i, _ in key}
            if len(support) != 1:
                continue
            (i,) = support
            if i not in remaining or set(coefficient) - {(), ((i, 1),)}:
                continue
            a = coefficient.get(((i, 1),), 0)
            if a:
                # A row this flat in the column does not determine it for the solver.
                if abs(a) <= _MARGIN_FACTOR * _POINT_TOLERANCE * poly.scale:
                    raise _Decline("coefficient inside the solver tolerance")
                values[i] = budget.rational(-Fraction(coefficient.get((), 0), a))
                magnitudes = {k: abs(x) for k, x in values.items()}
                if any(
                    e and k not in values for powers, _ in poly.terms for k, e in enumerate(powers)
                ):
                    raise _Decline("row uses a column not yet completed")
                radius = _radius(
                    poly, i, a, magnitudes, radii, budget, _POINT_TOLERANCE, _INTEGRALITY_TOLERANCE
                )
                rounding[i] = _radius(poly, i, a, magnitudes, rounding, budget, _ROUNDING, 0)
                radii[i] = radius
                remaining.remove(i)
                progress = True
        if not progress:
            raise _Decline("continuous fiber is not uniquely triangular")
    for mode, y, children in decoders:
        value = values[y]
        if mode == "copy":
            values[children[0]] = value
        else:
            if value.denominator != 1:
                raise _Decline("noninteger encoded image")
            for k, child in enumerate(children):
                values[child] = Fraction((int(value) >> k) & 1)
    return tuple(values[i] for i in range(len(source.variables))), radii, rounding


def _feasible(source, point, radii, budget):
    """True if the point holds exactly, False if clearly not; otherwise refuse."""
    undecided = False
    for i, (x, (lo, hi)) in enumerate(zip(point, source.bounds)):
        if i in source.integer and (
            x.denominator != 1 or source.variables[i].var_type == VarType.BINARY and x not in (0, 1)
        ):
            return False
        for bound, direction in ((lo, 1), (hi, -1)):
            if not math.isfinite(bound):
                continue
            miss = direction * (Fraction(bound) - x)
            if miss > 0:
                if miss > _BOUND_MARGIN * max(1, abs(Fraction(bound))) + radii.get(i, 0):
                    return False
                undecided = True
    try:
        for poly in source.domains:
            if poly.evaluate(point, budget) == 0:
                if any(powers[i] for powers, _ in poly.terms for i in radii):
                    raise _Decline("completed column inside its tolerance of a pole")
                return False
        magnitudes = [abs(x) for x in point]
        for poly, sense in source.rows:
            violation = _violation(poly.evaluate(point, budget), sense)
            if violation <= 0:
                continue
            if violation > _margin(poly, magnitudes, budget, radii) / poly.scale:
                return False
            undecided = True
    except ZeroDivisionError:
        return False
    if undecided:
        raise _Decline("point inside the solver tolerance")
    return True


def _objective_reach(source, point, rounding, budget):
    """How far rounding in the completed columns can move the objective at this point."""
    magnitudes = [abs(x) for x in point]
    reach = 0
    for powers, coefficient in source.objective.terms:
        if any(powers[i] for i in rounding):
            term, near = _term_reach(coefficient, powers, magnitudes, rounding, budget, 0)
            reach = budget.rational(reach + near - term)
    return Fraction(reach, source.objective.scale)


def _product_image(source, domains, fixed, rows, removed, decoders, budget):
    # The product source may contain only private encoding rows already removed.
    if (
        rows
        or not domains
        or set(domains) | set(fixed) | removed != set(range(len(source.variables)))
    ):
        return None
    terms = {}
    for powers, coefficient in source.objective.terms:
        powers = list(powers)
        for i, value in fixed.items():
            coefficient = budget.multiply(coefficient, value ** powers[i])
            powers[i] = 0
        key = tuple(powers)
        terms[key] = budget.rational(terms.get(key, 0) + coefficient)
    terms = {k: c for k, c in terms.items() if c}
    nonzero = [k for k in terms if any(k)]
    if not nonzero:
        return None
    first = nonzero[0]
    divisor = math.gcd(*(abs(e) for e in first if e))
    base = tuple(e // divisor for e in first)
    polynomial = {0: terms.get((0,) * len(first), 0)}
    for powers in nonzero:
        ratios = {Fraction(a, b) for a, b in zip(powers, base) if b}
        if len(ratios) != 1 or any(a and not b for a, b in zip(powers, base)):
            return None
        (degree,) = ratios
        if degree.denominator != 1 or degree not in (1, 2):
            return None
        polynomial[int(degree)] = terms[powers]
    # Orient the primitive monomial so negative exponents go in one image.
    if any(e < 0 for e in base) and all(e <= 0 for e in base):
        return None
    active = [i for i, e in enumerate(base) if e]
    if any(i not in domains for i in active):
        return None
    positive = [i for i in active if base[i] > 0]
    negative = [i for i in active if base[i] < 0]
    halves = (
        (positive, negative)
        if negative
        else (active[: len(active) // 2], active[len(active) // 2 :])
    )
    tables = []
    for group in halves:
        if math.prod(domains[i][1] - domains[i][0] + 1 for i in group) > 65536:
            return None
        table = {}
        for xs in product(*(range(domains[i][0], domains[i][1] + 1) for i in group)):
            value = Fraction(1)
            for i, x in zip(group, xs):
                if x == 0 and base[i] < 0:
                    value = None
                    break
                value = budget.multiply(value, Fraction(x) ** base[i])
            budget.charge()
            if value is not None:
                table.setdefault(value, xs)
        tables.append(table)
    if not all(tables):
        return None
    left = sorted(tables[0])
    a, b, c = (polynomial.get(k, 0) for k in (2, 1, 0))
    best = None
    for right, rhs in tables[1].items():
        if a > 0 and right:
            target = budget.rational(-Fraction(b, 2 * a * right))
            index = bisect_left(left, target)
            candidates = left[max(0, index - 1) : min(len(left), index + 1)]
        else:
            candidates = (left[0], left[-1])
        for lhs in candidates:
            budget.charge()
            image = budget.multiply(lhs, right)
            value = budget.rational(
                budget.multiply(budget.rational(budget.multiply(a, image) + b), image) + c
            )
            if best is None or value < best[0]:
                values = dict(fixed)
                values.update({i: Fraction(lo) for i, (lo, _) in domains.items()})
                values.update(zip(halves[0], map(Fraction, tables[0][lhs])))
                values.update(zip(halves[1], map(Fraction, rhs)))
                point, radii, _ = _complete(values, source, rows, removed, decoders, budget)
                best = value, point, radii, 0
    if best is None or not _feasible(source, best[1], best[2], budget):
        return None
    return (
        Fraction(best[0], source.objective.scale),
        best[1],
        best[2],
        best[3],
        "product-image",
        len(left) + len(tables[1]),
    )


def _quadratic_segments(a, b, c, lower, upper, margin, budget):
    """Integer intervals where a*x*x+b*x+c<=0, using exact monotonicity.

    ``margin(x)`` is the row's margin at integer ``x``, and grows with ``|x|``. Each
    monotone piece rises away from its feasible part, so its excluded integers are
    walked outward until one misses by more than the margin anywhere in the domain;
    any integer on the way inside its own margin refuses the attempt.
    """
    if lower > upper:
        return []

    def excluded(start, end):
        largest = max(margin(lower), margin(upper))
        step = 1 if end >= start else -1
        for x in range(start, end + step, step):
            violation = value(x)
            if violation > largest:
                return
            if violation <= margin(x):
                raise _Decline("quadratic fiber inside the solver tolerance")

    def value(x):
        budget.charge()
        return budget.rational((a * x + b) * x + c)

    if a:
        vertex = budget.rational(-Fraction(b, 2 * a))
        middle = max(lower, min(upper, math.floor(vertex)))
        choices = {lower, upper, middle, min(upper, middle + 1)}
        turn = min(choices, key=lambda x: (value(x) if a > 0 else -value(x), x))
    else:
        turn = lower
    result = []
    for lo, hi in ((lower, turn), (turn, upper)):
        fl, fh = value(lo), value(hi)
        if fl <= 0 and fh <= 0:
            result.append((lo, hi))
        elif fl > 0 and fh > 0:
            if fl <= fh:
                excluded(lo, hi)
            else:
                excluded(hi, lo)
            continue
        else:
            first, last = lo, hi
            while first < last:
                if fl <= 0:
                    mid = (first + last + 1) // 2
                    if value(mid) <= 0:
                        first = mid
                    else:
                        last = mid - 1
                else:
                    mid = (first + last) // 2
                    if value(mid) <= 0:
                        last = mid
                    else:
                        first = mid + 1
            if fl <= 0:
                if first < hi:
                    excluded(first + 1, hi)
                result.append((lo, first))
            else:
                if first > lo:
                    excluded(first - 1, lo)
                result.append((first, hi))
    result.sort()
    merged = []
    for lo, hi in result:
        if merged and lo <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def _fiber_coefficients(poly, values, j, budget):
    result = {}
    for powers, coefficient in poly.terms:
        for i, e in enumerate(powers):
            if e and i != j:
                coefficient = budget.multiply(coefficient, values[i] ** e)
        result[powers[j]] = budget.rational(result.get(powers[j], 0) + coefficient)
        budget.charge()
    return {e: c for e, c in result.items() if c}


def _intersect(a, b):
    return [
        (max(lo, lower), min(hi, upper))
        for lo, hi in a
        for lower, upper in b
        if max(lo, lower) <= min(hi, upper)
    ]


def _enumerate_fibers(source, domains, fixed, rows, removed, decoders, budget):
    if len(domains) > 8 or len(source.variables) > 16:
        return None
    remaining = set(range(len(source.variables))) - domains.keys() - fixed.keys() - removed
    # Interval elimination is local to the exact enumeration, never changes the
    # caller's bounds. Unsupported intervals merely decline this contraction.
    contraction_work = sum(min(hi - lo + 1, 4097) for lo, hi in domains.values()) * sum(
        len(p.terms) for p, _ in rows
    )
    if (
        not remaining
        and contraction_work <= 100000
        and all(e >= 0 for p, _ in rows for k, _ in p.terms for e in k)
    ):
        box = [None] * len(source.variables)
        for i, value in fixed.items():
            box[i] = (value, value)
        for i, bounds in domains.items():
            box[i] = bounds
        for _ in range(8):
            changed = False
            for i, (lo, hi) in list(domains.items()):
                if hi - lo > 4096:
                    continue
                feasible = []
                for x in range(lo, hi + 1):
                    box[i] = (x, x)
                    if all(_row_possible(p, sense, box, budget) for p, sense in rows):
                        feasible.append(x)
                if not feasible:
                    return None
                new = feasible[0], feasible[-1]
                box[i] = new
                if new != (lo, hi):
                    domains[i] = new
                    changed = True
            if not changed:
                break
    # Remove one quadratic coordinate analytically; a complete exact search of
    # all other integer coordinates remains, with row interval unions per fiber.
    candidates = []
    if not remaining:
        for j in domains:
            if all(
                all(0 <= k[j] <= 2 for k, _ in p.terms)
                for p in (source.objective, *(p for p, _ in rows))
            ):
                count = math.prod(hi - lo + 1 for i, (lo, hi) in domains.items() if i != j)
                candidates.append((count, j))
    count, j = min(
        candidates, default=(math.prod(hi - lo + 1 for lo, hi in domains.values()), None)
    )
    if count > 10000:
        return None
    others = [i for i in domains if i != j]
    best = None
    scored = []
    checked = 0
    for assignment in product(*(range(domains[i][0], domains[i][1] + 1) for i in others)):
        budget.charge()
        values = dict(fixed)
        values.update(zip(others, map(Fraction, assignment)))
        checked += 1
        if j is None:
            point, radii, rounding = _complete(values, source, rows, removed, decoders, budget)
            if _feasible(source, point, radii, budget):
                value = source.objective.evaluate(point, budget)
                reach = _objective_reach(source, point, rounding, budget)
                scored.append((value, reach))
                if best is None or value < best[0]:
                    best = value, point, radii, reach
            continue
        intervals = [domains[j]]
        magnitudes = {i: abs(x) for i, x in values.items()}
        for poly, sense in rows:
            coeff = _fiber_coefficients(poly, values, j, budget)
            a, b, c = (coeff.get(e, 0) for e in (2, 1, 0))

            def margin(x, poly=poly):
                return _margin(poly, {**magnitudes, j: Fraction(abs(x))}, budget)

            if sense in ("<=", "=="):
                intervals = _intersect(
                    intervals, _quadratic_segments(a, b, c, *domains[j], margin, budget)
                )
            if sense in (">=", "=="):
                intervals = _intersect(
                    intervals, _quadratic_segments(-a, -b, -c, *domains[j], margin, budget)
                )
            if not intervals:
                break
        if not intervals:
            continue
        # Supported denominators are monomials, whose only domain holes are
        # zero coordinates. Retain these holes even after cancellation, such
        # as in x*x + 0/x, before minimizing the quadratic on each interval.
        if any(any(k[j] for k, _ in domain.terms) for domain in source.domains):
            intervals = [
                (a, b)
                for lo, hi in intervals
                for a, b in ((lo, min(hi, -1)), (max(lo, 1), hi))
                if a <= b
            ]
        coeff = _fiber_coefficients(source.objective, values, j, budget)
        a, b, c = (coeff.get(e, 0) for e in (2, 1, 0))
        for lo, hi in intervals:
            xs = {lo, hi}
            if a > 0:
                vertex = budget.rational(-Fraction(b, 2 * a))
                xs.update(
                    (max(lo, min(hi, math.floor(vertex))), max(lo, min(hi, math.ceil(vertex))))
                )
            for x in xs:
                value = Fraction((a * x + b) * x + c, source.objective.scale)
                if best is None or value < best[0]:
                    point_values = {**values, j: Fraction(x)}
                    point, radii, _ = _complete(
                        point_values, source, rows, removed, decoders, budget
                    )
                    if _feasible(source, point, radii, budget):
                        best = value, point, radii, 0
    if best is None:
        return None
    if scored:
        # An exact tie has no lead to lose, so its reach goes to the gap test instead.
        reach = max(r for value, r in scored if value == best[0])
        if any(r + reach > value - best[0] for value, r in scored if value != best[0]):
            raise _Decline("rounding can change the winner")
        best = (*best[:3], reach)
    return *best, "rational-fibers", checked


def prove(model, *, deadline, max_work=2_000_000, admitted=None):
    """Return an exact oriented optimum and witness, or decline with ``None``.

    The finite image search uses sorted image tables and nearest-value lookup;
    the fiber search enumerates at most 10,000 exact quadratic fibers or finite
    core assignments. The complete source is re-read before a proof is issued.
    A list given as ``admitted`` is appended to once the source is captured.
    """
    budget = _Budget(deadline, max_work)
    try:
        source = _capture(model, budget)
        if admitted is not None:
            admitted.append(True)
        original_domains, fixed = _integer_ranges(source)
        domains = dict(original_domains)
        rows, removed, decoders = _decode_images(source, domains, fixed, budget)
        result = _product_image(source, dict(domains), fixed, rows, removed, decoders, budget)
        if result is None:
            # Projection belongs only to the independent product-image proof.
            # A refusal restarts fibers on the complete original source, so an
            # analytic fiber never borrows domains or discarded encoding rows.
            result = _enumerate_fibers(
                source, original_domains, fixed, source.rows, set(), [], budget
            )
        if result is None or time.perf_counter() >= deadline:
            return None
        value, point, radii, reach, method, count = result
        if source != _capture(model, budget) or not _feasible(source, point, radii, budget):
            return None
        return source.sign, value, point, method, count, budget.work, reach
    except (_Decline, ZeroDivisionError, OverflowError, RecursionError):
        return None


def _outward(value, upwards):
    encoded = float(value)
    if not math.isfinite(encoded):
        raise _Decline("finite result required")
    if upwards and Fraction(encoded) < value or not upwards and Fraction(encoded) > value:
        encoded = math.nextafter(encoded, math.inf if upwards else -math.inf)
    return encoded


def solve(model, *, solve_started, time_limit, gap_tolerance, abs_gap_tolerance, starts=()):
    """Run the optional proof and verify its representable original point.

    The caller's gap tolerances and start points decide publication as a
    proved optimum (:func:`discopt.solvers._publication.exact_optimum`).

    Reports the feature's marker line: applicable means the source was captured,
    acted means a result is returned.
    """
    started = time.perf_counter()
    admitted: list[bool] = []
    result = None
    try:
        result = _solve(
            model, solve_started, time_limit, gap_tolerance, abs_gap_tolerance, admitted, starts
        )
        return result
    finally:
        feature_marker(
            "finite-fibers",
            applicable=admitted,
            acted=result is not None,
            seconds=time.perf_counter() - started,
        )


def _solve(model, solve_started, time_limit, gap_tolerance, abs_gap_tolerance, admitted, starts):
    """The attempt itself. ``admitted`` is passed on to :func:`prove`."""
    allowance = min(2.0, max(0.0, float(time_limit) - (time.perf_counter() - solve_started)))
    if allowance <= 0:
        return None
    answer = prove(model, deadline=time.perf_counter() + allowance, admitted=admitted)
    if answer is None:
        return None
    sign, value, point, method, count, work, reach = answer
    try:
        if reach > abs_gap_tolerance and reach / max(abs(value), 1e-10) > gap_tolerance:
            return None
        if any(Fraction(float(x)) != x for x in point):
            return None
        import numpy as np

        from discopt.solvers._gap import reported_gap
        from discopt.solvers._publication import exact_optimum

        flat = np.asarray([float(x) for x in point])
        published = exact_optimum(
            model,
            flat,
            _outward(sign * value, upwards=(sign < 0)),
            stored=(sign * value, sign * value),  # flat equals the exact point
            gap_tolerance=gap_tolerance,
            abs_gap_tolerance=abs_gap_tolerance,
            exact=sign * value,
            starts=starts,
        )
        if published is None:
            return None
        objective, bound = published
        gap = reported_gap(objective, bound, abs_tol=abs_gap_tolerance)
        if gap is None:
            return None
        wall = time.perf_counter() - solve_started
        if wall >= time_limit:
            return None
        return SolveResult(
            status="optimal",
            objective=objective,
            bound=bound,
            gap=gap,
            x={v.name: np.asarray(x) for v, x in zip(model._variables, flat)},
            wall_time=wall,
            node_count=0,
            python_time=wall,
            gap_certified=True,
            bound_valid=True,
            bound_source="exact_search",
            termination="exhausted",
            algorithm_route="finite-fibers:" + method,
            solver_stats={
                "finite_fibers/activated": 1,
                "finite_fibers/fibers": count,
                "finite_fibers/work": work,
            },
        )
    except (_Decline, OverflowError):
        return None
