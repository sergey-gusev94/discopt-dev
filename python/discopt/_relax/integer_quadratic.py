"""Bounded exact search for a small integer quadratic problem.

This optional root method returns an answer only after a complete search.
Every scalar binary64 coefficient is treated as its exact rational value.
Unsupported expressions, nonpositive LDL pivots and exhausted work budgets
leave the ordinary solver responsible for the problem.

The exact tests read stored binary64 values, while the solver accepts points
within a tolerance, so ``0.1 * 3 <= 0.3`` is false here and true there. Every
test of a row or bound therefore has three outcomes. Satisfied exactly: the
point may be accepted. Violated by more than a margin that covers the solver's
tolerances: the point may be excluded. Anything in between: the whole attempt
refuses and changes nothing.

The published bound is exact, not weakened by a tolerance allowance, so it is
published only as a proved optimum. It is lowered only by a forward bound on the
native evaluator's rounding error over the searched box, so it also covers the
native objective of every accepted point. The optimal point must pass the native
check of the original model, and the outward-rounded objective and bound, and the
native objective at that point and the bound, must differ by at most
``min(abs_gap_tolerance, 1e-9)``, compared exactly. When the tightest
outward pair of doubles is wider, the attempt refuses and publishes no bound. The
method runs before any search, and the default-route gate refuses start points
and warm starts, so the only possible incumbent is the point of the model's last
solve. The attempt refuses if that point prices beyond the published objective
(at least as good as the exact optimum) by more than the closing gap, whether or
not it is feasible.
"""

import functools
import math
import time
from fractions import Fraction
from itertools import product

from discopt._feature_markers import feature_marker
from discopt._tape_nlp_evaluator import TapeNLPEvaluator, make_evaluator
from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL, INT_TOL

#: Share of ``max(1, |rhs|, max|J x|)`` that ``_check_constraint_feasibility`` accepts.
_POINT_TOLERANCE = Fraction(1, 10_000)
#: Distance from an integer at which the solver counts a coordinate as integral.
_INTEGRALITY_TOLERANCE = Fraction(1, 100_000)
#: Doubling covers floating-point rounding in the solver's own evaluation.
_MARGIN_FACTOR = 2
#: The largest objective gap a proved optimum may close with (PROTOCOL.md).
_CLOSING_GAP = Fraction(1, 10**9)


class _Decline(Exception):
    pass


def _bound_margin(bound):
    """How far outside ``bound`` the solver may still accept an integer.

    The verifier allows ``ABS_TOL + BOUND_REL_TOL * |bound|`` and the search rounds
    integer bounds with ``INT_TOL``. The sum exceeds the larger allowance by at
    least 1e-6, far above the verifier's float rounding for ``|bound| <= 1e6``.
    """
    return Fraction(ABS_TOL) + Fraction(BOUND_REL_TOL) * abs(bound) + Fraction(INT_TOL)


def default_route(arguments, solve):
    """Keep explicit algorithm and callback requests on their owning route.

    Read the solve signature rather than duplicate its option defaults. Newly
    added options therefore cannot silently be ignored by this shortcut. If
    ``solve`` has been replaced by a wrapper whose signature lacks an option,
    the defaults are unknown and the ordinary route keeps the solve.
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
        if name not in parameters:
            return False
        default = parameters[name].default
        if value is default:
            continue
        if type(default) in (bool, int, float, str) and type(value) is type(default):
            if value == default:
                continue
        return False
    return True


class _Work:
    def __init__(self, deadline, limit=200_000):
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


def _scalar(value):
    if getattr(value, "shape", ()) != ():
        raise _Decline
    value = float(value)
    if not math.isfinite(value):
        raise _Decline
    return Fraction(value)


def _polynomial(expression, variables, work):
    """Capture the supported scalar grammar without skipping either operand.

    In particular, ``0 * unsupported`` and ``unsupported ** 0`` decline. Their
    original domains cannot be inferred from a simplified zero polynomial.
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
    cache = {}
    stack = [(expression, False)]
    active = set()

    def multiply(left, right):
        result = {}
        for a, x in left.items():
            for b, y in right.items():
                key = tuple(sorted(a + b))
                if len(key) > 2:
                    raise _Decline
                value = result.get(key, Fraction(0)) + x * y
                work.check(value)
                result[key] = value
        return {key: value for key, value in result.items() if value}

    while stack:
        node, ready = stack.pop()
        identity = id(node)
        if identity in cache:
            continue
        work.check()
        kind = type(node)
        if not ready:
            if identity in active:
                raise _Decline
            active.add(identity)
            stack.append((node, True))
            if kind is BinaryOp:
                children = (node.left, node.right)
            elif kind in (UnaryOp, SumExpression):
                children = (node.operand,)
            elif kind is SumOverExpression:
                children = tuple(node.terms)
            elif kind in (Variable, Constant):
                children = ()
            else:
                raise _Decline
            stack.extend((child, False) for child in reversed(children))
            continue
        active.remove(identity)
        if kind is Variable:
            if identity not in index:
                raise _Decline
            result = {(index[identity],): Fraction(1)}
        elif kind is Constant:
            value = _scalar(node.value)
            work.check(value)
            result = {(): value} if value else {}
        elif kind is UnaryOp:
            if node.op != "neg":
                raise _Decline
            result = {key: -value for key, value in cache[id(node.operand)].items()}
        elif kind in (SumExpression, SumOverExpression):
            if kind is SumExpression:
                if node.axis is not None:
                    raise _Decline
                polynomials = (cache[id(node.operand)],)
            else:
                polynomials = (cache[id(term)] for term in node.terms)
            result = {}
            for polynomial in polynomials:
                for key, value in polynomial.items():
                    result[key] = result.get(key, Fraction(0)) + value
                    work.check(result[key])
        else:
            left, right = cache[id(node.left)], cache[id(node.right)]
            if node.op in ("+", "-"):
                result = dict(left)
                sign = 1 if node.op == "+" else -1
                for key, value in right.items():
                    result[key] = result.get(key, Fraction(0)) + sign * value
                    work.check(result[key])
            elif node.op == "*":
                result = multiply(left, right)
            elif node.op == "/":
                if set(right) != {()} or not right[()]:
                    raise _Decline
                result = {key: value / right[()] for key, value in left.items()}
            elif node.op == "**":
                power = right.get((), Fraction(0))
                if any(key for key in right) or power not in (0, 1, 2):
                    raise _Decline
                result = {(): Fraction(1)} if power == 0 else left
                if power == 2:
                    result = multiply(left, left)
            else:
                raise _Decline
        for value in result.values():
            work.check(value)
        cache[identity] = {key: value for key, value in result.items() if value}
    return cache[id(expression)]


def _capture(model, work):
    from discopt.modeling.core import Constraint, ObjectiveSense, VarType
    from discopt.solvers._publication import recentred

    if recentred(model):
        raise _Decline
    variables = tuple(model._variables)
    if not 1 <= len(variables) <= 10 or len(model._constraints) > 16:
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
    bounds = []
    descriptor = []
    for variable in variables:
        if variable.shape != () or variable.var_type not in (VarType.INTEGER, VarType.BINARY):
            raise _Decline
        lo, hi = _scalar(variable.lb), _scalar(variable.ub)
        if not -1_000_000 <= lo <= hi <= 1_000_000:
            raise _Decline
        if math.ceil(lo) > math.floor(hi):
            raise _Decline
        # The solver also accepts integers within a bound's allowance outside it.
        # The search covers them, so the bound holds for them too; the optimal
        # point itself must lie inside the stored bounds.
        lower, upper = math.ceil(lo - _bound_margin(lo)), math.floor(hi + _bound_margin(hi))
        if variable.var_type is VarType.BINARY:
            lower, upper = max(lower, 0), min(upper, 1)
        if lower > upper:
            raise _Decline
        bounds.append((lower, upper))
        descriptor.append((id(variable), variable.name, variable.var_type, lo, hi))
    if model._objective.sense not in (ObjectiveSense.MINIMIZE, ObjectiveSense.MAXIMIZE):
        raise _Decline
    sign = 1 if model._objective.sense is ObjectiveSense.MINIMIZE else -1
    polynomial = {
        key: sign * value
        for key, value in _polynomial(model._objective.expression, variables, work).items()
    }
    rows = []
    for row in model._constraints:
        if type(row) is not Constraint or row.sense not in ("<=", ">=", "=="):
            raise _Decline
        body = _polynomial(row.body, variables, work)
        rhs = _scalar(row.rhs)
        body[()] = body.get((), Fraction(0)) - rhs
        rows.append((body, row.sense))
    return tuple(descriptor), tuple(bounds), polynomial, rows, sign


#: Unit roundoff of binary64.
_UNIT = Fraction(1, 2**53)
#: Host premise, checked at run time by :func:`_libm_premise`: a power the
#: evaluator passes to the native ``pow`` is within 4 ulps, four times the 1-ulp
#: maximum the x86_64 ``libm-test-ulps`` tables of glibc release/2.34/master and
#: release/2.39/master list for double pow. Any other host refuses a power.
_LIBM_HOSTS = frozenset({("2.34", "x86_64"), ("2.39", "x86_64")})
#: Magnitude limits that keep every regrouped intermediate normal and finite.
_HUGE = Fraction(2**500)
_SMALL = Fraction(1, 2**1000)


@functools.lru_cache(maxsize=1)
def _libm_host():
    """(glibc version, machine, fegetround) of this process, or None."""
    try:
        import ctypes
        import platform

        native = ctypes.CDLL(None)
        native.gnu_get_libc_version.restype = ctypes.c_char_p
        native.fegetround.restype = ctypes.c_int
        return native.gnu_get_libc_version().decode("ascii"), platform.machine(), native.fegetround
    except (AttributeError, ImportError, OSError, UnicodeError):
        return None


@functools.lru_cache(maxsize=1)
def _libm_provider():
    """True when exp, log and pow resolve to glibc's ``libm.so.6`` in this process,
    both the default and the legacy ``GLIBC_2.2.5`` versions the tape binds; a
    preloaded replacement resolves elsewhere."""
    try:
        import ctypes
        import os

        class _Info(ctypes.Structure):
            _fields_ = [
                ("fname", ctypes.c_char_p),
                ("fbase", ctypes.c_void_p),
                ("sname", ctypes.c_char_p),
                ("saddr", ctypes.c_void_p),
            ]

        native = ctypes.CDLL(None)
        native.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Info)]
        native.dlvsym.restype = ctypes.c_void_p
        native.dlvsym.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        for name in ("exp", "log", "pow"):
            default = ctypes.cast(getattr(native, name), ctypes.c_void_p).value
            legacy = native.dlvsym(None, name.encode(), b"GLIBC_2.2.5")
            for address in (default, legacy):
                info = _Info()
                if not address or not native.dladdr(address, ctypes.byref(info)):
                    return False
                if info.fname is None or os.path.basename(info.fname.decode()) != "libm.so.6":
                    return False
        return True
    except (AttributeError, ImportError, OSError, UnicodeError, ValueError):
        return False


def _float_environment():
    """Round-to-nearest, gradual underflow and no enabled traps in this thread.

    Read from the x87 control word and the SSE MXCSR in glibc's x86_64
    ``fenv_t`` (control word at byte 0, MXCSR at byte 28), without floating-point
    arithmetic, so an enabled trap cannot fire here.
    """
    try:
        import ctypes

        env = ctypes.create_string_buffer(32)
        if ctypes.CDLL(None).fegetenv(env) != 0:
            return False
    except (AttributeError, ImportError, OSError):
        return False
    control = int.from_bytes(env.raw[0:2], "little")
    mxcsr = int.from_bytes(env.raw[28:32], "little")
    return (
        control & 0x0C00 == 0  # x87 round-to-nearest
        and control & 0x003F == 0x003F  # x87 exceptions masked
        and mxcsr & 0x6000 == 0  # SSE round-to-nearest
        and mxcsr & 0x8040 == 0  # no flush-to-zero, no denormals-are-zero
        and mxcsr & 0x1F80 == 0x1F80  # SSE exceptions masked
    )


def _libm_premise():
    """True on a host the 4-ulp premise names, with glibc's libm, round-to-nearest,
    gradual underflow and no enabled traps.

    Not covered: code that changes the floating-point environment during a native
    call and restores it before returning; no check outside the call can see it.
    """
    host = _libm_host()
    return (
        host is not None
        and (host[0], host[1]) in _LIBM_HOSTS
        and host[2]() == 0
        and _libm_provider()
        and _float_environment()
    )


def _native_error(expression, bounds, variables, work, libm=None):
    """Upper bound on |native - exact| of ``expression`` at every point of the box.

    The evaluator may reorder, flatten, regroup and simplify sums and products,
    so the bound does not follow the source tree. Any evaluation of the
    expression by + and * rounds each term of its expanded form at most once per
    operation it passes, so the error is at most gamma_K times the expression
    evaluated in absolute values (Higham, Accuracy and Stability, 3.1). K is twice
    the number of operations of the expression tree, counting a shared node once
    per use, which leaves room for regrouping; a quotient counts as two
    operations, and a square as its base twice plus four (a ``pow`` call within
    the 4-ulp host premise). Guards rule out overflow and gradual
    underflow in any regrouping: every product or sum of a subset of a node's
    parts stays within [2**-1000, 2**500] in magnitude unless it is exactly zero.
    Divisors and exponents must be literals. A list given as libm is
    appended to when the bound relies on the libm premise.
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
    one = Fraction(1)
    # Per node: (absolute value, operations, largest and smallest nonzero
    # magnitude of any regrouped partial result, and for a sum the smallest
    # nonzero magnitude of its terms).
    cache = {}
    stack = [(expression, False)]
    while stack:
        node, ready = stack.pop()
        if id(node) in cache:
            continue
        work.check()
        kind = type(node)
        if kind is BinaryOp:
            children = (node.left, node.right)
        elif kind in (UnaryOp, SumExpression):
            children = (node.operand,)
        elif kind is SumOverExpression:
            children = tuple(node.terms)
        else:
            children = ()
        if not ready and children:
            stack.append((node, True))
            stack.extend((child, False) for child in children)
            continue
        if kind is Variable:
            lo, hi = bounds[index[id(node)]]
            size = Fraction(max(abs(lo), abs(hi)))
            # A nonzero integer has magnitude at least one.
            result = (size, 0, max(one, size), one, one)
        elif kind is Constant:
            size = abs(_scalar(node.value))
            low = min(one, size) if size else one
            result = (size, 0, max(one, size), low, low)
        elif kind in (UnaryOp, SumExpression, SumOverExpression) or node.op in ("+", "-"):
            parts = [cache[id(child)] for child in children]
            if not parts:  # an empty sum is exactly zero
                cache[id(node)] = (Fraction(0), 0, one, one, one)
                continue
            # A nonzero partial sum of binary64 terms of magnitude at least L is
            # a multiple of ulp(L) >= L * 2**-53, in any order or grouping of
            # the whole flattened sum.
            terms = min(part[4] for part in parts)
            result = (
                sum((part[0] for part in parts), Fraction(0)),
                sum(part[1] for part in parts) + len(parts) - 1,
                sum((part[2] for part in parts), Fraction(0)),
                terms * _UNIT,
                terms,
            )
        elif node.op == "*":
            a, b = cache[id(node.left)], cache[id(node.right)]
            low = a[3] * b[3]
            result = (a[0] * b[0], a[1] + b[1] + 1, a[2] * b[2], low, low)
        elif type(node.right) is not Constant:
            raise _Decline
        elif node.op == "/":
            a, c = cache[id(node.left)], abs(_scalar(node.right.value))
            low = a[3] * min(one, 1 / c)
            result = (a[0] / c, a[1] + 2, a[2] * max(one, 1 / c), low, low)
        else:  # "**" with literal exponent 0, 1 or 2
            a, power = cache[id(node.left)], _scalar(node.right.value)
            if power == 0:
                result = (one, 0, one, one, one)
            elif not _libm_premise():
                raise _Decline
            else:
                if libm is not None:
                    libm.append(True)
                # x**2 is x * x: each term passes the base's operations twice,
                # plus up to four roundings of a pow call.
                k = int(power)
                result = (a[0] ** k, k * a[1] + 4, a[2] ** k, a[3] ** k, a[3] ** k)
        if result[2] > _HUGE or result[3] < _SMALL:
            raise _Decline
        work.check(result[0], result[2], result[3])
        cache[id(node)] = result
    size, operations = cache[id(expression)][:2]
    k = 2 * operations
    if k * _UNIT >= 1:
        raise _Decline
    return k * _UNIT / (1 - k * _UNIT) * size


def _evaluate(polynomial, point, work):
    total = Fraction(0)
    for key, coefficient in polynomial.items():
        value = coefficient
        for index in key:
            value *= point[index]
        total += value
        work.check(total)
    return total


def _row_margin(polynomial, point, work):
    """A violation above this at an integer point means the solver rejects it too.

    It covers the solver's scaled tolerance at the point, and how far the row can
    move for a coordinate within the integrality tolerance of that point.
    """
    scale = Fraction(1)
    moved = Fraction(0)
    jacobian_times_point = Fraction(0)
    for key, coefficient in polynomial.items():
        term = near = abs(coefficient)
        for index in key:
            term *= abs(point[index])
            near *= abs(point[index]) + _INTEGRALITY_TOLERANCE
        if key:
            jacobian_times_point += len(key) * term
        else:
            scale = max(scale, term)
        moved += near - term
        work.check(jacobian_times_point, moved)
    scale = max(scale, jacobian_times_point)
    return _MARGIN_FACTOR * (_POINT_TOLERANCE * scale + moved)


def _feasible(rows, point, work):
    """True if every row holds exactly, False if one is clearly violated; else refuse."""
    undecided = False
    for polynomial, sense in rows:
        value = _evaluate(polynomial, point, work)
        violation = value if sense == "<=" else -value if sense == ">=" else abs(value)
        if violation <= 0:
            continue
        if violation > _row_margin(polynomial, point, work):
            return False
        undecided = True
    if undecided:
        raise _Decline
    return True


def _factor(polynomial, n, work):
    """Exact LDL factors of the quadratic part, its center and its minimum."""
    matrix = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    linear = [polynomial.get((i,), Fraction(0)) for i in range(n)]
    for key, value in polynomial.items():
        if len(key) == 2:
            i, j = key
            if i == j:
                matrix[i][i] += value
            else:
                matrix[i][j] += value / 2
                matrix[j][i] += value / 2
    lower = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    diagonal = []
    for i in range(n):
        pivot = matrix[i][i] - sum(lower[i][k] ** 2 * diagonal[k] for k in range(i))
        work.check(pivot)
        if pivot <= 0:
            raise _Decline
        diagonal.append(pivot)
        for j in range(i + 1, n):
            lower[j][i] = (
                matrix[j][i] - sum(lower[j][k] * lower[i][k] * diagonal[k] for k in range(i))
            ) / pivot
            work.check(lower[j][i])
    transformed = []
    for i in range(n):
        transformed.append(-linear[i] / 2 - sum(lower[i][j] * transformed[j] for j in range(i)))
        work.check(transformed[-1])
    center = [Fraction(0)] * n
    for i in reversed(range(n)):
        center[i] = transformed[i] / diagonal[i] - sum(
            lower[j][i] * center[j] for j in range(i + 1, n)
        )
        work.check(center[i])
    minimum = polynomial.get((), Fraction(0)) + sum(linear[i] * center[i] / 2 for i in range(n))
    work.check(minimum)
    return lower, diagonal, center, minimum, linear


def _sublevel_box(polynomial, bounds, level, work):
    """Integer box containing every point of ``bounds`` with objective <= ``level``.

    With A = L D L^T, the sublevel set is ``(x - c)^T A (x - c) <= level - minimum``,
    whose extent in coordinate i is ``sqrt((level - minimum) * inv(A)_ii)``.
    """
    n = len(bounds)
    lower, diagonal, center, minimum, _ = _factor(polynomial, n, work)
    inverse = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i):
            inverse[i][j] = -sum(lower[i][k] * inverse[k][j] for k in range(j, i))
            work.check(inverse[i][j])
    box = []
    for i, (lo, hi) in enumerate(bounds):
        extent = max(Fraction(0), level - minimum) * sum(
            inverse[k][i] ** 2 / diagonal[k] for k in range(i, n)
        )
        work.check(extent)
        radius = math.isqrt(math.ceil(extent)) + 1
        box.append((max(lo, math.floor(center[i]) - radius), min(hi, math.ceil(center[i]) + radius)))
    return box


def _minimize(polynomial, rows, bounds, work, excluded=None):
    """Enumerate the strict incumbent ellipsoid using exact LDL arithmetic.

    A list given as ``excluded`` receives ``(value, point)`` for every point a
    row excluded while its value was below the incumbent's.
    """
    n = len(bounds)
    lower, diagonal, center, minimum, linear = _factor(polynomial, n, work)

    # A nearby feasible point supplies a finite search radius. The original
    # constraints need not be convex. If this bounded seed search fails, decline.
    choices = []
    for value, (lo, hi) in zip(center, bounds):
        choices.append(
            tuple(
                sorted(
                    {max(lo, min(hi, math.floor(value))), max(lo, min(hi, math.ceil(value)))},
                    key=lambda integer: (abs(integer - value), integer),
                )
            )
        )
    best_point = None
    best_value = None
    for point in product(*choices):
        work.check()
        if _feasible(rows, point, work):
            best_point = point
            best_value = _evaluate(polynomial, point, work)
            break
        if excluded is not None:
            excluded.append((_evaluate(polynomial, point, work), point))
    if best_point is None:
        raise _Decline
    point = [0] * n
    visited = 0

    def visit(i, spent):
        nonlocal best_point, best_value, visited
        work.check(spent)
        if i < 0:
            visited += 1
            value = _evaluate(polynomial, point, work)
            if value < best_value:
                if _feasible(rows, point, work):
                    best_point, best_value = tuple(point), value
                elif excluded is not None:
                    excluded.append((value, tuple(point)))
            return
        remaining = best_value - minimum - spent
        if remaining <= 0:
            return
        conditional = center[i] - sum(lower[j][i] * (point[j] - center[j]) for j in range(i + 1, n))
        radius_squared = remaining / diagonal[i]
        work.check(conditional, radius_squared)
        # If conditional=a/b, b*x-a is integral. Its largest possible magnitude
        # follows from one integer square root; no floating square root is used.
        a, b = conditional.numerator, conditional.denominator
        radius = math.isqrt((b * b * radius_squared.numerator) // radius_squared.denominator)
        lo = max(bounds[i][0], -(-(a - radius) // b))
        hi = min(bounds[i][1], (a + radius) // b)
        left, right = min(hi, math.floor(conditional)), max(lo, math.floor(conditional) + 1)
        while left >= lo or right <= hi:
            work.check()
            if right > hi or (left >= lo and conditional - left <= right - conditional):
                integer = left
                left -= 1
            else:
                integer = right
                right += 1
            energy = spent + diagonal[i] * (integer - conditional) ** 2
            work.check(energy)
            if energy < best_value - minimum:
                point[i] = integer
                visit(i - 1, energy)

    visit(n - 1, Fraction(0))
    if not _feasible(rows, best_point, work):
        raise _Decline
    if _evaluate(polynomial, best_point, work) != best_value:
        raise _Decline
    return best_value, best_point, visited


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
    """Return a certified result, or ``None`` without mutating the model.

    The caller reads the switch before importing this module. ``gap_tolerance``
    is not used: a proved optimum closes only within
    ``min(abs_gap_tolerance, 1e-9)``.
    A refusal publishes no partial bound, removes the evaluator caches its native
    checks attached to ``model`` and charges its work to the caller's existing
    whole-solve clock. Reports the feature's marker line: applicable means the
    source was captured, acted means a result is returned.
    """
    from discopt.solvers._publication import _drop_new_caches

    started = time.perf_counter()
    admitted = []
    result = None
    before = set(vars(model))
    try:
        result = _try_solve(model, time_limit, gap_tolerance, abs_gap_tolerance, admitted)
        if result is None:
            _drop_new_caches(model, before)
        return result
    finally:
        feature_marker(
            "integer-quadratic",
            applicable=admitted,
            acted=result is not None,
            seconds=time.perf_counter() - started,
        )


def _try_solve(model, time_limit, gap_tolerance, abs_gap_tolerance, admitted):
    """The attempt itself. Appends to ``admitted`` once the source is captured."""
    import numpy as np

    from discopt.modeling.core import SolveResult
    from discopt.solvers._gap import BOUND_INF, reported_gap
    from discopt.validation.feasibility import verify_point

    started = time.perf_counter()
    work = _Work(started + min(0.5, max(0.0, time_limit)))
    try:
        source = _capture(model, work)
        admitted.append(True)
        descriptor, bounds, polynomial, rows, sign = source
        excluded = []
        value, point, visited = _minimize(polynomial, rows, bounds, work, excluded)
        if _capture(model, work) != source:
            raise _Decline
        if not all(saved[3] <= integer <= saved[4] for saved, integer in zip(descriptor, point)):
            raise _Decline
        # The bound covers the native objective at every point of the searched
        # box. A point whose exact value is above value + coarse is natively above
        # value, so only the sublevel box below that level needs the finer bound.
        expression = model._objective.expression
        libm = []
        coarse = _native_error(expression, bounds, model._variables, work, libm)
        near = _sublevel_box(polynomial, bounds, value + coarse, work)
        error = _native_error(expression, near, model._variables, work, libm)
        objective = _rounded(sign * value, upward=sign == 1)
        bound = _rounded(sign * (value - error), upward=sign == -1)
        if max(abs(objective), abs(bound)) >= BOUND_INF:
            raise _Decline
        tolerance = float(abs_gap_tolerance)
        closing = _CLOSING_GAP if tolerance >= 1e-9 else Fraction(max(0.0, tolerance))
        if abs(Fraction(objective) - Fraction(bound)) > closing:
            raise _Decline
        try:
            evaluator = make_evaluator(model)
        except ImportError:  # for example JAX selected but missing
            raise _Decline from None
        # The error bound assumes binary64 with gradual underflow; JAX on CPU
        # flushes subnormals to zero.
        if type(evaluator) is not TapeNLPEvaluator:
            raise _Decline
        # The exact row screen reads simplified coefficients, while the native
        # evaluator rounds the original expression. A point it excluded that
        # would improve the result must also fail the native check.
        for excluded_value, excluded_point in excluded:
            work.check()
            if excluded_value < value and verify_point(
                model, np.array(excluded_point, dtype=float), evaluator=evaluator
            ):
                raise _Decline
        witness = verify_point(
            model, np.array(point, dtype=float), with_objective=True, evaluator=evaluator
        )
        if not witness or any(
            abs(Fraction(witness.objective) - Fraction(end)) > closing for end in (objective, bound)
        ):
            raise _Decline
        # The model's last solve is a possible incumbent. ``objective`` is at
        # least as good as the exact optimum, so a point beyond the optimum by
        # more than the closing gap is beyond ``objective`` by more than it too.
        from discopt.solvers._publication import start_points, starts_beat

        if starts_beat(model, start_points(model=model), objective, epsilon=closing,
                       evaluator=evaluator):
            raise _Decline
        # The floating-point environment may have changed while the tape was
        # built and evaluated: the premise must still hold afterwards.
        if libm and not _libm_premise():
            raise _Decline
        work.check()
    except (_Decline, OverflowError, ValueError, ZeroDivisionError):
        return None
    elapsed = time.perf_counter() - started
    return SolveResult(
        status="optimal",
        objective=objective,
        bound=bound,
        gap=reported_gap(objective, bound, abs_tol=abs_gap_tolerance),
        x={saved[1]: np.asarray(float(integer)) for saved, integer in zip(descriptor, point)},
        wall_time=elapsed,
        python_time=elapsed,
        node_count=0,
        gap_certified=True,
        bound_valid=True,
        bound_source="exact_search",
        algorithm_route="integer-quadratic",
        termination="exhausted",
        solver_stats={
            "integer_quadratic/closed": 1,
            "integer_quadratic/leaves": visited,
            "integer_quadratic/operations": work.operations,
        },
    )
