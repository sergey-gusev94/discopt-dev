"""Original-model certificates for bounded integer convex quadratics.

The numerical proposal has no authority: exact captured data, outward intervals
and complete traversal determine every bound. No model row is rewritten.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from fractions import Fraction as F


class Refuse(Exception):
    """The independent check cannot finish under its declared contract."""


def check_arithmetic_environment():
    """Known IEEE/libm contracts, including the EL9 decision-run platform.

    glibc 2.34 and 2.39 dbl-64/e_sqrt.c specify correctly rounded sqrt;
    basic binary64 operations require nearest rounding and gradual underflow.
    Native expression evaluation only verifies a terminal exact-model point.
    """
    import ctypes
    import platform
    import struct
    import sys

    if sys.platform != "linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise Refuse("unsupported arithmetic platform")
    try:
        libc = ctypes.CDLL(None)
        libc.gnu_get_libc_version.restype = ctypes.c_char_p
        version = libc.gnu_get_libc_version()
        rounding = libc.fegetround()
    except (AttributeError, OSError) as exc:
        raise Refuse("unknown libc arithmetic") from exc
    if version not in (b"2.34", b"2.39"):
        raise Refuse("unverified libc version")
    info = sys.float_info
    if (info.radix, info.mant_dig, info.max_exp) != (2, 53, 1024) or rounding != 0:
        raise Refuse("unsupported binary64 or rounding mode")
    # Neither arithmetic nor float.hex may inspect the reference value:
    # DAZ can make comparisons with a subnormal behave as comparisons with 0.
    tiny = struct.unpack("<d", b"\x01" + b"\x00" * 7)[0]
    if struct.pack("<d", tiny * 1.0) != b"\x01" + b"\x00" * 7:
        raise Refuse("nonstandard subnormal mode")


@dataclass
class Work:
    exact_limit: int = 8_000_000
    float_limit: int = 4_000_000
    exact: int = 0
    floating: int = 0
    visits: int = 0
    values: int = 0
    deadline: float | None = None

    def fp(self, count=1):
        if (
            self.deadline is not None
            and self.floating // 128 != (self.floating + count) // 128
            and time.perf_counter() >= self.deadline
        ):
            raise Refuse("solve deadline")
        if self.floating + count > self.float_limit:
            raise Refuse("interval work")
        self.floating += count

    def charge(self, a, b=F(0)):
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise Refuse("solve deadline")
        aa = max(a.numerator.bit_length(), a.denominator.bit_length(), 1)
        bb = max(b.numerator.bit_length(), b.denominator.bit_length(), 1)
        cost = 64 + (1 + (aa + 63) // 64 + (bb + 63) // 64) ** 2
        if max(aa, bb) > 4096 or self.exact + cost > self.exact_limit:
            raise Refuse("exact work or bits")
        self.exact += cost

    def op(self, op, a, b):
        self.charge(a, b)
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            if not b:
                raise Refuse("zero divisor")
            v = a / b
        if max(v.numerator.bit_length(), v.denominator.bit_length()) > 4096:
            raise Refuse("result bits")
        return v

    def rational(self, value):
        self.fp()
        try:
            v = float(value)
        except OverflowError as exc:
            raise Refuse("nonfinite data") from exc
        if not math.isfinite(v):
            raise Refuse("nonfinite data")
        q = F(v)
        self.charge(q)
        return q


class Interval:
    def __init__(self, work):
        self.w = work

    def checked(self, a, b):
        self.w.fp(2)
        if not math.isfinite(a) or not math.isfinite(b) or a > b:
            raise Refuse("nonfinite interval")
        return a, b

    def enc(self, q):
        self.w.charge(q)
        self.w.fp(3)
        try:
            v = float(q)
        except OverflowError as exc:
            raise Refuse("nonfinite conversion") from exc
        return self.checked(math.nextafter(v, -math.inf), math.nextafter(v, math.inf))

    def add(self, a, b):
        self.w.fp(4)
        return self.checked(
            math.nextafter(a[0] + b[0], -math.inf), math.nextafter(a[1] + b[1], math.inf)
        )

    def sub(self, a, b):
        self.w.fp(2)
        return self.add(a, (-b[1], -b[0]))

    def mul(self, a, b):
        self.w.fp(12)
        vals = [x * y for x in a for y in b]
        if not all(math.isfinite(v) for v in vals):
            raise Refuse("nonfinite product")
        return self.checked(
            math.nextafter(min(vals), -math.inf), math.nextafter(max(vals), math.inf)
        )

    def div(self, a, b):
        self.w.fp(15)
        if b[0] <= 0 <= b[1]:
            raise Refuse("interval zero divisor")
        vals = [x / y for x in a for y in b]
        if not all(math.isfinite(v) for v in vals):
            raise Refuse("nonfinite quotient")
        return self.checked(
            math.nextafter(min(vals), -math.inf), math.nextafter(max(vals), math.inf)
        )

    def square(self, a):
        self.w.fp(9)
        vals = [a[0] * a[0], a[1] * a[1]]
        if not all(math.isfinite(v) for v in vals):
            raise Refuse("nonfinite square")
        lower = 0.0 if a[0] <= 0 <= a[1] else math.nextafter(min(vals), -math.inf)
        return self.checked(max(0.0, lower), math.nextafter(max(vals), math.inf))


@dataclass
class Polynomial:
    terms: dict
    absolute: dict
    operations: int
    graph: object = None
    mapping: dict | None = None
    carrier_absolute: F = F(1)

    def value(self, x, w):
        v = F(0)
        for key, coeff in self.terms.items():
            w.fp(len(key))
            if any(not x[j] for j in key):
                continue
            term = coeff
            for j in key:
                term = w.op("*", term, F(x[j]))
            v = w.op("+", v, term)
        return v

    def error(self, magnitudes, w):
        if self.graph is not None:
            return graph_error(self.graph, magnitudes, self.mapping, w)
        v = F(0)
        for key, coeff in self.absolute.items():
            term = coeff
            for j in key:
                term = w.op("*", term, magnitudes[j])
            v = w.op("+", v, term)
        # Expanded source tree, including scalar multiplications and square.
        mu = F(self.operations + 2, 2**53)
        if mu >= 1:
            raise Refuse("graph error")
        return w.op("*", w.op("/", mu, 1 - mu), v)


def graph_error(graph, magnitudes, mapping, w):
    """Absolute native evaluation error, including gradual underflow.

    The immutable source tree is walked before the ordinary solver mutates it.
    Outward binary64 operations bound propagation through every source operation;
    algebraic cancellation never shrinks this envelope.
    """
    iv = Interval(w)
    stack = [(graph, False)]
    values = []

    def add(a, b):
        return iv.add((a, a), (b, b))[1]

    def mul(a, b):
        return iv.mul((a, a), (b, b))[1]

    def divide(a, b):
        return iv.div((a, a), (b, b))[1]

    def product(a, b):
        magnitude = mul(a[0], b[0])
        error = add(add(mul(a[0], b[1]), mul(b[0], a[1])), mul(a[1], b[1]))
        error = add(error, mul(2**-51, mul(add(a[0], a[1]), add(b[0], b[1]))))
        return magnitude, add(error, math.ulp(0.0))

    while stack:
        node, done = stack.pop()
        op, children, data = node
        w.fp()
        if op == "var":
            j = mapping.get(data, data) if mapping is not None else data
            values.append((0.0 if j is None else iv.enc(magnitudes[j])[1], 0.0))
            continue
        if op == "const":
            values.append((iv.enc(abs(data))[1], 0.0))
            continue
        if not done:
            stack.append((node, True))
            stack.extend((a, False) for a in reversed(children))
            continue
        args = values[-len(children) :] if children else []
        if children:
            del values[-len(children) :]
        if op == "neg":
            values.append(args[0])
        elif op in ("+", "-", "sum"):
            value = (0.0, 0.0)
            for a in args:
                magnitude = add(value[0], a[0])
                error = add(add(value[1], a[1]), mul(2**-52, add(magnitude, add(value[1], a[1]))))
                value = (magnitude, add(error, math.ulp(0.0)))
            values.append(value)
        elif op == "*":
            values.append(product(*args))
        elif op == "square":
            values.append(product(args[0], args[0]))
        elif op == "/":
            a = args[0]
            den = abs(float(data))
            magnitude = divide(a[0], den)
            values.append(
                (
                    magnitude,
                    add(
                        divide(a[1], den),
                        add(mul(2**-52, divide(add(a[0], a[1]), den)), math.ulp(0.0)),
                    ),
                )
            )
        else:
            raise Refuse("graph opcode")
    return w.rational(values[0][1])


def capture_expression(expr, indices, w):
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        IndexExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    # This walk also checks every operand before polynomial cancellation.
    stack = [(expr, False)]
    values = []
    while stack:
        node, done = stack.pop()
        if not done:
            w.visits += 1
            if w.visits > 65536:
                raise Refuse("expression visits")
            if isinstance(node, Variable):
                if id(node) not in indices:
                    raise Refuse("array variable")
                key = (indices[id(node)],)
                values.append(Polynomial({key: F(1)}, {key: F(1)}, 0, ("var", (), key[0])))
                continue
            if isinstance(node, IndexExpression):
                raise Refuse("indexed expression")
            if isinstance(node, Constant):
                if node.value.shape:
                    raise Refuse("array constant")
                c = w.rational(node.value)
                values.append(Polynomial({(): c}, {(): abs(c)}, 0, ("const", (), c)))
                continue
            if isinstance(node, UnaryOp) and node.op == "neg":
                children = [node.operand]
            elif isinstance(node, SumOverExpression):
                children = node.terms
            elif isinstance(node, BinaryOp) and node.op in ("+", "-", "*", "/", "**"):
                children = [node.left, node.right]
            else:
                raise Refuse("unsupported expression")
            stack.append((node, True))
            stack.extend((v, False) for v in reversed(children))
            continue
        if isinstance(node, UnaryOp):
            a = values.pop()
            values.append(
                Polynomial(
                    {k: w.op("*", v, F(-1)) for k, v in a.terms.items()},
                    a.absolute,
                    a.operations + 1,
                    ("neg", (a.graph,), None),
                )
            )
            continue
        count = len(node.terms) if isinstance(node, SumOverExpression) else 2
        parts = values[-count:] if count else []
        if count:
            del values[-count:]
        graph = (
            "sum" if isinstance(node, SumOverExpression) else node.op,
            tuple(p.graph for p in parts),
            None,
        )
        if isinstance(node, SumOverExpression) or node.op in ("+", "-"):
            terms = parts[0].terms if parts else {}
            absolute = parts[0].absolute if parts else {}
            operations = count + sum(a.operations for a in parts)
            for i, a in enumerate(parts[1:], 1):
                sign = (
                    F(-1)
                    if not isinstance(node, SumOverExpression) and node.op == "-" and i
                    else F(1)
                )
                for key, v in a.terms.items():
                    terms[key] = w.op("+", terms.get(key, F(0)), w.op("*", v, sign))
                for key, v in a.absolute.items():
                    absolute[key] = w.op("+", absolute.get(key, F(0)), v)
        else:
            a, b = parts
            if node.op == "**":
                if not isinstance(node.right, Constant) or b.terms != {(): F(2)}:
                    raise Refuse("non-square power")
                graph = ("square", (a.graph,), None)
                b = a
            if node.op == "/":
                if not isinstance(node.right, Constant) or set(b.terms) != {()} or not b.terms[()]:
                    raise Refuse("nonconstant divisor")
                divisor = b.terms[()]
                graph = ("/", (a.graph,), divisor)
                terms = {k: w.op("/", v, divisor) for k, v in a.terms.items()}
                absolute = {k: w.op("/", v, abs(divisor)) for k, v in a.absolute.items()}
            else:
                terms = {}
                absolute = {}
                for source, other, out in (
                    (a.terms, b.terms, terms),
                    (a.absolute, b.absolute, absolute),
                ):
                    for ka, va in source.items():
                        for kb, vb in other.items():
                            key = tuple(sorted(ka + kb))
                            if len(key) > 2:
                                raise Refuse("degree")
                            out[key] = w.op("+", out.get(key, F(0)), w.op("*", va, vb))
            operations = a.operations + b.operations + 2
        terms = {k: v for k, v in terms.items() if v}
        if sum(len(p.terms) + len(p.absolute) for p in values) + len(terms) + len(absolute) > 10000:
            raise Refuse("proof storage")
        values.append(Polynomial(terms, absolute, operations, graph))
    if len(values) != 1:
        raise Refuse("expression stack")
    return values[0]


@dataclass
class Source:
    objective: Polynomial
    rows: list  # (polynomial, lower side, upper side)
    lower: list
    upper: list
    variables: list = field(default_factory=list)
    carrier: int | None = None


def capture(model, w):
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        Constraint,
        ObjectiveSense,
        SumOverExpression,
        UnaryOp,
        Variable,
        VarType,
    )

    vs = model._variables
    if not 1 <= len(vs) <= 65 or len(model._constraints) > 256 or model._objective is None:
        raise Refuse("model counts")
    if any(v.shape for v in vs) or model._objective.sense != ObjectiveSense.MINIMIZE:
        raise Refuse("layout or objective sense")
    if any(type(row) is not Constraint for row in model._constraints):
        raise Refuse("nonalgebraic row")
    if (
        model._builder_linear_blocks
        or model._builder_linear_objective is not None
        or model._builder_quadratic_objective is not None
    ):
        raise Refuse("builder-only algebra")
    if any(
        getattr(model, attr, ())
        for attr in (
            "_disjunctions",
            "_indicators",
            "_sos_constraints",
            "_logical_constraints",
            "_complementarities",
        )
    ):
        raise Refuse("nonalgebraic rows")
    continuous = [i for i, v in enumerate(vs) if v.var_type == VarType.CONTINUOUS]
    if len(continuous) > 1:
        raise Refuse("continuous core")
    indices = {id(v): i for i, v in enumerate(vs)}
    # Structural pass before allocating rational polynomials.
    pending = [model._objective.expression] + [r.body for r in model._constraints]
    visits = 0
    while pending:
        node = pending.pop()
        visits += 1
        w.fp()
        if visits > 65536:
            raise Refuse("expression visits")
        if isinstance(node, Variable):
            if id(node) not in indices:
                raise Refuse("array variable")
        elif isinstance(node, Constant):
            if node.value.shape or not math.isfinite(float(node.value)):
                raise Refuse("constant domain")
        elif isinstance(node, UnaryOp) and node.op == "neg":
            pending.append(node.operand)
        elif isinstance(node, SumOverExpression):
            pending.extend(node.terms)
        elif isinstance(node, BinaryOp) and node.op in ("+", "-", "*", "/", "**"):
            pending.extend((node.left, node.right))
        else:
            raise Refuse("unsupported expression")
    objective = capture_expression(model._objective.expression, indices, w)
    rows = []
    for row in model._constraints:
        if row.rhs != 0 or row.sense not in ("<=", ">=", "=="):
            raise Refuse("row side")
        poly = capture_expression(row.body, indices, w)
        rows.append(
            (poly, F(0) if row.sense != "<=" else None, F(0) if row.sense != ">=" else None)
        )
        if sum(len(p.terms) + len(p.absolute) for p, _, _ in rows) > 10000:
            raise Refuse("proof storage")
    continuous = [i for i, v in enumerate(vs) if v.var_type == VarType.CONTINUOUS]
    carrier = None
    if continuous:
        if len(continuous) != 1:
            raise Refuse("continuous core")
        carrier = continuous[0]
        if model._objective.expression is not vs[carrier]:
            raise Refuse("carrier objective program")
        if (
            objective.terms != {(carrier,): F(1)}
            or not math.isinf(float(vs[carrier].lb))
            or not math.isinf(float(vs[carrier].ub))
        ):
            raise Refuse("carrier objective or bounds")
        uses = [k for k, (p, _, _) in enumerate(rows) if any(carrier in key for key in p.absolute)]
        if len(uses) != 1:
            raise Refuse("carrier ownership")
        k = uses[0]
        poly, lo, up = rows.pop(k)
        if (
            lo is not None
            or up != 0
            or poly.terms.get((carrier,)) != -1
            or any(carrier in key and key != (carrier,) for key in poly.absolute)
        ):
            raise Refuse("carrier row")
        objective = Polynomial(
            {k: v for k, v in poly.terms.items() if carrier not in k},
            {k: v for k, v in poly.absolute.items() if carrier not in k},
            poly.operations,
            poly.graph,
            carrier_absolute=poly.absolute.get((carrier,), F(1)),
        )
    ids = [i for i in range(len(vs)) if i != carrier]
    if len(ids) > 64:
        raise Refuse("integer dimension")
    remap = {v: i for i, v in enumerate(ids)}

    def mapped(p):
        return Polynomial(
            {tuple(remap[j] for j in k): v for k, v in p.terms.items()},
            {tuple(remap[j] for j in k): v for k, v in p.absolute.items()},
            p.operations,
            p.graph,
            {j: remap.get(j) for j in range(len(vs))},
            p.carrier_absolute,
        )

    lower = [None if not math.isfinite(float(vs[j].lb)) else w.rational(vs[j].lb) for j in ids]
    upper = [None if not math.isfinite(float(vs[j].ub)) else w.rational(vs[j].ub) for j in ids]
    return Source(
        mapped(objective), [(mapped(p), lo, up) for p, lo, up in rows], lower, upper, vs, carrier
    )


class _PreviewWork(Work):
    """Floating capture for work prediction; never used by a certificate."""

    def charge(self, a, b=0):
        self.fp(4)

    def rational(self, value):
        self.fp(4)
        value = float(value)
        if not math.isfinite(value):
            raise Refuse("nonfinite preview data")
        return value

    def op(self, op, a, b):
        self.fp(6)
        a, b = float(a), float(b)
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a / b
        if not math.isfinite(v):
            raise Refuse("nonfinite preview arithmetic")
        return v


def prepare(model, w):
    """The production gate: a counted preview followed by exact source setup.

    The preview has no authority over a bound, tuple or pruning comparison.
    Its only output used here is permission to spend the exact work allowance.
    """
    from discopt._rust import dual_gap_preview

    check_arithmetic_environment()
    preview = _PreviewWork(float_limit=65_536, deadline=w.deadline)
    try:
        source = capture(model, preview)
    finally:
        w.fp(preview.floating)
    polys = [source.objective] + [p for p, _, _ in source.rows]
    data = [[(list(key), float(v)) for key, v in p.terms.items()] for p in polys]
    # Reserve the native predictor's entire scalar-work allowance before entry.
    # This conservative charge includes unsuccessful attempts and is not refunded.
    w.float_limit = w.floating + 12_000_000
    w.fp(12_000_000)
    admitted, used, values = dual_gap_preview(
        data,
        [None if lo is None else float(lo) for _, lo, _ in source.rows],
        [None if hi is None else float(hi) for _, _, hi in source.rows],
        [None if v is None else float(v) for v in source.lower],
        [None if v is None else float(v) for v in source.upper],
    )
    w.preview_work, w.preview_values = used, values
    if not admitted:
        raise Refuse("predicted lattice work or floating setup")
    # All proof data and multipliers are reconstructed independently.
    w.exact_limit = 8_000_000
    w.float_limit = w.floating + 4_000_000
    engine = Engine(capture(model, w), work=w)
    engine.setup()
    return engine


def factor(q, w):
    n = len(q)
    a = [r[:] for r in q]
    m = [[F(i == j) for j in range(n)] for i in range(n)]
    d = [F(0)] * n
    for k in reversed(range(n)):
        w.charge(a[k][k])
        if a[k][k] <= 0:
            raise Refuse("nonpositive pivot")
        d[k] = a[k][k]
        for j in range(k):
            m[k][j] = w.op("/", a[k][j], d[k])
        for i in range(k):
            for j in range(i + 1):
                a[i][j] = a[j][i] = w.op("-", a[i][j], w.op("*", m[k][i], a[k][j]))
    return m, d


def proposal(q, b, sides, w):
    """Bounded Hildreth dual coordinate ascent, used only as a proposal."""
    import numpy as np

    n = len(q)
    for value in (
        [v for row in q for v in row]
        + b
        + [v for row, _ in sides for v in row]
        + [v for _, v in sides]
    ):
        w.charge(value)
    a = np.asarray([r for r, _ in sides], dtype=float)
    rhs = np.asarray([d for _, d in sides], dtype=float)
    w.fp(4 * n**3 + 4 * len(sides) * n * n)
    try:
        inv = np.linalg.inv(np.asarray(q, dtype=float)) / 2
        h = -inv @ np.asarray(b, dtype=float)
        directions = a @ inv
        diagonal = np.einsum("ij,ij->i", directions, a)
    except np.linalg.LinAlgError:
        return [0.0] * len(sides)
    if not np.all(np.isfinite(h)) or not np.all(np.isfinite(directions)) or np.any(diagonal <= 0):
        return [0.0] * len(sides)
    weights = np.zeros(len(sides))
    # Never truncate on a clock. Each sweep and every dense scalar operation pays.
    for _ in range(512):
        if w.floating + len(sides) * (6 * n + 12) > w.float_limit - 200000:
            break
        largest = 0.0
        for i in range(len(sides)):
            w.fp(6 * n + 12)
            delta = max(0.0, weights[i] + (rhs[i] - a[i] @ h) / diagonal[i]) - weights[i]
            weights[i] += delta
            h += delta * directions[i]
            largest = max(largest, abs(delta))
        if largest <= 1e-13:
            break
    return list(weights)


def certify(q, b, c, sides, weights, m, d, w):
    n = len(q)
    C = w.op
    iv = Interval(w)
    weights = [w.rational(max(0.0, x)) for x in weights]
    p = b[:]
    constant = c
    for (row, rhs), weight in zip(sides, weights):
        constant = C("+", constant, C("*", weight, rhs))
        for j in range(n):
            p[j] = C("-", p[j], C("*", weight, row[j]))
    mi = [[iv.enc(m[i][j]) for j in range(i)] for i in range(n)]
    di = [iv.enc(x) for x in d]
    # Midpoints only propose t. Exact r below removes their error completely.
    z = [0.0] * n
    for i in reversed(range(n)):
        w.fp(4 * (n - i) + 3)
        w.charge(p[i])
        z[i] = -float(p[i]) / 2 - sum(
            (mi[j][i][0] / 2 + mi[j][i][1] / 2) * z[j] for j in range(i + 1, n)
        )
    t = [0.0] * n
    for i in range(n):
        w.fp(4 * i + 5)
        value = z[i] / (di[i][0] / 2 + di[i][1] / 2) - sum(
            (mi[i][j][0] / 2 + mi[i][j][1] / 2) * t[j] for j in range(i)
        )
        if not math.isfinite(value) or abs(value) > 2**52:
            raise Refuse("center range")
        t[i] = math.ldexp(round(math.ldexp(value, 40)), -40)
    t = [w.rational(v) for v in t]
    qt = []
    for row in q:
        value = F(0)
        for a, x in zip(row, t):
            value = C("+", value, C("*", a, x))
        qt.append(value)
    residual = [C("+", C("*", F(2), v), p[i]) for i, v in enumerate(qt)]
    value = constant
    for i in range(n):
        value = C("+", value, C("*", t[i], C("+", qt[i], p[i])))
    z = [None] * n
    for i in reversed(range(n)):
        z[i] = iv.enc(residual[i])
        for j in range(i + 1, n):
            z[i] = iv.sub(z[i], iv.mul(mi[j][i], z[j]))
    correction = (0.0, 0.0)
    for i in range(n):
        correction = iv.add(correction, iv.div(iv.square(z[i]), di[i]))
    correction = iv.div(correction, (4.0, 4.0))
    lower = C("-", value, w.rational(correction[1]))
    v = [None] * n
    for i in range(n):
        v[i] = iv.div(z[i], di[i])
        for j in range(i):
            v[i] = iv.sub(v[i], iv.mul(mi[i][j], v[j]))
    h = [iv.sub(iv.enc(t[i]), iv.div(v[i], (2.0, 2.0))) for i in range(n)]
    return dict(phi=lower, constant=constant, h=h, mi=mi, di=di, weights=weights)


@dataclass
class Certificate:
    lower: F | None = None
    exact_lower: F | None = None
    # Cutoff of the last completed round, and the cutoff it started with.
    cutoff: F | None = None
    round_cutoff: F | None = None
    winner: list | None = None
    value: F | None = None
    counters: dict = field(
        default_factory=lambda: dict(
            applicable=0,
            completed=0,
            published=0,
            incumbents=0,
            fixing_attempts=0,
            fixings=0,
            ties=0,
            ambiguous=0,
            values=0,
            exact=0,
            floating=0,
        )
    )
    reason: str = ""


class Engine:
    def __init__(self, source, *, tolerance=1e-4, integrality=1e-5, work=None):
        self.s = source
        self.w = Work() if work is None else work
        self.iv = Interval(self.w)
        self.result = Certificate()
        self.tol = F(tolerance)
        self.tau = F(integrality)

    def setup(self):
        self.w.fp(8)
        check_arithmetic_environment()
        s = self.s
        w = self.w
        C = w.op
        n = len(s.lower)
        self.q = [[F(0)] * n for _ in range(n)]
        self.b = [F(0)] * n
        self.c = s.objective.terms.get((), F(0))
        for key, value in s.objective.terms.items():
            if len(key) == 1:
                self.b[key[0]] = value
            if len(key) == 2:
                i, j = key
                if i == j:
                    self.q[i][i] = value
                else:
                    self.q[i][j] = self.q[j][i] = C("/", value, F(2))
        self.m, self.d = factor(self.q, w)
        # Diagnostic outer tube only. Native bounds use relative allowances;
        # only the exact stored-model certificate is eligible for return.
        self.Ylo = [None if v is None else C("-", v, self.tol) for v in s.lower]
        self.Yhi = [None if v is None else C("+", v, self.tol) for v in s.upper]
        # Derive missing upper bounds from a positive affine upper budget.
        for p, lo, up in s.rows:
            if up is None or any(len(k) > 1 for k in p.absolute):
                continue
            coeff = [p.terms.get((j,), F(0)) for j in range(n)]
            if not all(v > 0 for v in coeff) or any(v is None for v in self.Ylo):
                continue
            # Unsigned source coefficients account for cancellation and graph error.
            gamma = F(p.operations + 2, 2**53)
            ratio = max(p.absolute.get((j,), F(0)) / coeff[j] for j in range(n))
            gain = C("*", gamma, ratio)
            if gain >= F(1, 2):
                continue
            negative = F(0)
            for j in range(n):
                negative = C("+", negative, C("*", coeff[j], max(F(0), -self.Ylo[j])))
            rhs = C("+", C("-", up, p.terms.get((), F(0))), self.tol)
            rhs = C("+", rhs, C("*", gamma, p.absolute.get((), F(0))))
            rhs = C("+", rhs, p.error([F(0)] * n, w))
            rhs = C("/", C("+", rhs, C("*", C("*", F(2), gain), negative)), C("-", F(1), gain))
            for j in range(n):
                bound = C("/", C("+", rhs, negative), coeff[j])
                if self.Yhi[j] is None or bound < self.Yhi[j]:
                    self.Yhi[j] = bound
        if any(v is None for v in self.Ylo + self.Yhi):
            raise Refuse("finite outer box")
        self.Ylo = [w.rational(math.nextafter(float(v), -math.inf)) for v in self.Ylo]
        self.Yhi = [w.rational(math.nextafter(float(v), math.inf)) for v in self.Yhi]
        self.lo = [math.ceil(C("-", v, self.tau)) for v in self.Ylo]
        self.hi = [math.floor(C("+", v, self.tau)) for v in self.Yhi]
        if any(a > b or max(abs(a), abs(b)) > 2**50 for a, b in zip(self.lo, self.hi)):
            raise Refuse("integer box")
        magnitudes = [max(abs(a), abs(b)) for a, b in zip(self.Ylo, self.Yhi)]
        rounded = [F(max(abs(a), abs(b))) for a, b in zip(self.lo, self.hi)]
        self.eta = []
        for poly, lo, up in s.rows:
            error = poly.error(magnitudes, w)
            displacement = F(0)
            for key, coef in poly.terms.items():
                if len(key) == 1:
                    displacement = C("+", displacement, C("*", abs(coef), self.tau))
                if len(key) == 2:
                    i, j = key
                    displacement = C(
                        "+",
                        displacement,
                        C(
                            "*",
                            abs(coef),
                            C(
                                "+",
                                C("*", self.tau, C("+", rounded[i], rounded[j])),
                                C("*", self.tau, self.tau),
                            ),
                        ),
                    )
            self.eta.append(C("+", self.tol, C("+", error, displacement)))
        sides = []
        kinds = []
        for k, (poly, lo, up) in enumerate(s.rows):
            if any(len(key) > 1 for key in poly.terms):
                continue
            row = [poly.terms.get((j,), F(0)) for j in range(n)]
            constant = poly.terms.get((), F(0))
            if lo is not None:
                sides.append((row, C("-", lo, constant)))
                kinds.append(("row", k))
            if up is not None:
                sides.append(([-v for v in row], C("-", constant, up)))
                kinds.append(("row", k))
        for j in range(n):
            a = [F(0)] * n
            a[j] = F(1)
            sides.append((a, F(self.lo[j])))
            kinds.append(("lo", j))
            a = [F(0)] * n
            a[j] = F(-1)
            sides.append((a, F(-self.hi[j])))
            kinds.append(("hi", j))
        weights = proposal(self.q, self.b, sides, w)
        self.cert = certify(self.q, self.b, self.c, sides, weights, self.m, self.d, w)
        self.unconstrained = (
            self.c
            if not any(self.b)
            else certify(self.q, self.b, self.c, [], [], self.m, self.d, w)["phi"]
        )
        self.kinds = kinds
        self.setup_work = (w.exact, w.floating)
        self.objective_error = s.objective.error(magnitudes, w)
        self.Etau = F(0)
        for row in self.q:
            for v in row:
                self.Etau = C("+", self.Etau, C("*", abs(v), C("*", self.tau, self.tau)))
        # Global displacement is conservative but independent of the region.
        self.displacement = F(0)
        for key, coef in s.objective.terms.items():
            if len(key) == 1:
                self.displacement = C("+", self.displacement, C("*", abs(coef), self.tau))
            if len(key) == 2:
                i, j = key
                self.displacement = C(
                    "+",
                    self.displacement,
                    C(
                        "*",
                        abs(coef),
                        C(
                            "+",
                            C("*", self.tau, C("+", rounded[i], rounded[j])),
                            C("*", self.tau, self.tau),
                        ),
                    ),
                )
        self.result.counters["applicable"] = 1

    def rounds(self, *, initial=False):
        w = self.w
        C = w.op
        iv = self.iv
        s = self.s
        n = len(s.lower)
        cert = self.cert
        w.exact_limit = w.exact + (250_000 if initial else 2_000_000)
        w.float_limit = w.floating + (500_000 if initial else 8_000_000)
        # The row allowances affect only the constant, not r, C+ or h.
        phi = cert["phi"]
        for weight, (kind, k) in zip(cert["weights"], self.kinds):
            if kind == "row":
                phi = C("-", phi, C("*", weight, self.eta[k]))
        lower_pi = [F(0)] * n
        upper_pi = [F(0)] * n
        for v, (kind, j) in zip(cert["weights"], self.kinds):
            if kind == "lo":
                lower_pi[j] = v
            if kind == "hi":
                upper_pi[j] = v
        mi = cert["mi"]
        di = cert["di"]
        h = cert["h"]
        mh = []
        for i in range(n):
            value = h[i]
            for j in range(i):
                value = iv.add(value, iv.mul(mi[i][j], h[j]))
            mh.append(value)
        pl = [iv.enc(v) for v in lower_pi]
        pu = [iv.enc(v) for v in upper_pi]
        qpoly = [(key, iv.enc(v)) for key, v in s.objective.terms.items()]
        rowpoly = [[(key, iv.enc(v)) for key, v in p.terms.items()] for p, _, _ in s.rows]
        g = C("/", min(self.d), F(4))
        x = [0] * n
        # Global graph error plus displacement covers both direct objectives and
        # the epigraph. The carrier's own arithmetic is a final subtraction.
        for k in range(64):
            T = C("+", phi, C("*", g, F(2**k)))
            final_T = T
            if s.carrier is not None:
                beta = C("*", F(s.objective.operations + 2, 2**53), s.objective.carrier_absolute)
                Z = max(
                    abs(T),
                    max(F(0), self.tol + self.objective_error - self.unconstrained) / (1 - beta),
                )
                error = C("+", self.tol, C("+", self.objective_error, C("*", beta, Z)))
            else:
                error = self.objective_error
            square = C("*", max(F(0), C("-", C("+", T, error), self.unconstrained)), self.Etau)
            outward = iv.enc(square)[1]
            w.fp(4)
            root = w.rational(math.nextafter(math.sqrt(max(0.0, outward)), math.inf))
            delta = min(
                C("+", self.displacement, error),
                C("+", error, C("+", C("*", F(2), root), self.Etau)),
            )
            radius = iv.enc(C("-", C("+", T, delta), phi))
            survivors = []

            def walk(i, cost):
                nonlocal final_T, radius
                if i == n:
                    bound = (0.0, 0.0)
                    for key, coef in qpoly:
                        value = coef
                        for j in key:
                            value = iv.mul(value, (float(x[j]), float(x[j])))
                        bound = iv.add(bound, value)
                    if bound[0] > iv.enc(C("+", final_T, delta))[1]:
                        return
                    for r, (_, lo, up) in enumerate(s.rows):
                        activity_iv = (0.0, 0.0)
                        for key, coef in rowpoly[r]:
                            term = coef
                            for j in key:
                                term = iv.mul(term, (float(x[j]),) * 2)
                            activity_iv = iv.add(activity_iv, term)
                        if lo is not None and activity_iv[1] < iv.enc(lo - self.eta[r])[0]:
                            return
                        if up is not None and activity_iv[0] > iv.enc(up + self.eta[r])[1]:
                            return
                    value = s.objective.value(x, w)
                    w.charge(value, C("+", final_T, delta))
                    if value > final_T + delta:
                        return
                    exact = True
                    for j in range(n):
                        for bound, lower_bound in ((s.lower[j], True), (s.upper[j], False)):
                            if bound is not None:
                                w.charge(F(x[j]), bound)
                                exact &= x[j] >= bound if lower_bound else x[j] <= bound
                    for r, (p, lo, up) in enumerate(s.rows):
                        activity = p.value(x, w)
                        if lo is not None:
                            w.charge(activity, lo)
                            if activity < lo - self.eta[r]:
                                return
                            exact &= activity >= lo
                        if up is not None:
                            w.charge(activity, up)
                            if activity > up + self.eta[r]:
                                return
                            exact &= activity <= up
                    if not exact:
                        self.result.counters["ambiguous"] += 1
                    # Include list capacity, tuple/integers and worst-case
                    # rational limbs in a conservative retained-leaf allowance.
                    if (len(survivors) + 1) * (2304 + 40 * n) > 32 * 1024 * 1024:
                        raise Refuse("proof leaf storage")
                    survivors.append((value, x.copy(), exact))
                    if exact and value < final_T:
                        # The outward enclosure of the value can lie above the
                        # cutoff. Never raise it: prefixes pruned under the
                        # current cutoff stay pruned.
                        upper = F(iv.enc(value)[1])
                        w.charge(upper, final_T)
                        final_T = min(final_T, upper)
                        radius = iv.enc(C("-", C("+", final_T, delta), phi))
                    return
                center = mh[i]
                for j in range(i):
                    center = iv.sub(center, iv.mul(mi[i][j], (float(x[j]), float(x[j]))))
                linear = iv.sub(pl[i], pu[i])
                vertex = iv.sub(center, iv.div(linear, iv.mul((2.0, 2.0), di[i])))
                w.fp(4)
                middle = sum(vertex) / 2
                left = min(self.hi[i], math.floor(middle))
                right = max(self.lo[i], left + 1)
                live_l = left >= self.lo[i]
                live_r = right <= self.hi[i]
                while live_l or live_r:
                    if w.values >= 50000:
                        raise Refuse("root values")
                    w.fp(5)
                    take_left = live_l and (not live_r or middle - left <= right - middle)
                    v = left if take_left else right
                    if take_left:
                        left -= 1
                        live_l = left >= self.lo[i]
                    else:
                        right += 1
                        live_r = right <= self.hi[i]
                    w.values += 1
                    vf = (float(v), float(v))
                    term = iv.add(
                        iv.mul(di[i], iv.square(iv.sub(vf, center))),
                        iv.add(
                            iv.mul(pl[i], (float(v - self.lo[i]),) * 2),
                            iv.mul(pu[i], (float(self.hi[i] - v),) * 2),
                        ),
                    )
                    new = iv.add(cost, term)
                    if new[0] > radius[1]:
                        if take_left and v < vertex[0]:
                            live_l = False
                        if not take_left and v > vertex[1]:
                            live_r = False
                        continue
                    if new[1] > radius[0]:
                        raise Refuse("uncertain prefix")
                    x[i] = v
                    walk(i + 1, new)

            walk(0, (0.0, 0.0))
            self.result.counters["completed"] += 1
            self.result.cutoff, self.result.round_cutoff = final_T, T
            relevant = [(v, x, ex) for v, x, ex in survivors if v < final_T + delta]
            V = min((v for v, _, _ in relevant), default=None)
            self.result.lower = min(final_T, V - delta) if V is not None else final_T
            self.result.exact_lower = min(final_T, V) if V is not None else final_T
            if relevant:
                winners = [(v, x) for v, x, ex in relevant if ex and v == V]
                self.result.counters["ties"] = int(len({tuple(x) for _, x, _ in relevant}) > 1)
                if winners:
                    self.result.value, self.result.winner = winners[0]
                break
        self.result.counters.update(values=w.values, exact=w.exact, floating=w.floating)

    def run(self, *, initial=False):
        try:
            self.setup()
            self.rounds(initial=initial)
        except (Refuse, OverflowError, ValueError, ZeroDivisionError) as exc:
            self.result.reason = str(exc)
        self.result.counters.update(
            values=self.w.values, exact=self.w.exact, floating=self.w.floating
        )
        return self.result


def _known_prices(model, variables, verify_point):
    """Prices of the model's earlier solved point, to compare with m - epsilon.

    Both the returned price and, when the point is present, its verified price
    on the current model are kept. A point that cannot be verified is an
    incumbent no covered route checked, so the step refuses. No attempt is made
    to tell a stale result from a current one: a stale price can only cause an
    unneeded refusal.
    """
    import numpy as np

    old = getattr(model, "_last_solve_result", None)
    if old is None:
        return []
    prices = []
    returned = getattr(old, "objective", None)
    if returned is not None and math.isfinite(float(returned)):
        prices.append(F(float(returned)))
    x = getattr(old, "x", None)
    if x is None:
        return prices
    try:
        flat = np.asarray([float(np.asarray(x[v.name])) for v in variables])
        checked = verify_point(model, flat, with_objective=True)
    except (KeyError, TypeError, ValueError):
        checked = None
    if (
        checked is None
        or not checked.ok
        or checked.objective is None
        or not math.isfinite(checked.objective)
    ):
        raise Refuse("unchecked known point")
    prices.append(F(float(checked.objective)))
    return prices


def _rounded(q, direction):
    """The binary64 nearest ``q`` on the side of ``direction``, or refuse."""
    value = float(q)
    while (F(value) < q) if direction > 0 else (F(value) > q):
        value = math.nextafter(value, direction)
    if not math.isfinite(value):
        raise Refuse("nonfinite bound conversion")
    return value


def step(model, time_limit, gap_tolerance, abs_gap_tolerance, allowed=True):
    """Returns before the ordinary solve. No solve wrapper or retained frame."""
    # Explicit solver configuration selects the ordinary route. This optional
    # entry step applies only to the default configuration.
    neutral = {
        "DISCOPT_DUAL_GAP_BUDGETS",
        "DISCOPT_FEATURE_MARKERS",
        "DISCOPT_MILP_CONCURRENT_CROSS",
        "DISCOPT_DETERMINISTIC",
        "DISCOPT_EAGER_IMPORTS",
        "DISCOPT_EVALUATOR_CACHE",
    }
    if any(key.startswith("DISCOPT_") and key not in neutral for key in os.environ):
        return None
    from discopt.solvers._publication import recentred

    # A recentred twin's exact optimum is not the original model's.
    if not allowed or time_limit <= 0 or recentred(model):
        return None
    started = time.perf_counter()
    result = Certificate()
    w = None
    try:
        from discopt.solver import _resolve_abs_gap_tolerance

        abs_gap_tolerance = _resolve_abs_gap_tolerance(abs_gap_tolerance)
        w = Work(deadline=started + time_limit)
        engine = prepare(model, w)
        source = engine.s
        result = engine.result
        try:
            engine.rounds()
        except (Refuse, OverflowError, ValueError, ZeroDivisionError) as exc:
            result.reason = str(exc)
        if result.winner is None or result.value != result.exact_lower:
            return None
        import numpy as np

        from discopt.modeling.core import SolveResult
        from discopt.validation.feasibility import verify_point

        # Exact-optimum exception: the exact witness must be stored exactly,
        # pass the native check with its objective, and be priced within
        # epsilon = min(absolute gap tolerance, 1e-9) of the proved optimum m.
        m = result.exact_lower
        epsilon = min(F(abs_gap_tolerance), F(1, 10**9))
        flat = [float(x) for x in result.winner]
        if any(F(x) != F(q) for x, q in zip(flat, result.winner)):
            raise Refuse("witness representation")
        if source.carrier is not None:
            # The smallest binary64 at least m satisfies the epigraph row exactly.
            flat.insert(source.carrier, _rounded(m, math.inf))
        checked = verify_point(model, np.asarray(flat), with_objective=True)
        if not checked.ok or checked.objective is None:
            raise Refuse("native check of the exact witness")
        upper = float(checked.objective)
        if not math.isfinite(upper) or abs(F(upper) - m) > epsilon:
            raise Refuse("native objective precision")
        # A known point of this model below m - epsilon contradicts the
        # exception. The earlier result's point is repriced on the current model.
        known = _known_prices(model, source.variables, verify_point)
        if any(price < m - epsilon for price in known):
            import logging

            logging.getLogger(__name__).warning(
                "dual-gap-budgets refused: a known point at %r lies below the exact optimum %r",
                float(min(known)),
                float(m),
            )
            raise Refuse("known point below the certificate")
        # The largest binary64 at most m; a native price below it lowers the
        # published bound to that price, which the certificate also proves.
        lower = min(_rounded(m, -math.inf), upper)
        if F(upper) - F(lower) > epsilon:
            raise Refuse("objective-comparison precision")
        absolute = upper - lower
        relative = absolute / max(abs(upper), abs(lower), 1e-10)
        if relative > gap_tolerance and absolute > abs_gap_tolerance:
            return None
        if time.perf_counter() - started >= time_limit:
            return None
        elapsed = time.perf_counter() - started
        answer = SolveResult(
            status="optimal",
            objective=upper,
            bound=lower,
            gap=relative,
            x={v.name: np.asarray(flat[i]) for i, v in enumerate(source.variables)},
            wall_time=elapsed,
            python_time=elapsed,
            node_count=0,
            bound_valid=True,
            gap_certified=True,
            bound_source="exact_model",
            algorithm_route="dual-gap-budgets",
            solver_stats={
                "dual_gap_budgets": result.counters,
                "dual_gap_bound_contract": "exact stored model; terminal result",
            },
            _model=model,
        )
        from discopt.solver import _withhold_unresolved_objective_certificate

        _withhold_unresolved_objective_certificate(
            answer, model, float(gap_tolerance), abs_gap_tolerance
        )
        if not answer.gap_certified:
            return None
        result.counters.update(published=1, incumbents=1)
        from discopt._evaluator_cache import solution_state_fingerprint

        answer._problem_fingerprint = solution_state_fingerprint(model)
        model._last_solve_result = answer
        return answer
    except Exception as exc:
        # Optional certification must never abort the ordinary solver.
        result.reason = f"{type(exc).__name__}: {exc}"
        return None
    finally:
        elapsed = time.perf_counter() - started
        if w is not None:
            result.counters.update(
                exact=w.exact,
                floating=w.floating,
                preview_values=getattr(w, "preview_values", 0),
                preview_work=getattr(w, "preview_work", 0),
            )
        if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
            print(
                f"[feature] name=dual-gap-budgets applicable={result.counters['applicable']} "
                f"acted={result.counters['published']} seconds={elapsed:.9f}"
            )
            print(
                "[dual-gap-budgets] "
                + " ".join(f"{k}={v}" for k, v in result.counters.items())
                + " reason="
                + result.reason
            )
