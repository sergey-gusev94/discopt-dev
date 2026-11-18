"""Independent lower certificates for cycle covers through ellipsoids.

The producer reads scalar source programs without modifying them. Native Rust
proposes directions and certifies their supports with outward intervals. This
bound-only producer never changes the ordinary solve's arguments. Source validation
and the public result bound stay independent of the ordinary tree's proof.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from contextvars import ContextVar
import copy
import ctypes
import inspect
import math
import os
import platform
import sys
import struct
import time

from discopt._solve_features import neighborhood_tours_enabled


class Refusal(Exception):
    """Unsupported model, native acceptance path, arithmetic or work budget."""


_PLANS = ContextVar("neighborhood_tours_plans", default=None)
_U = F(64, 2**53)
_TINY = F(1, 2**1000)
_ROW = F(1e-4) * (1 + _U)
_INTEGER = F(1e-5) * (1 + _U)


def rational(x):
    try:
        q = x if isinstance(x, F) else F(float(x))
    except (ValueError, OverflowError, TypeError) as exc:
        raise Refusal("nonfinite scalar") from exc
    if max(q.numerator.bit_length(), q.denominator.bit_length()) > 4096:
        raise Refusal("rational budget")
    return q


def enclosure(q):
    q = rational(q)
    try:
        v = float(q)
    except (OverflowError, ValueError) as exc:
        raise Refusal("nonfinite rational conversion") from exc
    if not math.isfinite(v):
        raise Refusal("nonfinite rational conversion")
    lo = hi = v
    while F(lo) > q:
        lo = math.nextafter(lo, -math.inf)
        if not math.isfinite(lo):
            raise Refusal("nonfinite outward endpoint")
    while F(hi) < q:
        hi = math.nextafter(hi, math.inf)
        if not math.isfinite(hi):
            raise Refusal("nonfinite outward endpoint")
    return lo, hi


def error_up(q):
    return F(enclosure(q)[1])


def rootup(q):
    q = rational(q)
    if q < 0:
        raise Refusal("square-root domain")
    scale = 2**48
    x = math.isqrt((q.numerator << 96) // q.denominator)
    if F(x * x, scale * scale) < q:
        x += 1
    return F(x, scale)


def platform_contract():
    if (
        platform.machine() != "x86_64"
        or sys.float_info.radix != 2
        or sys.float_info.mant_dig != 53
    ):
        raise Refusal("floating platform")
    libc = ctypes.CDLL(None)
    try:
        libc.gnu_get_libc_version.restype = ctypes.c_char_p
        version = tuple(map(int, libc.gnu_get_libc_version().decode().split(".")))
        if version < (2, 34) or version > (2, 39) or libc.fegetround() != 0:
            raise Refusal("native arithmetic contract")
    except AttributeError as exc:
        raise Refusal("native arithmetic contract") from exc
    if struct.pack("=d", sys.float_info.min * 0.5) != struct.pack(
        "=Q", 0x0008000000000000
    ) or struct.pack(
        "=d", struct.unpack("=d", struct.pack("=Q", 1))[0] * 2.0
    ) != struct.pack(
        "=Q", 2
    ):
        raise Refusal("gradual underflow")
    # glibc dbl-64/e_pow.c (2.34--2.39) bounds worst-case error by 0.54 ulp.
    # _U=64u plus an absolute floor covers powers 2 and 1/2, including tiny values.
    # https://github.com/bminor/glibc/blob/glibc-2.34/sysdeps/ieee754/dbl-64/e_pow.c


@dataclass
class Proof:
    lower: float
    seconds: float
    source: object
    variable_names: tuple
    absolute_gap: float | None
    nodes: int
    leaves: int
    evaluations: int
    complete: bool
    wall_stop: bool = False
    refused: str | None = None


class Capture:
    def __init__(self, model):
        from discopt.modeling.core import (
            Variable,
            Constant,
            BinaryOp,
            UnaryOp,
            FunctionCall,
            Constraint,
            ObjectiveSense,
            VarType,
        )

        self.Variable, self.Constant, self.BinaryOp = Variable, Constant, BinaryOp
        self.UnaryOp, self.FunctionCall = UnaryOp, FunctionCall
        self.model = model
        self.visits = self.operations = 0
        if (
            model._objective is None
            or model._objective.sense != ObjectiveSense.MINIMIZE
            or len(model._variables) > 4096
            or len(model._constraints) > 4096
            or model._builder_linear_blocks
        ):
            raise Refusal("model storage/objective")
        self.variables = tuple(model._variables)
        self.ids = {id(v): i for i, v in enumerate(self.variables)}
        self.binary = set()
        self.boxes = []
        for i, v in enumerate(self.variables):
            if (
                type(v) is not Variable
                or v.shape != ()
                or v.lb.size != 1
                or v.ub.size != 1
            ):
                raise Refusal("non-scalar variable")
            lo, hi = rational(v.lb.item()), rational(v.ub.item())
            if max(abs(lo), abs(hi)) >= F(10**19):
                raise Refusal("unbounded/sentinel box")
            beta_lo = (F(1e-6) + F(1e-4) * abs(lo)) * (1 + _U) + _U * (1 + abs(lo))
            beta_hi = (F(1e-6) + F(1e-4) * abs(hi)) * (1 + _U) + _U * (1 + abs(hi))
            self.boxes.append((lo - beta_lo, hi + beta_hi))
            if v.var_type in (VarType.BINARY, VarType.INTEGER) and lo == 0 and hi == 1:
                self.binary.add(i)
            elif v.var_type != VarType.CONTINUOUS:
                raise Refusal("unsupported integer variable")
        self.terms = []
        self.offset = F(0)
        self.objective(model._objective.expression)
        if not self.terms:
            raise Refusal("no binary-distance objective")
        self.regions = []
        self.owner = {}
        linear = []
        for row in model._constraints:
            if (
                type(row) is not Constraint
                or row.rhs != 0
                or row.sense not in ("<=", ">=", "==")
            ):
                raise Refusal("constraint program")
            poly = self.poly(row.body)
            quadratic = any(len(key) == 2 for key in poly)
            if not quadratic:
                linear.append(
                    (
                        poly,
                        row.sense,
                        self.eval(row.body)[1],
                        self.row_band(row.body, poly),
                    )
                )
                continue
            if row.sense != "<=":
                raise Refusal("region side")
            alpha, beta, constant = {}, {}, poly.get((), F(0))
            for key, value in poly.items():
                if len(key) == 1:
                    beta[key[0]] = value
                elif len(key) == 2:
                    if key[0] != key[1] or value <= 0:
                        raise Refusal("non-diagonal region")
                    alpha[key[0]] = value
            if not alpha or len(alpha) > 16 or not set(beta) <= set(alpha):
                raise Refusal("region dimension")
            block = tuple(sorted(alpha))
            if any(i in self.owner or i in self.binary for i in block):
                raise Refusal("region ownership")
            centers = [-beta.get(i, F(0)) / (2 * alpha[i]) for i in block]
            rho = -constant + sum(
                beta.get(i, F(0)) ** 2 / (4 * alpha[i]) for i in block
            )
            if rho <= 0 or any(
                not rational(self.variables[i].lb.item())
                <= c
                <= rational(self.variables[i].ub.item())
                for i, c in zip(block, centers)
            ):
                raise Refusal("region witness")
            # verify_point uses the min of a scale band and a distance cap;
            # every bound here is over its larger (relative) variable box.
            band = self.row_band(row.body, poly) + self.eval(row.body)[1]
            self.regions.append(
                {
                    "block": block,
                    "center": centers,
                    "r2": [(rho + band) / alpha[i] for i in block],
                }
            )
            for k, i in enumerate(block):
                self.owner[i] = (len(self.regions) - 1, k)
        n = len(self.regions)
        if not 3 <= n <= 32 or any(
            len(r["block"]) != len(self.regions[0]["block"]) for r in self.regions
        ):
            raise Refusal("region count/dimension budget")
        self.edges, self.binaries, seen = [], [], set()
        parent = list(range(len(self.variables)))

        def find(i):
            while parent[i] != i:
                i = parent[i]
            return i

        for y, expression in self.terms:
            q = self.poly(expression)
            vertices, squares, crosses = set(), set(), {}
            for key, value in q.items():
                if len(key) != 2 or any(i not in self.owner for i in key):
                    raise Refusal("distance ownership")
                vertices.update(self.owner[i][0] for i in key)
                i, j = key
                if i == j:
                    if value != 1:
                        raise Refusal("distance diagonal")
                    squares.add(i)
                else:
                    if value != -2 or self.owner[i][0] == self.owner[j][0]:
                        raise Refusal("distance cross term")
                    crosses[i] = crosses.get(i, 0) + 1
                    crosses[j] = crosses.get(j, 0) + 1
                    parent[find(j)] = find(i)
            if len(vertices) != 2:
                raise Refusal("self-loop or non-pair norm")
            edge = tuple(sorted(vertices))
            d = len(self.regions[edge[0]]["block"])
            if (
                len(q) != 3 * d
                or len(squares) != 2 * d
                or any(crosses.get(i) != 1 for i in squares)
            ):
                raise Refusal("incomplete coordinate matching")
            if edge in seen or y in self.binaries:
                raise Refusal("parallel edge binaries")
            seen.add(edge)
            self.edges.append(edge)
            self.binaries.append(y)
        if set(self.owner) | set(self.binaries) != set(range(len(self.variables))):
            raise Refusal("unaccounted variables")
        slots = {}
        for r in self.regions:
            roots = [find(i) for i in r["block"]]
            if len(set(roots)) != len(roots):
                raise Refusal("inconsistent distance coordinates")
            known = sum(i in slots for i in roots)
            if known not in (0, len(roots)):
                raise Refusal("incomplete distance alignment")
            if not known:
                slots.update((v, k) for k, v in enumerate(roots))
            order = sorted(range(len(roots)), key=lambda k: slots[roots[k]])
            r["center"] = [r["center"][k] for k in order]
            r["r2"] = [r["r2"][k] for k in order]
        self.rows, self.lhs, self.rhs = [], [], []
        degrees = set()
        for poly, sense, row_error, band in linear:
            side = -poly.get((), F(0))
            coefficients = {key[0]: value for key, value in poly.items() if key}
            if (
                not set(coefficients) <= set(self.binaries)
                or side.denominator != 1
                or any(v.denominator != 1 for v in coefficients.values())
            ):
                raise Refusal("integer binary row")
            weight = sum(abs(v) for v in coefficients.values())
            # Covers targeted 1e-4, verify_point's scale band, its distance cap
            # and native row-evaluation rounding; no cap tightening is assumed.
            if (
                band
                + max(row_error, self.eval_from_poly_error(poly))
                + weight * _INTEGER
                >= 1
            ):
                raise Refusal("integer-row margin")
            matched = False
            if (
                sense == "=="
                and side == 2
                and all(v == 1 for v in coefficients.values())
            ):
                for i in range(n):
                    incident = {
                        self.binaries[e]
                        for e, edge in enumerate(self.edges)
                        if i in edge
                    }
                    if set(coefficients) == incident:
                        if i in degrees:
                            raise Refusal("duplicate degree row")
                        degrees.add(i)
                        matched = True
                        break
            if not matched:
                values = [int(coefficients.get(y, 0)) for y in self.binaries]
                if sum(abs(v) for v in values) >= 2**61 or abs(side) >= 2**61:
                    raise Refusal("integer row magnitude")
                self.rows.append(values)
                self.lhs.append(int(side) if sense in (">=", "==") else None)
                self.rhs.append(int(side) if sense in ("<=", "==") else None)
        if len(degrees) != n:
            raise Refusal("incomplete degree system")
        self.sum_G = F(0)
        for i, j in self.edges:
            a, b = self.regions[i], self.regions[j]
            diff = [
                abs(x - y) + rootup(ra) + rootup(rb)
                for x, y, ra, rb in zip(a["center"], b["center"], a["r2"], b["r2"])
            ]
            self.sum_G += rootup(sum(x * x for x in diff))
        self.objective_error = self.eval(model._objective.expression)[1]
        self.allowance = _INTEGER * self.sum_G + self.objective_error

    def formal(self, e, depth=0):
        """Absolute value/AD magnitudes and propagated primitive errors.

        Keep the uncancelled magnitudes: exact polynomial cancellation does
        not cancel native derivative error. Propagate the absolute underflow
        floor through every product, including later large multipliers.
        """
        self.visit(depth)
        if type(e) is self.Variable:
            i = self.ids[id(e)]
            return max(map(abs, self.boxes[i])), {i: F(1)}, F(0), {}, 1
        if type(e) is self.Constant:
            return abs(self.scalar(e)), {}, F(0), {}, 1
        if type(e) is self.UnaryOp and e.op == "neg":
            a, ga, ea, ega, n = self.formal(e.operand, depth + 1)
            return a, ga, ea, ega, n + 1
        if type(e) is not self.BinaryOp:
            raise Refusal("Jacobian program")
        a, ga, ea, ega, na = self.formal(e.left, depth + 1)
        if e.op == "**" and self.scalar(e.right) == 2:
            b, gb, eb, egb, nb = a, ga, ea, ega, na
        else:
            b, gb, eb, egb, nb = self.formal(e.right, depth + 1)
        keys = ga.keys() | gb.keys()
        if e.op in ("+", "-"):
            g = {i: rational(ga.get(i, 0) + gb.get(i, 0)) for i in keys}
            eg = {
                i: error_up(
                    ega.get(i, 0)
                    + egb.get(i, 0)
                    + _U * (g[i] + ega.get(i, 0) + egb.get(i, 0))
                    + _TINY
                )
                for i in keys
            }
            error = error_up(ea + eb + _U * (a + b + ea + eb) + _TINY)
            return rational(a + b), g, error, eg, na + nb + 1
        if e.op == "*" or (e.op == "**" and self.scalar(e.right) == 2):
            g, eg = {}, {}
            for i in keys:
                va, vb, da, db = (
                    ga.get(i, 0),
                    gb.get(i, 0),
                    ega.get(i, 0),
                    egb.get(i, 0),
                )
                e1 = a * db + vb * ea + ea * db + _U * (a + ea) * (vb + db) + _TINY
                e2 = b * da + va * eb + eb * da + _U * (b + eb) * (va + da) + _TINY
                g[i] = rational(a * vb + b * va)
                eg[i] = error_up(e1 + e2 + _U * (g[i] + e1 + e2) + _TINY)
            error = error_up(
                a * eb + b * ea + ea * eb + _U * (a + ea) * (b + eb) + _TINY
            )
            return rational(a * b), g, error, eg, na + nb + 1
        raise Refusal("Jacobian operator")

    def row_band(self, expression, poly):
        magnitude, formal_gradient, value_error, gradient_error, nodes = self.formal(
            expression
        )
        inflation = 16 * nodes * _U
        if inflation >= F(1, 4):
            raise Refusal("Jacobian arithmetic budget")
        derivatives = {}
        for key, coefficient in poly.items():
            for k, i in enumerate(key):
                derivative = derivatives.setdefault(i, {})
                rest = key[:k] + key[k + 1 :]
                derivative[rest] = derivative.get(rest, F(0)) + coefficient
        gradients = {}
        for i in derivatives.keys() | formal_gradient.keys():
            lo = hi = derivatives.get(i, {}).get((), F(0))
            for key, coefficient in derivatives.get(i, {}).items():
                if key:
                    a, b = self.boxes[key[0]]
                    lo += min(coefficient * a, coefficient * b)
                    hi += max(coefficient * a, coefficient * b)
            # Covers AD accumulation order as well as a forward evaluation;
            # every path has at most four primitive operations per reference.
            error = 16 * nodes * gradient_error.get(i, F(0))
            gradients[i] = rational(max(abs(lo), abs(hi)) + error)
        scale = (
            sum(g * max(map(abs, self.boxes[i])) for i, g in gradients.items())
            * (1 + inflation)
            + _TINY
        )
        # rhs=0 in these normalized Constraint programs. |constant| is a
        # conservative additional anchor for alternate evaluator row maps.
        anchor = max(F(1), abs(poly.get((), F(0))))
        scale_band = F(1e-6) * max(anchor, scale)
        distance_band = F(1e-4) * sum(gradients.values()) + max(
            F(1e-12), F(1e-9) * scale
        )
        return rational(
            max(_ROW, min(scale_band, distance_band)) * (1 + inflation) + _TINY
        )

    def visit(self, depth=0):
        self.visits += 1
        if self.visits > 16384 or depth > 128:
            raise Refusal("expression budget")

    def operation(self):
        self.operations += 1
        if self.operations > 65536:
            raise Refusal("polynomial budget")

    def scalar(self, e):
        if type(e) is not self.Constant or e.value.shape != ():
            raise Refusal("non-scalar constant")
        return rational(e.value.item())

    def poly(self, e, depth=0):
        self.visit(depth)
        if type(e) is self.Variable:
            if id(e) not in self.ids:
                raise Refusal("foreign variable")
            return {(self.ids[id(e)],): F(1)}
        if type(e) is self.Constant:
            value = self.scalar(e)
            return {(): value} if value else {}
        if type(e) is self.UnaryOp and e.op == "neg":
            out = self.poly(e.operand, depth + 1)
            for k in out:
                self.operation()
                out[k] = -out[k]
            return out
        if type(e) is not self.BinaryOp:
            raise Refusal("not a polynomial")
        if e.op in ("+", "-"):
            out = self.poly(e.left, depth + 1)
            for k, v in self.poly(e.right, depth + 1).items():
                self.operation()
                out[k] = rational(out.get(k, F(0)) + (v if e.op == "+" else -v))
            return {k: v for k, v in out.items() if v}
        if e.op == "**" and self.scalar(e.right) == 2:
            a = b = self.poly(e.left, depth + 1)
        elif e.op == "*":
            a, b = self.poly(e.left, depth + 1), self.poly(e.right, depth + 1)
        else:
            raise Refusal("polynomial operator")
        out = {}
        for ka, va in a.items():
            for kb, vb in b.items():
                self.operation()
                key = tuple(sorted(ka + kb))
                if len(key) > 2:
                    raise Refusal("polynomial degree")
                out[key] = rational(out.get(key, F(0)) + va * vb)
        return {k: v for k, v in out.items() if v}

    def objective(self, e, scale=F(1), depth=0):
        self.visit(depth)
        if type(e) is self.BinaryOp and e.op in ("+", "-"):
            self.objective(e.left, scale, depth + 1)
            self.objective(e.right, scale if e.op == "+" else -scale, depth + 1)
        elif type(e) is self.Constant:
            self.offset += scale * self.scalar(e)
        elif type(e) is self.BinaryOp and e.op == "*" and scale == 1:
            a, b = e.left, e.right
            if type(b) is self.Variable:
                a, b = b, a
            if type(a) is not self.Variable or self.ids.get(id(a)) not in self.binary:
                raise Refusal("binary-distance objective")
            if (
                type(b) is self.FunctionCall
                and b.func_name == "sqrt"
                and len(b.args) == 1
            ):
                self.terms.append((self.ids[id(a)], b.args[0]))
            elif (
                type(b) is self.BinaryOp
                and b.op == "**"
                and self.scalar(b.right) == F(1, 2)
            ):
                self.terms.append((self.ids[id(a)], b.left))
            else:
                raise Refusal("norm objective")
        else:
            raise Refusal("objective program")

    def eval(self, e, depth=0):
        self.visit(depth)
        if type(e) is self.Variable:
            if id(e) not in self.ids:
                raise Refusal("foreign variable")
            return self.boxes[self.ids[id(e)]], F(0)
        if type(e) is self.Constant:
            c = self.scalar(e)
            return (c, c), F(0)
        if type(e) is self.UnaryOp and e.op == "neg":
            (lo, hi), er = self.eval(e.operand, depth + 1)
            return (-hi, -lo), er
        root = (
            type(e) is self.FunctionCall and e.func_name == "sqrt" and len(e.args) == 1
        )
        power = type(e) is self.BinaryOp and e.op == "**"
        if root or (power and self.scalar(e.right) == F(1, 2)):
            (lo, hi), er = self.eval(e.args[0] if root else e.left, depth + 1)
            if hi < 0:
                raise Refusal("norm range")
            value = rootup(max(F(0), hi))
            error = rootup(er) + _U * (value + rootup(er)) + _TINY
            return (F(0), value), error_up(error)
        if type(e) is not self.BinaryOp:
            raise Refusal("native evaluation expression")
        a, ea = self.eval(e.left, depth + 1)
        if power and self.scalar(e.right) == 2:
            b, eb = a, ea
        else:
            b, eb = self.eval(e.right, depth + 1)
        ma, mb = max(map(abs, a)), max(map(abs, b))
        if e.op in ("+", "-"):
            interval = (
                (a[0] + b[0], a[1] + b[1])
                if e.op == "+"
                else (a[0] - b[1], a[1] - b[0])
            )
            er = ea + eb + _U * (ma + mb + ea + eb) + _TINY
        elif e.op == "*" or (power and self.scalar(e.right) == 2):
            values = [x * y for x in a for y in b]
            interval = min(values), max(values)
            er = ma * eb + mb * ea + ea * eb + _U * (ma + ea) * (mb + eb) + _TINY
        else:
            raise Refusal("native evaluation operator")
        return interval, error_up(er)

    def eval_from_poly_error(self, poly):
        # Linear row arithmetic has no cancelling nonlinear subprogram after its
        # source program was captured. The caller also retains the actual body
        # error, below, before using this integer margin.
        scale = sum(
            abs(v) * max(map(abs, self.boxes[k[0]])) for k, v in poly.items() if k
        )
        return _U * (4 * len(poly) + 8) * (1 + scale)

    def bound(self, seconds):
        from discopt._rust import neighborhood_tours_bound

        centers = [enclosure(c) for r in self.regions for c in r["center"]]
        radius2 = [enclosure(q) for r in self.regions for q in r["r2"]]
        try:
            result = neighborhood_tours_bound(
                len(self.regions),
                len(self.regions[0]["block"]),
                centers,
                radius2,
                self.edges,
                self.rows,
                self.lhs,
                self.rhs,
                seconds,
            )
        except ValueError as exc:
            raise Refusal(str(exc)) from exc
        lower, nodes, leaves, evaluations, complete, wall_stop = result
        value = enclosure(F(lower) + self.offset - self.allowance)[0]
        return value, nodes, leaves, evaluations, complete, wall_stop


def _marker(applicable, acted, seconds, reason, wall_stop=False):
    # Diagnostic I/O must not turn an ordinary result into an error.
    try:
        if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
            print(
                f"[feature] name=neighborhoodtours applicable={int(applicable)} acted={int(acted)} seconds={seconds:.9f}",
                file=sys.stderr,
                flush=True,
            )
            print(
                f"[neighborhoodtours] wall_stop={int(wall_stop)} refusal={reason}",
                file=sys.stderr,
                flush=True,
            )
    except (OSError, ValueError):
        pass


def prepare(model, fn, args, kwargs):
    """Keep native budgets unchanged, including on a later validation refusal.

    This first version retains a bound after the ordinary solve; it does not
    feed a cutoff into that solve. Its separately counted preprocessing is
    limited by deterministic node/evaluation budgets. Wall time is a safety cap
    of thirty seconds or half the requested native limit after gate/preflight.
    Reserving native time here would make a later keep-incumbent fallback
    impossible to refund without replaying the solve.
    """
    if not neighborhood_tours_enabled():
        return args, kwargs
    start = time.perf_counter()
    applicable = False
    try:
        # Native option validation owns unsupported or malformed call arguments.
        try:
            options = inspect.signature(fn).bind(model, *args, **kwargs)
        except TypeError as exc:
            raise Refusal("ordinary argument validation") from exc
        options.apply_defaults()
        opts = dict(options.arguments)
        opts.update(opts.get("kwargs") or {})
        if any(
            opts.get(key)
            for key in (
                "lazy_constraints",
                "incumbent_callback",
                "node_callback",
                "cut_callback",
                "stream",
                "llm",
                "debug",
            )
        ):
            raise Refusal("callbacks or streamed solve")
        if opts.get("verify_incumbent") is False or opts.get("solver") not in (
            None,
            "auto",
        ):
            raise Refusal("unsupported acceptance route")
        try:
            limit = float(opts.get("time_limit", 3600.0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise Refusal("ordinary argument validation") from exc
        if not math.isfinite(limit) or limit <= 0:
            raise Refusal("time budget")
        platform_contract()
        capture = Capture(model)
        # Build source verification privately before admitting the action. A
        # keep-the-incumbent fallback cannot establish this contract.
        source = copy.deepcopy(model)
        from discopt.solver import _make_evaluator, _infer_constraint_bounds

        try:
            evaluator = _make_evaluator(source)
            _infer_constraint_bounds(source, evaluator)
        except (ValueError, TypeError, NotImplementedError, RuntimeError) as exc:
            raise Refusal("source recheck cannot be built") from exc
        if type(evaluator).__name__ != "TapeNLPEvaluator":
            raise Refusal("unsupported source evaluator")
        applicable = True
        allowance = min(30.0, max(0.0, limit - (time.perf_counter() - start)) * 0.5)
        if allowance <= 0:
            raise Refusal("preprocessing budget")
        lower, nodes, leaves, evaluations, complete, wall_stop = capture.bound(
            allowance
        )
        elapsed = time.perf_counter() - start
        proof = Proof(
            lower,
            elapsed,
            source,
            tuple(v.name for v in capture.variables),
            opts.get("abs_gap_tolerance"),
            nodes,
            leaves,
            evaluations,
            complete,
            wall_stop=wall_stop,
        )
        plans = dict(_PLANS.get() or {})
        plans[id(model)] = proof
        _PLANS.set(plans)
        return args, kwargs
    except Exception as exc:
        _marker(
            applicable,
            False,
            time.perf_counter() - start,
            str(exc),
            "wall safety cap" in str(exc),
        )
        return args, kwargs


def abort(model):
    """Clear an admitted plan on exception; no model or input object is touched."""
    plans = _PLANS.get()
    if plans and id(model) in plans:
        plans = dict(plans)
        del plans[id(model)]
        _PLANS.set(plans or None)


def refuse_incumbent_fallback():
    """Keep native fallback behavior, while withholding this feature's bound."""
    for proof in (_PLANS.get() or {}).values():
        proof.refused = "keep-the-incumbent fallback"


def finish(model, result):
    """Merge an independent bound after ownership restores the source model."""
    plans = _PLANS.get() or {}
    proof = plans.get(id(model))
    if proof is None:
        return
    abort(model)
    acted = False
    reason = proof.refused or "none"
    try:
        if proof.refused:
            raise Refusal(proof.refused)
        platform_contract()
        if result.status in (
            "infeasible",
            "unbounded",
            "error",
            "local_optimal",
            "local_infeasible",
            "local_limit",
        ):
            raise Refusal("unsupported native result")
        if result.x:
            import numpy as np
            from discopt.validation.feasibility import verify_point

            point = np.array(
                [
                    np.asarray(result.x[name], dtype=float).item()
                    for name in proof.variable_names
                ]
            )
            checked = verify_point(proof.source, point, with_objective=True)
            if not checked.ok:
                raise Refusal("reported incumbent fails source recheck")
            if result.objective is not None and proof.lower > float(result.objective):
                raise Refusal("incumbent below certificate")
        stats = {
            **(result.solver_stats or {}),
            "neighborhoodtours/lower": proof.lower,
            "neighborhoodtours/nodes": proof.nodes,
            "neighborhoodtours/leaves": proof.leaves,
            "neighborhoodtours/evaluations": proof.evaluations,
            "neighborhoodtours/complete": proof.complete,
            "neighborhoodtours/wall_stop": proof.wall_stop,
        }
        wall_time = result.wall_time + proof.seconds
        pending = copy.copy(result)
        if result.bound is None or not result.bound_valid or proof.lower > result.bound:
            from discopt.solvers._gap import reported_gap, GAP_ABS_TOL

            gap = reported_gap(
                result.objective,
                proof.lower,
                abs_tol=(
                    GAP_ABS_TOL if proof.absolute_gap is None else proof.absolute_gap
                ),
            )
            from discopt.solvers._publication import record_feature_bound

            pending._set_bound(proof.lower, valid=True, source="neighborhood_tours")
            record_feature_bound("neighborhood-tours", proof.lower, model)
            pending.gap = gap
            acted = True
        pending.solver_stats = stats
        pending.wall_time = wall_time
        result.__dict__.update(pending.__dict__)
    except Exception as exc:
        reason = str(exc)
    _marker(True, acted, proof.seconds, reason, proof.wall_stop)
