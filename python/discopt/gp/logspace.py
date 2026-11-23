"""Bounded additive log-space strengthening. Original rows and objective are retained.

No isolated optimization or manual bound transfer. Every added row has the identity
lift u=log(x); nonmonotone integer counts use finite interpretation/log tubes.

Transport. The augmented model keeps the source variables, bounds, rows and
objective expression, and adds columns and rows only. Two routes accept a source
point x. The search tree checks the rows at x itself, within rowtau plus
evaluation error. The verifier checks them at the copy x_hat with integer
columns rounded, within tau*max(1, |b|, max|J_j x_j|) plus evaluation error; x
itself is kept. Both points lie in the widened box and are within INT_TOL of an
integer in each integer column. Lift a tree-accepted x at u = log x, and a
verifier-accepted x at u_j = log x_hat_j (x_hat_j = x_j for continuous columns),
with the table entries of the rounded integers and decoded codes and the bit
copies. The lift satisfies every added row and bound exactly: the log rows are
derived at the checked point, the links of integer columns allow INT_TOL, the
carrier rows pay INT_TOL on integer linear terms evaluated at x, and the
objective comparison row pays the rounding of integer columns. So the added
rows exclude no accepted source point, and the augmented search's bound, in the
same objective units, covers whatever the ordinary search's bound covers. The
source-row proof also covers a factorable rewrite when the existing log rows
pay the resulting allowance. A returned point that fails
the source check leaves only a diagnostic root value.
"""

from __future__ import annotations

import itertools
import math
import sys
import time
from dataclasses import replace
from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction as Q

import numpy as np
import discopt.modeling as dm
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    IndexExpression,
    Model,
    ObjectiveSense,
    UnaryOp,
    Variable,
    VarType,
    carry_builder_objective,
)
from discopt.solvers._float_environment import glibc_version, standard_float_environment
from discopt.solvers._publication import MAX_MATRIX_CHECK_TERMS


class Refusal(Exception):
    """Unsupported structure or exhausted deterministic work allowance."""


def _direct(q, upper=False):
    q = Q(q)
    x = float(q)
    if not math.isfinite(x):
        raise Refusal()
    if Q(x) < q if upper else Q(x) > q:
        x = math.nextafter(x, math.inf if upper else -math.inf)
    return x


def _log(q, upper=False):
    """Enclose log of a rational using correctly rounded Decimal.ln.

    Both rational division and the logarithm get an outward decimal ulp before
    the final rational-to-binary64 enclosure. No libm accuracy assumption.
    """
    q = Q(q)
    if q <= 0:
        raise Refusal()
    with localcontext() as c:
        c.prec = 80
        v = Decimal(q.numerator) / Decimal(q.denominator)
        v = v.next_plus() if upper else v.next_minus()
        y = v.ln()
        y = y.next_plus() if upper else y.next_minus()
        return _direct(Q(y), upper)


def _nonlinear(k):
    return len(k) > 1 or bool(k and k[0][1] != 1)


def _convex_monomial(k):
    """Hessian aa' - diag(a) is positive semidefinite on positive inputs."""
    positive = sum(a > 0 for j, a in k)
    return positive == 0 or (positive == 1 and sum(a for j, a in k) >= 1)


def _has_variable_product(roots):
    """Cheap necessary syntax test; exact support and signs are checked later."""
    remaining = 200000

    def walk(e, depth=0):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 128:
            raise Refusal()
        if isinstance(e, Variable):
            return True, False
        if isinstance(e, IndexExpression):
            return isinstance(e.base, Variable), False
        if isinstance(e, UnaryOp) and e.op == "neg":
            return walk(e.operand, depth + 1)
        if not isinstance(e, BinaryOp):
            return False, False
        left, found = walk(e.left, depth + 1)
        if found:
            return True, True
        right, found = walk(e.right, depth + 1)
        return left or right, found or (e.op in ("*", "/") and left and right)

    return any(walk(e)[1] for e in roots)


class _Plan:
    def __init__(self, model):
        if (
            len(model._variables) > 4096 or len(model._builder_linear_blocks) > 8192
            or sum(v.size for v in model._variables) > 4096 or model.num_constraints > 8192
            or any(not isinstance(c, Constraint) for c in model._constraints)
        ):
            raise Refusal()
        objective = model._objective_expression()
        if not _has_variable_product(
            itertools.chain((objective,), (c.body for c in model._constraints))
        ):
            raise Refusal()
        self.model = model
        self.ops = 0
        self.visits = 0
        self.intermediates = []
        self.rawcurved = set()
        self.finite_required = {}
        self.scalar = []
        self.types = []
        self.low = []
        self.high = []
        self.offset = {}
        for v in model._variables:
            self.offset[id(v)] = len(self.scalar)
            for j in range(v.size):
                if len(v.shape) > 1:
                    raise Refusal()
                self.scalar.append(v if v.size == 1 and v.shape == () else v[j])
                self.types.append(v.var_type)
                lo = float(np.broadcast_to(v.lb, v.shape or ()).reshape(-1)[j])
                hi = float(np.broadcast_to(v.ub, v.shape or ()).reshape(-1)[j])
                self.low.append(lo)
                self.high.append(hi)
        self.original_low = tuple(self.low)
        self.original_high = tuple(self.high)
        self.rows = []
        self.objective = self.parse(objective)
        if model._objective.sense != ObjectiveSense.MINIMIZE:
            raise Refusal()

        def collect(constraints):
            for c in constraints:
                if not isinstance(c, Constraint) or c.rhs != 0:
                    raise Refusal()
                columns = set()
                p = self.parse(c.body, columns=columns)
                if len(columns) > MAX_MATRIX_CHECK_TERMS:
                    raise Refusal()
                if c.sense == ">=":
                    p = {k: -v for k, v in p.items()}
                elif c.sense not in ("<=", "=="):
                    raise Refusal()
                self.rows.append((p, c.sense == "=="))

        collect(model._constraints)
        # An upper nonlinear row with positive terms and multiple negative
        # monomials has neither the GP nor supported hybrid sign pattern.
        # Refuse before loading the verifier and its optional dependencies.
        if any(
            not eq and any(_nonlinear(k) for k in p)
            and any(c > 0 for c in p.values())
            and sum(c < 0 for c in p.values()) > 1
            for p, eq in self.rows
        ):
            raise Refusal()
        if not any(len(k) > 1 for p in [self.objective] + [r for r, e in self.rows] for k in p):
            raise Refusal()  # do not materialize LP/MILP builder row bodies
        # The builder API eagerly decomposes every coefficient before returning
        # its first row. Charge that entire conversion before materialization.
        # Blocks are stored as CSR by Model.add_linear_constraints.
        for matrix, variable, sense, rhs, name in model._builder_linear_blocks:
            self.tick(1 + 8 * int(matrix.nnz) + 4 * int(matrix.shape[0]))
        self.builder_rows = model._builder_linear_constraints()
        collect(self.builder_rows)
        self.logged = {
            j
            for p in [self.objective] + [r for r, e in self.rows]
            for k in p
            if _nonlinear(k)
            for j, a in k
        }
        # Keep source domains and underflow guards even when normalization
        # cancels factors or makes a formerly nonlinear term affine.
        self.logged.update(self.rawcurved)
        for poly in self.intermediates:
            for k in poly:
                self.tick(1 + len(k))
                if _nonlinear(k):
                    self.logged.update(j for j, a in k)
        if not self.logged or not any(
            len(k) > 1 for p in [self.objective] + [r for r, e in self.rows] for k in p
        ):
            raise Refusal()
        # Cover every route that accepts a source point. The original-model
        # verifier allows a row violation of ABS_TOL*max(1, |b|, max|J_j x_j|);
        # the search tree allows an absolute _SOURCE_ROW_TOL and does not round
        # integers first. Their union is within rowtau + tau*max|J_j x_j|, and
        # eps carries the evaluation error. Bounds and integrality are checked
        # alike on both routes (_SOURCE_BOX_TOL <= ABS_TOL, _TREE_INTEGRALITY_TOL
        # == INT_TOL).
        from discopt.validation.feasibility import ABS_TOL, INT_TOL, BOUND_REL_TOL
        from discopt.solver import _SOURCE_BOX_TOL, _SOURCE_ROW_TOL, _TREE_INTEGRALITY_TOL

        if _SOURCE_BOX_TOL > ABS_TOL or _TREE_INTEGRALITY_TOL > INT_TOL:
            raise Refusal()
        self.tau = Q(ABS_TOL)
        self.rowtau = max(Q(_SOURCE_ROW_TOL), self.tau)
        self.inttau = Q(INT_TOL)
        self.boundtau = Q(BOUND_REL_TOL)
        self.eps = Q(self.visits + 8 * len(self.scalar) + 8 * len(self.rows) + 1) * Q(2) ** -40
        if self.eps > Q(1, 1000):
            raise Refusal()
        for j, (a, b) in enumerate(zip(self.low, self.high)):
            self.low[j] = (
                _direct(Q(a) - (self.tau + self.boundtau * abs(Q(a))) / (1 - self.boundtau))
                if math.isfinite(a)
                else -math.inf
            )
            self.high[j] = (
                _direct(Q(b) + (self.tau + self.boundtau * abs(Q(b))) / (1 - self.boundtau), True)
                if math.isfinite(b)
                else math.inf
            )
        # Accepted-set two-term affine implications, including zero-declared floors.
        self.other_premises = set()
        for _ in range(8):
            for row, (p, eq) in enumerate(self.rows):
                if len(p) != 2 or () in p or any(_nonlinear(k) for k in p):
                    continue
                for sign in (1, -1) if eq else (1,):
                    pos = [(k, c * sign) for k, c in p.items() if c * sign > 0]
                    neg = [(k, -c * sign) for k, c in p.items() if c * sign < 0]
                    if len(pos) != 1 or len(neg) != 1:
                        continue
                    (a, ca), (b, cb) = pos[0], neg[0]
                    i = a[0][0]
                    j = b[0][0]
                    if self.low[i] > 0:
                        # ca*x_i - cb*x_j <= rowtau + (eps + tau)*(|ca*x_i| + |cb*x_j|).
                        num = (1 - self.eps - self.tau) * ca * Q(self.low[i]) - self.rowtau
                        rel = self.eps + self.tau
                        bound = _direct(num / ((1 + rel if num >= 0 else 1 - rel) * cb))
                        if bound > self.low[j]:
                            self.low[j] = bound
                            self.other_premises.add(row)
        occ = {j: 0 for j in range(len(self.scalar))}
        for p, eq in self.rows:
            for j in {j for k in p for j, a in k}:
                occ[j] += 1
        inobj = {j for k in self.objective for j, a in k}
        self.codes = []
        self.decoder_rows = set()
        for i, (p, eq) in enumerate(self.rows):
            if not eq or any(_nonlinear(k) for k in p):
                continue
            vv = {j for k in p for j, a in k}
            targets = vv & self.logged
            bits = vv - self.logged
            if len(targets) != 1 or not bits or len(bits) > 12:
                continue
            if any(self.types[b] != VarType.BINARY or occ[b] != 1 or b in inobj for b in bits):
                continue
            target = next(iter(targets))
            cj = p[((target, Q(1)),)]
            bits = sorted(bits)
            offset = -p.get((), Q(0)) / cj
            weights = [-p[((b, Q(1)),)] / cj for b in bits]
            # Source decoder residual, Jacobian scale and evaluation error.
            # S bounds |offset|+sum |w*b|; solve the |n| term in the
            # accepted-row error instead of treating the decoder as exact.
            scale = abs(offset) + (1 + self.inttau) * sum(abs(w) for w in weights)
            beta = self.eps + self.tau
            radius = (
                (self.rowtau + self.tau * abs(p.get((), Q(0)))) / abs(cj) + 2 * beta * scale
            ) / (
                1 - beta
            ) + self.inttau * sum(abs(w) for w in weights)
            values = []
            for code in itertools.product((0, 1), repeat=len(bits)):
                self.tick(len(bits))
                v = offset + sum(a * b for a, b in zip(weights, code))
                if v + radius < self.low[target] or (
                    math.isfinite(self.high[target]) and v - radius > self.high[target]
                ):
                    continue
                # The tube's lower end is cut by the target's final positive
                # lower bound in build(); every logged column needs one.
                values.append((v, code))
            if not values or len(values) > 256:
                raise Refusal()
            self.codes.append((target, bits, values, radius))
            self.decoder_rows.add(i)
        for _ in range(len(self.scalar)):
            changed = False
            for i, (p, eq) in enumerate(self.rows):
                self.tick()
                if i in self.decoder_rows:
                    continue
                involved = {j for k in p for j, a in k}
                if not involved & self.logged:
                    continue
                negatives = [k for k, c in p.items() if c < 0]
                if len(negatives) != 1 or (eq and len(p) != 2):
                    continue
                inside = {k: c for k, c in p.items() if all(j in self.logged for j, a in k)}
                if all(c > 0 for k, c in inside.items() if k):
                    continue  # hybrid carrier
                new = {j for j in involved - self.logged if self.low[j] > 0}
                if new:
                    self.logged |= new
                    changed = True
            if not changed:
                break
        # A positive monomial lower bound can establish positivity even when a
        # small declared positive floor's accepted interval crosses zero.
        self.other_premises.update(self.decoder_rows)
        for i, (p, eq) in enumerate(self.rows):
            pos = [(k, c) for k, c in p.items() if c > 0]
            neg = [(k, -c) for k, c in p.items() if c < 0]
            if len(pos) != 1 or len(neg) != 1 or pos[0][0] or not neg[0][0]:
                continue
            (kk, cc) = neg[0]
            alpha = max(Q(1), *(abs(a) for j, a in kk))
            beta = self.eps + self.tau * alpha
            rhs = ((1 - beta) * pos[0][1] - self.rowtau) / (1 + beta)
            if rhs <= 0 or any(a <= 0 or not math.isfinite(self.high[j]) for j, a in kk):
                continue
            for j, a in kk:
                if self.low[j] > 0:
                    continue
                # Negative bases are outside the stored noninteger power's domain.
                if a.denominator == 1:
                    continue
                v = Q(_log(rhs)) - Q(_log(cc, True))
                for h, b in kk:
                    if h != j:
                        v -= b * Q(_log(Q(self.high[h]), True))
                v /= a
                with localcontext() as ctx:
                    ctx.prec = 80
                    z = (
                        (Decimal(v.numerator) / Decimal(v.denominator))
                        .next_minus()
                        .exp()
                        .next_minus()
                    )
                    lo = _direct(Q(z))
                if lo > 0:
                    self.low[j] = lo
                    self.other_premises.add(i)
        if any(self.low[j] <= 0 for j in self.logged):
            raise Refusal()
        self.tick(512 * len(self.logged))
        self.ul = {j: _log(Q(self.low[j])) for j in self.logged}
        self.uh = {
            j: _log(Q(self.high[j]), True) if math.isfinite(self.high[j]) else math.inf
            for j in self.logged
        }
        self.check_evaluation_range(self.ul, self.uh, self.eps)
        self.monotone = not self.codes
        for p in [self.objective] + [
            r for i, (r, e) in enumerate(self.rows) if i not in self.decoder_rows
        ]:
            pos = [k for k, c in p.items() if c > 0]
            neg = [k for k, c in p.items() if c < 0 and all(j in self.logged for j, a in k)]
            if len(pos) == len(neg) == 1:
                d = dict(pos[0])
                for j, a in neg[0]:
                    d[j] = d.get(j, Q(0)) - a
                if any(a > 0 for a in d.values()):
                    self.monotone = False
            elif any(a > 0 for k, c in p.items() if c > 0 and _nonlinear(k) for j, a in k):
                self.monotone = False
        if not self.monotone:
            total = sum(len(v) for t, b, v, r in self.codes)
            for j in self.logged:
                if self.types[j] == VarType.INTEGER:
                    if (
                        not math.isfinite(self.high[j])
                        or self.high[j] > 2**53 - 1
                        or self.high[j] - self.low[j] > 255
                    ):
                        raise Refusal()
                    total += (
                        math.floor(self.high[j] + float(self.inttau))
                        - math.ceil(self.low[j] - float(self.inttau))
                        + 1
                    )
            if total > 4096:
                raise Refusal()

    def check_evaluation_range(self, log_low, log_high, eps):
        for poly in self.intermediates:
            for k, c in poly.items():
                # Bound the cost of the directed decimal logarithms.
                self.tick(256 * (1 + len(k)))
                if not c or any(j not in log_low for j, a in k):
                    continue
                lower = Q(_log(abs(c)))
                for j, a in k:
                    if a > 0:
                        bound = Q(log_low[j])
                    elif math.isfinite(log_high[j]):
                        bound = Q(log_high[j])
                    else:
                        bound = Q(1024) * Q(_log(Q(2), True))
                    lower += a * bound
                if lower < -714:
                    raise Refusal()
        safe_log_max = Q(_log(Q(np.finfo(float).max) / (1 + eps)))
        for poly in self.finite_required.values():
            for k, c in poly.items():
                self.tick(1 + len(k))
                if not c:
                    continue
                upper = Q(_log(abs(c), True))
                for j, a in k:
                    if j not in log_low:
                        raise Refusal()
                    if a < 0:
                        bound = Q(log_low[j])
                    elif math.isfinite(log_high[j]):
                        bound = Q(log_high[j])
                    else:
                        bound = Q(_log(Q(np.finfo(float).max), True))
                    upper += a * bound
                if upper > safe_log_max:
                    raise Refusal()

    def tick(self, n=1):
        self.ops += n
        if self.ops > 2000000:
            raise Refusal()

    def guard(self, q):
        self.tick()
        if max(abs(q.numerator).bit_length(), q.denominator.bit_length()) > 4096:
            raise Refusal()
        return q

    def add(self, p, q, scale=Q(1)):
        p = dict(p)
        for k, c in q.items():
            if p.get(k, Q(0)) * scale * c < 0:
                raise Refusal()
            p[k] = self.guard(p.get(k, Q(0)) + scale * c)
            if p[k] == 0:
                del p[k]
        if len(p) > 512:
            raise Refusal()
        return p

    def mul(self, p, q):
        if len(p) != 1 or len(q) != 1:
            raise Refusal()
        r = {}
        for k, c in p.items():
            for l, d in q.items():
                self.tick(len(k) + len(l))
                t = dict(k)
                for j, a in l:
                    old = t.get(j, Q(0))
                    if (old > 0 and a < 0) or (old < 0 and a > 0):
                        self.rawcurved.add(j)
                    t[j] = self.guard(old + a)
                key = tuple(sorted((j, a) for j, a in t.items() if a))
                r = self.add(r, {key: self.guard(c * d)})
        self.intermediates.append(r)
        return r

    def parse(self, e, depth=0, *, columns=None):
        self.tick()
        self.visits += 1
        if depth > 128 or self.visits > 200000:
            raise Refusal()
        if type(e) is Constant:
            if np.asarray(e.value).size != 1:
                raise Refusal()
            c = Q(float(np.asarray(e.value).item()))
            return {(): c} if c else {}
        if isinstance(e, Variable):
            if e.size != 1:
                raise Refusal()
            j = self.offset[id(e)]
            if columns is not None:
                columns.add(j)
            return {((j, Q(1)),): Q(1)}
        if (
            isinstance(e, IndexExpression)
            and isinstance(e.base, Variable)
            and isinstance(e.index, (int, np.integer))
        ):
            if not 0 <= e.index < e.base.size:
                raise Refusal()
            j = self.offset[id(e.base)] + int(e.index)
            if columns is not None:
                columns.add(j)
            return {((j, Q(1)),): Q(1)}
        if isinstance(e, UnaryOp) and e.op == "neg":
            return {k: -v for k, v in self.parse(e.operand, depth + 1, columns=columns).items()}
        if not isinstance(e, BinaryOp):
            raise Refusal()
        a = self.parse(e.left, depth + 1, columns=columns)
        before_denominator = len(self.intermediates)
        b = self.parse(e.right, depth + 1, columns=columns)
        if e.op == "/":
            # A denominator can turn an overflowed infinity into a finite zero.
            # Enclose every arithmetic intermediate in that source subtree.
            self.tick(len(self.intermediates) - before_denominator + 1)
            for poly in self.intermediates[before_denominator:]:
                self.finite_required[id(poly)] = poly
            if not isinstance(e.right, (Variable, IndexExpression, Constant)):
                self.finite_required[id(b)] = b
        if e.op in ("+", "-"):
            return self.add(a, b, Q(1) if e.op == "+" else Q(-1))
        if e.op == "*":
            return self.mul(a, b)
        if e.op == "/":
            if len(b) != 1:
                raise Refusal()
            ((k, c),) = b.items()
            if not c:
                raise Refusal()
            return self.mul(a, {tuple((j, -v) for j, v in k): 1 / c})
        if e.op == "**":
            # A compound constant exponent is folded exactly here but evaluated
            # natively, where it can overflow; only a stored constant is admitted.
            if not isinstance(e.left, (Variable, IndexExpression, Constant)) or (
                type(e.right) is not Constant
            ):
                raise Refusal()
            if len(b) != 1 or () not in b or len(a) != 1:
                raise Refusal()
            exponent = b[()]
            ((k, c),) = a.items()
            if c != 1:
                if exponent.denominator != 1 or abs(exponent) > 8 or c <= 0:
                    raise Refusal()
                c = self.guard(c ** int(exponent))
            result = {tuple((j, self.guard(v * exponent)) for j, v in k if v * exponent): c}
            self.intermediates.append(result)
            return result
        raise Refusal()

    def aff(self, k, c, u, lower=True):
        constant = Q(_log(c, not lower))
        error = Q(0)
        terms = []
        gamma = Q(32 + 4 * len(k)) * Q(np.finfo(float).eps)
        for j, a in k:
            v = float(a)
            width = max(
                Q(1),
                abs(Q(self.ul[j])),
                abs(Q(self.uh[j])) if math.isfinite(self.uh[j]) else Q(745),
            )
            error += gamma * abs(Q(v)) * width
            da = abs(Q(v) - a)
            if da:
                if not math.isfinite(self.uh[j]):
                    raise Refusal()
                error += da * max(abs(Q(self.ul[j])), abs(Q(self.uh[j])))
            terms.append(v * u[j])
        return sum(terms, _direct(constant - error if lower else constant + error, not lower))

    def minimum(self, k, c):
        v = Q(_log(c))
        try:
            for j, a in k:
                bound = self.low[j] if a > 0 else self.high[j]
                if not math.isfinite(bound):
                    return Q(0)
                v += a * Q(_log(Q(bound), a < 0))
            # Decimal.exp is correctly rounded. A lower decimal ulp contains it.
            with localcontext() as ctx:
                ctx.prec = 80
                z = (Decimal(v.numerator) / Decimal(v.denominator)).next_minus().exp().next_minus()
                return Q(_direct(Q(z)))
        except (OverflowError, ValueError):
            return Q(0)

    def build(self):
        nonlinear_objective = [(k, c) for k, c in self.objective.items() if _nonlinear(k)]
        objective_margin = Q(128) * self.eps
        if nonlinear_objective:
            if any(c < 0 for k, c in nonlinear_objective):
                raise Refusal()
            # Preserve the ordinary solver's convex-objective treatment. A
            # redundant comparison against f(x) makes the front-end constraint
            # nonconvex, even though its factorable lift shares objective nodes.
            if all(_convex_monomial(k) for k, c in nonlinear_objective) and all(
                not any(_nonlinear(k) for k in p) for p, eq in self.rows
            ):
                raise Refusal()
            if objective_margin >= Q(1, 2):
                raise Refusal()
            negative_bound = Q(0)
            for k, c in self.objective.items():
                if k and not _nonlinear(k):
                    j = k[0][0]
                    if self.low[j] < 0:
                        raise Refusal()
                    if c < 0:
                        if not math.isfinite(self.high[j]):
                            raise Refusal()
                        negative_bound = self.guard(negative_bound - c * Q(self.high[j]))
                elif not k and c < 0:
                    negative_bound = self.guard(negative_bound - c)
            if negative_bound > Q(np.finfo(float).max) / 16:
                raise Refusal()
        m = Model(self.model.name)
        m._variables = list(self.model._variables)
        m._parameters = list(self.model._parameters)
        m._rebuild_name_index()
        m._constraints = list(self.model._constraints) + self.builder_rows
        m._objective = self.model._objective
        u = {
            j: m.continuous("_logspace_u_" + str(j), lb=self.ul[j], ub=self.uh[j])
            for j in self.logged
        }
        tables = []
        self.gp_premises = {}
        for j in self.logged:
            # Covers log/exp evaluation at the binary64 identity lift. An integer
            # column may also lift at its rounded value, which the verifier
            # checks (see the module docstring), so its link allows INT_TOL.
            slack = float(self.inttau) if self.types[j] != VarType.CONTINUOUS else 0.0
            m.subject_to(dm.exp(u[j] - 32768 * np.finfo(float).eps) <= self.scalar[j] + slack)
        added = 0
        for i, (p, eq) in enumerate(self.rows):
            if i in self.decoder_rows or not any(
                j in self.logged for k in p for j, a in k
            ):
                continue
            directions = [p]
            if eq:
                directions.append({k: -c for k, c in p.items()})
            for q in directions:
                pos = []
                neg = []
                physical = []
                for k, c in q.items():
                    if all(j in self.logged for j, a in k):
                        (pos if c > 0 else neg).append((k, abs(c)))
                    elif not _nonlinear(k):
                        physical.append((k[0][0], c))
                    else:
                        raise Refusal()
                if not neg and physical:
                    if sum(c < 0 for j, c in physical) != 1:
                        raise Refusal()
                    lower = sum((self.minimum(k, c) for k, c in pos), Q(0))
                    alpha = max([Q(1), *(abs(a) for k, c in pos for j, a in k)])
                    beta = self.eps + self.tau * alpha
                    if beta >= Q(1, 2):
                        raise Refusal()
                    scale = (1 - 2 * beta) / (1 + beta)
                    terms = []
                    for k, c in pos:
                        if k and not _nonlinear(k):
                            physical.append((k[0][0], c))
                        else:
                            terms.append(dm.exp(self.aff(k, c * (1 - beta) * scale, u)))
                    snap = Q(0)
                    for j, c in physical:
                        if self.low[j] < 0 and (c >= 0 or (1 - beta) * lower <= self.rowtau):
                            raise Refusal()
                        terms.append(
                            _direct(c * (1 - beta if c > 0 else 1 + beta) * scale) * self.scalar[j]
                        )
                        if self.types[j] != VarType.CONTINUOUS:
                            # The verifier checked this term at the rounded value.
                            snap += abs(c) * (1 + beta) * self.inttau
                    m.subject_to(sum(terms) <= _direct((self.rowtau + snap) * scale, True))
                    self.other_premises.add(i)
                    added += 1
                    continue
                if physical or len(neg) != 1 or not pos:
                    if eq or not pos:
                        continue
                    raise Refusal()
                nk, nc = neg[0]
                mb = self.minimum(nk, nc)
                pb = sum((self.minimum(k, c) for k, c in pos), Q(0))
                alpha = max([Q(1), *(abs(a) for k, c in pos + neg for j, a in k)])
                beta = self.eps + self.tau * alpha
                if beta >= Q(1, 2):
                    raise Refusal()
                d = max(mb, ((1 - beta) * pb - self.rowtau) / (1 + beta))
                if d <= 0:
                    continue
                eta = _log((1 + beta) / (1 - beta) + self.rowtau / ((1 - beta) * d), True)
                terms = []
                for k, c in pos:
                    diff = dict(k)
                    for j, a in nk:
                        diff[j] = diff.get(j, Q(0)) - a
                    diff = tuple(sorted((j, a) for j, a in diff.items() if a))
                    if eq and self.monotone and any(a for j, a in diff):
                        continue
                    a = self.aff(diff, Q(1), u) + _direct(Q(_log(c)) - Q(_log(nc, True)))
                    terms.append(a)
                if not terms:
                    continue
                if eq:
                    self.other_premises.add(i)
                else:
                    self.gp_premises[i] = (mb, pb, Q(eta))
                if len(terms) == 1:
                    m.subject_to(terms[0] <= eta)
                else:
                    with localcontext() as ctx:
                        ctx.prec = 80
                        rhs = _direct(Q(Decimal(eta).exp().next_plus()), True)
                    m.subject_to(sum(dm.exp(a) for a in terms) <= rhs)
                added += 1
        if not self.monotone:
            for target, bits, values, radius in self.codes:
                theta = m.continuous(
                    "_logspace_weights_" + str(target), shape=(len(values),), lb=0, ub=1
                )
                m.subject_to(sum(theta[h] for h in range(len(values))) == 1)
                bitvars = []
                for b in bits:
                    k = m.binary("_logspace_bit_" + str(b))
                    bitvars.append(k)
                    m.subject_to(self.scalar[b] - k <= float(self.inttau))
                    m.subject_to(k - self.scalar[b] <= float(self.inttau))
                    j = bits.index(b)
                    m.subject_to(sum(code[j] * theta[h] for h, (v, code) in enumerate(values)) == k)
                m.subject_to(
                    sum(
                        _log(max(v - radius, Q(self.low[target]))) * theta[h]
                        for h, (v, code) in enumerate(values)
                    )
                    <= u[target]
                )
                m.subject_to(
                    u[target]
                    <= sum(_log(v + radius, True) * theta[h] for h, (v, code) in enumerate(values))
                )
                tables.append((target, bits, values, theta, bitvars))
            for j in self.logged:
                if self.types[j] != VarType.INTEGER:
                    continue
                values = range(
                    math.ceil(self.low[j] - float(self.inttau)),
                    math.floor(self.high[j] + float(self.inttau)) + 1,
                )
                values = list(values)
                lam = m.binary("_logspace_integer_" + str(j), shape=(len(values),))
                m.subject_to(sum(lam[h] for h in range(len(values))) == 1)
                decoded = sum(v * lam[h] for h, v in enumerate(values))
                m.subject_to(self.scalar[j] - decoded <= float(self.inttau))
                m.subject_to(decoded - self.scalar[j] <= float(self.inttau))
                m.subject_to(
                    sum(_log(Q(v) - self.inttau) * lam[h] for h, v in enumerate(values)) <= u[j]
                )
                m.subject_to(
                    u[j]
                    <= sum(_log(Q(v) + self.inttau, True) * lam[h] for h, v in enumerate(values))
                )
                tables.append((j, [], [(Q(v), ()) for v in values], lam, []))
        # Share the ORIGINAL objective expression in this redundant comparison.
        # The ordinary factorable builder reuses its objective DAG representation;
        # minimizing the source expression remains unchanged.
        if nonlinear_objective:
            negative, positive = [], []
            for k, c in self.objective.items():
                # Charge evaluation of BOTH sides, including the affine cost.
                # Scaling inside each term also keeps the new positive sums
                # finite when the original objective contains cancellation.
                lower = c * (1 + objective_margin if c < 0 else 1 - objective_margin) / 4
                if c > 0 and _nonlinear(k):
                    # At the rounded lift of integer columns, x_hat/x lies in
                    # [1 - y, 1/(1 - y)] with y = iota/(1 - iota), so the term at x_hat
                    # is at most (1 - y)**-P times its value at x. For every P >= 0,
                    # (1 - y)**P >= 1 - P*y/(1 - y) >= 1 - 2*iota*P.
                    power = sum(abs(a) for j, a in k if self.types[j] != VarType.CONTINUOUS)
                    if 2 * self.inttau * power >= Q(1, 2):
                        raise Refusal()
                    lower *= 1 - 2 * self.inttau * power
                terms = negative if c < 0 else positive
                if not k:
                    terms.append(_direct(lower))
                elif not _nonlinear(k):
                    j = k[0][0]
                    terms.append(_direct(lower) * self.scalar[j])
                elif c > 0:
                    terms.append(dm.exp(self.aff(k, lower, u)))
                else:
                    raise Refusal()
            m.subject_to(
                sum(negative + positive)
                <= 0.25 * self.model._objective_expression() + float(self.tau / 4)
            )
            added += 1
        if not added:
            raise Refusal()
        carry_builder_objective(self.model, m)
        m._logspace_augmented = True
        m._logspace_plan = self
        first_added = len(self.rows)
        m._factorable_preserved_rows = frozenset(id(c) for c in m._constraints[first_added:])
        # Complete the auxiliary part of an ordinary physical midpoint start.
        # Otherwise the huge containing log box can give an unusable NLP start.
        from discopt.solver import _generate_starting_points
        from discopt._relax.model_utils import flat_variable_bounds

        a, b = flat_variable_bounds(self.model)
        physical = _generate_starting_points(a, b, n_random=0)[0]
        for j, t in enumerate(self.types):
            if t != VarType.CONTINUOUS:
                physical[j] = np.clip(np.rint(physical[j]), a[j], b[j])
        offsets = {}
        size = 0
        for v in m._variables:
            offsets[id(v)] = size
            size += v.size
        point = np.zeros(size)
        point[: len(physical)] = physical
        for target, bits, values, weights, bitvars in tables:
            h = min(range(len(values)), key=lambda h: abs(float(values[h][0]) - physical[target]))
            value, code = values[h]
            physical[target] = float(value)
            point[offsets[id(weights)] + h] = 1
            for bit, k, valuebit in zip(bits, bitvars, code):
                physical[bit] = valuebit
                point[offsets[id(k)]] = valuebit
        point[: len(physical)] = physical
        for j, v in u.items():
            point[offsets[id(v)]] = np.clip(_log(Q(physical[j])), self.ul[j], self.uh[j])
        m._logspace_initial = point
        return m


def augment(model):
    """Return an independent augmented model, or the identical object on refusal."""
    if type(model) is not Model or model._objective is None:
        return model
    if not standard_float_environment() or glibc_version() not in ("2.34", "2.39"):
        return model
    from discopt._tape_nlp_evaluator import tape_backend_requested, try_build

    if not tape_backend_requested():
        return model
    if any(
        getattr(model, name, None)
        for name in (
            "_complementarities",
            "_gdp_factory_disjunctions",
            "_gdp_factory_disjuncts",
            "_if_else_auxes",
            "_decomp_stages",
            "_decomp_blocks",
            "_coupling_keys",
        )
    ):
        return model
    try:
        plan = _Plan(model)
        if all(t == VarType.CONTINUOUS for t in plan.types):
            from discopt.gp import classify_gp

            if classify_gp(model) is not None:
                return model
        from discopt._relax.integer_product_reform import _MAX_BITS

        nonlinear = [
            k for p in [plan.objective] + [r for r, e in plan.rows] for k in p if _nonlinear(k)
        ]
        if nonlinear and all(
            len(k) == 2
            and all(a == 1 for j, a in k)
            and any(
                plan.types[j] == VarType.INTEGER
                and math.isfinite(plan.original_low[j])
                and math.isfinite(plan.original_high[j])
                and math.ceil(plan.original_high[j]) - math.floor(plan.original_low[j])
                <= (1 << _MAX_BITS) - 1
                for j, a in k
            )
            and all(math.isfinite(plan.low[j]) and math.isfinite(plan.high[j]) for j, a in k)
            for k in nonlinear
        ):
            return model  # the ordinary exact integer-bilinear MILP lift owns this class
        augmented = plan.build()
        if try_build(model) is None or try_build(augmented) is None:
            return model
        return augmented
    except (Refusal, ArithmeticError, DecimalException, ValueError, TypeError):
        return model


def _withdraw_rejected_bounds(result):
    # Pruning and root tightening may have used the rejected incumbent.
    stats = dict(result.solver_stats or {})
    if result.root_bound is not None:
        stats["logspace/rejected_projection_root_bound"] = result.root_bound
    stats.pop("gap_criterion", None)
    return replace(
        result,
        bound=None,
        bound_valid=False,
        bound_source=None,
        root_bound=None,
        root_gap=None,
        gap=None,
        gap_certified=False,
        solver_stats=stats,
    )


def solve_augmented(model, namespace, *, time_limit=None, model_entry=False):
    """Run the augmentation, or return elapsed prework for a low-level rewrite refusal."""
    from discopt.solvers._publication import LiftedRowsRefused, is_lifted, require_unlifted_rows

    if is_lifted():
        return None
    options = dict(namespace)
    options.update(options.pop("kwargs", {}))
    if model_entry and any(
        options.get(k) for k in ("stream", "llm", "sensitivity", "validate", "debug")
    ):
        return None
    if any(
        options.get(k) is not None
        for k in (
            "warm_start",
            "initial_point",
            "initial_solution",
            "lazy_constraints",
            "incumbent_callback",
            "node_callback",
            "cut_callback",
            "decomposition",
            "decomposition_structure",
        )
    ):
        return None
    if options.get("solver") not in (None, "bb"):
        return None
    if options.get("nlp_bb"):
        return None
    if getattr(model, "_complementarities", None):
        return None
    start = time.perf_counter()
    copy = augment(model)
    elapsed = time.perf_counter() - start
    print(
        f"[feature] name=logspace applicable={int(copy is not model)} acted=0 seconds={elapsed:.9f}",
        file=sys.stderr,
    )
    if copy is model:
        return None
    from discopt.solver import _validate_solve_budgets

    budget = time_limit if time_limit is not None else options["time_limit"]
    _validate_solve_budgets(options.get("gap_tolerance", 1e-4), budget)
    options.pop("model", None)
    options.pop("self", None)
    options["time_limit"] = max(0.0, float(budget) - elapsed)
    if model_entry:
        initial = {}
        offset = 0
        for v in copy._variables:
            values = copy._logspace_initial[offset : offset + v.size]
            initial[v] = values.reshape(v.shape) if v.shape else float(values[0])
            offset += v.size
        options["initial_solution"] = initial
    else:
        options["initial_point"] = copy._logspace_initial
    if options.get("nlp_bb") is None:
        options["nlp_bb"] = (
            False  # retain the ordinary LP spatial path; dense source rows remain checked
        )
    from discopt.solver import solve_model, _native_kernel_verify_point
    from discopt.gp._logspace_lift import certify_factorable_lift

    solve_start = time.perf_counter()
    try:
        with require_unlifted_rows(certify_factorable_lift(copy)) as guard:
            result = copy.solve(**options) if model_entry else solve_model(copy, **options)
    except LiftedRowsRefused as exc:
        if exc.guard is not guard:
            raise
        now = time.perf_counter()
        print(
            f"[feature] name=logspace applicable=1 acted=0 seconds={now - solve_start:.9f}",
            file=sys.stderr,
        )
        # Model.solve's clock already includes this attempt. The low-level
        # entry has not started its ordinary clock yet and needs the charge.
        return None if model_entry else now - start
    print("[feature] name=logspace applicable=1 acted=1 seconds=0.000000000", file=sys.stderr)
    solve_duration = time.perf_counter() - solve_start
    if result.incumbent_verification_failed:
        result = _withdraw_rejected_bounds(result)
    elif result.x is not None:
        result.x = {v.name: result.x[v.name] for v in model._variables}
        flat = np.concatenate([np.asarray(result.x[v.name]).reshape(-1) for v in model._variables])
        ok, _ = _native_kernel_verify_point(model, flat)
        if not ok:
            result = replace(
                _withdraw_rejected_bounds(result),
                status="no_feasible_point",
                x=None,
                objective=None,
            )
    overhead = max(0.0, time.perf_counter() - start - solve_duration)
    result.wall_time += overhead
    result.python_time += overhead
    if model_entry and result.x is not None:
        model._last_solve_result = result
    return result
