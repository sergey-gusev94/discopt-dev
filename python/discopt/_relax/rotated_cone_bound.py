"""Accepted-point supports for the rotated-cone NLP-BB node bound.

NLP search may use the exact norm; bounding must allow source row/bound errors.
This owner supplies certified affine supports, not derivatives for an NLP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction as F

import numpy as np

from discopt.validation import feasibility as vf

EPS = F(1, 2**52)
TINY = F(1, 2**1022)
# Extra margin derived from the matrix-form tolerances.
_MATRIX_ABS = F(1e-6) * (1 + 4 * EPS)
_MATRIX_REL = F(1e-9) * (1 + 4 * EPS)


@dataclass(frozen=True)
class Cone:
    row: int
    x: int
    t: int
    z: int
    a: float
    h: float
    nt: float
    nz: float
    delta: float
    # Optional source-link hull certificate (binary label in the bound model).
    off: float | None = None
    xmax: float | None = None
    g: float | None = None
    direction_scale: float | None = None


def up(value):
    try:
        v = float(value)
    except OverflowError:
        return None
    if not math.isfinite(v):
        return None
    if F(v) < value:
        v = math.nextafter(v, math.inf)
    return v if math.isfinite(v) else None


def down(value):
    try:
        v = float(value)
    except OverflowError:
        return -math.inf
    if not math.isfinite(v):
        return -math.inf
    return math.nextafter(v, -math.inf) if F(v) > value else v


def box_endpoint(side, boxtol, *, upper):
    # The source guard and verifier compare with binary64 endpoints. For the
    # extra matrix-form margin, use |x| <= |side| + violation on the violated side.
    verifier = vf.ABS_TOL + vf.BOUND_REL_TOL * abs(side)
    relative = _MATRIX_REL + 4 * EPS
    bound = F(side)
    matrix = (_MATRIX_ABS + relative * abs(bound) + 4 * TINY) / (1 - relative)
    if upper:
        return up(max(F(side + boxtol), F(side + verifier), bound + matrix))
    return down(min(F(side - boxtol), F(side - verifier), bound - matrix))


def evaluation_error(operations, coefficients):
    # The bounded expression walk charges more than the operations of each
    # source expression. Also allow tape regrouping, AD scale and pow error.
    count = 32 * (operations + 1)
    largest = max((abs(c) for c in coefficients), default=F(1))
    return count * EPS, count * TINY * max(F(1), largest)


def affine_allowance(rowtol, gamma, underflow, scale, magnitude):
    relative = F(vf.ABS_TOL) * (1 + EPS)
    return max(
        F(rowtol),
        relative * ((1 + gamma) * scale + underflow),
        _MATRIX_ABS + _MATRIX_REL * ((1 + gamma) * magnitude + underflow),
    )


def link_upper(alpha, beta, vmax, rowtol, operations):
    # For alpha*x >= 0, the magnitude and scale grow at most by alpha*x
    # above their values at x=0. Absorb that linear term into the slope.
    gamma, underflow = evaluation_error(operations, (alpha, beta))
    term = beta * vmax
    base = term * (1 + gamma) + underflow
    absolute = (base + F(rowtol)) / (1 - gamma)
    relative = max(F(vf.ABS_TOL) * (1 + EPS), _MATRIX_REL)
    scaled = (base + affine_allowance(0, gamma, underflow, max(F(1), term), term)) / (
        1 - gamma - relative * (1 + gamma)
    )
    return up(max(absolute, scaled) / alpha)


def source_margin(a, h, xmax, tmin, zmin, rowtol, inttol, operations):
    """Return the paid cone a*x**2 <= h*(t+nt)*(b+nz) + g."""
    a, h, X = F(a), F(h), F(xmax)
    gamma, error = evaluation_error(operations, (a, h))
    error *= max(F(1), X) ** 2
    # For r=p-q>0, |q| <= p+r. The source evaluation uses p+|q|
    # and the verifier's Jacobian scale uses max(1, 2*p, |q|).
    B = a * X**2
    scale = max(F(1), 2 * B)
    relative = F(vf.ABS_TOL) * (1 + EPS)
    denom = 1 - gamma - relative * (1 + gamma)
    nt, neg_z = max(F(0), -F(tmin)), max(F(0), -F(zmin))
    E = (1 + relative) * error
    absolute = (F(rowtol) + 2 * gamma * B + E * (1 + nt)) / (1 - gamma)
    scaled = (relative * (1 + gamma) * scale + 2 * gamma * B + E * (1 + nt)) / denom
    G = up(max(absolute, scaled) + h * nt * neg_z)
    slope = E / denom
    Z = up(inttol + slope / h)
    D = up(h * (1 + inttol) + slope)
    if G is None or Z is None or D is None:
        return None
    delta = 2 * math.nextafter(math.sqrt(G), math.inf)
    # The stored norm slack must enclose 2*sqrt(G), including library rounding.
    if not math.isfinite(delta) or F(delta)**2 < 4 * F(G):
        return None
    return float(nt), Z, delta, G, D


class BoundOracle:
    """One valid affine support per cone, shared by value and sparse Jacobian.

    Original affine rows and the affine objective use the existing evaluator.
    The native safe LP bound encloses its own intercept/LP arithmetic. Coefficients
    here are certified before that owner sees them; unbounded factors need no
    artificial upper bound.
    """

    def __init__(self, evaluator, cones, margins, objective_loss, objective=None):
        self.evaluator = evaluator
        self.cones = cones
        self.margins = margins
        self.objective_loss = objective_loss
        self.objective = objective
        self.affine_objective_constant = (
            down(F(objective.get((), 0)) - F(objective_loss)) if objective is not None else None
        )
        self._last = None
        self._rows = {}
        self.certified = 0
        self.zero_directions = 0

    def __getattr__(self, key):
        return getattr(self.evaluator, key)

    def _supports(self, x):
        x = np.asarray(x, dtype=float)
        if self._last is not None and np.array_equal(x, self._last):
            return
        self._last = x.copy()
        self._rows = {}
        for c in self.cones:
            if c.off is not None:
                # Convex hull support of the protected open/closed labels.
                # At the open label d*T >= a*x^2-G; at the closed label
                # |x|<=L and T>=0. No exact link premise is assumed.
                r = float(x[c.x] / x[c.z]) if x[c.z] > 0 else 0.0
                r = min(c.xmax, max(-c.xmax, r))
                if not math.isfinite(r):
                    r = 0.0
                aa, rr, L = F(c.a), F(r), F(c.off)
                exact_x = 2 * aa * rr
                off_loss = 2 * aa * abs(rr) * L
                exact_z = -aa * rr**2 - F(c.g) + off_loss
                cx = up(exact_x)
                cz = up(exact_z)
                ct = down(-F(c.direction_scale))
                if (
                    cx is not None
                    and cz is not None
                    and all(math.isfinite(v) for v in [cx, cz, ct])
                ):
                    rounding = abs(F(cx) - exact_x) * F(c.xmax) + abs(F(cz) - exact_z)
                    constant = down(F(ct) * F(c.nt) - off_loss - rounding)
                    if math.isfinite(constant):
                        self._rows[c.row] = ((c.x, c.t, c.z), (cx, ct, cz), constant)
                        self.certified += 1
                        continue
            T = x[c.t] + c.nt
            Z = x[c.z] + c.nz
            d = c.h * T - Z
            norm = math.hypot(2 * math.sqrt(c.a) * x[c.x], d)
            p = s = 0.0
            if math.isfinite(norm) and norm > 0:
                shrink = 1 - 16 * np.finfo(float).eps
                p = 2 * math.sqrt(c.a) * (2 * math.sqrt(c.a) * x[c.x] / norm) * shrink
                s = (d / norm) * shrink
            # A proposal only: exact certification is the authority.
            for _ in range(8):
                if math.isfinite(p + s) and F(p) ** 2 / (4 * F(c.a)) + F(s) ** 2 <= 1:
                    break
                p *= 0.5
                s *= 0.5
            else:
                p = s = 0.0
            if not math.isfinite(p + s):
                p = s = 0.0
            assert F(p) ** 2 / (4 * F(c.a)) + F(s) ** 2 <= 1
            ct = down(F(c.h) * (F(s) - 1))
            cz = down(-F(s) - 1)
            if not math.isfinite(ct + cz):
                p = s = 0.0
                ct = -c.h
                cz = -1.0
            constant = down(F(ct) * F(c.nt) + F(cz) * F(c.nz) - F(c.delta))
            self._rows[c.row] = ((c.x, c.t, c.z), (p, ct, cz), constant)
            self.certified += 1
            self.zero_directions += int(p == 0 and s == 0)

    def evaluate_objective(self, x):
        if self.objective is None:
            value = float(self.evaluator.evaluate_objective(x))
            return down(F(value) - F(self.objective_loss)) if math.isfinite(value) else -math.inf
        value = F(self.objective.get((), 0)) - F(self.objective_loss)
        value += sum((F(a) * F(float(x[k[0]])) for k, a in self.objective.items() if k), F(0))
        return down(value)

    def evaluate_gradient(self, x):
        if self.objective is None:
            return self.evaluator.evaluate_gradient(x)
        return np.array([self.objective.get((i,), 0.0) for i in range(len(x))])

    def evaluate_constraints(self, x):
        self._supports(x)
        values = np.asarray(self.evaluator.evaluate_constraints(x), dtype=float).copy()
        for i, margin in enumerate(self.margins):
            if margin and math.isfinite(values[i]):
                values[i] = down(F(float(values[i])) - F(margin))
        for row, (cols, coefs, constant) in self._rows.items():
            if not math.isfinite(constant):
                values[row] = -math.inf
                continue
            value = F(constant) + sum((F(a) * F(float(x[i])) for i, a in zip(cols, coefs)), F(0))
            values[row] = down(value)
        return values

    def evaluate_sparse_jacobian(self, x):
        self._supports(x)
        jac = self.evaluator.evaluate_sparse_jacobian(x).tolil(copy=True)
        for row, (cols, coefs, constant) in self._rows.items():
            pairs = sorted(zip(cols, coefs))
            jac.rows[row] = [i for i, a in pairs]
            jac.data[row] = [a for i, a in pairs]
        return jac.tocsr()

    def evaluate_jacobian(self, x):
        return self.evaluate_sparse_jacobian(x).toarray()
