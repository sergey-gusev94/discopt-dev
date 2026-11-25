"""Certified two-generation square lifting and one fresh, checked MILP attempt.

Off means no decorator, call frame or local is added to either solve entry point.
The certificate uses exact stored doubles. Refusal never mutates the input model.
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np
import scipy.sparse as sp

from discopt import _pedigree_features

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    IndexExpression,
    Model,
    ObjectiveSense,
    SolveResult,
    SumExpression,
    UnaryOp,
    Variable,
    VarType,
)


class Refuse(Exception):
    """Unproved structure, numerical contract or result provenance."""


class Unfinished(Refuse):
    """A search ran out of budget, time or a backend incumbent; nothing failed."""


def bounded(x):
    x = Q(x)
    if max(x.numerator.bit_length(), x.denominator.bit_length()) > 256:
        raise Refuse("coefficient size")
    return x


def exact(x):
    if np.ndim(x) != 0:
        raise Refuse("non-scalar constant or side")
    try:
        value = float(x)
    except (TypeError, ValueError, OverflowError) as exc:
        raise Refuse("unsupported numeric scalar") from exc
    if not math.isfinite(value):
        raise Refuse("nonfinite numeric scalar")
    return bounded(value)


def up(x):
    v = float(x)
    if not math.isfinite(v):
        raise Refuse("nonfinite export")
    return math.nextafter(v, math.inf) if Q(v) < x else v


class Budget:
    def __init__(self, deadline):
        self.deadline = deadline
        self.work = self.visits = self.terms = 0

    def charge(self, n=1):
        self.work += n
        if self.work > 20_000_000 or time.perf_counter() > self.deadline:
            raise Refuse("work or time budget")


@dataclass
class Plan:
    rows: list
    lower: list
    upper: list
    quadratic: dict
    original_rows: list
    objective: dict
    maximize: bool
    n: int
    delta: Q
    packed_quadratic: object = None
    # Sum of |coefficient| over the objective's captured terms, and the visits
    # that bound its native evaluation's operation count.
    objective_magnitude: Q = Q(0)
    objective_visits: int = 0
    # Upward bound on the sum over the objective's expression nodes of the
    # factor by which later operations scale a node's loss (see capture).
    objective_weight: Q = Q(0)


def weight_bound(total, operations):
    """Upward bound from a binary64 sum and products of nonnegative values.

    Each of the ``operations`` rounds by a factor of at most 1 + 2^-53, or,
    in the subnormal range, by an absolute 2^-1075 that later factors of at
    least one may scale (each monomial multiplies its tiny outer factor last,
    so at most by the monomial's own, separately counted, operations). Scaling
    by 1 + (operations + 4)*2^-52 and adding (operations + 4)*2^-1073 covers
    both."""
    margin = operations + 4
    bound = math.nextafter(total * (1 + margin * 2.0**-52), math.inf)
    bound = math.nextafter(bound + margin * 2.0**-1073, math.inf)
    if not math.isfinite(bound):
        raise Refuse("evaluation weight range")
    return Q(bound)


def coordinate(refs, variable, index):
    try:
        return refs[(id(variable), index)]
    except KeyError as exc:
        if _pedigree_features.DEEP and os.environ.get("DISCOPT_PEDIGREE_DEEP", "1") == "1":
            raise Refuse("missing variable incidence") from exc
        raise


def capture(root, refs, budget):
    """Walk additive chains iteratively; retain squares, including fixed zeros.

    Products may contain constants and up to two variable leaves. No binary
    reduction or floating coefficient accumulation takes place here.
    """
    if getattr(root, "shape", None) != ():
        raise Refuse("non-scalar expression")
    result = {}
    budget.magnitude = Q(0)
    budget.repeated_linear = False
    # Underflow: a native evaluation may lose an absolute 2^-1022 (also under
    # flush-to-zero) at any node, scaled by what later multiplies that node.
    # Above monomials that is the node's constant factor; inside a monomial it
    # is bounded by the monomial's leaves. budget.weight bounds their sum.
    weight, operations = 0.0, 0
    stack = [(root, Q(1))]
    while stack:
        budget.visits += 1
        if budget.visits > 1_000_000:
            raise Refuse("capture visits")
        budget.charge()
        node, coef = stack.pop()
        weight += abs(float(coef))
        operations += 1
        if isinstance(node, BinaryOp) and node.op in ("+", "-"):
            stack.append((node.left, coef))
            stack.append((node.right, coef if node.op == "+" else -coef))
            continue
        if isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((node.operand, -coef))
            continue
        if isinstance(node, SumExpression) and getattr(node.operand, "shape", None) == ():
            stack.append((node.operand, coef))
            continue
        if isinstance(node, BinaryOp) and node.op == "*":
            if isinstance(node.left, Constant):
                stack.append((node.right, bounded(coef * exact(node.left.value))))
                continue
            if isinstance(node.right, Constant):
                stack.append((node.left, bounded(coef * exact(node.right.value))))
                continue
        todo, factors = [node], []
        outer, product, count = abs(float(coef)), 1.0, 0
        while todo:
            budget.visits += 1
            if budget.visits > 1_000_000:
                raise Refuse("capture visits")
            budget.charge()
            a = todo.pop()
            count += 1
            if isinstance(a, Constant):
                value = exact(a.value)
                coef = bounded(coef * value)
                product *= max(1.0, abs(float(value)))
            elif isinstance(a, Variable) and getattr(a, "shape", None) == ():
                factors.append(coordinate(refs, a, 0))
            elif (
                isinstance(a, IndexExpression)
                and isinstance(a.base, Variable)
                and getattr(a, "shape", None) == ()
                and len(a.base.shape) == 1
                and isinstance(a.index, (int, np.integer))
            ):
                index = int(a.index)
                if not -a.base.size <= index < a.base.size:
                    raise Refuse("index out of bounds")
                factors.append(coordinate(refs, a.base, index % a.base.size))
            elif isinstance(a, BinaryOp) and a.op == "*":
                todo.extend((a.left, a.right))
            elif (
                isinstance(a, BinaryOp)
                and a.op == "**"
                and isinstance(a.right, Constant)
                and exact(a.right.value) == 2
            ):
                todo.extend((a.left, a.left))
            else:
                raise Refuse("unsupported expression")
            if len(factors) > 2 or len(todo) > 8:
                raise Refuse("degree or product budget")
        # Inside a monomial a node's loss is scaled by at most the outer factor
        # times the product of max(1, |leaf|) over its leaves (variables <= 2).
        # Factors of at least one first; the possibly tiny outer factor last.
        weight += count * 2.0 ** len(factors) * product * outer
        operations += count + 4
        if coef:
            budget.magnitude += abs(coef)
            key = tuple(sorted(factors))
            if len(key) == 1 and key in result:
                budget.repeated_linear = True
            result[key] = bounded(result.get(key, Q(0)) + coef)
            budget.terms += len(key) == 2
            if budget.terms > 100_000:
                raise Refuse("quadratic terms")
    budget.weight = weight_bound(weight, operations)
    return {k: v for k, v in result.items() if v}


def facets(selectable, n):
    if not selectable:
        return [(0, 2 * t + 1, t * (t + 1)) for t in range(n)]
    return (
        [(4, 1, 0)]
        + ([(4 * t + 2, 2 * t + 1, t * (t + 1)) for t in range(1, n + 1)] if n > 1 else [])
        + [(4 * n + 4, 2 * n + 3, n * (n + 3))]
    )


def certificate(poly, selected, rhs, e, tau, beta, budget):
    used = sorted({i for k in poly for i in k})
    if any(len(k) != 2 for k in poly) or not used:
        raise Refuse("pure quadratic row required")
    scale = poly.get((used[0], used[0]), Q(0))
    if scale <= 0 or any(poly.get((i, i)) != scale for i in used):
        raise Refuse("common positive diagonal")
    a = {i: {} for i in used}
    for (i, j), c in poly.items():
        z = c / scale * (4 if i == j else 2)
        if z.denominator != 1 or not 0 < z <= 4:
            raise Refuse("quarter grid")
        a[i][j] = a[j][i] = int(z)
    if not any(i != j for i, j in poly):
        raise Refuse("diagonal only")
    parents = {}
    for i in used:
        h = sorted(j for j, c in a[i].items() if i != j and c == 2)
        found = []
        for ip, p in enumerate(h):
            for q in h[ip + 1 :]:
                budget.charge()
                if a[p].get(q, 0):
                    continue
                ok = True
                for j in used:
                    budget.charge()
                    if j != i and 2 * a[i].get(j, 0) != a[p].get(j, 0) + a[q].get(j, 0):
                        ok = False
                        break
                if ok:
                    found.append((p, q))
        if len(found) > 1:
            raise Refuse("ambiguous parents")
        parents[i] = found[0] if found else ()
    kids = {f: [] for f in used if not parents[f]}
    for i, ps in parents.items():
        if any(parents[p] for p in ps):
            raise Refuse("more than two generations")
        if selected[i]:
            for p in ps:
                kids[p].append(i)
    gram, parity = {}, {i: 0 for i in used}
    for f, cs in kids.items():
        es = ([(f, 2)] if selected[f] else []) + [(c, 1) for c in cs]
        for i, ci in es:
            parity[i] += ci
        for pos, (i, ci) in enumerate(es):
            for j, cj in es[pos:]:
                budget.charge()
                k = tuple(sorted((i, j)))
                gram[k] = gram.get(k, 0) + ci * cj
    for i in used:
        if selected[i] and parents[i]:
            gram[(i, i)] = gram.get((i, i), 0) + 2
        if parity[i] % 2:
            raise Refuse("column parity")
    expected = {
        (i, j): c for i in used if selected[i] for j, c in a[i].items() if j >= i and selected[j]
    }
    if gram != expected:
        raise Refuse("Gram certificate")
    b = rhs / scale
    B = 2 * (2 * b).__floor__()
    R = (
        2 * e * sum(c for i in used for j, c in a[i].items() if selected[j])
        + e * e * sum(c for row in a.values() for c in row.values())
        + 4 * (tau + beta) / scale
    )
    if not R < B + 2 - 4 * b:
        raise Refuse("original acceptance parity margin")
    delta = Q(0)
    rows, lo, hi, br = [], [], [], {}
    for i in used:
        if selected[i] and parents[i]:
            br[i] = 2
            delta += 2 * e
    for f, cs in kids.items():
        n = len(cs)
        if not n:
            if selected[f]:
                br[f] = 4
                delta += 4 * e
            continue
        if len(rows) + n + 3 > 6000 or (n + 2) ** 2 > 1_000_000:
            raise Refuse("output budget")
        s = len(selected) + len(lo)
        br[s] = 1
        fs = facets(selected[f], n)
        delta += e * max(alpha + gamma * n for alpha, gamma, _ in fs)
        lo.append(-up(max(Q(nu) + e * (alpha + gamma * n) for alpha, gamma, nu in fs)))
        hi.append(
            up(max(Q(alpha + gamma * n - nu) + e * (alpha + gamma * n) for alpha, gamma, nu in fs))
        )
        for alpha, gamma, nu in fs:
            row = {c: Q(gamma) for c in cs}
            if alpha:
                row[f] = Q(alpha)
            row[s] = Q(-1)
            rows.append((row, Q(nu), "<="))
    if delta >= 2:
        raise Refuse("Delta")
    rows.append((br, Q(B) + delta, "<="))
    if len(rows) > 6000 or sum(len(row) for row, _, _ in rows) > 1_000_000:
        raise Refuse("output budget")
    return rows, lo, hi, delta


def plan(model, deadline):
    from .binary_multilinear_reform import _model_carries_unsupported_state

    if _model_carries_unsupported_state(model) or getattr(model, "_complementarities", ()):
        raise Refuse("unsupported model state")
    budget = Budget(deadline)
    total = 0
    for v in model._variables:
        budget.charge()
        total += v.size
        if total > 1_000_000:
            raise Refuse("variable budget")
    refs, lower, upper, selected = {}, [], [], []
    for v in model._variables:
        for j in range(v.size):
            budget.charge()
            lb, u = float(np.asarray(v.lb).flat[j]), float(np.asarray(v.ub).flat[j])
            binary = v.var_type in (VarType.INTEGER, VarType.BINARY) and lb == 0 and u == 1
            if not binary and not lb == u == 0:
                raise Refuse("requires binaries and fixed zeros")
            if (
                (id(v), j) in refs
                and _pedigree_features.DEEP
                and os.environ.get("DISCOPT_PEDIGREE_DEEP", "1") == "1"
            ):
                raise Refuse("duplicate variable coordinate")
            refs[(id(v), j)] = len(lower)
            lower.append(lb)
            upper.append(u)
            selected.append(binary)
    if model._objective is None:
        raise Refuse("objective required")
    obj = capture(model._objective.expression, refs, budget)
    if any(len(k) > 1 for k in obj):
        raise Refuse("linear objective required")
    objective_magnitude, objective_visits = budget.magnitude, budget.visits
    objective_weight = budget.weight
    captured, quad = [], None
    for c in model._constraints:
        if getattr(c.body, "shape", None) != () or np.ndim(c.rhs) != 0:
            raise Refuse("non-scalar constraint body or side")
        p = capture(c.body, refs, budget)
        if any(len(k) == 2 for k in p):
            if quad is not None or c.sense != "<=":
                raise Refuse("single upper quadratic row required")
            quad = (
                {k: v for k, v in p.items() if k},
                exact(c.rhs) - p.get((), Q(0)),
                exact(c.rhs),
                budget.magnitude,
            )
        else:
            # No unchecked affine premise: certify rounding for integer rows.
            # Native verification snaps selections first; fixed continuous zeros
            # can still move by ABS_TOL. At the rounded point the row residual
            # is integral, so a total allowance below one cannot cross its grid.
            if budget.repeated_linear:
                raise Refuse("repeated linear column")
            side = exact(c.rhs)
            if any(v.denominator != 1 for v in p.values()) or side.denominator != 1:
                raise Refuse("uncertified affine row grid")
            magnitude = budget.magnitude * (1 + exact(1e-6))
            if magnitude > 2**50:
                raise Refuse("affine evaluation range")
            fixed = sum(abs(v) * exact(1e-6) for k, v in p.items() if k and not selected[k[0]])
            slack = exact(1e-6) * max(1, abs(side), magnitude)
            error = Q(16 * budget.visits, 2**52) * magnitude + Q(4 * budget.visits, 2**100)
            if fixed + slack + error >= 1:
                raise Refuse("affine rounding margin")
            captured.append((p, side, c.sense))
    if quad is None:
        raise Refuse("no quadratic row")
    poly, rhs, raw_rhs, magnitude = quad
    # verify_point snaps selections before evaluating original rows (#1380).
    # Thus its 1e-5 integrality window is not a quadratic perturbation.
    # Continuous fixed-zero coordinates retain the 1e-6 box allowance.
    # Use e=1e-6 uniformly (conservative for snapped selections). The row
    # allowance is ABS_TOL * max(1, |rhs|, max_j |J_j| |x_j|), not a sum.
    e = exact(1e-6)
    mag = magnitude * (1 + e) ** 2
    gradients = {}
    for (i, j), c in poly.items():
        gradients[i] = gradients.get(i, Q(0)) + abs(c)
        gradients[j] = gradients.get(j, Q(0)) + abs(c)
    tau = exact(1e-6) * max(1, abs(raw_rhs), abs(rhs), max(gradients.values()) * (1 + e) ** 2)
    beta = Q(16 * budget.visits, 2**52) * mag + Q(4 * budget.visits, 2**100)
    rows, lo, hi, delta = certificate(poly, selected, rhs, e, tau, beta, budget)
    rows.extend(
        ({k[0]: v for k, v in p.items() if k}, side - p.get((), 0), sense)
        for p, side, sense in captured
    )
    return Plan(
        rows,
        lower + lo,
        upper + hi,
        poly,
        captured + [(poly, rhs, "<=")],
        obj,
        model._objective.sense == ObjectiveSense.MAXIMIZE,
        len(lower),
        delta,
        objective_magnitude=objective_magnitude,
        objective_visits=objective_visits,
        objective_weight=objective_weight,
    )


def evaluate(poly, r):
    return sum((v * math.prod(r[i] for i in k) for k, v in poly.items()), Q(0))


def _paid_terms(p):
    """The parts of paid() that depend on the plan only."""
    from discopt.validation.feasibility import ABS_TOL, INT_TOL

    slack = 1 + Q(1, 2**40)
    iota = exact(INT_TOL) * slack
    beta = exact(ABS_TOL) * slack + Q(1, 2**1074)
    flip = -1 if p.maximize else 1
    pos = neg = fixed = Q(0)
    for k, v in p.objective.items():
        if not k:
            continue
        c = v * flip
        if not p.upper[k[0]]:
            fixed += abs(c)
        elif c > 0:
            pos += c
        else:
            neg -= c
    const = p.objective.get((), Q(0)) * flip
    u = Q(1, 2**53)
    count = 2 * p.objective_visits + 16
    if count * u >= Q(1, 8):
        raise Refuse("objective evaluation count")
    # Each term is |c|*|x| <= |c|*(1 + iota); a sum of computed terms in any
    # order is within gamma_count of the exact sum.
    error = count * u / (1 - count * u) * p.objective_magnitude * (1 + iota)
    # Underflow: each operation may also lose an absolute amount below the
    # smallest normal 2^-1022 (also under flush-to-zero), which the constants
    # applied after it scale; objective_weight sums those scales over the
    # expression's nodes. An operand flushed to zero is below 2^-1022 times a
    # factor at most 1 + iota.
    error += 4 * Q(1, 2**1022) * max(p.objective_weight, Q(count))
    return const, pos, neg, iota, beta, fixed, error


def paid(p, lower, terms=None):
    """Transport an exact-point bound to every point the host accepts.

    ``lower`` bounds the minimization objective at every exactly feasible
    rounded point x' (binaries in {0, 1}, fixed columns at 0). A point x the
    host accepts has its binaries within iota = INT_TOL of x' and every column
    within the bound allowance beta = ABS_TOL + BOUND_REL_TOL*|b| of its
    bounds (|b| = 0 for x' = 0 and fixed columns); its rows hold exactly at x'
    (the certificate's parity and affine rounding margins), so f(x') >= lower.
    For c >= 0, c*x >= (1 - iota)*c*x' - beta*c (only the lower bound limits
    x below 0); for c < 0, c*x >= c*x' - iota*|c| (x may lie iota above 0 or
    1). With f(x') - const = P + N = S >= Lambda = lower - const, P in
    [0, pos], N in [-neg, 0] and so P <= S + neg:
        (1 - iota)*P + N - iota*neg >= Lambda - iota*min(pos, max(0, Lambda + neg))
                                       - iota*neg,
    since the left side is S - iota*P, nondecreasing in S. Then
    f(x) >= const + that - beta*(pos + fixed) - (native evaluation error of f
    at x). Returns (paid bound, the allowance), never above ``lower``.
    ``terms`` is a cached ``_paid_terms(p)``."""
    const, pos, neg, iota, beta, fixed, error = terms or _paid_terms(p)
    span = lower - const
    moved = span - iota * min(pos, max(Q(0), span + neg)) - iota * neg
    value = min(const + moved - beta * (pos + fixed) - error, lower)
    return value, lower - value


def backend_incumbent(p, raw, reported, bound):
    """Guards and rounding of a backend incumbent; no row is checked here.

    raw is the *unmodified* incumbent from a fresh backend solve. reported is
    its objective including offset, before snapping or repair. Returns the
    rounding r.
    """
    if bound is None or not all(math.isfinite(x) for x in (reported, bound)):
        raise Refuse("missing bound or cutoff allowance")
    if abs(bound) >= 1e19 or abs(reported) >= 1e15:
        raise Refuse("backend infinity sentinel or objective range")
    if bound > reported:
        # Under the HiGHS premise its dual bound never exceeds its incumbent.
        # A crossing is a contract failure: refuse and report, never cap.
        raise Refuse(f"contract failure: backend bound {bound!r} above incumbent {reported!r}")
    if len(raw) != len(p.lower) + 1 or not np.isfinite(raw).all():
        raise Refuse("missing final incumbent")
    # The sole backend cost is 1 on the final, continuous objective column.
    # No presolve, offset, repair, secondary solve or incumbent import is used.
    if abs(float(raw[-1]) - reported) > 8 * math.ulp(max(1, abs(reported))):
        raise Refuse("reported incumbent differs from cutoff incumbent")
    r = [int(round(x)) if p.upper[i] else 0 for i, x in enumerate(raw[: p.n])]
    if any(not p.lower[i] <= r[i] <= p.upper[i] for i in range(p.n)):
        raise Refuse("original bound")
    return r


def incumbent_objective(p, r, reported):
    """The exact objective z of the rounding r and the readback discrepancy E."""
    z = evaluate(p.objective, r) * (-1 if p.maximize else 1)
    # The actual final discrepancy includes equality, export, evaluation and
    # internal-vs-reported drift; add the readback equality-check allowance.
    E = abs(z - exact(reported)) + exact(8 * math.ulp(max(1, abs(reported))))
    return z, E


def exact_check(p, r):
    """Only exact satisfaction passes; both a violation and ambiguity refuse."""
    for poly, side, sense in p.original_rows:
        v = evaluate(poly, r)
        if (
            (sense == "<=" and v > side)
            or (sense == ">=" and v < side)
            or (sense == "==" and v != side)
        ):
            raise Refuse("original row not exactly satisfied")
    if p.packed_quadratic is not None and not p.packed_quadratic.feasible(r):
        from .pedigree_deep import PointRefusal

        raise PointRefusal(r, p.packed_quadratic.value(r))


def backend_bound(p, z, E, bound, g, terms=None):
    """The paid bound of a backend solve whose incumbent rounds to z.

    HiGHS prunes a node once its bound reaches the incumbent less its cutoff
    allowance g, so the search proves the smaller of its open-node bound and
    that pruning threshold, transported to exact objective units: the
    incumbent is at least z - E. The argument does not use whether the
    rounding passes exact_check. Returns paid()'s (bound, allowance).
    """
    if not math.isfinite(g):
        raise Refuse("missing bound or cutoff allowance")
    return paid(p, min(exact(bound), z - E - exact(g)), terms)


def final_check(p, raw, reported, bound, g):
    """The final incumbent, checked exactly, with its paid bound."""
    if bound is None or not all(math.isfinite(x) for x in (reported, bound, g)):
        raise Refuse("missing bound or cutoff allowance")
    r = backend_incumbent(p, raw, reported, bound)
    exact_check(p, r)
    # After the row check, as on main: a reported value that the exact
    # discrepancy cannot represent never hides a priceable failing point.
    z, E = incumbent_objective(p, r, reported)
    L, A = backend_bound(p, z, E, bound, g)
    if L > z:
        raise Refuse("contract failure: paid bound above the checked incumbent")
    return np.asarray(r, dtype=float), z, L, E, A


def paid_gap_closed(z, L, options):
    """The host's completion test on the published pair (z, outward L).

    The outward export can widen the internal gap z - L, so the test runs on
    the floats the result publishes.
    """
    from discopt.solver import _gap_values_converged, _resolve_abs_gap_tolerance

    absolute = _resolve_abs_gap_tolerance(options.get("abs_gap_tolerance"))
    relative = float(options.get("gap_tolerance", 1e-4))
    return _gap_values_converged(float(z), -up(-L), relative, absolute)


def _cutoff_allowance(lowz, highz):
    return up(exact(1e-6) + exact(16 * math.ulp(max(1.0, abs(float(lowz)), abs(float(highz))))))


def attempt(model, p, options, deadline):
    """One cold HiGHS solve with an explicit continuous objective column.

    Presolve and restarts are off: objective-integrality pruning and objective
    offsets cannot change its space. All gap allowances are zero. In HiGHS
    1.15.1 computeNewUpperLimit's continuous branch lowers the incumbent by
    at most feastol or one ulp. This same threshold covers reduced-cost fixing,
    objective propagation, cutoff conflicts and objective-limited LP solves.
    """
    import highspy

    from discopt.solvers.lp_milp_highs import StdForm, _pass_model

    if p.packed_quadratic is not None:
        p.deep_budget.charge()
    binary64_evaluation(model)
    h = highspy.Highs()
    if h.version() != "1.15.1":
        raise Refuse("uncertified HiGHS cutoff adapter version")
    n = len(p.lower)
    objective = {k[0]: v * (-1 if p.maximize else 1) for k, v in p.objective.items() if k}
    const = p.objective.get((), Q(0)) * (-1 if p.maximize else 1)
    # z - m*x = c, exactly stored; refuse nonrepresentable coefficients.
    objrow = {i: -v for i, v in objective.items()}
    objrow[n] = Q(1)
    rows = p.rows + [(objrow, const, "==")]
    lowz = const + sum(min(Q(0), v) for v in objective.values())
    highz = const + sum(max(Q(0), v) for v in objective.values())
    if max(abs(lowz), abs(highz)) >= 10**15:
        raise Refuse("objective readback range")
    rr, cc, dd, rl, ru = [], [], [], [], []
    for row, rhs, sense in rows:
        if p.packed_quadratic is not None:
            p.deep_budget.charge(4 * len(row) + 1)
        largest = max([abs(v) for v in row.values()] + [Q(1)])
        scale = Q(1, 2 ** math.frexp(float(largest))[1])
        for i, v in row.items():
            val = float(v * scale)
            if Q(val) != v * scale or abs(val) <= 1e-12:
                raise Refuse("inexact or tiny row coefficient")
            rr.append(len(rl))
            cc.append(i)
            dd.append(val)
        side = rhs * scale
        if sense == "==" and Q(float(side)) != side:
            raise Refuse("inexact equality side")
        rl.append(-math.inf if sense == "<=" else -up(-side))
        ru.append(math.inf if sense == ">=" else up(side))
    costs = np.zeros(n + 1)
    costs[-1] = 1
    sf = StdForm.from_arrays(
        costs,
        sp.csc_matrix((dd, (rr, cc)), shape=(len(rows), n + 1)),
        np.zeros(len(rows)),
        p.lower + [-up(-lowz)],
        p.upper + [up(highz)],
        int_idx=[i for i in range(p.n) if p.upper[i] == 1],
    )
    for k, v in [
        ("output_flag", False),
        ("threads", 1),
        ("presolve", "off"),
        ("mip_allow_restart", False),
        ("mip_rel_gap", 0.0),
        ("mip_abs_gap", 0.0),
        ("mip_feasibility_tolerance", 1e-6),
        ("random_seed", 0),
        ("time_limit", max(0.0, deadline - time.perf_counter())),
    ]:
        if h.setOptionValue(k, v) != highspy.HighsStatus.kOk:
            raise Refuse("backend option")
    _, why = _pass_model(h, highspy, sf, True, row_bounds=(np.array(rl), np.array(ru)))
    if why:
        raise Refuse(why)
    if "max_nodes" in options:
        if (
            h.setOptionValue("mip_max_nodes", min(int(options["max_nodes"]), 2**31 - 1))
            != highspy.HighsStatus.kOk
        ):
            raise Refuse("backend node limit")
    if p.packed_quadratic is not None:
        g = _cutoff_allowance(lowz, highz)
        from .pedigree_deep import install_checked_gap_stop

        install_checked_gap_stop(h, p, options, g)
    if h.run() == highspy.HighsStatus.kError:
        raise Refuse("backend error")
    if h.getModelStatus() not in (
        highspy.HighsModelStatus.kOptimal,
        highspy.HighsModelStatus.kTimeLimit,
        highspy.HighsModelStatus.kIterationLimit,
        highspy.HighsModelStatus.kSolutionLimit,
        highspy.HighsModelStatus.kInterrupt,
    ):
        raise Refuse("backend did not produce an ordinary bounded search result")
    info, sol = h.getInfo(), h.getSolution()
    carry = getattr(p, "deep_carry", None)
    if carry is not None:
        carry.nodes = int(info.mip_node_count)
    if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible:
        raise Unfinished("no final feasible backend incumbent")
    if p.packed_quadratic is None:
        g = _cutoff_allowance(lowz, highz)
    final = (
        np.asarray(sol.col_value),
        float(info.objective_function_value),
        float(info.mip_dual_bound),
        g,
    )
    try:
        if carry is None:
            r, z, L, E, A = final_check(p, *final)
        else:
            r, z, L, E, A = carry.close_round(p, options, *final)
    except Refuse:
        if p.packed_quadratic is not None:
            h.clear()  # release a failed cold solve before a pricing round
        raise
    stopped = (
        "node_limit"
        if h.getModelStatus() == highspy.HighsModelStatus.kIterationLimit
        and "max_nodes" in options
        and info.mip_node_count >= options["max_nodes"]
        else stop_reason(h.getModelStatus())
    )
    return publish(model, p, options, r, z, L, E, A, g, int(info.mip_node_count), stopped)


def publish(model, p, options, r, z, L, E, A, g, nodes, stopped):
    """The result for a checked point r (objective z) and paid bound L.

    stopped is the termination when the gap is open.
    """
    from discopt.solver import _unpack_solution
    from discopt.solvers._gap import reported_gap

    zf, lf = float(z), -up(-L)
    if abs(lf) >= 1e15:
        raise Refuse("paid bound outside the result's objective range")
    # Use at return (numerical-safety chapter): the bound is installed only in
    # this returned result and never prunes, so it covers the points the
    # original-model verifier accepts. Run that check on the returned point
    # and compare its native and published values with the bound.
    from discopt.validation.feasibility import verify_point

    flip = -1 if p.maximize else 1
    verdict = verify_point(model, r, with_objective=True)
    if not verdict.ok or verdict.objective is None or not math.isfinite(verdict.objective):
        raise Refuse("returned point fails the original-model check")
    binary64_evaluation(model)  # again: the check may have loaded or built one
    if min(flip * float(verdict.objective), zf) < lf:
        raise Refuse("contract failure: returned point below the paid bound")
    from discopt.solvers._publication import record_feature_bound

    stats = {
        "pedigree/E_m": up(E),
        "pedigree/g": g,
        "pedigree/Delta": up(p.delta),
        "pedigree/allowance": up(A),
    }
    if os.environ.get("DISCOPT_PEDIGREE_GRID", "0") == "1":
        from .pedigree_grid import optimum

        # paid() returned L = lower - A, so L + A is backend_bound's lower.
        proved = optimum(model, p, options, r, z, L + A)
        if proved is not None:
            objective, bound, grid = proved
            record_feature_bound("pedigree-grid", bound, model)
            return SolveResult(
                status="optimal",
                objective=objective,
                bound=bound,
                gap=reported_gap(objective, bound),
                x=_unpack_solution(model, r),
                gap_certified=True,
                bound_valid=True,
                bound_source="bnb_tree",
                node_count=nodes,
                solver_stats={**stats, **grid},
                algorithm_route="pedigree-lifting: optimal within objective-comparison precision",
                termination="gap",
            )
    gap = reported_gap(zf, lf)
    # The host's validator, which prepare() already applied (None: default).
    done = paid_gap_closed(z, L, options)
    record_feature_bound("pedigree-lifting", flip * lf, model)
    return SolveResult(
        status="optimal" if done else "feasible",
        objective=flip * zf,
        bound=flip * lf,
        gap=gap,
        x=_unpack_solution(model, r),
        gap_certified=done,
        bound_valid=True,
        bound_source="bnb_tree",
        node_count=nodes,
        solver_stats=stats,
        algorithm_route="pedigree-lifting: final checked HiGHS MILP",
        termination="gap" if done else stopped,
    )


def _possible_domains(model):
    """Cheap necessary screen, before opening an attempted-solve budget."""
    if not isinstance(model, Model):
        return False
    total = 0
    for v in model._variables:
        if not isinstance(v, Variable):
            return False
        total += v.size
        if total > 1_000_000:
            return False
        lb, ub = np.asarray(v.lb), np.asarray(v.ub)
        binary = v.var_type in (VarType.BINARY, VarType.INTEGER)
        if not np.all((lb == 0) & ((ub == 0) | (binary & (ub == 1)))):
            return False
    return True


def _marker(applicable, acted, elapsed):
    # Keep machine-readable JSON stdout clean; the harness captures both streams.
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") != "1":
        return
    print(
        f"[feature] name=pedigree-lifting applicable={int(applicable)} "
        f"acted={int(acted)} seconds={elapsed:.9f}",
        file=sys.stderr,
    )


def stop_reason(status):
    """The backend stop reason is independent of the corrected gap."""
    import highspy

    return {
        highspy.HighsModelStatus.kOptimal: "unresolved",
        highspy.HighsModelStatus.kTimeLimit: "time_limit",
        highspy.HighsModelStatus.kIterationLimit: "iteration_limit",
        highspy.HighsModelStatus.kSolutionLimit: "solution_limit",
        highspy.HighsModelStatus.kInterrupt: "interrupted",
    }[status]


def binary64_evaluation(model=None):
    """Refuse unless the host's evaluators work in binary64 (see binary64)."""
    from discopt._relax import binary64

    reason = binary64.problem(model)
    if reason is not None:
        raise Refuse(reason)


def resolved_options(opts, explicit, limit):
    """attempt() options with both gap tolerances resolved once, to builtin
    floats, by the host's own validators, which raise as the ordinary solve
    would for an invalid value.

    Called only after a model is admitted. An explicit node limit is kept; the
    ordinary solver's default node count is not transferable."""
    from discopt.solver import _resolve_abs_gap_tolerance, _validate_solve_budgets

    absolute = float(_resolve_abs_gap_tolerance(opts.get("abs_gap_tolerance")))
    relative = float(opts.get("gap_tolerance", 1e-4))
    _validate_solve_budgets(relative, limit)
    options = {k: v for k, v in opts.items() if k != "max_nodes" or k in explicit}
    options.update(abs_gap_tolerance=absolute, gap_tolerance=relative)
    return options


def resolved_arguments(signature, args, kwargs, options):
    """args and kwargs with the resolved tolerances in place of the caller's
    values, so a fall-through solve sees exactly what the feature validated."""
    names = list(signature.parameters)
    for name in ("abs_gap_tolerance", "gap_tolerance"):
        if name in kwargs and kwargs[name] is None:
            continue  # None keeps each route's own default
        if name in kwargs:
            kwargs = {**kwargs, name: options[name]}
        elif (
            name in names and names.index(name) < len(args) and args[names.index(name)] is not None
        ):
            i = names.index(name)
            args = (*args[:i], options[name], *args[i + 1 :])
    return args, kwargs


def prepare(signature, args, kwargs):
    """Return (result or None, args, kwargs), before the ordinary solve starts.

    Called from an existing timing layer, never left on an ordinary solve's
    stack. No model mutation, result/bound transfer or ordinary-solve call here.
    """
    t0 = time.perf_counter()
    bound = signature.bind(*args, **kwargs)
    # Keep explicit options separate: in particular, a default branch-and-bound
    # node limit is not a request for the same number of HiGHS nodes.
    explicit = dict(bound.arguments)
    bound.apply_defaults()
    opts = bound.arguments
    model = opts["model"]
    limit = float(opts.get("time_limit", 3600))
    deadline = t0 + limit
    applicable = acted = False
    incompatible = (
        "solver",
        "warm_start",
        "initial_point",
        "lazy_constraints",
        "incumbent_callback",
        "node_callback",
        "cut_callback",
        "highs_options",
        "decomposition",
    )
    if any(opts.get(k) is not None for k in incompatible) or not _possible_domains(model):
        _marker(False, False, time.perf_counter() - t0)
        return None, args, kwargs
    try:
        p = plan(model, deadline)
        options = resolved_options(opts, explicit, limit)
        applicable = True
        result = attempt(model, p, options, deadline)
        acted = True
    except Refuse as exc:
        result = None
        reason = str(exc)
    elapsed = time.perf_counter() - t0
    _marker(applicable, acted, elapsed)
    if result is not None:
        result.wall_time = elapsed
        return result, args, kwargs
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1" or reason.startswith(
        "contract failure"
    ):
        # A contract failure is reported whether or not markers are on.
        print(f"[pedigree-lifting] refused: {reason}", file=sys.stderr)
    if not applicable:
        return None, args, kwargs
    args, kwargs = resolved_arguments(signature, args, kwargs, options)
    remaining = max(0.0, limit - elapsed)
    if len(args) > 1:
        args = (args[0], remaining, *args[2:])
    else:
        kwargs = {**kwargs, "time_limit": remaining}
    return None, args, kwargs
