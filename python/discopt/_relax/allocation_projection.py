"""Certified paid root prices for private continuous quadratic allocation.

The LP supplies prices only. Each published floor is recomputed from scalar
conjugates with exact stored fractions and outward dyadic rounding. This stage
never changes a constraint, an incumbent, or an optimality status.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib.util
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from fractions import Fraction as Q

import numpy as np

from discopt.constants import DEFAULT_VARIABLE_BOUND
from discopt.modeling.core import Constraint, Model, ObjectiveSense, Variable, VarType

from .rotated_cone import _Decline as _Decline
from .rotated_cone import _poly, _Work

# Snapshot optional availability once. A later sys.modules/env change cannot
# silently change the selected ordinary route or install another solve wrapper.
try:
    HIGHSPY_AVAILABLE = importlib.util.find_spec("highspy") is not None
except (ImportError, ValueError):
    HIGHSPY_AVAILABLE = False

_logger = logging.getLogger(__name__)

MAX_BITS = 4096
GATE_WORK = 2_000_000
ROOT_WORK = 40_000_000
MAX_BYTES = 128 * 1024 * 1024
MAX_ROUNDS = 32
_EPS = Q(1, 2**52)
# Cover native gradual underflow and flush-to-zero in an evaluator worker.
_TINY = Q(1, 2**1022)
_PENDING = "_allocation_projection_pending"
_ACTIVE = contextvars.ContextVar("allocation_projection_root", default=None)


class Refuse(Exception):
    """An uncertified attempt leaves its caller and budgets unchanged."""


class GateWork(_Work):
    def __init__(self, deadline):
        super().__init__()
        self.deadline = deadline

    def spend(self, count=1):
        if time.perf_counter() >= self.deadline:
            raise Refuse("recognition deadline")
        super().spend(count)


class Budget:
    def __init__(self, deadline, units=ROOT_WORK):
        self.deadline, self.left = deadline, units

    def spend(self, units=1, value=None):
        self.left -= units
        if self.left < 0 or time.perf_counter() >= self.deadline:
            raise Refuse("root budget")
        if value is not None:
            bits = max(value.numerator.bit_length(), value.denominator.bit_length())
            self.left -= bits // 64
            if bits > MAX_BITS:
                raise Refuse("certificate bit limit")


def outward(value, upward):
    result = float(value)
    if not math.isfinite(result):
        raise Refuse("nonfinite certificate")
    if (Q(result) < value) if upward else (Q(result) > value):
        result = math.nextafter(result, math.inf if upward else -math.inf)
    if not math.isfinite(result):
        raise Refuse("unrepresentable certificate")
    return result


def _upper(value):
    return Q(outward(value, True))


def _lower(value):
    return Q(outward(value, False))


def sqrt_upper(value):
    """A rational enclosure, independent of the platform's libm sqrt."""
    if value < 0:
        raise Refuse("negative square root")
    numerator = value.numerator << 160
    root = math.isqrt(numerator // value.denominator)
    if root * root * value.denominator < numerator:
        root += 1
    return Q(root, 2**80)


def _gamma(operations):
    g = 16 * (operations + 1) * _EPS
    if g >= Q(1, 2):
        raise Refuse("evaluation envelope")
    return g


@dataclass(frozen=True)
class Arc:
    selector: int
    weight: Q
    cap: Q
    upper: Q | None
    price: Q
    h: Q | None
    k: Q | None
    link_ops: int
    cone_ops: int
    # Source columns of the flow and of its cone carrier (None for a square cost).
    flow: int = -1
    carrier: int | None = None


@dataclass(frozen=True)
class Block:
    demand: Q
    arcs: tuple[Arc, ...]
    operations: int


@dataclass(frozen=True)
class Plan:
    fees: tuple[Q, ...]
    constant: Q
    blocks: tuple[Block, ...]
    objective_ops: int
    signature: tuple
    # Source columns of the openings, in the order of ``fees``.
    selectors: tuple[int, ...] = ()


def signature(model):
    """Source identity after the solve owner has restored its source model."""
    from discopt._evaluator_cache import solution_state_fingerprint

    try:
        return (
            solution_state_fingerprint(model),
            tuple(v.var_type for v in model._variables),
            tuple((c.sense, float(c.rhs)) for c in model._constraints),
        )
    except Exception as exc:
        _logger.debug("allocation source fingerprint refused: %s", exc)
        return None


def recognize(model, deadline):
    if not isinstance(model, Model) or model._objective is None:
        raise Refuse("missing scalar objective")
    if model._objective.sense != ObjectiveSense.MINIMIZE or model._has_builder_only_rows():
        raise Refuse("source ownership")
    variables = model._variables
    work = GateWork(deadline)
    work.spend(len(variables) + len(model._constraints))
    binary = []
    continuous = set()
    for i, v in enumerate(variables):
        if not isinstance(v, Variable) or v.shape != () or time.perf_counter() >= deadline:
            raise Refuse("scalar gate budget")
        if v.var_type == VarType.CONTINUOUS:
            if float(v.lb) != 0 or math.isnan(float(v.ub)) or float(v.ub) <= 0:
                raise Refuse("flow/carrier lower bound")
            continuous.add(i)
        elif (
            v.var_type in (VarType.BINARY, VarType.INTEGER)
            and float(v.lb) == 0
            and float(v.ub) == 1
        ):
            binary.append(i)
        else:
            raise Refuse("binary domains")
    if not binary or not continuous:
        raise Refuse("no recourse")
    positions = {id(v): i for i, v in enumerate(variables)}
    bset = set(binary)
    bpos = {i: k for k, i in enumerate(binary)}

    def parse(expr):
        if time.perf_counter() >= deadline:
            raise Refuse("recognition deadline")
        before = work.left
        counts = {}
        p = _poly(expr, positions, work, counts=counts, strict=True)
        if any(n != 1 for n in counts.values()) or set(p) != set(counts):
            raise Refuse("duplicate or cancelled terms")
        return p, before - work.left

    objective, obj_ops = parse(model._objective_expression())
    fees = tuple(objective.get((i,), Q(0)) for i in binary)
    square_cost = {}
    for key, value in objective.items():
        if len(key) == 2:
            if key[0] != key[1] or key[0] in bset or value <= 0:
                raise Refuse("positive diagonal objective")
            square_cost[key[0]] = value
        elif len(key) > 2:
            raise Refuse("objective grammar")
    links, cones, demands = {}, {}, []
    occurrences = {i: 0 for i in continuous}
    for constraint in model._constraints:
        if (
            not isinstance(constraint, Constraint)
            or not isinstance(constraint.rhs, (int, float, np.floating, np.integer))
            or not math.isfinite(float(constraint.rhs))
            or float(constraint.rhs) != 0
        ):
            raise Refuse("zero-sided scalar source row")
        p, ops = parse(constraint.body)
        p[()] = p.get((), Q(0)) - Q(float(constraint.rhs))
        p = {key: value for key, value in p.items() if value}
        for i in {i for key in p for i in key if i in continuous}:
            occurrences[i] += 1
        orientation = constraint.sense
        if orientation == ">=":
            p = {key: -value for key, value in p.items()}
            orientation = "<="
        nonlin = [key for key in p if len(key) > 1]
        if nonlin:
            if orientation != "<=" or len(p) != 2:
                raise Refuse("private cone grammar")
            squares = [(key[0], p[key]) for key in nonlin if key[0] == key[1] and p[key] > 0]
            products = [(key, p[key]) for key in nonlin if key[0] != key[1] and p[key] < 0]
            if len(squares) != 1 or len(products) != 1:
                raise Refuse("cone monomials")
            x, h = squares[0]
            pair, negative = products[0]
            selectors = [i for i in pair if i in bset]
            carriers = [i for i in pair if i in continuous]
            if len(selectors) != 1 or len(carriers) != 1 or x not in continuous or x in cones:
                raise Refuse("cone roles")
            y, t = selectors[0], carriers[0]
            c = objective.get((t,), Q(0))
            if t == x or c <= 0 or float(variables[t].ub) < DEFAULT_VARIABLE_BOUND:
                raise Refuse("private continuous unbounded carrier")
            cones[x] = (y, t, h, -negative, c, ops)
        elif orientation == "==" and p.get((), Q(0)) < 0:
            row = {key[0]: value for key, value in p.items() if key}
            if not row or any(i not in continuous or a <= 0 for i, a in row.items()):
                raise Refuse("positive demand")
            demands.append((-p[()], row, ops))
        elif orientation == "<=" and () not in p and len(p) == 2:
            flows = [
                (key[0], value) for key, value in p.items() if key[0] in continuous and value > 0
            ]
            selectors = [
                (key[0], value) for key, value in p.items() if key[0] in bset and value < 0
            ]
            if len(flows) != 1 or len(selectors) != 1:
                if all(key[0] in bset for key in p):
                    continue
                raise Refuse("on/off link")
            x, alpha = flows[0]
            y, negbeta = selectors[0]
            if x in links:
                raise Refuse("repeated link")
            links[x] = (y, alpha, -negbeta, ops)
        elif all(len(key) <= 1 and (not key or key[0] in bset) for key in p):
            continue  # opening-only rows may be omitted from a lower model
        else:
            raise Refuse("coupled recourse")
    if not demands:
        raise Refuse("no private demand blocks")
    owned, carriers, blocks = set(), set(), []
    for d, row, ops in demands:
        arcs = []
        for x, a in row.items():
            if x in owned or x not in links:
                raise Refuse("private demand occurrence")
            y, alpha, beta, link_ops = links[x]
            # A nonunit scaling is part of the stored source row; retain it for
            # its acceptance allowance instead of treating the normalized row as source.
            cap = beta / alpha
            ub = float(variables[x].ub)
            own = Q(ub) if math.isfinite(ub) and ub < DEFAULT_VARIABLE_BOUND else None
            if own is not None and own <= 0:
                raise Refuse("positive cap")
            t = None
            if x in cones:
                yy, t, h, k, c, cone_ops = cones[x]
                if yy != y or t in carriers or occurrences[t] != 1 or occurrences[x] != 3:
                    raise Refuse("private matching cone")
                if x in square_cost or objective.get((x,), 0):
                    raise Refuse("double flow cost")
                carriers.add(t)
            else:
                if x not in square_cost or occurrences[x] != 2 or objective.get((x,), 0):
                    raise Refuse("private square cost")
                h = k = None
                c, cone_ops = square_cost[x], 0
            # Store the exact source link coefficient separately in the plan's
            # bound data; beta/alpha alone is insufficient for scaled row tolerances.
            arcs.append(Arc(bpos[y], a, cap, own, c, h, k, link_ops, cone_ops, x, t))
            owned.add(x)
        if sum(a.weight * min(a.cap, a.upper or a.cap) for a in arcs) < d:
            raise Refuse("all-open infeasible")
        blocks.append(Block(d, tuple(arcs), ops))
    if (
        owned | carriers != continuous
        or set(links) != owned
        or set(cones) - owned
        or set(square_cost) - owned
    ):
        raise Refuse("unowned variable/cost")
    allowed = (
        {()}
        | {(i,) for i in binary}
        | {(i,) for i in carriers}
        | {(i, i) for i in owned - set(cones)}
    )
    if set(objective) - allowed:
        raise Refuse("extra objective use")
    # Scaled links need a dedicated absolute-residual conversion. The first
    # implementation supports the canonical unit flow coefficient; this is a
    # structural representation condition, not a test on instance size or names.
    if any(v[1] != 1 for v in links.values()):
        raise Refuse("scaled source link")
    source = signature(model)
    if source is None:
        raise Refuse("source fingerprint")
    return Plan(fees, objective.get((), Q(0)), tuple(blocks), obj_ops, source, tuple(binary))


@dataclass(frozen=True)
class StateArc:
    selector: int
    weight: Q
    coefficient: Q
    upper: tuple[Q, Q]
    selector_upper: tuple[Q, Q]
    threshold: tuple[Q, Q] | None
    carrier_loss: Q


@dataclass(frozen=True)
class PaidBlock:
    demand: Q
    arcs: tuple[StateArc, ...]


@dataclass(frozen=True)
class Paid:
    constant: Q
    fees: tuple[Q, ...]
    blocks: tuple[PaidBlock, ...]
    cover: bool


def _link_caps(arc, selector_upper, rho, scaled):
    # All active checks allow at most rho OR a relative native scale. Absorb
    # the x-dependent part of both evaluation and scale errors on the left.
    g = _gamma(arc.link_ops)
    g += scaled * (1 + g)
    if g >= 1:
        raise Refuse("link evaluation envelope")
    error = 16 * (arc.link_ops + 1) * _TINY * max(Q(1), arc.cap) * 2
    return tuple(_upper((arc.cap * (1 + g) * v + rho + g + error) / (1 - g))
                 for v in selector_upper)


def _native_environment():
    from discopt._relax.integer_quadratic import _libm_premise
    from discopt._tape_nlp_evaluator import tape_backend_requested

    return tape_backend_requested() and os.environ.get("DISCOPT_NLP_EVAL", "tape") == "tape" and _libm_premise()


def pay(plan, budget):
    from discopt import solver
    from discopt.validation import feasibility as vf

    rho, eta, nu = (
        Q(solver._SOURCE_ROW_TOL),
        Q(solver._TREE_INTEGRALITY_TOL),
        Q(solver._SOURCE_BOX_TOL),
    )
    if not (0 < rho <= Q(1e-4) and 0 < eta < Q(1, 2) and 0 < nu <= Q(1e-6)):
        raise Refuse("source acceptance profile")
    if vf.ABS_TOL != 1e-6 or vf.BOUND_REL_TOL != 1e-4 or vf.INT_TOL > float(eta):
        raise Refuse("ordinary acceptance profile")
    if not _native_environment():
        raise Refuse("native binary64 environment")
    scaled = Q(vf.ABS_TOL)
    # Acquisition precedes route ownership. Ordinary validation can allow a
    # relative upper-box margin even if a cone rewrite later refuses. Pay that
    # wider band for every encoding; integrality is its tighter upper limit.
    yl = (-min(nu, eta), 1 - eta)
    yu = (eta, 1 + eta)
    go = _gamma(plan.objective_ops)
    phi0 = tuple(min(f * yl[0], f * yu[0]) for f in plan.fees)
    phi1 = tuple(min(f * yl[1], f * yu[1]) for f in plan.fees)
    magnitude = abs(plan.constant) + sum(abs(f) * max(abs(yl[0]), abs(yu[1])) for f in plan.fees)
    magnitude += 2 * nu * sum(a.price for b in plan.blocks for a in b.arcs if a.h is not None)
    # A canonical term has at most one nonunit constant and two variables.
    # Underflow before a later multiplication pays that multiplication too.
    X = max(Q(1), *(_link_caps(a, yu, rho, scaled)[1]
                   for b in plan.blocks for a in b.arcs))
    A = max(Q(1), abs(plan.constant), *(abs(f) for f in plan.fees),
            *(a.price for b in plan.blocks for a in b.arcs))
    objective_underflow = 16 * (plan.objective_ops + 1) * _TINY * A * X * X
    carriers = sum(a.h is not None for b in plan.blocks for a in b.arcs)
    constant = (plan.constant - go * magnitude - objective_underflow * (1 + 2 * nu * carriers)
                + sum(phi0))
    blocks = []
    cover = False
    for block in plan.blocks:
        budget.spend()
        arcs = []
        for a in block.arcs:
            budget.spend(1, a.price)
            caps = _link_caps(a, yu, rho, scaled)
            if a.upper is not None:
                # The declared flow lower bound is zero. Use a conservative
                # upper-box margin for the plain validation path too.
                ub = np.float64(float(a.upper))
                own = Q(
                    math.nextafter(
                        float(
                            ub + (np.float64(vf.ABS_TOL) + np.float64(vf.BOUND_REL_TOL) * abs(ub))
                        ),
                        math.inf,
                    )
                )
                caps = tuple(min(v, own) for v in caps)
            price = a.price * (1 - go)
            if price <= 0:
                raise Refuse("objective slope")
            threshold = None
            selector_upper = yu
            if a.h is not None:
                price -= objective_underflow
                if price <= 0:
                    raise Refuse("underflow dominates carrier price")
                gc = _gamma(a.cone_ops)
                gc += scaled * (1 + gc)
                if 2 * gc >= 1:
                    raise Refuse("cone evaluation envelope")
                X = max(Q(1), nu, *caps)
                # E bounds the constant and |t| coefficients of native
                # underflow error, including AD scale computation. T=t+nu>=0.
                E = 16 * (a.cone_ops + 1) * _TINY * max(Q(1), a.h, a.k) * X * X
                selector_upper = tuple(_upper(v * (1 + gc) + E / a.k) for v in yu)
                threshold = tuple(
                    _upper((rho + gc + E + nu * (gc * a.k * v + E - a.k * lo))
                           / ((1 - 2 * gc) * a.h))
                    for lo, v in zip(yl, yu)
                )
                price = price * (1 - 2 * gc) * a.h / a.k
            arcs.append(
                StateArc(
                    a.selector,
                    a.weight,
                    price,
                    caps,
                    selector_upper,
                    threshold,
                    (a.price * (1 - go) - objective_underflow) * nu if a.h is not None else Q(0),
                )
            )
        gd = _gamma(block.operations)
        bound = sum(a.weight * max(nu, *a.upper) for a in arcs)
        scale = max(Q(1), abs(block.demand), *(a.weight * max(nu, *a.upper) for a in arcs))
        row_allowance = max(rho, scaled * (1 + gd) * scale,
                            Q(1e-6) + Q(1e-9) * (1 + gd) * bound)
        delta = (
            row_allowance
            + 4 * gd * (1 + abs(block.demand) + bound)
            + 16 * (block.operations + 1) * _TINY
            * max(Q(1), *(a.weight for a in arcs))
            * max(Q(1), *(max(nu, *a.upper) for a in arcs))
        )
        demand = _lower(block.demand - delta)
        cover |= sum(a.weight * a.upper[0] for a in arcs) < demand
        blocks.append(PaidBlock(demand, tuple(arcs)))
    return Paid(constant, tuple(b - a for a, b in zip(phi0, phi1)), tuple(blocks), cover)


def conjugate(arc, state, price, budget):
    budget.spend(1, price)
    r = price * arc.weight
    U, c = arc.upper[state], arc.coefficient
    if arc.threshold is None:
        v = min(U, r / (2 * c))
        value = r * v - c * v * v
    else:
        G, Y = arc.threshold[state], arc.selector_upper[state]
        if U * U <= G:
            value = r * U + arc.carrier_loss
        else:
            vstat = r * Y / (2 * c)
            if G <= 0 or vstat * vstat >= G:
                v = min(U, vstat)
                value = r * v - c * (v * v - G) / Y + arc.carrier_loss
            else:
                value = r * sqrt_upper(G) + arc.carrier_loss
    budget.spend(1, value)
    return _upper(value)


def certify(paid, prices, budget):
    """One completed certificate and its affine customer supports."""
    if len(prices) != len(paid.blocks):
        raise Refuse("price dimension")
    K, r, rows = paid.constant, list(paid.fees), []
    for block, raw in zip(paid.blocks, prices):
        if not math.isfinite(float(raw)) or raw < 0:
            raise Refuse("finite nonnegative price")
        price = Q(float(raw))
        k = _lower(price * block.demand)
        beta = [Q(0)] * len(r)
        for a in block.arcs:
            h0 = conjugate(a, 0, price, budget)
            h1 = conjugate(a, 1, price, budget)
            k -= h0
            beta[a.selector] += h0 - h1
        K += k
        r = [v + w for v, w in zip(r, beta)]
        budget.spend(len(r), K)
        rows.append((k, tuple(beta)))
    value = K + sum(min(Q(0), v) for v in r)
    if paid.cover and min(r) >= 0:
        value += min(r)
    budget.spend(len(r), value)
    return outward(value, False), rows


def _prices(paid, point, budget):
    """Paid-model water filling; prices themselves are untrusted proposals."""
    out = []
    for block in paid.blocks:
        budget.spend(len(block.arcs))
        weights = np.array([float(a.weight) for a in block.arcs])
        z = np.array([point[a.selector] for a in block.arcs])
        U = np.array([list(map(float, a.upper)) for a in block.arcs])
        q = np.array([float(a.coefficient) for a in block.arcs])
        Y = np.array([list(map(float, a.selector_upper)) for a in block.arcs])
        cone = np.array([a.threshold is not None for a in block.arcs])
        G = np.array(
            [
                list(map(float, a.threshold)) if a.threshold is not None else [0, 0]
                for a in block.arcs
            ]
        )
        if not np.isfinite(U).all() or not np.isfinite(q).all() or (q <= 0).any():
            raise Refuse("price scaling")
        den = np.where(cone[:, None], Y, 1.0)
        flat = np.where(cone[:, None], np.sqrt(np.maximum(0, G)), 0.0)
        high = float(np.max(np.where(U > flat, 2 * q[:, None] * U / den / weights[:, None], 0)))
        if not math.isfinite(high):
            raise Refuse("price range")
        lo = 0.0
        for _ in range(42):
            budget.spend(0)
            mid = (lo + high) / 2
            v = np.minimum(U, np.maximum(flat, mid * weights[:, None] * den / (2 * q[:, None])))
            served = float(np.sum(weights * ((1 - z) * v[:, 0] + z * v[:, 1])))
            if served < float(block.demand):
                lo = mid
            else:
                high = mid
        out.append(high)
    return out


def _lp_point(paid, bank, deadline):
    """A bounded single-threaded LP proposal. Its status is not a proof."""
    from scipy.sparse import csr_matrix

    from discopt.solvers.lp_milp_highs import require_highspy

    hs = require_highspy()
    h = hs.Highs()
    for key, value in [
        ("output_flag", False),
        ("threads", 1),
        ("parallel", "off"),
        ("time_limit", max(0.001, deadline - time.perf_counter())),
    ]:
        if h.setOptionValue(key, value) != hs.HighsStatus.kOk:
            return None
    F, J = len(paid.fees), len(paid.blocks)
    rows, rhs = [], []
    if paid.cover:
        rows.append([-1.0] * F + [0.0] * J)
        rhs.append(-1.0)
    for block in paid.blocks:
        if time.perf_counter() >= deadline:
            return None
        row = np.zeros(F + J)
        for a in block.arcs:
            row[a.selector] -= float(a.weight * (a.upper[1] - a.upper[0]))
        rows.append(row)
        rhs.append(float(sum(a.weight * a.upper[0] for a in block.arcs) - block.demand))
    for j, k, beta in bank:
        if time.perf_counter() >= deadline:
            return None
        row = np.zeros(F + J)
        row[:F] = list(map(float, beta))
        row[F + j] = -1
        rows.append(row)
        rhs.append(-float(k))
    A = csr_matrix(rows)
    if A.data.nbytes + A.indices.nbytes + A.indptr.nbytes > MAX_BYTES:
        raise Refuse("LP storage")
    lp = hs.HighsLp()
    lp.num_col_ = F + J
    lp.num_row_ = len(rows)
    lp.col_cost_ = np.r_[list(map(float, paid.fees)), np.ones(J)]
    lp.col_lower_ = np.r_[
        np.zeros(F), [-float(sum(a.carrier_loss for a in b.arcs)) for b in paid.blocks]
    ]
    lp.col_upper_ = np.r_[np.ones(F), np.full(J, hs.kHighsInf)]
    lp.row_lower_ = np.full(len(rows), -hs.kHighsInf)
    lp.row_upper_ = np.array(rhs)
    lp.a_matrix_.format_ = hs.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data
    if time.perf_counter() >= deadline:
        return None
    if h.passModel(lp) == hs.HighsStatus.kError or h.run() == hs.HighsStatus.kError:
        return None
    sol = np.asarray(h.getSolution().col_value, dtype=float)
    if sol.shape != (F + J,) or not np.isfinite(sol).all():
        return None
    return np.clip(sol[:F], 0, 1)


@dataclass(frozen=True)
class Certificate:
    bound: float
    signature: tuple = field(repr=False)
    seconds: float
    rounds: int


def root_bound(plan, time_limit, *, deterministic=False, clock=time.perf_counter):
    start = clock()
    budget = Budget(start + (time_limit if deterministic else time_limit / 15))
    F, J = len(plan.fees), len(plan.blocks)
    arcs = sum(len(b.arcs) for b in plan.blocks)
    # Reserve state data and one dense rational certificate round before pay()
    # or certify() allocates them. Each fraction gets two MAX_BITS integers,
    # object/header space and references. This also covers sparse-source models
    # with many selectors but few arcs per customer.
    fraction_bytes = 256 + 2 * ((MAX_BITS + 7) // 8)
    private_bytes = fraction_bytes * (12 * F + 12 * arcs + 4 * J)
    round_bytes = fraction_bytes * (F + 1) * J
    if private_bytes + round_bytes > MAX_BYTES:
        raise Refuse("certificate storage")
    paid = pay(plan, budget)
    point = np.ones(len(paid.fees))
    bank = []
    best = None
    rounds = 0
    stalled = 0
    previous = None
    stored_bytes = private_bytes
    try:
        for _ in range(MAX_ROUNDS):
            if stored_bytes + round_bytes > MAX_BYTES:
                break
            prices = _prices(paid, point, budget)
            value, rows = certify(paid, prices, budget)
            rounds += 1
            if previous is None or abs(value - previous) > 1e-6 * max(1.0, abs(best)):
                stalled = 0
            else:
                stalled += 1
            best = value if best is None else max(best, value)
            previous = value
            if stalled >= 3:
                break
            bank.extend((j, k, beta) for j, (k, beta) in enumerate(rows))
            budget.spend(sum(len(beta) + 1 for _, beta in rows))
            stored_bytes += sum(
                64
                + 8 * len(beta)
                + sum(
                    128 + (v.numerator.bit_length() + v.denominator.bit_length() + 7) // 8
                    for v in (k, *beta)
                )
                for k, beta in rows
            )
            # The proposal builder uses dense rows before converting to CSR.
            # Charge those arrays and conversion copies before allocating them;
            # the sparse matrix's final nbytes alone does not bound that peak.
            nrows = int(paid.cover) + len(paid.blocks) + len(bank)
            ncols = len(paid.fees) + len(paid.blocks)
            proposal_bytes = 32 * nrows * ncols + 128 * (nrows + ncols)
            if stored_bytes + proposal_bytes > MAX_BYTES:
                break
            point = _lp_point(paid, bank, budget.deadline)
            if point is None:
                break
    except Exception as exc:
        # Proposals are untrusted; backend/numerical failures keep completed proofs.
        _logger.debug("allocation pricing stopped; retaining completed proofs: %s: %s", type(exc).__name__, exc)
    if best is None:
        raise Refuse("no completed root certificate")
    return Certificate(best, plan.signature, clock() - start, rounds)


@dataclass
class SolveState:
    model: Model
    attempted: bool = False
    certificate: Certificate | None = None
    gate_seconds: float = 0.0
    applicable: bool = False
    old_acted: bool = False
    reason: str = ""
    started: float | None = None
    limit: float | None = None
    anchor_pending: bool = False
    known: list = field(default_factory=list)
    guard_ready: bool = True


@contextlib.contextmanager
def solve_scope(model):
    state = SolveState(model)
    from discopt.solvers._publication import start_points

    try:
        state.known = start_points(model=model)
    except Exception as exc:
        state.guard_ready = False
        state.reason = f"known-point snapshot: {exc}"
    token = _ACTIVE.set(state)
    try:
        yield
    finally:
        if sys.exc_info()[0] is None:
            setattr(model, _PENDING, state)
        _ACTIVE.reset(token)


def plain_options(signature_, opts):
    """Whether the bound solve arguments ``opts`` are the plain ones allocation stages accept.

    No caller start, callback, decomposition or backend option, every other option
    at its default, and a finite positive time limit.
    """
    incompatible = (
        "solver",
        "warm_start",
        "initial_point",
        "decomposition",
        "decomposition_structure",
        "lazy_constraints",
        "incumbent_callback",
        "node_callback",
        "cut_callback",
        "highs_options",
        "ipopt_options",
        "pounce_options",
    )
    if any(opts.get(k) is not None for k in incompatible) or {
        k: v for k, v in opts.get("kwargs", {}).items() if k != "tuning" or v is not None
    }:
        return False
    controls = {
        "model",
        "time_limit",
        "gap_tolerance",
        "abs_gap_tolerance",
        "threads",
        "deterministic",
        "batch_size",
        "strategy",
        "max_nodes",
        "incumbent_time_extension",
        "kwargs",
    }
    for name, parameter in signature_.parameters.items():
        if name in controls:
            continue
        value = opts.get(name)
        default = parameter.default
        if value is not default and (
            not isinstance(value, (str, int, float, bool)) or value != default
        ):
            return False
    limit = opts.get("time_limit")
    if not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0:
        return False
    return True


def pre_step(signature_, args, kwargs):
    """Preserve arguments; the ordinary clock accounts for elapsed attempt work."""
    state = _ACTIVE.get()
    if state is None or state.attempted or not state.guard_ready or not HIGHSPY_AVAILABLE:
        return args, kwargs
    bound = signature_.bind(*args, **kwargs)
    bound.apply_defaults()
    opts = bound.arguments
    if opts["model"] is not state.model:
        return args, kwargs
    from discopt.solvers._publication import start_points

    state.known.extend(start_points(opts.get("initial_point"), opts.get("warm_start")))
    if not plain_options(signature_, opts):
        return args, kwargs
    limit = opts.get("time_limit")
    state.attempted = True
    start = time.perf_counter()
    state.started, state.limit = start, float(limit)
    state.anchor_pending = True
    try:
        plan = recognize(state.model, start + (limit if _deterministic(opts) else min(limit, 2.0)))
        state.applicable = True
        state.certificate = root_bound(
            plan,
            max(0.0, float(limit) - (time.perf_counter() - start)),
            deterministic=_deterministic(opts),
        )
    except Exception as exc:
        state.reason = str(exc)
        state.gate_seconds = time.perf_counter() - start
        return args, kwargs
    state.gate_seconds = time.perf_counter() - start
    # The ordinary clock charges only this attempt's elapsed work, preserving
    # earlier clock owners and other preparations' time_limit deductions.
    return args, kwargs


def _deterministic(opts):
    if opts.get("deterministic") is not None:
        return bool(opts["deterministic"])
    return os.environ.get("DISCOPT_DETERMINISTIC", "0").lower() in {"1", "true", "yes", "on"}


def retain_result(model, result):
    state = getattr(model, _PENDING, None)
    if state is None:
        return
    delattr(model, _PENDING)
    from discopt.solver import SolveResult, _finalize_reported_bound

    cert = state.certificate
    acted = False
    from discopt.solvers._publication import start_points, starts_beat

    known = list(state.known)
    try:
        state.guard_ready = state.guard_ready and _native_environment()
        known.extend(start_points(model=model))
        if isinstance(result, SolveResult) and result.x is not None:
            from discopt.warm_start import primal_point_from_result

            known.append(primal_point_from_result(model, result, clamp=False))
    except Exception as exc:
        state.guard_ready = False
        state.reason = f"publication point: {exc}"
    if (
        cert is not None
        and state.guard_ready
        and isinstance(result, SolveResult)
        and result.status not in {"infeasible", "unbounded", "error"}
        and signature(model) == cert.signature
    ):
        U = result.objective
        if (U is None or (math.isfinite(U) and Q(cert.bound) <= Q(U))) and not starts_beat(
            model, known, cert.bound
        ):
            lower, gap, source = _finalize_reported_bound(
                tree_bound_internal=result.bound,
                tree_bound_valid=result.bound_valid,
                is_maximize=False,
                obj_val=U,
                independent_bounds_internal=(cert.bound,),
            )
            if (lower is not None and source == "root_relaxation"
                    and signature(model) == cert.signature
                    and _native_environment() and not starts_beat(model, known, cert.bound)):
                acted = not result.bound_valid or result.bound is None or lower > result.bound
                result._set_bound(lower, valid=True, source="root_relaxation")
                result.gap = gap
                stats = dict(result.solver_stats or {})
                stats.update(
                    {
                        "allocation_projection/root_bound": cert.bound,
                        "allocation_projection/root_rounds": cert.rounds,
                        "allocation_projection/root_seconds": cert.seconds,
                    }
                )
                result.solver_stats = stats
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
        print(
            f"[allocationprojection-root] rounds={cert.rounds if cert else 0} "
            f"bound={cert.bound if cert else None} cone_acted={int(state.old_acted)} reason={state.reason}",
            file=sys.stderr,
        )
        print(
            f"[feature] name=allocationprojection "
            f"applicable={int(state.applicable or state.old_acted)} "
            f"acted={int(acted)} seconds={state.gate_seconds:.9f}",
            file=sys.stderr,
        )
