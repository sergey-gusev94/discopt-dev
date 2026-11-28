"""Exact search over openings for private quadratic allocation.

On by default; ``DISCOPT_ALLOCATION_EXACT_SEARCH=0`` before importing discopt
disables it (:mod:`allocation_dispatch` reads the switch). It acts on the
models that :func:`allocation_projection.recognize` accepts: positive square
costs (or private priced cone carriers) on flows that each belong to one demand
balance and one unit on/off link, with affine opening fees. Under these privacy
conditions the model's optimal value equals the minimum over opening vectors b of
the master value ``c0 + f'b + sum_j V_j(b)`` (Proposition master of the
allocation-projection chapter). This module handles the reciprocal case, in which
every arc can carry its whole demand (``a_e u_e >= d_j``); then
``V_j(b) = d_j^2 / S_j(b)`` with ``S_j(b) = sum_e (a_e^2 / q_e) b_s(e)``.

A depth-first branch and bound over the openings proves a lower bound ``m`` on
the master value of every opening vector, hence on every exactly feasible point
of the source model. Node bounds use two relaxations of a node with open set O
and free set F:

* all free openings open: ``V_j`` decreases as openings are added, so
  ``f(O) + sum_F min(0, f_i) + sum_j d_j^2 / S_j(O + F)``;
* first-order marginal decrements: ``d^2 / S`` is convex and decreasing, so the
  decrement from opening i shrinks as the open set grows and
  ``g(O + T) >= g(O) + sum_{i in T} (g(O + i) - g(O))`` for every T within F.

Node bounds are computed in binary64 and lowered by an a priori bound on their
rounding error (:func:`_margin`). Candidate opening vectors are priced in exact
integer fixed point, and the bound is ``m = min`` of the exact lower prices of the
final incumbent and of every leaf the search priced exactly; each pruned node was
pruned against an exact upper price no smaller than the final incumbent's.

The witness is a rational point that satisfies every stored row and bound of the
source model exactly, checked in exact arithmetic, with exact objective ``v``.
Publication then goes through :func:`discopt.solvers._publication.exact_optimum`,
which checks the witness's binary64 rounding with the native original-model
verifier, requires ``v - m`` and the native price to lie within the
objective-comparison epsilon, compares known start points, and requires the
solver's own gap test to close; ``v`` minus the bound it returns must also lie
within that epsilon. Any failure refuses, publishes nothing and leaves
the solve to the ordinary route with the attempt's time charged.
"""

from __future__ import annotations

import math
import os
import sys
import time
from fractions import Fraction as Q

import numpy as np

from . import allocation_projection as ap

# Search work: nodes visited. In deterministic mode this count alone governs.
NODE_CAP = 2_000_000
# Share of the caller's time limit the attempt may use outside deterministic mode.
TIME_SHARE = 0.5
RECOGNITION_SECONDS = 2.0
# Dense opening-by-customer data: at most this many entries (tens of MB).
MAX_ENTRIES = 1 << 20
# Nonzero binary64 inputs stay in [2**-200, 2**200], so every intermediate of a
# node bound is a normal number and the relative rounding model applies.
_RANGE = 2.0**200
_UNIT = 2.0**-53
# Fixed-point scales for exact candidate prices (bits below the binary point).
_SUM_BITS = 64
_VALUE_BITS = 100


class Refuse(Exception):
    """The attempt publishes nothing."""


class Instance:
    """Binary64 search data and exact fixed-point pricing data of one plan."""

    def __init__(self, plan):
        F, J = len(plan.fees), len(plan.blocks)
        if F * J > MAX_ENTRIES:
            raise Refuse("dense data size")
        exact = [[Q(0)] * F for _ in range(J)]
        demand2 = []
        for j, block in enumerate(plan.blocks):
            if block.demand <= 0:
                raise Refuse("positive demand")
            for arc in block.arcs:
                upper = arc.cap if arc.upper is None else min(arc.cap, arc.upper)
                if arc.weight * upper < block.demand:
                    raise Refuse("an arc cannot carry its whole demand")
                exact[j][arc.selector] += arc.weight**2 / _cost(arc)
            demand2.append(block.demand**2)
        self.F, self.J = F, J
        self.fees = plan.fees
        self.constant = plan.constant
        self.demand2 = demand2
        values = [v for row in exact for v in row if v] + demand2
        values += [abs(f) for f in plan.fees if f] + ([abs(plan.constant)] if plan.constant else [])
        if any(not 1 / _RANGE <= float(v) <= _RANGE for v in values):
            raise Refuse("data range")
        self.W = np.array([[float(v) for v in row] for row in exact])
        self.D2 = np.array([float(v) for v in demand2])
        self.f = np.array([float(v) for v in plan.fees])
        self.c0 = float(plan.constant)
        # Fixed point: w_lo <= w 2**P <= w_hi, with at least 64 significant bits.
        smallest = min(v for row in exact for v in row if v)
        self.P = _SUM_BITS - math.floor(math.log2(smallest))
        scale = Q(2) ** self.P
        self.w_lo = [[math.floor(v * scale) for v in row] for row in exact]
        self.w_hi = [[math.ceil(v * scale) for v in row] for row in exact]
        # The margin's chain length: see _margin.
        self.N = 2 * F + J + 10

    def exact_price(self, opened):
        """Exact (lower, upper) enclosure of the master value, or None if infeasible."""
        lower = upper = self.constant + sum((self.fees[i] for i in opened), Q(0))
        R = _VALUE_BITS
        lo_terms = hi_terms = 0
        for j in range(self.J):
            s_lo = sum(self.w_lo[j][i] for i in opened)
            s_hi = sum(self.w_hi[j][i] for i in opened)
            if s_hi == 0:
                return None
            if s_lo == 0:
                raise Refuse("fixed-point resolution")
            n, d = self.demand2[j].numerator << (self.P + R), self.demand2[j].denominator
            lo_terms += n // (d * s_hi)
            hi_terms += -((-n) // (d * s_lo))
        return lower + Q(lo_terms, 2**R), upper + Q(hi_terms, 2**R)


def _cost(arc):
    """Effective square coefficient q of an arc (Proposition master)."""
    if arc.h is None:
        return arc.price
    return arc.price * arc.h / arc.k


def _margin(n, magnitude):
    """An upper bound on the rounding error of a node bound (:func:`node_bounds`).

    Take a node with p open and t free openings, p + t <= F, and J customers. The
    longest chain of roundings is in the marginal bound: the numerator
    ``D2 * W`` and its operands, 3; the denominator ``SO * (SO + W)``, 2p + 2
    (adding an exact zero costs no rounding); the division, 1; the sum over
    customers, J - 1; ``f - delta``, 1; the sum over free openings, t - 1; the
    final additions, at most 3. The total is at most 2p + t + J + 8 <= 2F + J + 8,
    which is below ``n = 2F + J + 10``. The all-open bound's chain is shorter.

    With every intermediate a normal number, the computed bound differs from the
    exact one by at most ``gamma_n M``, where ``gamma_n = n u / (1 - n u)`` and M
    is the exact sum of the magnitudes of the terms (Higham, Accuracy and
    Stability of Numerical Algorithms, Lemma 3.1 and Section 4.2; the bound holds
    for any summation order and with fused multiply-add). The computed magnitude
    satisfies ``M <= M_hat / (1 - gamma_n)``. With ``n u < 1/4`` (checked here),
    ``gamma_n < 1/3``, so the error is at most ``gamma_n M_hat / (1 - gamma_n)
    <= 2 n u M_hat``. The returned float is ``8 n u M_hat``, four times that,
    which also covers the rounding of this product.
    """
    if 2 * n * _UNIT >= 0.5:
        raise Refuse("evaluation envelope")
    return 8.0 * n * _UNIT * magnitude


def node_bounds(instance, on, free):
    """The two binary64 lower bounds of a search node, with their rounding margins.

    ``on`` and ``free`` are boolean masks of the open and the free openings.
    Returns None if some customer has no open or free arc (the node has no
    feasible completion). Otherwise returns ``(first, second, base, delta)``:

    * ``first = (value, margin)``, the all-free-open bound;
    * ``second = (value, margin)``, the marginal bound, or None if some customer
      has no open arc;
    * ``base``, the binary64 master value of ``on`` alone, whose error is within
      the marginal bound's margin (None with ``second``);
    * ``delta``, the first-order decrement of every opening at ``on`` (None with
      ``second``).

    ``value - margin`` is at most the master value of every completion of the node.
    """
    W, D2, f, c0, n = instance.W, instance.D2, instance.f, instance.c0, instance.N
    SA = W @ (on | free)
    if not (SA > 0).all():
        return None
    fees_open = float(f @ on)
    fees_size = float(np.abs(f[on | free]).sum())
    A = float((D2 / SA).sum())
    first = (
        c0 + fees_open + float(np.minimum(0.0, f[free]).sum()) + A,
        _margin(n, abs(c0) + fees_size + A),
    )
    SO = W @ on
    if not (SO > 0).all():
        return first, None, None, None
    R = float((D2 / SO).sum())
    delta = (D2[:, None] * W / (SO[:, None] * (SO[:, None] + W))).sum(axis=0)
    base = c0 + fees_open + R
    second = (
        base + float(np.minimum(0.0, f[free] - delta[free]).sum()),
        _margin(n, abs(c0) + fees_size + R + float(delta[free].sum())),
    )
    return first, second, base, delta


def _float_price(instance, mask):
    S = instance.W @ mask
    if not (S > 0).all():
        return math.inf
    return float(instance.f @ mask + (instance.D2 / S).sum())


def search(instance, *, deadline, node_cap=NODE_CAP, clock=time.perf_counter):
    """Return ``(opened, lower, upper, nodes)``: a best opening set and its proof.

    ``lower`` is an exact lower bound on the master value of every opening
    vector; ``upper`` is an exact upper bound on the master value of ``opened``.
    """
    F, W, f = instance.F, instance.W, instance.f
    best = None  # (upper, lower, opened) of the incumbent
    leaf_lower = None  # min exact lower price over exactly priced leaves

    def check_clock():
        if clock() >= deadline:
            raise Refuse("search budget")

    def offer(mask):
        nonlocal best
        opened = tuple(int(i) for i in np.flatnonzero(mask))
        price = instance.exact_price(opened)
        if price is not None and (best is None or price[1] < best[0]):
            best = (price[1], price[0], opened)
        return price

    # Greedy closing from the all-open vector, which recognition proved
    # feasible, gives a first incumbent.
    check_clock()
    mask = np.ones(F, dtype=bool)
    current = _float_price(instance, mask)
    while True:
        trial = []
        for i in np.flatnonzero(mask):
            check_clock()
            mask[i] = False
            trial.append((_float_price(instance, mask), int(i)))
            mask[i] = True
        if not trial or min(trial)[0] >= current:
            break
        current, i = min(trial)
        mask[i] = False
    offer(mask)

    stack = [(np.zeros(F, dtype=bool), np.ones(F, dtype=bool))]
    nodes = 0
    while stack:
        nodes += 1
        if nodes > node_cap:
            raise Refuse("search budget")
        check_clock()
        on, free = stack.pop()
        bounds = node_bounds(instance, on, free)
        if bounds is None:
            continue  # a customer without an available arc: no feasible completion
        (bound, margin), second, base, delta = bounds
        if second is not None:
            if Q(second[0]) - Q(second[1]) > Q(bound) - Q(margin):
                bound, margin = second
            if best is None or Q(base) - Q(second[1]) < best[0]:
                if free.any():
                    offer(on)
        if best is not None and Q(bound) - Q(margin) >= best[0]:
            continue  # every completion has value >= this bound >= incumbent upper
        if not free.any():
            price = offer(on)
            if price is not None:
                leaf_lower = price[0] if leaf_lower is None else min(leaf_lower, price[0])
            continue
        if delta is not None:
            i = int(np.flatnonzero(free)[np.argmin(f[free] - delta[free])])
        else:
            i = int(np.flatnonzero(free)[np.argmax((W[:, free] > 0).sum(axis=0))])
        rest = free.copy()
        rest[i] = False
        opened = on.copy()
        opened[i] = True
        stack.append((on, rest))
        stack.append((opened, rest))
    if best is None:
        raise Refuse("no feasible opening")
    lower = best[1] if leaf_lower is None else min(best[1], leaf_lower)
    return best[2], lower, best[0], nodes


def witness(model, plan, opened):
    """A rational source point at the openings ``opened``, checked exactly.

    Returns ``(x, value)``: the binary64 rounding of the point, flat over the
    model's variables, and the point's exact objective value. Each block sends
    its demand to the open arcs in proportion to ``a_e / q_e`` (the unique
    minimizer); all arcs but the largest take the binary64 rounding of their
    share and the largest takes the exact remainder, so the balance holds exactly.
    Carriers equal their cone's least value. Every stored row, variable bound and
    the objective are then evaluated exactly.
    """
    point = {i: Q(0) for i in range(len(model._variables))}
    chosen = set(opened)
    for k, column in enumerate(plan.selectors):
        point[column] = Q(1) if k in chosen else Q(0)
    for block in plan.blocks:
        arcs = [a for a in block.arcs if a.selector in chosen]
        total = sum((a.weight**2 / _cost(a) for a in arcs), Q(0))
        if not arcs or total == 0:
            raise Refuse("closed block")
        share = [block.demand * a.weight / (_cost(a) * total) for a in arcs]
        last = max(range(len(arcs)), key=lambda e: share[e])
        flows = [Q(float(s)) for s in share]
        rest = block.demand - sum(
            (a.weight * x for e, (a, x) in enumerate(zip(arcs, flows)) if e != last), Q(0)
        )
        flows[last] = rest / arcs[last].weight
        for a, x in zip(arcs, flows):
            point[a.flow] = x
            if a.carrier is not None:
                point[a.carrier] = a.h * x * x / a.k
    values = [point[i] for i in range(len(model._variables))]
    _check_exact(model, values)
    positions = {id(v): i for i, v in enumerate(model._variables)}
    objective = _evaluate(_parse(model._objective_expression(), positions), values)
    return np.array([float(v) for v in values]), objective


def stored_objective(model, x):
    """The exact objective of the binary64 point ``x``, flat over the model's
    variables, with each coordinate taken exactly as stored."""
    positions = {id(v): i for i, v in enumerate(model._variables)}
    return _evaluate(_parse(model._objective_expression(), positions), [Q(float(v)) for v in x])


def _parse(expr, positions):
    from .rotated_cone import _Decline, _poly, _Work

    try:
        return _poly(expr, positions, _Work(), strict=True)
    except _Decline as exc:
        raise Refuse("unparsed source expression") from exc


def _evaluate(poly, values):
    total = Q(0)
    for key, coefficient in poly.items():
        term = coefficient
        for i in key:
            term *= values[i]
        total += term
    return total


def _check_exact(model, values):
    """Exact check of every stored variable bound and row at ``values``."""
    from discopt.modeling.core import VarType

    for v, x in zip(model._variables, values):
        lb, ub = float(v.lb), float(v.ub)
        if (math.isfinite(lb) and x < Q(lb)) or (math.isfinite(ub) and x > Q(ub)):
            raise Refuse("witness bound")
        if v.var_type != VarType.CONTINUOUS and x.denominator != 1:
            raise Refuse("witness integrality")
    positions = {id(v): i for i, v in enumerate(model._variables)}
    for constraint in model._constraints:
        residual = _evaluate(_parse(constraint.body, positions), values) - Q(float(constraint.rhs))
        sense = constraint.sense
        if (
            (sense == "==" and residual != 0)
            or (sense == "<=" and residual > 0)
            or (sense == ">=" and residual < 0)
            or sense not in ("==", "<=", ">=")
        ):
            raise Refuse("witness row")


class Attempt:
    """Activity of one attempt, for the marker lines."""

    def __init__(self):
        self.applicable = self.acted = False
        self.nodes = 0
        self.bound = None
        self.reason = ""


def attempt(signature_, args, kwargs, *, clock=time.perf_counter):
    """Return ``(result, args, kwargs)``; ``result`` is None unless a proved optimum.

    A structural refusal returns the caller's arguments unchanged; a refusal after
    recognition deducts the attempt's elapsed time from ``time_limit``.
    """
    started = clock()
    record = Attempt()
    try:
        bound = signature_.bind(*args, **kwargs)
        bound.apply_defaults()
        opts = bound.arguments
        if not ap.plain_options(signature_, opts) or not _plain_entry(signature_, opts):
            return None, args, kwargs
        result = _attempt(opts, record, started, clock)
        if result is not None or not record.applicable:
            # A structural refusal leaves the caller's arguments and budget untouched.
            return result, args, kwargs
        left = float(opts["time_limit"]) - (clock() - started)
        if left <= 0:
            from discopt.solver import SolveResult

            return SolveResult(status="time_limit", bound=None, bound_valid=False), args, kwargs
        # Replace only the time limit, where the caller passed it.
        index = list(signature_.parameters).index("time_limit")
        if "time_limit" not in kwargs and index < len(args):
            return None, (*args[:index], left, *args[index + 1 :]), kwargs
        return None, args, {**kwargs, "time_limit": left}
    finally:
        if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
            if record.applicable and not record.acted:
                print(f"[allocationexact] refused: {record.reason}", file=sys.stderr)
            print(
                f"[allocationexact] nodes={record.nodes} bound={record.bound}",
                file=sys.stderr,
            )
            print(
                f"[feature] name=allocationexact applicable={int(record.applicable)} "
                f"acted={int(record.acted)} seconds={clock() - started:.9f}",
                file=sys.stderr,
            )


def _plain_entry(signature_, opts):
    """Whether ``solve_model``'s own entry checks would accept ``opts`` unchanged.

    The attempt runs before ``solve_model``'s body, so it declines whatever that
    body would reject or treat specially: a non-default strategy or node cap,
    declared complementarity relations, robust sign preconditions, and gap or time
    values that its validation raises on. The ordinary entry then handles them.
    """
    for name in ("strategy", "max_nodes"):
        value, default = opts.get(name), signature_.parameters[name].default
        if type(value) is not type(default) or value != default:
            return False
    model = opts["model"]
    if getattr(model, "_complementarities", None) or getattr(model, "_ro_sign_preconditions", None):
        return False
    from discopt import solver

    try:
        solver._validate_solve_budgets(opts["gap_tolerance"], opts["time_limit"])
        solver._resolve_abs_gap_tolerance(opts.get("abs_gap_tolerance"))
    except (TypeError, ValueError):
        return False
    return True


def _attempt(opts, record, started, clock):
    from discopt.solvers._publication import exact_optimum, start_points

    model = opts["model"]
    limit = float(opts["time_limit"])
    deterministic = ap._deterministic(opts)
    try:
        if os.environ.get("DISCOPT_NLP_EVAL", "tape").strip().lower() == "jax":
            raise Refuse("native evaluator")
        plan = ap.recognize(
            model, started + (limit if deterministic else min(limit, RECOGNITION_SECONDS))
        )
        record.applicable = True
        instance = Instance(plan)
        deadline = started + (limit if deterministic else TIME_SHARE * limit)
        opened, lower, upper, record.nodes = search(instance, deadline=deadline, clock=clock)
        x, value = witness(model, plan, opened)
        from discopt.solvers._publication import closing_epsilon

        if not lower <= value or value - lower > closing_epsilon(opts.get("abs_gap_tolerance")):
            raise Refuse("witness gap")
        bound = ap._lower(lower)
        from discopt._tape_nlp_evaluator import tape_backend_requested, try_build

        if not tape_backend_requested():
            raise Refuse("native evaluator")
        starts = start_points(None, None, model)
        # A private clone keeps native checks from caching on the source model.
        checked = model.clone()
        evaluator = try_build(checked)
        if evaluator is None:
            raise Refuse("native evaluator")
        # The witness value is exact for the rational point; the result stores
        # its binary64 rounding x, whose exact objective the gate also checks.
        stored = stored_objective(model, x)
        published = exact_optimum(
            checked,
            x,
            bound,
            stored=(stored, stored),
            gap_tolerance=float(opts["gap_tolerance"]),
            abs_gap_tolerance=opts.get("abs_gap_tolerance"),
            exact=lower,
            starts=starts,
            evaluator=evaluator,
        )
        if published is None:
            raise Refuse("publication check")
        objective, bound = published
        # The published bound may lie below m (outward rounding, or moved onto the
        # native price); the witness must still close against it exactly.
        if not 0 <= value - Q(bound) <= closing_epsilon(opts.get("abs_gap_tolerance")):
            raise Refuse("published bound")
    except Exception as exc:  # noqa: BLE001 - any failure leaves the ordinary solve
        record.reason = str(exc) if isinstance(exc, Refuse) else f"{type(exc).__name__}: {exc}"
        return None
    from discopt.solver import SolveResult

    seconds = clock() - started
    record.acted, record.bound = True, bound
    return SolveResult(
        status="optimal",
        objective=objective,
        bound=bound,
        gap=abs(objective - bound) / max(abs(objective), abs(bound), 1e-10),
        x={v.name: np.asarray(z).reshape(v.shape) for v, z in zip(model._variables, x)},
        wall_time=seconds,
        node_count=record.nodes,
        python_time=seconds,
        bound_valid=True,
        gap_certified=True,
        bound_source="bnb_tree",
        algorithm_route="allocation-exact: optimal within objective-comparison precision",
        solver_stats={
            "allocationexact/nodes": record.nodes,
            "allocationexact/absolute_enclosure": float(value - Q(bound)),
        },
    )
