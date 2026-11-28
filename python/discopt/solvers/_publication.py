"""Checks a complete-result feature runs before it publishes.

A feature that proves the optimum of the stored model may publish its bound
without paying the solver's tolerance allowances only as a proved optimum
(the numerical-safety rules, "Optimum within objective-comparison precision").
:func:`exact_optimum` runs the checks that rule asks of the result:

* the witness passes the native check of the original model, with its objective
  (``verify_point(..., with_objective=True)``);
* the native objective ``v`` of the witness and the published bound ``m`` satisfy
  ``|v - m| <= min(abs_gap_tolerance, 1e-9)``, compared exactly;
* so does the exact objective of the stored witness itself, its coordinates
  taken exactly as the binary64 values the result stores, against the final
  published bound (after ``m`` moves onto ``v``); the caller supplies it;
* no known point lies more than that below ``m`` (above it, for a
  maximization);
* the published pair passes the solver's gap test;
* the attempt is not part of a recentred twin's solve (:func:`recentred`).

The features run before any search, so the only possible incumbents are the
caller's start points (``initial_point``, and the point in ``warm_start``) and
the point of the model's last successful solve, while the model is unchanged
since (:func:`start_points`). Such a point is treated as a possible incumbent
whether or not it is feasible, so no acceptance route needs to be named: it is
priced natively at the point as given and at its integer rounding, and the
attempt refuses if either value beats the bound, or if the point cannot be
priced. Native evaluation uses the model's own evaluator, the one the solver
itself prices with; on a refusal, the caches building it attached to the model
are removed again.
"""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction

import numpy as np

_logger = logging.getLogger(__name__)

#: The exception's cap on the closing gap, in objective units.
CLOSING_CAP = Fraction(1, 10**9)

#: A certificate that pays the matrix/exit row check through a maximum term
#: magnitude instead of summing individual term magnitudes needs this cap.
MAX_MATRIX_CHECK_TERMS = 1000


# --- Recentred inner solves -------------------------------------------------------
#
# ``Model.solve`` may solve a recentred twin of the caller's model
# (``modeling/_recentre.py``) and map its result back. Recentring changes the
# verifier's allowances and folds constants in binary64. Feature certificates
# therefore refuse in the twin's solve, including for models derived from it.

_RECENTRED_INNER: ContextVar = ContextVar("discopt_recentred_inner", default=False)


@contextmanager
def recentred_inner():
    """Mark the code inside as part of a recentred twin's solve."""
    token = _RECENTRED_INNER.set(True)
    try:
        yield
    finally:
        _RECENTRED_INNER.reset(token)


def recentred(model=None) -> bool:
    """Whether a solve of ``model`` here is part of a recentred twin's solve."""
    return bool(_RECENTRED_INNER.get()) or bool(getattr(model, "_recentre_inner", False))


# --- Model rewrites -----------------------------------------------------------

_SOLVE_ROUTE = ContextVar("discopt_solve_route", default=None)
_LIFT_GUARDS = ContextVar("discopt_lift_guards", default=())


class LiftedRowsRefused(BaseException):
    """Unwind the augmented attempt before using a lift that it cannot cover."""

    def __init__(self, guard):
        self.guard = guard


class _RewriteGuard:
    def __init__(self, admit):
        self.admit = admit
        self.adopted = False


@contextmanager
def require_unlifted_rows(admit=None):
    """Guard rewrites within an augmented attempt, including nested solves.

    Catch the refusal carrying the yielded guard outside the augmented attempt.
    Use is_lifted() to check for rewrites that already took place.
    A lone guard can certify its first rewrite with ``admit(source, lifted)``.
    """
    guard = _RewriteGuard(admit)
    token = _LIFT_GUARDS.set((*_LIFT_GUARDS.get(), guard))
    try:
        yield guard
    finally:
        _LIFT_GUARDS.reset(token)


class _SolveRoute:
    def __init__(self):
        self.lifted = is_lifted()
        self.seeds = []


def open_solve_route():
    """Start the search's route and seed observation scope."""
    return _SOLVE_ROUTE.set(_SolveRoute())


def close_solve_route(token):
    """Latch the crossing flags and release the search's trees."""
    route = _SOLVE_ROUTE.get()
    _SOLVE_ROUTE.reset(token)
    for seed in route.seeds:
        seed.finish()


def in_solve_route() -> bool:
    """Whether a search's route and seed observation scope is open."""
    return _SOLVE_ROUTE.get() is not None


def is_lifted() -> bool:
    """Whether this search or an enclosing search has adopted a model rewrite.

    Covers GDP lowering, binary and integer product reformulations, factorable
    lifting, denominator clearing, squared-cone rows rewritten to norm form,
    the rotated-cone oracle, and the nuclear and native mixfix search copies.
    Entropy canonicalization keeps the same function up to evaluation error.
    Log-space refuses source function calls and adds only exponentials of
    affine forms, so an admitted attempt has no entropy term to canonicalize.
    The objective-epigraph relaxation leaves the marker alone only for a
    continuous carrier with an infinite bound in the improving direction.
    The carrier can then move into the source equality's acceptance band,
    and the pass checks that no other row uses it. A finite binding-side
    bound makes this a tracked rewrite. Entropy leaves the marker alone.
    A rewrite admitted by a certificate still counts as a rewrite.
    False outside the solve's context.
    """
    route = _SOLVE_ROUTE.get()
    return route is not None and route.lifted


def apply_lift(source, lifted):
    """Guard and mark adoption of a rewrite, given the pass's own input and output."""
    if lifted is source:
        return lifted
    guards = _LIFT_GUARDS.get()
    if guards:
        guard = guards[0]
        if len(guards) != 1 or guard.adopted or guard.admit is None or not guard.admit(source, lifted):
            # Unwind the outermost attempt whose rows the rewrite could affect.
            raise LiftedRowsRefused(guard)
        guard.adopted = True
    route = _SOLVE_ROUTE.get()
    if route is not None:
        route.lifted = True
    return lifted


#: Largest objective-plus-row tree, counted with every shared subexpression
#: repeated, that the native check is asked to evaluate.
TREE_LIMIT = 1 << 20


def _children(e):
    from discopt.modeling.core import (
        BinaryOp,
        FunctionCall,
        IndexExpression,
        MatMulExpression,
        SumExpression,
        SumOverExpression,
        UnaryOp,
    )

    if isinstance(e, (BinaryOp, MatMulExpression)):
        return (e.left, e.right)
    if isinstance(e, UnaryOp):
        return (e.operand,)
    if isinstance(e, FunctionCall):
        return tuple(e.args)
    if isinstance(e, SumExpression):
        return (e.operand,)
    if isinstance(e, SumOverExpression):
        return tuple(e.terms)
    if isinstance(e, IndexExpression):
        return (e.base,)
    return getattr(e, "args", None) or ()


def _within_tree_limit(model) -> bool:
    """Whether the stored expressions, with shared nodes repeated, fit :data:`TREE_LIMIT`.

    The count is linear in the distinct nodes, so a DAG whose paths explode is
    refused before native evaluation can expand it.
    """
    roots = [model._objective.expression]
    roots += [c.body for c in model._constraints if getattr(c, "body", None) is not None]
    sizes: dict[int, int] = {}
    total = 0
    for root in roots:
        stack = [(root, False)]
        while stack:
            e, done = stack.pop()
            key = id(e)
            if key in sizes:
                continue
            children = _children(e)
            if not done:
                stack.append((e, True))
                stack.extend((c, False) for c in children if id(c) not in sizes)
                continue
            sizes[key] = min(TREE_LIMIT + 1, 1 + sum(sizes[id(c)] for c in children))
        total += sizes[id(root)]
        if total > TREE_LIMIT:
            return False
    return True


def closing_epsilon(abs_gap_tolerance) -> Fraction:
    """``min(abs_gap_tolerance, 1e-9)`` exactly, from the caller's tolerance.

    ``None`` is the solver's default absolute gap tolerance.
    """
    from discopt.solver import _resolve_abs_gap_tolerance

    return min(Fraction(_resolve_abs_gap_tolerance(abs_gap_tolerance)), CLOSING_CAP)


def start_points(initial_point=None, warm_start=None, model=None) -> list:
    """The possible incumbents before any search of ``model``.

    The start points a solve was given and, when ``model`` is passed, the point
    of its last successful solve if the model has not changed since. A saved
    point that cannot be read is listed as None, which counts as beating any bound.
    """
    points = []
    previous = getattr(model, "_last_solve_result", None) if model is not None else None
    if previous is not None and getattr(previous, "x", None) is not None:
        from discopt._evaluator_cache import solution_state_fingerprint

        try:
            if getattr(previous, "_problem_fingerprint", None) == solution_state_fingerprint(
                model
            ):
                from discopt.warm_start import primal_point_from_result

                points.append(primal_point_from_result(model, previous, clamp=False))
        except Exception:  # noqa: BLE001 - an unreadable point may be an incumbent
            points.append(None)
    if initial_point is not None:
        points.append(initial_point)
    if isinstance(warm_start, dict):
        if warm_start.get("x") is not None:
            points.append(warm_start["x"])
    elif warm_start is not None:
        # A form this module cannot read may still carry a point.
        points.append(None)
    return points


def _start_beats(model, point, bound, epsilon, maximize, evaluator) -> bool:
    """Whether ``point`` may price below ``bound - epsilon`` (above, if maximizing).

    ``bound`` and ``epsilon`` are exact. None, a point that could not be read,
    beats every bound.
    """
    if point is None:
        return True
    try:
        from discopt.validation.feasibility import snap_integers

        if evaluator is None:
            evaluator = _model_evaluator(model)
        x = np.asarray(point, dtype=np.float64).ravel()
        values = [evaluator.evaluate_objective(x)]
        values.append(evaluator.evaluate_objective(snap_integers(model, x)))
    except Exception:  # noqa: BLE001 - an unpriced point may be an incumbent
        return True
    for value in values:
        value = float(value)
        if not math.isfinite(value):
            return True
        # ``evaluate_objective`` minimizes the negation of a maximization.
        difference = Fraction(-value if maximize else value) - bound
        if difference > epsilon if maximize else difference < -epsilon:
            return True
    return False


def _drop_new_caches(model, before):
    """Remove what native evaluation attached to ``model`` since ``before``."""
    for key in set(vars(model)) - before:
        del vars(model)[key]


def _model_evaluator(model):
    """The native evaluator the solver prices ``model`` with."""
    from discopt._tape_nlp_evaluator import make_evaluator

    return make_evaluator(model)


def starts_beat(model, starts, bound, *, epsilon=0, evaluator=None) -> bool:
    """Whether a known point may price below ``bound - epsilon`` (above, if maximizing).

    A paid bound (``epsilon`` 0) is refused when it exceeds any incumbent, so a
    point that cannot be priced counts as beating it. A ``Fraction`` bound is
    compared exactly; any other bound is read as binary64.
    """
    from discopt.modeling.core import ObjectiveSense

    if not starts:
        return False
    before = set(vars(model))
    maximize = model._objective.sense == ObjectiveSense.MAXIMIZE
    try:
        bound = bound if isinstance(bound, Fraction) else Fraction(float(bound))
        if evaluator is None:
            evaluator = _model_evaluator(model)
        beats = any(
            _start_beats(model, p, bound, Fraction(epsilon), maximize, evaluator)
            for p in starts
        )
    except Exception:  # noqa: BLE001 - an unpriced point may be an incumbent
        beats = True
    if beats:
        _drop_new_caches(model, before)
    return beats


def exact_optimum(model, x, bound, **options):
    """Return ``(objective, bound)`` to publish as a proved optimum, or None.

    See :func:`_exact_optimum`. A refusal removes the caches its native checks
    attached to ``model``. Inside a recentred twin's solve it always refuses
    (:func:`recentred`).
    """
    if recentred(model):
        return None
    before = set(vars(model))
    published = _exact_optimum(model, x, bound, **options)
    if published is None:
        _drop_new_caches(model, before)
    return published


def _exact_optimum(
    model,
    x,
    bound,
    *,
    stored,
    gap_tolerance,
    abs_gap_tolerance,
    exact=None,
    starts=(),
    evaluator=None,
):
    """Return ``(objective, bound)`` to publish as a proved optimum, or None.

    ``x`` is the stored witness, flat over ``model._variables``. ``bound`` is the
    binary64 bound in model units, already rounded outward from the proved value
    (down for a minimization, up for a maximization). ``exact`` is the proved
    value itself, in model units, when it differs from ``bound``: the witness
    must then lie within the closing gap of both, and start points are compared
    with ``exact``. ``stored`` encloses the exact objective of ``x`` itself,
    each coordinate taken exactly as its binary64 value, in model units: a pair
    ``(low, high)`` of rationals, ``(v, v)`` when it is known exactly. Binary64
    pricing cannot see how far it lies from the bound. The returned objective is
    the witness's native objective; the returned bound is ``bound``, moved onto
    the objective when native pricing lies a few units in the last place on its
    far side, so the pair is ordered. The whole enclosure must lie within the
    closing gap of that returned bound. ``evaluator`` is the native evaluator of
    ``model`` to use; None selects the default one.
    """
    from discopt.modeling.core import ObjectiveSense
    from discopt.solvers._gap import BOUND_INF
    from discopt.validation.feasibility import verify_point

    bound = float(bound)
    if not math.isfinite(bound) or abs(bound) >= BOUND_INF:
        return None
    epsilon = closing_epsilon(abs_gap_tolerance)
    if not _within_tree_limit(model):
        return None
    if evaluator is None:
        try:
            evaluator = _model_evaluator(model)
        except Exception:  # noqa: BLE001 - no native check, no publication
            return None
    check = verify_point(
        model, np.asarray(x, dtype=np.float64), with_objective=True, evaluator=evaluator
    )
    if not check.ok or check.objective is None or not math.isfinite(check.objective):
        return None
    objective = float(check.objective)
    if abs(objective) >= BOUND_INF:
        return None
    maximize = model._objective.sense == ObjectiveSense.MAXIMIZE
    reference = Fraction(bound) if exact is None else Fraction(exact)
    if Fraction(bound) < reference if maximize else Fraction(bound) > reference:
        return None  # not rounded outward
    if any(abs(Fraction(objective) - end) > epsilon for end in (Fraction(bound), reference)):
        return None
    if any(_start_beats(model, p, reference, epsilon, maximize, evaluator) for p in starts):
        return None
    published = max(bound, objective) if maximize else min(bound, objective)
    low, high = (Fraction(end) for end in stored)
    if not low <= high or max(high - Fraction(published), Fraction(published) - low) > epsilon:
        return None  # the stored point's exact objective is not within the gap
    from discopt.solver import _gap_values_converged, _resolve_abs_gap_tolerance

    upper, lower = (published, objective) if maximize else (objective, published)
    if not _gap_values_converged(
        upper, lower, float(gap_tolerance), _resolve_abs_gap_tolerance(abs_gap_tolerance)
    ):
        return None
    return objective, published


# --- The final check of feature bounds -------------------------------------------
#
# A feature that installs a paid bound on a result compares it with the incumbents
# it can see at that moment. ``Model.solve`` may still merge a fallback, adopt a
# repaired point or reprice the incumbent afterwards, and other publication hooks
# run after it. Every feature bound installed during the outermost solve is
# therefore recorded with a digest of the problem it bounds, and each model's
# outermost solve exit compares the records for its problem, strictly, with its
# final incumbent at its checked native price.

_FEATURE_BOUNDS = None


def _feature_bounds():
    global _FEATURE_BOUNDS
    if _FEATURE_BOUNDS is None:
        from contextvars import ContextVar

        _FEATURE_BOUNDS = ContextVar("discopt_feature_bounds", default=None)
    return _FEATURE_BOUNDS


#: Model attributes that carry rows, objectives or values outside the expression
#: DAG. A model with any of them is compared only with itself.
_SIDE_SEMANTICS = (
    "_parameters",
    "_builder",
    "_builder_linear_blocks",
    "_builder_linear_objective",
    "_builder_quadratic_objective",
    "_complementarities",
    "_gdp_factory_disjunctions",
    "_gdp_factory_disjuncts",
    "_piecewise_domains",
)


def problem_digest(model):
    """A structural digest of ``model``'s objective, rows and variable boxes.

    Equal for a copy of the same problem, different for a transformed or
    restricted one (another objective, an added row or a tightened box). A model
    with rows, objectives or parameters outside its expressions gets a digest
    of its own identity.
    """
    if any(getattr(model, name, None) for name in _SIDE_SEMANTICS):
        return ("identity", id(model))
    hashes: dict[int, int] = {}

    def node_hash(root):
        stack = [(root, False)]
        while stack:
            e, done = stack.pop()
            key = id(e)
            if key in hashes:
                continue
            children = _children(e)
            if not done:
                stack.append((e, True))
                stack.extend((c, False) for c in children if id(c) not in hashes)
                continue
            if hasattr(e, "_index") and type(e).__name__ == "Variable":
                own = ("v", e._index, tuple(getattr(e, "shape", ())))
            elif type(e).__name__ == "Constant":
                value = np.asarray(e.value)
                own = ("c", value.shape, value.tobytes())
            else:
                own = (
                    type(e).__name__,
                    getattr(e, "op", None),
                    getattr(e, "func_name", None),
                    repr(getattr(e, "index", None)),
                    repr(getattr(e, "axis", None)),
                )
            hashes[key] = hash((own, tuple(hashes[id(c)] for c in children)))
        return hashes[id(root)]

    rows = []
    for c in model._constraints:
        body = getattr(c, "body", None)
        if body is None:
            return ("identity", id(model))  # a nonalgebraic row
        rows.append((node_hash(body), getattr(c, "sense", None), repr(getattr(c, "rhs", None))))
    boxes = tuple(
        (
            np.asarray(v.lb, dtype=float).tobytes(),
            np.asarray(v.ub, dtype=float).tobytes(),
            str(v.var_type),
        )
        for v in model._variables
    )
    objective = model._objective
    head = None if objective is None else (node_hash(objective.expression), str(objective.sense))
    return hash((head, tuple(rows), boxes))


class _Record:
    """The feature bounds of one outermost solve; closed when that solve exits."""

    def __init__(self, opener):
        self.open = True
        self.opener = opener  # id of the model whose entry opened it
        self.items = []  # (name, bound, model, seed)


def record_feature_bound(name, bound, model) -> bool:
    """Record that feature ``name`` installed ``bound`` (model units) for ``model``.

    The problem is identified when the record is checked, after the solve has
    restored any rows it added. Returns whether the bound was recorded: outside
    an open record nothing is, and a caller that must fail closed then keeps
    its bound unpublished.
    """
    record = _feature_bounds().get()
    if record is not None and record.open and bound is not None and math.isfinite(float(bound)):
        record.items.append((name, float(bound), model, None))
        return True
    return False


class _RootSeed:
    """The tree keeps its lowest incumbent price until the search ends."""

    def __init__(self, tree, lower):
        self._tree = tree
        self._lower = lower
        self._crossed = False

    @property
    def crossed(self) -> bool:
        if self._tree is not None and not self._crossed:
            incumbent = self._tree.incumbent()
            self._crossed = incumbent is not None and float(incumbent[1]) < self._lower
        return self._crossed

    def reject(self):
        self._crossed = True

    def finish(self):
        # The stored price can only decrease. The last tree price catches a
        # crossing even if the Python result builder replaces the point.
        self._crossed = self.crossed
        self._tree = None


def seed_feature_bound(
    name, model, tree, lower, *, starts, evaluator=None, allow_lifted=False
):
    """Install a paid lower bound in tree minimization units, or return None.

    Include the objective offset in lower. Capture
    start_points(initial_point, warm_start, model) at solve entry and pass
    that list (or [] if there are no known points). The tree's existing price
    is also checked. The returned token's crossed flag survives the search.
    Opt in to a rewritten route only with a proof for that representation.
    Refuses inside a recentred twin's solve.
    """
    if recentred(model):
        return None

    from discopt.modeling.core import ObjectiveSense
    from discopt.solvers._gap import BOUND_INF

    route = _SOLVE_ROUTE.get()
    record = _feature_bounds().get()
    if route is None or record is None or not record.open or (route.lifted and not allow_lifted):
        return None
    lower = float(lower)
    if not math.isfinite(lower) or abs(lower) >= BOUND_INF:
        return None
    bound = -lower if model._objective.sense == ObjectiveSense.MAXIMIZE else lower
    seed = _RootSeed(tree, lower)
    if seed.crossed or starts_beat(model, starts, bound, evaluator=evaluator):
        return None
    tree.seed_root_bound(lower)
    route.seeds.append(seed)
    record.items.append((name, bound, model, seed))
    return seed


def has_root_seeds() -> bool:
    """Whether the current search has a seed for the polish to audit."""
    route = _SOLVE_ROUTE.get()
    return route is not None and bool(route.seeds)


def observe_price(value):
    """Latch a crossing by a polished price in tree minimization units.

    The polish reports prices passing its other acceptance checks, including
    prices it adopts and those rejected by the dual-bound floor.
    """
    route = _SOLVE_ROUTE.get()
    if route is not None:
        for seed in route.seeds:
            if value < seed._lower:
                seed.reject()


def open_feature_bounds(model) -> None:
    """Start the record of an outermost solve, unless one is open.

    A solve nested in another (of a clone, a sub-problem, or another model)
    keeps the open record, so the caller's records survive it. Every record is
    closed by the exit of the entry that opened it, also on an exception.
    """
    record = _feature_bounds().get()
    if record is None or not record.open:
        _feature_bounds().set(_Record(id(model)))


def finish_owner(model, result, depth) -> None:
    """At an owner's exit: check its problem's records; close a record this
    entry opened outside any ``Model.solve`` (a direct ``solve_model`` call)."""
    check_feature_bounds(model, result)
    if depth == 0:
        close_feature_bounds(model)


def close_feature_bounds(model=None) -> None:
    """End the record (at the outermost exit, also on an exception), also for
    contexts copied from the solve. With ``model``, only the record its own
    entry opened: a solve nested in another's leaves that one open."""
    var = _feature_bounds()
    record = var.get()
    if record is not None and model is not None and record.opener != id(model):
        return
    if record is not None:
        record.open = False
    var.set(None)


def _checked_price(model, result):
    """Return (verifier price or fallback, maximize, reported price).

    Prices are exact binary64 values in model units. The first element remains
    the verifier price when available for callers that inspect it directly.
    """
    from discopt.modeling.core import ObjectiveSense

    maximize = model._objective.sense == ObjectiveSense.MAXIMIZE
    verified = None
    if isinstance(getattr(result, "x", None), dict):
        try:
            from discopt.validation.feasibility import verify_point
            from discopt.warm_start import primal_point_from_result

            x = primal_point_from_result(model, result, clamp=False)
            checked = verify_point(model, x, with_objective=True, evaluator=_model_evaluator(model))
            if checked.ok and checked.objective is not None and math.isfinite(checked.objective):
                verified = Fraction(float(checked.objective))
        except Exception as exc:  # noqa: BLE001 - the reported value is then the only one
            _logger.debug("final incumbent check skipped: %s: %s", type(exc).__name__, exc)
    objective = getattr(result, "objective", None)
    reported = (
        Fraction(float(objective))
        if objective is not None and math.isfinite(float(objective))
        else None
    )
    return verified if verified is not None else reported, maximize, reported


def check_feature_bounds(model, result) -> list:
    """Withdraw what a feature bound crossing the final incumbent of ``model`` supports.

    A paid bound above the incumbent's checked value (below it, for a
    maximization) shows an error in its allowances, by any amount: no slack,
    never a cap. A feature bound counts if it was recorded for this problem, or
    if the result publishes its value (a bound carried from another
    representation, such as a recentred or log-space model). Compare every
    record if problem identity cannot be established. On any crossing,
    a published or root bound that itself crosses the checked value is
    withdrawn. A contradicted tree seed also invalidates both bounds regardless
    of their values, since search decisions may depend on it. The incumbent stays,
    and ``solver_stats`` names the features. Returns their names.
    """
    from discopt.modeling.core import SolveResult

    record = _feature_bounds().get()
    if record is None or not record.open or not record.items:
        return []
    if not isinstance(result, SolveResult):
        return []
    if model._objective is None:
        return []
    mine = []
    try:
        digest = problem_digest(model)
        digests: dict[int, object] = {}
        published = {
            float(v)
            for v in (result.bound if result.bound_valid else None, result.root_bound)
            if v is not None and math.isfinite(float(v))
        }
        for name, bound, owner, seed in record.items:
            if bound in published:
                mine.append((name, bound, seed))
                continue
            if id(owner) not in digests:
                digests[id(owner)] = problem_digest(owner)
            if digests[id(owner)] == digest:
                mine.append((name, bound, seed))
    except Exception:  # noqa: BLE001 - compare conservatively on unreadable provenance
        _logger.warning("Could not identify feature-bound owners. Checking all records.", exc_info=True)
        mine = [(name, bound, seed) for name, bound, _, seed in record.items]
    if not mine and not any(seed is not None for _, _, _, seed in record.items):
        return []
    verified_or_reported, maximize, reported = _checked_price(model, result)
    prices = tuple(v for v in (verified_or_reported, reported) if v is not None)

    def past(bound):
        if bound is None or not math.isfinite(float(bound)):
            return False
        value = Fraction(float(bound))
        return any(value < price if maximize else value > price for price in prices)

    crossed = set()
    flagged = set()
    for name, bound, seed in mine:
        if past(bound):
            crossed.add(name)
            if seed is not None:
                seed.reject()
        if seed is not None and seed.crossed:
            flagged.add(name)
    # A seed can influence pruning even if the resulting bound was capped at
    # the incumbent. The outer solve can also carry a result from a different
    # representation. Treat both bounds there as dependent on a crossed seed.
    if record.opener == id(model):
        flagged.update(
            name for name, _, _, seed in record.items if seed is not None and seed.crossed
        )
    crossed = sorted(crossed | flagged)
    if not crossed:
        return []
    if flagged or (result.bound_valid and past(result.bound)):
        result._set_bound(None, valid=False)
        result.gap = None
        result.gap_certified = False
        if result.status == "optimal":
            result.status = "feasible" if result.x is not None or not flagged else "unknown"
        elif flagged and result.status == "infeasible":
            result.status = "unknown"
            result.infeasibility_certificate = None
    if flagged or past(getattr(result, "root_bound", None)):
        result.root_bound = None
        result.root_gap = None
    result.solver_stats = dict(result.solver_stats or {})
    result.solver_stats["certificate/feature_bound_crossing"] = ",".join(crossed)
    return crossed
