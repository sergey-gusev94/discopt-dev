"""Try the level certificate before preparation, then resume main unchanged."""

import os
import time
from contextvars import ContextVar

from discopt._feature_markers import feature_marker

_elapsed = ContextVar("boolean_levels_elapsed", default=None)
_polynomial_attempt = ContextVar("boolean_polynomial_attempt", default=None)


def polynomial_deadline(time_limit):
    """The same allowance whether strict reductions run early or in main."""
    return time.perf_counter() + min(0.5, 0.05 * float(time_limit))


def tried_polynomial(model):
    return _polynomial_attempt.get() == id(model)


def master_enabled():
    return os.environ.get("DISCOPT_BOOLEAN_EXACT", "1").strip().lower() in ("1", "true", "yes", "on")


def levels_enabled():
    return os.environ.get("DISCOPT_BOOLEAN_EXACT_LEVELS", "1").strip().lower() in ("1", "true", "yes", "on")


def attempt(entry):
    """Return a complete result or None; keep all state out of solve frames."""
    from discopt import debug
    from discopt.modeling.core import _SOLVE_DEPTH, _polar_current_deadline

    public = "self" in entry
    # A public Model.solve already tried the caller's source. Its worker copies
    # this context, so neither it nor a nested transformed solve tries it again.
    if _SOLVE_DEPTH.get() != (1 if public else 0) or debug.solve_depth() > (0 if public else 1):
        return None
    _elapsed.set(None)
    _polynomial_attempt.set(None)
    # Match main: read both switches at each solve, including changes after import.
    if not master_enabled() or not levels_enabled():
        return None
    started = time.perf_counter()
    model = entry["self" if public else "model"]
    activity = {}
    result = None
    shared_seconds = 0.0
    try:
        if entry.get("threads", 1) != 1 or debug.is_attached():
            return None
        shared = time.perf_counter()
        from discopt import solver

        shared_seconds = time.perf_counter() - shared
        from discopt._relax.integer_quadratic import default_route

        # Let the owning route handle nondefault options, including retired
        # partitions, debug sessions, tuning, starts and callbacks.
        if public:
            options = entry.copy()
            del options["self"]
            if not default_route(options, model.solve):
                return None
            # The direct solve has already validated both tolerances and time.
            solver._validate_solve_budgets(entry.get("gap_tolerance", 1e-4), entry["time_limit"])
            solver._resolve_abs_gap_tolerance(entry.get("abs_gap_tolerance"))
        elif solver._EXPLICIT_TUNING.get() or not default_route(entry, solver.solve_model):
            return None
        from discopt.solvers.boolean_levels import try_solve_levels

        deadline = started + float(entry["time_limit"])
        outer_deadline = _polar_current_deadline()
        if outer_deadline is not None:
            deadline = min(deadline, outer_deadline)
        result = try_solve_levels(
            model,
            deadline=deadline,
            activity=activity,
            gap_tolerance=entry.get("gap_tolerance", 1e-4),
            abs_gap_tolerance=entry.get("abs_gap_tolerance"),
        )
        if result is not None:
            if public:
                from discopt._evaluator_cache import solution_state_fingerprint

                result._model = model
                result._problem_fingerprint = solution_state_fingerprint(model)
                model._last_solve_result = result
            result.wall_time = time.perf_counter() - started
        return result
    finally:
        elapsed = time.perf_counter() - started
        if result is None:
            _elapsed.set((id(model), started, elapsed))
            if "polynomial_seconds" in activity:
                # The ordinary worker inherits this context. Never pay for a
                # second generic attempt on the same source after two refusals.
                _polynomial_attempt.set(id(model))
        shared_seconds += activity.get("shared_import_seconds", 0.0)
        applicable = activity.get("applicable", False)
        feature_marker(
            "boolean-levels",
            applicable=applicable,
            acted=applicable and result is not None,
            seconds=max(0.0, elapsed - shared_seconds - activity.get("polynomial_seconds", 0.0)),
        )


def clock_start(model, original):
    """Charge this attempt once, retaining main's preparation-clock policy."""
    elapsed = _elapsed.get()
    if elapsed is None or elapsed[0] != id(model):
        return original
    _elapsed.set(None)
    # An outer polar clock may already include some or all of this interval.
    # Do not charge it twice, or charge cycle preparation that debits its own
    # time_limit before main creates this clock. Caller arguments stay intact.
    return original - max(0.0, min(elapsed[2], original - elapsed[1]))
