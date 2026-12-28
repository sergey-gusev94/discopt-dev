"""Try the level certificate before preparation, then resume main unchanged."""

import os
import time
from contextlib import contextmanager
from contextvars import ContextVar

from discopt._feature_markers import feature_marker

_elapsed = ContextVar("boolean_levels_elapsed", default=None)
_polynomial_attempt = ContextVar("boolean_polynomial_attempt", default=None)


def polynomial_deadline(time_limit):
    """The same allowance whether strict reductions run early or in main."""
    return time.perf_counter() + min(0.5, 0.05 * float(time_limit))


@contextmanager
def solve_scope():
    """Share a refusal with this model's worker and restore the caller on exit."""
    clock = _elapsed.set(None)
    owner = {}
    token = _polynomial_attempt.set(owner)
    try:
        yield
    finally:
        owner.clear()  # Also release the source in contexts copied by workers.
        _polynomial_attempt.reset(token)
        _elapsed.reset(clock)


def _source(model):
    from discopt._evaluator_cache import solution_state_fingerprint

    # The evaluator fingerprint includes the row body but not its orientation.
    senses = tuple(getattr(row, "sense", None) for row in model._constraints)
    return solution_state_fingerprint(model), senses


def record_polynomial(model):
    owner = _polynomial_attempt.get()
    if owner is not None:
        owner.update(model=model, source=_source(model))


def tried_polynomial(model):
    owner = _polynomial_attempt.get()
    return bool(owner) and owner["model"] is model and owner["source"] == _source(model)


def master_enabled():
    return os.environ.get("DISCOPT_BOOLEAN_EXACT", "1").strip().lower() in ("1", "true", "yes", "on")


def levels_enabled():
    return os.environ.get("DISCOPT_BOOLEAN_EXACT_LEVELS", "1").strip().lower() in ("1", "true", "yes", "on")


def attempt(entry):
    """Return a candidate or None. The caller owns publication and history."""
    from discopt import debug
    from discopt.modeling.core import _SOLVE_DEPTH, _polar_current_deadline

    public = "self" in entry
    # A public Model.solve already tried the caller's source. Its worker copies
    # this context, so neither it nor a nested transformed solve tries it again.
    if _SOLVE_DEPTH.get() != (1 if public else 0) or debug.solve_depth() > (0 if public else 1):
        return None
    _elapsed.set(None)
    # Match main: read both switches at each solve, including changes after import.
    if not master_enabled() or not levels_enabled():
        return None
    from discopt import _timing

    before = _timing.snapshot()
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

        imported = time.perf_counter()
        from discopt._relax.integer_quadratic import default_route

        if os.environ.get("DISCOPT_INTEGER_QUADRATIC", "1") == "1":
            imported = time.perf_counter()
        shared_seconds = imported - shared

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
            result.wall_time = time.perf_counter() - started
            # Model.solve can finish here without solve_model's timing wrapper.
            spent = _timing.since(before)
            result.rust_time = min(spent["rust"], result.wall_time)
            result.python_time = result.wall_time - result.rust_time
        return result
    finally:
        elapsed = time.perf_counter() - started
        if result is None:
            _elapsed.set((id(model), started, elapsed))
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
