"""Try the level certificate before preparation, then resume main unchanged."""

import os
import time
from contextvars import ContextVar

from discopt._feature_markers import feature_marker

_elapsed = ContextVar("boolean_levels_elapsed", default=None)


def master_enabled():
    return os.environ.get("DISCOPT_BOOLEAN_EXACT", "1").strip().lower() in ("1", "true", "yes", "on")


def levels_enabled():
    return os.environ.get("DISCOPT_BOOLEAN_EXACT_LEVELS", "1").strip().lower() in ("1", "true", "yes", "on")


def attempt(entry):
    """Return a complete result or None; keep all state out of solve frames."""
    from discopt.modeling.core import _SOLVE_DEPTH, _polar_current_deadline

    public = "self" in entry
    # A public Model.solve already tried the caller's source. Its worker copies
    # this context, so neither it nor a nested transformed solve tries it again.
    if _SOLVE_DEPTH.get() != (1 if public else 0):
        return None
    _elapsed.set(None)
    # Match main: read both switches at each solve, including changes after import.
    if not master_enabled() or not levels_enabled():
        return None
    started = time.perf_counter()
    model = entry["self" if public else "model"]
    activity = {}
    result = None
    try:
        if (
            any(entry.get(k) is not None for k in (
                "solver", "milp_backend", "decomposition", "decomposition_structure",
                "nlp_bb", "initial_point", "initial_solution", "warm_start", "branching_rule",
                "milp_cuts", "lazy_constraints", "incumbent_callback", "cut_callback",
                "node_callback", "subnlp_options", "gdp_options", "ipopt_options", "pounce_options",
            ))
            or entry.get("kwargs")
            or any(entry.get(k) for k in ("stream", "sensitivity", "validate", "llm"))
            or entry.get("threads", 1) != 1
            or entry.get("nlp_solver", "pounce") != "pounce"
            or entry.get("subnlp_backend", "auto") != "auto"
            or entry.get("gdp_method", "big-m") != "big-m"
        ):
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
        return result
    finally:
        elapsed = time.perf_counter() - started
        _elapsed.set((id(model), started, elapsed))
        # Ordinary solving also imports validation. Defer that shared import
        # until a complete witness exists, and keep it out of incremental cost.
        feature_marker("boolean-levels", applicable=activity.get("applicable", False),
                       acted=result is not None,
                       seconds=max(0.0, elapsed - activity.get("shared_import_seconds", 0.0)))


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
