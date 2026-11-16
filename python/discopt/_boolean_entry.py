"""Optional stages that finish before the baseline solve frame continues."""

import time
from contextvars import ContextVar

from discopt import _boolean_availability as availability
from discopt._feature_markers import feature_marker

_result = ContextVar("boolean_exact_result", default=None)


def take_result():
    result = _result.get()
    _result.set(None)
    return result


def attempt(entry):
    if not availability.enabled():
        return False
    started = time.perf_counter()
    activity = {}
    level_activity = {}
    level_started = None
    level_acted = False
    result = None
    try:
        if (
            any(
                entry.get(k) is not None
                for k in (
                    "solver",
                    "milp_backend",
                    "decomposition",
                    "decomposition_structure",
                    "nlp_bb",
                    "initial_point",
                    "warm_start",
                    "branching_rule",
                    "milp_cuts",
                    "lazy_constraints",
                    "incumbent_callback",
                    "cut_callback",
                    "node_callback",
                    "subnlp_options",
                    "gdp_options",
                    "ipopt_options",
                    "pounce_options",
                    "highs_options",
                )
            )
            or entry.get("kwargs")
            or entry.get("threads", 1) != 1
            or entry.get("nlp_solver", "pounce") != "pounce"
            or entry.get("subnlp_backend", "auto") != "auto"
            or entry.get("gdp_method", "big-m") != "big-m"
        ):
            return False
        from discopt.solvers.boolean_exact import try_solve_boolean

        stop = entry["_solve_t0"] + float(entry["time_limit"])
        result = try_solve_boolean(
            entry["model"],
            deadline=min(stop, time.perf_counter() + min(0.5, 0.05 * float(entry["time_limit"]))),
            emit_marker=False,
            activity=activity,
        )
        if result is None and availability.levels_enabled():
            level_started = time.perf_counter()
            from discopt.solvers.boolean_levels import try_solve_levels

            result = try_solve_levels(entry["model"], deadline=stop, activity=level_activity)
            level_acted = result is not None
            activity["applicable"] = activity.get("applicable", False) or level_activity.get(
                "applicable", False
            )
        if result is not None:
            result.wall_time = time.perf_counter() - entry["_solve_t0"]
            _result.set(result)
        return result is not None
    finally:
        level_seconds = 0.0 if level_started is None else time.perf_counter() - level_started
        feature_marker(
            "boolean-levels",
            applicable=level_activity.get("applicable", False),
            acted=level_acted,
            seconds=level_seconds,
        )
        feature_marker(
            "boolean-exact",
            applicable=activity.get("applicable", False),
            acted=result is not None,
            seconds=time.perf_counter() - started,
        )
