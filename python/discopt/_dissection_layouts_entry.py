"""Import-time availability and completed preparation for packing certificates.

No model dependency or numerical import belongs in this module. Its helpers
return before the ordinary recursive solve work, leaving baseline frames intact.
"""

import contextvars
import math
import os
import time

AVAILABLE = os.environ.get("DISCOPT_DISSECTION_LAYOUTS", "0") == "1"
CLOCK = time.perf_counter
_SCOPES = contextvars.ContextVar("dissection_layouts_scopes", default=())


def enabled():
    return AVAILABLE and os.environ.get("DISCOPT_DISSECTION_LAYOUTS", "0") == "1"


def begin(model):
    _SCOPES.set(
        _SCOPES.get() + (dict(model=model, analysis=None, reported=False) if enabled() else None,)
    )


def _current(model):
    stack = _SCOPES.get()
    state = stack[-1] if stack else None
    return state if state is not None and state["model"] is model else None


def _marker(state, acted):
    if state["reported"]:
        return
    state["reported"] = True
    r = state["analysis"]
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
        print(
            "[feature] name=dissection-layouts applicable=%d acted=%d seconds=%.9f"
            % (
                int(r is not None and r.applicable),
                int(acted),
                r.seconds if r is not None else 0.0,
            ),
            flush=True,
        )


def end(model):
    state = _current(model)
    if state is not None:
        _marker(state, False)
    _SCOPES.set(_SCOPES.get()[:-1])


def prepare(model, started, time_limit, options):
    state = _current(model)
    if (
        not enabled()
        or state is None
        or len(_SCOPES.get()) != 1
        or state["analysis"] is not None
        or time.perf_counter is not CLOCK
    ):
        return started
    before = CLOCK()
    if (
        options.get("stream")
        or not options.get("verify_incumbent", True)
        or options.get("solver") not in (None, "bb")
        or options.get("threads", 1) != 1
        or any(
            options.get(k) is not None
            for k in (
                "initial_solution",
                "warm_start",
                "lazy_constraints",
                "incumbent_callback",
                "node_callback",
                "cut_callback",
                "debug",
            )
        )
        or any(
            options.get("kwargs", {}).get(k) is not None
            and options.get("kwargs", {}).get(k) is not False
            for k in (
                "decomposition",
                "decomposition_structure",
                "ipopt_options",
                "pounce_options",
                "highs_options",
                "iteration_callback",
                "initial_point",
            )
        )
    ):
        return started
    from discopt.solvers.dissection_layouts import analyze

    state["analysis"] = analyze(
        model, max(0.0, min(5.0, float(time_limit)) - (CLOCK() - before) - 0.05)
    )
    state["analysis"].seconds = max(0.0, CLOCK() - before)
    state["started"] = started
    # Refused work is additive gate cost, not a reduction of ordinary route budgets.
    return started + (CLOCK() - before) if state["analysis"].floor is None else started


def finish(model, result):
    state = _current(model)
    if state is None or state["analysis"] is None or state["analysis"].floor is None:
        return result
    r = state["analysis"]
    before = CLOCK()
    acted = False
    try:
        if not enabled() or result.status not in (
            "optimal",
            "feasible",
            "time_limit",
            "node_limit",
            "iteration_limit",
            "unknown",
            "no_feasible_point",
        ):
            return result
        from fractions import Fraction

        from discopt.solvers._layout_proof import CAPTURE_WORK, MAX_WORK, Budget, Refuse
        from discopt.solvers.dissection_layouts import downward, fingerprint

        check = Budget(CLOCK() + 0.05, min(CAPTURE_WORK, max(0, MAX_WORK - r.work)))
        signature = fingerprint(model, check)
        r.work += check.work
        if signature != r.signature:
            raise Refuse("declared source changed")
        lower = downward(r.floor)
        if result.objective is not None:
            incumbent = float(result.objective)
            if not math.isfinite(incumbent) or Fraction(incumbent) < r.floor:
                raise Refuse("incumbent below the certificate")
            if Fraction(incumbent) - r.floor <= Fraction(1, 10**9):
                raise Refuse("paid floor is not an exact-optimum certificate")
        bound = result.bound
        if bound is not None and math.isnan(float(bound)):
            raise Refuse("nonfinite native bound")
        new_bound = max(lower, float(bound)) if bound is not None else lower
        root = getattr(result, "root_bound", None)
        new_root = (
            lower if root is None or (math.isfinite(float(root)) and float(root) < lower) else root
        )
        if new_bound == bound and new_root == root:
            raise Refuse("no stronger reported bound")
        from discopt.solvers._gap import reported_gap

        new_gap = reported_gap(result.objective, new_bound)
        new_root_gap = reported_gap(result.objective, new_root)
        stats = {
            **(result.solver_stats or {}),
            "dissection-layouts/floor": lower,
            "dissection-layouts/work": r.work,
            "dissection-layouts/lps": r.calls,
        }
        wall_time = max(float(result.wall_time or 0.0), CLOCK() - state["started"])
        # All fallible derivation precedes publication. A later instrumentation
        # failure cannot turn a published valid floor into a reported refusal.
        acted = True
        result.bound = new_bound
        result.root_bound = new_root
        result.gap = new_gap
        result.root_gap = new_root_gap
        result.solver_stats = stats
        result.wall_time = wall_time
    except (Refuse, MemoryError, OverflowError, ValueError) as exc:
        r.reason = str(exc)
    finally:
        r.seconds += max(0.0, CLOCK() - before)
        _marker(state, acted)
    return result
