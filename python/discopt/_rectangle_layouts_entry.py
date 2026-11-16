"""Import-time availability and completed preparation for rectangle layouts.

Nothing in this module depends on modeling classes or numerical packages. An
initially disabled feature cannot be enabled by a later environment change.
Enabled by default after the class G benchmark decision; set
DISCOPT_RECTANGLE_LAYOUTS=0 before importing discopt to opt out.
"""

import math
import os
import sys
import time

AVAILABLE = os.environ.get("DISCOPT_RECTANGLE_LAYOUTS", "1") == "1"


def prepare(entry):
    """Return a certificate, remaining time after an admitted failure, or None.

    A structural refusal leaves the caller's budget untouched. An admitted
    attempt pays its elapsed time even if verification later refuses.
    """
    if not AVAILABLE or os.environ.get("DISCOPT_RECTANGLE_LAYOUTS", "1") != "1":
        return None
    # These modules already own the solve contexts. Do not import the solver
    # merely to run a standalone gate or an import-availability check.
    debug = sys.modules.get("discopt.debug")
    solver = sys.modules.get("discopt.solver")
    if (debug is not None and debug._suppressed()) or (
        solver is not None
        and (solver._IPX_CHEAP_FIRST_IN_PROBE.get() or solver._IPX_RACE_ARM.get() is not None)
    ):
        return None
    started = time.perf_counter()
    applicable = acted = False
    qps = maps = 0
    budget = None
    try:
        if (
            entry.get("solver") not in (None, "bb")
            or not entry.get("presolve", True)
            or any(
                entry.get(k) is not None
                for k in (
                    "lazy_constraints",
                    "incumbent_callback",
                    "node_callback",
                    "cut_callback",
                    "decomposition",
                    "decomposition_structure",
                    "milp_backend",
                    "initial_point",
                    "warm_start",
                )
            )
            or entry.get("nlp_bb") is True
            or entry.get("kwargs")
            or os.environ.get("DISCOPT_NLP_EVAL", "tape").strip().lower() == "jax"
        ):
            return None
        limit = float(entry["time_limit"])
        if not limit > 0:
            return None
        from fractions import Fraction as Q

        from discopt.solvers.rectangle_layouts import (
            Budget,
            Layout,
            Refusal,
            down,
            epsilon_enclosed,
            search,
            up,
        )

        budget = Budget(min(2.0, limit))
        budget.deadline = started + min(2.0, limit)
        layout = Layout(entry["model"], budget)
        applicable = True
        point, lower, maps = search(layout, budget)
        x, value = layout.lift(point)
        bound = down(lower)
        if value - Q(bound) < 0 or value - Q(bound) > Q(1e-9):
            raise Refusal()
        import numpy as np

        from discopt._tape_nlp_evaluator import tape_backend_requested, try_build
        from discopt.validation.feasibility import verify_point

        # Cached native dispatch mutates the source LRU even if a later
        # check refuses. Build the selected native checker privately.
        if not tape_backend_requested():
            raise Refusal()
        # Tape construction also memoizes a read-only Rust representation.
        # Model.clone drops caches and preserves the stored algebra/order.
        checked_model = entry["model"].clone()
        evaluator = try_build(checked_model)
        if evaluator is None:
            raise Refusal()
        verdict = verify_point(
            checked_model, np.asarray(x), with_objective=True, evaluator=evaluator
        )
        budget.step()
        if not verdict.ok or verdict.objective is None:
            raise Refusal()
        objective = float(verdict.objective)
        if not math.isfinite(objective):
            raise Refusal()
        # Report an honestly ordered pair even if native pricing rounds a
        # few ulps below the exact value. The lower bound only moves down.
        bound = min(bound, math.nextafter(objective, -math.inf))
        from discopt.solver import _gap_values_converged, _resolve_abs_gap_tolerance

        abs_tol = _resolve_abs_gap_tolerance(entry.get("abs_gap_tolerance"))
        if not epsilon_enclosed(bound, value, objective, abs_tol):
            raise Refusal()
        if not _gap_values_converged(objective, bound, float(entry["gap_tolerance"]), abs_tol):
            raise Refusal()
        from discopt.modeling.core import SolveResult

        seconds = time.perf_counter() - started
        result = SolveResult(
            status="optimal",
            objective=objective,
            bound=bound,
            gap=abs(objective - bound) / max(abs(objective), abs(bound), 1e-10),
            x={v.name: np.asarray(z).reshape(v.shape) for v, z in zip(layout.variables, x)},
            wall_time=seconds,
            node_count=maps,
            python_time=seconds,
            bound_valid=True,
            gap_certified=True,
            bound_source="bnb_tree",
            algorithm_route="rectangle-layouts: optimal within objective-comparison precision",
            solver_stats={
                "rectanglelayouts/maps": maps,
                "rectanglelayouts/qps": budget.qps,
                "rectanglelayouts/absolute_enclosure": up(value - Q(bound)),
            },
        )
        acted = True
        return result
    except Exception:
        return max(0.0, limit - (time.perf_counter() - started)) if applicable else None
    finally:
        qps = budget.qps if budget is not None else 0
        if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
            print(f"[rectanglelayouts] maps={maps} qps={qps} precision_certificate={int(acted)}")
            print(
                f"[feature] name=rectanglelayouts applicable={int(applicable)} "
                f"acted={int(acted)} seconds={time.perf_counter() - started:.6f}"
            )
