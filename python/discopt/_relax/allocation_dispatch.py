"""Allocation pre-step; returns before the unchanged ordinary solve starts."""

from __future__ import annotations

import os
import time

ROOT_ENABLED = os.environ.get("DISCOPT_ALLOCATION_PROJECTION_MASTER", "0").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
CONE_ENABLED = os.environ.get("DISCOPT_ROTATED_CONE_ORACLE", "1").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
if ROOT_ENABLED:
    from . import allocation_projection as root


def prepare(signature, args, kwargs):
    if ROOT_ENABLED:
        args, kwargs = root.pre_step(signature, args, kwargs)
        state = root._ACTIVE.get()
        if state is not None and state.started is not None and state.limit is not None:
            if time.perf_counter() >= state.started + state.limit:
                from discopt.solver import SolveResult

                return SolveResult(status="time_limit", bound=None, bound_valid=False), args, kwargs
    return None, args, kwargs


def anchor(now, model):
    if ROOT_ENABLED:
        state = root._ACTIVE.get()
        if (
            state is not None
            and state.model is model
            and state.started is not None
            and state.anchor_pending
        ):
            state.anchor_pending = False
            # Other main pre-steps may already deduct their own time from
            # time_limit. Charge only allocation work missing from this clock;
            # an earlier clock owner may already include part or all of it.
            return now - min(state.gate_seconds, max(0.0, now - state.started))
    return now


def report_wall(result, elapsed):
    state = root._ACTIVE.get() if ROOT_ENABLED else None
    if state is not None and state.attempted:
        result.wall_time = elapsed
        return elapsed
    return result.wall_time or elapsed


def cone_acted():
    if ROOT_ENABLED:
        state = root._ACTIVE.get()
        if state is not None:
            state.old_acted = True


def cone_evaluator(model):
    from discopt._tape_nlp_evaluator import build_evaluator, jax_fallback_evaluator

    target = model._rotated_cone_nlp_model
    evaluator = build_evaluator(target, lambda: jax_fallback_evaluator(target))
    evaluator._rotated_cone_source = model._rotated_cone_source
    evaluator._rotated_cone_bound_evaluator = model._rotated_cone_bound_evaluator
    evaluator._rotated_cone_bound_evaluator._allocation_cone_bound = True
    return evaluator


def clock_start(model, original):
    """Compose main's Boolean clock with the allocation-owned work charge."""
    from discopt import _boolean_levels_entry

    return anchor(_boolean_levels_entry.clock_start(model, original), model)
