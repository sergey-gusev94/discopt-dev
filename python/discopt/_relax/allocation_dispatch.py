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
    if not CONE_ENABLED:
        return None, args, kwargs
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    o = bound.arguments
    # Preserve the existing cone route's option ownership. Unsupported requests
    # go to the unchanged ordinary dispatcher.
    rejected = (
        "solver",
        "decomposition",
        "decomposition_structure",
        "warm_start",
        "ipopt_options",
        "pounce_options",
        "sparse",
        "pounce_scaling",
        "highs_options",
        "root_cut_rounds",
        "root_cut_max",
        "lazy_constraints",
        "incumbent_callback",
        "node_callback",
        "cut_callback",
    )
    if (
        any(o.get(k) is not None for k in rejected)
        or o.get("nlp_bb") is not None
        or {k: v for k, v in o.get("kwargs", {}).items() if k != "tuning" or v is not None}
    ):
        return None, args, kwargs
    expected = {
        "in_tree_presolve_stride": 1,
        "rlt": "auto",
        "cuts": "auto",
        "mccormick_bounds": "auto",
        "presolve": True,
        "subnlp_enabled": True,
        "subnlp_backend": "auto",
        "subnlp_frequency": 20,
        "subnlp_max_calls": 200,
        "nlp_solver": "pounce",
    }
    if any(o.get(k) != v for k, v in expected.items()) or any(
        o.get(k)
        for k in (
            "record_decomposition",
            "lagrangian_bound",
            "cutting_planes",
            "psd_cuts",
            "rlt_cuts",
            "presolve_polynomial",
            "presolve_reverse_ad",
            "eigenvalue_root_bound",
            "subnlp_options",
        )
    ):
        return None, args, kwargs
    from discopt import solver

    if (
        os.environ.get("DISCOPT_NLP_EVAL", "tape") != "tape"
        or solver._native_nlp_enabled({})
        or not solver._convex_stall_abstain_enabled()
        or not solver._convex_node_safe_bound_enabled()
    ):
        return None, args, kwargs
    from .rotated_cone import prepare as cones

    started = time.perf_counter()
    limit = float(o["time_limit"])
    model = cones(
        o["model"], deadline=lambda: time.perf_counter() >= started + limit, report=not ROOT_ENABLED
    )
    if ROOT_ENABLED:
        state = root._ACTIVE.get()
        if state is not None:
            state.gate_seconds += time.perf_counter() - started
            state.old_acted |= model is not o["model"]
    if model is o["model"]:
        return None, args, kwargs
    remaining = max(0.0, limit - (time.perf_counter() - started))
    solver._carry_solve_clocks(o["model"], model)
    solver._declare_route("nlp-bb: discopt nonlinear branch and bound (rotated-cone convex oracle)")
    route_started = time.perf_counter()
    result = solver._solve_nlp_bb(
        model,
        remaining,
        o["gap_tolerance"],
        o["batch_size"],
        o["strategy"],
        o["max_nodes"],
        route_started,
        o["nlp_solver"],
        initial_point=o["initial_point"],
        in_tree_presolve_stride=o["in_tree_presolve_stride"],
        rens_enabled=False,
        _lns_enabled=False,
        precomputed_is_convex=True,
        incumbent_time_extension=o["incumbent_time_extension"],
        abs_gap_tol=solver._resolve_abs_gap_tolerance(o["abs_gap_tolerance"]),
    )
    result = model._rotated_cone_source.finalize(
        result, o["gap_tolerance"], solver._resolve_abs_gap_tolerance(o["abs_gap_tolerance"])
    )
    return result, args, kwargs


def cone_evaluator(model):
    from discopt._tape_nlp_evaluator import build_evaluator, jax_fallback_evaluator

    target = model._rotated_cone_nlp_model
    evaluator = build_evaluator(target, lambda: jax_fallback_evaluator(target))
    evaluator._rotated_cone_source = model._rotated_cone_source
    evaluator._rotated_cone_bound_evaluator = model._rotated_cone_bound_evaluator
    evaluator._rotated_cone_bound_evaluator._allocation_cone_bound = True
    return evaluator
