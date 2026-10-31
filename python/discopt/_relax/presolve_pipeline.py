"""Compatibility entry to the shared native exact presolve operation.

Only scalar exact implied projection is active, including the FBBT adapters.
Other named passes report deliberate suspension without rewriting the source.
The operation retains source/refusal/domain lineage and original row slots.
Python pass orchestration, reverse-AD tightening and bound writes to the live
model are suspended at their owning entries.
"""

from __future__ import annotations

from typing import Any


def run_root_presolve(
    model_repr,
    *,
    eliminate: bool = True,
    aggregate: bool = True,
    redundancy: bool = True,
    polynomial: bool = False,
    implied_bounds: bool = True,
    scaling: bool = False,
    cliques: bool = False,
    reduced_cost: bool = False,
    reduced_cost_info: dict | None = None,
    reduction_constraints: bool = False,
    coefficient_strengthening: bool = True,
    factorable_elim: bool = True,
    fbbt: bool = True,
    fbbt_fixed_point: bool = False,
    fbbt_max_iter: int = 20,
    fbbt_tol: float = 1e-8,
    simplify: bool = True,
    probing: bool = True,
    max_iterations: int = 16,
    time_limit_ms: int = 0,
    python_passes=None,
) -> tuple[Any, dict]:
    """Run requested compatibility passes under the existing native owner.

    Pass flags retain their names; suspended transforms have no effect and are
    identified in native deltas. ``implied_bounds`` and scalar FBBT adapters
    share exact affine projection, the earliest deadline and cumulative work.
    Returned stats preserve original/private domain and contradiction typing.
    """
    pass_names: list[str] = []
    if eliminate:
        pass_names.append("eliminate")
    if factorable_elim:
        pass_names.append("factorable_elim")
    if aggregate:
        pass_names.append("aggregate")
    if redundancy:
        pass_names.append("redundancy")
    if polynomial:
        pass_names.append("polynomial_reform")
    if simplify:
        pass_names.append("simplify")
    if coefficient_strengthening:
        pass_names.append("coefficient_strengthening")
    if scaling:
        pass_names.append("scaling")
    if implied_bounds:
        pass_names.append("implied_bounds")
    if fbbt:
        pass_names.append("fbbt")
    if fbbt_fixed_point:
        pass_names.append("fbbt_fixed_point")
    if probing:
        pass_names.append("probing")
    if cliques:
        pass_names.append("cliques")
    if reduced_cost:
        pass_names.append("reduced_cost_fixing")
    if reduction_constraints:
        pass_names.append("reduction_constraints")

    if not pass_names and not python_passes:
        return model_repr, {}

    if python_passes:
        # A3 handshake path: interleave Python passes between Rust
        # orchestrator sweeps to a fixed point.
        from discopt._relax.presolve.orchestrator import run_orchestrated_presolve

        new_repr, raw = run_orchestrated_presolve(
            model_repr,
            rust_passes=pass_names,
            python_passes=python_passes,
            max_iterations=max_iterations,
            time_limit_ms=time_limit_ms,
            rust_kwargs={
                "fbbt_max_iter": fbbt_max_iter,
                "fbbt_tol": fbbt_tol,
                "reduced_cost_info": reduced_cost_info,
            },
        )
    else:
        new_repr, raw = model_repr.presolve(
            passes=pass_names,
            max_iterations=max_iterations,
            time_limit_ms=time_limit_ms,
            work_unit_budget=0,
            fbbt_max_iter=fbbt_max_iter,
            fbbt_tol=fbbt_tol,
            reduced_cost_info=reduced_cost_info,
        )

    stats: dict = {
        "iterations": raw["iterations"],
        "terminated_by": raw["terminated_by"],
        "deltas": list(raw["deltas"]),
        # #907: sub-FEAS_TOL bound crossings repaired rather than mistaken for
        # infeasibility. Surfaced, not absorbed — a rising count is a numerical
        # smell, and before #907 each such event aborted the whole presolve.
        "subtol_crossings_repaired": raw.get("subtol_crossings_repaired", 0),
    }

    for key in (
        "domain_scope",
        "domain_contradiction",
        "input_domain_lb",
        "input_domain_ub",
        "source_row_contradiction",
        "source_refusal",
    ):
        if key in raw:
            stats[key] = raw[key]

    # Synthesize legacy per-pass dicts from the delta log for backward
    # compatibility with callers that grep for "elimination",
    # "polynomial", "fbbt".
    elim_total = {"variables_fixed": 0, "constraints_removed": 0, "candidates_examined": 0}
    poly_total = {
        "constraints_rewritten": 0,
        "constraints_skipped": 0,
        "aux_variables_introduced": 0,
        "aux_constraints_introduced": 0,
        "aux_bounds_derived": 0,
    }
    agg_total: dict = {
        "variables_aggregated": 0,
        "equalities_dropped": 0,
        "candidates_examined": 0,
        "aggregations": [],
    }
    redundancy_total = {
        "constraints_removed": 0,
        "pairs_examined": 0,
    }
    implied_total = {
        "bounds_tightened": 0,
        "linear_rows_examined": 0,
    }
    scaling_total: dict = {
        "row_scales": None,
        "col_scales": None,
        "linear_rows_sampled": 0,
        # The two "is this model badly scaled?" numbers. The Rust pass has
        # always computed them; until now the adapter kept only
        # `linear_rows_sampled` and dropped both here, which is why no
        # caller could see them.
        "worst_row_dynamic_range": None,
        "worst_col_dynamic_range": None,
    }
    cliques_total: dict = {
        "edges": [],
        "linear_rows_scanned": 0,
    }
    rcf_total: dict = {
        "bounds_tightened": 0,
        "vars_fixed": [],
        "blocks_examined": 0,
    }
    rc_total: dict = {
        "bounds_tightened": 0,
        "vars_fixed_to_zero": [],
        "constraints_made_redundant": [],
    }
    for d in raw["deltas"]:
        if d["pass_name"] == "eliminate":
            elim_total["constraints_removed"] += len(d.get("constraints_removed", []))
            elim_total["candidates_examined"] += int(d.get("work_units", 0))
            elim_total["variables_fixed"] += int(d.get("bounds_tightened", 0)) // 2
        elif d["pass_name"] == "polynomial_reform":
            poly_total["aux_variables_introduced"] += int(d.get("aux_vars_introduced", 0))
            poly_total["aux_constraints_introduced"] += int(d.get("aux_constraints_introduced", 0))
        elif d["pass_name"] == "aggregate":
            entries = d.get("vars_aggregated", []) or []
            agg_total["variables_aggregated"] += len(entries)
            agg_total["equalities_dropped"] += len(d.get("constraints_removed", []))
            agg_total["candidates_examined"] += int(d.get("work_units", 0))
            agg_total["aggregations"].extend(entries)
        elif d["pass_name"] == "redundancy":
            redundancy_total["constraints_removed"] += len(d.get("constraints_removed", []))
            redundancy_total["pairs_examined"] += int(d.get("work_units", 0))
        elif d["pass_name"] == "implied_bounds":
            implied_total["bounds_tightened"] += int(d.get("bounds_tightened", 0))
            implied_total["linear_rows_examined"] += int(d.get("work_units", 0))
        elif d["pass_name"] == "scaling":
            if d.get("row_scales") is not None:
                scaling_total["row_scales"] = list(d["row_scales"])
            if d.get("col_scales") is not None:
                scaling_total["col_scales"] = list(d["col_scales"])
            if d.get("worst_row_dynamic_range") is not None:
                scaling_total["worst_row_dynamic_range"] = float(d["worst_row_dynamic_range"])
            if d.get("worst_col_dynamic_range") is not None:
                scaling_total["worst_col_dynamic_range"] = float(d["worst_col_dynamic_range"])
            scaling_total["linear_rows_sampled"] = int(d.get("work_units", 0))
        elif d["pass_name"] == "cliques":
            edges = d.get("cliques", []) or []
            cliques_total["edges"] = list(edges)
            cliques_total["linear_rows_scanned"] = int(d.get("work_units", 0))
        elif d["pass_name"] == "reduced_cost_fixing":
            rcf_total["bounds_tightened"] += int(d.get("bounds_tightened", 0))
            rcf_total["blocks_examined"] += int(d.get("work_units", 0))
            rcf_total["vars_fixed"].extend(d.get("vars_fixed", []) or [])
        elif d["pass_name"] == "reduction_constraints":
            rc_total["bounds_tightened"] += int(d.get("bounds_tightened", 0))
            rc_total["vars_fixed_to_zero"].extend(idx for idx, _ in (d.get("vars_fixed", []) or []))
            # #1053: these rows are *detected* redundant, not removed --
            # `reduction_constraints` is a BoundsOnly pass. They moved
            # from `constraints_removed` (which now means "actually
            # gone", and drives the orchestrator's fixed point) to
            # `redundant_constraints`.
            rc_total["constraints_made_redundant"].extend(d.get("redundant_constraints", []) or [])
    if eliminate:
        stats["elimination"] = elim_total
    if aggregate:
        stats["aggregation"] = agg_total
    if redundancy:
        stats["redundancy"] = redundancy_total
    if implied_bounds:
        stats["implied_bounds"] = implied_total
    if scaling:
        stats["scaling"] = scaling_total
    if cliques:
        stats["cliques"] = cliques_total
    if reduced_cost:
        stats["reduced_cost_fixing"] = rcf_total
    if reduction_constraints:
        stats["reduction_constraints"] = rc_total
    if polynomial:
        stats["polynomial"] = poly_total
    if fbbt:
        stats["fbbt"] = {"lb": raw["bounds_lo"], "ub": raw["bounds_hi"]}

    # The orchestrator's final box, and whether it is safe to adopt as a
    # *declared* model box (#1061).
    #
    # ``raw["bounds_lo"/"bounds_hi"]`` is the orchestrator's ``ctx.bounds``: the
    # accumulated result of every bound-deriving pass, aligned with the returned
    # repr's blocks. The Rust side deliberately does not write it into the repr
    # (see the NOTE at the end of ``presolve::orchestrator::run``), so
    # ``propagate_bounds_to_model`` -- which reads only the repr -- has never
    # seen it. On the MINLPLib syn/rsyn class that made root bound tightening a
    # complete no-op: FBBT derives a finite upper bound for all 83-169
    # unbounded continuous variables and every one of them was discarded.
    #
    # Most passes here are *feasibility*-based: their bounds hold for every
    # feasible point, so narrowing the declared box to them excludes nothing.
    # ``reduced_cost_fixing`` and ``reduction_constraints`` are not -- they are
    # cutoff/incumbent-derived, valid only for finding an *optimal* point. Those
    # must never become declared bounds (a later re-solve against a different
    # cutoff would read them as a false infeasibility), so they are flagged and
    # ``propagate_bounds_to_model`` refuses them outright rather than quietly
    # applying a box it cannot justify.
    stats["bounds_lo"] = raw["bounds_lo"]
    stats["bounds_hi"] = raw["bounds_hi"]
    stats["bounds_optimality_derived"] = bool(reduced_cost or reduction_constraints)

    return new_repr, stats


def propagate_bounds_to_model(model, model_repr, presolve_stats: dict | None = None) -> int:
    """Original source is immutable; unqualified inference cannot write it."""
    from discopt._certified_views import suspend

    suspend("propagate_bounds_to_model")


def run_reverse_ad_tightening(
    model,
    *,
    max_iter: int = 25,
    tol: float = 1e-9,
) -> int:
    """Original source is immutable; unqualified inference cannot write it."""
    from discopt._certified_views import suspend

    suspend("run_reverse_ad_tightening")


__all__ = [
    "run_root_presolve",
    "propagate_bounds_to_model",
    "run_reverse_ad_tightening",
]
