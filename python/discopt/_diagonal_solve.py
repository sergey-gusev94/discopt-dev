"""Bounded original-coordinate diagonal QP route on one captured source.

The existing numerical convex bound producer and native tree own relaxation
floors and frontier accounting. Strict original rows own primal acceptance.
No exact-real optimality or general numerical primal restoration is implied.
"""

from __future__ import annotations

import math
import time

import numpy as np
import scipy.sparse as sp

from discopt._certified_views import SourceRefusal


def _reserve(rep, n, m, *, backend=False):
    # Conservative payload envelope for detached arrays, tree import/export and
    # child storage. Backend admission also charges dense Q/row conversions and
    # their copies before the existing consumer can allocate them. This is a
    # payload limit, not a claim about allocator/backend factorization overhead.
    payload = 1024 * (n + m + 1)
    if backend:
        payload += 128 * (n + m + 1) ** 2
    rep.reserve_exact_work(n + m + 1, payload)


def _point(op, point, lower, upper, c, q, d, integer, *, rows=(None, None, None, None)):
    from discopt._certified_solve import _checked_point
    from discopt.solver import _checked_recovery_point

    rep = op.repr
    _reserve(rep, rep.n_vars, rep.n_constraints)
    x = np.array(point, dtype=np.float64, copy=True)
    if x.shape != (rep.n_vars,) or not np.isfinite(x).all():
        return None
    # Check raw integrality before exact pins. Pinned points must pass all
    # original rows and the actual child box again; the raw point proves neither.
    if any(abs(x[j] - round(x[j])) > 1e-6 for j in integer):
        return None
    for j in integer:
        x[j] = round(x[j])
    if np.any(x < lower) or np.any(x > upper) or not _checked_point(rep, x):
        return None
    now = time.perf_counter()
    deadline = now + op.remaining_time()
    checked = _checked_recovery_point(x, c, d, q, lower, upper, *rows, deadline=deadline)
    if checked is None:
        return None
    matrix_value, x = checked
    source_value = rep.diagonal_value(x.tolist())
    if abs(matrix_value - source_value) > 1e-8 * max(1.0, abs(source_value)):
        raise SourceRefusal("matrix and original objective point values disagree")
    op.remaining_time()
    return x, source_value


def solve_diagonal(op, view, opts):
    from discopt import _rust
    from discopt.modeling.core import SolveResult
    from discopt.solver import _structured_node_recovery

    rep = op.repr
    n, m = rep.n_vars, rep.n_constraints
    # Admit sparse triplets, CSR/index/indptr buffers and split row copies before
    # staging. nnz can be n*m even when no search node will be requested.
    _reserve(rep, n, m, backend=True)
    d, linear, curvature = view
    c, qdiag = np.zeros(n), np.zeros(n)
    for j, a in linear:
        c[j] = a
    for j, a in curvature:
        qdiag[j] = a
    q = sp.diags(qdiag, format="csr")
    original_lo = [rep.var_lb(j)[0] for j in range(n)]
    original_hi = [rep.var_ub(j)[0] for j in range(n)]
    projected = rep.in_tree_presolve(
        original_lo, original_hi, node_depth=0, depth_stride=1, max_iter=16
    )
    stats = {
        "exact_projection": {
            "input_lb": original_lo,
            "input_ub": original_hi,
            "derived_lb": np.asarray(projected["lb"]).tolist(),
            "derived_ub": np.asarray(projected["ub"]).tolist(),
            "premises": "captured-original-domain",
        },
        "numerical_policy": "convex-node-dual; native-frontier; strict-original-primal",
        "objective_value_policy": "canonical-binary64-multiply-add",
        "coordinate_map": "original; no shift or reflection",
        "backend": "pounce.solve_qp; verified convex bound producer",
        "backend_source_rows": list(range(m)),
    }
    if projected["infeasible"]:
        return SolveResult(
            status="infeasible",
            bound_valid=False,
            gap_certified=False,
            infeasibility_certificate={"kind": "exact-source-projection"},
            solver_stats=stats,
            algorithm_route="source-bound:exact-projection",
        )
    lo, hi = np.asarray(projected["lb"]), np.asarray(projected["ub"])
    # The first pilot has no origin transformation. Refuse ambiguous infinity,
    # unsupported tiny entries, large numerical payloads and open working boxes.
    # Original finite domains are retained, even when exact implications tighten
    # the private working box below the backend's magnitude boundary.
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise SourceRefusal("diagonal route requires a finite working box")
    if np.any(np.abs(lo) >= 1e15) or np.any(np.abs(hi) >= 1e15):
        raise SourceRefusal("working bound exceeds qualified diagonal backend range")
    row_indices, columns, values, rhs, senses = [], [], [], [], []
    for i in range(m):
        side, terms = rep.exact_row_view(i)
        rhs.append(side)
        sense = rep.constraint_sense(i)
        senses.append(sense)
        for j, a in terms:
            row_indices.append(i)
            columns.append(j)
            values.append(-a if sense == ">=" else a)
        if sense == ">=":
            rhs[-1] = -side
    for entries in (c, qdiag, np.asarray(values), np.asarray(rhs)):
        if np.any(~np.isfinite(entries)) or np.any(np.abs(entries) >= 1e15):
            raise SourceRefusal("diagonal backend magnitude admission failed")
    for entries in (c, qdiag, np.asarray(values)):
        if np.any((entries != 0) & (np.abs(entries) <= 1e-12)):
            raise SourceRefusal("diagonal backend cannot retain a tiny nonzero coefficient")
    if not math.isfinite(d) or abs(d) >= 1e15:
        raise SourceRefusal("diagonal backend offset admission failed")
    matrix = sp.csr_matrix((values, (row_indices, columns)), shape=(m, n))
    equal = np.asarray([s == "==" for s in senses], dtype=bool)
    rhs = np.asarray(rhs)
    ae, be = (matrix[equal], rhs[equal]) if equal.any() else (None, None)
    au, bu = (matrix[~equal], rhs[~equal]) if (~equal).any() else (None, None)
    rows = (au, bu, ae, be)
    integer = [j for j, kind in enumerate(rep.var_types()) if kind != "continuous"]
    tree = _rust.PyTreeManager(
        n, lo.tolist(), hi.tolist(), integer, [1] * len(integer), "best_first"
    )
    tree.initialize()
    initial = opts.get("initial_solution")
    if initial is not None:
        candidate = _point(
            op,
            [float(initial[name]) for name in rep.var_names()],
            lo,
            hi,
            c,
            q,
            d,
            integer,
            rows=rows,
        )
        if candidate is not None:
            tree.inject_incumbent(*candidate)
    max_nodes = max(0, int(opts.get("max_nodes", 100_000)))
    count = 0
    contradicted = False
    while not tree.is_finished() and count < max_nodes:
        _reserve(rep, n, m, backend=True)
        lower, upper, ids, _ = tree.export_batch(1)
        if len(ids) == 0:
            break
        now = time.perf_counter()
        deadline = now + op.remaining_time()
        rec = _structured_node_recovery(
            lower[0], upper[0], c, d, au, bu, ae, be, Q=q, deadline=deadline
        )
        op.remaining_time()
        count += 1
        floor, primal, point, feasible, empty = -np.inf, np.nan, np.full(n, np.nan), False, False
        if rec is not None:
            empty = rec.certified_infeasible
            if rec.lower_bound is not None and np.isfinite(rec.lower_bound):
                floor = rec.lower_bound
            if rec.point is not None:
                point = np.asarray(rec.point)
                candidate = _point(op, point, lower[0], upper[0], c, q, d, integer, rows=rows)
                if candidate is not None:
                    point, primal = candidate
                    feasible = True
        # Crossed values revoke dual authority rather than clamping a floor.
        if np.isfinite(primal) and floor > primal:
            contradicted = True
            floor = -np.inf
        op.remaining_time()
        tree.import_results(
            ids,
            np.array([floor]),
            np.array([point]),
            np.array([feasible]),
            np.array([empty]),
            primal_values=np.array([primal]),
        )
        tree.process_evaluated()
        op.remaining_time()
    _reserve(rep, n, m)
    final = tree.stats()
    incumbent = tree.incumbent()
    candidate = (
        None if incumbent is None else _point(op, incumbent[0], lo, hi, c, q, d, integer, rows=rows)
    )
    point, value = (None, None) if candidate is None else candidate
    bound = float(final["global_lower_bound"])
    drift = candidate is not None and abs(value - incumbent[1]) > 1e-8 * max(1.0, abs(value))
    if (
        contradicted
        or final["bound_contradicted"]
        or drift
        or not math.isfinite(bound)
        or (value is not None and bound > value)
    ):
        bound = None
    gap = (
        None
        if value is None or bound is None
        else (value - bound) / max(1.0, abs(value), abs(bound))
    )
    # Tree exhaustion alone never means optimal: unbranchable regions can hold
    # unresolved floors. Apply the same numerical closure rule as the consumer.
    closed = (
        value is not None
        and bound is not None
        and 0 <= value - bound <= 1e-8 * max(1.0, abs(value))
    )
    stats.update(
        {
            "native_tree": final,
            "relaxation_calls": count,
            "global_bound_qualified": bound is not None,
        }
    )
    result = SolveResult(
        status="optimal" if closed else ("feasible" if point is not None else "unknown"),
        objective=value,
        bound=bound,
        gap=gap,
        x=None
        if point is None
        else {name: np.asarray(point[j]) for j, name in enumerate(rep.var_names())},
        bound_valid=bound is not None,
        gap_certified=closed,
        bound_source="bnb_tree" if bound is not None else None,
        termination="gap" if closed else ("unresolved" if tree.is_finished() else "node_limit"),
        node_count=count,
        solver_stats=stats,
        algorithm_route="source-bound:convex-diagonal-native-tree",
    )
    # The public result owner normalizes sentinel/nonfinite bounds and flags.
    # A raw tree closure cannot survive removal of either public gap endpoint
    # or its authority. Check the normalized tuple, never bypass its guard.
    if result.status == "optimal" and (
        result.objective is None
        or result.bound is None
        or not result.bound_valid
        or not result.gap_certified
    ):
        result.status = "feasible" if result.x is not None else "unknown"
        result.termination = "unresolved"
    result.solver_stats["global_bound_qualified"] = result.bound_valid
    op.remaining_time()
    return result
