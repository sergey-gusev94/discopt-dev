"""Ordinary solve dispatch with one detached source and explicit proof limits.

Affine models use the existing verified HiGHS LP backend. A nonlinear objective
with affine rows can search private integer boxes and return checked primal
points. A complete opaque native exact-label proof can close the original
root before numerical search; numerical search makes no global claim.
"""

from __future__ import annotations

import inspect
import itertools
import math
import time

import numpy as np

from discopt._certified_views import SourceRefusal


def _flat_result(rep, result):
    if result.x is None:
        return None
    return np.asarray([float(np.asarray(result.x[name])) for name in rep.var_names()])


def _checked_point(rep, x):
    if x.shape != (rep.n_vars,) or not np.isfinite(x).all():
        return False
    for j, kind in enumerate(rep.var_types()):
        if not rep.var_lb(j)[0] <= x[j] <= rep.var_ub(j)[0]:
            return False
        if kind == "binary" and x[j] not in (0.0, 1.0):
            return False
        if kind != "continuous" and x[j] != round(x[j]):
            return False
    return all(rep.exact_row(i, x.tolist()) is True for i in range(rep.n_constraints))


def _uncertified(result, reason):
    result.status = "feasible" if result.x is not None else "error"
    result.bound = result.root_bound = result.root_gap = result.gap = None
    result.bound_valid = result.gap_certified = False
    result.bound_source = None
    result.termination = None
    result.infeasibility_certificate = None
    result.solver_stats = dict(result.solver_stats or {})
    result.solver_stats["source_refusal"] = reason
    result.solver_stats["certificate_scope"] = None
    result.error = reason if result.x is None else None


def solve_entry(fn, model, args, kwargs, *, started=None):
    from discopt._source_capture import operation
    from discopt.modeling.core import SolveResult

    options = inspect.signature(fn).bind(model, *args, **kwargs)
    # Explicit options matter; defaults of suspended features grant no authority.
    opts = dict(options.arguments)
    opts.pop(next(iter(inspect.signature(fn).parameters)))
    extras = opts.pop("kwargs", {})
    opts.update(extras)
    start = time.perf_counter() if started is None else started
    limit = float(opts.get("time_limit", 3600.0))
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("time_limit must be finite and nonnegative")
    result = None
    label_proof = None
    label_attempted = False
    model._last_solve_result = None
    try:
        supported = {
            "time_limit",
            "threads",
            "deterministic",
            "max_nodes",
            "gap_tolerance",
            "abs_gap_tolerance",
            "initial_solution",
            "presolve",
            "solver",
            "nlp_bb",
            "lazy_constraints",
            "incumbent_callback",
            "node_callback",
            "cut_callback",
            "stream",
            "sensitivity",
        }
        unknown = set(opts) - supported
        if unknown:
            raise SourceRefusal(
                "options not qualified by the source-bound route: " + ", ".join(sorted(unknown))
            )
        if opts.get("solver") not in (None, "auto", "highs"):
            raise SourceRefusal("the requested solver has no source-bound dispatch adapter")
        if int(opts.get("threads", 1)) != 1:
            raise SourceRefusal("the source-bound route currently supports one thread")
        relative_gap = float(opts.get("gap_tolerance", 1e-4))
        absolute_gap = opts.get("abs_gap_tolerance")
        absolute_gap = 1e-6 if absolute_gap is None else float(absolute_gap)
        if (
            not math.isfinite(relative_gap)
            or not math.isfinite(absolute_gap)
            or min(relative_gap, absolute_gap) < 0
        ):
            raise ValueError("gap tolerances must be finite and nonnegative")
        for key in ("lazy_constraints", "incumbent_callback", "node_callback", "cut_callback"):
            if opts.get(key) is not None:
                raise SourceRefusal(f"{key}: live-source callbacks are not qualified")
        if opts.get("stream") or opts.get("sensitivity"):
            raise SourceRefusal("streaming and sensitivity need source-bound publication adapters")
        with operation(model, max(0.0, limit - (time.perf_counter() - start))) as op:
            rep = op.repr
            affine = rep.exact_affine(rep.objective_id()) is not None
            diagonal = None if affine else rep.exact_diagonal()
            rows_affine = all(rep.exact_affine(r) is not None for r in rep.constraint_ids())
            if not rows_affine:
                raise SourceRefusal("nonlinear row point authority is not qualified")
            contradiction = None
            for j in range(rep.n_vars):
                if rep.var_lb(j)[0] > rep.var_ub(j)[0]:
                    contradiction = {"kind": "original-domain", "column": j}
                    break
            if contradiction is None:
                for i in range(rep.n_constraints):
                    _, terms = rep.exact_row_view(i)
                    if not terms and rep.exact_row(i, [0.0] * rep.n_vars) is False:
                        contradiction = {"kind": "original-source-row", "row": i}
                        break
            if contradiction is not None:
                result = SolveResult(
                    status="infeasible",
                    gap_certified=False,
                    bound_valid=False,
                    infeasibility_certificate=contradiction,
                    algorithm_route="source-bound:exact-contradiction",
                )
            elif rep.n_vars == 0:
                value = rep.exact_value(rep.objective_id(), [])
                if value is None:
                    raise SourceRefusal("non-affine variable-free objective")
                result = SolveResult(
                    status="optimal",
                    objective=value,
                    bound=value,
                    gap=0.0,
                    x={},
                    bound_valid=True,
                    gap_certified=True,
                    bound_source="exact_affine",
                    algorithm_route="source-bound:constant-model",
                )
            elif affine and all(t == "continuous" for t in rep.var_types()):
                result = _solve_affine_lp(model, op)
            elif diagonal is not None:
                from discopt._diagonal_solve import solve_diagonal

                result = solve_diagonal(op, diagonal, opts)
            else:
                # Try only at the existing numerical dispatch boundary,
                # with the spent counters and earliest deadline intact.
                label_attempted = True
                op.prepare_exact_label()
                label_proof = rep.exact_label_root(op._scope_depth)
                if label_proof is None:
                    op.remaining_time()
                    result = _numerical_search(model, op, opts)
                else:
                    from discopt._rust import PyLabelRootProof

                    if type(label_proof) is not PyLabelRootProof:
                        raise SourceRefusal("exact_label returned a non-native proof")
                    value, original_point = label_proof.export(rep)
                    result = SolveResult._from_exact_label_root(
                        op, label_proof, value, original_point, start
                    )
                    op.stage_exact_label(result, label_proof, start)
            # Native proof checks the full original point/scalar itself.
            # In particular, checked_value must not replace its exact scalar.
            point = None if label_proof is not None else _flat_result(rep, result)
            if point is not None and not _checked_point(rep, point):
                result.x = None
                result.objective = None
                _uncertified(result, "returned point failed exact source rows or original domain")
            if point is not None and result.x is not None and affine:
                result.objective = rep.exact_value(rep.objective_id(), point.tolist())
            elif point is not None and result.x is not None:
                result.objective = (
                    rep.diagonal_value(point.tolist())
                    if diagonal is not None
                    else rep.checked_value(rep.objective_id(), point.tolist())
                )
                if result.objective is None:
                    result.x = None
                    _uncertified(result, "objective point domain is undefined or unqualified")
            if (
                label_proof is None
                and result.status == "optimal"
                and result.objective is not None
                and result.bound is not None
            ):
                difference = abs(result.objective - result.bound)
                relative = difference / max(abs(result.objective), abs(result.bound), 1e-10)
                if difference > absolute_gap and relative > relative_gap:
                    result.status = "feasible"
                    result.gap_certified = False
                result.gap = relative
            # Successful scope exit validates before result/cache publication,
            # including when this solve reuses an enclosing operation.
            result.solver_stats = dict(result.solver_stats or {})
            result.solver_stats["exact_source"] = rep.exact_status()
            result.solver_stats["source_sha256"] = op.source_sha256
            result.solver_stats["source_capture_count"] = op.capture_count
            result.solver_stats["publication_capture_count"] = op.publication_capture_count
            result.solver_stats["operation_reuse_count"] = op.operation_reuse_count
            result.solver_stats["original_rows"] = rep.n_constraints
            result.solver_stats["source_domain"] = {
                "lb": [rep.var_lb(j)[0] for j in range(rep.n_vars)],
                "ub": [rep.var_ub(j)[0] for j in range(rep.n_vars)],
            }
            result.solver_stats["source_point_checked"] = result.x is not None
            result.solver_stats["certificate_scope"] = (
                "captured-original-domain"
                if result.bound_valid or result.infeasibility_certificate is not None
                else None
            )
            result.solver_stats["primal_scope"] = (
                "captured-original-domain" if result.x is not None else None
            )
            result.solver_stats["suspended_transforms"] = True
            result.solver_stats["result_wall_time_stage"] = (
                "through-latest-label-publication" if label_proof is not None
                else "after-final-source-publication"
            )
            result.solver_stats["exact_source_stage"] = "before-current-source-publication"
            result._model = model
        if label_proof is None:
            result.wall_time = time.perf_counter() - start
            result.solver_stats["publication_capture_count"] = op.publication_capture_count
            if result.x is not None:
                model._last_solve_result = result
    except (SourceRefusal, RuntimeError, TypeError, ValueError, KeyError) as exc:
        # No extraction or backend exception can restart the legacy solve ladder.
        if result is None:
            result = SolveResult(status="error", gap_certified=False, bound_valid=False)
        model._last_solve_result = None
        if label_attempted:
            result.solver_stats = dict(result.solver_stats or {})
            result._withdraw_exact_label(str(exc))
            # Diagnostic only: no failure snapshot can restore proof authority.
            # exact_status reports the existing owner, including its first
            # refusal, without admitting or restarting an exact operation.
            result.solver_stats["source_refusal"] = str(exc)
            result.solver_stats["global_bound_qualified"] = False
            result.solver_stats["exact_source"] = rep.exact_status()
            result.solver_stats["exact_source_stage"] = "after-label-failure-withdrawal"
        else:
            result.x = None
            result.objective = None
            _uncertified(result, str(exc))
        result._model = model
        result.wall_time = time.perf_counter() - start
    return result


def _numerical_search(model, op, opts):
    from scipy.optimize import linprog, minimize

    from discopt.modeling.core import SolveResult

    rep = op.repr
    n = rep.n_vars
    kinds = rep.var_types()
    lo = np.asarray([rep.var_lb(j)[0] for j in range(n)])
    hi = np.asarray([rep.var_ub(j)[0] for j in range(n)])
    integer = [j for j, t in enumerate(kinds) if t != "continuous"]
    choices = []
    max_nodes = max(0, int(opts.get("max_nodes", 100_000)))
    for j in integer:
        if not math.isfinite(lo[j]) or not math.isfinite(hi[j]):
            raise SourceRefusal("unbounded integer search domain")
        lower, upper = math.ceil(lo[j]), math.floor(hi[j])
        if kinds[j] == "binary":
            lower, upper = max(lower, 0), min(upper, 1)
        width = upper - lower + 1
        if width > max_nodes:
            raise SourceRefusal("integer domain exceeds numerical search allowance")
        choices.append(range(lower, upper + 1))
    Aeq, beq, Aub, bub, active_rows, zero_rows = [], [], [], [], [], []
    for i in range(rep.n_constraints):
        rhs, terms = rep.exact_row_view(i)
        a = np.zeros(n)
        for j, coeff in terms:
            a[j] = coeff
        if not terms:
            # Keep every source slot. Omit a proved constant tautology only
            # from the backend's active matrix, with an explicit slot map.
            if rep.exact_row(i, np.zeros(n).tolist()) is not True:
                return SolveResult(
                    status="infeasible",
                    gap_certified=False,
                    bound_valid=False,
                    infeasibility_certificate=f"source row {i}",
                )
            zero_rows.append(i)
            continue
        active_rows.append(i)
        sense = rep.constraint_sense(i)
        if sense == "==":
            Aeq.append(a)
            beq.append(rhs)
        else:
            Aub.append(-a if sense == ">=" else a)
            bub.append(-rhs if sense == ">=" else rhs)
    sign = -1.0 if rep.objective_sense == "maximize" else 1.0
    ae, be = (np.asarray(Aeq), np.asarray(beq)) if Aeq else (None, None)
    au, bu = (np.asarray(Aub), np.asarray(bub)) if Aub else (None, None)
    evaluations = 0
    point_declines = 0

    def objective(x):
        nonlocal evaluations, point_declines
        op.remaining_time()
        evaluations += 1
        value = rep.checked_value(rep.objective_id(), np.asarray(x, dtype=np.float64).tolist())
        if value is None:
            point_declines += 1
            return math.inf
        return sign * value

    best = None
    best_value = math.inf
    deliveries = 0
    local_deliveries = 0
    # Optional initial points are checked on the same source and original box.
    initial = opts.get("initial_solution")
    if initial is not None:
        x = np.asarray([float(np.asarray(initial[name])) for name in rep.var_names()])
        if _checked_point(rep, x):
            value = objective(x)
            if math.isfinite(value):
                best, best_value = x.copy(), value
    for assignment in itertools.islice(itertools.product(*choices), max_nodes):
        bounds = list(zip(lo, hi))
        for j, value in zip(integer, assignment):
            bounds[j] = (value, value)
        # Each delivery consumes the same wall deadline and its own private box.
        remaining = op.remaining_time()
        deliveries += 1
        lp = linprog(
            np.zeros(n),
            A_ub=au,
            b_ub=bu,
            A_eq=ae,
            b_eq=be,
            bounds=bounds,
            method="highs",
            options={"time_limit": remaining, "threads": 1},
        )
        if not lp.success:
            continue
        candidates = [np.asarray(lp.x)]
        constraints = []
        if ae is not None:
            constraints.append({"type": "eq", "fun": lambda x: ae @ x - be, "jac": lambda x: ae})
        if au is not None:
            constraints.append({"type": "ineq", "fun": lambda x: bu - au @ x, "jac": lambda x: -au})
        op.remaining_time()
        local_deliveries += 1
        local = minimize(
            objective,
            lp.x,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 200, "ftol": 1e-10},
        )
        candidates.append(np.asarray(local.x))
        for x in candidates:
            if _checked_point(rep, x):
                value = objective(x)
                if math.isfinite(value) and value < best_value:
                    best, best_value = x.copy(), value
    stats = {
        "feasibility_lp_deliveries": deliveries,
        "local_nlp_deliveries": local_deliveries,
        "objective_evaluations": evaluations,
        "objective_point_declines": point_declines,
        "backend_active_source_rows": active_rows,
        "backend_constant_source_rows": zero_rows,
        "global_bound_qualified": False,
    }
    return SolveResult(
        status="feasible" if best is not None else "error",
        objective=sign * best_value if best is not None else None,
        x=None
        if best is None
        else {name: np.asarray(best[j]) for j, name in enumerate(rep.var_names())},
        gap_certified=False,
        bound_valid=False,
        node_count=deliveries,
        solver_stats=stats,
        algorithm_route="source-bound:numerical-affine-rows",
        error="no point with checked rows, domain and finite objective was found"
        if best is None
        else None,
    )


def _solve_affine_lp(model, op):
    """Use detached arrays for the existing verified LP certificate backend."""
    from discopt._relax.problem_classifier import extract_lp_data, sparse_constraint_matrices
    from discopt.modeling.core import SolveResult
    from discopt.solvers.lp_milp_highs import StdForm, solve_lp_std, user_options

    rep = op.repr
    # Exact implications use only the original captured box. The returned box
    # stays private and no source coordinate is rewritten.
    initial_lo = [rep.var_lb(j)[0] for j in range(rep.n_vars)]
    initial_hi = [rep.var_ub(j)[0] for j in range(rep.n_vars)]
    projected = rep.in_tree_presolve(
        initial_lo, initial_hi, node_depth=0, depth_stride=1, max_iter=16
    )
    projection_stats = {
        "input_lb": initial_lo,
        "input_ub": initial_hi,
        "derived_lb": np.asarray(projected["lb"]).tolist(),
        "derived_ub": np.asarray(projected["ub"]).tolist(),
        "bounds_tightened": projected["bounds_tightened"],
        "inference_refusals": projected["exact_refusals"],
        "source_row_contradictions": projected["source_row_contradictions"],
        "premises": "captured-original-domain",
    }
    if projected["infeasible"]:
        return SolveResult(
            status="infeasible",
            bound_valid=False,
            gap_certified=False,
            infeasibility_certificate={
                "kind": "exact-source-projection",
                "rows": projected["source_row_contradictions"],
            },
            solver_stats={"exact_projection": projection_stats},
            algorithm_route="source-bound:exact-projection",
        )
    lower, upper = np.asarray(projected["lb"]), np.asarray(projected["ub"])
    if np.array_equal(lower, upper) and _checked_point(rep, lower):
        # Every source-feasible point lies in each exact projected interval.
        # A feasible singleton therefore gives the full source objective range.
        value = rep.exact_value(rep.objective_id(), lower.tolist())
        return SolveResult(
            status="optimal",
            objective=value,
            bound=value,
            gap=0.0,
            x={name: np.asarray(lower[j]) for j, name in enumerate(rep.var_names())},
            bound_valid=True,
            gap_certified=True,
            bound_source="exact_affine",
            solver_stats={"exact_projection": projection_stats},
            algorithm_route="source-bound:exact-affine-singleton",
        )
    with sparse_constraint_matrices():
        data = extract_lp_data(model)
    # This backend uses magnitude sentinels for infinity. An ambiguous finite
    # structural bound cannot be silently changed into an open original domain.
    for values in (data.x_l[: rep.n_vars], data.x_u[: rep.n_vars]):
        if np.any(np.isfinite(values) & (np.abs(values) >= 1e19)):
            raise SourceRefusal("finite bound exceeds the qualified LP interface range")
    sf = StdForm.from_arrays(data.c, data.A_eq, data.b_eq, data.x_l, data.x_u, data.obj_const)
    # HiGHS may drop small matrix terms; this boundary does not authorize a
    # source-model certificate from that changed matrix.
    if np.any((sf.A.data != 0.0) & (np.abs(sf.A.data) <= 1e-12)):
        raise SourceRefusal("LP backend cannot retain a nonzero matrix coefficient")
    # This owning route accepts only threads=1. Apply it to its actual HiGHS
    # instances without changing the numerical backend's global defaults.
    with user_options((("threads", 1),)):
        out = solve_lp_std(sf, time_limit=op.remaining_time())
    if out.status in ("infeasible", "unbounded"):
        raise SourceRefusal("backend infeasibility/ray source certificate is not qualified")
    sign = -1.0 if rep.objective_sense == "maximize" else 1.0
    point = None if out.x is None else np.asarray(out.x[: rep.n_vars])
    if point is not None and not _checked_point(rep, point):
        raise SourceRefusal("LP point failed original exact source or domain checks")
    if out.status in ("optimal", "feasible") and point is None:
        raise SourceRefusal("LP returned a primal status without a source point")
    names = rep.var_names()
    stats = dict(out.stats)
    stats["exact_projection"] = projection_stats
    order = [i for i in range(rep.n_constraints) if rep.constraint_sense(i) == "=="]
    order += [i for i in range(rep.n_constraints) if rep.constraint_sense(i) != "=="]
    row_duals = [0.0] * rep.n_constraints
    named_duals = {}
    if out.row_dual is not None:
        for k, i in enumerate(order):
            sense = rep.constraint_sense(i)
            multiplier = float(out.row_dual[k]) * (1.0 if sense == ">=" else -1.0)
            if not rep.exact_row_view(i)[1]:
                multiplier = 0.0
            row_duals[i] = multiplier
            name = rep.constraint_name(i)
            if name is not None:
                named_duals[name] = np.asarray(multiplier)
    stats["source_row_duals"] = row_duals
    stats["standard_form_source_rows"] = order
    lower = upper = None
    if out.col_dual is not None:
        reduced = np.asarray(out.col_dual[: rep.n_vars])
        lower = {name: np.asarray(max(0.0, reduced[j])) for j, name in enumerate(names)}
        upper = {name: np.asarray(max(0.0, -reduced[j])) for j, name in enumerate(names)}
    objective = None if out.objective is None else sign * out.objective
    bound = None if out.bound is None else sign * out.bound
    gap = None
    if objective is not None and bound is not None:
        gap = abs(objective - bound) / max(abs(objective), abs(bound), 1e-10)
    return SolveResult(
        status=out.status,
        objective=objective,
        bound=bound,
        gap=gap,
        x=None if point is None else {name: np.asarray(point[j]) for j, name in enumerate(names)},
        bound_valid=bound is not None,
        gap_certified=out.gap_certified,
        bound_source="lp_dual" if bound is not None else None,
        constraint_duals=named_duals,
        bound_duals_lower=lower,
        bound_duals_upper=upper,
        solver_stats=stats,
        algorithm_route="source-bound:verified-highs-lp",
        error=out.message or None,
    )
