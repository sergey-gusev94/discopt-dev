"""Certified box route; the proof engine is shared with SCIP.

A declined structural probe neither writes the model nor charges route budgets.
The availability decision is an import-time snapshot, including the binary.
"""

from __future__ import annotations

import ctypes as C
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

AVAILABLE = os.environ.get("DISCOPT_LOW_DIMENSION_ENGINE", "1") == "1"


class Node(C.Structure):
    _fields_ = [("op", C.c_int), ("a", C.c_int), ("b", C.c_int), ("value", C.c_double)]


class Input(C.Structure):
    _fields_ = [
        ("nodes", C.POINTER(Node)),
        ("nnode", C.c_int),
        ("nvar", C.c_int),
        ("objective", C.c_int),
        ("lo", C.POINTER(C.c_double)),
        ("hi", C.POINTER(C.c_double)),
        ("seconds", C.c_double),
        ("absolute_gap", C.c_double),
        ("relative_gap", C.c_double),
        ("old_lower", C.c_double),
        ("probe_seconds", C.c_double),
    ]


class Output(C.Structure):
    _fields_ = [
        ("status", C.c_int),
        ("dimension", C.c_int),
        ("radial_terms", C.c_int),
        ("lower", C.c_double),
        ("upper", C.c_double),
        ("seconds", C.c_double),
        ("operations", C.c_ulonglong),
        ("cells", C.c_ulonglong),
        ("point", C.POINTER(C.c_double)),
    ]


class Packed(C.Structure):
    _fields_ = [
        ("op", C.POINTER(C.c_int)),
        ("a", C.POINTER(C.c_int64)),
        ("b", C.POINTER(C.c_int64)),
        ("k", C.POINTER(C.c_double)),
        ("args", C.POINTER(C.c_int64)),
        ("ptr", C.POINTER(C.c_int64)),
        ("nnode", C.c_int),
        ("narg", C.c_int),
        ("root", C.c_int),
    ]


_lib = None
if AVAILABLE:
    try:
        from discopt import _rust

        minimize, packed, version = _rust.lowdim_api()
        _lib = SimpleNamespace(
            ld_minimize=C.CFUNCTYPE(C.c_int, C.POINTER(Input), C.POINTER(Output))(minimize),
            ld_minimize_packed=C.CFUNCTYPE(
                C.c_int, C.POINTER(Packed), C.POINTER(Input), C.POINTER(Output)
            )(packed),
            ld_version=C.CFUNCTYPE(C.c_char_p)(version),
        )
        AVAILABLE = _lib.ld_version() == b"lowdim-2"
    except (ImportError, OSError, AttributeError):
        AVAILABLE = False


class Decline(Exception):
    pass


_CAPTURE_NODES = 8192
_CAPTURE_REFERENCES = 16384


class _CaptureBudget:
    """Logical visits, references and reserved allocations; shared wall ceiling."""

    __slots__ = ("deadline", "work", "nextcheck")

    def __init__(self, deadline):
        self.deadline = deadline
        self.work = 0
        self.nextcheck = 0

    def charge(self, amount=1):
        work = self.work + amount
        if amount < 0 or work > 500000:
            raise Decline()
        self.work = work
        if work >= self.nextcheck:
            self.nextcheck = work + 64
            if time.monotonic() >= self.deadline:
                raise Decline()


def _preflight(model, budget, expansion):
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        FunctionCall,
        IndexExpression,
        SumExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    # The scalar graph is bounded before invoking the Rust converter. Hybrid
    # builder arenas can contain hidden rows/dead nodes and are not this route.
    if model._builder is not None:
        raise Decline()
    owned = {id(v) for v in model._variables}
    todo = [model._objective.expression]
    seen = set()
    references = 0
    has_exp = has_root = False
    while todo:
        budget.charge()
        node = todo.pop()
        identity = id(node)
        if identity in seen:
            continue
        seen.add(identity)
        if (len(seen) + 16 + 2 * len(owned)) * expansion > _CAPTURE_NODES:
            raise Decline()
        if isinstance(node, Variable):
            if identity not in owned:
                raise Decline()
            children = ()
        elif type(node) is Constant:
            if node.value.size != 1:
                raise Decline()
            children = ()
        elif type(node) is BinaryOp:
            children = (node.left, node.right)
            if node.op in ("**", "pow") and type(node.right) is Constant:
                has_root |= node.right.value.size == 1 and float(node.right.value) == 0.5
        elif type(node) is UnaryOp:
            children = (node.operand,)
        elif type(node) is FunctionCall:
            if node.func_name not in {"exp", "log", "sqrt", "tanh", "abs"} or len(node.args) != 1:
                raise Decline()
            has_exp |= node.func_name == "exp"
            has_root |= node.func_name == "sqrt"
            children = node.args
        elif type(node) is IndexExpression:
            index = node.index if isinstance(node.index, tuple) else (node.index,)
            budget.charge(len(index))
            for item in index:
                budget.charge()
                if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                    raise Decline()
            children = (node.base,)
        elif type(node) is SumExpression:
            children = (node.operand,)
        elif type(node) is SumOverExpression:
            children = node.terms
        else:
            raise Decline()
        references += len(children)
        if references * expansion > _CAPTURE_REFERENCES:
            raise Decline()
        budget.charge(len(children) + 1)  # stack growth and graph incidences
        todo.extend(children)
    if not has_exp or not has_root:
        raise Decline()
    # All supported array operations are componentwise, reductions or indexing.
    # Their expansion is at most the largest admitted variable block (<= 3).
    # Reserve conversion, identity maps, tape arrays and their scans BEFORE
    # opaque native calls; these calls then have the stricter scalar size caps.
    nodes = (len(seen) + 16 + 2 * len(owned)) * expansion
    edges = references * expansion
    budget.charge(10 * nodes + 3 * edges + 3 * len(owned))


def _capture(model, deadline):
    """Fresh repr: never trust the cached repr of a mutable from_nl model."""
    from discopt._rust import model_to_repr

    if (
        model._parameters
        or model._constraints
        or model._objective is None
        or model._complementarities
        or model._if_else_auxes
    ):
        raise Decline()
    budget = _CaptureBudget(deadline)
    count = 0
    expansion = 1
    for v in model._variables:
        budget.charge()
        count += v.size
        expansion = max(expansion, v.size)
        if count > 3 or v.var_type.value != "continuous":
            raise Decline()
    _preflight(model, budget, expansion)
    rep = model_to_repr(model, None)
    budget.charge()
    if rep.n_nodes > _CAPTURE_NODES:
        raise Decline()
    if rep.n_vars != count or rep.n_constraints or any(t != "continuous" for t in rep.var_types()):
        raise Decline()
    lo = [float(x) for i in range(rep.n_var_blocks) for x in rep.var_lb(i)]
    hi = [float(x) for i in range(rep.n_var_blocks) for x in rep.var_ub(i)]
    if len(lo) != count or any(not math.isfinite(x) for x in lo + hi):
        raise Decline()
    op, a, b, k, flat, ptr = rep.tape_program()
    if len(op) > _CAPTURE_NODES or len(flat) > _CAPTURE_REFERENCES:
        raise Decline()
    budget.charge()
    # Keep ordinary validation guarantees without the solve-time rewrite, which
    # must not run on a probe that may refuse.
    model.validate(for_solve=False)
    if time.monotonic() >= deadline:
        raise Decline()
    arrays = (op, a, b, k, flat, ptr)
    for array, dtype in zip(arrays, (np.int32, np.int64, np.int64, np.float64, np.int64, np.int64)):
        budget.charge()
        if array.dtype != np.dtype(dtype) or not array.flags.c_contiguous:
            raise Decline()
    if len(a) != len(op) or len(b) != len(op) or len(k) != len(op) or len(ptr) != len(op) + 1:
        raise Decline()
    sense = 1 if rep.objective_sense == "minimize" else -1
    # The packed importer preserves and balances the exact-real scalar DAG.
    # Objective sign conversion is applied there without another Python walk.
    return arrays, int(rep.objective_id()), lo, hi, sense


def try_solve(model, args, kwargs):
    """Return a certified result or None, before ordinary recursive work starts."""
    if (
        not AVAILABLE
        or type(kwargs.get("threads", 1)) is not int
        or kwargs.get("threads", 1) != 1
        or type(kwargs.get("deterministic", False)) is not bool
        or set(kwargs)
        - {"time_limit", "gap_tolerance", "abs_gap_tolerance", "threads", "deterministic",
           "initial_point", "warm_start"}
        or args
        or any(
            kwargs.get(key) is not None
            for key in (
                "solver",
                "initial_solution",
                "lazy_constraints",
                "incumbent_callback",
                "node_callback",
                "cut_callback",
                "tuning",
                "debug",
            )
        )
        or any(kwargs.get(key, False) for key in ("llm", "sensitivity", "stream", "gauss_newton"))
    ):
        return None
    from discopt.solver_tuning import _env_flag

    # This optional route has a hard component wall backstop. Preserve the
    # package's deterministic-mode contract by leaving that mode on its ordinary route.
    if kwargs.get("deterministic", False) or _env_flag("DISCOPT_DETERMINISTIC", default=False):
        return None
    from discopt.modeling.core import _SOLVE_DEPTH
    from discopt.solvers import _publication

    if _SOLVE_DEPTH.get() > 1 or _publication.recentred(model):
        return None
    warm_start = kwargs.get("warm_start")
    if warm_start is not None and not isinstance(warm_start, dict):
        return None
    try:
        epsilon = _publication.closing_epsilon(kwargs.get("abs_gap_tolerance"))
    except (TypeError, ValueError, OverflowError):
        return None
    if epsilon == 0:
        return None
    start = time.monotonic()
    admitted = False
    result = None
    try:
        arrays, root, lo, hi, sense = _capture(model, start + 0.03)
        n = len(lo)
        if not n or time.monotonic() - start >= 0.045:
            raise Decline()
        op, a, b, k, args_flat, ptr = arrays
        packed = Packed(
            op.ctypes.data_as(C.POINTER(C.c_int)),
            a.ctypes.data_as(C.POINTER(C.c_int64)),
            b.ctypes.data_as(C.POINTER(C.c_int64)),
            k.ctypes.data_as(C.POINTER(C.c_double)),
            args_flat.ctypes.data_as(C.POINTER(C.c_int64)),
            ptr.ctypes.data_as(C.POINTER(C.c_int64)),
            len(op),
            len(args_flat),
            root,
        )
        # The exact-optimum exception proves the stored model, so the proof
        # box is its exact declared box. Native-tolerated points outside it
        # enter only through the shared known-point publication check.
        lower = (C.c_double * n)(*lo)
        upper = (C.c_double * n)(*hi)
        point = (C.c_double * n)()
        abs_gap = kwargs.get("abs_gap_tolerance")
        abs_gap = 1e-6 if abs_gap is None else float(abs_gap)
        rel_gap = float(kwargs.get("gap_tolerance", 1e-4))
        seconds = float(kwargs.get("time_limit", 3600.0))
        if abs_gap < 0 or rel_gap < 0 or not math.isfinite(seconds):
            raise Decline()
        inp = Input(
            None,
            0,
            n,
            sense,
            lower,
            upper,
            15 * max(0.0, min(4.0, seconds / 15) - 0.5),
            float(epsilon) / 2,
            0.0,
            -math.inf,
            time.monotonic() - start,
        )
        out = Output()
        out.point = point
        _lib.ld_minimize_packed(C.byref(packed), C.byref(inp), C.byref(out))
        admitted = out.status != 0
        if out.status != 2 or any(not lo[i] <= point[i] <= hi[i] for i in range(n)):
            raise Decline()
        from discopt.modeling.core import SolveResult
        from discopt.solvers._gap import reported_gap
        from fractions import Fraction

        # A bound on exact feasible points does not pay a bound on native
        # objective evaluation: publish only via the shared
        # exact-optimum exception, never the former requested-gap return.
        if Fraction(out.upper) - Fraction(out.lower) > epsilon:
            raise Decline()
        # The stored point lies in the box, so its exact minimization objective
        # lies between the complete-cover bound and the engine's certified
        # upper enclosure at that point.
        low, high = Fraction(out.lower), Fraction(out.upper)
        published = _publication.exact_optimum(
            model,
            list(point),
            sense * out.lower,
            stored=(low, high) if sense == 1 else (-high, -low),
            gap_tolerance=rel_gap,
            abs_gap_tolerance=abs_gap,
            starts=_publication.start_points(
                kwargs.get("initial_point"), kwargs.get("warm_start"), model=model
            ),
        )
        if published is None:
            raise Decline()
        objective, bound = published
        gap = reported_gap(sense * objective, sense * bound, abs_tol=abs_gap)
        x = {}
        offset = 0
        for var in model._variables:
            x[var.name] = np.asarray(list(point)[offset : offset + var.size]).reshape(var.shape)
            offset += var.size
        result = SolveResult(
            status="optimal",
            objective=objective,
            bound=bound,
            x=x,
            gap=gap,
            wall_time=time.monotonic() - start,
            node_count=0,
            bound_valid=True,
            bound_source="bnb_tree",
            gap_certified=True,
            algorithm_route="certified_low_dimension",
            termination="objective_comparison_precision",
            solver_stats={
                "lowdim/cells": out.cells,
                "lowdim/certified_upper": out.upper,
                "lowdim/operations": out.operations,
                "lowdim/radial_terms": out.radial_terms,
            },
        )
    except (
        Decline,
        ValueError,
        TypeError,
        OverflowError,
        AttributeError,
        RuntimeError,
        IndexError,
        KeyError,
    ):
        pass
    if result is not None:
        from discopt._evaluator_cache import solution_state_fingerprint

        _publication.record_feature_bound("low-dimension-engine", result.bound, model)
        result._model = model
        result._problem_fingerprint = solution_state_fingerprint(model)
        model._last_solve_result = result
    elapsed = time.monotonic() - start
    # Refusals leave the caller's time_limit (including absence of the key)
    # untouched. An admitted incomplete proof is charged once.
    if admitted and result is None:
        kwargs["time_limit"] = max(0.001, float(kwargs.get("time_limit", 3600.0)) - elapsed)
    print(
        f"[feature] name=low-dimension-engine applicable={int(admitted)} "
        f"acted={int(result is not None)} seconds={elapsed:.9f}",
        file=sys.stderr,
        flush=True,
    )
    return result
