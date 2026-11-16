"""Default-off certified box route; the proof engine is shared with SCIP.

A declined structural probe neither writes the model nor charges route budgets.
The availability decision is an import-time snapshot, including the binary.
"""

from __future__ import annotations
import ctypes as C
import math
import os
from pathlib import Path
import time

import numpy as np

_NATIVE = Path(__file__).with_name("_lowdim_native.so")
AVAILABLE = os.environ.get("DISCOPT_LOW_DIMENSION_ENGINE", "0") == "1" and _NATIVE.is_file()


class Node(C.Structure):
    _fields_ = [("op", C.c_int), ("a", C.c_int), ("b", C.c_int), ("value", C.c_double)]


class Row(C.Structure):
    _fields_ = [("root", C.c_int), ("lhs", C.c_double), ("rhs", C.c_double)]


class Input(C.Structure):
    _fields_ = [
        ("nodes", C.POINTER(Node)),
        ("nnode", C.c_int),
        ("nvar", C.c_int),
        ("objective", C.c_int),
        ("lo", C.POINTER(C.c_double)),
        ("hi", C.POINTER(C.c_double)),
        ("rows", C.POINTER(Row)),
        ("nrow", C.c_int),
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
        ("nonlinear_definitions", C.c_int),
        ("radial_terms", C.c_int),
        ("lower", C.c_double),
        ("upper", C.c_double),
        ("seconds", C.c_double),
        ("operations", C.c_ulonglong),
        ("cells", C.c_ulonglong),
        ("point", C.POINTER(C.c_double)),
    ]


_NODE_DTYPE = np.dtype(
    [("op", np.intc), ("a", np.intc), ("b", np.intc), ("value", np.float64)], align=True
)
assert _NODE_DTYPE.itemsize == C.sizeof(Node)
assert _NODE_DTYPE.fields["value"][1] == Node.value.offset

_lib = None
if AVAILABLE:
    try:
        _lib = C.CDLL(str(_NATIVE))
        _lib.ld_minimize.argtypes = [C.POINTER(Input), C.POINTER(Output)]
        _lib.ld_minimize.restype = C.c_int
        _lib.ld_version.restype = C.c_char_p
        AVAILABLE = _lib.ld_version() == b"lowdim-1"
    except (OSError, AttributeError):
        AVAILABLE = False


class Decline(Exception):
    pass


def _capture(model, deadline):
    """Fresh repr: never trust the cached repr of a mutable from_nl model."""
    from discopt._rust import model_to_repr

    if (
        model._constraints
        or model._objective is None
        or model._complementarities
        or model._if_else_auxes
    ):
        raise Decline()
    count = 0
    for v in model._variables:
        count += v.size
        if count > 3 or v.var_type.value != "continuous":
            raise Decline()
    rep = model_to_repr(model, getattr(model, "_builder", None))
    if rep.n_vars != count or rep.n_constraints or any(t != "continuous" for t in rep.var_types()):
        raise Decline()
    lo = [float(x) for i in range(rep.n_var_blocks) for x in rep.var_lb(i)]
    hi = [float(x) for i in range(rep.n_var_blocks) for x in rep.var_ub(i)]
    if len(lo) != count or any(not math.isfinite(x) for x in lo + hi):
        raise Decline()
    op, a, b, k, flat, ptr = rep.tape_program()
    has_root = any(op == 24) or any(
        int(code) == 7 and int(op[int(b[i])]) == 1 and k[int(b[i])] == 0.5
        for i, code in enumerate(op)
    )
    if len(op) > 50000 or not any(op == 20) or not has_root:
        raise Decline()
    # Keep ordinary validation guarantees without the solve-time rewrite, which
    # must not run on a probe that may refuse.
    model.validate(for_solve=False)
    nodes = []
    ids = {}

    def put(code, left=-1, right=-1, value=0.0):
        if len(nodes) >= 50000 or (len(nodes) % 64 == 0 and time.monotonic() >= deadline):
            raise Decline()
        nodes.append((code, left, right, value))
        return len(nodes) - 1

    def constant(x):
        return put(0, value=float(x))

    # Read only reachable nodes: unused array placeholders may be unsupported.
    def read(at, depth=0):
        at = int(at)
        if at in ids:
            return ids[at]
        if depth > 128 or at < 0 or at >= len(op):
            raise Decline()
        code = int(op[at])
        if code == 1:
            out = constant(k[at])
        elif code == 2:
            out = put(1, value=float(k[at]))
        elif code in (3, 4):
            # The NL reader may encode a long sum as a binary chain. Rebalance
            # its exact-real sum before applying the expression depth limit.
            todo = [(at, 1)]
            children = []
            work = 0
            while todo:
                j, sign = todo.pop()
                work += 1
                if work > 200000 or (work % 64 == 0 and time.monotonic() >= deadline):
                    raise Decline()
                cj = int(op[j])
                if cj in (3, 4):
                    todo.append((int(a[j]), sign))
                    todo.append((int(b[j]), sign if cj == 3 else -sign))
                else:
                    child = read(j, depth + 1)
                    children.append(child if sign == 1 else put(3, constant(-1), child))
            while len(children) > 1:
                children = [
                    children[i] if i + 1 == len(children) else put(2, children[i], children[i + 1])
                    for i in range(0, len(children), 2)
                ]
            out = children[0]
        elif code in (5, 6):
            out = put(3 if code == 5 else 4, read(a[at], depth + 1), read(b[at], depth + 1))
        elif code == 7:
            exponent = int(b[at])
            if int(op[exponent]) != 1:
                raise Decline()
            power = float(k[exponent])
            out = put(
                8 if power == 0.5 else 5, read(a[at], depth + 1), value=0 if power == 0.5 else power
            )
        elif code == 8:
            out = put(3, constant(-1), read(a[at], depth + 1))
        elif code == 10:
            children = [read(j, depth + 1) for j in flat[int(ptr[at]) : int(ptr[at + 1])]]
            if not children:
                children = [constant(0)]
            while len(children) > 1:
                children = [
                    children[i] if i + 1 == len(children) else put(2, children[i], children[i + 1])
                    for i in range(0, len(children), 2)
                ]
            out = children[0]
        elif code in (9, 20, 21, 24, 33, 34):
            out = put({9: 9, 20: 6, 21: 7, 24: 8, 33: 10, 34: 9}[code], read(a[at], depth + 1))
        else:
            raise Decline()
        ids[at] = out
        return out

    root = read(rep.objective_id())
    sense = 1 if rep.objective_sense == "minimize" else -1
    if sense < 0:
        root = put(3, constant(-1), root)
    return nodes, root, lo, hi, sense


def try_solve(model, args, kwargs):
    """Return a certified result or None, before ordinary recursive work starts."""
    if (
        not AVAILABLE
        or type(kwargs.get("threads", 1)) is not int
        or kwargs.get("threads", 1) != 1
        or type(kwargs.get("deterministic", False)) is not bool
        or set(kwargs)
        - {"time_limit", "gap_tolerance", "abs_gap_tolerance", "threads", "deterministic"}
        or args
        or any(
            kwargs.get(key) is not None
            for key in (
                "solver",
                "warm_start",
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
    from discopt.modeling.core import _SOLVE_DEPTH

    if _SOLVE_DEPTH.get() > 1:
        return None
    start = time.monotonic()
    admitted = False
    result = None
    try:
        nodes, root, lo, hi, sense = _capture(model, start + 0.04)
        n = len(lo)
        if not n or time.monotonic() - start >= 0.045:
            raise Decline()
        tape = np.asarray(nodes, dtype=_NODE_DTYPE)
        # The accepted bound envelope includes verify_point's relative allowance.
        # No row premises or native transcendental error estimates are used.
        lower = (C.c_double * n)(
            *(math.nextafter(x - (2 * (1e-6 + 1e-4 * abs(x)) + 1e-12), -math.inf) for x in lo)
        )
        upper = (C.c_double * n)(
            *(math.nextafter(x + (2 * (1e-6 + 1e-4 * abs(x)) + 1e-12), math.inf) for x in hi)
        )
        point = (C.c_double * n)()
        abs_gap = kwargs.get("abs_gap_tolerance")
        abs_gap = 1e-6 if abs_gap is None else float(abs_gap)
        rel_gap = float(kwargs.get("gap_tolerance", 1e-4))
        seconds = float(kwargs.get("time_limit", 3600.0))
        if abs_gap < 0 or rel_gap < 0 or not math.isfinite(seconds):
            raise Decline()
        inp = Input(
            tape.ctypes.data_as(C.POINTER(Node)),
            len(nodes),
            n,
            root,
            lower,
            upper,
            None,
            0,
            seconds,
            abs_gap / 2,
            rel_gap / 2,
            -math.inf,
            time.monotonic() - start,
        )
        out = Output()
        out.point = point
        _lib.ld_minimize(C.byref(inp), C.byref(out))
        admitted = out.status != 0
        if out.status != 2 or any(not lo[i] <= point[i] <= hi[i] for i in range(n)):
            raise Decline()
        from discopt.validation.feasibility import verify_point
        from discopt.modeling.core import SolveResult
        from discopt.solvers._gap import reported_gap

        verdict = verify_point(model, list(point), with_objective=True)
        if not verdict.ok or verdict.objective is None or not math.isfinite(verdict.objective):
            raise Decline()
        # An unexpected crossing is a failed check, never a zero-gap clamp.
        if sense * verdict.objective < out.lower:
            print("lowdim: certificate check failed: objective below bound", flush=True)
            raise Decline()
        value = max(out.upper, sense * verdict.objective)
        gap = reported_gap(value, out.lower, abs_tol=abs_gap)
        from fractions import Fraction

        difference = Fraction(value) - Fraction(out.lower)
        magnitude = max(abs(Fraction(value)), abs(Fraction(out.lower)), Fraction(1e-10))
        if difference > Fraction(abs_gap) and difference > Fraction(rel_gap) * magnitude:
            raise Decline()
        x = {}
        offset = 0
        for var in model._variables:
            x[var.name] = np.asarray(list(point)[offset : offset + var.size]).reshape(var.shape)
            offset += var.size
        result = SolveResult(
            status="optimal",
            objective=sense * value,
            bound=sense * out.lower,
            x=x,
            gap=gap,
            wall_time=time.monotonic() - start,
            node_count=int(out.cells),
            bound_valid=True,
            bound_source="bnb_tree",
            gap_certified=True,
            algorithm_route="certified_low_dimension",
            termination="certified_box_gap",
            solver_stats={
                "lowdim/cells": out.cells,
                "lowdim/operations": out.operations,
                "lowdim/radial_terms": out.radial_terms,
            },
        )
    except (Decline, ValueError, TypeError, OverflowError, AttributeError, RuntimeError):
        pass
    if result is not None:
        from discopt._evaluator_cache import solution_state_fingerprint

        result._model = model
        result._problem_fingerprint = solution_state_fingerprint(model)
        model._last_solve_result = result
    elapsed = time.monotonic() - start
    # Refusals leave the caller's time_limit (including absence of the key)
    # untouched. An admitted incomplete proof is charged once.
    if admitted and result is None:
        kwargs["time_limit"] = max(0.001, float(kwargs.get("time_limit", 3600.0)) - elapsed)
    print(
        f"[feature] name=low-dimension-engine applicable={int(admitted)} acted={int(result is not None)} seconds={elapsed:.9f}",
        flush=True,
    )
    return result
