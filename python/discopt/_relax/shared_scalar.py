"""Budgeted root supports of shared square/cube graphs.

Default off pending the minlp-bench shared-scalar-cubic-cuts decision run.
The owner is that topic's implementation; the code panel and full side-by-side
run decide whether it should ship. No checked model expression is rewritten.

The separator makes one attempt per solve, at a root box. A refusal for an
invalid objective bound before the root node (a probe solved before root
tightening finished) leaves one retry, admitted only at the root node's box
after in-tree tightening; a refusal there spends it. Known limitation: the
retry runs only when the root node's LP goes through the cold, separating
path. When the incremental path answers the root node, the retry is spent
without separating and the solve is the switch-off solve.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
import math
import time
import sys
import contextlib
import contextvars

import numpy as np
import scipy.sparse as sp

FLAG = "DISCOPT_SHARED_SCALAR_CUBIC_CUTS"
MAX_BLOCKS = 1024
MAX_VISITS = 100000
MAX_WORK = 2000000
# The LP iteration allowance of ``strengthen`` (the root LP's observed
# iterations, at least 1000) is passed to each LP as ``max_iter``. It bounds
# each LP phase and attempt, not their total: the Rust simplex gives phase 1 and
# phase 2 the full ``max_iter``, and an unscaled retry can receive it again.
MAX_BATCH = 32
MAX_ROUNDS = 32
MAX_ROWS = 128
MAX_TOTAL = 1024
# This is the primal tolerance used by solve_lp_warm_std's Rust binding.
FEASTOL = 1e-9


_scope = contextvars.ContextVar("shared_scalar_scope", default=None)


@contextlib.contextmanager
def scope():
    """One activity marker per outer solve, including no-structure solves."""
    if _scope.get() is not None:
        yield
        return
    state = dict(applicable=0, acted=0, seconds=0., separation_started=False)
    token = _scope.set(state)
    try:
        yield
    finally:
        _scope.reset(token)
        print("[feature] name=sharedscalar applicable={applicable} acted={acted} seconds={seconds:.9f}".format(**state), file=sys.stderr)


@dataclass(frozen=True)
class Block:
    base: int
    square: int
    cube: int
    coefficient: float
    constant: float
    lower: float
    upper: float
    base_lower: float
    base_upper: float


def _rounded(q: F, upward: bool) -> float:
    try:
        x = float(q)
    except OverflowError:
        return math.inf if q > 0 else -math.inf
    if not math.isfinite(x):
        return x
    if (upward and F(x) < q) or (not upward and F(x) > q):
        x = math.nextafter(x, math.inf if upward else -math.inf)
    return x


def discover(monomials, affine_powers, bounds, binary=()) -> list[Block]:
    """Use the compiler's exact semantic tables, never expression names."""
    started = time.perf_counter()
    groups = {}
    visits = 0
    binary = set(binary)
    for (base, p), col in monomials.items():
        visits += 1
        if visits > MAX_VISITS:
            break
        if p in (2, 3) and base not in binary:
            groups.setdefault((base, 1.0, 0.0), {})[p] = col
    for col, base, coefficient, constant, p in affine_powers:
        visits += 1
        if visits > MAX_VISITS:
            break
        if p in (2, 3) and coefficient != 0 and base not in binary:
            groups.setdefault((base, float(coefficient), float(constant)), {})[p] = col
    blocks = []
    for (base, a, b), columns in groups.items():
        if len(blocks) >= MAX_BLOCKS:
            break
        if 2 not in columns or 3 not in columns or columns[2] == columns[3]:
            continue
        lo, hi = map(float, bounds[base])
        if lo == hi or not all(map(math.isfinite, [a, b])):
            continue
        ends = [lo, hi] if a > 0 else [hi, lo]
        l = _rounded(F(a) * F(ends[0]) + F(b), False) if math.isfinite(ends[0]) else -math.inf
        u = _rounded(F(a) * F(ends[1]) + F(b), True) if math.isfinite(ends[1]) else math.inf
        if not l < u or (not math.isfinite(l) and not math.isfinite(u)):
            continue
        blocks.append(Block(base, columns[2], columns[3], a, b, l, u, lo, hi))
    state = _scope.get()
    if state is not None:
        state["seconds"] += time.perf_counter()-started
    return blocks


def _graph_boxes(g: Block):
    l, u = g.lower, g.upper
    fl = F(l) if math.isfinite(l) else None
    fu = F(u) if math.isfinite(u) else None
    square_lo = fl**2 if l >= 0 else fu**2 if u <= 0 else F(0)
    square_hi = max(fl**2, fu**2) if fl is not None and fu is not None else None
    return [
        (F(g.base_lower) if math.isfinite(g.base_lower) else None,
         F(g.base_upper) if math.isfinite(g.base_upper) else None),
        (square_lo, square_hi),
        (fl**3 if fl is not None else None, fu**3 if fu is not None else None),
    ]


def support(g: Block, upper: bool, a: float, b: float):
    """Exact dyadic polynomial and substitution; safe directional export.

    Returns (sparse coefficients, side) for coefficients*y >= side, or refuses.
    Both the endpoint and the affine argument use their exact stored values.
    """
    endpoint = g.upper if upper else g.lower
    if not all(map(math.isfinite, [endpoint, a, b])):
        return None
    e, aa, bb = F(endpoint), F(a), F(b)
    c = [-e*aa*aa, aa*aa-2*e*aa*bb, 2*aa*bb-e*bb*bb, bb*bb]
    if upper:
        c = [-v for v in c]
    c[0] += c[1]*F(g.constant)
    c[1] *= F(g.coefficient)
    scale = max(map(abs, c[1:]))
    if not scale:
        return None
    c = [q/scale for q in c]
    if any(max(q.numerator.bit_length(), q.denominator.bit_length()) > 16384 for q in c):
        return None
    boxes = _graph_boxes(g)
    exported = []
    error = F(0)
    for exact, (lo, hi) in zip(c[1:], boxes):
        if hi is None:
            value = _rounded(exact, True)
        elif lo is None:
            value = _rounded(exact, False)
        else:
            value = float(exact)
        if not math.isfinite(value):
            return None
        delta = F(value)-exact
        if delta:
            end = lo if delta > 0 else hi
            if end is None:
                return None
            error += delta*end
        exported.append(value)
    nz = [abs(v) for v in exported if v]
    if not nz or min(nz) < max(nz)*1e-8:
        return None
    rhs = _rounded(-c[0]+error, False)
    if not math.isfinite(rhs):
        return None
    return dict(zip([g.base, g.square, g.cube], exported)), rhs


def proposals(blocks, x, tol=FEASTOL, budget=None):
    """Directions are heuristic; support() certifies every exported row."""
    candidates = []
    budget = {"work": 0} if budget is None else budget
    for g in blocks:
        s = g.coefficient*float(x[g.base])+g.constant
        v, t = float(x[g.square]), float(x[g.cube])
        magnitude = max(1., abs(s), *(abs(e) for e in [g.lower, g.upper] if math.isfinite(e)))
        scale = math.ldexp(1., math.frexp(magnitude)[1]-1)
        for upper, endpoint in [(False, g.lower), (True, g.upper)]:
            if not math.isfinite(endpoint):
                continue
            # Conservative bound for arithmetic, three coefficient exports and
            # candidate comparisons; loops stop before exceeding the allowance.
            if budget["work"] + 512 > MAX_WORK:
                candidates.sort(key=lambda r: -r[0])
                return candidates
            budget["work"] += 512
            sign = -1. if upper else 1.
            M = np.array([[s-endpoint, (v-endpoint*s)/scale],
                          [(v-endpoint*s)/scale, (t-endpoint*v)/scale/scale]])*sign
            if not np.isfinite(M).all():
                continue
            eig, q = np.linalg.eigh(M)
            if eig[0] >= 0:
                continue
            a, b = float(q[0, 0]), float(q[1, 0])/scale
            row = support(g, upper, a, b)
            if row is None:
                continue
            c, rhs = row
            # Exact slack of the final binary64 row at the stored LP point.
            slack = sum(F(v)*F(float(x[k])) for k, v in c.items())-F(rhs)
            norm = math.sqrt(sum(v*v for v in c.values()))
            if slack < -F(tol) and float(-slack)/norm > 1e-4:
                candidates.append((float(-slack)/norm, c, rhs))
    candidates.sort(key=lambda r: -r[0])
    return candidates


def _matrix(rows, n):
    rr, cc, vv = [], [], []
    for i, (coefs, _, _) in enumerate(rows):
        for j, a in coefs.items():
            if a:
                rr.append(i); cc.append(j); vv.append(-a)
    return sp.csr_matrix((vv, (rr, cc)), shape=(len(rows), n)), np.array([-r for _, r, _ in rows])


def strengthen(milp, blocks, *, initial=None, deadline=None):
    """Pure LP root loop. Failed solves restore the last completed row set.

    No integer feasibility is asserted. The caller retains the ordinary solver's
    certification and source incumbent checks. Returned rows use this layout only.
    """
    from discopt.solvers import SolveStatus
    from discopt.solvers.milp_simplex import solve_lp_warm_std
    from discopt._relax.milp_relaxation import MilpRelaxationResult

    stats = dict(blocks=len(blocks), batches=0, rows=0, retained=0, lpwork=0, work=0, stop="no_cuts")
    if not blocks:
        return initial, [], stats
    t0 = time.perf_counter()

    def record():
        stats["seconds"] = time.perf_counter()-t0
        state = _scope.get()
        if state is not None:
            state["applicable"] = 1
            # Acted means rows were kept; rows undone after a failed LP do not count.
            state["acted"] |= int(stats["retained"] > 0)
            state["seconds"] += stats["seconds"]
        print("[sharedscalar] "+" ".join(f"{k}={v}" for k,v in stats.items()),file=sys.stderr)

    if (not getattr(milp, "_objective_bound_valid", True)
        or (initial is not None and initial.status == "optimal" and initial.objective is None)):
        stats["stop"] = "objective_bound_invalid"
        record()
        return initial, [], stats
    state = _scope.get()
    if state is not None:
        if state["separation_started"]:
            stats["stop"] = "already_separated"
            record()
            return initial, [], stats
        state["separation_started"] = True

    limit = deadline  # only the enclosing solver deadline; work caps are deterministic
    A0 = sp.csr_matrix(milp._A_ub) if milp._A_ub is not None else sp.csr_matrix((0, len(milp._c)))
    b0 = np.asarray(milp._b_ub) if milp._b_ub is not None else np.zeros(0)
    rows = []
    seen = set()
    basis = None
    if (getattr(milp, "_warm_struct_n", None) == len(milp._c)
        and getattr(milp, "_warm_rows", None) is not None
        and milp._warm_rows <= A0.shape[0]):
        basis = milp._warm_basis
    initial_iterations = getattr(milp, "_shared_scalar_lp_iterations", 0)
    work = {}
    # Existing root result can be reused only if it is a pure LP.
    current = initial if milp._integrality is None else None

    def solve(iterlimit):
        nonlocal basis
        if not getattr(milp, "_objective_bound_valid", True):
            return None
        # No LP starts after the deadline: its setup runs before the solver's
        # own time limit can act.
        if limit is not None and time.perf_counter() >= limit:
            return None
        result, new_basis, cert = solve_lp_warm_std(
            milp._c, milp._A_ub, milp._b_ub, milp._bounds, in_basis=basis,
            return_cert=True, time_limit=None if limit is None else max(0., limit-time.perf_counter()),
            max_iter=iterlimit, work=work,
        )
        if result is None or result.status != SolveStatus.OPTIMAL or result.x is None or result.objective is None or result.bound is None:
            return None
        basis = new_basis
        offset = milp._obj_offset
        return MilpRelaxationResult(
            status="optimal", x=result.x, objective=result.objective+offset,
            bound=result.bound+offset,
            safe_bound=cert.safe_bound+offset if cert.safe_bound is not None else None,
        )
    if current is None or current.status != "optimal" or current.x is None:
        current = solve(100000)
        if current is None:
            stats["stop"] = "initial_lp"
            record()
            return initial, [], stats
    allowance = max(1000, initial_iterations + work.get("iterations", 0))
    stagnant = 0
    for _ in range(MAX_ROUNDS):
        if limit is not None and time.perf_counter() >= limit:
            stats["stop"] = "deadline"; break
        if stats["lpwork"] >= allowance:
            stats["stop"] = "lpwork"; break
        if stats["work"] >= MAX_WORK:
            stats["stop"] = "work"; break
        candidates = proposals(blocks, current.x, budget=stats)
        new = []
        for _, c, rhs in candidates:
            key = tuple(sorted(c.items())), rhs
            if key not in seen:
                seen.add(key); new.append((c, rhs, 0))
            if len(new) >= min(MAX_BATCH, MAX_ROWS-len(rows), MAX_TOTAL-stats["rows"]):
                break
        if not new or len(rows) >= MAX_ROWS or stats["rows"] >= MAX_TOTAL:
            stats["stop"] = "retention" if len(rows) >= MAX_ROWS else "no_cuts"; break
        previous_rows = list(rows)
        previous_A, previous_b = milp._A_ub, milp._b_ub
        rows += new
        R, r = _matrix(rows, len(milp._c))
        milp._A_ub = sp.vstack([A0, R], format="csr")
        milp._b_ub = np.concatenate([b0, r])
        before = current.objective
        stats["rows"] += len(new)
        next_result = solve(max(1, allowance-stats["lpwork"]))
        stats["lpwork"] += work.get("iterations", 0)
        if next_result is None:
            rows = previous_rows
            milp._A_ub, milp._b_ub = previous_A, previous_b
            stats["stop"] = "inconclusive_lp"; break
        if current.safe_bound is not None:
            next_result.safe_bound = max(current.safe_bound, next_result.safe_bound) if next_result.safe_bound is not None else current.safe_bound
        current = next_result
        stats["batches"] += 1
        stagnant = stagnant+1 if current.objective-before <= FEASTOL*max(1., abs(before)) else 0
        aged = []
        for c, rhs, age in rows:
            slack = sum(F(v)*F(float(current.x[k])) for k, v in c.items())-F(rhs)
            age = age+1 if slack > F(FEASTOL) else 0
            if age < 3:
                aged.append((c, rhs, age))
        if len(aged) != len(rows):
            rows = aged
            R, r = _matrix(rows, len(milp._c))
            milp._A_ub = sp.vstack([A0, R], format="csr")
            milp._b_ub = np.concatenate([b0, r])
            basis = None
        if stagnant >= 3:
            stats["stop"] = "stagnation"; break
    else:
        stats["stop"] = "rounds"
    stats["retained"] = len(rows)
    record()
    if not rows:
        # No row kept: the caller's result stands, as with the switch off.
        return initial, [], stats
    return current, [(c, rhs) for c, rhs, _ in rows], stats


def _append_native(spec, cuts):
    if not cuts:
        return
    ptr = list(spec["fixed_row_ptr"])
    cols = list(spec["fixed_cols"])
    values = list(spec["fixed_coeffs"])
    rhs = list(spec["fixed_rhs"])
    for coefs, side in cuts:
        cols.extend(int(k) for k in coefs)
        values.extend(-float(v) for v in coefs.values())
        ptr.append(len(cols))
        rhs.append(-float(side))
    spec["fixed_row_ptr"] = np.asarray(ptr,dtype=np.int64)
    spec["fixed_cols"] = np.asarray(cols,dtype=np.int64)
    spec["fixed_coeffs"] = np.asarray(values,dtype=np.float64)
    spec["fixed_rhs"] = np.asarray(rhs,dtype=np.float64)


def attach_native(spec, bundle, *, deadline=None, out_rows=None):
    """Separate the first accepted real root, before primal seed and cutoff OBBT."""
    bound_spec, milp, varmap = bundle
    if bound_spec is not spec or spec["n_cols"] != len(milp._c):
        raise ValueError("shared scalar native layout does not match its producer")
    _, cuts, stats = strengthen(
        milp, getattr(milp, "_shared_scalar_blocks", []), deadline=deadline,
    )
    _append_native(spec, cuts)
    if out_rows is not None and cuts:
        from discopt._relax.mccormick_lp import column_identities
        identities = column_identities(varmap, spec["n_cols"], spec["n_orig"], affine_powers=True)
        out_rows.append((cuts, identities, tuple(milp._bounds[:spec["n_orig"]])))
    return stats


def inherit_native(spec, bundle, source):
    """Replay only feature rows from a containing real-root box by semantics."""
    from discopt._relax.mccormick_lp import _remap_pool_rows, column_identities
    bound_spec, milp, varmap = bundle
    if bound_spec is not spec or spec["n_cols"] != len(milp._c):
        raise ValueError("shared scalar native layout does not match its producer")
    cuts, old_ids, old_box = source
    if any(lo < old_lo or hi > old_hi for (lo, hi), (old_lo, old_hi)
           in zip(milp._bounds[:spec["n_orig"]], old_box)):
        return
    R, rhs = _matrix([(c,r,0) for c,r in cuts], len(old_ids))
    identities = column_identities(varmap, spec["n_cols"], spec["n_orig"], affine_powers=True)
    A, b, _, _ = _remap_pool_rows(R.toarray(), rhs, old_ids, identities, spec["n_cols"])
    if A is not None:
        _append_native(spec, [(dict(enumerate(-row)), -side) for row,side in zip(A,b)])
