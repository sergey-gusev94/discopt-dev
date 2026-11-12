"""Optional Clarabel proposals; no optimizer status or conic coefficient is trusted."""

from __future__ import annotations

import math
import time

import numpy as np

from .chordal_shor import Refusal


def available():
    from importlib import import_module

    try:
        import_module("clarabel")
        return True
    except ImportError:
        return False


def propose(problem, budget, *, elastic=False, bounds=None, norms=None, allowances=None):
    try:
        import clarabel
    except ImportError:
        return None
    import scipy.sparse as sp

    bounds = problem.bounds if bounds is None else bounds
    norms = problem.norms if norms is None else norms
    net = sorted(set(range(len(bounds))) - problem.voltage - problem.angles)
    columns = {a: i for i, a in enumerate(net)}
    nextcol = len(columns)
    entries = {}
    home = {}
    blocks = []
    root2 = math.sqrt(2.0)
    for clique in problem.cliques:
        coordinates = [2 * k + t for k in clique for t in (0, 1)]
        block = []
        for j, c in enumerate(coordinates):
            for r in coordinates[: j + 1]:
                budget.charge()
                index = nextcol
                nextcol += 1
                block.append(index)
                factor = 1.0 if r == c else 1 / root2
                entries[index] = ((r, c), factor)
                home.setdefault((r, c), (index, factor))
        blocks.append(block)
    slackcol = nextcol if elastic else None
    if elastic:
        nextcol += 1
    eq, nonneg, soc, psd = [], [], [], []
    rowmap = []
    lowmap, highmap = [], []

    def combine(a, b):
        d = dict(a)
        for k, v in b.items():
            d[k] = d.get(k, 0.0) + v
        return {k: v for k, v in d.items() if v}

    def affine(row):
        d = {columns[k[0]]: float(v) for k, v in row.network.items() if len(k) == 1}
        for (i, j), v in row.matrix.items():
            col, factor = home[i, j]
            d[col] = d.get(col, 0.0) + float(v) * (1 if i == j else 2) * factor
        return d

    for col, (ij, factor) in entries.items():
        h, hf = home[ij]
        if h != col:
            eq.append(({col: factor, h: -hf}, 0.0))
    for rid, row in enumerate(problem.rows):
        d = affine(row)
        rhs = float(row.side)
        weight = max(float(allowances[rid]) if allowances is not None else 0.0, 1e-12)
        if row.equality:
            if not elastic:
                rowmap.append(("eq", len(eq)))
                eq.append((d, rhs))
            else:
                rowmap.append(("pair", len(nonneg)))
                nonneg.append((combine(d, {slackcol: -weight}), rhs))
                nonneg.append((combine({k: -v for k, v in d.items()}, {slackcol: -weight}), -rhs))
        else:
            quadratics = [
                (columns[k[0]], float(v)) for k, v in row.network.items() if len(k) == 2 and v
            ]
            if elastic:
                d = combine(d, {slackcol: -weight})
            if not quadratics:
                rowmap.append(("ineq", len(nonneg)))
                nonneg.append((d, rhs))
            else:
                block = [(dict(d), rhs + 1.0)]
                block.extend(({col: -2 * math.sqrt(v)}, 0.0) for col, v in quadratics)
                block.append((dict(d), rhs - 1.0))
                rowmap.append(("soc", len(soc)))
                soc.append(block)
    for k, (lo, hi) in enumerate(norms):
        d = {}
        for t in (0, 1):
            col, factor = home[2 * k + t, 2 * k + t]
            d[col] = factor
        lowmap.append(len(nonneg))
        highmap.append(len(nonneg) + 1)
        w = max(1e-12, 1e-4 * (1 + max(abs(float(lo)), abs(float(hi)))))
        dl = {a: -v for a, v in d.items()}
        du = dict(d)
        if elastic:
            dl[slackcol] = -w
            du[slackcol] = -w
        nonneg.extend([(dl, -float(lo)), (du, float(hi))])
    for a in net:
        lo, hi = bounds[a]
        col = columns[a]
        if math.isfinite(lo):
            d = {col: -1.0}
            if elastic:
                d[slackcol] = -max(1e-12, 1e-4 * (1 + abs(float(lo))))
            nonneg.append((d, -float(lo)))
        if math.isfinite(hi):
            d = {col: 1.0}
            if elastic:
                d[slackcol] = -max(1e-12, 1e-4 * (1 + abs(float(hi))))
            nonneg.append((d, float(hi)))
    if elastic:
        nonneg.append(({slackcol: -1.0}, 0.0))
    for block in blocks:
        psd.append([({col: -1.0}, 0.0) for col in block])
    Arows = []
    Acols = []
    Avals = []
    rhs = []
    cones = []

    def append(rows):
        for d, b in rows:
            budget.charge(len(d) + 1)
            i = len(rhs)
            rhs.append(b)
            for j, v in d.items():
                Arows.append(i)
                Acols.append(j)
                Avals.append(v)

    if eq:
        append(eq)
        cones.append(clarabel.ZeroConeT(len(eq)))
    if nonneg:
        append(nonneg)
        cones.append(clarabel.NonnegativeConeT(len(nonneg)))
    socstarts = []
    for block in soc:
        socstarts.append(len(rhs))
        append(block)
        cones.append(clarabel.SecondOrderConeT(len(block)))
    for block, clique in zip(psd, problem.cliques):
        append(block)
        cones.append(clarabel.PSDTriangleConeT(2 * len(clique)))
    c = np.zeros(nextcol)
    P = np.zeros(nextcol)
    if elastic:
        c[slackcol] = 1.0
    else:
        for key, v in problem.objective.items():
            if len(key) == 1:
                c[columns[key[0]]] += float(v)
            elif len(key) == 2:
                P[columns[key[0]]] += 2 * float(v)
    A = sp.csc_matrix((Avals, (Arows, Acols)), shape=(len(rhs), nextcol))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.max_iter = 200
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    settings.equilibrate_max_iter = 30
    settings.iterative_refinement_max_iter = 20
    settings.time_limit = max(0.0, (budget.end - time.monotonic()) * 0.55)
    if settings.time_limit <= 0:
        raise Refusal("producer deadline")
    budget.charge()
    result = clarabel.DefaultSolver(
        sp.diags(P, format="csc"), c, A, np.array(rhs), cones, settings
    ).solve()
    budget.charge()
    # Status selects which untrusted producer to try, never whether to trust a
    # certificate. Failed objective iterates can have enormous ray multipliers;
    # spend the remaining grant on the elastic feasibility problem instead.
    if not elastic and str(result.status) not in ("Solved", "AlmostSolved"):
        return None
    z = np.asarray(result.z, dtype=float)
    if len(z) != len(rhs) or not np.isfinite(z).all():
        return None
    lam = []
    offset = len(eq)
    for kind, pos in rowmap:
        if kind == "eq":
            value = z[pos]
        elif kind == "ineq":
            value = z[offset + pos]
        elif kind == "pair":
            value = z[offset + pos] - z[offset + pos + 1]
        else:
            start = socstarts[pos]
            value = z[start] + z[start + len(soc[pos]) - 1]
        lam.append(float(value))
    diagonal = [float(z[offset + a] - z[offset + b]) for a, b in zip(lowmap, highmap)]
    return lam, diagonal
