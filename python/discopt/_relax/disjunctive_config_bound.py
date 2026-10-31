"""Disjunctive configuration bound for gated-configuration MINLPs (#732 Stage 2).

For models whose objective couples through integer-multilinear products (the #707
reform class), the tree's global dual is dominated by shallow nodes where the
configuration selectors are fractional and every cost coupling relaxes to ~0
(the L3 wall of ``docs/dev/ex1252-certification-plan.md``). But the configuration
space itself is tiny: the reform records which integer factors gate the products
(``model._ipx_config_indicators`` — range-{0,1} selectors — and
``model._ipx_config_counts`` — small-range counts, e.g. pump multiplicities).

This pass computes a valid global lower bound by **partitioning on the
configuration variables** instead of relaxing across them:

1. Enumerate the ``2^k`` indicator patterns (every feasible point has integral
   indicators; the patterns partition the box).
2. Per configuration box: interval **FBBT** (fresh Rust repr per box — proves the
   degenerate patterns crossed/empty in milliseconds, which the ill-conditioned
   LP cannot Farkas-certify), then budgeted **OBBT** with the incumbent cutoff,
   then the node **LP** bound.
3. **Unit-peel** the weakest surviving leaf on a configuration count variable
   (``{lo}`` vs ``[lo+1, ub]`` — a partition of the integer domain, the same
   implied-integrality trust the #707 reform itself relies on), best-first,
   under a leaf/wall budget.

Anytime-valid by construction: every child inherits its parent's bound until its
own is certified, so ``min over leaves`` is a valid lower bound at any budget
cutoff; leaves pruned infeasible contribute nothing and leaves pruned by the
incumbent cutoff contribute their certified bound. Soundness: FBBT/OBBT/LP are
each sound per box, the indicator patterns partition the box exactly, and the
unit-peel partitions the integer domain of a reform-expanded (declared or
implied integer) variable.

Entry experiments (recorded in the plan doc): per-config bounds 71644–115466 on
the single-line ex1252 patterns (one pruned outright by the incumbent cutoff),
12/16 pump-dichotomy children of a multi-line pattern pruned, and the FBBT step
closing the ``numerical`` leaves that poisoned the min.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from discopt.modeling.core import Model

logger = logging.getLogger(__name__)

# A leaf whose certified LP bound sits within this of the incumbent is pruned by
# the cutoff (mirrors the solver's absolute gap tolerance).
_CUTOFF_EPS = 1e-6
# FBBT iteration cap per box (the per-box repr build + sweep measures ~4 ms).
_FBBT_MAX_ITER = 20
_FBBT_TOL = 1e-9


@dataclass
class DisjunctiveConfigResult:
    """Outcome of the disjunctive configuration pass.

    ``bound`` is a valid global lower bound for the model over the input box, or
    ``None`` when the pass declined / could not certify anything above ``-inf``.
    ``infeasible`` is True only when EVERY configuration pattern was pruned
    infeasible — a rigorous proof the input box contains no feasible point.

    ``stopped_on`` records *what ended the pass*, following the same convention as
    ``WorkBudget.stopped_on`` (#912):

    * ``"budget"``    — the ``max_leaf_solves`` leaf budget was spent. The bound is
      a reproducible function of the input and the budget.
    * ``"deadline"``  — the wall-clock ``deadline`` fired first. The bound is then
      a function of **how fast the machine is**, and comparing it against a fixed
      quality bar measures the runner, not the relaxation.
    * ``"exhausted"`` — the search ran out of work (no splittable leaf left)
      before either limit. Also reproducible.

    Without this field the two reproducible outcomes and the irreproducible one
    are indistinguishable in the result, which is exactly how a slow runner came
    to look like a bound regression on ``ex1252`` (#960 post-merge).
    """

    bound: Optional[float] = None
    infeasible: bool = False
    n_processed: int = 0
    n_pruned_infeasible: int = 0
    n_pruned_cutoff: int = 0
    n_leaves: int = 0
    wall: float = 0.0
    stopped_on: str = "exhausted"


@dataclass
class _Leaf:
    lb: np.ndarray
    ub: np.ndarray
    bound: float  # inherited from the parent until certified — always valid
    certified: bool = False
    attempts: int = 0
    depth: int = 0
    spatial_depth: int = 0  # number of continuous bisections on this path
    terminal: bool = False  # no splittable variable remains / budget-terminal
    key: tuple = field(default_factory=tuple)


def _box_fbbt(model: Model, lb: np.ndarray, ub: np.ndarray):
    """Interval FBBT restricted to ``[lb, ub]`` via a fresh Rust repr.

    Returns ``(tight_lb, tight_ub, crossed)``. Abstains -- the input box with
    ``crossed=False``, sound because FBBT is a tightener -- when the model has no
    Rust repr (``model_to_repr``'s documented ``ValueError``) or the repr's block
    layout does not match the flat box. Any other exception is a defect and
    propagates (#1514).
    """
    from discopt._relax.problem_classifier import MODEL_TO_REPR_DECLINES
    from discopt._rust import model_to_repr

    try:
        rep = model_to_repr(model, getattr(model, "_builder", None))
    except MODEL_TO_REPR_DECLINES as exc:  # #1520: the full documented set
        logger.debug("disjunctive pass: per-box FBBT abstained, no Rust repr: %s", exc)
        return lb, ub, False
    off = 0
    for bi, v in enumerate(model._variables):
        rep.tighten_var_bounds(bi, list(lb[off : off + v.size]), list(ub[off : off + v.size]))
        off += v.size
    fl, fu = rep.fbbt(max_iter=_FBBT_MAX_ITER, tol=_FBBT_TOL)
    tl = np.concatenate([np.atleast_1d(np.asarray(b, dtype=np.float64)) for b in fl])
    tu = np.concatenate([np.atleast_1d(np.asarray(b, dtype=np.float64)) for b in fu])
    if tl.shape != lb.shape:
        return lb, ub, False
    # Intersect defensively (FBBT starts from the written box, so this is a
    # no-op unless the binding returned something unexpected).
    tl = np.maximum(tl, lb)
    tu = np.minimum(tu, ub)
    crossed = bool(np.any(tl > tu + 1e-9))
    return tl, tu, crossed


def _split_var(
    leaf: _Leaf,
    count_flats: list[int],
    cont_flats: list[int],
    root_width: np.ndarray,
    max_spatial_depth: int,
) -> Optional[tuple[str, int]]:
    """Next split for the leaf: a count unit-peel, else a continuous bisection.

    Count variables first (fixing the configuration is what couples the cost
    terms); once none has integer width left, fall to spatial bisection of the
    widest-relative continuous nonlinear participant (#732 Stage 4 — the cubic
    block's x6-class variables; measured +12.5% min-child per split at the
    config box), capped at ``max_spatial_depth`` bisections per path.
    """
    for j in count_flats:
        lo = np.ceil(leaf.lb[j] - 1e-9)
        hi = np.floor(leaf.ub[j] + 1e-9)
        if hi - lo >= 1.0:
            return ("count", j)
    if leaf.spatial_depth >= max_spatial_depth:
        return None
    best_j, best_rel = None, 0.05  # ignore near-pinned variables
    for j in cont_flats:
        w = float(leaf.ub[j] - leaf.lb[j])
        rw = float(root_width[j])
        if rw > 0.0 and np.isfinite(rw):
            rel = w / rw
            if rel > best_rel:
                best_rel, best_j = rel, j
    if best_j is None:
        return None
    return ("cont", best_j)


def compute_disjunctive_config_bound(
    model: Model,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    incumbent: Optional[float] = None,
    deadline: Optional[float] = None,
    max_leaf_solves: int = 48,
    max_indicators: int = 4,
    obbt_rounds: int = 3,
    obbt_lp_time: float = 0.2,
    root_floor: float = -np.inf,
    max_spatial_depth: int = 6,
) -> DisjunctiveConfigResult:
    """Suspended until its source and consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("compute_disjunctive_config_bound")
