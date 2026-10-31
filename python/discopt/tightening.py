"""Exact scalar bound projection on a private captured source box.

Only admitted affine rows can justify contractions or source-row contradictions.
The returned domain never mutates the model. Unavailable arithmetic refuses;
nonlinear propagation and probing remain suspended.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from discopt.modeling.core import Model

__all__ = ["BoundTightening", "fbbt_box", "probe_box"]


@dataclass
class BoundTightening:
    """Result of an FBBT bound-tightening pass.

    Attributes
    ----------
    lb, ub : np.ndarray
        Tightened flat (per-scalar) variable bounds. Always a subset of the
        input box (each bound intersected, never loosened).
    infeasible : bool
        True for an empty input domain or an exact original-row contradiction.
        Source-row slots are reported separately from domain emptiness.
    n_tightened : int
        Number of scalar variables whose lower or upper bound was strictly
        improved.
    """

    lb: np.ndarray
    ub: np.ndarray
    infeasible: bool
    n_tightened: int
    source_sha256: str | None = None
    input_lb: tuple[float, ...] = ()
    input_ub: tuple[float, ...] = ()
    source_row_contradictions: tuple[int, ...] = ()


def _block_sizes(shapes: list[list[int]]) -> list[int]:
    sizes = []
    for shp in shapes:
        n = 1
        for d in shp:
            n *= d
        sizes.append(n)
    return sizes


def fbbt_box(
    model: Model, *, max_iter: int = 20, tol: float = 1e-9, repr_: Any = None
) -> BoundTightening:
    """Exact scalar projection on a private copy of the captured original domain."""
    from discopt._certified_views import SourceRefusal
    from discopt._source_capture import operation

    with operation(model) as op:
        if repr_ is not None and repr_ is not op.repr:
            raise SourceRefusal("bound tightening requires the current operation representation")
        rep = op.repr
        lo = np.asarray([rep.var_lb(j)[0] for j in range(rep.n_vars)])
        hi = np.asarray([rep.var_ub(j)[0] for j in range(rep.n_vars)])
        delta = rep.in_tree_presolve(
            lo.tolist(), hi.tolist(), node_depth=0, depth_stride=1, max_iter=max_iter, tol=tol
        )
        if delta["exact_refusals"]:
            raise SourceRefusal("exact projection declined: " + str(delta["exact_refusals"]))
        new_lo, new_hi = np.asarray(delta["lb"]), np.asarray(delta["ub"])
        return BoundTightening(
            new_lo,
            new_hi,
            delta["infeasible"],
            int(np.count_nonzero((new_lo > lo) | (new_hi < hi))),
            op.source_sha256,
            tuple(lo),
            tuple(hi),
            tuple(delta["source_row_contradictions"]),
        )


def probe_box(
    model: Model,
    *,
    max_iter: int = 8,
    tol: float = 1e-9,
    max_vars: int = 64,
    incumbent: float | None = None,
) -> BoundTightening:
    """Suspended until its source and consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("probe_box")
