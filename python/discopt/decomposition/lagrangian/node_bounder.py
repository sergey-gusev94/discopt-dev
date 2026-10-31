"""Numerical Lagrangian matrix helper with a suspended original-Model factory."""

from __future__ import annotations

import logging
import time

import numpy as np

from discopt.modeling.core import Model
from discopt.solvers import SolveStatus

logger = logging.getLogger(__name__)


class LagrangianNodeBounder:
    """Raw matrix numerical helper; no original-Model authority is established.

    The Model-taking factory is suspended. Explicit matrix callers retain the
    numerical constructor/subproblem contract without a source certificate.
    """

    def __init__(
        self,
        c: np.ndarray,
        c_offset: float,
        A_c: np.ndarray,
        r_c: np.ndarray,
        A_b: np.ndarray,
        r_b: np.ndarray,
        integrality: np.ndarray,
        milp_solver,
    ) -> None:
        self.c = c
        self.c_offset = c_offset
        self.A_c = A_c
        self.r_c = r_c
        self.A_b = A_b
        self.r_b = r_b
        self.integrality = integrality
        self._milp = milp_solver
        self.n = c.shape[0]
        self.m_coup = A_c.shape[0]
        self.lam = np.zeros(self.m_coup)
        self.root_bound: float | None = None

    # ── construction ──────────────────────────────────────────

    @classmethod
    def try_build(cls, model: Model) -> "LagrangianNodeBounder | None":
        """Refuse this unqualified original-Model consequence owner."""
        from discopt._certified_views import suspend

        suspend("LagrangianNodeBounder.try_build")

    # ── subproblem ────────────────────────────────────────────

    def _subproblem(
        self,
        lam: np.ndarray,
        node_lb: np.ndarray,
        node_ub: np.ndarray,
        time_limit: float,
    ) -> tuple[float | None, np.ndarray | None]:
        """Return ``(L, residual)`` for the relaxed subproblem, or ``(None, None)``."""
        c_lag = self.c + (self.A_c.T @ lam if self.m_coup else 0.0)
        bounds = [(float(node_lb[i]), float(node_ub[i])) for i in range(self.n)]
        res = self._milp(
            c_lag,
            A_ub=self.A_b if self.A_b.shape[0] else None,
            b_ub=self.r_b if self.A_b.shape[0] else None,
            bounds=bounds,
            integrality=self.integrality,
            time_limit=time_limit,
            gap_tolerance=1e-6,
        )
        if res.x is None:
            return None, None
        # Use the rigorous dual bound on the subproblem so L stays a valid
        # lower bound even if the subproblem solve stops early.
        sub_lb = (
            res.bound
            if res.bound is not None
            else (res.objective if res.status == SolveStatus.OPTIMAL else None)
        )
        if sub_lb is None:
            return None, None
        z = np.asarray(res.x, dtype=np.float64)
        L = float(sub_lb) - float(lam @ self.r_c) + self.c_offset
        residual = self.A_c @ z - self.r_c
        return L, residual

    # ── root dual ─────────────────────────────────────────────

    def solve_root_dual(
        self,
        root_lb: np.ndarray,
        root_ub: np.ndarray,
        *,
        max_iters: int = 40,
        time_budget: float = 5.0,
        alpha0: float = 1.5,
        patience: int = 5,
    ) -> float | None:
        """Subgradient ascent over the root box to fix good multipliers ``λ*``."""
        t0 = time.perf_counter()
        lam = np.zeros(self.m_coup)
        best = -np.inf
        alpha = alpha0
        stall = 0
        for _ in range(max_iters):
            if time.perf_counter() - t0 > time_budget:
                break
            L, residual = self._subproblem(lam, root_lb, root_ub, time_limit=2.0)
            if L is None or residual is None:
                break
            if L > best:
                best = L
                self.lam = lam.copy()
                stall = 0
            else:
                stall += 1
            gnorm2 = float(residual @ residual)
            if gnorm2 < 1e-16:
                break
            target = best + max(1.0, abs(best))  # optimistic (no UB at root)
            step = alpha * max(target - L, 1e-9) / gnorm2
            lam = np.maximum(0.0, lam + step * residual)
            if stall >= patience:
                alpha *= 0.5
                stall = 0
        self.root_bound = float(best) if best > -np.inf else None
        return self.root_bound

    # ── per-node bound ────────────────────────────────────────

    def node_bound(
        self,
        node_lb: np.ndarray,
        node_ub: np.ndarray,
        *,
        time_limit: float = 2.0,
    ) -> float | None:
        """Valid lower bound on the node's optimum at the fixed root ``λ*``."""
        L, _ = self._subproblem(self.lam, node_lb, node_ub, time_limit=time_limit)
        return L


__all__ = ["LagrangianNodeBounder"]
