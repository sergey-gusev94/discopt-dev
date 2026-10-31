"""Raw matrix differentiable helpers; the original-Model solve owner is suspended."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, cast

import numpy as np

from discopt._relax.problem_classifier import (
    ProblemClass,
)
from discopt._relax.problem_classifier import (
    dense_A as _dense_A,
)
from discopt._relax.problem_classifier import (
    dense_Q as _dense_Q,
)
from discopt.modeling.core import Model, Parameter

logger = logging.getLogger(__name__)


@dataclass
class UnifiedDiffResult:
    """Result from a differentiable solve.

    Attributes:
        status: Termination status.
        objective: Optimal objective value.
        x: Solution as flat array.
        x_dict: Solution as {var_name: array} dict.
        problem_class: Detected problem class.
        _grad_fn: Internal gradient function.
    """

    status: str
    objective: float
    x: Optional[np.ndarray] = None
    x_dict: Optional[dict[str, np.ndarray]] = None
    problem_class: Optional[ProblemClass] = None
    relaxation_obj: Optional[float] = None
    _model: Optional[Model] = None
    _primals: Optional[tuple] = None
    _solve_fn: Optional[object] = None

    def gradient(self, param: Parameter) -> np.ndarray:
        """Compute sensitivity of optimal objective w.r.t. a parameter.

        Args:
            param: A Parameter from the solved model.

        Returns:
            Gradient d(obj*)/d(param) as numpy array.
        """
        if self._model is None or self._solve_fn is None:
            raise ValueError("Gradient not available — model or solve function missing")
        if self.problem_class is None:
            raise ValueError("Gradient not available — problem class unknown")

        pc = self.problem_class

        # Use finite perturbation for simplicity in this initial implementation
        eps = 1e-5
        p_orig = param.value.copy()
        grad: np.ndarray = np.zeros_like(p_orig)

        for idx in np.ndindex(p_orig.shape if p_orig.shape else (1,)):
            param.value = p_orig.copy()
            if p_orig.shape:
                param.value[idx] += eps
            else:
                param.value = p_orig + eps
            r_plus = _solve_objective(self._model, pc)

            param.value = p_orig.copy()
            if p_orig.shape:
                param.value[idx] -= eps
            else:
                param.value = p_orig - eps
            r_minus = _solve_objective(self._model, pc)

            if r_plus is not None and r_minus is not None:
                if p_orig.shape:
                    grad[idx] = (r_plus - r_minus) / (2 * eps)
                else:
                    grad[()] = (r_plus - r_minus) / (2 * eps)

        param.value = p_orig
        return grad

    def relaxation_objective(self) -> Optional[float]:
        """For MIP problems, return the continuous relaxation objective."""
        return self.relaxation_obj


def _lp_forward(lp_data) -> tuple[float, np.ndarray]:
    """Forward LP solve for the differentiable path: POUNCE's interior-point KKT
    solve, returning ``(obj, x)`` in the raw (no ``obj_const``) convention.

    This is the same interior-point forward solver ``differentiable_lp`` uses for
    its ``custom_jvp`` sensitivity (POUNCE returns the analytic center, so the KKT
    system stays nonsingular). The pure-JAX ``lp_ipm_solve`` it replaced was
    retired in #370 — differentiability comes from the implicit-KKT gradient, not
    from the forward solver. Raises ``ImportError`` if POUNCE is unavailable (the
    callers already wrap this in ``try``).
    """
    from discopt.solvers.lp_pounce import solve_lp_kkt

    obj, x, *_ = solve_lp_kkt(
        lp_data.c, cast(Any, _dense_A(lp_data.A_eq)), lp_data.b_eq, lp_data.x_l, lp_data.x_u
    )
    return float(obj), np.asarray(x)


def _qp_forward(qp_data) -> tuple[float, np.ndarray]:
    """Forward QP solve for the differentiable path: POUNCE's interior-point KKT
    solve, returning ``(obj, x)`` in the raw (no ``obj_const``) convention.

    The QP counterpart of :func:`_lp_forward`, and the same argument applies: the
    forward solver only has to produce the KKT point, because differentiability
    comes from the implicit-KKT JVP in ``differentiable_qp.qp_solve_jvp``, not
    from differentiating the solver's iterations. ``differentiable_qp`` has fed on
    ``solve_qp_kkt`` all along; this module's QP arm was simply never migrated
    when #370 moved the LP arm off ``lp_ipm_solve``, and kept calling the pure-JAX
    ``qp_ipm_solve`` as a forward solver, reading only ``.x``/``.obj``.

    Measured equivalence over 12 random strictly-convex QPs (SPD ``Q``, ``n`` in
    2..8): worst relative disagreement with ``qp_ipm_solve`` 1.28e-11, and
    POUNCE's point independently verified -- primal feasibility <= 4.4e-16, KKT
    stationarity residual <= 4.0e-15. Raises ``ImportError`` if POUNCE is
    unavailable (the callers already wrap this in ``try``).
    """
    from discopt.solvers.qp_pounce import solve_qp_kkt

    obj, x, *_ = solve_qp_kkt(
        cast(Any, _dense_Q(qp_data.Q)),
        qp_data.c,
        cast(Any, _dense_A(qp_data.A_eq)),
        qp_data.b_eq,
        qp_data.x_l,
        qp_data.x_u,
    )
    return float(obj), np.asarray(x)


def _solve_objective(model: Model, problem_class: ProblemClass) -> float | None:
    """Refuse this unqualified Model-to-objective/gradient helper."""
    from discopt._certified_views import suspend

    suspend("Model differentiable objective helper")


def _unpack_solution(model: Model, x_flat):
    """Convert flat solution to {var_name: array} dict."""
    result = {}
    offset = 0
    for v in model._variables:
        size = v.size
        val = np.asarray(x_flat[offset : offset + size])
        if v.shape == () or v.shape == (1,):
            result[v.name] = val.reshape(v.shape) if v.shape == () else val
        else:
            result[v.name] = val.reshape(v.shape)
        offset += size
    return result


def differentiable_solve(
    model: Model,
    method: str = "auto",
) -> UnifiedDiffResult:
    """Refuse this unqualified original-Model consequence owner."""
    from discopt._certified_views import suspend

    suspend("unified differentiable Model solve")
