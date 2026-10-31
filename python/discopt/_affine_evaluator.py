"""Numerical evaluation of admitted scalar affine source views.

Coefficients and constants come from the shared native exact owner. Evaluation
uses ordinary floating arithmetic; original-row feasibility uses exact_row,
separately. Row slots, offsets and objective constants are retained."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

from discopt.modeling.core import Model


def _csr_rows(A: Any, n_cols: int) -> Any:
    """``A`` as canonical CSR (sorted, duplicates summed), at most ``n_cols`` columns."""
    M = sp.csr_matrix(A, dtype=np.float64)
    if M.shape[1] > n_cols:
        M = M[:, :n_cols].tocsr()
    M.sum_duplicates()
    M.sort_indices()
    return M


def affine_constraint_rows(
    model: Model, n_orig: int, memo: Optional[dict] = None
) -> Optional[tuple[Any, np.ndarray, list[tuple[int, int, Any]]]]:
    """Adapt the operation's admitted affine rows, preserving original slots."""
    from discopt._certified_views import affine_rows

    return affine_rows(model)


class AffineEvaluator:
    """The evaluator protocol's row and objective half, exact for an all-affine model.

    Implements what the post-solve consumers read -- ``n_variables``,
    ``n_constraints``, ``variable_bounds``, ``constraint_row_map``,
    ``evaluate_objective`` / ``evaluate_gradient`` (minimized, negated for a
    MAXIMIZE model, as the tape and JAX evaluators report it),
    ``evaluate_constraints`` and the Jacobian in sparse and dense form -- and
    nothing else: no Hessian, so an NLP solver handed one fails loudly rather than
    getting a guessed one. Build with :meth:`try_build`.
    """

    def __init__(
        self,
        model: Model,
        J: Any,
        g0: np.ndarray,
        row_map: list[tuple[int, int, Any]],
        c: Any,
        c0: float,
    ) -> None:
        from discopt._repr_cache import readonly_model_repr

        rep = readonly_model_repr(model)
        self._model = model
        self._negate = rep.objective_sense == "maximize"
        self._source_bounds = (
            np.asarray([rep.var_lb(j)[0] for j in range(rep.n_var_blocks)]),
            np.asarray([rep.var_ub(j)[0] for j in range(rep.n_var_blocks)]),
        )
        self._J = J
        self._g0 = g0
        self._row_map = row_map
        self._c = c  # (1, n) CSR, or None for a constant objective
        self._c0 = float(c0)
        self._n_variables = int(J.shape[1])

    @classmethod
    def try_build(cls, model: Model) -> Optional["AffineEvaluator"]:
        """Build only from admitted native affine data."""
        from discopt._source_capture import operation

        with operation(model) as op:
            rep = op.repr
            view = rep.exact_affine(rep.objective_id())
            rows = affine_constraint_rows(model, rep.n_vars)
            if view is None or rows is None:
                return None
            c0, terms = view
            c = sp.csr_matrix(
                ([a for j, a in terms], ([0] * len(terms), [j for j, a in terms])),
                shape=(1, rep.n_vars),
            )
            J, g0, row_map = rows
            return cls(model, J, g0, row_map, c, c0)

    @property
    def n_variables(self) -> int:
        return self._n_variables

    @property
    def n_constraints(self) -> int:
        return int(self._J.shape[0])

    @property
    def variable_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the detached captured box, not a live model bound view."""
        return tuple(a.copy() for a in self._source_bounds)

    def constraint_row_map(self) -> list[tuple[int, int, Any]]:
        return list(self._row_map)

    def _x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.shape[0] != self._n_variables:
            raise ValueError(f"point has {x.shape[0]} entries, model has {self._n_variables}")
        return x

    def evaluate_objective(self, x: np.ndarray) -> float:
        x = self._x(x)
        f = self._c0 + (0.0 if self._c is None else float((self._c @ x)[0]))
        return -f if self._negate else f

    def evaluate_gradient(self, x: np.ndarray) -> np.ndarray:
        self._x(x)
        if self._c is None:
            grad = np.zeros(self._n_variables, dtype=np.float64)
        else:
            grad = np.asarray(self._c.toarray(), dtype=np.float64).ravel()
        return -grad if self._negate else grad

    def evaluate_constraints(self, x: np.ndarray) -> np.ndarray:
        g: np.ndarray = np.asarray(self._J @ self._x(x), dtype=np.float64) + self._g0
        return g

    def evaluate_sparse_jacobian(self, x: np.ndarray) -> Any:
        self._x(x)
        return self._J.copy()

    def evaluate_jacobian(self, x: np.ndarray) -> np.ndarray:
        self._x(x)
        return np.asarray(self._J.toarray(), dtype=np.float64)


#: ``cached_by_fingerprint`` treats ``None`` as a miss; a declined build is cached as this.
_DECLINED = object()


def _affine_evaluator(model: Model) -> Optional[AffineEvaluator]:
    """Build from the active detached source, or recapture for a new operation.

    The compatibility cache helper does not retain cross-operation authority.
    Evaluator bounds and row metadata stay pinned to this captured image.
    """
    from discopt._evaluator_cache import cached_by_fingerprint

    def _build(m: Model) -> Any:
        ev = AffineEvaluator.try_build(m)
        return _DECLINED if ev is None else ev

    built = cached_by_fingerprint(model, "_affine_evaluator_cache", _build)
    return None if built is _DECLINED else built


def post_solve_evaluator(model: Model) -> Any:
    """:class:`AffineEvaluator` for an all-affine model, else ``make_evaluator``.

    For the post-solve consumers that read only rows and the objective (#1743).
    """
    ev = _affine_evaluator(model)
    if ev is not None:
        return ev
    from discopt._tape_nlp_evaluator import make_evaluator

    return make_evaluator(model)
