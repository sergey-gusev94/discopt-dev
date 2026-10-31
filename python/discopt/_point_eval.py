"""Detached numerical expression callbacks.

Callbacks pin their canonical tape and never consult live source. Building a new
callback captures current source; PointEvaluator does not retain identity-only
cross-operation entries. Unsupported lowerings refuse instead of reading live
expressions through another backend. Numerical values are not exact row proofs."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def _tape_or_none(expr: Any, model: Any) -> tuple[np.ndarray, list] | None:
    """``(nodes, holes)``: ``expr`` as ``NlExpr`` nodes plus its numpy holes, or ``None``.

    ``None`` means the tape cannot represent it (or POUNCE is unusable), never a
    numerical failure, so a caller cannot confuse "no tape" with "bad point".
    """
    from discopt._nl_expr_compiler import UnsupportedForTape, compile_to_nl_array
    from discopt._tape_holes import hole_sink
    from discopt._tape_nlp_evaluator import pounce_usable

    if not pounce_usable():
        return None
    n = sum(v.size for v in model._variables)
    try:
        with hole_sink(n) as sink:
            nodes = compile_to_nl_array(expr, model)
    except UnsupportedForTape:
        return None
    return nodes, list(sink.holes)


def _jax_fallback(expr: Any, model: Any, why: str) -> Callable[[np.ndarray], np.ndarray]:
    """Live-source fallback has no authority after canonical-source refusal."""
    from discopt._certified_views import suspend

    suspend("source-backed point callback")


def compile_point_fn(expr: Any, model: Any) -> Callable[[np.ndarray], np.ndarray]:
    """``fn(x_flat) -> value`` for ``expr``, with the same shape as the expression.

    Supported immutable scalar source is captured at compilation. Parameters
    and unsupported source layouts refuse at the owning boundary.
    """
    lowered = _tape_or_none(expr, model)
    if lowered is None:
        return _jax_fallback(expr, model, "the POUNCE tape has no lowering for it")
    nodes, holes = lowered
    flat_nodes = nodes.reshape(-1).tolist()
    shape = nodes.shape

    def fn(x: np.ndarray) -> np.ndarray:
        xs = [float(t) for t in np.asarray(x, dtype=np.float64).reshape(-1)]
        # A hole's outputs are tape slots after the model's own variables (in
        # creation order); fill them from numpy before evaluating the nodes.
        for h in holes:
            arg = np.fromiter((e.eval(xs) for e in h.arg_nodes.reshape(-1)), dtype=np.float64)
            xs.extend(np.asarray(h.f(arg.reshape(h.in_shape)), dtype=np.float64).reshape(-1))
        out = np.fromiter((e.eval(xs) for e in flat_nodes), dtype=np.float64, count=len(flat_nodes))
        return out.reshape(shape)

    return fn


def evaluate_at(expr: Any, model: Any, x_flat: np.ndarray) -> np.ndarray:
    """The value of ``expr`` at ``x_flat`` (one-shot :func:`compile_point_fn`)."""
    return compile_point_fn(expr, model)(x_flat)


class PointEvaluator:
    """Recapture each call and evaluate through its detached numerical callback."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self._params: bytes | None = None
        # Keyed by ``id(expr)``: the caller holds the expressions, so ids are stable.
        self._cache: dict[int, Callable[[np.ndarray], np.ndarray]] = {}

    def _param_key(self) -> bytes:
        return b"|".join(
            np.ascontiguousarray(p.value, dtype=np.float64).tobytes()
            for p in self._model._parameters
        )

    def __call__(self, expr: Any, x_flat: np.ndarray) -> np.ndarray:
        """Recapture between operations; the compiled function itself is detached."""
        return compile_point_fn(expr, self._model)(x_flat)
