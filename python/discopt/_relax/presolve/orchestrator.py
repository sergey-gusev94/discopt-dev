"""Python wrapper that interleaves Python passes with Rust orchestrator
sweeps to a fixed point (A3 of the presolve roadmap).

The Rust orchestrator (``discopt._rust.PyModelRepr.presolve``) runs a
fixed-point loop over Rust kernels. To allow Python passes (JAX-driven
convexity, NN-embedded MINLP presolve, reverse-mode interval AD, GDP
reformulation choice) to participate, we wrap the Rust loop:

1. Run the Rust orchestrator one full sweep at a time
   (``max_iterations=1``).
2. After each sweep, run every registered Python pass in order.
   Each pass mutates the ``PyModelRepr`` (typically by tightening
   variable bounds via ``tighten_var_bounds``) and returns a delta
   dict.
3. The combined progress flag (any Rust delta or any Python delta with
   ``delta_made_progress`` true) decides whether to iterate again.
4. Loop until no progress, ``max_iterations`` exceeded, or a wall-time
   budget is hit.

This is the canonical entry point for any setup that needs Python passes
to interact with Rust-side bound tightening. ``run_root_presolve`` in
``presolve_pipeline`` remains the single-call legacy entry point and
delegates here when ``python_passes`` is non-empty.
"""

from __future__ import annotations

from typing import Any, Sequence

from .protocol import PresolvePass


def run_orchestrated_presolve(
    model_repr: Any,
    *,
    rust_passes: list[str] | None = None,
    python_passes: Sequence[PresolvePass] = (),
    max_iterations: int = 16,
    rust_kwargs: dict | None = None,
    time_limit_ms: int = 0,
) -> tuple[Any, dict]:
    """Original source is immutable; unqualified inference cannot write it."""
    from discopt._certified_views import suspend

    suspend("run_orchestrated_presolve")
