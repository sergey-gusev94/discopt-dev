"""Whether the host's evaluators work in binary64.

Shared by features whose error bounds assume binary64 arithmetic.
"""

from __future__ import annotations

import os
import sys

# JAX's own reading of a true JAX_ENABLE_X64 (any case, no surrounding spaces).
_TRUE = ("1", "true", "yes", "on", "t", "y")


def problem(model=None):
    """Why evaluation may not be binary64, or None.

    Discopt sets JAX_ENABLE_X64=1 at import unless the caller set it; a
    missing setting therefore means it was removed, and JAX then reads float32.
    Both that setting
    and, once JAX is loaded, its live configuration must be 64-bit: an
    evaluator built while JAX ran in float32 keeps float32 constants after
    64-bit mode is switched on later. With ``model``, any JAX evaluator cached
    on it also counts, since its build precision cannot be read back: callers
    check before they start and again just before they publish. Premise: no
    other thread changes JAX's process-global precision during a solve."""
    if os.environ.get("JAX_ENABLE_X64", "").lower() not in _TRUE:
        return "evaluator is not binary64"
    jax = sys.modules.get("jax")
    if jax is not None:
        # A module still being imported (for example on another thread) may
        # not expose its configuration yet: unknown precision refuses.
        try:
            x64 = bool(jax.config.jax_enable_x64)
        except Exception:
            return "evaluator precision unknown"
        if not x64:
            return "evaluator is not binary64"
    if model is not None and getattr(model, "_nlp_evaluator_cache", None):
        return "cached evaluator of unverified precision"
    return None
