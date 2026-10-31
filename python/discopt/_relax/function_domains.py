"""Function-domain restrictions are suspended pending source qualification.

The diagnostic argument recognizer remains available. Neither the public row
producer nor its private entry can reuse an identity-only restriction cache or
fall back to a numerical coefficient collector.
"""

from __future__ import annotations

import os

import numpy as np

from discopt.modeling.core import BinaryOp, Constant, Expression, FunctionCall, Model

#: Lower edge of each function's argument domain.
_DOMAIN_LO = {"log": 0.0, "log2": 0.0, "log10": 0.0, "sqrt": 0.0, "log1p": -1.0}


def function_domains_enabled() -> bool:
    """``DISCOPT_FBBT_SIGN_DOMAIN``: read at call time. Default ON (#1982 bundle graduation)."""
    return os.environ.get("DISCOPT_FBBT_SIGN_DOMAIN", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


def _domain_arg(node: Expression):
    """``(argument, lo)`` when ``node`` requires ``argument >= lo``, else ``None``."""
    if isinstance(node, FunctionCall) and node.func_name in _DOMAIN_LO and node.args:
        return node.args[0], _DOMAIN_LO[node.func_name]
    if isinstance(node, BinaryOp) and node.op == "**" and isinstance(node.right, Constant):
        p = np.asarray(node.right.value)
        if p.ndim == 0 and np.isfinite(float(p)) and abs(float(p) - round(float(p))) >= 1e-12:
            return node.left, 0.0
    return None


def affine_domain_rows(model: Model) -> list[tuple[dict[int, float], float, float]]:
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("affine_domain_rows")


def _affine_domain_rows(model: Model) -> list[tuple[dict[int, float], float, float]]:
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_affine_domain_rows")
