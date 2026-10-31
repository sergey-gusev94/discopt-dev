"""Perspective structure for semicontinuous convex squares (#1064).

A convex MIQP whose continuous variables are *switched off* by binaries carries
structure the plain relaxation throws away. On the MINLPLib ``squfl`` family
(separable quadratic uncapacitated facility location) every continuous ``x`` is
tied to a binary ``y`` by a variable-upper-bound row ``x - U*y <= 0``, so
``y = 0`` forces ``x = 0``: ``x`` is *semicontinuous*.

For such an ``x`` the epigraph of ``q*x**2`` may be replaced by the
**perspective** ``q*x**2/y``, the convex hull of
``{(x, s, y) : y in {0,1}, x = 0 if y = 0, s >= q*x**2}``. Its linearizations are
the Frangioni-Gentile perspective cuts: for any reference ``z``,

    s >= 2*q*z*x - q*z**2 * y                                             (P)

valid on the two integral values of ``y``:

* ``y = 1``: the ordinary tangent to a convex function -- a global
  underestimator;
* ``y = 0``: semicontinuity gives ``x = 0``, so the true term is ``0`` and (P)
  reads ``s >= 0``.

and (P) dominates the plain tangent everywhere in ``y <= 1``, strictly wherever
``y < 1`` and ``z != 0``. This is what SCIP does automatically (Bestuzheva,
Gleixner and Vigerske, "A computational study of perspective cuts") and what
MINLPLib's hand-written ``squfl*persp`` variants encode by hand; see
``docs/references.bib``.

This module only *detects* the structure. Applying it is
``discopt.solvers.oa._strengthen_objective_cut_perspective``, which uses (P) to
strengthen the OA master's objective epigraph row.

**Why a cut and not a model rewrite.** Rewriting ``q*x**2`` to ``q*s`` with
``x**2 <= s*y`` was built first and measured: on ``squfl015-060`` /
``squfl020-150`` / ``squfl025-040`` at 60 s the primal gap collapses from
+68.9% / +114.8% / +114.9% to 0.00% / 0.00% / 0.05%, but the added row is
nonconvex-quadratic, so the model leaves the convex relaxation for the spatial
path and **the dual bound gets looser on every one**. Trading a certificate for
an incumbent is a certification regression under CLAUDE.md §5, so the rewrite
was dropped. The cut below gives up nothing: the model is untouched and the row
it strengthens is one the master already carried.

Nothing here is keyed to a problem name or shape (CLAUDE.md §2): the detector
reads the model's own linear constraints and objective Hessian.
"""

from __future__ import annotations

import logging
import os

import numpy as np

from discopt.modeling.core import (
    Model,
    Variable,
    VarType,
)

from .term_classifier import _compute_var_offset

logger = logging.getLogger(__name__)

__all__ = [
    "perspective_objective_terms",
    "perspective_oa_cut_enabled",
    "perspective_disaggregation_enabled",
]

#: Coefficients below this are treated as structurally zero when reading the
#: objective Hessian. Matches the classifier's own quadratic-term tolerance.
_ZERO_TOL = 1e-12
#: Refuse an indicator upper bound past this magnitude: a semicontinuous variable
#: with a bound that large is not really switched off by its indicator, and
#: ``q*U**2`` would swamp the row it is added to.
_U_CAP = 1e15


class _Candidate:
    """One ``q*x**2`` term whose ``x`` is semicontinuous."""

    __slots__ = ("var", "elem", "flat", "ind_var", "ind_elem", "u", "q")

    def __init__(self, var, elem, flat, ind_var, ind_elem, u, q=0.0):
        self.var = var
        self.elem = elem
        self.flat = flat
        self.ind_var = ind_var
        self.ind_elem = ind_elem
        self.u = u
        #: the term's coefficient in ``q*x**2``, MINIMIZE convention.
        self.q = float(q)


def _flat_index(var: Variable, elem: int, model: Model) -> int:
    return _compute_var_offset(var, model) + elem


def _bound(var: Variable, elem: int, which: str) -> float:
    return float(np.asarray(getattr(var, which)).flat[elem])


def _is_binary(var: Variable, elem: int) -> bool:
    if var.var_type == VarType.BINARY:
        return True
    if var.var_type != VarType.INTEGER:
        return False
    return _bound(var, elem, "lb") >= -_ZERO_TOL and _bound(var, elem, "ub") <= 1.0 + _ZERO_TOL


def _semicontinuity_rows(model: Model) -> dict[int, tuple[Variable, int, float]]:
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_semicontinuity_rows")


def _objective_hessian(model: Model):
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_objective_hessian")


def find_candidates(model: Model) -> list[_Candidate]:
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("find_candidates")


def perspective_objective_terms(model: Model) -> list[tuple[int, int, float]]:
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("perspective_objective_terms")


def perspective_oa_cut_enabled() -> bool:
    """Is the #1064 perspective strengthening of the OA objective cut switched on?

    **Default ON (graduated).** Strengthening a master cut is bound-changing
    under CLAUDE.md §5 regime 2 -- the master's optimum is the OA dual bound, so
    a tighter row moves it by construction. Unlike the *rewrite* it replaces, it
    cannot lose a certificate by changing which relaxation the model gets: the
    model is untouched and the row it strengthens is one the master already
    carried.

    It shipped default-OFF and graduated on the differential panel over the full
    affected population -- every corpus instance that carries the structure --
    which cleared both §5 bars: PANEL_CERT_CLEAN and PANEL_NET_POSITIVE (see the
    commit and ``docs/dev/performance-plan.md`` §19 for the table).

    ``DISCOPT_PERSPECTIVE_OA_CUT=0`` is the opt-out. Read per call, not cached at
    import, so a test can flip it without reloading.
    """
    return os.environ.get("DISCOPT_PERSPECTIVE_OA_CUT", "1").strip() not in ("", "0")


def perspective_disaggregation_enabled() -> bool:
    """Is the #1066 *disaggregated* perspective epigraph switched on?

    The strengthening above puts the perspective correction into the master's
    single aggregate objective epigraph row, so what the master gets each round
    is ``sup_z sum_i g_i(z)`` -- the sum of the per-term perspective cuts taken
    at one *common* reference point. The disaggregated form gives each term its
    own epigraph column, so the master's own LP relaxation combines each term's
    best reference independently and gets ``sum_i sup_z g_i(z)``, which is the
    full perspective closure and never weaker.

    Measured on the real instances before implementing (CLAUDE.md §4), as the
    cutting-plane closure of the master's LP relaxation with the binaries
    relaxed to ``[0, 1]``:

    ==============  ==========  =========  ==========  ============
    instance        aggregate   disagg.    optimum     disagg. % opt
    ==============  ==========  =========  ==========  ============
    squfl015-060      173.401   362.941     366.622        99.0%
    ==============  ==========  =========  ==========  ============

    The aggregate arm was still climbing after 250 cutting-plane rounds and
    51.6 s; the disaggregated arm converged in 41 rounds and 5.9 s.

    **Default ON** since the CLAUDE.md §5 graduation panel of 2026-08-29: 111
    instances (the 104 that reach the convex auto-route, plus the seven rows the
    #1066 report names that the route panel did not already carry), ON vs OFF,
    interleaved arm-by-arm per instance at a 60 s limit and default settings.

    ==========================  ==========  ==========
    metric                      OFF         ON
    ==========================  ==========  ==========
    solved to optimality        98          **99**
    total wall, all instances   1398.5 s    **1348.9 s**
    total nodes                 298 840     **292 065**
    status regressions          --          0
    ==========================  ==========  ==========

    *Cert-clean*: 438 executed checks, 0 violations -- no bound above its
    reference optimum, no incumbent below one, no instance that certified with
    the flag OFF failing to certify with it ON, and no solve error on either arm.
    *Net-positive*: one instance gains a certificate (``squfl025-040``, whose
    dual bound moves 143.83 -> 197.33 against a 197.334 optimum and which
    finishes in 32.5 s instead of exhausting the limit), and the aggregate wall
    and node counts both fall. The only material single-instance slowdown is
    ``slay07h`` (23.9 -> 27.5 s), still optimal.

    ``DISCOPT_PERSPECTIVE_DISAGG=0`` is the opt-out and keeps the aggregate path
    exactly as it was. Read per call, not cached at import, so a test can flip it
    without reloading.
    """
    return os.environ.get("DISCOPT_PERSPECTIVE_DISAGG", "1").strip() not in ("", "0")
