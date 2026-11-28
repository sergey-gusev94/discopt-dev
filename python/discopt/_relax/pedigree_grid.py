"""Objective-grid certificate for the checked pedigree-lifting incumbent.

``DISCOPT_PEDIGREE_GRID`` (default on; ``=0`` switches it off, and off only
reads the switch) lets ``pedigree_lifting.publish`` publish its checked
incumbent as a proved optimum through
:func:`discopt.solvers._publication.exact_optimum`. It acts after the final
check has passed and the paid result is ready; on any refusal the paid result
is published unchanged.

Premise. The bound ``lower = min(D, z - E - g)`` of
``pedigree_lifting.backend_bound`` rests on the MILP dual bound of the pinned
HiGHS 1.15.1, as the paid result does: ``attempt`` checks the version at run
time and refuses on any other before it solves. It bounds the minimization
objective at every exactly feasible point. Every other step here is exact.

Certificate. Let m_i be the stored costs of the binaries, in minimization
units, and for a decimal scale q let k_i = round(q*m_i), e_i = m_i - k_i/q and
Delta = sum |e_i|. With K(x) = sum k_i*x_i, an integer at every binary x, and
the checked rounding r with objective z,

    z(x) - z = (K(x) - K(r))/q + sum e_i*(x_i - r_i),   |x_i - r_i| <= 1.

Fixed zeros are zero at r and at every exactly feasible point. If
z - lower + Delta < 1/q, then z(x) >= lower gives K(x) - K(r) > -1, so
K(x) >= K(r) and z(x) >= z - Delta =: m. The scale q is the first power of ten
for which z - lower + Delta <= 1/(100*q), so the gap that rests on the premise
stays at most 1% of the grid step.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
from fractions import Fraction as Q

_logger = logging.getLogger(__name__)

SCALES = tuple(10**d for d in range(7))
MARGIN = 100


def _report(line):
    """Write ``line`` to stderr, best-effort: a failed write must not block the
    result, proved or paid, that the caller publishes."""
    try:
        print(line, file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - a diagnostic only
        # A logging handler can write to the same broken stream.
        with contextlib.suppress(Exception):
            _logger.debug("pedigree-grid line not written: %s: %s", type(exc).__name__, exc)


def marker(applicable, acted, elapsed):
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
        _report(
            f"[feature] name=pedigree-grid applicable={int(applicable)} acted={int(acted)} "
            f"seconds={elapsed:.9f}"
        )


def grid_minimum(p, z, lower):
    """``(m, q, Delta)`` for the first scale whose certificate holds, or None.

    ``p`` is the plan, ``z`` the exact minimization objective of the checked
    rounding and ``lower`` a bound on it at every exactly feasible point.
    """
    flip = -1 if p.maximize else 1
    costs = [flip * v for k, v in p.objective.items() if k and p.upper[k[0]]]
    for q in SCALES:
        delta = sum((abs(c - Q(round(c * q), q)) for c in costs), Q(0))
        if z - lower + delta <= Q(1, MARGIN * q):
            return z - delta, q, delta
    return None


def optimum(model, p, options, r, z, lower):
    """The proved optimum ``(objective, bound, stats)`` in model units, or None.

    ``r`` is the checked rounding (it passed every stored row exactly), ``z``
    its exact minimization objective and ``lower`` the pre-transport bound of
    ``pedigree_lifting.backend_bound``. ``options`` holds the resolved gap
    tolerances (missing: the host defaults). Publishes only the pair the exact-optimum gate returns.
    """
    from discopt.solvers._publication import _drop_new_caches, exact_optimum, start_points

    from .pedigree_lifting import Refuse, binary64_evaluation, up

    started = time.perf_counter()
    before = set(vars(model))
    proved = None
    try:
        if lower > z:
            # The premise failed at a point in hand; the paid result stays.
            raise Refuse("contract failure: backend bound above the checked incumbent")
        found = grid_minimum(p, z, lower)
        if found is None:
            raise Refuse("objective grid margin")
        m, q, delta = found
        flip = -1 if p.maximize else 1
        published = exact_optimum(
            model,
            r,
            flip * -up(-m),  # m rounded outward, in model units
            stored=(flip * z, flip * z),  # r is stored exactly: its entries are 0 or 1
            gap_tolerance=float(options.get("gap_tolerance", 1e-4)),
            abs_gap_tolerance=options.get("abs_gap_tolerance"),
            exact=flip * m,
            starts=start_points(None, None, model),
        )
        if published is None:
            raise Refuse("exact-optimum publication check")
        binary64_evaluation(model)  # again: the gate may have built an evaluator
        objective, bound = published
        proved = (
            objective,
            bound,
            {
                "pedigree-grid/q": q,
                "pedigree-grid/Delta": up(delta),
                "pedigree-grid/gap": up(z - lower),
            },
        )
    except Exception as exc:  # noqa: BLE001 - any failure keeps the paid result
        _drop_new_caches(model, before)
        reason = str(exc) if isinstance(exc, Refuse) else f"{type(exc).__name__}: {exc}"
        # A contract failure is reported whether or not markers are on.
        if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1" or reason.startswith(
            "contract failure"
        ):
            _report(f"[pedigree-grid] refused: {reason}")
    marker(True, proved is not None, time.perf_counter() - started)
    return proved
