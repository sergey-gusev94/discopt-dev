"""Import-time switch and completed preparation boundary for frustrated cycles.

This module deliberately has no dependency on the modeling classes. Solve
entries import it without a cycle, and never acquire an extra active frame.
"""
import math
import os
import time

import numpy as np

ORIGINAL_PERF_COUNTER = time.perf_counter

from discopt import _solve_features

ENABLED = _solve_features.AVAILABLE[_solve_features.FRUSTRATED]


def enabled():
    return ENABLED and _solve_features.enabled(_solve_features.FRUSTRATED)


def report_refusal(started, reason, applicable=0, acted=0, seconds=None):
    """Print the marker and one refusal line, only when markers are on."""
    if os.environ.get("DISCOPT_FEATURE_MARKERS") != "1":
        return
    if seconds is None:
        seconds = time.perf_counter() - started
    print(f"[feature] name=frustrated-cycles applicable={applicable} acted={acted} seconds={seconds:.9f}")
    if reason is not None:
        print(f"[frustrated-cycles] refused: {reason}")


def precheck(model, deadline):
    """Return why the model has fewer than two unit-box coordinates, or None.

    A scalar coordinate with 0-d numeric bounds is read without broadcasting;
    every other variable takes the general path. Both count the same units.
    """
    units = coordinates = 0
    for variable in model._variables:
        size = variable.size
        coordinates += size
        if coordinates > 1_000_000 or time.perf_counter() >= deadline:
            return "coordinate precheck budget"
        lb, ub = variable.lb, variable.ub
        if (size == 1 and type(lb) is np.ndarray and type(ub) is np.ndarray and lb.ndim == ub.ndim == 0
                and lb.dtype.kind in "fiub" and ub.dtype.kind in "fiub"):
            units += float(lb) == 0 and float(ub) == 1
        else:
            try:
                lo = np.broadcast_to(np.asarray(lb, dtype=float), variable.shape or ())
                hi = np.broadcast_to(np.asarray(ub, dtype=float), variable.shape or ())
            except (TypeError, ValueError, OverflowError):
                return "unsupported bounds before lowering"
            units += int(np.count_nonzero((lo == 0) & (hi == 1)))
        if units >= 2:
            return None
    return "fewer than two unit coordinates"


def prepare(model, time_limit, outer=False, gap_tolerance=1e-4, abs_gap_tolerance=None):
    if not enabled():
        return time_limit
    started = ORIGINAL_PERF_COUNTER()
    prechecked = False
    existing = getattr(model, "_frustrated_cycles", None)
    if (getattr(model, "_frustrated_cycles_session", None) is None
            and (existing is None or existing.finalized)
            and time.perf_counter is ORIGINAL_PERF_COUNTER):
        try:
            limit = float(time_limit)
        except (TypeError, ValueError, OverflowError):
            limit = math.nan
        if limit > 0:
            # Most models refuse here; they do not pay the module import.
            reason = precheck(model, started + limit)
            if reason is not None:
                if existing is not None:
                    del model._frustrated_cycles
                report_refusal(started, reason)
                return time_limit
            prechecked = True
    from discopt._relax.frustrated_cycles import prepare as prepare_feature
    return prepare_feature(model, time_limit, outer, gap_tolerance, abs_gap_tolerance,
                           _started=started, _prechecked=prechecked)


def adopt(source, model, remaining):
    if not enabled():
        return None
    from discopt._relax.frustrated_cycles import adopt as adopt_feature
    return adopt_feature(source, model, remaining)


def seed(tree, model):
    if not enabled():
        return None
    from discopt._relax.frustrated_cycles import seed as seed_feature
    return seed_feature(tree, model)


def finish(model, result, raw=False):
    if not enabled():
        return result
    from discopt._relax.frustrated_cycles import finish as finish_feature
    return finish_feature(model, result, raw)


def uniform_rows(ctx, model):
    if not enabled():
        return None
    from discopt._relax.frustrated_cycles import uniform_rows as add_rows
    return add_rows(ctx, model)


def prework_seconds(model,seconds):
    if not enabled():
        return seconds
    from discopt._relax.frustrated_cycles import prework_seconds as total
    return total(model,seconds)


def begin(model):
    """Checkpoint this entry without importing or running numerical preparation."""
    if not enabled():
        return
    session = getattr(model, "_frustrated_cycles_session", None)
    entries = getattr(model, "_frustrated_cycles_entries", None)
    if entries is None:
        entries = model._frustrated_cycles_entries = []
    entries.append([session, len(session.calls) if session is not None else 0, None])


def register_owner(model, data):
    """Associate a newly prepared certificate with the entry that created it."""
    entries = getattr(model, "_frustrated_cycles_entries", None)
    if entries:
        entries[-1][2] = data


def end(model):
    """Unwind this entry on every exit; borrowed solves cannot finalize an owner."""
    entries = model._frustrated_cycles_entries
    previous, depth, created = entries.pop()
    session = getattr(model, "_frustrated_cycles_session", None)
    if session is previous and session is not None:
        del session.calls[depth:]
    elif session is not None:
        # A session created here is ours to release, including an adopted
        # model's borrowed-only session. Its shared certificate stays alive.
        del model._frustrated_cycles_session
    if created is not None:
        # finish may already have removed the session before raising its
        # fail-loud contradiction. Do not leave that creator reusable as nested.
        created.finalized = True
    if not entries:
        del model._frustrated_cycles_entries
