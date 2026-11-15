"""Import-time switch and completed preparation boundary for frustrated cycles.

This module deliberately has no dependency on the modeling classes. Solve
entries import it without a cycle, and never acquire an extra active frame.
"""
import time

ORIGINAL_PERF_COUNTER = time.perf_counter

from discopt import _solve_features

ENABLED = _solve_features.AVAILABLE[_solve_features.FRUSTRATED]


def enabled():
    return ENABLED and _solve_features.enabled(_solve_features.FRUSTRATED)


def prepare(model, time_limit, outer=False, gap_tolerance=1e-4, abs_gap_tolerance=None):
    if not enabled():
        return time_limit
    started = ORIGINAL_PERF_COUNTER()
    from discopt._relax.frustrated_cycles import prepare as prepare_feature
    return prepare_feature(model, time_limit, outer, gap_tolerance, abs_gap_tolerance,
                           _started=started)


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
