"""Import-time switch and completed preparation boundary for frustrated cycles.

This module deliberately has no dependency on the modeling classes. Solve
entries import it without a cycle, and never acquire an extra active frame.
"""
import os
import time

ORIGINAL_PERF_COUNTER = time.perf_counter

ENABLED = os.environ.get("DISCOPT_FRUSTRATED_CYCLES", "0").strip().lower() in {
    "1", "true", "yes", "on",
}


def prepare(model, time_limit, outer=False, gap_tolerance=1e-4, abs_gap_tolerance=None):
    started = ORIGINAL_PERF_COUNTER()
    from discopt._relax.frustrated_cycles import prepare as prepare_feature
    return prepare_feature(model, time_limit, outer, gap_tolerance, abs_gap_tolerance,
                           _started=started)


def adopt(source, model, remaining):
    from discopt._relax.frustrated_cycles import adopt as adopt_feature
    return adopt_feature(source, model, remaining)


def seed(tree, model):
    from discopt._relax.frustrated_cycles import seed as seed_feature
    return seed_feature(tree, model)


def finish(model, result, raw=False):
    from discopt._relax.frustrated_cycles import finish as finish_feature
    return finish_feature(model, result, raw)


def uniform_rows(ctx, model):
    from discopt._relax.frustrated_cycles import uniform_rows as add_rows
    return add_rows(ctx, model)


def prework_seconds(model,seconds):
    from discopt._relax.frustrated_cycles import prework_seconds as total
    return total(model,seconds)


def cleanup(model):
    if not hasattr(model, "_frustrated_cycles_session"):
        return
    from discopt._relax.frustrated_cycles import cleanup as cleanup_feature
    return cleanup_feature(model)
