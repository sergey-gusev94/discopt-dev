"""Soft absolute deadlines for nested matrix solves (perf_counter clock).

None explicitly means no limit. A nonpositive remainder must never be passed
as a backend limit: some backends interpret zero as unlimited. Native calls
remain cooperative; these checks cannot preempt an opaque backend.
"""

import time


def enclosing_deadline(time_limit=None, deadline=None):
    if time_limit is None:
        return deadline
    child = time.perf_counter() + max(0.0, float(time_limit))
    return child if deadline is None else min(child, deadline)


def remaining(deadline):
    return None if deadline is None else max(0.0, deadline - time.perf_counter())


def expired(deadline):
    return deadline is not None and remaining(deadline) <= 0.0


def bounded_options(options, deadline):
    """Fresh backend options, or None when no call may start."""
    left = remaining(deadline)
    if left is not None and left <= 0.0:
        return None
    opts = dict(options)
    if left is not None:
        opts["max_wall_time"] = min(float(opts.get("max_wall_time", left)), left)
    return opts
