"""A test's direct entry into a solve's ownership scope."""

import contextlib

from discopt.modeling.core import _close_direct_record, _solve_owns_model


@contextlib.contextmanager
def owned(model):
    """Own ``model`` as a direct ``solve_model`` call does, and close the
    feature-bound record the entry opened, as that call's exit does.

    Entering :func:`_solve_owns_model` alone leaves the record open, and a later
    test on the same worker would then inherit it.
    """
    try:
        with _solve_owns_model(model) as owner:
            yield owner
    finally:
        _close_direct_record(model)
