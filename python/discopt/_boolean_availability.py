"""Optional Boolean routes available from the first package import only."""

import os


def _env_flag(name, *, default=False):
    return os.environ.get(name, "1" if default else "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


AVAILABLE = _env_flag("DISCOPT_BOOLEAN_EXACT", default=False)
LEVELS_AVAILABLE = AVAILABLE and _env_flag("DISCOPT_BOOLEAN_EXACT_LEVELS", default=False)


def enabled():
    return AVAILABLE and _env_flag("DISCOPT_BOOLEAN_EXACT", default=False)


def levels_enabled():
    return (
        enabled() and LEVELS_AVAILABLE and _env_flag("DISCOPT_BOOLEAN_EXACT_LEVELS", default=False)
    )
