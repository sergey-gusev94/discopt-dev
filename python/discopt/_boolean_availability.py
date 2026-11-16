"""Optional Boolean routes available from the first package import only."""

import os


def _on(name):
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes", "on"}


AVAILABLE = _on("DISCOPT_BOOLEAN_EXACT")
LEVELS_AVAILABLE = AVAILABLE and _on("DISCOPT_BOOLEAN_EXACT_LEVELS")


def enabled():
    return AVAILABLE and _on("DISCOPT_BOOLEAN_EXACT")


def levels_enabled():
    return enabled() and LEVELS_AVAILABLE and _on("DISCOPT_BOOLEAN_EXACT_LEVELS")
