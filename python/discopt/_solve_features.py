"""Solve lifecycles selected once, at the first import of discopt.

A startup-off feature stays unavailable for this process. A startup-on feature
can be disabled and re-enabled between calls. Set switches before importing
``discopt``; changing an unavailable feature requires a fresh process.
"""

import os
from types import MappingProxyType

SHARED_SERVICE = "DISCOPT_SHARED_SERVICE_PERSPECTIVE"
TRIM_LOSS = "DISCOPT_TRIM_LOSS_CELLS"
NUCLEAR = "DISCOPT_NUCLEAR_ROOT_BOUNDS"
CHORDAL = "DISCOPT_CHORDAL_SHOR"
FRUSTRATED = "DISCOPT_FRUSTRATED_CYCLES"
COMPOSITE = "DISCOPT_COMPOSITE_ENVELOPES"
FRACTIONAL = "DISCOPT_FRACTIONAL_HOMOGENIZATION"
OPTION = "DISCOPT_OPTION_ZONOTOPES"
LOWDIM = "DISCOPT_LOW_DIMENSION_ENGINE"
STATION = "DISCOPT_SHARED_SERVICE_MODELS"

# Features requiring the expanded core._solve_leaves_model_unchanged body.
# Both body selection and its per-call consumers use these cached decisions.
# Dissection layouts also uses the baseline body, with its own import snapshot.
OWNERSHIP_FEATURES = (SHARED_SERVICE, TRIM_LOSS, NUCLEAR, CHORDAL, FRUSTRATED, LOWDIM, STATION)


# Keep constant-named reads visible to the solver-math flag audit. Each reader
# owns both its startup and per-call parsing rule.
_READERS = {
    SHARED_SERVICE: lambda: os.environ.get(SHARED_SERVICE, "1") == "1",
    TRIM_LOSS: lambda: os.environ.get(TRIM_LOSS, "1") == "1",
    NUCLEAR: lambda: os.environ.get(NUCLEAR, "1") == "1",
    CHORDAL: lambda: os.environ.get(CHORDAL, "1").strip() == "1",
    FRUSTRATED: lambda: os.environ.get(FRUSTRATED, "1").strip().lower() in {
        "1", "true", "yes", "on",
    },
    COMPOSITE: lambda: os.environ.get(COMPOSITE, "1") == "1",
    LOWDIM: lambda: os.environ.get(LOWDIM, "1") == "1",
    STATION: lambda: os.environ.get(STATION, "1") == "1",
    OPTION: lambda: os.environ.get(OPTION, "1") == "1",
    FRACTIONAL: lambda: os.environ.get(FRACTIONAL, "1") == "1",
}


AVAILABLE = MappingProxyType({
    switch: _READERS[switch]()
    for switch in OWNERSHIP_FEATURES + (COMPOSITE, FRACTIONAL, OPTION)
})
OWNERSHIP_INSTALLED = any(AVAILABLE[switch] for switch in OWNERSHIP_FEATURES)


def enabled(switch):
    """Permit work only when its lifecycle was selected and its switch is on."""
    return AVAILABLE[switch] and _READERS[switch]()


NEIGHBORHOOD_TOURS = "DISCOPT_NEIGHBORHOOD_TOURS"
NEIGHBORHOOD_TOURS_AVAILABLE = os.environ.get(NEIGHBORHOOD_TOURS, "1") == "1"


def neighborhood_tours_enabled():
    """A startup-on feature can be disabled between calls, but not added later."""
    return NEIGHBORHOOD_TOURS_AVAILABLE and os.environ.get(NEIGHBORHOOD_TOURS, "1") == "1"


def default_route(arguments, solve):
    """Keep explicit algorithm and callback requests on their owning route.

    Read the solve signature rather than duplicate its option defaults. Newly
    added options therefore cannot silently be ignored by this shortcut. If
    ``solve`` has been replaced by a wrapper whose signature lacks an option,
    the defaults are unknown and the ordinary route keeps the solve.
    """
    import inspect

    parameters = inspect.signature(solve).parameters
    controls = {
        "model",
        "time_limit",
        "gap_tolerance",
        "abs_gap_tolerance",
        "threads",
        "deterministic",
        "max_nodes",
        "incumbent_time_extension",
    }
    for name, value in arguments.items():
        if name in controls:
            continue
        if name == "kwargs":
            if value:
                return False
            continue
        if name not in parameters:
            return False
        default = parameters[name].default
        if value is default:
            continue
        if type(default) in (bool, int, float, str) and type(value) is type(default):
            if value == default:
                continue
        return False
    return True
