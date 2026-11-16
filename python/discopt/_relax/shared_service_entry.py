"""Import-time backend snapshot and the station step in main's solve owner."""
import inspect
import math
import sys
import importlib.machinery
import time

# Snapshot availability without importing optional solver backends. The first
# real backend import belongs to the timed preparation, as in the baseline.
import importlib.util

def _present(name):
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        parts = name.split('.')
        spec = importlib.util.find_spec(parts[0])
        for i in range(1, len(parts)):
            if spec is None or spec.submodule_search_locations is None:
                return False
            spec = importlib.machinery.PathFinder.find_spec('.'.join(parts[:i+1]), spec.submodule_search_locations)
        return spec is not None
    except (ImportError, AttributeError, ValueError):
        return False

AVAILABLE = all(_present(name) for name in ('scipy.optimize', 'scipy.sparse', 'discopt._rust'))
_backends = None

def load_backends():
    global _backends
    if not AVAILABLE:
        raise ImportError('station backends unavailable at import')
    if _backends is None:
        from scipy.optimize import linprog
        from scipy.sparse import csc_matrix
        from discopt._rust import service_propose, service_price
        _backends = linprog, csc_matrix, service_propose, service_price
    return _backends


def step(model, fn, args, kwargs):
    """Prepare before ordinary solve frames; refusal preserves both arguments."""
    from discopt.modeling import core
    if len(core._SOLVE_OWNED_MODELS.get()) != 1:
        return args, kwargs
    bound = inspect.signature(fn).bind_partial(model, *args, **kwargs)
    if any(bound.arguments.get(k) for k in (
        'lazy_constraints', 'incumbent_callback', 'node_callback', 'cut_callback', 'stream', 'solver', 'debug')):
        return args, kwargs
    if bound.arguments.get('verify_incumbent', True) is False:
        return args, kwargs
    seconds = bound.arguments.get('time_limit', 3600.)
    try:
        seconds = float(seconds) if seconds is not None else 0.
    except (TypeError, ValueError, OverflowError):
        return args, kwargs
    if not math.isfinite(seconds) or seconds <= 0:
        return args, kwargs
    started = time.perf_counter()
    from discopt._relax.shared_service_models import prepare
    remaining = max(0., min(2., seconds)-(time.perf_counter()-started))
    row = prepare(model, remaining, started)
    if row is None:
        return args, kwargs
    model._constraints.append(row)
    bound.arguments['time_limit'] = max(0., seconds-(time.perf_counter()-started))
    return bound.args[1:], bound.kwargs
