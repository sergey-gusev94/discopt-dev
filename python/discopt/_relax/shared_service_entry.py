"""Import-time activation and baseline-sized ownership frame for station bounds."""
import functools
import inspect
import math
import sys
import time

try:
    from scipy.optimize import linprog as _linprog
    from scipy.sparse import csc_matrix as _csc_matrix
    from discopt._rust import service_propose as _propose, service_price as _price
    AVAILABLE = True
except ImportError:
    _linprog = _csc_matrix = _propose = _price = None
    AVAILABLE = False

class _Call:
    def __init__(self, dispatch, model, args, kwargs):
        from discopt.modeling import core
        self.dispatch, self.model = dispatch, model
        self.args, self.kwargs = (model, *args), kwargs
        self.context = core._solve_owns_model(model)
        self.owner = self.context.__enter__()
        try:
            if self.owner and len(core._SOLVE_OWNED_MODELS.get()) == 1:
                bound = dispatch.signature.bind_partial(model, *args, **kwargs)
                # User callbacks and alternate backends can change the model or
                # bypass the constraint floor, so these routes refuse unchanged.
                admissible = not any(bound.arguments.get(k) for k in (
                    'lazy_constraints', 'incumbent_callback', 'node_callback', 'cut_callback', 'stream', 'solver', 'debug'))
                admissible = admissible and bound.arguments.get('verify_incumbent', True) is not False
                seconds = bound.arguments.get('time_limit', 3600.)
                try:
                    admitted_time = float(seconds) if seconds is not None else 0.
                    admissible = admissible and math.isfinite(admitted_time) and admitted_time > 0
                except (TypeError, ValueError, OverflowError):
                    admissible = False
                if admissible:
                    start = time.perf_counter()
                    from discopt._relax.shared_service_models import prepare
                    row = prepare(model, min(5., float(seconds)))
                    if row is not None:
                        bound.arguments['time_limit'] = max(0., float(seconds)-(time.perf_counter()-start))
                        model._constraints.append(row)
                        self.args, self.kwargs = bound.args, bound.kwargs
        except BaseException:
            self.context.__exit__(*sys.exc_info())
            raise

    def finish(self, result):
        from discopt.modeling import core
        context, self.context = self.context, None
        context.__exit__(None, None, None)
        if self.owner and getattr(result, '_problem_fingerprint', None) is not None:
            from discopt._evaluator_cache import solution_state_fingerprint
            result._problem_fingerprint = solution_state_fingerprint(self.model)
        if self.owner:
            core._attach_block_duals(self.model, result)
        return result

    def exit(self):
        if self.context is not None:
            context, self.context = self.context, None
            context.__exit__(*sys.exc_info())


class _Dispatch:
    def __init__(self, fn):
        self.inner, self.signature = fn, inspect.signature(fn)

    def enter(self, model, args, kwargs):
        return _Call(self, model, args, kwargs)


def enabled_solve(fn, baseline):
    """Replace the existing ownership frame; never add a solve frame."""
    dispatch = _Dispatch(fn)

    @functools.wraps(fn)
    def wrapper(model, *args, **kwargs):
        owner = dispatch.enter(model, args, kwargs)
        result = None
        solution_state_fingerprint = None  # pin baseline's six fast locals
        try:
            result = dispatch.inner(*owner.args, **owner.kwargs)
            return owner.finish(result)
        finally:
            owner.exit()

    assert wrapper.__code__.co_nlocals == baseline.__code__.co_nlocals
    assert len(wrapper.__code__.co_freevars) == len(baseline.__code__.co_freevars)
    # CPython allocates the frame from co_stacksize as well as its locals. No
    # recursive solver work runs inside the setup/teardown helpers above.
    assert wrapper.__code__.co_stacksize <= baseline.__code__.co_stacksize
    wrapper.__code__ = wrapper.__code__.replace(co_stacksize=baseline.__code__.co_stacksize)
    return wrapper
