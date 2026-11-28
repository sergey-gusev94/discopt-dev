"""A sole ownership feature must install and complete its whole lifecycle."""
import contextlib
import io
import sys
import time

# A test runner can supply an existing optional-package directory, appended
# after the test environment's dependencies. No package is installed or copied.
import os
optional = os.environ.get('SOLVE_FEATURE_TEST_OPTIONAL_PATH')
if optional:
    sys.path.append(optional)

_, feature, entry, _ = sys.argv[1:]
import discopt
import discopt.solver as solver
from discopt.modeling import core
from discopt._relax import _chordal_shor_hooks as chordal
from discopt.solvers import partition_patterns

for fn in (core.Model.solve, solver.solve_model):
    while fn.__code__.co_qualname != '_solve_leaves_model_unchanged.<locals>.wrapper':
        fn = fn.__wrapped__
    assert (fn.__code__.co_nlocals, fn.__code__.co_stacksize) == (13, 8), feature

options = dict(time_limit=30, threads=1, deterministic=True, max_nodes=100)
if feature == 'DISCOPT_LOW_DIMENSION_ENGINE':
    from test_low_dimension_engine import _radial_model
    model = _radial_model()
    options = dict(time_limit=30, threads=1)
elif feature == 'DISCOPT_SHARED_SERVICE_MODELS':
    from test_shared_service_models import service_model
    model = service_model(form=3)
    options = dict(time_limit=30, threads=1)
elif feature == 'DISCOPT_NUCLEAR_ROOT_BOUNDS':
    from test_nuclear_root_bounds import _reload_model
    from discopt._relax import nuclear_root_bounds as nuclear
    model, carrier = _reload_model()
    declared = float(carrier.ub)
    real_bound = nuclear.eigenvalue_bound
    clock = [100.]
    time.perf_counter = lambda: clock[0]
    matches, budgets = [], []
    def bound(*args, **kwargs):
        match = real_bound(*args, **kwargs)
        matches.append(match)
        clock[0] += 2.
        return match
    nuclear.eigenvalue_bound = bound
    def route(model, **kwargs):
        budgets.append(kwargs['time_limit'])
        return core.SolveResult(status='time_limit', bound=None, bound_valid=False,
                                gap_certified=False)
    solver._solve_pounce_route = route
    options = dict(time_limit=20, threads=1, solver='pounce')
    core._PREWORK.seconds = 0.
elif feature == 'DISCOPT_SHARED_SERVICE_PERSPECTIVE':
    from test_shared_service import model as make_model
    from discopt._relax import shared_service
    model, *_ = make_model()
    before = list(model._constraints)
    rows = []
    prepare = shared_service.prepare
    def observed(*args, **kwargs):
        prepared = prepare(*args, **kwargs)
        rows.append(len(prepared))
        return prepared
    shared_service.prepare = observed
elif feature == 'DISCOPT_TRIM_LOSS_CELLS':
    from test_trim_loss_cells import direct
    model = direct()
elif feature == 'DISCOPT_CHORDAL_SHOR':
    try:
        import clarabel
    except ModuleNotFoundError as exc:
        if exc.name != 'clarabel':
            raise
        raise SystemExit(77)
    from test_chordal_shor import network
    model, point = network()
    point.update(y=-2., g=-2.)
    options.update(max_nodes=1, initial_solution={v: point[v.name] for v in model._variables})
    completed = []
    complete = chordal.complete
    def observed(model, result):
        state = chordal._STATES.get().get(id(model))
        if state is not None and state.certificate is not None:
            result = complete(model, result)
            assert state.acted
            completed.append(state.certificate.bound)
            return result
        return complete(model, result)
    chordal.complete = observed
elif feature == 'DISCOPT_FRUSTRATED_CYCLES':
    from test_frustrated_cycles import triangle
    model = triangle()
    # Keep an incomplete ordinary result so publication of the feature's real
    # certificate, rather than an independently solved tree, is observable.
    def route(model, **kwargs):
        return core.SolveResult(status='time_limit', bound=-2., bound_valid=True,
                                bound_source='bnb_tree', gap_certified=False)
    solver._solve_pounce_route = route
    options['solver'] = 'pounce'
else:
    raise AssertionError(feature)

output = io.StringIO()
with contextlib.redirect_stdout(output):
    result = model.solve(**options) if entry == 'model' else solver.solve_model(model, **options)
if feature == 'DISCOPT_LOW_DIMENSION_ENGINE':
    assert result.status == 'optimal' and result.bound_valid
    assert result.algorithm_route == 'certified_low_dimension'
    assert abs(result.objective - result.bound) <= 1e-9
elif feature == 'DISCOPT_SHARED_SERVICE_MODELS':
    assert result.status == 'optimal' and result.bound_valid
    assert result.algorithm_route.startswith('shared-service-models')
elif feature == 'DISCOPT_NUCLEAR_ROOT_BOUNDS':
    assert matches and matches[0] is not None
    assert budgets == [18.], budgets
    assert result.bound_valid and result.bound >= -matches[0][1]
    assert core.last_solve_prework_seconds() == 2.
    assert float(carrier.ub) == declared
elif feature == 'DISCOPT_SHARED_SERVICE_PERSPECTIVE':
    assert any(rows), rows
    assert abs(result.objective - .4) < 1e-4
    assert model._constraints == before
elif feature == 'DISCOPT_TRIM_LOSS_CELLS':
    assert result.status == 'optimal' and result.node_count == 0
    assert result.bound_source == 'trim_loss_cells' and result.gap_certified
elif feature == 'DISCOPT_CHORDAL_SHOR':
    assert completed and result.bound_valid
    assert completed[0] <= result.bound <= -2.
    assert abs(result.objective + 2.) < 1e-6
elif feature == 'DISCOPT_FRUSTRATED_CYCLES':
    assert result.bound == model._frustrated_cycles.raw_floor
    assert model._frustrated_cycles.finalized
    assert not hasattr(model, '_frustrated_cycles_session')
    assert not hasattr(model, '_frustrated_cycles_entries')
assert solver._NUCLEAR_BOUND.get() is None
assert partition_patterns._ACTIVE_REQUEST.get() is None
assert chordal._STATES.get() == {}
print(output.getvalue(), end='')
print('single ownership lifecycle passed')
