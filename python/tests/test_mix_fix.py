"""Acceptance, native ownership and algebra regressions for mixing certificates."""
from fractions import Fraction as Q
import math

import discopt.modeling as dm
import pytest

from discopt.solvers.mix_fix import Budget, Certifier, Refusal, capture, upward
from discopt.validation.feasibility import verify_point


def certify(model, **budget_options):
    budget = Budget(**budget_options)
    problem = capture(model, budget)
    return problem, Certifier(problem, budget).certify()


def delivery_toy(*, mismatch=False, matching_first=False, source=0.3):
    m = dm.Model()
    f = m.continuous('f', lb=0, ub=1)
    stock = m.continuous('S', lb=0, ub=1)
    quality = m.continuous('x', lb=-1, ub=1)
    y, z = m.binary('y'), m.binary('z')
    m.subject_to(stock - f == 0)
    m.subject_to(quality * stock - source * f == 0)
    if mismatch:
        gates = [stock <= y, stock <= 20000 * z]
        if matching_first:
            gates.reverse()
        for row in gates:
            m.subject_to(row)
    else:
        m.subject_to(stock <= z)
    m.subject_to((quality if source >= 0 else -quality) + 0.8 * z <= 1)
    m.minimize(stock)
    return m


def test_specification_literal_must_be_chosen_literal():
    model = delivery_toy(mismatch=True)
    _, result = certify(model)
    assert not result.caps
    model = delivery_toy(mismatch=True, matching_first=True)
    _, result = certify(model)
    assert 1 in result.caps
    assert result.caps[1] >= Q('0.01')


def test_near_tolerance_accepted_positive_delivery_survives():
    model = delivery_toy()
    point = [1e-6, 1e-6, 0.2, 0, 1]
    assert verify_point(model, point).ok
    _, result = certify(model)
    assert 1 in result.caps
    assert result.caps[1] >= Q(point[1]) > 0
    assert result.caps[1] < 1


def test_negative_source_quality_uses_opposite_deficit_sign():
    _, result = certify(delivery_toy(source=-0.3))
    assert 0 < result.caps[1] < Q('0.01')


def test_zero_source_is_retained_without_false_rejection():
    _, result = certify(delivery_toy(source=0))
    assert not result.caps


def test_network_contradiction_and_external_inflow_accounting():
    model = delivery_toy()
    inventory = model.continuous('inventory', lb=0, ub=1)
    stock = model._variables[1]
    model.subject_to(inventory - stock == -0.1)
    _, result = certify(model)
    assert len(result.contradictions) == 1
    proof = result.contradictions[0]
    assert proof['lower'] > proof['upper'] > 0
    assert proof['margin'] == proof['lower'] - proof['upper']
    # EVERY inflow outside W must reduce the demand lower bound, even if it
    # has no quality or specification and is not recognized as a network edge.
    model._constraints.pop()
    outside = model.continuous('outside', lb=0, ub=1)
    model.subject_to(inventory - stock - outside == -0.1)
    _, result = certify(model)
    assert not result.contradictions


def test_distinct_events_do_not_intersect_quality_unconditionally():
    model = dm.Model()
    x = model.continuous('x', lb=0, ub=1)
    a, b, f, g = [model.continuous(name, lb=0, ub=1) for name in ('a', 'b', 'f', 'g')]
    z, y = model.binary('z'), model.binary('y')
    model.subject_to(a == f)
    model.subject_to(x * a == 0.2 * f)
    model.subject_to(b == g)
    model.subject_to(x * b == 0.8 * g)
    model.subject_to(a <= z)
    model.subject_to(b <= y)
    model.subject_to(x + 0.8 * z <= 1)
    model.subject_to(x + 0.8 * y <= 1)
    _, result = certify(model)
    assert 1 not in result.caps  # a's own event permits x=.2
    assert 2 in result.caps      # b's event requires x=.8


def test_original_declared_box_encloses_endpoint_acceptance():
    model = delivery_toy()
    stock = model._variables[1]
    stock.ub = 2
    problem, _ = certify(model)
    assert problem.upper[1] == 2
    assert problem.box_upper[1] >= Q('2.0000015')
    assert float(stock.ub) == 2  # capture is read-only


def test_reconstruction_pays_binary64_coefficient_error():
    model = delivery_toy()
    problem, _ = certify(model)
    row = problem.rows[1]
    assert row.terms[(0,)] == -Q('0.3')
    assert row.error > abs(Q(0.3) - Q('0.3'))


def test_work_exhaustion_returns_no_partial_certificate():
    with pytest.raises(Refusal, match='work limit'):
        certify(delivery_toy(), remaining=0)
    with pytest.raises(Refusal, match='work limit'):
        certify(delivery_toy(), deadline=0)


@pytest.mark.parametrize('value', [Q(1, 10**8), Q(1, 3), Q(13, 17), Q(2**53 + 1)])
def test_cap_conversion_never_rounds_down(value):
    assert Q(upward(value)) >= value
    assert math.isfinite(upward(value))


def test_unsupported_program_refuses_without_changing_model():
    model = delivery_toy()
    x = model._variables[2]
    model.subject_to(dm.exp(x) <= 2)
    original = list(model._constraints)
    with pytest.raises(Refusal, match='unsupported evaluator'):
        certify(model)
    assert all(a is b for a, b in zip(original, model._constraints))


def test_installation_refuses_round_to_zero_interval():
    from discopt.solvers.mix_fix import installable
    model = delivery_toy()
    variable = model._variables[1]
    assert not installable(variable, Q(1, 10**14))
    assert installable(variable, Q(1, 10**4))
    assert not variable.is_fixed


def test_caps_are_private_to_native_attempt_and_preserve_accepted_point(capsys):
    from types import SimpleNamespace
    import numpy as np
    from discopt.solvers.mix_fix import prepare_native, prepare
    model = delivery_toy()
    original_rows = list(model._constraints)
    original_upper = np.ones(5)
    calls = []

    def kernel(model, lb, ub, n_vars, source=None):
        calls.append(model)
        assert 0 < float(model._variables[1].ub) == ub[1] < 1
        assert verify_point(model, [1e-6, 1e-6, 0.2, 0, 1]).ok
        return SimpleNamespace(wall_time=0, python_time=0)

    def native(model, lb, ub, n_vars, source=None):
        model, ub = prepare_native(model, lb, ub, n_vars, source)
        return kernel(model, lb, ub, n_vars, source)

    def ordinary(model, time_limit=60, **kwargs):
        assert float(model._variables[1].ub) == 1
        return native(model, np.array([0, 0, -1, 0, 0]), original_upper, 5)

    result, remaining = prepare(model, {'time_limit': 60})
    result = result if result is not None else ordinary(model, time_limit=remaining)
    assert len(calls) == 1 and calls[0] is not model
    assert float(model._variables[1].ub) == 1
    assert original_upper[1] == 1
    assert all(a is b for a, b in zip(original_rows, model._constraints))
    assert remaining < 60
    assert 'applicable=1 acted=1 seconds=' in capsys.readouterr().err


@pytest.mark.parametrize('change', ['row', 'source', 'model', 'columns'])
def test_native_premise_or_map_change_refuses_caps(change, capsys):
    from types import SimpleNamespace
    import numpy as np
    from discopt.solvers.mix_fix import prepare_native, prepare
    model = delivery_toy()
    seen = []

    def kernel(model, lb, ub, n_vars, source=None):
        seen.append(float(model._variables[1].ub))
        assert ub[1] == 1
        return SimpleNamespace(wall_time=0, python_time=0)

    def native(model, lb, ub, n_vars, source=None):
        model, ub = prepare_native(model, lb, ub, n_vars, source)
        return kernel(model, lb, ub, n_vars, source)

    def ordinary(model, time_limit=60, **kwargs):
        source = None
        if change == 'row':
            model._constraints[0].body = model._constraints[0].body + 0
        elif change == 'model':
            model = model.clone()
        elif change == 'source':
            source = (model, 5)
        lower, upper = np.array([0, 0, -1, 0, 0]), np.ones(5)
        n_vars = 4 if change == 'columns' else 5
        return native(model, lower, upper, n_vars, source=source)

    result, remaining = prepare(model, {'time_limit': 60})
    assert result is None
    ordinary(model, time_limit=remaining)
    assert seen == [1]
    assert 'acted=0' in capsys.readouterr().err


def test_native_decline_leaves_python_fallback_uncapped():
    from types import SimpleNamespace
    import numpy as np
    from discopt.solvers.mix_fix import prepare_native, prepare
    model = delivery_toy()
    calls = []

    def kernel(model, lb, ub, n_vars, source=None):
        assert ub[1] < 1
        calls.append('native')
        return None

    def native(model, lb, ub, n_vars, source=None):
        model, ub = prepare_native(model, lb, ub, n_vars, source)
        return kernel(model, lb, ub, n_vars, source)

    def ordinary(model, time_limit=60, **kwargs):
        upper = np.ones(5)
        assert native(model, np.array([0, 0, -1, 0, 0]), upper, 5) is None
        assert upper[1] == 1 and float(model._variables[1].ub) == 1
        calls.append('python')
        return SimpleNamespace(wall_time=0, python_time=0)

    result, remaining = prepare(model, {'time_limit': 60})
    assert result is None
    ordinary(model, time_limit=remaining)
    assert calls == ['native', 'python']


def test_preparation_returns_certified_infeasible_without_search(capsys):
    from discopt.solvers.mix_fix import prepare
    model = delivery_toy()
    inventory = model.continuous('inventory', lb=0, ub=1)
    model.subject_to(inventory - model._variables[1] == -0.1)

    def ordinary(model, time_limit=60, **kwargs):
        pytest.fail('a certified contradiction must precede search')

    result, remaining = prepare(model, {'time_limit': 60})
    result = result if result is not None else ordinary(model, time_limit=remaining)
    assert result.status == 'infeasible'
    assert result.gap_certified
    assert result.objective is None and result.bound is None
    assert 'mixfix' in result.algorithm_route
    assert 'acted=1' in capsys.readouterr().err


def test_refusal_returns_remaining_time_before_ordinary_call():
    from discopt.solvers.mix_fix import prepare
    model = delivery_toy()
    calls = []

    def ordinary(model, time_limit=60, solver=None, **kwargs):
        calls.append((model, time_limit, solver, kwargs))
        return object()

    result, remaining = prepare(model, {'time_limit': 12, 'solver': 'scip'})
    assert result is None and 0 < remaining <= 12
    ordinary(model, time_limit=remaining, solver='scip')
    assert calls == [(model, remaining, 'scip', {})]


def test_large_affine_objective_uses_a_degree_screen():
    model = delivery_toy()
    model.minimize(sum([model._variables[1]] * 3000))
    _, result = certify(model)
    assert 1 in result.caps


def test_packed_gate_witness_preserves_multiple_gate_counterexample():
    model = dm.Model()
    x, stock, old, outflow, inflow = [
        model.continuous(name, lb=0, ub=1)
        for name in ('x', 'stock', 'old', 'outflow', 'inflow')
    ]
    za, ya, zb, yb, delivery = [model.binary(name) for name in ('za', 'ya', 'zb', 'yb', 'delivery')]
    model.subject_to(stock - old + outflow - inflow == 0)
    model.subject_to(x * stock - 0.9 * old + 0.9 * outflow - 0.3 * inflow == 0)
    model.subject_to(outflow <= 20000 * za)
    model.subject_to(inflow <= 20000 * ya)
    model.subject_to(outflow <= zb)
    model.subject_to(inflow <= yb)
    model.subject_to(za + ya <= 1)
    model.subject_to(stock <= delivery)
    model.subject_to(x + 0.8 * delivery <= 1)
    model.minimize(stock)
    import numpy as np
    from discopt.solver import (
        _make_evaluator, _infer_constraint_bounds, _check_constraint_feasibility,
        _is_integer_feasible_solution,
    )
    point = np.array([0.2, 0.06, 0, 0.01, 0.07, 0.999995, 0.000005, 1, 1, 1])
    evaluator = _make_evaluator(model)
    cl, cu = _infer_constraint_bounds(model, evaluator)
    assert _check_constraint_feasibility(evaluator, point, cl, cu)
    assert _is_integer_feasible_solution(point, [5], [5])
    _, result = certify(model)
    assert result.records == 1
    assert result.caps.get(1, Q(1)) >= Q('0.06')


@pytest.mark.parametrize('name,records,deliveries,margin', [
    ('gabriel05', 32, 28, 0.25), ('gabriel07', 80, 76, 6.9),
])
def test_imported_network_certificates(name, records, deliveries, margin):
    import os
    from pathlib import Path
    from discopt.modeling import from_nl
    directory = os.environ.get('MINLPLIB_NL_DIR')
    if directory is None:
        pytest.skip('set MINLPLIB_NL_DIR to replay the public MINLPLib certificates')
    path = Path(directory) / (name + '.nl')
    model = from_nl(str(path))
    _, result = certify(model)
    assert len(result.contradictions) == 1
    proof = result.contradictions[0]
    assert proof['records'] == records
    assert len(proof['deliveries']) == deliveries
    assert float(proof['margin']) > margin


@pytest.mark.parametrize('option', ['nlp_bb', 'presolve_reverse_ad', 'presolve_polynomial'])
def test_uncovered_solve_modes_refuse_before_action(option):
    from discopt.solvers.mix_fix import prepare
    model = delivery_toy()
    calls = []

    def ordinary(model, time_limit=60, nlp_bb=None, presolve_reverse_ad=False,
                 presolve_polynomial=False, **kwargs):
        calls.append(model)
        return object()

    result, remaining = prepare(model, {'time_limit': 60, option: True})
    assert result is None
    ordinary(model, time_limit=remaining, **{option: True})
    assert calls == [model]
    assert float(model._variables[1].ub) == 1


@pytest.mark.parametrize('bound', [-1e19, -1e12, -2.0, 0.0, 2.0, 1e12, 1e19])
def test_native_endpoint_rounding_is_contained_at_large_magnitudes(bound):
    from discopt.solvers.mix_fix import native_endpoints
    from discopt.validation.feasibility import check_variable_bounds
    import numpy as np
    model = delivery_toy()
    variable = model._variables[1]
    variable.lb, variable.ub = min(0, bound), max(0, bound)
    variable.ub = max(float(variable.ub), 1)
    problem = capture(model, Budget())
    low, high = native_endpoints(variable)
    for endpoint in (low, high):
        point = np.array([0, float(endpoint), 0, 0, 0])
        assert check_variable_bounds(model, point).ok
        assert problem.box_lower[1] <= endpoint <= problem.box_upper[1]


def test_loosened_acceptance_tolerance_refuses(monkeypatch):
    from discopt.validation import feasibility
    monkeypatch.setattr(feasibility, 'ABS_TOL', 1e-3)
    with pytest.raises(Refusal, match='acceptance tolerance'):
        capture(delivery_toy(), Budget())


def test_native_driver_installs_checked_pricing_before_incumbent_adoption(monkeypatch):
    import time
    import numpy as np
    import discopt._rust as rust
    import discopt.solver as solver
    from discopt.solvers.mix_fix import prepare_native, prepare
    model = delivery_toy()
    calls = []
    driver = rust.solve_spatial_tree_py

    def trace(**kwargs):
        if 'incumbent_value' in kwargs:
            assert callable(kwargs['incumbent_value'])
            calls.append('checked driver')
        return driver(**kwargs)

    monkeypatch.setattr(rust, 'solve_spatial_tree_py', trace)
    def native(model, lb, ub, n_vars, *args):
        model, ub = prepare_native(model, lb, ub, n_vars)
        return solver._try_native_spatial_kernel(model, lb, ub, n_vars, *args)

    def ordinary(model, time_limit=10, **kwargs):
        return native(model, np.array([0, 0, -1, 0, 0]), np.ones(5), 5,
                      1e-4, 10, time_limit, time.perf_counter(), 0, 0)

    result, remaining = prepare(model, {'time_limit': 60})
    result = result if result is not None else ordinary(model, time_limit=remaining)
    assert result is not None and result.status == 'optimal'
    assert calls, 'the native incumbent-pricing driver must execute'
    assert float(model._variables[1].ub) == 1


def test_nested_solve_cannot_capture_a_presolved_box():
    from discopt.modeling.core import _SOLVE_DEPTH
    from discopt.solvers.mix_fix import prepare
    model = delivery_toy()
    token = _SOLVE_DEPTH.set(2)
    try:
        result, remaining = prepare(model, {'time_limit': 60})
    finally:
        _SOLVE_DEPTH.reset(token)
    assert result is None and remaining <= 60
    assert '_mixfix_pending_native' not in model.__dict__


def test_copied_worker_context_cannot_recapture_a_presolved_box(monkeypatch):
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    import discopt.solvers.mix_fix as mixfix
    from discopt.modeling.core import _solve_owns_model
    model = delivery_toy()
    captures = []
    original_capture = mixfix.capture

    def trace(model, budget):
        captures.append(float(model._variables[1].ub))
        return original_capture(model, budget)

    monkeypatch.setattr(mixfix, 'capture', trace)
    with _solve_owns_model(model):
        assert mixfix.prepare(model, {'time_limit': 60})[0] is None
        pending = model._mixfix_pending_native
        model._variables[1].ub = 0.5
        context = contextvars.copy_context()
        with ThreadPoolExecutor(max_workers=1) as worker:
            result, remaining = worker.submit(context.run, mixfix.prepare,
                                               model, {'time_limit': 60}).result()
        assert result is None and remaining <= 60
        assert captures == [1.0]
        assert model._mixfix_pending_native is pending
    # A new caller entry has a new ownership token and may certify again.
    with _solve_owns_model(model):
        mixfix.prepare(model, {'time_limit': 60})
    assert captures == [1.0, 1.0]


def test_different_nested_owned_model_refuses_capture():
    from discopt.modeling.core import _solve_owns_model
    from discopt.solvers.mix_fix import prepare
    parent, child = delivery_toy(), delivery_toy()
    with _solve_owns_model(parent), _solve_owns_model(child):
        assert prepare(child, {'time_limit': 60})[0] is None
        assert '_mixfix_pending_native' not in child.__dict__


def test_model_document_drops_runtime_mixfix_authority():
    from discopt.modeling.core import _solve_owns_model
    from discopt.serialize import dumps, loads
    from discopt.solvers.mix_fix import prepare
    model = delivery_toy()
    with _solve_owns_model(model):
        assert prepare(model, {'time_limit': 60})[0] is None
        assert model._mixfix_pending_native is not None
        document = dumps(model)
    restored = loads(document)
    assert '_mixfix_seen_entry' not in restored.__dict__
    assert '_mixfix_pending_native' not in restored.__dict__
    assert prepare(restored, {'time_limit': 60})[0] is None
    assert restored._mixfix_pending_native is not None
