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
    mag = [max(abs(lo), abs(hi)) for lo, hi in zip(problem.box_lower, problem.box_upper)]
    gradient = 2 * mag[1] * mag[2] + Q(0.3) * mag[0]
    base = Q(1, 10000) + Q(2, 10**6) * max(Q(1), gradient)
    assert row.error - base == abs(Q(0.3) - Q('0.3')) * mag[0] > 0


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


def test_caps_are_private_to_native_attempt_and_preserve_accepted_point(capsys, monkeypatch):
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS', '1')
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
def test_native_premise_or_map_change_refuses_caps(change, capsys, monkeypatch):
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS', '1')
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


def test_preparation_returns_certified_infeasible_without_search(capsys, monkeypatch):
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS', '1')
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


def test_refusal_preserves_unrelated_route_budget(monkeypatch):
    import discopt.solvers.mix_fix as mf
    from discopt.solvers.mix_fix import prepare
    ticks = iter([100.0, 100.25, 100.5])
    monkeypatch.setattr(mf.time, 'monotonic', lambda: next(ticks))
    model = delivery_toy()
    calls = []

    def ordinary(model, time_limit=60, solver=None, **kwargs):
        calls.append((model, time_limit, solver, kwargs))
        return object()

    result, remaining = prepare(model, {'time_limit': 12, 'solver': 'scip'})
    assert result is None and remaining == 12
    ordinary(model, time_limit=remaining, solver='scip')
    assert calls == [(model, remaining, 'scip', {})]


@pytest.mark.parametrize('stage', ['screen', 'structural_screen', 'source_map_screen'])
def test_screen_refusal_preserves_budget_without_capture(monkeypatch, stage):
    import discopt.solvers.mix_fix as mf
    clock = [100.0]
    monkeypatch.setattr(mf.time, 'monotonic', lambda: clock[0])

    def refuse(model, budget):
        clock[0] += 0.25
        raise Refusal('unrelated model')

    def unexpected(*args):
        pytest.fail('a refused screen reached coefficient capture')

    monkeypatch.setattr(mf, stage, refuse)
    monkeypatch.setattr(mf, 'capture', unexpected)
    model = delivery_toy()
    before = [(v.lb, v.ub) for v in model._variables]
    assert mf.prepare(model, {'time_limit': 60}) == (None, 60)
    assert not hasattr(model, '_mixfix_pending_native')
    assert [(v.lb, v.ub) for v in model._variables] == before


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
    from _solve_entry import owned
    model = delivery_toy()
    captures = []
    original_capture = mixfix.capture

    def trace(model, budget):
        captures.append(float(model._variables[1].ub))
        return original_capture(model, budget)

    monkeypatch.setattr(mixfix, 'capture', trace)
    with owned(model):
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
    with owned(model):
        mixfix.prepare(model, {'time_limit': 60})
    assert captures == [1.0, 1.0]


def test_different_nested_owned_model_refuses_capture():
    from _solve_entry import owned
    from discopt.solvers.mix_fix import prepare
    parent, child = delivery_toy(), delivery_toy()
    from discopt.modeling.core import _solve_owns_model

    with owned(parent), _solve_owns_model(child):
        assert prepare(child, {'time_limit': 60})[0] is None
        assert '_mixfix_pending_native' not in child.__dict__


def test_model_document_drops_runtime_mixfix_authority():
    from _solve_entry import owned
    from discopt.serialize import dumps, loads
    from discopt.solvers.mix_fix import prepare
    model = delivery_toy()
    with owned(model):
        assert prepare(model, {'time_limit': 60})[0] is None
        assert model._mixfix_pending_native is not None
        document = dumps(model)
    restored = loads(document)
    assert '_mixfix_seen_entry' not in restored.__dict__
    assert '_mixfix_pending_native' not in restored.__dict__
    assert prepare(restored, {'time_limit': 60})[0] is None
    assert restored._mixfix_pending_native is not None

# Closed-form certificate contracts. These do not infer expectations from the
# implementation: each fixture isolates one term of the proved inequality.
def algebra_fixture():
    from discopt.solvers.mix_fix import Problem, Row, Record, Group, Gate
    p = Problem([Row({}, Q(0), Q(0), Q(1, 1000)),
                 Row({}, Q(0), Q(0), Q(2, 1000)),
                 Row({}, None, Q(0), Q(3, 1000))],
                [Q(0)] * 5, [Q(10)] * 5, [Q(-1, 100)] * 5,
                [Q(100)] * 5, {4}, Q(1, 1000))
    c = Certifier(p, Budget())
    r = Record(0, {1: Q(1)}, [], 0, 1, Q(2), Q(1, 100))
    c.records = [r]; c.by_quality[0] = [0]
    c.gates[1] = Gate(4, Q(7), 2, Q(3))
    return c, r, Group


def test_closed_form_off_deficit_and_excess_allowances():
    c, r, Group = algebra_fixture()
    assert c.off(1) == Q(8, 1000)
    # radius=.51, mass=.001, |h*scale|*volume=.002, beta=.0051
    assert c.deficit(0, Q(1, 2), 1) == Q(81, 10000)
    c.deficits.clear()
    r.groups = [Group(None, Q(3, 4), gamma=Q(1, 5))]
    assert c.deficit(0, Q(1, 2), 1) == Q(581, 10000)


def test_closed_form_upstream_eta_and_witness_slack():
    from discopt.solvers.mix_fix import Record
    c, r, Group = algebra_fixture()
    parent = Record(2, {3: Q(1)}, [], 0, 1, Q(1), Q(0), {3: (Q(2), Q(3, 100))})
    c.records.append(parent); c.by_quality[2] = [1]
    r.groups = [Group(2, Q(1), {3: Q(1), 2: Q(-1)}, gamma=Q(0))]
    # Parent deficit=.002, composition=2*.002+.51*(.03+.01).
    assert c.deficit(0, Q(1, 2), 1) == Q(325, 10000)


def test_cycle_uses_box_without_spending_dependency_budget():
    c, r, Group = algebra_fixture()
    r.groups = [Group(0, Q(1), {1: Q(1)})]
    r.witnesses[1] = Q(1), Q(0)
    c.budget = Budget(remaining=40)
    value = c.deficit(0, Q(1, 2), 1)
    assert value >= 0


@pytest.mark.parametrize('change', ['boundary', 'factor', 'partition'])
def test_network_refuses_invalid_boundary_factor_and_partition(change):
    from discopt.solvers.mix_fix import Certificate, Row
    c, r, Group = algebra_fixture()
    # A one-record closed network with one unit of specified external delivery.
    r.groups = [Group(0, Q(1), {1: Q(1), 3: Q(-1)}, gamma=Q(1, 100))]
    c.gates[3] = c.gates[1]
    c.p.rows.append(Row({(2,): Q(1), (3,): Q(-1)}, Q(-10), Q(-10), Q(1, 100)))
    targets = [(0, 3, Q(1, 2), 1, Q(1, 5))]
    result = Certificate()
    c.networks(targets, result)
    assert result.contradictions
    if change == 'boundary':
        r.groups.append(Group(None, Q(499, 1000)))
    elif change == 'factor':
        r.groups[0].factor = Q(2)
    else:
        r.groups[0].members[1] = Q(2)
    result = Certificate(); c.networks(targets, result)
    assert not result.contradictions


def test_network_exact_error_offsum_and_inventory_allowance():
    from discopt.solvers.mix_fix import Certificate, Row
    c, r, Group = algebra_fixture()
    r.groups = [Group(0, Q(1), {1: Q(1), 3: Q(-1)}, gamma=Q(1, 100))]
    c.gates[3] = c.gates[1]
    c.p.rows.append(Row({(2,): Q(1), (3,): Q(-1)}, Q(-10), Q(-10), Q(1, 100)))
    result = Certificate(); c.networks([(0, 3, Q(1, 2), 1, Q(1, 5))], result)
    proof = result.contradictions[0]
    # error = .001 + .002 + .51*.01 + 100.01*.01 + .51*.01
    assert proof['error'] == Q(10133, 10000)
    assert proof['upper'] == Q(10133, 3000) + Q(8, 1000)
    assert proof['lower'] == Q(998, 100)
    assert c.inventory_lower({1, 3}, {}) is None


@pytest.mark.parametrize('fixed_receipt', [True, False])
def test_fixed_receipt_and_missing_packing_accepted_counterexamples(fixed_receipt):
    m = dm.Model()
    v = m.continuous('V', lb=0, ub=1); o = m.continuous('O', lb=0, ub=1)
    w = None if fixed_receipt else m.continuous('I', lb=0, ub=1)
    s = m.continuous('S', lb=0, ub=1); x = m.continuous('x', lb=0, ub=1)
    z, u = m.binary('z'), m.binary('u')
    if w is None:
        m.subject_to(s-v+o == 1); m.subject_to(x*s-.9*v+.9*o == .5)
        point = [.5, 1, .5, .1, 1, 1]
    else:
        y = m.binary('y'); m.subject_to(w <= y)
        m.subject_to(s-v+o-w == 0); m.subject_to(x*s-.9*v+.9*o-.5*w == 0)
        point = [.5, 1, 1, .5, .1, 1, 1, 1]
    m.subject_to(s <= z); m.subject_to(o <= u); m.subject_to(x+.8*z <= 1); m.minimize(s)
    assert verify_point(m, point).ok
    p, proof = certify(m)
    assert not proof.contradictions
    assert all(cap >= Q(point[j]) for j, cap in proof.caps.items())
    assert not proof.caps


@pytest.mark.parametrize('fault', ['prepare', 'native'])
def test_unexpected_preparation_exception_refuses_atomically(monkeypatch, fault):
    import numpy as np
    import discopt.solvers.mix_fix as mf
    m = delivery_toy(); bounds = [(v.lb, v.ub) for v in m._variables]
    if fault == 'prepare':
        monkeypatch.setattr(mf, 'capture', lambda *a: (_ for _ in ()).throw(RuntimeError('unexpected')))
        assert mf.prepare(m, {'time_limit': 10})[0] is None
        assert not hasattr(m, '_mixfix_pending_native')
    else:
        mf.prepare(m, {'time_limit': 10})
        assert hasattr(m, '_mixfix_pending_native')
        monkeypatch.setattr(m, 'clone', lambda: (_ for _ in ()).throw(RuntimeError('unexpected')))
        ub = np.array([v.ub for v in m._variables]); lb = np.array([v.lb for v in m._variables])
        original, same_ub = mf.prepare_native(m, lb, ub, len(ub))
        assert original is m and same_ub is ub
    assert [(v.lb, v.ub) for v in m._variables] == bounds


def test_declared_entry_box_mismatch_refuses():
    from _solve_entry import owned
    from discopt.solvers.mix_fix import prepare
    m = delivery_toy()
    with owned(m):
        m._variables[1].ub = .5
        assert prepare(m, {'time_limit': 10})[0] is None
        assert not hasattr(m, '_mixfix_pending_native')


def test_integer_installation_and_widened_native_owner_refuse():
    from discopt.solvers.mix_fix import NativeCaps, installable
    m = delivery_toy(); p, proof = certify(m)
    assert not installable(m._variables[-1], Q(1, 2))
    state = NativeCaps(m, p, proof.caps, Budget())
    m._variables[1].ub = 2
    assert not state.owns(m)


@pytest.mark.parametrize('case', ['cap', 'infeasible', 'chain', 'off'])
def test_public_solve_wiring_in_fresh_process(case):
    import os, subprocess, sys, textwrap
    script = '''
import discopt.modeling as dm
import discopt.solver as solver
from discopt.validation.feasibility import verify_point
from test_mix_fix import delivery_toy
case = CASE
if case == 'chain':
    n=600; m=dm.Model()
    s=[m.continuous(f's{i}',lb=0,ub=1) for i in range(n+1)]
    x=[m.continuous(f'x{i}',lb=.3,ub=1) for i in range(n)]
    z=m.binary('z')
    for i in range(n):
        m.subject_to(s[i+1]-s[i]==0)
        m.subject_to(x[i]*s[i+1]-(.3 if i==0 else x[i-1])*s[i]==0)
    m.subject_to(s[-1]<=z);m.subject_to(x[-1]+.8*z<=1);m.minimize(s[-1])
    assert verify_point(m,[0.]*(n+1)+[.3]*n+[0.]).ok
else:
    m=delivery_toy()
    if case=='infeasible':
        v=m.continuous('inventory',lb=0,ub=1);m.subject_to(v-m._variables[1]==-.1)
if case=='off':
    assert solver._mixfix_prepare is None and solver._mixfix_prepare_native is None
bounds=[(v.lb,v.ub) for v in m._variables]
r=m.solve(time_limit=8,threads=1,max_nodes=1)
assert r.status in ('optimal','infeasible','time_limit','node_limit','suboptimal'),r.status
if case=='infeasible':assert r.status=='infeasible'
else:assert r.status!='infeasible'
assert [(v.lb,v.ub) for v in m._variables]==bounds
print('PUBLIC_ENTRY_OK')
'''.replace('CASE', repr(case))
    env = dict(os.environ, DISCOPT_MIX_FIX='0' if case == 'off' else '1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', DISCOPT_FEATURE_MARKERS='1')
    env['PYTHONPATH'] = os.pathsep.join([os.path.dirname(__file__), env.get('PYTHONPATH', '')])
    run = subprocess.run([sys.executable, '-c', textwrap.dedent(script)], env=env,
                         text=True, capture_output=True, timeout=45)
    assert run.returncode == 0, run.stdout + run.stderr
    assert 'PUBLIC_ENTRY_OK' in run.stdout
    if case in ('cap', 'infeasible'):
        assert 'acted=1' in run.stderr
    if case == 'off':assert '[feature] name=mixfix ' not in run.stderr

@pytest.mark.parametrize('guard', ['unmatched_constant', 'source_in_volume', 'negative_bound', 'multiple_negative'])
def test_record_source_and_constant_refusals(guard):
    from discopt.solvers.mix_fix import Problem, Row
    # stock S=0, quality x=1, V=2, O=3, F=4, P=5, source y=6.
    lower=[Q(0)]*7;upper=[Q(1)]*7
    volume={(0,):Q(1),(2,):Q(-1)}
    mass={(0,1):Q(1),(2,):Q(-3,10)};mside=Q(0)
    if guard=='unmatched_constant':mside=Q(1)
    if guard=='source_in_volume':
        volume[(6,)]=Q(1);mass={(0,1):Q(1),(2,6):Q(-1)}
        upper[2]=upper[6]=Q(0)
    if guard=='negative_bound':lower[2]=Q(-1)
    if guard=='multiple_negative':
        volume.update({(3,):Q(1),(4,):Q(-1),(5,):Q(1)})
        mass={(0,1):Q(1),(2,):Q(-9,10),(3,):Q(9,10),(4,):Q(-1,2),(5,):Q(1,2)}
        upper[2]=upper[3]=upper[4]=upper[5]=Q(0)
    p=Problem([Row(volume,Q(0),Q(0),Q(1,1000)),Row(mass,mside,mside,Q(1,1000))],lower,upper,lower[:],upper[:],set(),Q(0))
    c=Certifier(p,Budget());c.index()
    assert c._record(1,1,{0:Q(1)},0) is None


def test_gamma_max_both_branches_and_negative_witness_slack():
    from discopt.solvers.mix_fix import Problem, Row, Record, Group, Gate
    p=Problem([], [Q(0)]*8,[Q(1)]*8,[-Q(1,100)]*8,[Q(101,100)]*8,{5,6,7},Q(1,1000))
    def row(terms, side=0, error=Q(1,1000), equality=True):
        return Row({k:Q(v) for k,v in terms.items()},Q(side) if equality else None,Q(side),error)
    p.rows=[row({(3,):1,(0,):-1,(1,):1,(2,):-1},error=Q(2,1000)),
            row({(3,4):1,(0,):-Q(9,10),(1,):Q(9,10),(2,):-Q(1,2)}),
            row({(1,):1,(7,):-1},error=Q(3,1000),equality=False),
            row({(2,):1,(5,):-1},error=Q(3,100),equality=False),
            row({(5,):1,(7,):1},side=1,equality=False)]
    c=Certifier(p,Budget());c.index()
    rec=c._record(1,4,{3:Q(1)},0);assert rec is not None
    special=next(g for g in rec.groups if 1 in g.members)
    assert special.gamma==Q(43,1000)
    p.rows[2].error=Q(1,10)
    special=next(g for g in c._record(1,4,{3:Q(1)},0).groups if 1 in g.members)
    assert special.gamma==Q(111,1000)
    p.rows=[]
    r=Record(0,{1:Q(1)},[Group(0,Q(1),{1:Q(1),2:Q(-1),3:Q(-1)},gamma=Q(1,10))],0,0,Q(1),witnesses={1:(Q(1),Q(0))})
    c.records=[r];c.recognize()
    assert r.witnesses[2][1]==Q(11,100)


def test_evaluator_cancellation_requires_rounding_refusal():
    m=delivery_toy();x=m._variables[2]
    m.subject_to(1e15+x-1e15==0)
    with pytest.raises(Refusal,match='arithmetic'):
        capture(m,Budget())


def test_native_threshold_admission_is_checked_after_clone():
    import numpy as np
    from discopt.solvers.mix_fix import NativeCaps, prepare_native
    m=delivery_toy();p,proof=certify(m)
    # A pending state alone is insufficient authority if its claimed enclosure
    # does not contain the actual native bound-check thresholds.
    p.box_lower[0]=Q(0)
    m._mixfix_pending_native=NativeCaps(m,p,proof.caps,Budget())
    lb=np.array([v.lb for v in m._variables]);ub=np.array([v.ub for v in m._variables])
    returned,upper=prepare_native(m,lb,ub,len(lb))
    assert returned is m and upper is ub


def test_cap_pays_spec_binary_distance_row_error_and_witness_eta():
    c,r,Group=algebra_fixture()
    r.groups=[Group(None,Q(3,10),constant=Q(1))]
    r.witnesses={1:(Q(1),Q(1,10))}
    c.specifications[4]=[(0,Q(1),Q(4,5),Q(1),2)]
    proof=c.certify()
    # D=.001+.3*2*.002+(.3+.01)*.01=.0053;
    # g=.3-(.2+.8*.001+.003)=.0962; eta=.1.
    assert proof.caps[1]==Q(53,962)+Q(1,10)


@pytest.mark.parametrize('array', [False, True])
def test_necessary_screen_precedes_factorable_walk(monkeypatch, array):
    import discopt._relax.factorable_reform as fr
    from discopt.solvers.mix_fix import prepare
    m=dm.Model()
    x=m.continuous('x',shape=(4,) if array else (),lb=0,ub=1)
    if array:m.binary('z')
    def unexpected(*args,**kwargs):
        pytest.fail('an ineligible model reached the factorable walk')
    monkeypatch.setattr(fr,'has_factorable_work',unexpected)
    assert prepare(m,{'time_limit':.1})[0] is None
    assert not hasattr(m,'_mixfix_pending_native')


def test_runtime_cap_authority_is_discarded_by_pickle():
    import pickle
    from discopt.solvers.mix_fix import NativeCaps
    m=delivery_toy();p,proof=certify(m)
    state=NativeCaps(m,p,proof.caps,Budget())
    assert pickle.loads(pickle.dumps(state)) is None
    assert state.owns(m)


def test_activity_marker_obeys_explicit_global_toggle(monkeypatch, capsys):
    from discopt.solvers.mix_fix import marker
    monkeypatch.delenv('DISCOPT_FEATURE_MARKERS', raising=False)
    marker(True,True,.25)
    assert capsys.readouterr().err==''
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS','0')
    marker(True,True,.25)
    assert capsys.readouterr().err==''
    monkeypatch.setenv('DISCOPT_FEATURE_MARKERS','1')
    marker(True,True,.25)
    assert capsys.readouterr().err=='[feature] name=mixfix applicable=1 acted=1 seconds=0.250000000\n'


def test_diagnostic_exception_refuses_before_publishing_infeasibility(monkeypatch):
    import discopt.solvers.mix_fix as mf
    m=delivery_toy();v=m.continuous('inventory',lb=0,ub=1)
    m.subject_to(v-m._variables[1]==-.1)
    original=[(v.lb,v.ub) for v in m._variables]
    def unexpected(*a,**k):raise RuntimeError('diagnostic failure')
    monkeypatch.setattr(mf,'upward',unexpected)
    assert mf.prepare(m,{'time_limit':10})[0] is None
    assert not hasattr(m,'_mixfix_pending_native')
    assert [(v.lb,v.ub) for v in m._variables]==original


def test_prefix_accumulation_enforces_the_rational_operand_limit():
    # Every input fits, but a chain of relatively prime denominators must stop
    # before forming an unchecked large intermediate or formatting a proof.
    terms=[Q(1,2**4095-1),Q(1,2**4095-3)]
    with pytest.raises(Refusal,match='operand'):
        Budget().total(terms)


def test_preparation_remaining_budget_reaches_the_ordinary_route(monkeypatch):
    import discopt.solver as solver
    from discopt.modeling.core import SolveResult

    seen = {}
    def prepare(model, options):
        seen["input"] = options["time_limit"]
        return None, 7.25
    def route(model, t_start, time_limit=None, threads=None, options=None, **kwargs):
        seen["remaining"] = time_limit
        return SolveResult(status="optimal", objective=0.0, bound=0.0, gap=0.0)
    monkeypatch.setattr(solver, "_mixfix_prepare", prepare)
    monkeypatch.setattr(solver, "_solve_lp_gurobi", route)
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x)
    result = model.solve(solver="gurobi", time_limit=12.0)
    assert result.status == "optimal"
    assert 7.25 < seen["input"] <= 12.0
    assert seen["remaining"] == 7.25


def test_preparation_remaining_budget_reaches_the_default_lift_race(monkeypatch):
    from pathlib import Path
    import discopt.solver as solver
    from discopt.modeling.core import SolveResult

    seen = {}
    def prepare(model, options):
        seen["input"] = options["time_limit"]
        seen["remaining"] = options["time_limit"] - 5.0
        return None, seen["remaining"]
    def race(options, start, maximize):
        seen["race"] = options["time_limit"]
        return SolveResult(status="time_limit")
    monkeypatch.delenv("DISCOPT_IPX_RACE", raising=False)
    monkeypatch.delenv("DISCOPT_IPX_CHEAP_FIRST", raising=False)
    monkeypatch.setattr(solver, "_mixfix_prepare", prepare)
    monkeypatch.setattr(solver, "_ipx_lift_race", race)
    # Keep the ordinary race reachable instead of accepting another exact proof.
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "0")
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    # Option preparation charges time even when it finds no cuts.
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "0")
    model = dm.from_nl(str(Path(__file__).parent / "data/minlplib/prob03.nl"))
    model.solve(time_limit=60.0, threads=1)
    assert seen["race"] == seen["remaining"]
    assert seen["input"] - seen["race"] == 5.0


def test_depth_cap_returns_the_box_before_recursing():
    # A direct certifier call has no preparation exception boundary that could
    # hide an unbounded dependency traversal as a refusal.
    model = dm.Model()
    n = 600
    stock = [model.continuous(f"s{i}", lb=0, ub=1) for i in range(n + 1)]
    quality = [model.continuous(f"x{i}", lb=.3, ub=1) for i in range(n)]
    z = model.binary("z")
    for i in range(n):
        model.subject_to(stock[i + 1] - stock[i] == 0)
        model.subject_to(quality[i] * stock[i + 1]
                         - (.3 if i == 0 else quality[i - 1]) * stock[i] == 0)
    model.subject_to(stock[-1] <= z)
    model.subject_to(quality[-1] + .8 * z <= 1)
    model.minimize(stock[-1])
    _, proof = certify(model)
    assert proof.caps


@pytest.mark.parametrize('kind', ['binary_only', 'no_mixed_row', 'no_balance'])
def test_structural_refusal_precedes_capture_and_factorable_walk(monkeypatch, kind):
    import discopt.solvers.mix_fix as mf
    import discopt._relax.factorable_reform as fr
    model = dm.Model()
    z = model.binary('z')
    if kind != 'binary_only':
        x = model.continuous('x', lb=0, ub=1)
        y = model.continuous('y', lb=0, ub=1)
        model.subject_to(x <= z if kind == 'no_balance' else x * y == 0)
    before = [(v.lb, v.ub) for v in model._variables]
    def unexpected(*args, **kwargs):
        pytest.fail('structurally unrelated model reached expensive capture')
    monkeypatch.setattr(mf, 'capture', unexpected)
    monkeypatch.setattr(fr, 'has_factorable_work', unexpected)
    assert mf.prepare(model, {'time_limit': 60})[0] is None
    assert not hasattr(model, '_mixfix_pending_native')
    assert [(v.lb, v.ub) for v in model._variables] == before


def test_structural_screen_accepts_the_delivery_witness_without_expansion():
    from discopt.solvers.mix_fix import structural_screen
    structural_screen(delivery_toy(), Budget())


def test_structural_screen_has_a_deterministic_scan_limit():
    from discopt.solvers.mix_fix import structural_screen
    model = delivery_toy()
    # Shared roots must not turn many row references into uncharged work.
    model._constraints = [model._constraints[-1]] * (1 << 17)
    with pytest.raises(Refusal, match='structural screen work limit'):
        structural_screen(model, Budget())


@pytest.mark.parametrize('operation', ['affine_product', 'square', 'division', 'call'])
def test_source_map_screen_refuses_reformulation_without_distribution(operation):
    from discopt.solvers.mix_fix import source_map_screen
    model = dm.Model()
    x = model.continuous('x', lb=1, ub=2)
    y = model.continuous('y', lb=1, ub=2)
    expressions = {'affine_product': (x + 1) * y, 'square': x * x,
                   'division': x / y, 'call': dm.exp(x)}
    model.subject_to(expressions[operation] <= 2)
    with pytest.raises(Refusal):
        source_map_screen(model, Budget())


def test_source_map_screen_admits_scaled_distinct_variable_products():
    from discopt.solvers.mix_fix import source_map_screen
    source_map_screen(delivery_toy(), Budget())


def test_preparation_time_share_refuses_atomically_without_debit(monkeypatch):
    import discopt.solvers.mix_fix as mf
    clock = [100.0]
    monkeypatch.setattr(mf.time, 'monotonic', lambda: clock[0])
    def overrun(model, budget):
        assert budget.deadline == 106.0
        clock[0] = 106.01
        budget.charge(0)
        pytest.fail('expired feature continued capture')
    monkeypatch.setattr(mf, 'capture', overrun)
    model = delivery_toy()
    before = [(v.lb, v.ub) for v in model._variables]
    result, remaining = mf.prepare(model, {'time_limit': 60.0})
    assert result is None and remaining == 60.0
    assert not hasattr(model, '_mixfix_pending_native')
    assert [(v.lb, v.ub) for v in model._variables] == before


def test_native_admission_shares_only_the_unused_feature_time(monkeypatch):
    import numpy as np
    import discopt.solvers.mix_fix as mf
    clock = [100.0]
    monkeypatch.setattr(mf.time, 'monotonic', lambda: clock[0])
    original_capture = mf.capture
    def capture(model, budget):
        problem = original_capture(model, budget)
        clock[0] += 2.0
        return problem
    monkeypatch.setattr(mf, 'capture', capture)
    model = delivery_toy()
    assert mf.prepare(model, {'time_limit': 60.0}) == (None, 58.0)
    state = model._mixfix_pending_native
    assert state.seconds_remaining == 4.0
    # Ordinary solving between steps must not consume the feature allowance.
    clock[0] = 130.0
    clone = model.clone
    def slow_clone():
        result = clone()
        clock[0] += 4.01
        return result
    monkeypatch.setattr(model, 'clone', slow_clone)
    lower = np.array([float(v.lb) for v in model._variables])
    upper = np.array([float(v.ub) for v in model._variables])
    admitted, bounds = mf.prepare_native(model, lower, upper, len(lower))
    assert state.budget.deadline == 134.0
    assert admitted is model and bounds is upper
    assert not hasattr(model, '_mixfix_pending_native')
    assert all(float(v.ub) == upper[j] for j, v in enumerate(model._variables))


def test_successful_capture_without_cap_or_contradiction_keeps_budget(monkeypatch):
    import discopt.solvers.mix_fix as feature
    clock = [100.0]
    monkeypatch.setattr(feature.time, "monotonic", lambda: clock[0])
    capture_original = feature.capture
    seen = []

    def slow_capture(model, budget):
        result = capture_original(model, budget)
        clock[0] += 0.25
        seen.append(result)
        return result

    monkeypatch.setattr(feature, "capture", slow_capture)
    model = delivery_toy(mismatch=True)
    _, proof = certify(model)
    assert not proof.caps and not proof.contradictions
    result, remaining = feature.prepare(model, {"time_limit": 60})
    assert result is None and remaining == 60
    assert seen and not hasattr(model, "_mixfix_pending_native")


def test_checked_caps_without_installable_plan_keep_budget(monkeypatch):
    import discopt.solvers.mix_fix as feature
    clock = [100.0]
    monkeypatch.setattr(feature.time, 'monotonic', lambda: clock[0])
    model = delivery_toy()

    def noninstallable(self):
        clock[0] += 0.25
        # Native installation deliberately refuses all integer columns.
        return feature.Certificate(caps={len(model._variables) - 1: Q(1, 2)})

    monkeypatch.setattr(feature.Certifier, 'certify', noninstallable)
    result, remaining = feature.prepare(model, {'time_limit': 60})
    assert result is None and remaining == 60
    assert not hasattr(model, '_mixfix_pending_native')


@pytest.mark.parametrize('start', [{'initial_point': [0.0]}, {'warm_start': {'x': [0.0]}}])
def test_infeasibility_is_not_published_against_a_start_point(start):
    from discopt.solvers.mix_fix import prepare
    model = delivery_toy()
    inventory = model.continuous('inventory', lb=0, ub=1)
    model.subject_to(inventory - model._variables[1] == -0.1)
    result, remaining = prepare(model, {'time_limit': 60, **start})
    assert result is None and remaining == 60
