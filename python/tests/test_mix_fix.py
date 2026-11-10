"""Acceptance and algebra regressions for the mixing certificate draft.

These exercise certificates directly. The solver switch is not integrated yet.
"""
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


def test_wrapper_clones_only_after_certificate_and_retains_original_rows(capsys):
    from types import SimpleNamespace
    from discopt.solvers.mix_fix import wrap_solve
    model = delivery_toy()
    original_rows = list(model._constraints)
    calls = []

    def ordinary(model, time_limit=60, **kwargs):
        calls.append(model)
        return SimpleNamespace(wall_time=0, python_time=0)

    result = wrap_solve(ordinary)(model)
    assert len(calls) == 1
    assert calls[0] is not model
    assert 0 < float(calls[0]._variables[1].ub) < 1
    assert float(model._variables[1].ub) == 1
    assert all(a is b for a, b in zip(original_rows, model._constraints))
    assert result.wall_time > 0
    assert '[feature] name=mixfix applicable=1 acted=1 seconds=' in capsys.readouterr().out


def test_wrapper_returns_certified_infeasible_without_search(capsys):
    from discopt.solvers.mix_fix import wrap_solve
    model = delivery_toy()
    inventory = model.continuous('inventory', lb=0, ub=1)
    model.subject_to(inventory - model._variables[1] == -0.1)

    def ordinary(model, time_limit=60, **kwargs):
        pytest.fail('a certified contradiction must precede search')

    result = wrap_solve(ordinary)(model)
    assert result.status == 'infeasible'
    assert result.gap_certified
    assert result.objective is None and result.bound is None
    assert 'mixfix' in result.algorithm_route
    assert 'acted=1' in capsys.readouterr().out


def test_refusal_passes_original_call_arguments_unchanged():
    from discopt.solvers.mix_fix import wrap_solve
    model = delivery_toy()
    calls = []

    def ordinary(model, time_limit=60, solver=None, **kwargs):
        calls.append((model, time_limit, solver, kwargs))
        return object()

    wrap_solve(ordinary)(model, time_limit=12, solver='scip')
    assert calls == [(model, 12, 'scip', {})]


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
    from discopt.solvers.mix_fix import wrap_solve
    model = delivery_toy()
    calls = []

    def ordinary(model, time_limit=60, nlp_bb=None, presolve_reverse_ad=False,
                 presolve_polynomial=False, **kwargs):
        calls.append(model)
        return object()

    wrap_solve(ordinary)(model, **{option: True})
    assert calls == [model]
    assert float(model._variables[1].ub) == 1
