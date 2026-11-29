"""Binary aliases preserve their proved points and the original result authority."""

import builtins
import collections
import contextvars
import inspect
import logging
import sys
import time
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    SolveResult,
    UnaryOp,
    Variable,
)
from discopt.solvers import binary_aliases as aliases


@pytest.fixture(autouse=True)
def _switch_on(monkeypatch):
    # The feature is on by default; its tests set it on so an ambient value cannot
    # turn it off, unless they say otherwise.
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "1")


def _value(expression, values):
    """Independent exact evaluation of the small polynomial test models."""
    if isinstance(expression, Constant):
        return Fraction(float(np.asarray(expression.value).item()))
    if isinstance(expression, Variable):
        return Fraction(values[expression.name])
    if isinstance(expression, UnaryOp) and expression.op == "neg":
        return -_value(expression.operand, values)
    if isinstance(expression, BinaryOp):
        left = _value(expression.left, values)
        right = _value(expression.right, values)
        if expression.op == "+":
            return left + right
        if expression.op == "-":
            return left - right
        if expression.op == "*":
            return left * right
        if expression.op == "/":
            return left / right
        if expression.op == "**":
            return left ** int(right)
    raise AssertionError(f"unexpected test expression: {type(expression).__name__}")


def _feasible(model, values):
    for var in model._variables:
        value = values[var.name]
        if not float(np.asarray(var.lb).item()) <= value <= float(np.asarray(var.ub).item()):
            return False
    for row in model._constraints:
        residual = _value(row.body, values) - Fraction(row.rhs)
        if row.sense == "==" and residual != 0:
            return False
        if row.sense == "<=" and residual > 0:
            return False
        if row.sense == ">=" and residual < 0:
            return False
    return True


def _truth_table(model):
    names = [var.name for var in model._variables]
    return {
        bits: _value(model._objective.expression, dict(zip(names, bits)))
        for bits in product((0, 1), repeat=len(names))
        if _feasible(model, dict(zip(names, bits)))
    }


def _primes(count):
    primes, candidate = [], 2
    while len(primes) < count:
        if all(candidate % prime for prime in primes if prime * prime <= candidate):
            primes.append(candidate)
        candidate += 1
    return primes


def _endpoint_model(*, complement=False, scaled=False):
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    model.subject_to(x + y == 1 if complement else x == y)
    residual = x + y - 1 if complement else x - y
    model.minimize(-(2**40 if scaled else 1) * residual**2)
    return model


def _strict_model(*, maximize=False):
    model = dm.Model()
    a, b, c, d = [model.binary(name) for name in "abcd"]
    expression = 7 * a + 3 * b + 4 * c - 8 * a * b - 6 * b * c + 2 * b * d + 2 * c * d
    if maximize:
        model.maximize(-expression + 13)
    else:
        model.minimize(expression + 13)
    return model


def _result(values=None, *, status="optimal", objective=0.0, bound=0.0, nodes=0):
    if status.startswith("local_"):
        bound = None
    return SolveResult(
        status=status,
        objective=objective,
        bound=bound,
        x=None if values is None else {name: np.asarray(value) for name, value in values.items()},
        node_count=nodes,
        bound_valid=bound is not None,
        gap_certified=status == "optimal" and bound is not None,
    )


def _verdict(plan, model, result):
    """None when the transformed result is published, else why it is not."""
    judgement = aliases._judge(plan, model, result)
    return None if judgement.outcome == "accept" else judgement.reason


def _entry(model, **changes):
    """``solve_model``'s arguments as its body captures them, with ``changes``."""
    import discopt.solver as solver

    entry = {
        name: parameter.default
        for name, parameter in inspect.signature(solver.solve_model).parameters.items()
        if parameter.kind is not parameter.VAR_KEYWORD
    }
    entry.update(model=model, kwargs={}, time_limit=30.0, max_nodes=10)
    entry.update(changes)
    return entry


def _attempt(entry, solve, abs_gap_tolerance=1e-6):
    """One alias attempt, by default at the default absolute gap tolerance.

    As in ``solve_model``, a record of feature bounds is open around it.
    """
    from discopt.solvers import _publication

    _publication.open_feature_bounds(entry["model"])
    try:
        return aliases.solve_with_binary_aliases(entry, solve, abs_gap_tolerance)
    finally:
        _publication.close_feature_bounds(entry["model"])


def _paid(model, bound):
    """``bound`` lowered (raised, for a maximization) by the transfer payment, outward."""
    import math

    plan = aliases.prepare(model)
    maximize = model._objective.sense.value == "maximize"
    payment = plan.transfer_allowance + plan.objective_rounding
    exact = Fraction(bound) + (payment if maximize else -payment)
    out = float(exact)
    if maximize and Fraction(out) < exact:
        out = math.nextafter(out, math.inf)
    if not maximize and Fraction(out) > exact:
        out = math.nextafter(out, -math.inf)
    return out


def _no_solve(**arguments):
    raise AssertionError("no solve was expected")


@pytest.mark.parametrize("complement", [False, True])
def test_endpoint_quotient_preserves_every_original_feasible_point(complement):
    original = _endpoint_model(complement=complement)
    plan = aliases.prepare(original)
    assert plan is not None and plan.kind == "endpoint"
    assert plan.model is not original
    assert [var.name for var in plan.model._variables] == ["x", "y"]
    assert _truth_table(plan.model) == _truth_table(original)
    # The nonlinear dependence actually disappears, including at non-bit
    # coordinates where the original square is nonzero.
    assert _value(plan.model._objective.expression, {"x": 0, "y": Fraction(1, 2)}) == 0


def test_endpoint_with_extra_rows_retains_the_original_feasible_set():
    model = dm.Model()
    z, u, v, w = [model.binary(name) for name in "zuvw"]
    model.subject_to(2 * z + u + v == 2)
    model.subject_to(u + w >= 1)
    model.minimize((u - v) ** 2 + z * w + 3)
    plan = aliases.prepare(model)
    assert plan is not None and plan.kind == "endpoint"
    assert _truth_table(plan.model) == _truth_table(model)


@pytest.mark.parametrize("maximize", [False, True])
def test_strict_nonzero_field_chain_preserves_every_original_optimizer(maximize):
    model = _strict_model(maximize=maximize)
    before = _truth_table(model)
    plan = aliases.prepare(model)
    assert plan is not None and plan.kind == "strict"
    after = _truth_table(plan.model)
    optimum = (max if maximize else min)(before.values())
    original_optimizers = {bits for bits, value in before.items() if value == optimum}
    assert original_optimizers <= after.keys()
    assert all(after[bits] == before[bits] for bits in after)
    assert (max if maximize else min)(after.values()) == optimum
    assert plan.model._objective.sense == model._objective.sense
    # The two successive bonds have a genuine quotient, rather than only
    # adding redundant rows to the unchanged four-variable objective.
    assert len(plan.quotient) < len(plan.source_objective)


def _bond_model():
    """A strict cube whose bonds alias x1 and x2 to x0, with cancellation in the quotient."""
    model = dm.Model()
    x = [model.binary(f"x{i}") for i in range(4)]
    model.minimize(
        3 * x[3] * x[3]
        - 40 * x[0] * x[1]
        + 20 * x[0]
        + 20 * x[1]
        + 30 * x[1] * x[2]
        - 15 * x[1]
        - 15 * x[2]
        + 2 * x[0] * x[3]
        - 2 * x[2] * x[3]
        + x[3]
    )
    return model


@pytest.mark.parametrize(
    "build",
    [_strict_model, lambda: _strict_model(maximize=True), _bond_model, _endpoint_model],
)
def test_transfer_allowance_covers_the_displacement_on_the_tolerance_box(build):
    # The private bound holds at the binary points that keep the relations. The
    # allowance must cover how far the original prices an accepted point below
    # (above, for a maximization) such a point. The corners of the box attain
    # the extremes of the multilinear part; products with a repeated factor,
    # such as 3*x3*x3, have their own term in the allowance.
    model = build()
    plan = aliases.prepare(model)
    assert plan is not None and plan.relations
    names = [var.name for var in model._variables]
    eps = aliases._INTEGRALITY_TOLERANCE
    maximize = model._objective.sense.value == "maximize"
    source = model._objective.expression
    worst = Fraction(0)
    for bits in product((0, 1), repeat=len(names)):
        if any(bits[i] != (bit if j is None else bits[j] ^ bit) for i, j, bit in plan.relations):
            continue
        rounded = _value(source, dict(zip(names, bits)))
        for signs in product((-1, 1), repeat=len(names)):
            point = {
                name: Fraction(bit) + sign * eps for name, bit, sign in zip(names, bits, signs)
            }
            change = rounded - _value(source, point)
            worst = max(worst, -change if maximize else change)
    assert worst > 0
    assert worst <= plan.transfer_allowance
    owned = {id(var): i for i, var in enumerate(model._variables)}
    size = []
    aliases._polynomial(source, owned, aliases._Budget(time.perf_counter(), 60), size=size)
    assert plan.transfer_allowance <= aliases._dominance_shift(size[0])


def test_strict_transfer_covers_the_raw_price_of_an_accepted_near_point():
    # The plan only fixes v = 0. The point with x just above 1 is accepted and
    # prices below every binary point, so the paid bound must lie below its price.
    from discopt.validation.feasibility import verify_point

    model = dm.Model()
    x, y, z, v = [model.binary(name) for name in "xyzv"]
    model.minimize(2000 * (x * y + x * z + y * z - x - y - z) + 20 * v)
    plan = aliases.prepare(model)
    assert plan is not None
    assert plan.relations == [(3, None, 0)]
    assert verify_point(model, np.array([1 + 2**-20, 0.0, 0.0, 0.0])).ok
    assert aliases._payer(plan, model)(-2000.0) <= Fraction(-2000) - Fraction(2000, 2**20)


def test_endpoint_transfer_covers_the_raw_price_of_an_accepted_near_point():
    from discopt.validation.feasibility import verify_point

    model = dm.Model()
    u, v, z = [model.binary(name) for name in "uvz"]
    model.subject_to(u - v == 0)
    model.subject_to(z - 0.5 >= 0)
    model.minimize(u + v + 1000 * z)
    plan = aliases.prepare(model)
    assert plan is not None and plan.transfers_bounds
    assert verify_point(model, np.array([0.0, 0.0, 1 - 2**-20])).ok
    assert aliases._payer(plan, model)(1000.0) <= 1000 - Fraction(1000, 2**20)


def test_strict_domination_is_not_used_with_side_constraints():
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    model.minimize(x - 3 * x * y)
    model.subject_to(x + y <= 1)
    # The unconstrained optimum (1,1) is infeasible; the constrained minimizer
    # (0,1) violates the tempting strict fixing x=1.
    assert _truth_table(model) == {(0, 0): 0, (0, 1): 0, (1, 0): 1}
    assert aliases.prepare(model) is None


def test_nonstrict_tie_does_not_remove_an_original_minimizer():
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    model.minimize(-x + x * y)
    assert aliases.prepare(model) is None


@pytest.mark.parametrize("divisor", [3, 5])
@pytest.mark.parametrize("maximize", [False, True])
def test_fractional_strict_proof_preserves_original_optimum(divisor, maximize):
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    # The source contains exact non-dyadic rational coefficients. A strong
    # equality bond followed by a positive field fixes both bits to zero;
    # the final quotient is representable even though source coefficients
    # need a common denominator in the dominance comparisons.
    expression = (x - y) ** 2 / divisor + (x + y) / (8 * divisor)
    model.maximize(5 - expression) if maximize else model.minimize(expression)
    plan = aliases.prepare(model)
    assert plan is not None and plan.kind == "strict"
    before, after = _truth_table(model), _truth_table(plan.model)
    optimum = (max if maximize else min)(before.values())
    assert {bits for bits, value in before.items() if value == optimum} <= after.keys()
    assert after == {(0, 0): optimum}


def test_exact_fractional_tie_remains_nonstrict_after_common_scaling():
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    model.minimize((-x + x * y) / 3)
    assert aliases.prepare(model) is None


@pytest.mark.parametrize("relation", ["magnitude", "inequality", "offset"])
def test_endpoint_requires_equality_and_exact_extreme_alignment(relation):
    model = dm.Model()
    z, u, v = [model.binary(name) for name in "zuv"]
    if relation == "magnitude":
        model.subject_to(z - u - v == 0)
    elif relation == "inequality":
        model.subject_to(2 * z - u - v >= 0)
    else:
        model.subject_to(2 * z - u - v == 2**-40)
    model.minimize((u - v) ** 2)
    assert aliases.prepare(model) is None


def test_endpoint_row_inside_the_solver_tolerance_refuses():
    # The identities hold exactly, but a point off them misses the row by 2**-16,
    # which the solver accepts.
    model = dm.Model()
    z, u, v = [model.binary(name) for name in "zuv"]
    model.subject_to(2**-15 * z - 2**-16 * u - 2**-16 * v == 0)
    model.minimize((u - v) ** 2)
    with pytest.raises(aliases._Refusal, match="row inside the solver tolerance"):
        aliases._prepare(model, time_limit=60, started=time.perf_counter())
    model = dm.Model()
    z, u, v = [model.binary(name) for name in "zuv"]
    model.subject_to(2**-5 * z - 2**-6 * u - 2**-6 * v == 0)
    model.minimize((u - v) ** 2)
    assert aliases.prepare(model) is not None


def test_endpoint_margin_counts_terms_hidden_by_idempotence():
    # 2**40*(x*x - x) vanishes on binary points but sets the solver's row scale,
    # within which (1, 0) is accepted.
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    model.subject_to(x - y + 2**40 * (x * x - x) == 0)
    model.minimize(y - x)
    with pytest.raises(aliases._Refusal, match="row inside the solver tolerance"):
        aliases._prepare(model, time_limit=60, started=time.perf_counter())


def test_a_decimal_side_row_within_tolerance_does_not_reject_the_point():
    # Exactly, 0.1 + 0.2 > 0.3 in binary64; the solver accepts u = v = 1.
    model = dm.Model()
    z, u, v = [model.binary(name) for name in "zuv"]
    model.subject_to(2 * z - u - v == 0)
    model.subject_to(0.1 * u + 0.2 * v <= 0.3)
    model.minimize((u - v) ** 2 - z)
    plan = aliases.prepare(model)
    assert plan is not None
    result = _result({"z": 1, "u": 1, "v": 1}, objective=-1.0, bound=-1.0)
    assert _verdict(plan, model, result) is None
    result = _result({"z": 1, "u": 1, "v": 1}, objective=-1.0, bound=-1.0)
    model.subject_to(0.1 * u + 0.2 * v <= 0.2)
    plan = aliases.prepare(model)
    assert _verdict(plan, model, result) == "original row"


@pytest.mark.parametrize("kind", ["endpoint", "rejected", "no_relation", "unsupported"])
def test_marker_line_reports_the_attempt_once(monkeypatch, capfd, kind):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    if kind in ("endpoint", "rejected"):
        model, expected = _endpoint_model(), "applicable=1 acted=1"
        if kind == "rejected":
            # A rejected transformed result still changed the solve.
            monkeypatch.setattr(
                aliases, "_judge", lambda *args: aliases._Judgement("reject", "by the test")
            )
    else:
        model = dm.Model()
        if kind == "no_relation":
            x, y = model.binary("x"), model.binary("y")
            model.subject_to(x + y <= 1)
            model.minimize(x * y - x)
            expected = "applicable=1 acted=0"
        else:
            x = model.continuous("x", lb=0, ub=1)
            model.minimize(x)
            expected = "applicable=0 acted=0"
    model.solve(time_limit=30, threads=1)
    lines = [ln for ln in capfd.readouterr().out.splitlines() if "name=binary-aliases " in ln]
    assert len(lines) == 1
    assert lines[0].startswith(f"[feature] name=binary-aliases {expected} seconds=")


def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    _endpoint_model().solve(time_limit=30, threads=1)
    assert "name=binary-aliases" not in capfd.readouterr().out


def test_the_feature_is_on_by_default(monkeypatch, capfd):
    monkeypatch.delenv("DISCOPT_BINARY_ALIASES")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    _endpoint_model().solve(time_limit=30, threads=1)
    lines = [ln for ln in capfd.readouterr().out.splitlines() if "name=binary-aliases " in ln]
    assert len(lines) == 1
    assert lines[0].startswith("[feature] name=binary-aliases applicable=1 acted=1 seconds=")


@pytest.mark.parametrize("hidden", ["zero_log", "power_zero", "zero_division", "foreign", "cycle"])
def test_raw_source_is_validated_before_zero_or_cancellation(hidden):
    model = _endpoint_model()
    x, y = model._variables
    expression = model._objective.expression
    if hidden == "zero_log":
        expression = expression + 0 * dm.log(x - 1)
    elif hidden == "power_zero":
        expression = expression + dm.log(x - 1) ** 0
    elif hidden == "zero_division":
        expression = expression + 0 / x
    elif hidden == "foreign":
        foreign = dm.Model().binary("foreign")
        expression = expression + 0 * foreign
    else:
        cycle = x + y
        cycle.left = cycle
        expression = expression + 0 * cycle
    model._objective.expression = expression
    assert aliases.prepare(model) is None
    assert model._objective.expression is expression


def test_unrepresentable_rewritten_coefficient_is_refused_atomically():
    model = dm.Model()
    x, y, z = [model.binary(name) for name in "xyz"]
    model.subject_to(x == y)
    # The two source monomials are individually representable. Only the
    # certified substitution combines them into the nonrepresentable 2**53+1.
    model.minimize((2**53 * x + y) * z)
    objective, rows = model._objective, tuple(model._constraints)
    assert aliases.prepare(model) is None
    assert model._objective is objective
    assert all(actual is expected for actual, expected in zip(model._constraints, rows))


def test_representable_coefficient_sum_is_admitted():
    model = dm.Model()
    x, y, z = [model.binary(name) for name in "xyz"]
    model.subject_to(x == y)
    model.minimize((2**53 * x + 2 * y) * z)
    plan = aliases.prepare(model)
    assert plan is not None
    assert _truth_table(plan.model) == _truth_table(model)


def test_original_row_children_are_validated_before_cancellation():
    model = _endpoint_model()
    model.subject_to(0 * dm.log(model._variables[0] - 1) <= 0)
    assert aliases.prepare(model) is None


def test_endpoint_accumulation_refuses_large_intermediates_before_exact_cancellation():
    primes = _primes(100)
    first = [Fraction(1, 2 * prime) for prime in primes]
    second = [Fraction(prime - 1, 2 * prime) for prime in primes]
    assert 50 + sum(first + second) == 100
    assert (50 + sum(first)).numerator.bit_length() == 737
    model = dm.Model()
    selector = model.binary("selector")
    x = [model.binary(f"x{i}") for i in range(100)]
    y = [model.binary(f"y{i}") for i in range(100)]
    # Separate columns keep every source coefficient small. The endpoint
    # theorem must sum all 1/p terms before the complementary fractions.
    row = 50 * selector
    for variable, prime in zip(x, primes):
        row = row - variable / (2 * prime)
    for variable, prime in zip(y, primes):
        row = row - (prime - 1) * variable / (2 * prime)
    model.subject_to(row == 0)
    model.minimize((x[0] - y[0]) ** 2)
    objective, source_row = model._objective.expression, model._constraints[0]
    assert aliases.prepare(model) is None
    assert model._objective.expression is objective
    assert model._constraints[0] is source_row


def test_original_point_evaluation_refuses_large_intermediate_even_when_quotient_is_zero():
    primes = _primes(100)
    model = dm.Model()
    x = [model.binary(f"x{i}") for i in range(100)]
    y = [model.binary(f"y{i}") for i in range(100)]
    for left, right in zip(x, y):
        model.subject_to(left == right)
    objective = sum(variable / prime for variable, prime in zip(x, primes))
    for variable, prime in zip(y, primes):
        objective = objective - variable / prime
    model.minimize(objective)
    plan = aliases.prepare(model)
    assert plan is not None
    point = {variable.name: 1 for variable in model._variables}
    # Every original equality and installed alias holds, and both objectives
    # are mathematically zero. The bounded exact checker must still refuse
    # the oversized intermediate rather than publish an unchecked result.
    result = _result(point)
    assert _verdict(plan, model, result) == "incumbent coefficient size"


def test_private_clone_invalidates_native_source_handles_without_touching_caller():
    model = _endpoint_model()
    model._source_nl_path = "/not-opened/original.nl"
    model._source_nl_sha256 = "original-sha"
    model._nl_repr = object()
    model._last_solve_result = _result({"x": 0, "y": 0})
    source_handles = {
        name: getattr(model, name)
        for name in ("_source_nl_path", "_source_nl_sha256", "_nl_repr", "_last_solve_result")
    }
    objective = model._objective
    rows, variables = tuple(model._constraints), tuple(model._variables)
    plan = aliases.prepare(model)
    assert plan is not None
    for name, value in source_handles.items():
        assert getattr(model, name) is value
        assert getattr(plan.model, name, None) is None
    assert model._objective is objective
    assert all(actual is expected for actual, expected in zip(model._constraints, rows))
    assert all(actual is expected for actual, expected in zip(model._variables, variables))
    assert all(clone is not original for clone, original in zip(plan.model._variables, variables))


def test_expired_preparation_budget_leaves_the_original_unchanged():
    model = _endpoint_model()
    objective = model._objective
    rows = tuple(model._constraints)
    assert aliases.prepare(model, time_limit=0.01, started=time.perf_counter() - 1) is None
    assert model._objective is objective
    assert all(actual is expected for actual, expected in zip(model._constraints, rows))


@pytest.mark.parametrize(
    "option",
    [
        {"gap_tolerance": -1},
        {"abs_gap_tolerance": -1},
        {"solver": "invalid-route"},
    ],
)
def test_tiny_budget_preserves_ordinary_invalid_option_errors(monkeypatch, option):
    import discopt.solver as solver

    errors = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_BINARY_ALIASES", flag)
        with pytest.raises(ValueError) as error:
            solver.solve_model(_endpoint_model(), time_limit=1e-30, max_nodes=10, **option)
        errors.append((type(error.value), str(error.value)))
    assert errors[0] == errors[1]


def test_preparation_expiry_after_admission_leaves_the_ordinary_solve_no_budget(monkeypatch):
    original = _endpoint_model()
    plan = aliases.prepare(original)
    assert plan is not None
    clock = [0.0]
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def preparation(*args, **kwargs):
        clock[0] = 2.0
        return plan

    monkeypatch.setattr(aliases, "_prepare", preparation)
    entry = _entry(original, time_limit=1, incumbent_time_extension=20)
    assert _attempt(entry, _no_solve) is None
    # The ordinary solve continues with these, and keeps its zero-budget semantics.
    assert entry["time_limit"] == 0.0 and entry["incumbent_time_extension"] == 0.0


@pytest.mark.parametrize("status", ["optimal", "feasible", "time_limit", "node_limit"])
def test_exact_original_incumbent_is_published_at_an_ordinary_status(status):
    original = _endpoint_model()
    plan = aliases.prepare(original)
    result = _result({"x": 1, "y": 1}, status=status)
    assert _verdict(plan, original, result) is None


@pytest.mark.parametrize("status", ["local_optimal", "iteration_limit", "unknown", "error"])
def test_other_status_with_a_point_falls_back_and_keeps_the_point(status):
    original = _decimal_model()
    plan = aliases.prepare(original)
    calls = []

    def solve(model, **options):
        calls.append(model)
        if model is not original:
            return _result(_DECIMAL_OPTIMUM, status=status, objective=-0.1 - 0.2, bound=-0.5)
        return _result(
            {"x": 0, "y": 0, "z": 0, "w": 1}, status="time_limit", objective=-0.2, bound=-0.6
        )

    exact = _result(_DECIMAL_OPTIMUM, status=status, objective=-0.1 - 0.2, bound=-0.5)
    assert aliases._judge(plan, original, exact).outcome == "refuse"
    result = _attempt(_entry(original), solve)
    assert len(calls) == 2 and calls[1] is original
    assert result.objective == pytest.approx(-0.3, abs=1e-15)
    # The test's local result carries no bound, so the fallback's is kept.
    assert result.bound == (-0.6 if status == "local_optimal" else _paid(original, -0.5))
    assert result.status == "time_limit"


@pytest.mark.parametrize(
    "values",
    [
        {"x": 0, "y": 2**-20},
        {"x": 1, "y": 1 - 2**-40},
        {"x": 0},
        {"x": 0, "y": np.nan},
        {"x": 0, "y": 1},
    ],
)
def test_scaled_alias_residual_or_incomplete_point_cannot_be_published(values):
    original = _endpoint_model(scaled=True)
    plan = aliases.prepare(original)
    assert _verdict(plan, original, _result(values)) is not None


@pytest.mark.parametrize(
    "status",
    [
        "optimal",
        "feasible",
        "local_optimal",
        "time_limit",
        "node_limit",
        "iteration_limit",
        "unknown",
    ],
)
def test_finite_objective_without_a_point_is_an_incumbent_claim(status):
    original = _endpoint_model()
    plan = aliases.prepare(original)
    assert _verdict(plan, original, _result(status=status)) is not None


@pytest.mark.parametrize("status", ["time_limit", "node_limit"])
def test_budget_exit_does_not_require_an_incumbent(status):
    original = _endpoint_model()
    plan = aliases.prepare(original)
    result = _result(status=status, objective=None, bound=-1)
    assert _verdict(plan, original, result) is None


@pytest.mark.parametrize("status", ["iteration_limit", "unknown", "error", "no_feasible_point"])
def test_other_exit_without_a_point_falls_back_and_keeps_its_bound(status):
    original = _endpoint_model()
    calls = []

    def solve(model, **options):
        calls.append(model)
        if model is not original:
            return _result(status=status, objective=None, bound=-1.0, nodes=1)
        return _result({"x": 0, "y": 0}, status="feasible", objective=0.0, bound=-2.0)

    result = _attempt(_entry(original), solve)
    assert len(calls) == 2 and calls[1] is original
    assert result.solver_stats["binary_aliases/refused"] == f"no incumbent at status {status}"
    assert result.objective == 0 and result.bound == _paid(original, -1.0)


def test_original_public_evaluator_disagreement_rejects_exact_quotient_point(monkeypatch):
    from discopt import _affine_evaluator

    original = dm.Model()
    x, y = original.binary("x"), original.binary("y")
    original.subject_to(x == y)
    original.minimize((2**53 * x + 1) - 2**53 * y)
    plan = aliases.prepare(original)
    assert plan is not None
    seen = []

    def evaluator(model):
        seen.append(model)
        # Model the possible public binary64 cancellation independently of
        # how an installed native compiler happens to associate this source.
        return SimpleNamespace(evaluate_objective=lambda point: 0.0)

    monkeypatch.setattr(_affine_evaluator, "post_solve_evaluator", evaluator)
    result = _result({"x": 1, "y": 1}, objective=1, bound=1)
    assert _verdict(plan, original, result) is not None
    assert seen == [original]


@pytest.mark.parametrize("failure", ["nan", "exception"])
def test_original_public_evaluator_must_complete_finitely(monkeypatch, failure):
    from discopt import _affine_evaluator

    original = _endpoint_model()
    plan = aliases.prepare(original)

    def evaluate(point):
        if failure == "exception":
            raise ValueError("public evaluator refused")
        return np.nan

    monkeypatch.setattr(
        _affine_evaluator,
        "post_solve_evaluator",
        lambda model: SimpleNamespace(evaluate_objective=evaluate),
    )
    assert _verdict(plan, original, _result({"x": 0, "y": 0})) is not None


def test_maximization_bound_is_checked_in_original_sense():
    original = _endpoint_model()
    original.maximize(original._objective.expression + 5)
    plan = aliases.prepare(original)
    good = _result({"x": 0, "y": 0}, objective=5, bound=5)
    bad = _result({"x": 0, "y": 0}, objective=5, bound=4)
    assert _verdict(plan, original, good) is None
    assert _verdict(plan, original, bad) is not None


@pytest.mark.parametrize("bound", [None, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("incumbent", [False, True])
def test_marked_valid_bound_must_exist_and_be_finite(bound, incumbent):
    original = _endpoint_model()
    plan = aliases.prepare(original)
    result = _result(
        {"x": 0, "y": 0} if incumbent else None,
        status="time_limit",
        objective=0 if incumbent else None,
        bound=None,
    )
    # A final native route merge can mutate a result after its constructor's
    # normalizations, so the outer feature guard must check this contract too.
    result.bound, result.bound_valid = bound, True
    assert _verdict(plan, original, result) is not None


@pytest.mark.parametrize(
    "point, objective",
    [
        ({"x": 0, "y": 0}, None),
        (None, 0),
        ({"x": 0, "y": 0}, 0),
    ],
)
def test_infeasible_exit_cannot_also_claim_an_incumbent(point, objective):
    original = _endpoint_model()
    plan = aliases.prepare(original)
    result = _result(point, status="infeasible", objective=objective, bound=None)
    assert _verdict(plan, original, result) is not None


def test_exact_binary_point_must_satisfy_original_side_rows():
    original = _endpoint_model()
    original.subject_to(original._variables[0] <= 0)
    plan = aliases.prepare(original)
    assert plan is not None
    assert _verdict(plan, original, _result({"x": 1, "y": 1})) is not None


def test_strict_point_must_satisfy_the_certified_relations():
    original = _strict_model()
    plan = aliases.prepare(original)
    point = {"a": 0, "b": 1, "c": 1, "d": 0}
    objective = float(_value(original._objective.expression, point))
    result = _result(point, objective=objective, bound=objective)
    assert _verdict(plan, original, result) is not None


def test_exact_binary_point_must_report_its_original_objective():
    original = _endpoint_model()
    original.minimize(original._variables[0] * original._variables[1] + 2)
    plan = aliases.prepare(original)
    assert plan is not None
    result = _result({"x": 1, "y": 1}, objective=2, bound=2)
    assert _verdict(plan, original, result) is not None


def test_exact_binary_point_must_respect_declared_fixed_domains():
    original = _endpoint_model()
    fixed = original.binary("fixed")
    fixed.lb = fixed.ub = 0
    original.minimize(original._objective.expression + fixed)
    plan = aliases.prepare(original)
    assert plan is not None
    result = _result({"x": 0, "y": 0, "fixed": 1}, objective=1, bound=1)
    assert _verdict(plan, original, result) is not None


def test_private_infeasibility_is_never_transferred():
    endpoint, strict = _endpoint_model(), _strict_model()
    infeasible = _result(status="infeasible", objective=None, bound=None)
    # It carries no certificate over the original's acceptance relaxation.
    assert _verdict(aliases.prepare(endpoint), endpoint, infeasible) == (
        "infeasibility is not transferred"
    )
    assert _verdict(aliases.prepare(strict), strict, infeasible) is not None


def test_unbounded_exit_is_refused_on_finite_binary_domains():
    original = _endpoint_model()
    result = _result(status="unbounded", objective=None, bound=None)
    assert _verdict(aliases.prepare(original), original, result) is not None


def test_switch_off_neither_imports_the_feature_nor_reads_the_solve_depth(monkeypatch):
    import discopt.solver as solver

    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    original_import = builtins.__import__

    def importing(name, *args, **kwargs):
        assert name != "discopt.solvers.binary_aliases"
        return original_import(name, *args, **kwargs)

    def depth():
        raise AssertionError("the switch is off")

    monkeypatch.setattr(builtins, "__import__", importing)
    monkeypatch.setattr(solver, "_debug_solve_depth", depth)
    result = solver.solve_model(_endpoint_model(), time_limit=30, threads=1, max_nodes=100)
    assert result.status == "optimal" and result.objective == 0


def _nonlinear_model():
    model = dm.Model()
    x, y = model.continuous("x", lb=0, ub=2), model.continuous("y", lb=0, ub=2)
    model.subject_to(x * y >= 1)
    model.minimize((x - 1.5) ** 2 + (y - 0.2) ** 2 + x * y)
    return model


def _no_alias_model():
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    model.subject_to(x + y <= 1)
    model.minimize(x * y - x)
    return model


@pytest.mark.parametrize("elapsed", [0.25, 60.0])
def test_refused_assignment_quadratic_preserves_every_entry_argument(monkeypatch, elapsed):
    # One-hot assignment rows with three choices are not endpoint identities.
    # Capture succeeds, but this binary quadratic has no alias reduction.
    model = dm.Model()
    groups = [[model.binary(f"x{i}_{j}") for j in range(3)] for i in range(4)]
    for group in groups:
        model.subject_to(sum(group) == 1)
    model.minimize(sum(groups[i][j] * groups[(i + 1) % 4][j]
                       for i in range(4) for j in range(3)))
    clock = [0.0]
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])
    prepare = aliases._prepare

    def timed_prepare(*args, **kwargs):
        plan = prepare(*args, **kwargs)
        assert kwargs["admitted"] == [True] and plan is None
        clock[0] = elapsed
        return plan

    monkeypatch.setattr(aliases, "_prepare", timed_prepare)
    entry = _entry(model, incumbent_time_extension=7.0, deterministic=True, threads=1)
    original = dict(entry)
    assert _attempt(entry, _no_solve) is None
    assert entry == original
    assert all(entry[key] is value for key, value in original.items())


_NLP_CALLBACK = "_charge_evaluator.<locals>.wrapper"


def _native_boundary_stacks(monkeypatch, model, flag):
    """Every stack at which this solve calls a native solver or is called back from one.

    Each frame is its function and the inputs of its size (locals, cells, stack), so
    equal stacks put each native call at the same place in Python's frame stack.
    """
    import discopt.solver as solver

    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", flag)
    stacks = collections.Counter()

    def record(frame):
        stack = []
        while frame is not None:
            code = frame.f_code
            stack.append(
                (code.co_qualname, code.co_nlocals, len(code.co_cellvars), code.co_stacksize)
            )
            frame = frame.f_back
        stacks[tuple(stack)] += 1

    def profile(frame, event, arg):
        if event == "call" and frame.f_code.co_qualname == _NLP_CALLBACK:
            record(frame)
        elif event == "c_call":
            owner = (
                getattr(arg, "__module__", None) or type(getattr(arg, "__self__", None)).__module__
            )
            if owner.startswith(("discopt._rust", "highspy", "pounce")):
                record(frame)

    sys.setprofile(profile)
    try:
        solver.solve_model(model, time_limit=30, threads=1, deterministic=True, max_nodes=100)
    finally:
        sys.setprofile(None)
    return stacks


@pytest.mark.parametrize("factory", [_nonlinear_model, _no_alias_model])
def test_solve_without_a_transformed_model_runs_at_the_ordinary_depth(monkeypatch, factory):
    # On Python 3.12 the stack's size at a native callback decides whether the
    # call needs a fresh frame chunk, which moved unrelated timings by up to 11%.
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    # The first solve fills import and evaluator caches that the next ones reuse.
    _native_boundary_stacks(monkeypatch, factory(), "0")
    off, on = [_native_boundary_stacks(monkeypatch, factory(), flag) for flag in ("0", "1")]
    assert off and on == off
    # No layer of the feature's own stays on the ordinary path, switch on or off.
    assert not any("binary_aliases" in frame[0] for stack in off for frame in stack)
    if factory is _nonlinear_model:
        assert any(stack[0][0] == _NLP_CALLBACK for stack in off)


def test_reserved_highs_option_validation_is_identical_off_and_on(monkeypatch):
    import discopt.solver as solver

    errors = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_BINARY_ALIASES", flag)
        with pytest.raises(ValueError, match="cannot be set") as error:
            solver.solve_model(
                _endpoint_model(), time_limit=60, max_nodes=10, highs_options={"time_limit": 1}
            )
        errors.append(str(error.value))
    assert errors[0] == errors[1]


@pytest.mark.parametrize(
    "option",
    [
        {"incumbent_callback": object()},
        {"solver": "nlp"},
        {"highs_options": {"output_flag": False}},
        {"kwargs": {"unknown_option": 1}},
    ],
)
def test_explicit_route_or_callback_keeps_ordinary_solve_without_preparation(monkeypatch, option):
    def preparation(*args, **kwargs):
        raise AssertionError("excluded route attempted an alias transformation")

    monkeypatch.setattr(aliases, "_prepare", preparation)
    entry = _entry(_endpoint_model(), **option)
    unchanged = dict(entry)
    assert _attempt(entry, _no_solve) is None
    assert entry == unchanged


def test_only_the_outermost_untuned_solve_prepares(monkeypatch):
    import discopt.solver as solver
    from discopt import debug, solver_tuning

    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    prepare, prepared = aliases._prepare, []

    def tracking_prepare(model, **kwargs):
        prepared.append(model)
        return prepare(model, **kwargs)

    monkeypatch.setattr(aliases, "_prepare", tracking_prepare)
    options = {"time_limit": 30, "threads": 1, "max_nodes": 100}
    model = _endpoint_model()
    # The transformed solve re-enters solve_model and does not prepare again.
    assert solver.solve_model(model, **options).objective == 0
    assert prepared == [model]
    nested = debug.outermost_solve(lambda: solver.solve_model(_endpoint_model(), **options))
    assert nested().objective == 0
    tuned = solver.solve_model(_endpoint_model(), tuning=solver_tuning.SolverTuning(), **options)
    assert tuned.objective == 0
    assert prepared == [model]


def test_transformed_and_fallback_solves_reenter_with_the_callers_options():
    original = _endpoint_model()
    entry = _entry(original, deterministic=True, threads=1, gap_tolerance=1e-6)
    calls = []

    def solve(**arguments):
        calls.append(arguments)
        if arguments["model"] is not original:
            return _result({"x": 0, "y": 1}, nodes=3)
        return _result({"x": 0, "y": 0}, nodes=2)

    result = _attempt(entry, solve)
    assert result.objective == 0 and result.node_count == 5
    transformed, fallback = calls
    options = {name: value for name, value in entry.items() if name != "kwargs"}
    budgets = ("model", "time_limit", "max_nodes")
    for call in calls:
        assert set(call) == set(options)
        assert all(call[name] is options[name] for name in options if name not in budgets)
    assert transformed["model"] is not original and fallback["model"] is original
    assert 0 < fallback["time_limit"] <= transformed["time_limit"] < 30
    assert transformed["max_nodes"] == 10 and fallback["max_nodes"] == 7
    assert result.solver_stats["binary_aliases/rejected"] == "original row"
    assert result.solver_stats["binary_aliases/fallback"] == 1


def test_rejected_transformed_result_gets_one_original_fallback_with_remaining_budgets():
    original = _endpoint_model()
    calls = []

    def solve(model, time_limit, max_nodes, **options):
        calls.append((model, time_limit, max_nodes))
        if model is not original:
            return _result({"x": 0, "y": 1}, nodes=3)
        return _result({"x": 0, "y": 0}, nodes=2)

    result = _attempt(_entry(original), solve)
    assert len(calls) == 2
    assert calls[0][0] is not original and calls[1][0] is original
    assert 0 < calls[1][1] <= calls[0][1] < 30
    assert calls[0][2] == 10 and calls[1][2] == 7
    assert result.objective == 0 and result.node_count == 5
    assert _truth_table(original) == {(0, 0): 0, (1, 1): 0}


def test_accepted_quotient_clears_auxiliary_state_with_changed_model_authority():
    original = _endpoint_model()

    def solve(model, **options):
        assert model is not original
        result = _result({"x": 0, "y": 0})
        result.pounce_qp_iterate = {"private_quotient_iterate": np.asarray([1])}
        result.infeasibility_certificate = object()
        result.constraint_duals = {"private_quotient_row": 1}
        result.bound_duals_lower = {"x": np.asarray(1)}
        result.bound_duals_upper = {"y": np.asarray(1)}
        result.kkt = object()
        return result

    # The paid bound closes a 1e-3 absolute gap, so no fallback runs.
    result = _attempt(_entry(original), solve, 1e-3)
    assert result.status == "optimal" and result.objective == 0
    assert result.pounce_qp_iterate is None
    assert result.infeasibility_certificate is None
    assert result.constraint_duals is None
    assert result.bound_duals_lower is None
    assert result.bound_duals_upper is None
    assert result.kkt is None


@pytest.mark.parametrize("nodes", [None, -1, 10])
def test_a_callers_node_cap_is_one_budget(nodes):
    original = _endpoint_model()
    calls = []

    def solve(model, max_nodes, **options):
        calls.append((model, max_nodes))
        if model is not original:
            result = _result({"x": 0, "y": 1}, bound=-1.0)
            result.node_count = nodes
            return result
        return _result({"x": 0, "y": 0}, nodes=2)

    result = _attempt(_entry(original, max_nodes=10), solve)
    # A spent cap, or a phase that did not count its nodes, leaves no fallback.
    assert len(calls) == 1
    assert result.status == "node_limit"
    assert result.node_count == (10 if nodes == 10 else None)
    assert result.objective is None and result.x is None
    # The point misses the original row: a rejected solve keeps no bound.
    assert result.bound is None and not result.bound_valid and not result.gap_certified


def test_a_callers_node_cap_is_charged_with_the_transformed_nodes():
    original = _endpoint_model()
    calls = []

    def solve(model, max_nodes, **options):
        calls.append((model, max_nodes))
        if model is not original:
            return _result({"x": 0, "y": 1}, nodes=3)
        return _result({"x": 0, "y": 0}, nodes=2)

    result = _attempt(_entry(original, max_nodes=10), solve)
    assert calls[1] == (original, 7)
    assert result.node_count == 5


@pytest.mark.parametrize("nodes", [7, 100_000, None])
def test_the_default_node_limit_is_passed_on_unchanged(nodes):
    import discopt.solver as solver

    original = _endpoint_model()
    calls = []

    def solve(model, max_nodes, **options):
        calls.append((model, max_nodes))
        if model is not original:
            result = _result(status="iteration_limit", objective=None, bound=None)
            result.node_count = nodes
            return result
        return _result({"x": 0, "y": 0}, nodes=2)

    result = _attempt(_entry(original, max_nodes=solver._DEFAULT_MAX_NODES), solve)
    assert calls[0][1] == calls[1][1] == solver._DEFAULT_MAX_NODES
    assert calls[1][0] is original
    assert result.status == "optimal" and result.objective == 0


def test_two_phase_accounting_covers_both_solves(monkeypatch):
    original = _endpoint_model()
    clock = [0.0]
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def solve(model, **options):
        transformed = model is not original
        clock[0] += 0.2 if transformed else 0.3
        result = _result({"x": 0, "y": 1 if transformed else 0}, nodes=1)
        result.mip_count = 2 if transformed else 3
        return result

    result = _attempt(_entry(original), solve)
    assert result.wall_time == pytest.approx(0.5)
    assert result.node_count == 2
    assert result.mip_count == 5


def test_root_time_includes_preparation_and_rejected_attempt(monkeypatch):
    original = _endpoint_model()
    clock, phases = [0.0], []
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])
    prepare = aliases._prepare

    def preparation(*args, **kwargs):
        plan = prepare(*args, **kwargs)
        clock[0] += 0.25
        return plan

    monkeypatch.setattr(aliases, "_prepare", preparation)

    def solve(model, **options):
        result = _result({"x": 0, "y": int(model is not original)}, nodes=1)
        result.root_time = 0.2
        phases.append(result)
        clock[0] += 0.5
        return result

    result = _attempt(_entry(original), solve)
    assert len(phases) == 2
    assert phases[0].root_time == pytest.approx(0.45)
    assert result.root_time == pytest.approx(0.95)
    assert result.wall_time == pytest.approx(1.25)


@pytest.mark.parametrize("route", ["fallback", "admitted"])
def test_original_fingerprint_is_recomputed_only_for_an_accepted_private_result(monkeypatch, route):
    from discopt import _evaluator_cache

    original = _endpoint_model()
    fingerprint = _evaluator_cache.solution_state_fingerprint
    original_fingerprint = fingerprint(original)
    fingerprint_calls, private_fingerprints, solved_models = [], [], []

    def original_fingerprint_request(model):
        fingerprint_calls.append(model)
        assert model is original
        return original_fingerprint

    monkeypatch.setattr(
        _evaluator_cache, "solution_state_fingerprint", original_fingerprint_request
    )

    def solve(model, **options):
        solved_models.append(model)
        invalid_private_point = route == "fallback" and model is not original
        result = _result({"x": 0, "y": int(invalid_private_point)}, nodes=1)
        result._model = model
        if model is original:
            # The unchanged ordinary solve already owns this exact object.
            result._problem_fingerprint = original_fingerprint
        else:
            result._problem_fingerprint = fingerprint(model)
            private_fingerprints.append(result._problem_fingerprint)
        return result

    # The paid bound closes a 1e-3 absolute gap, so an accepted result needs no fallback.
    result = _attempt(_entry(original), solve, 1e-3)
    assert result._problem_fingerprint is original_fingerprint
    assert result._model is original
    if route == "admitted":
        assert len(solved_models) == 1 and solved_models[0] is not original
        assert private_fingerprints[0] != original_fingerprint
        assert fingerprint_calls == [original]
    else:
        assert len(solved_models) == 2 and solved_models[-1] is original
        assert fingerprint_calls == []


def test_expired_wall_budget_cannot_start_an_original_fallback(monkeypatch):
    original = _endpoint_model()
    clock, calls = [0.0], []
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def solve(model, **options):
        calls.append(model)
        clock[0] = 2.0
        return _result({"x": 0, "y": 1}, nodes=1, bound=None)

    result = _attempt(_entry(original, time_limit=1), solve)
    assert len(calls) == 1
    assert result.status == "time_limit"
    assert result.objective is None and result.x is None and result.bound is None
    assert not result.bound_valid and not result.gap_certified


def _decimal_model():
    """An alias, and an objective whose binary64 sum differs from its exact value.

    At z = w = 1, 0.1 + 0.2 rounds to 0.30000000000000004, while the stored values
    add exactly to 0.3000000000000000166...: the solver's reported objective is
    right to within its tolerance, but not exactly, as on MINLPLib sonet22v5.
    """
    model = dm.Model()
    x, y, z, w = [model.binary(name) for name in "xyzw"]
    model.subject_to(x == y)
    model.minimize(-((x - y) ** 2) - 0.1 * z - 0.2 * w)
    return model


_DECIMAL_OPTIMUM = {"x": 1, "y": 1, "z": 1, "w": 1}


def test_objective_bands_refuse_within_tolerance_and_reject_beyond_it():
    original = _decimal_model()
    plan = aliases.prepare(original)
    exact = -(Fraction(0.1) + Fraction(0.2))
    assert float(exact) == -0.1 - 0.2 and Fraction(-0.1 - 0.2) != exact
    assert 0 < plan.objective_rounding < Fraction(1, 10**13) < plan.objective_margin
    cases = [
        (-0.1 - 0.2, "refuse", "objective rounding"),
        # An unrounded point or an epigraph column: within the solver's tolerance.
        (-0.3 - 1e-9, "refuse", "reported objective"),
        (-0.31, "reject", "reported objective"),
    ]
    for reported, outcome, reason in cases:
        judgement = aliases._judge(plan, original, _result(_DECIMAL_OPTIMUM, objective=reported))
        assert (judgement.outcome, judgement.reason) == (outcome, reason)
        # The point is feasible for the original either way, with its own objective.
        assert judgement.objective == pytest.approx(-0.3, abs=1e-15)


def test_a_reported_objective_within_tolerance_keeps_the_bound(monkeypatch):
    original = _decimal_model()
    clock = [0.0]
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def solve(model, **options):
        clock[0] += 2.0
        return _result(_DECIMAL_OPTIMUM, status="feasible", objective=-0.3 - 1e-9, bound=-0.5)

    result = _attempt(_entry(original, time_limit=1), solve)
    assert result.solver_stats["binary_aliases/refused"] == "reported objective"
    assert result.objective == pytest.approx(-0.3, abs=1e-15)
    assert result.bound == _paid(original, -0.5) and result.bound_valid


def test_rounding_band_covers_chained_multiplications_and_divisions():
    # The review's reproducer: x / 3 a hundred and fifty times, then * 3 as often.
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    model.subject_to(x == y)
    term = x
    for _ in range(150):
        term = term / 3
    for _ in range(150):
        term = term * 3
    model.minimize(-((x - y) ** 2) + term)
    plan = aliases.prepare(model)
    assert plan is not None
    point = {"x": 1, "y": 1}
    evaluated = aliases._verified_objective(model, _result(point))
    assert evaluated is not None and evaluated != 1.0
    assert abs(Fraction(evaluated) - 1) <= plan.objective_rounding
    judgement = aliases._judge(plan, model, _result(point, objective=evaluated, bound=evaluated))
    assert (judgement.outcome, judgement.reason) == ("refuse", "objective rounding")
    assert judgement.objective == evaluated


def test_refused_result_without_time_left_keeps_its_incumbent_and_bound(monkeypatch):
    # The sonet22v5 defect: a refusal with no time left returned an empty result.
    original = _decimal_model()
    clock, calls = [0.0], []
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def solve(model, **options):
        calls.append(model)
        clock[0] = 2.0
        return _result(_DECIMAL_OPTIMUM, status="feasible", objective=-0.1 - 0.2, bound=-0.5)

    result = _attempt(_entry(original, time_limit=1), solve)
    assert len(calls) == 1
    assert result.solver_stats["binary_aliases/refused"] == "objective rounding"
    # Uncertified at the end of the budget: the status says why it stopped.
    assert result.status == "time_limit"
    assert result.objective == pytest.approx(-0.3, abs=1e-15)
    assert {name: float(value) for name, value in result.x.items()} == _DECIMAL_OPTIMUM
    paid = _paid(original, -0.5)
    assert result.bound == paid and result.bound_valid and not result.gap_certified
    assert result.gap == pytest.approx((-0.3 - paid) / -paid)
    assert result._model is original


def test_refused_result_that_certifies_is_published_without_a_fallback():
    original = _decimal_model()
    calls = []

    def solve(model, **options):
        calls.append(model)
        return _result(_DECIMAL_OPTIMUM, objective=-0.1 - 0.2, bound=-0.1 - 0.2)

    # The paid bound still closes a 1e-2 gap.
    result = _attempt(_entry(original, gap_tolerance=1e-2), solve)
    assert len(calls) == 1
    assert result.solver_stats["binary_aliases/refused"] == "objective rounding"
    assert "binary_aliases/fallback" not in result.solver_stats
    assert result.status == "optimal" and result.gap_certified
    assert result.objective == pytest.approx(-0.3, abs=1e-15)


def test_refused_result_with_time_left_is_merged_with_the_fallback():
    original = _decimal_model()
    calls = []

    def solve(model, **options):
        calls.append(model)
        if model is not original:
            return _result(_DECIMAL_OPTIMUM, status="feasible", objective=-0.1 - 0.2, bound=-0.5)
        # A weaker ordinary run: a worse incumbent and a looser bound.
        return _result(
            {"x": 0, "y": 0, "z": 0, "w": 1}, status="feasible", objective=-0.2, bound=-1.0
        )

    result = _attempt(_entry(original), solve)
    assert len(calls) == 2 and calls[1] is original
    assert result.solver_stats["binary_aliases/fallback"] == 1
    assert result.objective == float(-(Fraction(0.1) + Fraction(0.2)))
    assert result.bound == _paid(original, -0.5) and not result.gap_certified


@pytest.mark.parametrize("point", ["off the row", "nonbinary"])
def test_a_point_infeasible_for_the_original_is_never_kept(monkeypatch, point):
    original = _decimal_model()
    clock = [0.0]
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])
    values = dict(_DECIMAL_OPTIMUM, y=0 if point == "off the row" else 0.5)

    def solve(model, **options):
        clock[0] = 2.0
        return _result(values, status="feasible", objective=-0.3, bound=-0.5)

    result = _attempt(_entry(original, time_limit=1), solve)
    assert result.objective is None and result.x is None
    if point == "off the row":
        # Missing x == y by 1 is the transformed solve's error: its bound goes too.
        assert result.solver_stats["binary_aliases/rejected"] == "original row"
        assert result.bound is None and not result.bound_valid
    else:
        assert result.solver_stats["binary_aliases/refused"] == "nonbinary point"
        assert result.bound == _paid(original, -0.5) and result.bound_valid


def test_a_row_missed_inside_the_margin_is_judged_by_the_original_verifier(monkeypatch):
    # The review's reproducer: z <= 0.99985 at z = 1 misses by 1.5e-4, inside the
    # exclusion margin but beyond what the verifier accepts. The original optimum
    # is then -0.2, not the -0.3 the transformed point claims.
    original = _decimal_model()
    original.subject_to(original._variables[2] <= 0.99985)
    plan = aliases.prepare(original)
    assert plan is not None
    clock = [0.0]
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def solve(model, **options):
        clock[0] += 2.0
        return _result(_DECIMAL_OPTIMUM, status="feasible", objective=-0.1 - 0.2, bound=-0.5)

    judgement = aliases._judge(plan, original, solve(plan.model))
    assert (judgement.outcome, judgement.reason) == ("refuse", "original feasibility")
    result = _attempt(_entry(original, time_limit=1), solve)
    assert result.objective is None and result.x is None
    # z <= 0.99985 has values off its lattice within the margin: no bound transfers.
    assert not plan.transfers_bounds
    assert result.status == "time_limit" and result.bound is None


@pytest.mark.parametrize("past", [0.2, 1e-15])
def test_bound_past_the_kept_incumbent_is_dropped(monkeypatch, past):
    original = _decimal_model()
    clock = [0.0]
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def solve(model, **options):
        clock[0] = 2.0
        return _result(_DECIMAL_OPTIMUM, status="feasible", objective=-0.1 - 0.2, bound=-0.3 + past)

    result = _attempt(_entry(original, time_limit=1), solve)
    assert result.objective == pytest.approx(-0.3, abs=1e-15)
    assert result.bound is None and not result.bound_valid


def test_rounded_objective_is_published_with_the_original_objective(monkeypatch):
    import discopt.solver as solver

    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    model = _decimal_model()
    # The paid bound closes a 1e-3 absolute gap, so no fallback runs.
    result = solver.solve_model(
        model, time_limit=30, threads=1, max_nodes=100, abs_gap_tolerance=1e-3
    )
    assert result.solver_stats["binary_aliases/refused"] == "objective rounding"
    assert "binary_aliases/fallback" not in result.solver_stats
    assert result.status == "optimal" and result.gap_certified
    assert result.objective == pytest.approx(-0.3, abs=1e-12)
    point = {name: float(np.asarray(value)) for name, value in result.x.items()}
    assert point["z"] == point["w"] == 1 and point["x"] == point["y"]


def _straddling_model():
    model = dm.Model()
    x, y, z, w = [model.binary(name) for name in "xyzw"]
    model.subject_to(x == y)
    model.subject_to(z + w >= 1)
    model.minimize(-((x - y) ** 2) + 1.4 * z + 101.7 * w)
    return model


def test_merged_result_passes_the_published_certificate_check(monkeypatch):
    # The review's reproducer: the fallback certifies 101.7 against a bound of -1 at
    # a relative gap of 1.1; the kept 1.4 is better, but its gap is 2.4 / 1.4.
    import discopt.solver as solver

    rounded = float(np.nextafter(1.4, 2.0))

    def call(solve, entry, started, **changes):
        if "model" in changes:
            point = {"x": 0, "y": 0, "z": 1, "w": 0}
            return _result(point, status="feasible", objective=rounded, bound=-1.0)
        return _result({"x": 0, "y": 0, "z": 0, "w": 1}, objective=101.7, bound=-1.0)

    monkeypatch.setattr(aliases, "_call", call)
    result = solver.solve_model(
        _straddling_model(), time_limit=30, max_nodes=100, gap_tolerance=1.1, abs_gap_tolerance=0
    )
    assert result.solver_stats["binary_aliases/fallback"] == 1
    assert result.objective == pytest.approx(1.4) and result.bound == -1.0
    assert result.status == "feasible" and not result.gap_certified


@pytest.mark.parametrize("entry", ["direct", "public"])
@pytest.mark.parametrize("kind", ["endpoint", "strict"])
def test_environment_switch_uses_native_consumer_and_original_public_objective(
    monkeypatch, entry, kind
):
    import discopt.solver as solver
    from discopt._evaluator_cache import solution_state_fingerprint

    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    if kind == "endpoint":
        model, expected = _endpoint_model(), 0
    else:
        model = dm.Model()
        x, y = model.binary("x"), model.binary("y")
        model.maximize((x - y) ** 2 + 5)
        expected = 6
    objective = model._objective.expression
    rows = tuple(model._constraints)
    solve = (
        model.solve if entry == "public" else lambda **kwargs: solver.solve_model(model, **kwargs)
    )
    result = solve(time_limit=30, deterministic=True, threads=1, max_nodes=100)
    assert result.status == "optimal"
    # An accepted strict result publishes its paid bound; the endpoint case's
    # paid bound misses the gap at a zero optimum, and the fallback closes it.
    paid = _paid(model, expected) if kind == "strict" else expected
    assert result.objective == expected and result.bound == paid
    assert result.bound_valid and result.gap_certified
    assert result.solver_stats["binary_aliases/activated"] == 1
    assert result.solver_stats["binary_aliases/kind"] == kind
    assert "binary_aliases/rejected" not in result.solver_stats
    assert result.x is not None
    point = {name: float(np.asarray(value).item()) for name, value in result.x.items()}
    assert _feasible(model, point)
    assert _value(objective, point) == expected
    assert model._objective.expression is objective
    assert len(model._constraints) == len(rows)
    assert all(actual is expected_row for actual, expected_row in zip(model._constraints, rows))
    if getattr(result, "_problem_fingerprint", None) is not None:
        assert result._problem_fingerprint == solution_state_fingerprint(model)


def test_unexpected_preparation_error_leaves_the_ordinary_solve(monkeypatch, caplog):
    import discopt.solver as solver

    def broken(*args, **kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(aliases, "_prepare", broken)
    entry = _entry(_endpoint_model())
    unchanged = dict(entry)
    with caplog.at_level(logging.DEBUG, logger=aliases.__name__):
        assert _attempt(entry, _no_solve) is None
    assert "preparation failed" in caplog.text
    assert entry == unchanged
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    result = solver.solve_model(_endpoint_model(), time_limit=30, threads=1, max_nodes=100)
    assert result.status == "optimal" and result.objective == 0


def test_a_nested_solve_moved_to_the_deep_recursion_worker_stays_nested(monkeypatch, request):
    import threading

    import discopt.solver as solver
    from discopt import debug

    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    # Every model counts as deep, so each outer solve moves to the worker thread.
    monkeypatch.setattr(solver, "_DEEP_SOLVE_DEPTH_GATE", -1)
    # Below the 4000 frames a deep solve asks for, whatever earlier tests set.
    limit = sys.getrecursionlimit()
    request.addfinalizer(lambda: sys.setrecursionlimit(limit))
    sys.setrecursionlimit(2000)
    requested, seen = solver._binary_aliases_requested, []

    def spy():
        answer = requested()
        seen.append((threading.current_thread().name, answer))
        return answer

    monkeypatch.setattr(solver, "_binary_aliases_requested", spy)
    options = {"time_limit": 30, "threads": 1, "max_nodes": 100}
    nested = debug.outermost_solve(lambda: solver.solve_model(_endpoint_model(), **options))
    assert nested().objective == 0
    assert seen == [("convexity-classify", False)]
    seen.clear()
    # The outermost solve still tries on the worker; its transformed solve is nested.
    result = solver.solve_model(_endpoint_model(), **options)
    assert result.objective == 0 and result.solver_stats["binary_aliases/activated"] == 1
    assert seen[0] == ("convexity-classify", True)
    assert seen[1:] and not any(answer for _, answer in seen[1:])


def test_switch_off_leaves_the_worker_depth_as_the_baseline_has_it(monkeypatch, request):
    # With the switch off, a nested solve moved to a fresh worker thread starts at
    # that thread's own depth, as in the baseline: depth 1, debug checkpoints on.
    import threading

    import discopt.solver as solver
    from discopt import debug

    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    monkeypatch.setattr(solver, "_DEEP_SOLVE_DEPTH_GATE", -1)
    limit = sys.getrecursionlimit()
    request.addfinalizer(lambda: sys.setrecursionlimit(limit))
    sys.setrecursionlimit(2000)
    requested, seen = solver._binary_aliases_requested, []

    def spy():
        seen.append((threading.current_thread().name, debug.solve_depth(), debug._suppressed()))
        return requested()

    monkeypatch.setattr(solver, "_binary_aliases_requested", spy)
    options = {"time_limit": 30, "threads": 1, "max_nodes": 100}
    nested = debug.outermost_solve(lambda: solver.solve_model(_endpoint_model(), **options))
    assert nested().objective == 0
    assert seen == [("convexity-classify", 1, False)]


def test_merged_pair_never_publishes_a_bound_past_its_incumbent(monkeypatch):
    # The review's reproducer: the route merge tolerates the fallback's bound
    # -0.29999999999999905 against the kept incumbent -0.30000000000000004.
    import discopt.solver as solver


    def call(solve, entry, started, **changes):
        if "model" in changes:
            return _result(_DECIMAL_OPTIMUM, status="feasible", objective=-0.1 - 0.2, bound=-0.5)
        point = {"x": 0, "y": 0, "z": 0, "w": 1}
        return _result(point, status="feasible", objective=-0.2, bound=-0.29999999999999905)

    monkeypatch.setattr(aliases, "_call", call)
    result = solver.solve_model(_decimal_model(), time_limit=30, max_nodes=100)
    assert result.objective == pytest.approx(-0.3, abs=1e-15)
    assert result.bound is None and not result.bound_valid and not result.gap_certified
    assert result.status == "feasible"


@pytest.mark.parametrize("winner", ["kept", "fallback"])
def test_work_counters_are_the_sum_of_both_solves(winner):
    original = _decimal_model()
    better, worse = (
        {"objective": -0.1 - 0.2, "point": _DECIMAL_OPTIMUM},
        {
            "objective": -0.2,
            "point": {"x": 0, "y": 0, "z": 0, "w": 1},
        },
    )

    def solve(model, **options):
        transformed = model is not original
        side = better if transformed == (winner == "kept") else worse
        # Off by 1e-9, the transformed result is refused, so the fallback runs.
        reported = side["objective"] - (1e-9 if transformed else 0.0)
        result = _result(
            side["point"],
            status="time_limit",
            objective=reported,
            bound=-0.5,
            nodes=3 if transformed else 2,
        )
        result.mip_count = 1 if transformed else 4
        result.solver_stats = {"lp/iters": 10.0 if transformed else 20.0}
        return result

    result = _attempt(_entry(original), solve)
    assert result.solver_stats["binary_aliases/fallback"] == 1
    # Whichever solve found it, the better incumbent is published.
    assert result.objective == pytest.approx(-0.3, abs=1e-15)
    assert result.node_count == 5
    assert result.mip_count == 5
    assert result.solver_stats["lp/iters"] == 30.0
    assert result.status == "time_limit"


def test_integrality_radius_covers_the_verifiers_accepted_boundary():
    # The verifier compares |x - round(x)| with the binary64 1e-5, which lies above
    # 1/100000, and accepts a binary coordinate at exactly that value near zero.
    # Every margin and payment uses the radius, so it must reach that point.
    from discopt.validation.feasibility import verify_point

    model = dm.Model()
    x = model.binary("x")
    model.minimize(x)
    assert verify_point(model, np.array([1e-5])).ok
    assert not verify_point(model, np.array([np.nextafter(1e-5, 1.0)])).ok
    assert Fraction(1e-5) > Fraction(1, 100_000)
    assert aliases._INTEGRALITY_TOLERANCE >= Fraction(1e-5)


def test_float32_evaluation_refuses_the_attempt_end_to_end(tmp_path):
    # The exact polynomial is 100 + z, but JAX in float32 prices x = y = 1 at 99.
    # The payments assume binary64, so the attempt must not run: before the guard
    # it fixed z = 0 and published a bound near 100 as optimal.
    import json
    import os
    import subprocess

    code = """
import json
import discopt.modeling as dm
m = dm.Model()
x, y, z = m.binary("x"), m.binary("y"), m.binary("z")
m.minimize(100 + ((((2**24 + x) - 2**24) - x) * y + z))
r = m.solve(time_limit=30)
print(json.dumps(sorted(k for k in (r.solver_stats or {}) if k.startswith("binary_aliases/"))))
"""
    package_root = os.path.dirname(os.path.dirname(os.path.dirname(aliases.__file__)))
    env = dict(
        os.environ,
        DISCOPT_BINARY_ALIASES="1",
        DISCOPT_NLP_EVAL="jax",
        JAX_ENABLE_X64="0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(filter(None, [package_root, os.environ.get("PYTHONPATH")])),
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []


def _strict_optimum(model):
    names = [var.name for var in model._variables]
    bits, value = min(_truth_table(model).items(), key=lambda item: item[1])
    return dict(zip(names, bits)), float(value)


def test_binary64_is_checked_again_before_publication(monkeypatch):
    # The transformed solve may load JAX or switch its precision; the paid bound
    # is then withdrawn and the ordinary solve runs.
    from discopt._relax import binary64

    original = _strict_model()
    point, value = _strict_optimum(original)
    calls = []
    problem = {"reason": None}
    monkeypatch.setattr(binary64, "problem", lambda model=None: problem["reason"])

    def solve(model, **options):
        calls.append(model)
        if model is not original:
            problem["reason"] = "evaluator is not binary64"
        return _result(point, objective=value, bound=value)

    result = _attempt(_entry(original, gap_tolerance=1e-2), solve)
    assert len(calls) == 2 and calls[1] is original
    assert result.solver_stats["binary_aliases/withheld"] == "evaluator is not binary64"
    assert "binary_aliases/refused" not in result.solver_stats
    assert result.solver_stats["binary_aliases/fallback"] == 1


def test_a_previous_point_past_the_paid_bound_withdraws_it():
    # A repeated solve of an unchanged model checks the last solve's point, which
    # is a possible incumbent whether or not it is feasible, against the paid bound.
    # A loose gap lets the paid bound certify with either transfer payment.
    model = _strict_model()
    first = model.solve(time_limit=30, gap_tolerance=1e-2)
    assert "binary_aliases/fallback" not in first.solver_stats
    assert model._last_solve_result is first
    first.x = {**first.x, "a": np.array(-5.0)}
    second = model.solve(time_limit=30, gap_tolerance=1e-2)
    assert second.solver_stats["binary_aliases/withheld"] == "known point past the paid bound"
    assert second.solver_stats["binary_aliases/fallback"] == 1


@pytest.mark.parametrize("fallback_bound", [None, 9.0])
def test_an_evaluator_cached_by_the_fallback_withdraws_the_kept_bound(monkeypatch, fallback_bound):
    # The ordinary fallback builds a JAX evaluator on the original. A bound kept
    # from the transformed solve is then withdrawn before the merge; a bound the
    # fallback proved itself stays.
    from discopt._relax import binary64
    from discopt._tape_nlp_evaluator import make_evaluator

    monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    original = _strict_model()
    calls = []

    def solve(model, **options):
        calls.append(model)
        if model is not original:
            # A near-binary point: refused, with a payable bound kept.
            point, value = _strict_optimum(original)
            point["a"] = 1e-7
            return _result(point, status="node_limit", objective=value, bound=10, nodes=1)
        assert binary64.problem(original) is None
        make_evaluator(original)
        return _result(None, status="node_limit", objective=None, bound=fallback_bound, nodes=1)

    result = _attempt(_entry(original, max_nodes=10), solve)
    assert len(calls) == 2 and calls[1] is original
    assert result.solver_stats["binary_aliases/refused"] == "nonbinary point"
    assert result.solver_stats["binary_aliases/fallback"] == 1
    assert (
        result.solver_stats["binary_aliases/withheld"] == "cached evaluator of unverified precision"
    )
    assert result.bound == fallback_bound and result.root_bound is None


def test_the_fallback_root_bound_replaces_a_withdrawn_one_under_the_kept_incumbent(
    monkeypatch,
):
    # min 13 + x - y with x = y. The transformed solve finds 13 with a root bound of
    # 12, but its paid bound no longer closes the gap. The fallback caches a JAX
    # evaluator, which withdraws both kept bounds, and proves 11 with a root bound
    # of 10. The kept incumbent wins; the fallback's root bound and root time stay,
    # with the root gap taken against 13.
    from discopt._tape_nlp_evaluator import make_evaluator

    monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    original = dm.Model()
    x, y = original.binary("x"), original.binary("y")
    original.subject_to(x == y)
    original.minimize(13 + x - y)
    fallbacks = []

    def solve(model, **options):
        if model is not original:
            result = _result({v.name: 0 for v in model._variables}, objective=13, bound=13)
            result.root_bound, result.root_time = 12.0, 0.1
            return result
        make_evaluator(original)
        result = _result(None, status="node_limit", objective=None, bound=11.0, nodes=1)
        result.root_bound, result.root_time = 10.0, 0.2
        fallbacks.append(result)
        return result

    result = _attempt(_entry(original, gap_tolerance=1e-9), solve, abs_gap_tolerance=1e-9)
    assert len(fallbacks) == 1
    assert result.solver_stats["binary_aliases/refused"] == "paid bound does not close the gap"
    assert (
        result.solver_stats["binary_aliases/withheld"] == "cached evaluator of unverified precision"
    )
    assert (result.objective, result.bound) == (13, 11.0)
    assert result.root_bound == 10.0 and result.root_gap == pytest.approx(3 / 13)
    assert result.root_time == fallbacks[0].root_time


def test_the_check_after_the_fallback_counts_as_gate_time(monkeypatch):
    # Each solve takes one second and the recheck of the kept bounds a quarter: the
    # marker reports the recheck, the result the whole attempt.
    original = _decimal_model()
    clock, marked = [0.0], []
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(aliases, "feature_marker", lambda name, **marker: marked.append(marker))
    withhold = aliases._withhold_bounds

    def recheck(*args, register=True):
        if not register:
            clock[0] += 0.25
        return withhold(*args, register=register)

    monkeypatch.setattr(aliases, "_withhold_bounds", recheck)

    def solve(model, **options):
        clock[0] += 1.0
        if model is not original:
            return _result(_DECIMAL_OPTIMUM, status="feasible", objective=-0.1 - 0.2, bound=-0.5)
        return _result(None, status="node_limit", objective=None, bound=None, nodes=1)

    result = _attempt(_entry(original), solve)
    assert result.solver_stats["binary_aliases/fallback"] == 1
    assert result.wall_time == pytest.approx(2.25)
    assert len(marked) == 1 and marked[0]["seconds"] == pytest.approx(0.25)


def test_a_withdrawn_uncertified_bound_leaves_the_remaining_budget_to_the_fallback(
    monkeypatch,
):
    # A repeated solve prices the last solve's point with a JAX evaluator, which
    # caches it on the model and withdraws the paid bound. The transformed solve
    # used one node of ten, so the ordinary solve runs on the other nine.
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "tape")
    original = _strict_model()
    assert original.solve(time_limit=30).status == "optimal"
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "1")
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    calls = []

    def solve(model, **options):
        calls.append((model, options["max_nodes"]))
        if model is not original:
            return _result(None, status="node_limit", objective=None, bound=10, nodes=1)
        return _result(None, status="node_limit", objective=None, bound=None, nodes=9)

    result = _attempt(_entry(original, max_nodes=10), solve)
    assert len(calls) == 2 and calls[1] == (original, 9)
    assert (
        result.solver_stats["binary_aliases/withheld"] == "cached evaluator of unverified precision"
    )
    assert "binary_aliases/refused" not in result.solver_stats
    assert result.solver_stats["binary_aliases/fallback"] == 1
    assert result.bound is None and result.node_count == 10


def test_published_bounds_are_registered_for_the_final_incumbent_check(monkeypatch):
    from discopt.solvers import _publication

    recorded = []
    record = _publication.record_feature_bound

    def spy(name, bound, model):
        recorded.append((name, bound))
        return record(name, bound, model)

    monkeypatch.setattr(_publication, "record_feature_bound", spy)
    result = _strict_model().solve(time_limit=30, gap_tolerance=1e-2)
    assert result.bound_valid and "binary_aliases/fallback" not in result.solver_stats
    assert ("binary-aliases", result.bound) in recorded
    # The root bound is registered too.
    model = _strict_model()
    point, value = _strict_optimum(model)
    paid = _result(point, objective=value, bound=value)
    paid.root_bound = value - 1
    recorded.clear()
    _publication.open_feature_bounds(model)
    try:
        assert aliases._withhold_bounds(paid, model, []) is None
    finally:
        _publication.close_feature_bounds(model)
    assert recorded == [("binary-aliases", value), ("binary-aliases", value - 1)]
    # Outside an open record nothing is registered, and the bounds are withdrawn.
    # An empty context has no record, even one another test left open.
    orphan = _result(point, objective=value, bound=value)
    orphan.root_bound = value
    withheld = contextvars.Context().run(aliases._withhold_bounds, orphan, model, [])
    assert withheld == "bound not registered"
    assert orphan.bound is None and not orphan.bound_valid and orphan.root_bound is None
    assert not orphan.gap_certified and orphan.status == "feasible"


def test_strict_dominance_must_exceed_the_objective_integrality_shift():
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    # Fixing x = 0 improves F by 1e-3 on the exact cube, but a point within
    # the integrality tolerance moves F by up to 2e-5 * 1e4.
    model.minimize(1e-3 * x + 1e4 * x * y)
    poly = {(0,): Fraction(1, 1000), (0, 1): Fraction(10_000)}
    budget = aliases._Budget(time.perf_counter(), 60.0)
    assert aliases._strict_relations(poly, 2, {}, budget) == [(0, None, 0)]
    assert aliases._strict_relations(poly, 2, {}, budget, Fraction(1, 1000)) == []
    assert aliases.prepare(model) is None
    # A margin above the shift still reduces.
    model.minimize(10 * x + 1e4 * x * y)
    plan = aliases.prepare(model)
    assert plan is not None and plan.kind == "strict"


def test_strict_reductions_are_exact_at_the_shift_on_both_paths():
    budget = aliases._Budget(time.perf_counter(), 60.0)
    # Bond: F = 5x + 5y - 10xy; a misaligned point is worse by exactly 5.
    bond = {(0,): Fraction(5), (1,): Fraction(5), (0, 1): Fraction(-10)}
    assert aliases._strict_relations(bond, 2, {}, budget, Fraction(5) - Fraction(1, 10**9))
    assert not aliases._strict_relations(bond, 2, {}, budget, Fraction(5))
    # Field with a fractional scale: F = x/3 + 1e4 xy improves by exactly 1/3.
    field = {(0,): Fraction(1, 3), (0, 1): Fraction(10_000)}
    assert aliases._strict_relations(field, 2, {}, budget, Fraction(1, 3) - Fraction(1, 10**12))
    assert not aliases._strict_relations(field, 2, {}, budget, Fraction(1, 3))


def _spin_value(poly, spins):
    """The polynomial at x = (1 + z) / 2, exactly, for real spins z."""
    total = Fraction(0)
    for key, value in poly.items():
        for i in key:
            value *= (1 + spins[i]) / 2
        total += value
    return total


def _keeps(relations, bits):
    return all(bits[i] == (bit if j is None else bits[j] ^ bit) for i, j, bit in relations)


def _magnitudes_keep_an_optimum(poly, n, relations, eps, samples):
    """Whether, at each magnitude vector, a sign vector keeping the relations is optimal.

    The magnitudes are the corners of [1 - 2*eps, 1 + 2*eps]**n and ``samples``.
    Returns the number of magnitude vectors checked, or None at the first failure.
    """
    low, high = 1 - 2 * eps, 1 + 2 * eps
    checked = 0
    for magnitudes in [*product((low, high), repeat=n), *samples]:
        values = {
            signs: _spin_value(poly, [s * m for s, m in zip(signs, magnitudes)])
            for signs in product((-1, 1), repeat=n)
        }
        kept = min(
            value
            for signs, value in values.items()
            if _keeps(relations, [(1 + s) // 2 for s in signs])
        )
        if kept > min(values.values()):
            return None
        checked += 1
    return checked


@pytest.mark.parametrize("eps", [Fraction(1, 40), Fraction(1, 20)])
def test_per_test_margin_keeps_an_optimum_at_every_magnitude(eps):
    # A point within eps of a bit has spins of magnitude in [1 - 2 eps, 1 + 2 eps].
    # For each magnitude vector, some sign vector that keeps every relation must
    # be optimal. The nominal tests (eps = 0) fail this on some of the same
    # models, which shows the check can fail.
    import random

    rng = random.Random(20261127)
    low, high = 1 - 2 * eps, 1 + 2 * eps
    widened_checks = nominal_failures = 0
    for _ in range(150):
        n = rng.randint(2, 4)
        poly = {(i,): Fraction(rng.randint(-30, 30)) for i in range(n) if rng.random() < 0.8}
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.7:
                    poly[(i, j)] = Fraction(rng.choice([rng.randint(-3, 3), rng.randint(-60, 60)]))
        samples = [
            tuple(low + (high - low) * Fraction(rng.randint(1, 7), 8) for _ in range(n))
            for _ in range(4)
        ]
        budget = aliases._Budget(time.perf_counter(), 60.0)
        widened = aliases._strict_relations(poly, n, {}, budget, eps=eps)
        if widened:
            checked = _magnitudes_keep_an_optimum(poly, n, widened, eps, samples)
            assert checked is not None, (poly, widened)
            widened_checks += checked
        nominal = aliases._strict_relations(poly, n, {}, budget, eps=Fraction(0))
        if nominal and _magnitudes_keep_an_optimum(poly, n, nominal, eps, samples) is None:
            nominal_failures += 1
    assert widened_checks > 500
    assert nominal_failures > 0


def _local_margin_model(*, fixed=False, square=False):
    """Fixing x0 = 0 improves F by 1, far below the global margin of 1e6 * x1 * x2."""
    model = dm.Model()
    x0, x1, x2 = model.binary("x0"), model.binary("x1"), model.binary("x2")
    expression = x0 + 1e6 * x1 * x2
    if fixed:
        x3 = model.binary("x3")
        x3.lb = x3.ub = 1
        expression = expression + x3
    if square:
        x3 = model.binary("x3")
        expression = expression + x3 * x3
    model.minimize(expression)
    return model


def test_per_test_margin_admits_a_relation_the_global_margin_refuses():
    poly = {(0,): Fraction(1), (1, 2): Fraction(10**6)}
    owned_size = []
    model = _local_margin_model()
    owned = {id(var): i for i, var in enumerate(model._variables)}
    budget = aliases._Budget(time.perf_counter(), 60.0)
    aliases._polynomial(model._objective.expression, owned, budget, size=owned_size)
    shift = aliases._dominance_shift(owned_size[0])
    assert shift > 1
    assert aliases._strict_relations(poly, 3, {}, budget, shift) == []
    eps = aliases._INTEGRALITY_TOLERANCE
    assert aliases._strict_relations(poly, 3, {}, budget, eps=eps) == [(0, None, 0)]
    plan = aliases.prepare(model)
    assert plan is not None and plan.kind == "strict"
    assert plan.relations == [(0, None, 0)]


@pytest.mark.parametrize("variant", ["fixed", "square"])
def test_a_fixed_coordinate_or_repeated_factor_keeps_the_global_margin(variant):
    # A substituted declared bit hides contributions that move off the bit, and a
    # repeated factor makes the source differ from its idempotent form off the
    # bits. Either keeps the global margin, which refuses x0 = 0 here.
    assert aliases.prepare(_local_margin_model(**{variant: True})) is None


def test_per_test_margin_is_strict_at_its_threshold():
    # eps = 1/20 gives delta = 21/100. Field: H0 = 2*21 + 79 = 121 and
    # (121 - 79) * 100 == 21 * (121 + 79). Bond: H0 = H1 = -79 against
    # |q| = 121, with (121 - 79) * 100 == 21 * (79 + 121).
    budget = aliases._Budget(time.perf_counter(), 60.0)
    eps = Fraction(1, 20)
    field = {(0,): Fraction(21), (0, 1): Fraction(79)}
    assert aliases._strict_relations(field, 2, {}, budget, eps=eps) == []
    field[(0,)] = Fraction(22)
    assert aliases._strict_relations(field, 2, {}, budget, eps=eps) == [(0, None, 0)]
    bond = {(0,): Fraction(21), (1,): Fraction(21), (0, 1): Fraction(-121)}
    assert aliases._strict_relations(bond, 2, {}, budget, eps=eps) == []
    bond[(0,)] = Fraction(22)
    assert aliases._strict_relations(bond, 2, {}, budget, eps=eps)[0] == (0, 1, 0)


def test_a_cancelled_edge_keeps_its_weight():
    # The bond x0 = x1 cancels the edges 0-2 and 1-2 into a nominal zero, and
    # x1 = 1 is fixed next. At magnitudes (0.9, 1.1) the edges' sum is not zero:
    # with x0 = x1 = 1 it pulls x2 to 1 against its field. Without the edge's
    # weight, x2 = 0 would be fixed and every minimizer lost.
    budget = aliases._Budget(time.perf_counter(), 60.0)
    eps = Fraction(1, 20)
    poly = {
        (0,): Fraction(440),
        (1,): Fraction(460),
        (2,): Fraction(1),
        (0, 1): Fraction(-1000),
        (0, 2): Fraction(20),
        (1, 2): Fraction(-20),
    }
    relations = aliases._strict_relations(poly, 3, {}, budget, eps=eps)
    assert relations == [(0, 1, 0), (1, None, 1)]
    magnitudes = (Fraction(9, 10), Fraction(11, 10), Fraction(1))
    values = {
        signs: _spin_value(poly, [s * m for s, m in zip(signs, magnitudes)])
        for signs in product((-1, 1), repeat=3)
    }
    best = min(values.values())
    assert all(signs[2] == 1 for signs, value in values.items() if value == best)
    assert _magnitudes_keep_an_optimum(poly, 3, relations, eps, []) is not None


def test_a_cancelled_edge_stays_in_the_adjacency():
    # The bond x0 = x1 cancels the edges 0-2 and 1-2 into a nominal zero. Removing
    # that zero edge from the adjacency loses its weight after the next alias,
    # and at magnitudes (0.9, 1.1, 1, 1) the best kept value becomes -49, not -50.
    budget = aliases._Budget(time.perf_counter(), 60.0)
    eps = Fraction(1, 20)
    poly = {
        (0,): Fraction(490),
        (1,): Fraction(460),
        (2,): Fraction(150),
        (3,): Fraction(151),
        (0, 1): Fraction(-1000),
        (0, 2): Fraction(20),
        (1, 2): Fraction(-20),
        (2, 3): Fraction(-300),
    }
    relations = aliases._strict_relations(poly, 4, {}, budget, eps=eps)
    assert relations
    magnitudes = (Fraction(9, 10), Fraction(11, 10), Fraction(1), Fraction(1))
    assert _magnitudes_keep_an_optimum(poly, 4, relations, eps, [magnitudes]) is not None


def test_the_widening_comparison_respects_the_size_limit():
    # The scaled comparison products are numbers too: a field of 2**491 times the
    # widening's denominator exceeds 512 bits, so the kernel refuses.
    budget = aliases._Budget(time.perf_counter(), 60.0)
    eps = aliases._INTEGRALITY_TOLERANCE
    with pytest.raises(aliases._Refusal, match="coefficient size"):
        aliases._strict_relations({(0,): Fraction(2**490)}, 1, {}, budget, eps=eps)
    assert aliases._strict_relations({(0,): Fraction(2**300)}, 1, {}, budget, eps=eps) == [
        (0, None, 0)
    ]


def _raw_price(model, point):
    """The native price of an accepted point as given, not at its rounding."""
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.validation.feasibility import verify_point

    point = np.asarray(point, dtype=float)
    assert verify_point(model, point).ok
    return float(make_evaluator(model.clone()).evaluate_objective(point))


def test_the_transfer_pays_a_repeated_factor_at_an_accepted_point():
    # -x*x fixes x = 1. At the accepted x = 1 + 2**-17 the source prices
    # -(1 + 2**-17)**2, below what the idempotent form's slope term pays.
    model = dm.Model()
    x = model.binary("x")
    model.minimize(-x * x)
    plan = aliases.prepare(model)
    assert plan is not None and plan.relations == [(0, None, 1)]
    assert aliases._payer(plan, model)(-1.0) <= _raw_price(model, [1 + 2**-17])


def test_the_transfer_pays_the_pair_term_at_an_accepted_point():
    # With x = y = 1 declared, the plan fixes z = 1. At x = y = z just below
    # 1 + 1e-5 the product (x - 1)*(y - 1) moves the price by eps**2 beyond
    # the slope term.
    model = dm.Model()
    x, y, z = model.binary("x"), model.binary("y"), model.binary("z")
    x.lb = y.lb = 1
    model.minimize(-z - (x - 1) * (y - 1))
    plan = aliases.prepare(model)
    assert plan is not None and (2, None, 1) in plan.relations
    near = np.nextafter(1 + 1e-5, 1.0)
    assert aliases._payer(plan, model)(-1.0) <= _raw_price(model, [near, near, near])


def test_paid_bound_covers_the_tolerance_box_at_a_large_tolerance(monkeypatch):
    # At eps = 1/20 the allowance no longer absorbs an error of the kernel. The
    # nominal tests also fix x2 = 0 here, and the paid bound then lies above the
    # price of a point within eps of a binary point.
    eps = Fraction(1, 20)
    monkeypatch.setattr(aliases, "_INTEGRALITY_TOLERANCE", eps)
    model = dm.Model()
    x0, x1, x2 = model.binary("x0"), model.binary("x1"), model.binary("x2")
    model.minimize(-16 * x1 + x2 + 31 * x0 * x1 + 56 * x0 * x2)
    plan = aliases.prepare(model)
    assert plan is not None and plan.kind == "strict" and plan.relations
    names = [var.name for var in model._variables]
    source = model._objective.expression
    optimum = min(
        _value(source, dict(zip(names, bits)))
        for bits in product((0, 1), repeat=3)
        if _keeps(plan.relations, bits)
    )
    assert float(optimum) == optimum
    extreme = min(
        _value(source, {name: bit + sign * eps for name, bit, sign in zip(names, bits, signs)})
        for bits in product((0, 1), repeat=3)
        for signs in product((-1, 1), repeat=3)
    )
    assert Fraction(aliases._payer(plan, model)(float(optimum))) <= extreme


@pytest.mark.parametrize(
    "build", [_strict_model, lambda: _strict_model(maximize=True), _local_margin_model]
)
def test_paid_bound_lies_below_every_accepted_point(build):
    # With the per-test margin, the private optimum, paid, must lie below
    # (above, for a maximization) the source at every point within the
    # integrality tolerance of any binary point, including points whose
    # rounding breaks a relation. These sources are multilinear, so the
    # corners of each tolerance box attain its extremes.
    model = build()
    plan = aliases.prepare(model)
    assert plan is not None and plan.kind == "strict" and plan.relations
    names = [var.name for var in model._variables]
    eps = aliases._INTEGRALITY_TOLERANCE
    maximize = model._objective.sense.value == "maximize"
    pick = max if maximize else min
    source = model._objective.expression
    kept = [
        _value(source, dict(zip(names, bits)))
        for bits in product((0, 1), repeat=len(names))
        if _keeps(plan.relations, bits)
    ]
    optimum = pick(kept)
    assert float(optimum) == optimum
    extreme = pick(
        _value(source, {name: bit + sign * eps for name, bit, sign in zip(names, bits, signs)})
        for bits in product((0, 1), repeat=len(names))
        for signs in product((-1, 1), repeat=len(names))
    )
    paid = Fraction(aliases._payer(plan, model)(float(optimum)))
    assert paid >= extreme if maximize else paid <= extreme
    assert extreme != optimum


def test_objective_degree_above_the_movement_bound_refuses():
    model = dm.Model()
    x = model.binary("x")
    t = x
    for _ in range(7):
        t = t * t  # degree 128, equal to x on the cube
    model.minimize(-t + 26 * x)
    assert aliases.prepare(model) is None


def test_a_constant_offset_does_not_count_as_integrality_movement():
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    model.minimize(2**20 + x + x * y)
    plan = aliases.prepare(model)
    assert plan is not None and plan.kind == "strict"


@pytest.mark.parametrize("maximize", [False, True])
def test_the_transferred_bound_pays_points_near_kept_bits(maximize):
    from discopt._tape_nlp_evaluator import make_evaluator

    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    f = 1e8 * x - x * y
    model.maximize(-f) if maximize else model.minimize(f)
    plan = aliases.prepare(model)
    assert plan is not None and plan.relations == [(0, None, 0)]
    # Within the integrality tolerance of the kept bits (0, 0): priced at -50.
    near = np.array([-5e-7, 0.0])
    value = float(make_evaluator(model.clone()).evaluate_objective(near))
    value = -value if maximize else value
    assert value == pytest.approx(50.0 if maximize else -50.0)

    def solve(**options):
        if options["model"] is not model:
            return _result({"x": 0, "y": 0}, objective=0.0, bound=0.0)
        return _result(status="time_limit", objective=None, bound=None)

    result = _attempt(_entry(model), solve)
    # The private optimum 0 is published only with its paid bound.
    assert result.objective == 0 and result.bound_valid
    assert result.bound >= value if maximize else result.bound <= value
    assert result.bound == _paid(model, 0.0)


def test_private_infeasibility_falls_back_to_the_ordinary_solve(monkeypatch):
    from discopt.validation.feasibility import verify_point

    original = _endpoint_model()
    calls = []

    def solve(model, **options):
        calls.append(model)
        if model is not original:
            return _result(status="infeasible", objective=None, bound=None)
        return _result({"x": 0, "y": 0}, objective=0.0, bound=0.0)

    result = _attempt(_entry(original), solve)
    assert len(calls) == 2 and calls[1] is original
    assert result.solver_stats["binary_aliases/refused"] == "infeasibility is not transferred"
    assert result.status != "infeasible"
    # The review's model: (1, 1) misses its row by 5e-5 and is still accepted.
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    model.subject_to(x == y)
    model.subject_to(1e6 * (x + y) >= 2e6 + 5e-5)
    model.minimize(x - y)
    assert verify_point(model, np.array([1.0, 1.0]), with_objective=True).ok


@pytest.mark.parametrize("past", [None, 0.2])
def test_the_reported_root_bound_is_paid_too(monkeypatch, past):
    original = _decimal_model()
    clock = [0.0]
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def solve(model, **options):
        clock[0] = 2.0
        bound = -0.5 if past is None else -0.3 + past
        result = _result(_DECIMAL_OPTIMUM, status="feasible", objective=-0.1 - 0.2, bound=bound)
        result.root_bound = -0.5
        return result

    result = _attempt(_entry(original, time_limit=1), solve)
    # Kept or dropped, the main bound never leaves the root bound unpaid.
    assert result.root_bound == _paid(original, -0.5)
    # SolveResult's root-gap formula: |objective - root_bound| / max(1, |objective|).
    assert result.root_gap == pytest.approx(
        abs(result.objective - result.root_bound) / max(1.0, abs(result.objective))
    )


def test_a_root_bound_past_the_incumbent_is_dropped():
    original = _endpoint_model()

    def solve(**options):
        result = _result({"x": 0, "y": 0}, objective=0.0, bound=0.0)
        result.root_bound = 1.0
        return result

    result = _attempt(_entry(original), solve, 1e-3)
    assert result.objective == 0 and result.root_bound is None and result.root_gap is None


def test_an_endpoint_row_with_values_inside_its_margin_withholds_the_bound():
    from discopt.validation.feasibility import verify_point

    # The review's model: (1, 1, 0) misses the second row by 5e-5, inside the
    # tolerances, and prices at -1; the private optimum 0 excludes it.
    model = dm.Model()
    x, y, z = model.binary("x"), model.binary("y"), model.binary("z")
    model.subject_to(x == y)
    model.subject_to(1e6 * (x + y) <= 2e6 - 5e-5)
    model.subject_to(z <= 0.5)
    model.minimize(-y - 10 * z)
    accepted = verify_point(model, np.array([1.0, 1.0, 0.0]), with_objective=True)
    assert accepted.ok and accepted.objective == -1
    plan = aliases.prepare(model)
    assert plan is not None and plan.kind == "endpoint" and not plan.transfers_bounds

    def solve(**options):
        if options["model"] is not model:
            return _result({"x": 0, "y": 0, "z": 0}, objective=0.0, bound=0.0)
        return _result(status="time_limit", objective=None, bound=None)

    result = _attempt(_entry(model), solve, 1e-3)
    assert result.bound is None or result.bound <= accepted.objective
    assert not result.gap_certified
    # Integer rows keep the transfer.
    assert aliases.prepare(_endpoint_model()).transfers_bounds


def test_a_root_only_bound_is_paid_at_a_budget_exit():
    original = _endpoint_model()

    def solve(**options):
        result = _result(status="unknown", objective=None, bound=None, nodes=10)
        result.root_bound = -1.0
        return result

    result = _attempt(_entry(original, max_nodes=10), solve)
    assert result.root_bound == _paid(original, -1.0)


def test_a_source_whose_intermediates_leave_the_safe_range_refuses():
    model = dm.Model()
    x = model.binary("x")
    s = 2.0**511 * x + 2.0**511 * x + 2.0**511 * x
    model.minimize(-0.0625 * ((s * s) * 2.0**-511))
    assert aliases.prepare(model) is None
