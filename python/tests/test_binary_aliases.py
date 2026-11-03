"""Binary aliases preserve their proved points and the original result authority."""

import builtins
import functools
import inspect
import time
import warnings
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    ObjectiveSense,
    SolveResult,
    UnaryOp,
    Variable,
)
from discopt.solvers import binary_aliases as aliases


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


@pytest.fixture
def exact_public_evaluator(monkeypatch):
    """Keep unit tests independent of a native NLP build, but use its public hook."""
    from discopt import _affine_evaluator

    def make(model):
        names = [var.name for var in model._variables]
        sign = -1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1
        return SimpleNamespace(
            _negate=sign < 0,
            evaluate_objective=lambda point: (
                sign * float(_value(model._objective.expression, dict(zip(names, point))))
            ),
        )

    monkeypatch.setattr(_affine_evaluator, "post_solve_evaluator", make)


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


def test_a_decimal_side_row_within_tolerance_does_not_reject_the_point(exact_public_evaluator):
    # Exactly, 0.1 + 0.2 > 0.3 in binary64; the solver accepts u = v = 1.
    model = dm.Model()
    z, u, v = [model.binary(name) for name in "zuv"]
    model.subject_to(2 * z - u - v == 0)
    model.subject_to(0.1 * u + 0.2 * v <= 0.3)
    model.minimize((u - v) ** 2 - z)
    plan = aliases.prepare(model)
    assert plan is not None
    result = _result({"z": 1, "u": 1, "v": 1}, objective=-1.0, bound=-1.0)
    assert aliases._validate_result(plan, model, result) is None
    result = _result({"z": 1, "u": 1, "v": 1}, objective=-1.0, bound=-1.0)
    model.subject_to(0.1 * u + 0.2 * v <= 0.2)
    plan = aliases.prepare(model)
    assert aliases._validate_result(plan, model, result) == "original row"


@pytest.mark.parametrize("kind", ["endpoint", "rejected", "no_relation", "unsupported"])
def test_marker_line_reports_the_attempt_once(monkeypatch, capfd, kind):
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    if kind in ("endpoint", "rejected"):
        model, expected = _endpoint_model(), "applicable=1 acted=1"
        if kind == "rejected":
            # A rejected transformed result still changed the solve.
            monkeypatch.setattr(aliases, "_validate_result", lambda *args: "rejected by the test")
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
    assert aliases._validate_result(plan, model, result) == "incumbent coefficient size"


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


def test_preparation_expiry_delegates_once_to_original_zero_budget_validation(monkeypatch):
    original = _endpoint_model()
    clock, calls = [0.0], []
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def preparation(*args, **kwargs):
        clock[0] = 2.0
        return None

    monkeypatch.setattr(aliases, "_prepare", preparation)

    def ordinary(model, time_limit=60.0, max_nodes=100, incumbent_time_extension=0):
        calls.append((model, time_limit, max_nodes, incumbent_time_extension))
        return _result(status="time_limit", objective=None, bound=None)

    result = aliases.solve_with_binary_aliases(
        ordinary,
        (original,),
        {"time_limit": 1, "max_nodes": 10, "incumbent_time_extension": 20},
        clock[0],
    )
    assert calls == [(original, 0.0, 10, 0.0)]
    assert result.status == "time_limit" and result.objective is None
    assert result.solver_stats["binary_aliases/activated"] == 0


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
def test_exact_original_incumbent_is_validated_for_every_status(status, exact_public_evaluator):
    original = _endpoint_model()
    plan = aliases.prepare(original)
    result = _result({"x": 1, "y": 1}, status=status)
    assert aliases._validate_result(plan, original, result) is None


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
def test_scaled_alias_residual_or_incomplete_point_cannot_be_published(
    values, exact_public_evaluator
):
    original = _endpoint_model(scaled=True)
    plan = aliases.prepare(original)
    assert aliases._validate_result(plan, original, _result(values)) is not None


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
def test_finite_objective_without_a_point_is_an_incumbent_claim(status, exact_public_evaluator):
    original = _endpoint_model()
    plan = aliases.prepare(original)
    assert aliases._validate_result(plan, original, _result(status=status)) is not None


@pytest.mark.parametrize("status", ["time_limit", "node_limit", "iteration_limit", "unknown"])
def test_bound_only_exit_does_not_require_an_incumbent(status):
    original = _endpoint_model()
    plan = aliases.prepare(original)
    result = _result(status=status, objective=None, bound=-1)
    assert aliases._validate_result(plan, original, result) is None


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
    assert aliases._validate_result(plan, original, result) is not None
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
    assert aliases._validate_result(plan, original, _result({"x": 0, "y": 0})) is not None


def test_maximization_bound_is_checked_in_original_sense(exact_public_evaluator):
    original = _endpoint_model()
    original.maximize(original._objective.expression + 5)
    plan = aliases.prepare(original)
    good = _result({"x": 0, "y": 0}, objective=5, bound=5)
    bad = _result({"x": 0, "y": 0}, objective=5, bound=4)
    assert aliases._validate_result(plan, original, good) is None
    assert aliases._validate_result(plan, original, bad) is not None


@pytest.mark.parametrize("bound", [None, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("incumbent", [False, True])
def test_marked_valid_bound_must_exist_and_be_finite(bound, incumbent, exact_public_evaluator):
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
    assert aliases._validate_result(plan, original, result) is not None


@pytest.mark.parametrize(
    "point, objective",
    [
        ({"x": 0, "y": 0}, None),
        (None, 0),
        ({"x": 0, "y": 0}, 0),
    ],
)
def test_infeasible_exit_cannot_also_claim_an_incumbent(point, objective, exact_public_evaluator):
    original = _endpoint_model()
    plan = aliases.prepare(original)
    result = _result(point, status="infeasible", objective=objective, bound=None)
    assert aliases._validate_result(plan, original, result) is not None


def test_exact_binary_point_must_satisfy_original_side_rows(exact_public_evaluator):
    original = _endpoint_model()
    original.subject_to(original._variables[0] <= 0)
    plan = aliases.prepare(original)
    assert plan is not None
    assert aliases._validate_result(plan, original, _result({"x": 1, "y": 1})) is not None


def test_strict_point_must_satisfy_the_certified_relations(exact_public_evaluator):
    original = _strict_model()
    plan = aliases.prepare(original)
    point = {"a": 0, "b": 1, "c": 1, "d": 0}
    objective = float(_value(original._objective.expression, point))
    result = _result(point, objective=objective, bound=objective)
    assert aliases._validate_result(plan, original, result) is not None


def test_exact_binary_point_must_report_its_original_objective(exact_public_evaluator):
    original = _endpoint_model()
    original.minimize(original._variables[0] * original._variables[1] + 2)
    plan = aliases.prepare(original)
    assert plan is not None
    result = _result({"x": 1, "y": 1}, objective=2, bound=2)
    assert aliases._validate_result(plan, original, result) is not None


def test_exact_binary_point_must_respect_declared_fixed_domains(exact_public_evaluator):
    original = _endpoint_model()
    fixed = original.binary("fixed")
    fixed.lb = fixed.ub = 0
    original.minimize(original._objective.expression + fixed)
    plan = aliases.prepare(original)
    assert plan is not None
    result = _result({"x": 0, "y": 0, "fixed": 1}, objective=1, bound=1)
    assert aliases._validate_result(plan, original, result) is not None


def test_infeasibility_authority_depends_on_the_mathematical_variant():
    endpoint, strict = _endpoint_model(), _strict_model()
    infeasible = _result(status="infeasible", objective=None, bound=None)
    assert aliases._validate_result(aliases.prepare(endpoint), endpoint, infeasible) is None
    assert aliases._validate_result(aliases.prepare(strict), strict, infeasible) is not None


def test_unbounded_exit_is_refused_on_finite_binary_domains():
    original = _endpoint_model()
    result = _result(status="unbounded", objective=None, bound=None)
    assert aliases._validate_result(aliases.prepare(original), original, result) is not None


def test_off_decorator_forwards_the_exact_call_without_import_or_source_walk(monkeypatch):
    from discopt.solver import _with_binary_aliases

    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    original_import = builtins.__import__

    def importing(name, *args, **kwargs):
        assert name != "discopt.solvers.binary_aliases"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    marker, result = object(), object()
    calls = []

    def ordinary(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    assert _with_binary_aliases(ordinary)(marker, 3, max_nodes=7) is result
    assert calls == [((marker, 3), {"max_nodes": 7})]


@pytest.mark.parametrize("admitted", [False, True])
def test_ordinary_option_scopes_keep_explicit_keywords_and_omitted_defaults(
    monkeypatch, admitted, exact_public_evaluator
):
    import discopt.solver as solver

    model = _endpoint_model() if admitted else dm.Model()
    if not admitted:
        model.minimize(model.continuous("continuous", lb=0, ub=1))
    signature, calls = inspect.signature(solver.solve_model), []

    @functools.wraps(solver.solve_model)
    def body(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        request = solver._HIGHS_OPTIONS_REQUEST.get()
        calls.append(
            {
                "args": args,
                "kwargs": dict(kwargs),
                "deterministic": solver._tuning().deterministic,
                "highs_request": None if request is None else request[0],
                "model": bound.arguments["model"],
            }
        )
        return (
            _result({"x": 0, "y": 0})
            if admitted
            else _result(status="unknown", objective=None, bound=None)
        )

    ordinary = solver._scoped_determinism(solver._scoped_highs_options(body))
    wrapped = solver._with_binary_aliases(ordinary)
    highs_options = {"output_flag": False}
    options = {
        "time_limit": 60.0,
        "threads": 1,
        "max_nodes": 10,
        "deterministic": True,
        "highs_options": highs_options,
    }
    observed_warnings = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_BINARY_ALIASES", flag)
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            result = wrapped(model, **options)
        observed_warnings.append([str(warning.message) for warning in recorded])
    off, on = calls
    assert off["deterministic"] is on["deterministic"] is True
    assert off["highs_request"] == on["highs_request"] == (("output_flag", False),)
    assert observed_warnings[0] == observed_warnings[1]
    assert len(observed_warnings[0]) == 1
    assert all(len(call["args"]) == 1 for call in calls)
    assert all(set(call["kwargs"]) == set(options) for call in calls)
    for call in calls:
        assert call["kwargs"]["highs_options"] is highs_options
        assert call["kwargs"]["deterministic"] is True
        assert call["kwargs"]["threads"] == 1
        assert call["kwargs"]["max_nodes"] == 10
    assert off["model"] is model
    assert (on["model"] is not model) == admitted
    assert result.solver_stats["binary_aliases/activated"] == int(admitted)


def test_ordinary_positional_style_preserves_existing_scope_semantics(monkeypatch):
    import discopt.solver as solver

    model = dm.Model()
    model.minimize(model.continuous("continuous", lb=0, ub=1))
    signature, calls = inspect.signature(solver.solve_model), []

    @functools.wraps(solver.solve_model)
    def body(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        calls.append(
            (args, kwargs, bound.arguments["deterministic"], solver._tuning().deterministic)
        )
        return _result(status="unknown", objective=None, bound=None)

    wrapped = solver._with_binary_aliases(solver._scoped_determinism(body))
    # The baseline decorator peeks at keywords only. This feature must keep
    # the caller's positional form and that existing behavior unchanged.
    positional = (model, 60.0, 1e-4, None, 1, True)
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_BINARY_ALIASES", flag)
        wrapped(*positional, max_nodes=10)
    off, on = calls
    assert len(off[0]) == len(on[0]) == len(positional)
    assert set(off[1]) == set(on[1]) == {"max_nodes"}
    assert off[2] is on[2] is True
    assert off[3] == on[3]
    assert on[0][0] is model
    assert 0 < on[0][1] <= positional[1]
    assert on[0][2:] == positional[2:]


def test_ordinary_call_does_not_inject_omitted_keyword_only_defaults(monkeypatch):
    from discopt.solver import _with_binary_aliases

    model = dm.Model()
    model.minimize(model.continuous("continuous", lb=0, ub=1))
    calls = []

    def ordinary(model, time_limit=60.0, max_nodes=100, *, search_profile="default"):
        return _result(status="unknown", objective=None, bound=None)

    @functools.wraps(ordinary)
    def recording(*args, **kwargs):
        calls.append((args, dict(kwargs)))
        return ordinary(*args, **kwargs)

    wrapped = _with_binary_aliases(recording)
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_BINARY_ALIASES", flag)
        wrapped(model)
    assert calls[0] == ((model,), {})
    assert calls[1][0] == (model,)
    # Only a changed budget may be supplied; omitted unrelated defaults must
    # stay omitted so wrappers can distinguish caller intent.
    assert set(calls[1][1]) <= {"time_limit"}
    assert "search_profile" not in calls[1][1]


def test_reserved_highs_option_validation_is_identical_off_and_on(monkeypatch):
    import discopt.solver as solver

    model = dm.Model()
    model.minimize(model.continuous("continuous", lb=0, ub=1))

    @functools.wraps(solver.solve_model)
    def body(*args, **kwargs):
        raise AssertionError("invalid HiGHS options reached the optimization body")

    wrapped = solver._with_binary_aliases(solver._scoped_highs_options(body))
    errors = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_BINARY_ALIASES", flag)
        with pytest.raises(ValueError, match="cannot be set") as error:
            wrapped(model, time_limit=60, max_nodes=10, highs_options={"time_limit": 1})
        errors.append(str(error.value))
    assert errors[0] == errors[1]


@pytest.mark.parametrize("option", ["incumbent_callback", "solver"])
def test_explicit_route_or_callback_keeps_ordinary_call_without_preparation(monkeypatch, option):
    original, marker = _endpoint_model(), object()
    calls = []

    def preparation(*args, **kwargs):
        raise AssertionError("excluded route attempted an alias transformation")

    monkeypatch.setattr(aliases, "_prepare", preparation)

    def ordinary(model, time_limit=60.0, max_nodes=100, incumbent_callback=None, solver=None):
        calls.append((model, time_limit, max_nodes, incumbent_callback, solver))
        return marker

    selected = object() if option == "incumbent_callback" else "nlp"
    kwargs = {"time_limit": 30, "max_nodes": 10, option: selected}
    result = aliases.solve_with_binary_aliases(ordinary, (original,), kwargs, time.perf_counter())
    assert result is marker
    assert calls == [
        (
            original,
            30,
            10,
            selected if option == "incumbent_callback" else None,
            selected if option == "solver" else None,
        )
    ]


def test_rejected_transformed_result_gets_one_original_fallback_with_remaining_budgets(
    exact_public_evaluator,
):
    original = _endpoint_model()
    calls = []

    def ordinary(model, time_limit=60.0, max_nodes=100):
        calls.append((model, time_limit, max_nodes))
        if model is not original:
            return _result({"x": 0, "y": 1}, nodes=3)
        return _result({"x": 0, "y": 0}, nodes=2)

    result = aliases.solve_with_binary_aliases(
        ordinary, (original,), {"time_limit": 30, "max_nodes": 10}, time.perf_counter()
    )
    assert len(calls) == 2
    assert calls[0][0] is not original and calls[1][0] is original
    assert 0 < calls[1][1] <= calls[0][1] < 30
    assert calls[0][2] == 10 and calls[1][2] == 7
    assert result.objective == 0 and result.node_count == 5
    assert _truth_table(original) == {(0, 0): 0, (1, 1): 0}


def test_accepted_quotient_clears_auxiliary_state_with_changed_model_authority(
    exact_public_evaluator,
):
    original = _endpoint_model()

    def ordinary(model, time_limit=60.0, max_nodes=100):
        assert model is not original
        result = _result({"x": 0, "y": 0})
        result.pounce_qp_iterate = {"private_quotient_iterate": np.asarray([1])}
        result.infeasibility_certificate = object()
        result.constraint_duals = {"private_quotient_row": 1}
        result.bound_duals_lower = {"x": np.asarray(1)}
        result.bound_duals_upper = {"y": np.asarray(1)}
        result.kkt = object()
        return result

    result = aliases.solve_with_binary_aliases(
        ordinary, (original,), {"time_limit": 30, "max_nodes": 10}, time.perf_counter()
    )
    assert result.status == "optimal" and result.objective == 0
    assert result.pounce_qp_iterate is None
    assert result.infeasibility_certificate is None
    assert result.constraint_duals is None
    assert result.bound_duals_lower is None
    assert result.bound_duals_upper is None
    assert result.kkt is None


@pytest.mark.parametrize("nodes", [None, -1, 10])
def test_unknown_or_exhausted_node_accounting_cannot_buy_a_fresh_fallback(
    nodes, exact_public_evaluator
):
    original = _endpoint_model()
    calls = []

    def ordinary(model, time_limit=60.0, max_nodes=100):
        calls.append(model)
        result = _result({"x": 0, "y": 1})
        result.node_count = nodes
        return result

    result = aliases.solve_with_binary_aliases(
        ordinary, (original,), {"time_limit": 30, "max_nodes": 10}, time.perf_counter()
    )
    assert len(calls) == 1
    assert result.status in {"unknown", "node_limit", "time_limit"}
    assert result.objective is None and result.x is None
    assert result.bound is None and not result.bound_valid and not result.gap_certified
    if nodes is None or nodes < 0:
        assert result.node_count is None
    else:
        assert result.node_count == nodes


def test_two_phase_timing_accounts_for_native_work_and_feature_overhead(
    monkeypatch, exact_public_evaluator
):
    original = _endpoint_model()
    clock = [0.0]
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def ordinary(model, time_limit=60.0, max_nodes=100):
        transformed = model is not original
        clock[0] += 0.2 if transformed else 0.3
        result = _result({"x": 0, "y": 1 if transformed else 0}, nodes=1)
        result.mip_count = 2 if transformed else 3
        result.rust_time = 0.1 if transformed else 0.2
        result.pounce_time = 0.04 if transformed else 0.1
        result.jax_time = 0.02 if transformed else 0.03
        return result

    result = aliases.solve_with_binary_aliases(
        ordinary, (original,), {"time_limit": 30, "max_nodes": 10}, clock[0]
    )
    assert result.wall_time == pytest.approx(0.5)
    assert result.rust_time == pytest.approx(0.3)
    assert result.python_time == pytest.approx(0.2)
    assert result.pounce_time == pytest.approx(0.14)
    assert result.jax_time == pytest.approx(0.05)
    assert result.node_count == 2
    assert result.mip_count == 5


def test_root_time_includes_preparation_and_rejected_attempt(monkeypatch, exact_public_evaluator):
    original = _endpoint_model()
    clock, phases = [0.0], []
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])
    prepare = aliases._prepare

    def preparation(*args, **kwargs):
        plan = prepare(*args, **kwargs)
        clock[0] += 0.25
        return plan

    monkeypatch.setattr(aliases, "_prepare", preparation)

    def ordinary(model, time_limit=60.0, max_nodes=100):
        result = _result({"x": 0, "y": int(model is not original)}, nodes=1)
        result.root_time = 0.2
        phases.append(result)
        clock[0] += 0.5
        return result

    result = aliases.solve_with_binary_aliases(
        ordinary, (original,), {"time_limit": 30, "max_nodes": 10}, clock[0]
    )
    assert len(phases) == 2
    assert phases[0].root_time == pytest.approx(0.45)
    assert result.root_time == pytest.approx(0.95)
    assert result.wall_time == pytest.approx(1.25)


@pytest.mark.parametrize("route", ["refusal", "fallback", "admitted"])
def test_original_fingerprint_is_recomputed_only_for_an_accepted_private_result(
    monkeypatch, route, exact_public_evaluator
):
    from discopt import _evaluator_cache

    original = _endpoint_model() if route != "refusal" else dm.Model()
    if route == "refusal":
        original.minimize(original.continuous("continuous", lb=0, ub=1))
    fingerprint = _evaluator_cache.solution_state_fingerprint
    original_fingerprint = fingerprint(original)
    fingerprint_calls, private_fingerprints, ordinary_models = [], [], []

    def original_fingerprint_request(model):
        fingerprint_calls.append(model)
        assert model is original
        return original_fingerprint

    monkeypatch.setattr(
        _evaluator_cache, "solution_state_fingerprint", original_fingerprint_request
    )

    def ordinary(model, time_limit=60.0, max_nodes=100):
        ordinary_models.append(model)
        if route == "refusal":
            result = _result(status="unknown", objective=None, bound=None)
        else:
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

    result = aliases.solve_with_binary_aliases(
        ordinary, (original,), {"time_limit": 30, "max_nodes": 10}, time.perf_counter()
    )
    assert result._problem_fingerprint is original_fingerprint
    assert result._model is original
    if route == "admitted":
        assert len(ordinary_models) == 1 and ordinary_models[0] is not original
        assert private_fingerprints[0] != original_fingerprint
        assert fingerprint_calls == [original]
    else:
        assert ordinary_models[-1] is original
        assert len(ordinary_models) == (2 if route == "fallback" else 1)
        assert fingerprint_calls == []


def test_expired_wall_budget_cannot_start_an_original_fallback(monkeypatch, exact_public_evaluator):
    original = _endpoint_model()
    clock, calls = [0.0], []
    monkeypatch.setattr(aliases.time, "perf_counter", lambda: clock[0])

    def ordinary(model, time_limit=60.0, max_nodes=100):
        calls.append(model)
        clock[0] = 2.0
        return _result({"x": 0, "y": 1}, nodes=1)

    result = aliases.solve_with_binary_aliases(
        ordinary, (original,), {"time_limit": 1, "max_nodes": 10}, clock[0]
    )
    assert len(calls) == 1
    assert result.status == "time_limit"
    assert result.objective is None and result.x is None and result.bound is None
    assert not result.bound_valid and not result.gap_certified


def test_nested_public_entry_does_not_prepare_again_and_scope_resets(
    monkeypatch, exact_public_evaluator
):
    from discopt.solver import _with_binary_aliases

    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "1")
    original = _endpoint_model()
    prepare = aliases._prepare
    prepared = []

    def tracking_prepare(*args, **kwargs):
        prepared.append(args[0])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(aliases, "_prepare", tracking_prepare)

    @_with_binary_aliases
    def inner(model, time_limit=60.0, max_nodes=100):
        return _result({"x": 0, "y": 0})

    @_with_binary_aliases
    def outer(model, time_limit=60.0, max_nodes=100):
        return inner(model, time_limit=time_limit, max_nodes=max_nodes)

    assert outer(original).objective == 0
    assert prepared == [original]
    assert outer(original).objective == 0
    assert prepared == [original, original]


@pytest.mark.parametrize("entry", ["direct", "public"])
@pytest.mark.parametrize("kind", ["endpoint", "strict"])
def test_environment_switch_uses_native_consumer_and_original_public_objective(
    monkeypatch, entry, kind
):
    import discopt.solver as solver
    from discopt._evaluator_cache import solution_state_fingerprint

    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "1")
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
    assert result.objective == result.bound == expected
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
