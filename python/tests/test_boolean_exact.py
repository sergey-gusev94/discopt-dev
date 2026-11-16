"""Exact Boolean root solving: independently enumerated answers and refusals."""

import random
import re
import sys
import time
from fractions import Fraction
from itertools import product

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solvers.boolean_exact import (
    _Budget,
    _Decline,
    _Source,
    solve_polynomial,
    try_solve_boolean,
)


def evaluate(poly, assignment):
    return sum(c for mask, c in poly.items() if mask & assignment == mask)


def test_exact_kernel_against_exhaustive_truth_tables():
    rng = random.Random(70624)
    for n in range(1, 9):
        for degree in (2, 4):
            for _ in range(15):
                masks = [m for m in range(1 << n) if m.bit_count() <= degree]
                poly = {m: rng.randrange(-17, 18) for m in rng.sample(masks, min(30, len(masks)))}
                optimum, witness, _ = solve_polynomial(poly, n)
                assert optimum == min(evaluate(poly, x) for x in range(1 << n))
                assert evaluate(poly, witness) == optimum


def test_sparse_chain_uses_small_live_frontier():
    n = 70
    poly = {(1 << i) | (1 << (i + 1)): -3 for i in range(n - 1)}
    poly.update({1 << i: 3 for i in range(n)})
    optimum, witness, stats = solve_polynomial(poly, n)
    # F=3*number of 1-runs, minimized by all zeros.
    assert optimum == 0 and witness == 0
    assert stats["boolean_exact/frontier"] <= 1
    assert stats["boolean_exact/cells"] < 2 * n


@pytest.mark.parametrize("coupling", [-30, 30])
def test_strict_strong_bond_traceback(coupling):
    poly = {0: 7, 1: -coupling // 2, 2: -coupling // 2, 3: coupling, 4: 1, 6: -2}
    optimum, witness, stats = solve_polynomial(poly, 3)
    assert optimum == min(evaluate(poly, x) for x in range(8))
    assert evaluate(poly, witness) == optimum
    assert stats["boolean_exact/reductions"] > 0
    assert ((witness >> 0) & 1) ^ ((witness >> 1) & 1) == int(coupling > 0)


def test_tied_dominance_does_not_force_the_wrong_side():
    # Both equal and unequal bits can minimize; strict domination is essential.
    poly = {1: -1, 3: 1}
    optimum, witness, _ = solve_polynomial(poly, 2)
    assert optimum == -1 and witness == 1


def test_exact_scalar_literals_and_cancellation():
    m = dm.Model()
    x = m.binary("x", shape=(3,))
    # The two floats are distinct rationals even though cancellation can lose
    # them in ordinary floating point evaluation.
    m.minimize(((x[0] + x[1]) ** 2) / 8 + 0.1 * x[2] - 0.1 * x[2])
    source = _Source(m, _Budget())
    poly = source.polynomial(m._objective.expression)
    for bits in product((0, 1), repeat=3):
        mask = sum(bit << i for i, bit in enumerate(bits))
        assert evaluate(poly, mask) == Fraction((bits[0] + bits[1]) ** 2, 8)
    result = try_solve_boolean(m)
    assert result is not None and result.objective == result.bound == 0
    assert result.bound_valid and result.gap_certified
    assert result.bound_source == "exact_search"


def test_wide_sum_accumulates_without_recursive_walk_or_lost_cancellation():
    m = dm.Model()
    x = m.binary("x", shape=(2,))
    objective = x[0] * x[1]
    for _ in range(3500):
        objective = objective + 2**52 * x[0] + x[1] - 2**52 * x[0]
    m.minimize(objective)
    result = try_solve_boolean(m)
    assert result is not None and result.objective == 0
    assert result.solver_stats["boolean_exact/terms"] == 2


def test_fixed_integer_elements_keep_their_declared_values():
    m = dm.Model()
    x = m.integer("x", shape=(3,), lb=np.array([1, 0, 0.2]), ub=np.array([1, 0.8, 1]))
    m.minimize((x[0] - x[1] + x[2]) ** 2)
    result = try_solve_boolean(m)
    # x1 and x2 are also fixed by integrality. Linear-after-substitution is a
    # deliberate refusal; the ordinary solver can handle it without a DP.
    assert result is None


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("row_sense", ["eq", "binding", "opposite"])
def test_objective_variable_sense_and_scaling(sense, row_sense):
    m = dm.Model()
    x = m.binary("x", shape=(3,))
    z = m.continuous("z", lb=-np.inf, ub=np.inf)
    f = (x[0] + x[1] - 1) ** 2 + x[1] * x[2]
    (m.minimize if sense == "min" else m.maximize)(-2 * z + 3)
    # z=-f/2, so the actual objective is f+3.
    expr = 2 * z + f
    if row_sense == "eq":
        m.subject_to(expr == 0)
    elif (row_sense == "binding") == (sense == "min"):
        m.subject_to(expr <= 0)
    else:
        m.subject_to(expr >= 0)
    result = try_solve_boolean(m)
    if row_sense == "opposite":
        assert result is None
    else:
        assert result is not None
        assert result.objective == result.bound == (3 if sense == "min" else 5)
        assert np.asarray(result.x["z"]).shape == ()


def test_side_constraint_requires_an_original_feasible_global_attainer():
    m = dm.Model()
    x = m.binary("x", shape=(2,))
    m.minimize(x[0] * x[1] - 10 * x[0] - 10 * x[1])
    m.subject_to(x[0] + x[1] <= 1)
    # Unconstrained strict domination chooses both bits=1, which is infeasible.
    # It must not impose those fixings on the constrained optimum.
    assert try_solve_boolean(m) is None
    assert np.all(x.lb == 0) and np.all(x.ub == 1)
    m._constraints.clear()
    m.subject_to(x[0] + x[1] >= 1)
    result = try_solve_boolean(m)
    assert result is not None and result.objective == -19


@pytest.mark.parametrize("hidden", ["zero_factor", "zero_power", "zero_division"])
def test_domain_sensitive_nodes_are_not_erased(hidden):
    m = dm.Model()
    x = m.binary("x")
    expression = dm.log(x - 1)
    if hidden == "zero_factor":
        objective = 0 * expression + x * x
    elif hidden == "zero_power":
        objective = expression**0 + x * x
    else:
        objective = 0 / x + x * x
    m.minimize(objective)
    assert try_solve_boolean(m) is None


def test_continuous_auxiliary_is_not_boolean_idempotent():
    m = dm.Model()
    x = m.binary("x")
    z = m.continuous("z", lb=-np.inf, ub=np.inf)
    m.minimize(z)
    m.subject_to(z * z == x)
    assert try_solve_boolean(m) is None


def test_source_variable_must_belong_to_model():
    m = dm.Model()
    x = m.binary("x")
    other = dm.Model()
    y = other.binary("y")
    m.minimize(x * y)
    assert try_solve_boolean(m) is None


def test_builder_objective_and_rows_are_not_silently_ignored():
    m = dm.Model()
    x = m.binary("x", shape=(2,))
    m.add_linear_objective(np.array([1.0, -1.0]), x)
    assert try_solve_boolean(m) is None
    m.minimize(x[0] * x[1])
    m.add_linear_constraints(np.array([[1.0, 1.0]]), x, "<=", np.array([0.0]))
    assert try_solve_boolean(m) is None


def test_objective_outside_public_bound_range_is_refused():
    m = dm.Model()
    x = m.binary("x", shape=(2,))
    m.minimize(2**120 + x[0] * x[1])
    assert try_solve_boolean(m) is None


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("offset", [0, 2**40])
def test_native_objective_cancellation_refuses_exact_publication(sense, offset):
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.binary("x", shape=(2,))
    large = 2**30
    # The last four terms cancel exactly on the Boolean cube. Native
    # evaluation at the unique attainer loses 3, even with a large offset.
    f = (offset + x[0]*x[1] - 3*x[0] - 2*x[1]
         + (large+x[0])**2 - large**2 - 2*large*x[0] - x[0])
    sign = 1 if sense == "min" else -1
    (m.minimize if sense == "min" else m.maximize)(sign*f)
    native = verify_point(m, np.ones(2), with_objective=True)
    assert native.ok
    assert sign*native.objective - (offset-4) == 3
    assert try_solve_boolean(m) is None


@pytest.mark.parametrize("difference", [5e-10, 5e-7, -5e-7, float("nan")])
def test_native_objective_uses_absolute_epsilon(monkeypatch, difference):
    from discopt.validation import feasibility

    m = dm.Model()
    x = m.binary("x", shape=(2,))
    m.minimize(x[0]*x[1])
    monkeypatch.setattr(feasibility, "verify_point", lambda *a, **k:
                        feasibility.VerifyResult(ok=True, objective=difference, reason=""))
    result = try_solve_boolean(m)
    if difference == 5e-10:
        assert result is not None and result.objective == difference and result.bound == 0
    else:
        assert result is None


def test_budget_refusal_keeps_no_partial_authority():
    m = dm.Model()
    x = m.binary("x", shape=(3,))
    m.minimize(x[0] * x[1] * x[2])
    assert try_solve_boolean(m, deadline=time.perf_counter() - 1) is None
    with pytest.raises(_Decline):
        solve_polynomial({(1 << 20) - 1: 1}, 20)
    # A dense higher-degree source exceeds the frontier cap before allocating
    # an exponential table; no incumbent or bound is returned.


def test_switch_off_does_not_import_optional_module(monkeypatch):
    import discopt.solver as solver

    m = dm.Model()
    x = m.binary("x")
    m.minimize(x)
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "0")
    monkeypatch.setitem(sys.modules, "discopt.solvers.boolean_exact", None)
    result = solver.solve_model(m, time_limit=30, deterministic=True, max_nodes=10)
    assert result.status == "optimal" and result.objective == pytest.approx(0, abs=1e-12)


def test_exact_environment_switch_activates_public_solve(monkeypatch):
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    m = dm.Model()
    x = m.binary("x", shape=(3,))
    m.minimize(x[0] * x[1] - x[0] - x[1] + 2 * x[2])
    result = m.solve(time_limit=60, deterministic=True, max_nodes=100)
    assert result.status == "optimal" and result.objective == -1
    assert result.solver_stats["boolean_exact/activated"] == 1
    assert result.bound_source == "exact_search"


def test_shared_exponential_dag_refuses_before_expansion_work_limit():
    m = dm.Model()
    x = m.binary("x", shape=(2,))
    expression = x[0] + x[1]
    for _ in range(50):
        expression = expression + expression
    m.minimize(expression + x[0] * x[1])
    source = _Source(m, _Budget(work=1_999_990))
    with pytest.raises(_Decline, match="work limit"):
        source.polynomial(m._objective.expression)


def test_explicit_nlp_route_does_not_call_boolean_probe(monkeypatch):
    import discopt.solver as solver
    import discopt.solvers.boolean_exact as exact

    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")

    def unexpected(*args, **kwargs):
        raise AssertionError("an explicitly selected NLP route was overridden")

    monkeypatch.setattr(exact, "try_solve_boolean", unexpected)
    m = dm.Model()
    x = m.binary("x", shape=(2,))
    m.minimize(x[0] * x[1])
    result = solver.solve_model(m, time_limit=60, nlp_bb=True, max_nodes=10)
    assert result.status == "optimal" and result.objective == pytest.approx(0, abs=1e-12)


def test_cycle_under_zero_power_is_not_erased():
    from discopt.modeling.core import BinaryOp, Constant

    m = dm.Model()
    x = m.binary("x", shape=(2,))
    cycle = BinaryOp("+", Constant(0), Constant(1))
    cycle.left = cycle
    hidden = BinaryOp("**", cycle, Constant(0))
    m.minimize(BinaryOp("+", x[0] * x[1], hidden))
    assert try_solve_boolean(m) is None


def test_nested_shared_sum_fanout_is_bounded_before_queuing():
    from discopt.modeling.core import SumOverExpression

    m = dm.Model()
    x = m.binary("x")
    nested = SumOverExpression([x] * 40_000)
    nested = SumOverExpression([nested] * 40_000)
    source = _Source(m, _Budget())
    with pytest.raises(_Decline, match="source pending storage limit"):
        source.polynomial(nested)


def test_shared_sum_edges_consume_remaining_validation_work():
    from discopt.modeling.core import SumOverExpression

    m = dm.Model()
    x = m.binary("x")
    nested = x
    for _ in range(60):
        nested = SumOverExpression([nested] * 1000)
    source = _Source(m, _Budget(work=1_999_930))
    with pytest.raises(_Decline, match="work limit"):
        source.polynomial(nested)


def test_exact_row_verification_bounds_rational_denominator_growth():
    m = dm.Model()
    x = m.binary("x", shape=(10,))
    m.minimize(-sum(x[i] * x[i + 1] for i in range(9)))
    divisors = [float((2**52 - 2 * i - 1) * 2**200) for i in range(9)]
    m.subject_to(sum(x[i] * x[i + 1] / divisors[i] for i in range(9)) <= 1)
    # Each literal/coefficient fits the admission cap; the exact original-row
    # residual at the all-ones attainer needs a denominator larger than512bits.
    # Refusal preserves the resource contract without making a partial claim.
    assert try_solve_boolean(m) is None


def _marker_model():
    m = dm.Model()
    x = m.binary("x", shape=(3,))
    m.minimize(x[0] * x[1] - x[1] * x[2] + x[0] - x[2])
    return m


def test_marker_line_reports_the_gate_once_per_solve(monkeypatch, capfd):
    monkeypatch.delenv("DISCOPT_BOOLEAN_EXACT", raising=False)  # on by default
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    # These hooks run first and would print their own refusal lines.
    for other in (
        "INTEGER_QUADRATIC",
        "GRID_COUNTS",
        "REFLECTION_RESCUE",
        "DIAGONAL_ATTAINMENT",
        "FINITE_FIBERS",
        "NUCLEAR_ROOT_BOUNDS",
        "BINARY_ALIASES",
    ):
        monkeypatch.setenv(f"DISCOPT_{other}", "0")
    result = _marker_model().solve(time_limit=10)
    assert result.bound_source == "exact_search"
    lines = [
        ln for ln in capfd.readouterr().out.splitlines()
        if ln.startswith("[feature] name=boolean-exact ")
    ]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[feature\] name=boolean-exact applicable=1 acted=1 seconds=\d+\.\d+", lines[0]
    )


def test_marker_line_says_a_refused_model_is_not_applicable(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    y = m.continuous("y", lb=0, ub=1)
    m.minimize(x * y)
    assert try_solve_boolean(m) is None
    assert "name=boolean-exact applicable=0 acted=0 " in capfd.readouterr().out


def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "0")
    _marker_model().solve(time_limit=10)
    assert "[feature]" not in capfd.readouterr().out
