"""Contracts for exact integer quadratic infeasibility proofs."""

import random
from fractions import Fraction
from itertools import product

import discopt.modeling as dm
import pytest
from discopt import SolverTuning
from discopt._relax.integer_energy import (
    _Decline,
    _integer_minimum,
    _lower_bound,
    find_infeasible_integer_energy_row,
)
from discopt.modeling.core import Constraint, IndexExpression, VarType


def _model(kind="integer"):
    model = dm.Model()
    x = getattr(model, kind)("x", lb=-100, ub=100)
    y = model.integer("y", lb=-100, ub=100)
    model.minimize(x + y)
    return model, x, y


@pytest.mark.parametrize("sense", ["<=", ">=", "=="])
def test_graph_square_certificate_on_original_row(sense):
    model, x, y = _model()
    q = 100 * x**2 + 100 * y**2 - 4 * x * y - 98 * x - 98 * y + 1
    model.subject_to(Constraint(-q if sense == ">=" else q, sense))
    before = (len(model._variables), len(model._constraints), id(model._constraints[0]))
    assert find_infeasible_integer_energy_row(model) == (0, Fraction(1))
    assert (len(model._variables), len(model._constraints), id(model._constraints[0])) == before


def test_no_pruning_on_zero_lower_bound():
    model, x, y = _model()
    model.subject_to(100 * x**2 + 100 * y**2 - 4 * x * y - 98 * x - 98 * y <= 0)
    assert find_infeasible_integer_energy_row(model) is None


def test_continuous_coordinate_cannot_use_integer_minimum():
    model, x, y = _model("continuous")
    model.subject_to(x**2 - x + Fraction(1, 8) <= 0)
    assert find_infeasible_integer_energy_row(model) is None


def test_only_involved_variables_need_integrality():
    model, x, y = _model("continuous")
    model.subject_to(y**2 - y + 1 <= 0)
    assert find_infeasible_integer_energy_row(model) == (0, Fraction(1))


@pytest.mark.parametrize("tail", [lambda x: 0 * dm.log(x), lambda x: (x - x) / (x - x)])
def test_undefined_source_child_cannot_be_cancelled(tail):
    model, x, y = _model()
    model.subject_to(x**2 - x + 1 + tail(x) <= 0)
    assert find_infeasible_integer_energy_row(model) is None


def test_unsupported_row_does_not_hide_later_impossible_row():
    model, x, y = _model()
    model.subject_to(dm.sin(x) <= 1)
    model.subject_to(y**2 - y + 1 <= 0)
    assert find_infeasible_integer_energy_row(model) == (1, Fraction(1))


def test_sub_tolerance_margin_does_not_hide_later_impossible_row():
    model, x, y = _model()
    model.subject_to(x**2 - x + 1e-8 <= 0)
    model.subject_to(y**2 - y + 1 <= 0)
    assert find_infeasible_integer_energy_row(model) == (1, Fraction(1))


def test_a_bound_inside_the_solver_tolerance_refuses():
    # Exactly, the integer minimum is 5e-5 > 0. The solver accepts such a row.
    model, x, y = _model()
    model.subject_to(y**2 - y + 5e-5 <= 0)
    assert find_infeasible_integer_energy_row(model) is None


def test_the_margin_grows_with_the_row_terms():
    # 1e-3 clears the absolute tolerance, but not 1e-6 of a row with terms of 1e4.
    model, x, y = _model()
    model.subject_to(10_000 * y**2 - 10_000 * y + 1e-3 <= 0)
    assert find_infeasible_integer_energy_row(model) is None
    model, x, y = _model()
    model.subject_to(y**2 - y + 1e-3 <= 0)
    assert find_infeasible_integer_energy_row(model) == (0, Fraction(1e-3))


@pytest.mark.parametrize("lb, ub", [(1e-6, 5), (-5, -1e-6), (10000.5, 10002)])
def test_integers_the_bound_tolerance_admits_are_kept(lb, ub):
    # The solver accepts an integer within 1e-6 + 1e-4*|bound| outside a bound,
    # where this row holds: y = 0, or y = 10000.
    model = dm.Model()
    y = model.integer("y", lb=lb, ub=ub)
    model.minimize(y)
    target = 10_000 if lb > 1 else 0
    model.subject_to((y - target) ** 2 - Fraction(1, 2) <= 0)
    assert find_infeasible_integer_energy_row(model) is None


def test_cancelled_large_constants_count_in_the_margin():
    # Exactly the row is y**2 - y + 1 >= 1; in floating point the 1e16 absorbs it.
    model, x, y = _model()
    model.subject_to((y**2 - y + 1) + 1e16 - 1e16 <= 0)
    assert find_infeasible_integer_energy_row(model) is None


def test_a_linear_only_bounded_variable_keeps_the_proof():
    model = dm.Model()
    y = model.integer("y", lb=-5, ub=5)
    z = model.integer("z", lb=1, ub=5)
    model.minimize(y + z)
    model.subject_to(y**2 + z - 0.5 <= 0)
    assert find_infeasible_integer_energy_row(model) == (0, Fraction(1, 2))


def test_a_ball_row_with_a_large_jacobian_still_proves():
    # The method chapter's example: 30 integers, 15 disjoint pairs, a_i = 100,
    # b_i = -98, d_ij = -4 and constant 1, so the exact lower bound is 1 while
    # |J x| is in the thousands at the minimizer.
    model = dm.Model()
    x = [model.integer(f"x{i}", lb=-100, ub=float("inf")) for i in range(30)]
    model.minimize(x[0])
    row = 1
    for i in range(30):
        row = row + 100 * x[i] ** 2 - 98 * x[i]
    for k in range(15):
        row = row - 4 * x[2 * k] * x[2 * k + 1]
    model.subject_to(row <= 0)
    assert find_infeasible_integer_energy_row(model) == (0, Fraction(1))


def test_rows_without_a_quadratic_term_are_not_used():
    model, x, y = _model()
    model.subject_to(x - x + 1 <= 0)
    admitted = []
    assert find_infeasible_integer_energy_row(model, admitted) is None
    assert admitted == []


def test_admitted_reports_an_integer_quadratic_row():
    model, x, y = _model()
    model.subject_to(x + y <= 0)
    admitted = []
    assert find_infeasible_integer_energy_row(model, admitted) is None
    assert admitted == []
    model.subject_to(y**2 - y <= 0)
    assert find_infeasible_integer_energy_row(model, admitted) is None
    assert admitted == [True]


@pytest.mark.parametrize("constant, acted", [(1, 1), (0, 0)])
def test_marker_line_reports_the_proof(monkeypatch, capfd, constant, acted):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    model, x, y = _model()
    model.subject_to(y**2 - y + constant <= 0)
    model.solve(tuning=SolverTuning(integer_energy=True), time_limit=30, threads=1)
    lines = [ln for ln in capfd.readouterr().out.splitlines() if "name=integer-energy " in ln]
    assert len(lines) == 1
    assert lines[0].startswith(f"[feature] name=integer-energy applicable=1 acted={acted} seconds=")


def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    model, x, y = _model()
    model.subject_to(y**2 - y + 1 <= 0)
    model.solve(tuning=SolverTuning(integer_energy=False), time_limit=30, threads=1)
    assert "name=integer-energy" not in capfd.readouterr().out


def test_array_coordinate_identity_and_negative_index():
    model = dm.Model()
    x = model.integer("x", shape=(2, 3), lb=-2, ub=3)
    model.minimize(x[0, 0])
    model.subject_to(x[-1, -1] ** 2 - x[1, 2] + 1 <= 0)
    assert find_infeasible_integer_energy_row(model) == (0, Fraction(1))


def test_boolean_index_refuses_instead_of_guessing_a_scalar():
    model = dm.Model()
    x = model.integer("x", shape=2, lb=0, ub=1)
    bad = IndexExpression(x, True)
    model.minimize(x[0])
    model.subject_to(bad**2 - bad + 1 <= 0)
    assert find_infeasible_integer_energy_row(model) is None


def test_exact_division_and_fractional_bounds():
    model = dm.Model()
    x = model.integer("x", lb=0.25, ub=1.75)
    model.minimize(x)
    model.subject_to((x**2 - 2 * x + 2) / 3 <= 0)
    assert find_infeasible_integer_energy_row(model) == (0, Fraction(1, 3))


@pytest.mark.parametrize(
    "a,b,lo,hi,want",
    [
        (1, -1, -float("inf"), float("inf"), 0),
        (2, -5, 0.5, 7, -3),
        (1, -10, -2, 1.5, -9),
        (0, 2, -2.25, float("inf"), -4),
        (0, -2, -float("inf"), 2.25, -4),
        (0, 0, -float("inf"), float("inf"), 0),
    ],
)
def test_integer_minimum_boundaries(a, b, lo, hi, want):
    assert _integer_minimum(Fraction(a), Fraction(b), lo, hi) == want


@pytest.mark.parametrize("a,b,lo,hi", [(0, 1, -float("inf"), 2), (-1, 0, 0, 1), (1, 0, 0.2, 0.8)])
def test_nonconvex_unbounded_or_empty_residual_declines(a, b, lo, hi):
    with pytest.raises(_Decline):
        _integer_minimum(Fraction(a), Fraction(b), lo, hi)


def test_combined_rational_coefficients_respect_arithmetic_budget():
    # Each source coefficient fits the bit allowance, while their exact
    # combined denominator would exceed it. Refuse rather than silently
    # rounding the graph-square residual.
    q = {
        (0, 0): Fraction(1),
        (1, 1): Fraction(1),
        (2, 2): Fraction(1),
        (0, 1): Fraction(1, 2**130 - 5),
        (0, 2): Fraction(1, 2**130 - 7),
    }
    with pytest.raises(_Decline):
        _lower_bound(q, [(VarType.INTEGER, 0, 1)] * 3)


def test_graph_lower_bound_against_complete_integer_enumeration():
    rng = random.Random(20261027)
    for _ in range(80):
        n = rng.randrange(1, 5)
        q = {(): Fraction(rng.randrange(-4, 5), 3)}
        diagonal = [Fraction(rng.randrange(4)) for _ in range(n)]
        for i in range(n):
            q[(i,)] = Fraction(rng.randrange(-6, 7), 2)
            for j in range(i):
                d = Fraction(rng.randrange(-4, 5), 3)
                q[(j, i)] = d
                diagonal[i] += abs(d) / 2
                diagonal[j] += abs(d) / 2
        q.update({(i, i): diagonal[i] for i in range(n)})
        domains = [(VarType.INTEGER, -2, 2)] * n
        minimum = min(
            sum(c * _monomial(m, point) for m, c in q.items())
            for point in product(range(-2, 3), repeat=n)
        )
        assert _lower_bound(q, domains) <= minimum


def _monomial(monomial, point):
    value = 1
    for i in monomial:
        value *= point[i]
    return value


def test_solver_switch_proves_infeasible_without_inventing_objective():
    model, x, y = _model()
    model.subject_to(100 * x**2 + 100 * y**2 - 4 * x * y - 98 * x - 98 * y + 1 <= 0)
    result = model.solve(tuning=SolverTuning(integer_energy=True), time_limit=30, threads=1)
    assert result.status == "infeasible"
    assert result.gap_certified
    assert result.objective is None and result.bound is None and result.gap is None
    assert result.node_count == 0
    assert result.termination == "presolve"
    assert result.solver_stats["integer_energy_lower"] == "1"
    assert "exact integer energy" in result.algorithm_route


def test_environment_switch_is_resolved_per_call(monkeypatch):
    monkeypatch.setenv("DISCOPT_INTEGER_ENERGY", "1")
    assert SolverTuning().integer_energy
    monkeypatch.setenv("DISCOPT_INTEGER_ENERGY", "0")
    assert not SolverTuning().integer_energy


def test_existing_positional_tuning_constructor_keeps_its_meaning(monkeypatch):
    monkeypatch.delenv("DISCOPT_INTEGER_ENERGY", raising=False)
    tuning = SolverTuning(False)
    assert not tuning.node_numerical_dual_bound
    assert not tuning.integer_energy


def test_disabled_switch_does_not_inspect_source(monkeypatch):
    import discopt._relax.integer_energy as energy

    def forbidden(model, admitted=None):
        raise AssertionError("off switch inspected the model")

    monkeypatch.setattr(energy, "find_infeasible_integer_energy_row", forbidden)
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize(x)
    result = model.solve(tuning=SolverTuning(integer_energy=False), time_limit=30, threads=1)
    assert result.status == "optimal"
    assert result.objective == 0


@pytest.mark.parametrize(
    "options",
    [
        {"solver": "bb"},
        {"milp_backend": "highs"},
        {"nlp_bb": True},
        {"nlp_solver": "simplex"},
        {"presolve": False},
    ],
)
def test_explicit_routes_do_not_run_optional_exact_hook(monkeypatch, options):
    import discopt._relax.integer_energy as energy

    def forbidden(model, admitted=None):
        raise AssertionError("explicit route was superseded by exact hook")

    monkeypatch.setattr(energy, "find_infeasible_integer_energy_row", forbidden)
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize(x)
    result = model.solve(
        tuning=SolverTuning(integer_energy=True), time_limit=30, threads=1, **options
    )
    assert result.status == "optimal"
    assert result.objective == 0
