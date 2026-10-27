"""Exact early refusals preserve accepted separable-bound behavior."""

import logging
import random
import sys
from fractions import Fraction

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import milp_relaxation as relaxation
from discopt._relax.separable_refusal import _capture, futile_separable_expansion
from discopt.modeling.core import BinaryOp, Constant, SumOverExpression


def scalar_model(n=64):
    m = dm.Model()
    x = [m.continuous(f"x{i}", lb=-1, ub=1) for i in range(n)]
    return m, x


def recognized(expr, model, limit=None):
    return futile_separable_expansion(
        expr, model, expansion_limit=relaxation._DISTRIBUTE_TERM_BUDGET if limit is None else limit
    )


def bound(expr, model, expand=True):
    return relaxation._separable_objective_lower_bound(
        expr,
        model,
        np.full(len(model._variables), -1.0),
        np.ones(len(model._variables)),
        expand_powers=expand,
    )


def test_exact_mixed_witness_skips_the_old_failed_expansion(monkeypatch, caplog):
    m, x = scalar_model()
    expr = sum(x) ** 2
    monkeypatch.setenv("DISCOPT_SEPARABLE_REFUSAL", "0")
    assert bound(expr, m) is None
    monkeypatch.setenv("DISCOPT_SEPARABLE_REFUSAL", "1")

    def forbidden(*args, **kwargs):
        raise AssertionError("a certified futile expansion was reached")

    monkeypatch.setattr(relaxation, "_expand_integer_powers_for_relaxation", forbidden)
    with caplog.at_level(logging.DEBUG, logger="discopt._relax.milp_relaxation"):
        assert bound(expr, m) is None
    assert "exact mixed-quadratic witness" in caplog.text


def test_no_expansion_keeps_the_existing_square_bound(monkeypatch):
    m, x = scalar_model()
    expr = sum(x) ** 2
    monkeypatch.setenv("DISCOPT_SEPARABLE_REFUSAL", "1")
    assert bound(expr, m, expand=False) == 0


def test_expansion_budget_can_preserve_a_useful_unexpanded_square():
    m, x = scalar_model()
    expr = sum(x) ** 2
    assert recognized(expr, m)
    # Above the old expansion budget the square can remain intact and be
    # bounded by the even-power matcher. Do not use nonseparability alone.
    assert not recognized(expr, m, limit=4095)


def test_zero_mixed_probe_is_inconclusive(monkeypatch):
    m, x = scalar_model()
    # Couplings lie wholly within one partition; nonseparable but unobserved.
    expr = sum(x[::2]) ** 2
    assert not recognized(expr, m)
    # Exact separability is not established by zero, and the ordinary routine
    # remains free to derive a bound without power expansion.
    monkeypatch.setenv("DISCOPT_SEPARABLE_REFUSAL", "1")
    assert bound(expr, m, expand=False) == 0


def test_exact_univariate_path_stays_first(monkeypatch):
    m, x = scalar_model()
    expr = (x[0] - 2) ** 2
    monkeypatch.setenv("DISCOPT_SEPARABLE_REFUSAL", "1")
    import discopt._relax.separable_refusal as refusal

    monkeypatch.setattr(
        refusal, "futile_separable_expansion", lambda *a, **kw: pytest.fail("probe called")
    )
    assert bound(expr, m) == 1


def test_default_off_does_not_import_optional_module(monkeypatch):
    m, x = scalar_model()
    expr = (x[0] + x[1]) ** 2
    monkeypatch.delenv("DISCOPT_SEPARABLE_REFUSAL", raising=False)
    monkeypatch.setitem(sys.modules, "discopt._relax.separable_refusal", None)
    assert bound(expr, m) is None


@pytest.mark.parametrize("divisor", [0.5, 2.0, -8.0])
def test_power_of_two_division_and_dyadic_coefficients(divisor):
    m, x = scalar_model()
    expr = (sum((i % 3 + 1) * x[i] / 4 for i in range(64)) ** 2) / divisor
    assert recognized(expr, m)
    assert bound(expr, m) is None


@pytest.mark.parametrize(
    "kind", ["nondyadic_division", "huge", "tiny", "function", "foreign", "array"]
)
def test_unsupported_or_unrepresentable_sources_are_inconclusive(kind):
    m, x = scalar_model()
    base = sum(x)
    if kind == "nondyadic_division":
        expr = base**2 / 3
    elif kind == "huge":
        expr = (base * 2**54) ** 2
    elif kind == "tiny":
        expr = (base / 2**500) ** 2
    elif kind == "function":
        expr = base * dm.sin(x[0])
    elif kind == "foreign":
        other = dm.Model()
        expr = (base + other.continuous("foreign", lb=-1, ub=1)) ** 2
    else:
        array = m.continuous("array", shape=(2,), lb=-1, ub=1)
        expr = (base + array[0]) ** 2
    assert not recognized(expr, m)


def test_zero_factors_and_powers_cannot_hide_unsupported_domains():
    m, x = scalar_model()
    hidden = dm.log(x[0])
    for term in [BinaryOp("*", Constant(0), hidden), BinaryOp("**", hidden, Constant(0))]:
        expr = BinaryOp("*", sum(x) ** 2, term)
        assert not recognized(expr, m)


def test_cycle_and_shared_fanout_are_bounded():
    m, x = scalar_model()
    cycle = BinaryOp("+", x[0], x[1])
    cycle.left = cycle
    assert not recognized(BinaryOp("**", cycle, Constant(2)), m)
    nested = SumOverExpression([x[0]] * 4096)
    assert not recognized(BinaryOp("*", nested, sum(x)), m)


def test_shared_dag_multiplicity_counts_in_both_values_and_envelope():
    m, x = scalar_model()
    shared = sum(x)
    expr = shared * shared
    captured = _capture(
        expr, {id(v): i for i, v in enumerate(x)}, relaxation._DISTRIBUTE_TERM_BUDGET
    )
    # Python sum starts with an explicit zero; retaining its positive envelope
    # is conservative and keeps all source occurrences accounted for.
    assert captured.occurrences == 65**2
    assert captured.values == (0, 1024, 1024, 4096)
    assert captured.numerator == 65**2 and captured.denominator == 0


def test_independent_exact_polynomial_oracle_and_legacy_failures(monkeypatch):
    import discopt._relax.separable_refusal as refusal

    monkeypatch.setattr(refusal, "_MIN_EXPANSION", 4)
    rng = random.Random(9184)
    m, x = scalar_model(32)
    for _ in range(60):
        a = [Fraction(rng.randrange(-3, 4), 4) for _ in range(4)]
        b = [Fraction(rng.randrange(-3, 4), 2) for _ in range(4)]
        expr = sum(float(c) * v for c, v in zip(a, x)) * sum(float(c) * v for c, v in zip(b, x))
        captured = _capture(
            expr, {id(v): i for i, v in enumerate(x)}, relaxation._DISTRIBUTE_TERM_BUDGET
        )
        point_values = []
        for lane in range(4):
            point = [
                0 if lane == 0 else int(lane == 3 or (lane == 1) == (i % 2 == 0)) for i in range(4)
            ]
            point_values.append(
                sum(c * v for c, v in zip(a, point)) * sum(c * v for c, v in zip(b, point))
            )
        assert [Fraction(v, 2**captured.denominator) for v in captured.values] == point_values
        mixed = point_values[3] - point_values[1] - point_values[2] + point_values[0]
        answer = recognized(expr, m)
        assert answer == bool(mixed)
        if answer:
            monkeypatch.setenv("DISCOPT_SEPARABLE_REFUSAL", "0")
            assert bound(expr, m) is None
            monkeypatch.setenv("DISCOPT_SEPARABLE_REFUSAL", "1")
            assert bound(expr, m) is None


def test_cross_raw_term_cancellation_cannot_make_old_matcher_succeed(monkeypatch):
    m, x = scalar_model()
    term = sum(x) ** 2
    expr = term - term
    # The legacy routine independently expands each raw term. Exact-univariate
    # recognition cannot combine this pair into an accepted global polynomial.
    for value in ("0", "1"):
        monkeypatch.setenv("DISCOPT_SEPARABLE_REFUSAL", value)
        assert bound(expr, m) is None
