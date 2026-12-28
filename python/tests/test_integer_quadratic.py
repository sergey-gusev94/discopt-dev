"""Exact root enumeration must agree with exhaustive finite-domain optimization."""

import contextlib
import importlib
import math
import random
import re
import time
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.integer_quadratic import (
    _capture,
    _Decline,
    _evaluate,
    _feasible,
    _minimize,
    _native_error,
    _Work,
    try_solve,
)
from discopt.validation.feasibility import verify_point


def _answer(model, **options):
    return try_solve(
        model,
        time_limit=10,
        gap_tolerance=options.get("relative", 1e-4),
        abs_gap_tolerance=options.get("absolute", 1e-6),
    )


def test_constrained_search_matches_exhaustive_domains():
    rng = random.Random(2047)
    completed = 0
    for dimension in (1, 2, 3):
        for _ in range(20):
            model = dm.Model()
            variables = [model.integer(f"x{i}", lb=-2, ub=2) for i in range(dimension)]
            # Integer Gram matrices plus identity are strictly positive definite.
            matrix = [[rng.randrange(-2, 3) for _ in variables] for _ in variables]
            expression = sum(x * x for x in variables)
            expression += sum(sum(a * x for a, x in zip(row, variables)) ** 2 for row in matrix)
            expression += sum(rng.randrange(-3, 4) * x for x in variables)
            if completed % 2:
                model.maximize(-expression + 0.25)
            else:
                model.minimize(expression + 0.25)
            model.subject_to(sum(variables) <= 1)
            model.subject_to(sum(variables) >= -1)
            model.subject_to(sum(x * x for x in variables) <= 5)
            work = _Work(time.perf_counter() + 20)
            _, bounds, polynomial, rows, sign = _capture(model, work)
            expected = min(
                _evaluate(polynomial, point, work)
                for point in product(range(-2, 3), repeat=dimension)
                if _feasible(rows, point, work)
            )
            try:
                value, point, _ = _minimize(polynomial, rows, bounds, work)
            except _Decline:
                # A bounded nearby seed is an admission condition, not a claim
                # of infeasibility. The solver falls back for these cases.
                continue
            completed += 1
            assert value == expected
            assert _feasible(rows, point, work)
            result = _answer(model)
            assert result is not None
            assert Fraction(result.bound) * sign <= value <= Fraction(result.objective) * sign
    assert completed >= 45


def test_constraints_change_the_unconstrained_integer_winner():
    model = dm.Model()
    x = model.integer("x", lb=-3, ub=3)
    y = model.integer("y", lb=-3, ub=3)
    model.minimize((x - 0.4) ** 2 + (y - 0.4) ** 2)
    model.subject_to(x + y == 1)
    result = _answer(model)
    assert result is not None
    assert float(result.x["x"]) + float(result.x["y"]) == 1
    assert result.objective == pytest.approx(0.52)


@pytest.mark.parametrize(
    "case",
    [
        "continuous",
        "array",
        "indefinite",
        "singular",
        "unbounded",
        "no_seed",
        "nonpolynomial",
        "hidden_domain",
    ],
)
def test_unsupported_models_decline_without_editing(case):
    model = dm.Model()
    if case == "continuous":
        x = model.continuous("x", lb=-2, ub=2)
    elif case == "array":
        x = model.integer("x", shape=(1,), lb=-2, ub=2)[0]
    else:
        x = model.integer("x", lb=-math.inf if case == "unbounded" else -2, ub=2)
    expression = x * x
    if case == "indefinite":
        expression = -expression
    elif case == "singular":
        expression = 0 * expression
    elif case == "nonpolynomial":
        expression = dm.exp(x)
    elif case == "hidden_domain":
        expression += 0 * dm.log(x)
    model.minimize(expression)
    if case == "no_seed":
        model.subject_to(x == 2)
    variables, rows, objective = (
        tuple(model._variables),
        tuple(model._constraints),
        model._objective,
    )
    assert _answer(model) is None
    assert tuple(id(v) for v in model._variables) == tuple(id(v) for v in variables)
    assert tuple(id(row) for row in model._constraints) == tuple(id(row) for row in rows)
    assert model._objective is objective


def test_builder_resident_rows_are_never_ignored():
    import numpy as np

    model = dm.Model()
    x = model.integer("x", shape=(1,), lb=-2, ub=2)
    model.minimize(x[0] ** 2)
    model.add_linear_constraints(np.array([[1.0]]), x, ">=", np.array([1.0]))
    assert _answer(model) is None


def test_quadratic_row_and_binary_domain_are_checked():
    model = dm.Model()
    x = model.binary("x")
    y = model.binary("y")
    model.minimize((x - 0.6) ** 2 + (y - 0.6) ** 2)
    model.subject_to(x * y == 0)
    result = _answer(model)
    assert result is not None
    assert float(result.x["x"]) * float(result.x["y"]) == 0
    assert result.objective == pytest.approx(0.52)


def test_nonrepresentable_objective_uses_outward_bounds_and_honors_zero_gap():
    model = dm.Model()
    x = model.integer("x", lb=3, ub=3)
    model.minimize((x - 0.1) ** 2)
    result = _answer(model)
    exact = (Fraction(3) - Fraction(0.1)) ** 2
    assert result is not None
    assert Fraction(result.bound) <= exact <= Fraction(result.objective)
    assert _answer(model, relative=0, absolute=0) is None
    assert _answer(model, relative=1e-4, absolute=0) is None


def test_operation_and_time_limits_publish_no_partial_proof():
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    model.minimize(x * x)
    with pytest.raises(_Decline):
        _capture(model, _Work(time.perf_counter() + 10, limit=1))
    assert try_solve(model, time_limit=0, gap_tolerance=1e-4, abs_gap_tolerance=1e-6) is None


def test_half_second_cap_expires_during_search(monkeypatch):
    model = dm.Model()
    x = model.integer("x", lb=-2, ub=2)
    model.minimize(x * x)
    elapsed = 0.0
    monkeypatch.setattr(_FEATURE, "time", SimpleNamespace(perf_counter=lambda: elapsed))

    def finish_late(*args):
        nonlocal elapsed
        result = _minimize(*args)
        elapsed = 0.51
        return result

    monkeypatch.setattr(_FEATURE, "_minimize", finish_late)
    assert _answer(model) is None
    assert elapsed == 0.51


def test_solve_entry_reads_the_exact_switch_and_preserves_explicit_routes(monkeypatch):
    from discopt.solver import solve_model

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize((x - 0.25) ** 2)
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "1")
    result = solve_model(model, time_limit=30, incumbent_time_extension=10)
    assert result.algorithm_route == "integer-quadratic"
    assert result.status == "optimal"
    assert result.solver_stats["integer_quadratic/closed"] == 1
    assert result.bound_source == "exact_search"
    assert result.termination == "exhausted"
    # An explicitly selected solver must reach its own dispatch (and validation),
    # even when the optional exact root method could solve this model.
    with pytest.raises(ValueError, match="Unknown solver"):
        solve_model(model, solver="unknown", time_limit=30)
    with pytest.raises(ValueError, match="milp_backend"):
        solve_model(model, milp_backend="invalid", time_limit=30)
    with pytest.raises(ValueError, match="branching_rule"):
        solve_model(model, branching_rule="invalid", time_limit=30)


def test_objective_sentinel_is_not_published_as_a_finite_certificate():
    import sys

    model = dm.Model()
    x = model.integer("x", lb=0, ub=1)
    model.minimize(x * x + 1e20)
    assert _answer(model) is None
    x.lb = x.ub = 1
    model.minimize(sys.float_info.max + x * x)
    assert _answer(model) is None


def test_explicit_tuning_does_not_call_the_root_shortcut(monkeypatch):
    import discopt._relax.integer_quadratic as method
    from discopt.solver import solve_model
    from discopt.solver_tuning import SolverTuning

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize((x - 0.25) ** 2)

    def unexpected(*args, **kwargs):
        raise AssertionError("explicit tuning must retain its owning route")

    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "1")
    monkeypatch.setattr(method, "try_solve", unexpected)
    result = solve_model(model, time_limit=30, tuning=SolverTuning())
    assert result.algorithm_route != "integer-quadratic"


def test_source_is_revalidated_before_publication(monkeypatch):
    import discopt._relax.integer_quadratic as method

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize((x - 0.25) ** 2)
    original = method._minimize

    def change_source(*args):
        result = original(*args)
        model.subject_to(x >= 1)
        return result

    monkeypatch.setattr(method, "_minimize", change_source)
    assert _answer(model) is None


def test_disabled_switch_does_not_import_the_feature(monkeypatch):
    import builtins

    from discopt.solver import solve_model

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize((x - 0.25) ** 2)
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "0")
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        assert name != "discopt._relax.integer_quadratic"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    result = solve_model(model, time_limit=30)
    assert result.algorithm_route != "integer-quadratic"


def _solve(model):
    return try_solve(model, time_limit=10, gap_tolerance=1e-4, abs_gap_tolerance=1e-6)


def _decimal_row(build_row, center=2.625, ub=5):
    model = dm.Model()
    x = model.integer("x", lb=0, ub=ub)
    model.subject_to(build_row(x))
    model.minimize((x - center) ** 2)
    return model


@pytest.mark.parametrize(
    "row",
    [
        lambda x: 0.1 * x <= 0.3,  # 0.1 * 3 exceeds 0.3 by 2.8e-17 as stored
        lambda x: 0.1 * x == 0.3,
        lambda x: -0.1 * x >= -0.3,
        lambda x: 0.1 * x + 0.2 * x <= 0.9,
    ],
    ids=["le", "eq", "ge", "sum"],
)
def test_a_row_inside_the_solver_tolerance_refuses(row):
    assert _solve(_decimal_row(row)) is None


def test_refusing_keeps_the_answer_the_ordinary_solve_gives(monkeypatch):
    """The exact test alone reported 0.390625 at x = 2."""
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "1")
    result = _decimal_row(lambda x: 0.1 * x <= 0.3).solve(time_limit=30)
    assert result.algorithm_route != "integer-quadratic"
    assert result.objective == pytest.approx(0.140625, abs=1e-6)


def test_a_row_clearly_violated_still_excludes_the_point():
    """x = 3 misses the row by 0.1, far above the margin, and x = 2 holds exactly."""
    result = _solve(_decimal_row(lambda x: 0.25 * x <= 0.5, center=2.625))
    assert result is not None and result.objective == pytest.approx(0.390625)


def test_a_row_exactly_satisfied_accepts_the_point():
    result = _solve(_decimal_row(lambda x: 0.25 * x <= 0.75, center=2.625))
    assert result is not None and result.objective == pytest.approx(0.140625)


def test_the_margin_grows_with_the_row_scale():
    """1e5 * x <= 3e5 + 1 is exact, so x = 3 holds; 1e5 * x <= 3e5 - 1 is only 1 short."""
    assert _solve(_decimal_row(lambda x: 1e5 * x <= 3e5 - 1)) is None
    result = _solve(_decimal_row(lambda x: 1e5 * x <= 3e5 + 1))
    assert result is not None and result.objective == pytest.approx(0.140625)


@pytest.mark.parametrize(
    "lb,ub,center",
    [(0, 0.3 / 0.1, 2.625), (0.3 / 0.1 - 3 + 1e-15, 5, 0.25), (0.1 + 0.2 - 0.3, 5, 0.25)],
    ids=["ub-below-integer", "lb-above-zero", "lb-rounding-noise"],
)
def test_an_optimum_on_an_accepted_integer_outside_a_bound_refuses(lb, ub, center):
    """0.3 / 0.1 is stored as 2.9999999999999996, whose exact floor is 2."""
    model = dm.Model()
    x = model.integer("x", lb=lb, ub=ub)
    model.minimize((x - center) ** 2)
    assert _solve(model) is None


@pytest.mark.parametrize("lb,ub", [(0.3 / 0.1 - 3 + 1e-15, 5), (0, 4.9999999)])
def test_an_accepted_integer_outside_a_bound_that_is_not_optimal_is_covered(lb, ub):
    model = dm.Model()
    x = model.integer("x", lb=lb, ub=ub)
    model.minimize((x - 2.625) ** 2)
    result = _solve(model)
    assert result is not None and result.objective == pytest.approx(0.140625)


@pytest.mark.parametrize(
    "lb,ub,target,accepted_x", [(10000.01, 10002, 10000, 10000), (10000, 10005, 9000, 9999)]
)
def test_the_bound_allowance_scales_with_the_bound(lb, ub, target, accepted_x):
    """Regression: the verifier allows 1e-6 + 1e-4 * |b| outside a bound, so it
    accepts x = 10000 for lb = 10000.01 at objective 0, where the fixed 2.2e-4
    margin certified 1, and x = 9999 for lb = 10000, where 1e6 was certified."""
    model = dm.Model()
    x = model.integer("x", lb=lb, ub=ub)
    model.minimize((x - target) ** 2)
    accepted = verify_point(model, np.array([float(accepted_x)]), with_objective=True)
    assert accepted and accepted.objective < (math.ceil(lb) - target) ** 2
    assert _solve(model) is None


def test_a_row_excluded_exactly_but_accepted_natively_refuses():
    """Native evaluation rounds 2**60 + 4097 to 2**60 + 4096, so the verifier
    accepts x = 4097 (an accepted integer above ub) at 0.0625, below 0.5625."""
    from discopt.modeling.core import Constant

    big = float(2**60)
    model = dm.Model()
    x = model.integer("x", lb=4095, ub=4096.99)
    model.subject_to((big + x) ** 2 <= Constant(big + 4096) ** 2)
    model.minimize((x - 4096.75) ** 2)
    accepted = verify_point(model, np.array([4097.0]), with_objective=True)
    assert accepted and accepted.objective == 0.0625
    assert _solve(model) is None


def test_an_outward_pair_wider_than_the_closing_gap_refuses():
    """Near 1e8 one ulp is 1.5e-8, more than the 1e-9 a proved optimum may close with."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=5)
    model.minimize(1e8 + 0.1 * (x - 2) ** 2 + 0.3)
    assert _solve(model) is None
    model.minimize(1e2 + 0.1 * (x - 2) ** 2 + 0.3)
    result = _solve(model)
    assert result is not None and 0 < result.objective - result.bound <= 1e-9


def test_native_rounding_at_another_point_refuses():
    """The exact optimum is 0 at x = 2, evaluated exactly. At x = 1, 2**53 + 1
    rounds to 2**53, so the verifier accepts x = 1 at -2."""
    big = 2.0**53
    model = dm.Model()
    x = model.integer("x", lb=0, ub=4)
    model.minimize((x - 2) ** 2 + 2 * ((big + x) - big - x))
    accepted = verify_point(model, np.array([1.0]), with_objective=True)
    assert accepted and accepted.objective == -2
    assert verify_point(model, np.array([2.0]), with_objective=True).objective == 0
    assert _solve(model) is None


def test_rounding_at_a_pruned_point_refuses():
    """Exactly x*x, so x = 1 is pruned; natively 2**60 + 1 rounds and the verifier
    accepts x = 1 at -1, below the certified 0."""
    big = float(2**60)
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize(x * x + (2 * x) * (((big + x) - big) - x))
    assert verify_point(model, np.array([1.0]), with_objective=True).objective == -1
    assert _solve(model) is None


def _flattened_sum_model(x):
    small = 2.0**-36 * x
    for _ in range(7):
        small = small + small
    return (2.0**17 * x + small - 2.0**17 * x) - 2.0**-29 * x + 2.0**-32 * (x * x)


@pytest.mark.parametrize(
    "objective,ub,accepted_x",
    [
        # A divisor that is exactly 2 but natively 1 at x = 1.
        (lambda x: x * x - (4 * x) / (((2.0**60 + x) - 2.0**60) - x + 2) + 2 * x, 1, 1),
        # The evaluator flattens this sum and loses the small terms at x = 1.
        (_flattened_sum_model, 2, 1),
        # A nonliteral exponent must decline, not crash.
        (lambda x: x ** (x - x + 2), 2, None),
    ],
    ids=["nonliteral-divisor", "flattened-sum", "nonliteral-exponent"],
)
def test_native_error_bound_cases_refuse(objective, ub, accepted_x):
    model = dm.Model()
    x = model.integer("x", lb=0, ub=ub)
    model.minimize(objective(x))
    if accepted_x is not None:
        accepted = verify_point(model, np.array([float(accepted_x)]), with_objective=True)
        assert accepted and accepted.objective < -1e-9
    assert _solve(model) is None


def test_tape_simplification_across_expression_boundaries_refuses():
    """The evaluator drops the * 1 and merges the inner sum into the outer one,
    losing the small terms; the verifier accepts x = 1 at -3.5e-9."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    small = 2.0**-36 * x
    for _ in range(8):
        small = small + small
    big = 2.0**17 * (x * x)
    model.minimize((big + small * 1 - big) - 2.0**-28 * x + 2.0**-32 * (x * x))
    assert verify_point(model, np.array([1.0]), with_objective=True).objective < -1e-9
    assert _solve(model) is None


def test_many_separately_built_sums_are_bounded_in_linear_work(monkeypatch):
    # Keep the operation limit independent of the half-second deadline.
    monkeypatch.setattr(_FEATURE, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    parts = []
    for _ in range(35):
        term = 2.0**-30 * x
        for _ in range(54):
            term = term + 2.0**-30 * x
        parts.append(0.5 * term)
    model.minimize(x * x + dm.sum(parts))
    result = _solve(model)
    assert result is not None and result.objective == 0
    # Expanding every prefix in even one error pass takes 105,840 checks.
    assert 0 < result.solver_stats["integer_quadratic/operations"] <= 100_000


def _nested_squares(x):
    tiny = 2.0**-53
    base = 1 - 1001 * tiny
    step = 1 - base
    total = base + step * x
    for _ in range(1000):
        total = total + tiny  # each is a tie lost to rounding at x = 1
    total = total - step * x
    return 2048 * ((total**2) ** 2) ** 2 + 2.0**-40 * (x * x)


def _repeated_square(x):
    from discopt.modeling.core import Constant

    divisor = 49 / 32
    value = (Constant(1.0) / divisor) * divisor
    for _ in range(9):
        value = value**2
    return 2.0**15 * (value - 1) * x + 2.0**-37 * (x * x)


@pytest.mark.parametrize("objective", [_nested_squares, _repeated_square])
def test_a_square_doubles_its_bases_rounding(objective):
    """Squaring doubles the base's rounding depth; charging four roundings per
    square let the verifier accept x = 1 more than 1e-9 below the bound."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=1)
    model.minimize(objective(x))
    result = _answer(model, absolute=1e-9)
    if result is not None:
        accepted = verify_point(model, np.array([1.0]), with_objective=True)
        assert accepted.objective >= result.bound - 1e-9
    assert result is None


def test_an_empty_sum_is_zero():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize(x * x + dm.sum([]))
    result = _solve(model)
    assert result is not None and result.objective == 0


def _premise_model():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=5)
    model.minimize((x - 2.625) ** 2)  # a power, so the premise is needed
    return model


def test_a_model_without_powers_needs_no_libm_premise(monkeypatch):
    monkeypatch.setattr(_FEATURE, "glibc_version", lambda: None)
    model = dm.Model()
    y = model.integer("y", lb=0, ub=5)
    model.minimize(y * y - 5 * y)
    assert _solve(model) is not None


_FEATURE = importlib.import_module("discopt._relax.integer_quadratic")


@contextlib.contextmanager
def _mxcsr(set_bits=0, clear_bits=0):
    """Change this thread's MXCSR through glibc's x86_64 fenv_t, then restore."""
    import ctypes

    libc = ctypes.CDLL(None)
    saved = ctypes.create_string_buffer(32)  # fenv_t; __mxcsr at byte 28
    if libc.fegetenv(saved) != 0:
        pytest.skip("no fegetenv")
    changed = ctypes.create_string_buffer(saved.raw, 32)
    mxcsr = ctypes.c_uint32.from_buffer(changed, 28)
    mxcsr.value = (mxcsr.value | set_bits) & ~clear_bits
    assert libc.fesetenv(changed) == 0
    try:
        yield
    finally:
        assert libc.fesetenv(saved) == 0


@pytest.mark.parametrize("version", ["2.17", None])
def test_libm_premise_refuses_other_hosts(monkeypatch, version):
    monkeypatch.setattr(_FEATURE, "glibc_version", lambda: version)
    assert _solve(_premise_model()) is None


def test_libm_premise_accepts_a_named_host(monkeypatch):
    monkeypatch.setattr(_FEATURE, "glibc_version", lambda: "2.34")
    monkeypatch.setattr(_FEATURE, "_libm_provider", lambda: True)
    assert _solve(_premise_model()) is not None


def test_libm_premise_refuses_another_libm_provider(monkeypatch):
    monkeypatch.setattr(_FEATURE, "_libm_provider", lambda: False)
    assert _solve(_premise_model()) is None


def _arithmetic_model():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize(x * x)
    return model


@pytest.mark.parametrize("bits", [0x8000, 0x0040, 0x2000], ids=["ftz", "daz", "round-down"])
def test_arithmetic_only_objective_requires_standard_environment(bits):
    if not _FEATURE.standard_float_environment():
        pytest.skip("needs a standard glibc x86-64 floating-point environment")
    model = _arithmetic_model()
    with _mxcsr(set_bits=bits):
        assert _solve(model) is None
    assert _solve(model) is not None


def test_environment_is_checked_again_after_native_evaluation(monkeypatch):
    model = _arithmetic_model()
    real = _FEATURE.standard_float_environment

    def verify_then_change_environment(*args, **kwargs):
        point = verify_point(*args, **kwargs)
        monkeypatch.setattr(_FEATURE, "standard_float_environment", lambda: False)
        return point

    monkeypatch.setattr("discopt.validation.feasibility.verify_point", verify_then_change_environment)
    assert real()
    assert _solve(model) is None


def test_cached_evaluator_from_another_environment_is_rebuilt():
    if not _FEATURE.standard_float_environment():
        pytest.skip("needs a standard glibc x86-64 floating-point environment")
    model = _arithmetic_model()
    with _mxcsr(set_bits=0x0040):
        stale = _FEATURE.make_evaluator(model)
    assert _FEATURE.make_evaluator(model) is stale
    assert _solve(model) is not None
    assert _FEATURE.make_evaluator(model) is not stale


def test_unqualified_pounce_version_declines(monkeypatch):
    import pounce

    monkeypatch.setattr(pounce, "__version__", "0.15.0")
    assert _solve(_arithmetic_model()) is None


def test_only_the_tape_evaluator_is_trusted(monkeypatch):
    """JAX on CPU flushes subnormals, which the error bound does not cover."""
    import discopt._relax.integer_quadratic as feature

    real = feature.make_evaluator

    class Wrapped:  # evaluates correctly, but is not the tape evaluator
        def __init__(self, model):
            self._inner = real(model)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize(x * x)
    monkeypatch.setattr(feature, "TapeNLPEvaluator", Wrapped)
    monkeypatch.setattr(feature, "make_evaluator", Wrapped)
    assert _solve(model) is not None  # the wrapper itself works
    monkeypatch.undo()
    monkeypatch.setattr(feature, "make_evaluator", Wrapped)
    assert _solve(model) is None


def test_unavailable_evaluator_declines(monkeypatch):
    from discopt._optional_jax import MissingJaxError

    def missing(model):
        raise MissingJaxError("jax")

    monkeypatch.setattr("discopt._relax.integer_quadratic.make_evaluator", missing)
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize(x * x)
    assert _solve(model) is None


def test_native_error_bound_encloses_the_evaluation():
    model = dm.Model()
    x = model.integer("x", lb=-50, ub=50)
    y = model.integer("y", lb=-50, ub=50)
    model.minimize(0.1 * (x - 0.3) ** 2 + 0.7 * x * y + (y / 3 - 0.2) ** 2)
    bounds = [(-50, 50), (-50, 50)]
    error = _native_error(model._objective.expression, bounds, model._variables, _Work(1e18))
    assert 0 < error < Fraction(1, 10**10)
    for point in [(-50, 50), (3, -7), (0, 0), (50, 50)]:
        native = verify_point(model, np.array(point, float), with_objective=True).objective
        exact = (
            Fraction(0.1) * (point[0] - Fraction(0.3)) ** 2
            + Fraction(0.7) * point[0] * point[1]
            + (point[1] / Fraction(3) - Fraction(0.2)) ** 2
        )
        assert abs(Fraction(native) - exact) <= error


def test_native_error_pays_for_amplified_underflow():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    small = 2.0**-600 * x
    amplified = 2.0**450 * (small * small)
    model.minimize(amplified)
    native = verify_point(model, np.array([1.0]), with_objective=True)
    assert native and native.objective == 0
    error = _native_error(amplified, [(0, 2)], model._variables, _Work(1e18))
    assert Fraction(1, 2**750) <= error < Fraction(1, 10**9)

    model.minimize(x * x + amplified)
    result = _solve(model)
    assert result is not None and result.objective == 0


def test_an_optimum_whose_native_objective_is_not_finite_refuses():
    """The exact objective is 1, but native evaluation overflows to nan."""
    model = dm.Model()
    x = model.integer("x", lb=1, ub=1)
    model.minimize(x * x + ((1e308 * x) * 4 - (4 * x) * 1e308))
    assert not verify_point(model, np.array([1.0]), with_objective=True)
    assert _solve(model) is None


def test_a_bound_far_from_an_integer_rounds_normally():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2.5)
    model.minimize((x - 2.625) ** 2)
    result = _solve(model)
    assert result is not None and result.objective == pytest.approx(0.390625)


def test_a_large_exact_integer_bound_does_not_refuse():
    model = dm.Model()
    x = model.integer("x", lb=-500_000, ub=500_000)
    model.minimize((x - 2.625) ** 2)
    result = _solve(model)
    assert result is not None and result.objective == pytest.approx(0.140625)


def test_marker_line_reports_the_gate_once_per_solve(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "1")
    # These hooks run first; dual-gap budgets would solve the model itself.
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    monkeypatch.setattr("discopt.modeling.core._DUALGAP_ENABLED", False)
    model = dm.Model()
    x = model.integer("x", lb=0, ub=5)
    model.minimize((x - 2.625) ** 2)
    assert model.solve(time_limit=10).algorithm_route == "integer-quadratic"
    lines = [
        ln for ln in capfd.readouterr().out.splitlines()
        if ln.startswith("[feature] name=integer-quadratic ")
    ]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[feature\] name=integer-quadratic applicable=1 acted=1 seconds=\d+\.\d+", lines[0]
    )


def test_marker_line_says_a_refused_model_is_not_applicable(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x**2)
    assert _solve(model) is None
    assert "name=integer-quadratic applicable=0 acted=0 " in capfd.readouterr().out


def test_the_method_is_on_by_default(monkeypatch):
    import os
    import subprocess
    import sys

    monkeypatch.delenv("DISCOPT_INTEGER_QUADRATIC", raising=False)
    # The earlier dual-gap certificate is selected at import time. Leave this
    # feature at its default while letting its own route receive the model.
    subprocess.run(
        [sys.executable, "-c", """
import discopt.modeling as dm
model = dm.Model()
x = model.integer("x", lb=0, ub=5)
model.minimize((x - 2.625) ** 2)
assert model.solve(time_limit=10).algorithm_route == "integer-quadratic"
"""],
        env={**os.environ, "DISCOPT_DUAL_GAP_BUDGETS": "0"},
        check=True,
        timeout=30,
    )


def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "0")
    model = dm.Model()
    x = model.integer("x", lb=0, ub=5)
    model.minimize((x - 2.625) ** 2)
    model.solve(time_limit=10)
    assert "name=integer-quadratic" not in capfd.readouterr().out


def test_a_wrapped_solve_keeps_the_ordinary_route():
    from discopt._relax.integer_quadratic import default_route

    def wrapper(*args, **kwargs):
        return None

    assert default_route({"model": None, "batch_size": 16, "kwargs": {}}, wrapper) is False


def test_the_models_last_solve_is_a_known_point():
    """A saved point priced below the optimum refuses the proved optimum."""
    from discopt._evaluator_cache import solution_state_fingerprint
    from discopt.modeling.core import SolveResult

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    y = model.integer("y", lb=0, ub=2)
    model.minimize((x - 0.25) ** 2 + (y - 1) ** 2)
    first = _answer(model)
    assert first is not None and first.objective == pytest.approx(0.0625)

    def saved(point):
        result = SolveResult(status="feasible", objective=0.0, x=point)
        result._problem_fingerprint = solution_state_fingerprint(model)
        model._last_solve_result = result

    # The certified point itself does not refuse.
    saved({"x": np.asarray(0.0), "y": np.asarray(1.0)})
    assert _answer(model) is not None
    # (0.25, 1) is not integral but is priced 0, below the optimum 0.0625.
    saved({"x": np.asarray(0.25), "y": np.asarray(1.0)})
    assert _answer(model) is None
    # Unreadable saved points refuse too.
    saved({"x": np.asarray(10**400), "y": np.asarray(1.0)})
    assert _answer(model) is None
    # A changed model drops the saved point.
    y.ub = 3
    assert _answer(model) is not None


def test_the_last_solve_reaches_the_guard_through_model_solve(monkeypatch):
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "1")
    # Dual-gap budgets runs first and would solve the model itself.
    monkeypatch.setattr("discopt.modeling.core._DUALGAP_ENABLED", False)
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    model.minimize((x - 0.25) ** 2)
    first = model.solve(time_limit=30)
    assert first.algorithm_route == "integer-quadratic"
    first.x = {"x": np.asarray(0.25)}  # priced 0, below the optimum 0.0625
    assert model.solve(time_limit=30).algorithm_route != "integer-quadratic"


@pytest.mark.parametrize("sense", ["minimize", "maximize"])
def test_a_refused_attempt_leaves_a_fresh_model_unchanged(sense):
    from discopt._evaluator_cache import solution_state_fingerprint
    from discopt.modeling.core import SolveResult

    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    sign = 1 if sense == "minimize" else -1
    getattr(model, sense)(sign * (x - 0.25) ** 2)
    # Priced 0, better than the optimum 0.0625 (-0.0625 when maximizing).
    saved = SolveResult(status="feasible", objective=0.0, x={"x": np.asarray(0.25)})
    saved._problem_fingerprint = solution_state_fingerprint(model)
    model._last_solve_result = saved
    before = set(vars(model))
    assert _answer(model) is None
    assert set(vars(model)) == before
    saved.x = {"x": np.asarray(0.0)}
    assert _answer(model) is not None
