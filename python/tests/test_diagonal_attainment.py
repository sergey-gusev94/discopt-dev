"""Finite exchangeable objectives: exact-source admission and solver publication."""

import inspect
from fractions import Fraction
import itertools
import contextlib
import importlib
import math
import re
import time
from decimal import Context, Decimal, Inexact, localcontext

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import SolverTuning
from discopt._relax.diagonal_attainment import (
    _capture,
    _evaluate,
    _Intervals,
    _native_error,
    prove_diagonal_attainment,
)
from discopt.validation.feasibility import verify_point


def _model(n=2, lo=1, hi=4):
    model = dm.Model("exchangeable")
    variables = [model.integer(f"x{i}", lb=lo, ub=hi) for i in range(n)]
    product = variables[0]
    for x in variables[1:]:
        product = product * x
    model.minimize(sum((x - 2) ** 4 for x in variables) - product**0.5)
    return model, variables


def _prove(model):
    return prove_diagonal_attainment(
        model, deadline=time.perf_counter() + 10, abs_gap_tolerance=1e-6
    )


@pytest.mark.unit
def test_diagonal_point_matches_independent_complete_search():
    model, variables = _model(n=3)
    result = _prove(model)
    assert result is not None
    brute = min(
        (sum((x - 2) ** 4 for x in point) - math.prod(point) ** 0.5, point)
        for point in itertools.product(range(1, 5), repeat=3)
    )
    assert brute[1] == (result.value,) * len(variables)
    assert result.lower <= brute[0] <= result.upper


@pytest.mark.unit
def test_literal_exponent_is_binary64_value_not_rational_fifth():
    model, variables = _model(n=10, lo=3, hi=9)
    product = variables[0]
    for x in variables[1:]:
        product = product * x
    model.minimize(sum(dm.log(x - 2) ** 2 + dm.log(10 - x) ** 2 for x in variables) - product**0.2)
    deadline = time.perf_counter() + 10
    nodes, root, _, exponents = _capture(model, deadline)
    lower, upper = _evaluate(nodes, root, 9, _Intervals(), deadline)
    with localcontext(Context(prec=160)):
        reference = (
            10 * Decimal(7).ln() ** 2 - (Decimal(9**10).ln() * Decimal.from_float(0.2)).exp()
        )
        fifth = 10 * Decimal(7).ln() ** 2 - (Decimal(9**10).ln() * Decimal("0.2")).exp()
    assert lower <= reference <= upper
    assert not lower <= fifth <= upper
    assert exponents == (0.2,)
    assert _prove(model).value == 9


@pytest.mark.unit
def test_multiple_negative_aggregates_and_positive_product_scale():
    model, (x, y) = _model()
    model.minimize((x - 2) ** 4 + (y - 2) ** 4 - (2 * x * y) ** 0.5 - (x * y) ** -0.5)
    result = _prove(model)
    assert result is not None and result.value == 2
    assert result.source_exponents == (0.5, -0.5)


@pytest.mark.unit
@pytest.mark.parametrize(
    "change", ["asymmetric", "positive", "repeated", "subset", "row", "bounds", "continuous"]
)
def test_source_and_domain_changes_refuse(change):
    model, (x, y, z) = _model(n=3)
    if change == "asymmetric":
        model.minimize(x**2 + y**2 + 2 * z**2 - (x * y * z) ** 0.5)
    elif change == "positive":
        model.minimize(x**2 + y**2 + z**2 + (x * y * z) ** 0.5)
    elif change == "repeated":
        model.minimize(x**2 + y**2 + z**2 - (x * y * z * x) ** 0.5)
    elif change == "subset":
        model.minimize(x**2 + y**2 + z**2 - (x * y) ** 0.5)
    elif change == "row":
        model.subject_to(x + y + z <= 5)
    elif change == "bounds":
        z.ub = 3
    else:
        z.var_type = dm.VarType.CONTINUOUS
    assert _prove(model) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "lb,ub,sign,outside", [(1.000001, 3, 1, 1), (1, 2.999999, -1, 3), (10000, 10010, 1, 9999)]
)
def test_integer_accepted_outside_a_bound_refuses(lb, ub, sign, outside):
    # Discopt accepts x = 1 for lb = 1.000001 and x = 3 for ub = 2.999999. At
    # |bound| = 10000 the verifier accepts 9999: its allowance is 1e-6 + 1e-4 * 10000.
    # Each outside diagonal point beats every diagonal point inside the bounds.
    model = dm.Model("tolerated_domain")
    x0 = model.integer("x0", lb=lb, ub=ub)
    x1 = model.integer("x1", lb=lb, ub=ub)
    model.minimize(sign * (10 * x0 + 10 * x1) - (x0 * x1) ** -1)
    assert _prove(model) is None
    accepted = verify_point(model, np.array([outside, outside], float), with_objective=True)
    inside = range(math.ceil(lb), math.floor(ub) + 1)
    assert accepted and accepted.objective < min(sign * 20 * v - v**-2 for v in inside)


@pytest.mark.unit
@pytest.mark.parametrize("offset", [0.0, 1e8])
def test_solve_does_not_publish_an_exact_bound_beaten_by_an_accepted_point(monkeypatch, offset):
    # Regression: lb = 1.000001 certified (2, 2) although Discopt accepts (1, 1) at
    # 19; near 1e8 the published pair was two ulps, about 3e-8, wide.
    monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "1")
    model = dm.Model("tolerated_domain_solve")
    lb = 1.000001 if offset == 0 else 1
    x0, x1 = (model.integer(f"x{i}", lb=lb, ub=3) for i in range(2))
    model.minimize(offset + 10 * x0 + 10 * x1 - (x0 * x1) ** -0.5)
    result = model.solve(time_limit=60, max_nodes=50)
    assert result.algorithm_route != "diagonal_attainment"


@pytest.mark.unit
def test_bound_without_a_tolerated_integer_still_proves():
    model, _ = _model(lo=0.5, hi=4.4)
    result = _prove(model)
    assert result is not None and result.domain_size == 4


@pytest.mark.unit
def test_outward_pair_wider_than_the_closing_gap_refuses():
    # Near 1e8 the outward-rounded pair is two ulps, about 3e-8, apart: more than
    # the 1e-9 a proved optimum may close with.
    model, (x, y) = _model()
    model.minimize(1e8 + (x - 2) ** 4 + (y - 2) ** 4 - (x * y) ** 0.5)
    assert _prove(model) is None
    model.minimize(1e3 + (x - 2) ** 4 + (y - 2) ** 4 - (x * y) ** 0.5)
    result = _prove(model)
    assert result is not None and 0 <= result.upper - result.lower <= 1e-9
    # 998 is enclosed strictly, so its outward pair is apart: no zero-gap close.
    deadline = time.perf_counter() + 10
    assert prove_diagonal_attainment(model, deadline=deadline, abs_gap_tolerance=0.0) is None
    assert prove_diagonal_attainment(model, deadline=deadline, abs_gap_tolerance=math.inf)


@pytest.mark.unit
def test_native_objective_beating_the_bound_refuses():
    # The enclosure is exact, but the native evaluator rounds 1e16 + 21 - 1e16 to
    # 20: it accepts (1, 1) at 2000000019, 1 below the exact optimum.
    model, (x, y) = _model(lo=1, hi=3)
    model.minimize(1e16 + 10 * x + 10 * y + 1 - 1e16 - (x * y) ** -1 + 2e9)
    accepted = verify_point(model, np.array([1.0, 1.0]), with_objective=True)
    assert accepted and accepted.objective == 2_000_000_019
    assert _prove(model) is None


@pytest.mark.unit
def test_native_rounding_at_another_point_refuses():
    # The witness (2, 2) evaluates exactly, but 2**53 + x + y - 2**53 rounds at
    # (1, 1), which the verifier accepts at 100003, 0.75 below the exact optimum.
    model, (x, y) = _model(lo=1, hi=3)
    big = 2.0**53
    model.minimize(big + x + y - big + 2 * (x - 2) ** 2 + 2 * (y - 2) ** 2 - (x * y) ** -1 + 1e5)
    accepted = verify_point(model, np.array([1.0, 1.0]), with_objective=True)
    assert accepted and accepted.objective == 100003
    assert _prove(model) is None


@pytest.mark.unit
def test_published_objective_far_from_the_native_witness_value_refuses():
    # Near 6e6 the native value at (3, 3) is one ulp below the bound and the
    # published objective one ulp above it: 1.86e-9 apart.
    model, (x, y) = _model(lo=2, hi=3)
    model.minimize(
        6e6 + 7e-10 * (1e16 + 10 * x + 10 * y + 1 - 1e16) - (x * y) ** -1
        + (x - 3) ** 2 + (y - 3) ** 2
    )
    assert _prove(model) is None


@pytest.mark.unit
def test_flattened_sum_rounding_refuses():
    # Cancellation in 1e16 + s - 1e16 lets the verifier accept (2, 3) below the
    # exact optimum at (2, 2).
    model, (x, y) = _model(lo=2, hi=3)
    s = x + y
    model.minimize(
        (1e16 + s - 1e16) - s + 0.125 * (x - 2) ** 2 + 0.125 * (y - 2) ** 2
        - 0.125 * (x * y) ** -1
    )
    assert _prove(model) is None


@pytest.mark.unit
@pytest.mark.parametrize("case", ["underflow", "lowered-power"])
def test_values_near_the_binary64_range_limits_refuse(case):
    # Underflow: a lost half-subnormal is amplified by (2**537 + z)**2 to about
    # 0.5. Lowered power: (a z)**-2 is evaluated as 1 / (a z)**2, which overflows.
    model, (x, y) = _model(lo=1, hi=2)
    if case == "underflow":
        a, c = 2.0**537, 0.625

        def f(z):
            return (((3 - z) * 0.5 * 2.0**-1074) * (a + z)) * (a + z)
    else:
        a, c = 2.0**511, 0.875

        def f(z):
            return (((a * z) ** -2) * (a + z)) * (a + z)
    model.minimize(1e5 + f(x) + f(y) + c * x + c * y - 0.03125 * (x * y) ** -1)
    assert _prove(model) is None


@pytest.mark.unit
def test_subnormal_libm_result_is_charged_four_absolute_ulps():
    # exp(...) is about 12 subnormal ulps; a libm within 4 ulps may return 9,
    # and 2**998 * (2**45 + z) amplifies that past the 1e-9 closing gap.
    model, (x, y) = _model(lo=1, hi=2)

    def f(z):
        return ((dm.exp(-741.953125 + (z - 1) / 64) * 2.0**499) * 2.0**499) * (2.0**45 + z)

    model.minimize(f(x) + f(y) - 2.0**-40 * (x * y) ** -1)
    assert _prove(model) is None


@pytest.mark.unit
def test_quotient_allowance_is_independent_of_ambient_decimal_traps():
    model, (x, y) = _model(lo=1, hi=3)
    model.minimize((x - 2) ** 2 / 3 + (y - 2) ** 2 / 3 - (x * y) ** 0.5)
    expected = _prove(model)
    assert expected is not None
    with localcontext(Context(prec=28, traps=[Inexact])):
        assert _prove(model) == expected


@pytest.mark.unit
def test_sum_merged_across_a_constant_product_refuses():
    # The evaluator drops the * 1 and merges the inner sum into the outer one,
    # losing its small terms at (2, 2).
    model, (x, y) = _model(lo=1, hi=2)
    small = 2.0**-36 * (x + y)
    for _ in range(8):
        small = small + small
    big = 2.0**17 * (x * y)
    model.minimize(
        (big + small * 1 - big) - 2.0**-28 * (x + y) + 2.0**-32 * (x * x + y * y)
        - 2.0**-40 * (x * y) ** -1
    )
    assert verify_point(model, np.array([2.0, 2.0]), with_objective=True).objective < -1e-8
    assert _prove(model) is None


@pytest.mark.unit
@pytest.mark.parametrize("divide", [False, True])
def test_sum_distributed_by_a_constant_factor_refuses(divide):
    # The evaluator distributes S / 2 (and 0.5 * S) over the terms of S, which
    # then meet C in one flattened sum and are rounded away at (3, 3): the
    # verifier accepts it 2e-9 below the exact optimum at (2, 2).
    model, (x, y) = _model(lo=2, hi=3)
    big, tiny, weight = 1.5 * 2.0**18, 0.98 * 2.0**-34, 2.0**-10
    shift = float((Fraction(1, 10**12) - 40 * Fraction(tiny) - Fraction(weight) * 5 / 36) / 2)

    def spread(z):
        total = tiny * (z - 2) ** 2
        for j in range(2, 41):
            total = total + tiny * (z - 2) ** (2 * j)
        return total / 2.0 if divide else 0.5 * total

    model.minimize(
        big + spread(x) + spread(y) + shift * (x - 2) ** 2 + shift * (y - 2) ** 2
        - weight * (x * y) ** -1
    )
    assert _prove(model) is None


@pytest.mark.unit
def test_underflow_inside_a_scaled_sum_refuses(monkeypatch):
    # At z = 2 half a subnormal rounds to zero before the products with 2**499,
    # 2**499 and 2**76 + z; the verifier accepts (2, 2) 0.73 below the bound.
    monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "1")
    a, b, t = 2.0**499, 2.0**76, 2.0**-1074
    model, (x, y) = _model(lo=1, hi=2)

    def f(z):
        return (((((3 - z) * 0.5 * t) * a) * a) + 0) * (b + z)

    model.minimize(1e5 + f(x) + f(y) + 0.625 * x + 0.625 * y - 0.03125 * (x * y) ** -1)
    assert _prove(model) is None
    result = model.solve(time_limit=60, max_nodes=50)
    assert result.algorithm_route != "diagonal_attainment"


@pytest.mark.unit
def test_constants_folded_in_another_order_refuse():
    # The evaluator folds 2**-1074 * 0.5 first, which underflows to zero before
    # the product with 2**498 * (z - 1).
    model, (x, y) = _model(lo=1, hi=2)
    a, t, c, d = 2.0**498, 2.0**-1074, 2.0**-578, 2.0**-581

    def f(z):
        return t * (0.5 * (a * (z - 1)))

    model.minimize(f(x) + f(y) - c * x - c * y - d * (x * y) ** -1)
    assert prove_diagonal_attainment(
        model, deadline=time.perf_counter() + 10, abs_gap_tolerance=2.0**-600
    ) is None


_FEATURE = importlib.import_module("discopt._relax.diagonal_attainment")


def _premise_model():
    return _model()[0]  # a fractional power, so the premise is needed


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


@pytest.mark.unit
@pytest.mark.parametrize(
    "host", [("2.17", "x86_64", 0), ("2.39", "aarch64", 0), ("2.39", "x86_64", 0x400), None]
)
@pytest.mark.unit
def test_libm_premise_refuses_other_hosts(monkeypatch, host):
    fake = None if host is None else (host[0], host[1], lambda: host[2])
    monkeypatch.setattr(_FEATURE, "_libm_host", lambda: fake)
    assert _prove(_premise_model()) is None


@pytest.mark.unit
def test_libm_premise_accepts_a_named_host(monkeypatch):
    monkeypatch.setattr(_FEATURE, "_libm_host", lambda: ("2.34", "x86_64", lambda: 0))
    monkeypatch.setattr(_FEATURE, "_libm_provider", lambda: True)
    monkeypatch.setattr(_FEATURE, "_float_environment", lambda: True)
    assert _prove(_premise_model()) is not None


@pytest.mark.unit
def test_libm_premise_refuses_another_libm_provider(monkeypatch):
    monkeypatch.setattr(_FEATURE, "_libm_provider", lambda: False)
    assert _prove(_premise_model()) is None


@pytest.mark.unit
def test_libm_premise_refuses_flush_to_zero():
    import platform

    if platform.machine() != "x86_64" or not _FEATURE._libm_premise():
        pytest.skip("needs an x86_64 host that meets the premise")
    with _mxcsr(set_bits=0x8040):  # flush-to-zero and denormals-are-zero
        assert not _FEATURE._float_environment()
        assert _prove(_premise_model()) is None
    assert _FEATURE._float_environment()


@pytest.mark.unit
def test_libm_premise_refuses_an_enabled_trap_without_raising():
    import platform

    if platform.machine() != "x86_64" or not _FEATURE._libm_premise():
        pytest.skip("needs an x86_64 host that meets the premise")
    with _mxcsr(clear_bits=0x1000):  # unmask the inexact exception
        enabled = _FEATURE._float_environment()  # integer reads only
    assert not enabled


@pytest.mark.unit
def test_only_the_tape_evaluator_is_trusted(monkeypatch):
    # JAX on CPU flushes subnormals, which the error bound does not cover.
    import discopt._relax.diagonal_attainment as feature

    real = feature.make_evaluator

    class Wrapped:  # evaluates correctly, but is not the tape evaluator
        def __init__(self, model):
            self._inner = real(model)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    model, _ = _model()
    monkeypatch.setattr(feature, "TapeNLPEvaluator", Wrapped)
    monkeypatch.setattr(feature, "make_evaluator", Wrapped)
    assert _prove(model) is not None  # the wrapper itself works
    monkeypatch.undo()
    monkeypatch.setattr(feature, "make_evaluator", Wrapped)
    assert _prove(model) is None


@pytest.mark.unit
def test_native_error_bound_encloses_the_evaluation_at_every_point():
    model, variables = _model(n=3)
    deadline = time.perf_counter() + 10
    nodes, root, domain, _ = _capture(model, deadline)
    error = _native_error(nodes, root, domain, _Intervals(), deadline)
    assert 0 < error < Decimal("1e-12")
    for value in range(domain[0], domain[1] + 1):
        point = np.full(3, float(value))
        native = Decimal.from_float(verify_point(model, point, with_objective=True).objective)
        lower, upper = _evaluate(nodes, root, value, _Intervals(), deadline)
        assert lower - error <= native <= upper + error


@pytest.mark.unit
def test_zero_weight_does_not_hide_undefined_logarithm():
    model, (x, y) = _model(lo=1, hi=3)
    model.minimize(0 * dm.log(x - 1) + 0 * dm.log(y - 1) - (x * y) ** 0.5)
    assert _prove(model) is None


@pytest.mark.unit
def test_tied_diagonals_do_not_authorize_unique_fixing():
    model, (x, y) = _model()
    model.minimize(-((x * y) ** 0))
    assert _prove(model) is None


@pytest.mark.unit
def test_public_bound_sentinel_range_refuses_instead_of_losing_certificate():
    model, (x, y) = _model()
    model.minimize(1e25 + (x - 2) ** 4 + (y - 2) ** 4 - (x * y) ** 0.5)
    assert _prove(model) is None


@pytest.mark.unit
@pytest.mark.parametrize("sign", [-1, 1])
def test_outward_rounding_cannot_step_into_public_sentinel_range(sign):
    model, (x, y) = _model()
    anchor = math.nextafter(sign * 1e19, 0)
    model.minimize(anchor + (x - 2) ** 4 + (y - 2) ** 4 + sign * 1000 - (x * y) ** 0.5)
    assert _prove(model) is None


@pytest.mark.unit
def test_expired_deadline_and_oversized_domain_decline():
    model, _ = _model()
    expired = time.perf_counter() - 1
    assert prove_diagonal_attainment(model, deadline=expired, abs_gap_tolerance=1e-6) is None
    model, _ = _model(hi=100)
    assert _prove(model) is None


@pytest.mark.unit
def test_shared_multiplication_dag_refuses_without_expanding_exponentially():
    model, (x, y) = _model()
    product = x * y
    for _ in range(60):
        product = product * product
    model.minimize(-(product**0.5))
    assert _prove(model) is None


@pytest.mark.unit
@pytest.mark.parametrize("options", [{"nlp_bb": True}, {"presolve": False}])
def test_explicit_search_controls_keep_their_route(monkeypatch, options):
    monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "1")

    def forbidden(*args, **kwargs):
        raise AssertionError("explicit search control reached diagonal recognizer")

    monkeypatch.setattr("discopt._relax.diagonal_attainment.prove_diagonal_attainment", forbidden)
    model = dm.Model("explicit_route")
    x = model.integer("x", lb=1, ub=2)
    model.minimize(x)
    result = model.solve(time_limit=120, max_nodes=3, **options)
    assert result.algorithm_route != "diagonal_attainment"


@pytest.mark.unit
def test_enabled_method_preserves_explicit_option_validation(monkeypatch):
    monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "1")
    model, _ = _model()
    with pytest.raises(ValueError, match="milp_backend='native'"):
        model.solve(time_limit=120, branching_rule="invalid-rule")
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "invalid-backend")
    with pytest.raises(ValueError, match="DISCOPT_LP_MILP_BACKEND"):
        model.solve(time_limit=120)


@pytest.mark.unit
def test_interval_arithmetic_is_independent_of_ambient_decimal_context():
    model, _ = _model(n=3)
    expected = _prove(model)
    with localcontext(Context(prec=2, Emax=9, Emin=-9)):
        assert _prove(model) == expected


@pytest.mark.unit
def test_solver_route_preserves_original_model_and_certifies_interval(monkeypatch):
    monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "1")
    model, variables = _model(n=3)
    objective = model._objective.expression
    domains = [(float(v.lb), float(v.ub)) for v in variables]
    result = model.solve(time_limit=120, deterministic=True, max_nodes=5, threads=1)
    assert result.status == "optimal" and result.gap_certified and result.bound_valid
    assert result.bound_source == "exact_search"
    assert result.algorithm_route == "diagonal_attainment" and result.node_count == 0
    assert result.solver_stats["diagonal_attainment/domain_size"] == 4
    assert [float(result.x[v.name]) for v in variables] == [2, 2, 2]
    assert result.bound <= -math.sqrt(8) <= result.objective
    assert model._objective.expression is objective
    assert domains == [(float(v.lb), float(v.ub)) for v in variables]


@pytest.mark.unit
def test_default_on_and_explicit_off_does_not_call_recognizer(monkeypatch):
    monkeypatch.delenv("DISCOPT_DIAGONAL_ATTAINMENT", raising=False)
    assert SolverTuning().diagonal_attainment is True
    monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "0")
    assert SolverTuning().diagonal_attainment is False

    def forbidden(*args, **kwargs):
        raise AssertionError("off switch reached diagonal recognizer")

    monkeypatch.setattr("discopt._relax.diagonal_attainment.prove_diagonal_attainment", forbidden)
    model = dm.Model("lp")
    x = model.continuous("x", lb=1, ub=2)
    model.minimize(x)
    result = model.solve(tuning=SolverTuning(diagonal_attainment=False), time_limit=120)
    assert result.status == "optimal" and result.objective == pytest.approx(1)


@pytest.mark.unit
def test_new_tuning_switch_preserves_positional_constructor_contract():
    assert SolverTuning(False).node_numerical_dual_bound is False
    parameters = inspect.signature(SolverTuning).parameters
    assert parameters["diagonal_attainment"].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.unit
def test_marker_line_reports_the_gate_once_per_solve(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    # These hooks run first and would print their own refusal lines.
    for other in ("INTEGER_QUADRATIC", "GRID_COUNTS", "REFLECTION_RESCUE", "BINARY_ALIASES"):
        monkeypatch.setenv(f"DISCOPT_{other}", "0")
    model, _ = _model()
    result = model.solve(time_limit=10)
    assert result.bound_source == "exact_search"
    lines = [
        ln for ln in capfd.readouterr().out.splitlines()
        if ln.startswith("[feature] name=diagonal-attainment ")
    ]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[feature\] name=diagonal-attainment applicable=1 acted=1 seconds=\d+\.\d+", lines[0]
    )


@pytest.mark.unit
def test_marker_line_says_a_refused_model_is_not_applicable(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    model, variables = _model()
    model.subject_to(variables[0] + variables[1] <= 5)
    model.solve(time_limit=10, max_nodes=2)
    assert "name=diagonal-attainment applicable=0 acted=0 " in capfd.readouterr().out


@pytest.mark.unit
def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "0")
    model, _ = _model()
    model.solve(time_limit=10, max_nodes=2)
    assert "[feature]" not in capfd.readouterr().out


@pytest.mark.unit
def test_known_points_below_the_bound_refuse():
    # (2.5, 2.5) is not integral but is priced -2.375, below the optimum -2: as a
    # possible incumbent it refuses the proved optimum; the optimum itself does not.
    model, _ = _model()
    deadline = time.perf_counter() + 10
    proved = prove_diagonal_attainment(model, deadline=deadline, abs_gap_tolerance=1e-6)
    assert proved is not None
    # (2, 2 + 2e-9) is priced about 1e-9 below the exact optimum -2: below the
    # optimum minus the closing gap, though not below the weakened bound minus it.
    near = [2.0, 2.0 + 2.0002e-9]
    for start, refused in (([2.5, 2.5], True), ([2.0, 2.0], False), (None, True), (near, True)):
        before = set(vars(model))
        result = prove_diagonal_attainment(
            model, deadline=deadline, abs_gap_tolerance=1e-6, starts=[start]
        )
        assert (result is None) is refused
        if refused:
            assert set(vars(model)) == before


@pytest.mark.unit
def test_solver_passes_start_points_and_the_last_solve(monkeypatch):
    from discopt.solver import solve_model

    monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "1")
    model, variables = _model()
    route = "diagonal_attainment"
    assert solve_model(model, time_limit=20).algorithm_route == route
    cheap = np.array([2.5, 2.5])
    assert solve_model(model, time_limit=20, initial_point=cheap).algorithm_route != route
    warm = {"x": cheap}
    assert solve_model(model, time_limit=20, warm_start=warm).algorithm_route != route
    # The model's last solve is a known point while the model is unchanged.
    first = model.solve(time_limit=20, threads=1)
    assert first.algorithm_route == route
    first.x = {v.name: np.asarray(2.5) for v in variables}
    assert model.solve(time_limit=20, threads=1).algorithm_route != route
