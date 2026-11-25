"""Complete finite proofs against independent exhaustive original formulas."""

import math
import random
import re
import subprocess
import sys
import time
from fractions import Fraction as F
from itertools import product

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solvers.finite_fibers import (
    _Budget,
    _Decline,
    _Polynomial,
    _quadratic_segments,
    _row_possible,
    prove,
    solve,
)


def proof(model, **kwargs):
    return prove(model, deadline=time.perf_counter() + 5, **kwargs)


def test_quadratic_feasible_intervals_match_integer_grid():
    rng = random.Random(825)
    budget = _Budget(math.inf)
    for _ in range(1500):
        a, b, c = (rng.randrange(-30, 31) for _ in range(3))
        lower = rng.randrange(-20, 1)
        upper = rng.randrange(0, 21)
        intervals = _quadratic_segments(a, b, c, lower, upper, lambda x: 0, budget)
        actual = {x for lo, hi in intervals for x in range(lo, hi + 1)}
        expected = {x for x in range(lower, upper + 1) if a * x * x + b * x + c <= 0}
        assert actual == expected


@pytest.mark.parametrize("maximize", [False, True])
def test_constrained_quadratic_fibers_match_complete_original_grid(maximize):
    rng = random.Random(926)
    for _ in range(25):
        m = dm.Model()
        x = m.integer("x", lb=-3, ub=4)
        y = m.integer("y", lb=-2, ub=5)
        a, b, c, d = (rng.randrange(-5, 6) for _ in range(4))

        def f(x, y):
            return a * x * x + b * x * y + c * y * y + d * x

        expression = a * x * x + b * x * y + c * y * y + d * x
        (m.maximize if maximize else m.minimize)(expression)
        m.subject_to(x * x + y * y <= 17)
        m.subject_to(x - y >= -3)
        r = proof(m)
        assert r is not None
        sign, value, point, *_ = r
        expected = (max if maximize else min)(
            f(i, j)
            for i in range(-3, 5)
            for j in range(-2, 6)
            if i * i + j * j <= 17 and i - j >= -3
        )
        assert sign * value == expected
        assert f(*point) == expected


def test_high_degree_other_coordinate_uses_quadratic_fiber():
    m = dm.Model()
    x = m.integer("x", lb=0, ub=200)
    y = m.integer("y", lb=0, ub=200)
    m.minimize(100 * (-((x + 0.6) ** 2) + 0.5 + y) ** 2 + (0.4 - x) ** 2)
    r = proof(m)
    assert r is not None and r[2] == (F(1), F(2))

    def exact(x, y):
        return 100 * (-((F(x) + F(0.6)) ** 2) + F(0.5) + y) ** 2 + (F(0.4) - x) ** 2

    assert r[1] == min(exact(x, y) for x in range(12) for y in range(200 + 1))
    assert r[4] == 201


def _ratio_model(encoding=None):
    m = dm.Model()
    xs = []
    for i in range(4):
        if encoding is None:
            xs.append(m.integer(f"x{i}", lb=2, ub=6))
        else:
            x = m.continuous(f"x{i}", lb=2, ub=6)
            xs.append(x)
            if encoding == "bits":
                bits = [m.binary(f"b{i}_{k}") for k in range(3)]
                m.subject_to(x == sum(2**k * b for k, b in enumerate(bits)))
            else:
                z = m.integer(f"z{i}", lb=2, ub=6)
                m.subject_to(x == z)
    m.minimize((0.31 - xs[0] * xs[1] / (xs[2] * xs[3])) ** 2)
    return m


@pytest.mark.parametrize("encoding", [None, "bits", "copies"])
def test_product_image_and_private_decoding_match_full_grid(encoding):
    m = _ratio_model(encoding)
    r = proof(m)
    assert r is not None and r[3] == "product-image"
    expected = min(
        (F(0.31) - F(a * b, c * d)) ** 2 for a, b, c, d in product(range(2, 7), repeat=4)
    )
    assert r[1] == expected
    # A table has at most25 distinct products; no625-pair cross product needed.
    assert r[4] <= 50


@pytest.mark.parametrize("maximize", [False, True])
def test_signed_product_images_include_linear_and_concave_objectives(maximize):
    rng = random.Random(527)
    for _ in range(20):
        m = dm.Model()
        x = m.integer("x", lb=-3, ub=3)
        y = m.integer("y", lb=-4, ub=2)
        a, b, c = (rng.randrange(-7, 8) for _ in range(3))
        expression = a * (x * y) ** 2 + b * x * y + c
        (m.maximize if maximize else m.minimize)(expression)
        r = proof(m)
        assert r is not None
        expected = (max if maximize else min)(
            a * (i * j) ** 2 + b * i * j + c for i in range(-3, 4) for j in range(-4, 3)
        )
        assert r[0] * r[1] == expected


def test_encoded_bits_used_by_another_row_are_not_discarded():
    m = _ratio_model("bits")
    # A hidden coupling invalidates independent image domains.
    m.subject_to(m._variables[1] + m._variables[5] <= 0)
    r = proof(m)
    assert r is None  # the original twelve-bit core exceeds the eight-core cap


def test_small_coupled_encodings_use_original_exact_fibers():
    m = dm.Model()
    ys, bits = [], []
    for group in range(2):
        y = m.continuous(f"y{group}", lb=0, ub=3)
        bs = [m.binary(f"b{group}_{k}") for k in range(2)]
        m.subject_to(y == bs[0] + 2 * bs[1])
        ys.append(y)
        bits.append(bs)
    m.subject_to(bits[0][0] + bits[1][0] <= 0)
    m.minimize((ys[0] - 1) ** 2 + (ys[1] - 1) ** 2)
    r = proof(m)
    assert r is not None and r[3] == "rational-fibers" and r[1] == 2


def test_unique_rational_triangular_lift_matches_original_grid():
    m = dm.Model()
    x = m.integer("x", lb=-2, ub=4)
    y = m.integer("y", lb=-2, ub=3)
    z = m.continuous("z")
    w = m.continuous("w")
    m.subject_to(3 * z == x * x + y)
    m.subject_to(2 * w == z * y + 1)
    m.subject_to(w >= -1)
    m.minimize((z - 1) ** 2 + w * w - x)
    r = proof(m)
    assert r is not None
    options = []
    for i, j in product(range(-2, 5), range(-2, 4)):
        z, w = F(i * i + j, 3), (F(i * i + j, 3) * j + 1) / 2
        if w >= -1:
            options.append(((z - 1) ** 2 + w * w - i, (F(i), F(j), z, w)))
    assert r[1] == min(v for v, _ in options)
    assert r[2] in [p for v, p in options if v == r[1]]


def test_undetermined_continuous_fiber_declines():
    m = dm.Model()
    x = m.integer("x", lb=0, ub=2)
    y = m.continuous("y", lb=0, ub=1)
    m.minimize(x - y)
    assert proof(m) is None


@pytest.mark.parametrize("hidden", ["log", "division"])
def test_zero_multiplier_preserves_domains_and_unsupported_nodes(hidden):
    m = dm.Model()
    x = m.integer("x", lb=-5, ub=5)
    if hidden == "log":
        m.minimize(x * x + 0 * dm.log(x))
        assert proof(m) is None
    else:
        m.minimize(x * x + 0 / x)
        r = proof(m)
        assert r is not None and r[1] == 1 and abs(r[2][0]) == 1


def test_private_integer_copy_does_not_erase_child_denominator_holes(monkeypatch):
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    m = dm.Model()
    y = m.continuous("y", lb=-3, ub=3)
    z = m.integer("z", lb=-3, ub=3)
    m.subject_to(y == z)
    m.minimize(y * y + 0 / z)
    r = proof(m)
    assert r is not None and r[1] == 1 and abs(r[2][0]) == 1
    result = m.solve(time_limit=30, threads=1)
    assert result.status == "optimal" and result.objective == result.bound == 1


def test_binary_encoding_does_not_erase_hidden_bit_denominator():
    m = dm.Model()
    y = m.continuous("y", lb=0, ub=7)
    bits = [m.binary(f"b{k}") for k in range(3)]
    m.subject_to(y == sum(2**k * b for k, b in enumerate(bits)))
    m.minimize(y * y + 0 / bits[0])
    r = proof(m)
    assert r is not None and r[1] == 1 and r[2][1] == 1


def test_two_private_copies_of_one_image_retain_both_domains(monkeypatch):
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    m = dm.Model()
    y = m.continuous("y", lb=0, ub=10)
    z = m.integer("z", lb=0, ub=3)
    w = m.integer("w", lb=0, ub=10)
    m.subject_to(y == z)
    m.subject_to(y == w)
    m.minimize((y - 5) ** 2)
    r = proof(m)
    assert r is not None and r[1] == 4 and r[2] == (F(3), F(3), F(3))
    result = m.solve(time_limit=30, threads=1)
    assert result.status == "optimal" and result.objective == result.bound == 4


def test_expired_and_work_limited_searches_publish_nothing():
    m = _ratio_model()
    assert prove(m, deadline=time.perf_counter() - 1) is None
    assert proof(m, max_work=10) is None


def test_discrete_source_types_and_non_algebraic_rows_decline():
    m = _ratio_model()
    m.either_or([[m._variables[0] >= 5], [m._variables[0] <= 2]])
    assert proof(m) is None


def test_flag_routes_public_solve_and_retains_safe_bound(monkeypatch):
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    m = _ratio_model()
    r = m.solve(time_limit=30, threads=1)
    assert r.status == "optimal" and r.bound_valid and r.gap_certified
    assert r.bound_source == "exact_search"
    assert r.algorithm_route == "finite-fibers:product-image"
    assert r.solver_stats["finite_fibers/activated"] == 1
    exact = proof(m)[1]
    assert F(r.bound) <= exact <= F(r.objective)


def test_off_switch_does_not_import_feature(monkeypatch):
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "0")
    program = """
import sys
import discopt.modeling as dm
m = dm.Model()
x = m.continuous('x', lb=0, ub=1)
m.minimize(x)
m.solve(time_limit=30, threads=1)
assert 'discopt.solvers.finite_fibers' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", program], check=True, timeout=60)


def test_nonrepresentable_rational_witness_declines_publication():
    from discopt.solvers.finite_fibers import solve

    m = dm.Model()
    x = m.integer("x", lb=0, ub=2)
    y = m.continuous("y")
    m.subject_to(3 * y == x + 1)
    m.minimize(x * x + y * y)
    assert proof(m) is not None
    assert (
        solve(
            m,
            solve_started=time.perf_counter(),
            time_limit=30,
            gap_tolerance=1e-4,
            abs_gap_tolerance=1e-6,
        )
        is None
    )


def test_shared_expression_dag_hits_degree_limit_without_tree_expansion():
    m = dm.Model()
    x = m.integer("x", lb=0, ub=2)
    e = x + 1
    for _ in range(100):
        e = e * e
    m.minimize(e)
    assert proof(m, max_work=10000) is None


def test_triangular_power_growth_refuses_before_unbounded_integer_allocation():
    m = dm.Model()
    x = m.integer("x", lb=2, ub=3)
    previous = x
    for k in range(8):
        y = m.continuous(f"y{k}")
        m.subject_to(y == previous**8)
        previous = y
    m.minimize(previous)
    assert proof(m) is None


def test_common_polynomial_scale_is_bounded_before_materialization():
    from discopt.solvers.finite_fibers import _Decline, _Polynomial

    # Small coprime coefficients can still have an enormous common scale.
    denominators = []
    candidate = 2**250 + 1
    while len(denominators) < 20:
        if all(math.gcd(candidate, p) == 1 for p in denominators):
            denominators.append(candidate)
        candidate += 2
    values = {(k,): F(1, p) for k, p in enumerate(denominators)}
    with pytest.raises(_Decline, match="common polynomial scale"):
        _Polynomial.from_rationals(values, _Budget(math.inf))


def test_source_with_many_large_coprime_denominators_declines():
    from discopt.modeling.core import Constant

    m = dm.Model()
    xs = [m.integer(f"x{k}", lb=1, ub=2) for k in range(5)]
    denominators = []
    candidate = 2**52 + 1
    while len(denominators) < 32:
        if all(math.gcd(candidate, p) == 1 for p in denominators):
            denominators.append(candidate)
        candidate += 2
    terms = []
    for mask, denominator in enumerate(denominators):
        monomial = Constant(1)
        for k, x in enumerate(xs):
            if mask & (1 << k):
                monomial = monomial * x
        terms.append(monomial / ((Constant(denominator) ** 8) ** 8))
    m.minimize(sum(terms))
    assert proof(m) is None


def test_custom_callback_retains_owning_search(monkeypatch):
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    import discopt.solvers.finite_fibers as ff

    def forbidden(*args, **kwargs):
        pytest.fail("a callback solve must not enter the complete finite route")

    monkeypatch.setattr(ff, "solve", forbidden)
    m = dm.Model()
    x = m.integer("x", lb=0, ub=2)
    m.minimize(x)
    r = m.solve(time_limit=30, max_nodes=3, incumbent_callback=lambda *args, **kwargs: True)
    assert r.algorithm_route != "finite-fibers:rational-fibers"


def _integer_model(row, objective=lambda x: (x - 10) ** 2, ub=10):
    model = dm.Model()
    x = model.integer("x", lb=0, ub=ub)
    model.subject_to(row(x))
    model.minimize(objective(x))
    return model


@pytest.mark.parametrize(
    "row",
    [
        lambda x: 0.1 * x <= 0.3,  # 0.1 * 3 exceeds 0.3 by 2.8e-17 as stored
        lambda x: 0.1 * x == 0.3,
        lambda x: -0.1 * x >= -0.3,
        lambda x: 0.1 * x * x <= 0.9,  # a quadratic fiber: 0.1 * 9 exceeds 0.9
    ],
    ids=["le", "eq", "ge", "quadratic"],
)
def test_a_row_inside_the_solver_tolerance_refuses(row):
    assert proof(_integer_model(row)) is None


def test_refusing_keeps_the_answer_the_ordinary_solve_gives(monkeypatch):
    """The exact test alone reported 64 at x = 2."""
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    result = _integer_model(lambda x: 0.1 * x <= 0.3).solve(time_limit=30)
    assert not str(result.algorithm_route).startswith("finite-fibers")
    assert result.objective == pytest.approx(49.0, abs=1e-6)


def test_an_equality_inside_the_solver_tolerance_is_not_infeasible(monkeypatch):
    """The exact test alone reported infeasible; x = 3 is accepted and gives 9."""
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    result = _integer_model(lambda x: 0.1 * x == 0.3, lambda x: x**2, 5).solve(time_limit=30)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(9.0, abs=1e-6)


def test_a_false_constant_equality_inside_the_tolerance_refuses():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=4)
    y = model.integer("y", lb=3, ub=3)
    model.subject_to(0.1 * y == 0.3)
    model.minimize((x - 2) ** 2)
    assert proof(model) is None


@pytest.mark.parametrize(
    "row,expected",
    [
        (lambda x: 0.25 * x <= 0.5, 64),  # x = 3 misses by 0.25; x = 2 holds exactly
        (lambda x: 0.25 * x <= 0.75, 49),  # x = 3 holds exactly
        (lambda x: 0.25 * x * x <= 2.25, 49),  # a quadratic fiber, holds exactly at 3
        (lambda x: 0.25 * x * x <= 1.0, 64),  # a quadratic fiber, x = 3 clearly fails
    ],
    ids=["clear", "exact", "quadratic-exact", "quadratic-clear"],
)
def test_rows_outside_the_grey_zone_still_decide(row, expected):
    answer = proof(_integer_model(row))
    assert answer is not None
    assert answer[1] == expected


@pytest.mark.parametrize("ub", [0.3 / 0.1, 3 - 1e-9], ids=["decimal", "short"])
def test_a_bound_just_past_an_integer_refuses(ub):
    """0.3 / 0.1 is stored as 2.9999999999999996, whose exact floor is 2."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=ub)
    model.minimize((x - 10) ** 2)
    assert proof(model) is None


def test_an_exact_integer_bound_does_not_refuse_below_the_verifier_allowance():
    model = dm.Model()
    x = model.integer("x", lb=-4_000, ub=4_000)
    model.minimize((x - 2) ** 2)
    answer = proof(model)
    assert answer is not None
    assert answer[1] == 0


@pytest.mark.parametrize(
    "lb, ub, outside",
    [(100.001, 110, 100.0), (0, 500_000, 500_001.0), (1234.1234233423343, 1240, 1234.00001)],
    ids=["near", "large", "rounding"],
)
def test_an_integer_the_verifiers_bound_allowance_admits_refuses(lb, ub, outside):
    """The bound check accepts x = 100 under lb = 100.001, x = 500_001 under ub = 500_000,
    and x = 1234.00001 under lb = 1234.1234233423343 only through its own rounding."""
    from discopt.validation.feasibility import check_variable_bounds

    model = dm.Model()
    x = model.integer("x", lb=lb, ub=ub)
    model.minimize((x - 2) ** 2)
    assert check_variable_bounds(model, np.array([outside])).ok
    assert proof(model) is None


def test_a_fixed_integer_whose_neighbour_the_verifier_accepts_refuses():
    from discopt.validation.feasibility import check_variable_bounds

    model = dm.Model()
    x = model.integer("x", lb=500_000, ub=500_000)
    y = model.integer("y", lb=0, ub=3)
    model.minimize(x + y**2)
    assert check_variable_bounds(model, np.array([499_999.0, 0.0])).ok
    assert proof(model) is None


def test_the_callers_tolerance_and_start_points_decide_publication():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=10)
    model.minimize((x - 2.4) ** 2)
    options = dict(solve_started=time.perf_counter(), time_limit=10, gap_tolerance=1e-4)
    assert solve(model, abs_gap_tolerance=1e-6, **options) is not None
    # A fractional start point prices below the integer optimum.
    assert solve(model, abs_gap_tolerance=1e-6, starts=[np.array([2.4])], **options) is None
    assert solve(model, abs_gap_tolerance=1e-6, starts=[np.array([3.0])], **options) is not None


def _row(values):
    return _Polynomial.from_rationals(values, _Budget(math.inf))


def test_interval_pruning_removes_only_what_the_whole_box_clearly_misses():
    budget = _Budget(math.inf)
    # 0.1 * x - 0.3 on x = 3 is above zero by 2.8e-17.
    row = _row({(1,): F(0.1), (0,): -F(0.3)})
    assert _row_possible(row, "<=", [(F(3), F(3))], budget) is True  # kept for the point tests
    assert _row_possible(row, "<=", [(F(2), F(2))], budget) is True
    assert _row_possible(row, "<=", [(F(4), F(4))], budget) is False
    assert _row_possible(row, ">=", [(F(4), F(4))], budget) is True


def test_a_value_pruning_keeps_is_still_refused_at_the_point():
    """Two coordinates, so pruning runs before the fiber: x + y = 3 is inside the tolerance."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=5)
    y = model.integer("y", lb=0, ub=5)
    model.subject_to(0.1 * x + 0.1 * y <= 0.3)
    model.minimize((x - 2) ** 2 + (y - 2) ** 2)
    assert proof(model) is None


def test_a_wide_box_does_not_refuse_integer_rows():
    """Every miss is at least 1, far below the margin at the corner of the box (nvs11)."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=200)
    y = model.integer("y", lb=0, ub=200)
    model.subject_to(5 * x**2 + 10 * x * y + 8 * y**2 <= 1000)
    model.minimize(-(x**2) - 2 * y)
    answer = proof(model)
    assert answer is not None
    exact = min(
        -(a**2) - 2 * b
        for a in range(0, 15)
        for b in range(0, 15)
        if 5 * a * a + 10 * a * b + 8 * b * b <= 1000
    )
    assert answer[1] == exact


def test_quadratic_fiber_judges_each_excluded_value_by_its_own_margin():
    budget = _Budget(math.inf)
    # x * x - 9 <= 0 on [0, 10]: 4 misses by 7 and 5 by 16.
    assert _quadratic_segments(1, 0, -9, 0, 10, lambda x: 1, budget) == [(0, 3)]
    with pytest.raises(_Decline):
        _quadratic_segments(1, 0, -9, 0, 10, lambda x: 8, budget)
    # A margin that grows with x does not refuse: 4 misses by more than 4, and 5 by more than 10.
    assert _quadratic_segments(1, 0, -9, 0, 10, lambda x: x, budget) == [(0, 3)]
    # A margin that catches an excluded value further out does: 5 misses by 16.
    with pytest.raises(_Decline):
        _quadratic_segments(
            1, 0, -9, 0, 10, lambda x: 17 if x == 5 else 18 if x == 10 else 1, budget
        )
    # The whole domain is excluded, by at least 7 at x = 4.
    assert _quadratic_segments(1, 0, -9, 4, 10, lambda x: 1, budget) == []
    with pytest.raises(_Decline):
        _quadratic_segments(1, 0, -9, 4, 10, lambda x: 8, budget)


def _amplified_noise():
    """y == 1e16 * (0.1 * x - 0.3) * (x - 2) makes y 0.28 at x = 3, past its bound of 0.1."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=5)
    y = model.continuous("y", lb=0, ub=0.1)
    model.subject_to(y == 1e16 * (0.1 * x - 0.3) * (x - 2))
    model.minimize((x - 2.625) ** 2)
    return model, 0.140625


def _chained_noise():
    """The 2.8e-17 in y1 reaches y3 as 2.8e-3 through two equalities, and y3 <= 0 reads it."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=1)
    y1, y2, y3 = (model.continuous(f"y{i}", lb=-1, ub=1) for i in (1, 2, 3))
    model.subject_to(y1 == 0.1 * x + 0.2 * x - 0.3 * x)
    model.subject_to(y2 == 1e7 * y1)
    model.subject_to(y3 == 1e7 * y2)
    model.subject_to(y3 <= 0)
    model.minimize((x - 5) ** 2)
    return model, 16.0


def _cancelling_noise():
    """y2 == 1e14 * y1 - 3e13 * x is 1.7e-3 at x = 1, not 0, and y2 <= 1e-5 reads it."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=1)
    y1, y2 = (model.continuous(f"y{i}", lb=-1, ub=1) for i in (1, 2))
    model.subject_to(y1 == 0.1 * x + 0.2 * x)
    model.subject_to(y2 == 1e14 * y1 - 3e13 * x)
    model.subject_to(y2 <= 1e-5)
    model.minimize((x - 5) ** 2)
    return model, 16.0


@pytest.mark.parametrize("build", [_amplified_noise, _chained_noise, _cancelling_noise])
def test_noise_amplified_through_equalities_refuses(build):
    assert proof(build()[0]) is None


@pytest.mark.parametrize("build", [_amplified_noise, _chained_noise, _cancelling_noise])
def test_amplified_noise_keeps_the_answer_the_ordinary_solve_gives(monkeypatch, build):
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    model, expected = build()
    result = model.solve(time_limit=30, threads=1)
    assert not str(result.algorithm_route).startswith("finite-fibers")
    assert result.objective == pytest.approx(expected, abs=1e-6)


def test_a_completed_column_clearly_outside_its_bound_is_still_excluded():
    """y == x * x is exact, and its margin is far below the miss at every excluded x."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=5)
    y = model.continuous("y", lb=0, ub=4)
    model.subject_to(y == x * x)
    model.minimize((x - 5) ** 2)
    answer = proof(model)
    assert answer is not None
    assert answer[1] == 9


def test_a_row_on_a_completed_column_within_its_radius_refuses():
    """At x = 2, y = 1.9 misses the equality by 9e-5, so the solver accepts it with y <= 1.9."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=2)
    y = model.continuous("y", lb=-10, ub=10)
    model.subject_to(1e-3 * y == 1e-3 * x - 1e-5)
    model.subject_to(y <= 1.9)
    model.minimize((x - 2) ** 2)
    assert proof(model) is None


def _chained_objective(objective, *rows):
    """y3 reads 2.8e-3 at x = 1 in exact arithmetic, but rounding in y1 reaches it amplified."""
    model = dm.Model()
    x = model.integer("x", lb=0, ub=1)
    y1, y2, y3 = (model.continuous(f"y{i}", lb=0, ub=1) for i in (1, 2, 3))
    model.subject_to(y1 == 0.1 * x + 0.2 * x - 0.3 * x)
    model.subject_to(y2 == 1e7 * y1)
    model.subject_to(y3 == 1e7 * y2)
    for row in rows:
        model.subject_to(row(x))
    model.minimize(objective(x, y3))
    return model


@pytest.mark.parametrize(
    "objective,expected",
    [
        (lambda x, y3: (x - 5) ** 2 + 1e4 * y3, 16.0),
        (lambda x, y3: 10000 * y3 + (x - 1) ** 2, 0.0),
    ],
    ids=["16-not-25", "0-not-1"],
)
def test_rounding_that_can_change_the_winner_refuses(monkeypatch, objective, expected):
    assert proof(_chained_objective(objective)) is None
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    result = _chained_objective(objective).solve(time_limit=30, threads=1)
    assert not str(result.algorithm_route).startswith("finite-fibers")
    assert result.objective == pytest.approx(expected, abs=1e-3)


def test_rounding_above_the_gap_tolerance_refuses_with_no_rival(monkeypatch):
    """Only x = 1 is feasible, so there is no lead, but rounding moves the objective far."""

    def build():
        return _chained_objective(lambda x, y3: 1e4 * y3 + x * x, lambda x: x >= 1)

    assert proof(build()) is not None
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    result = build().solve(time_limit=30, threads=1)
    assert not str(result.algorithm_route).startswith("finite-fibers")


def test_an_objective_carrier_with_a_clear_lead_still_acts(monkeypatch):
    """y == x * x has rounding far below the gap tolerance and below the lead of 1."""
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    model = dm.Model()
    x = model.integer("x", lb=0, ub=3)
    y = model.continuous("y", lb=0, ub=9)
    model.subject_to(y == x * x)
    model.minimize(y - 2 * x)
    result = model.solve(time_limit=30, threads=1)
    assert str(result.algorithm_route).startswith("finite-fibers")
    assert result.objective == pytest.approx(-1.0, abs=1e-9)


def test_a_tied_rival_with_a_wide_reach_goes_to_the_gap_test(monkeypatch):
    """x = 0 and x = 1 tie at 0 exactly, and only x = 1 has terms of 1e12 behind its column."""
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    model = dm.Model()
    x = model.integer("x", lb=0, ub=1)
    y = model.continuous("y", lb=0, ub=1)
    model.subject_to(y == 1e12 * x * x - (1e12 - 1) * x)
    model.minimize(y - x + x * x - x)
    assert proof(model) is not None
    assert not str(model.solve(time_limit=30, threads=1).algorithm_route).startswith(
        "finite-fibers"
    )


def _marker_model():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=10)
    model.minimize((x - 3) ** 2)
    return model


def test_marker_line_reports_the_gate_once_per_solve(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    # integer-quadratic and dual-gap budgets run first and would solve this
    # model themselves.
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "0")
    monkeypatch.setattr("discopt.modeling.core._DUALGAP_ENABLED", False)
    result = _marker_model().solve(time_limit=10)
    assert str(result.algorithm_route).startswith("finite-fibers")
    out = capfd.readouterr().out.splitlines()
    lines = [ln for ln in out if ln.startswith("[feature] name=finite-fibers ")]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[feature\] name=finite-fibers applicable=1 acted=1 seconds=\d+\.\d+", lines[0]
    )


def test_marker_line_says_a_refused_model_is_not_applicable(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x**2)
    started = time.perf_counter()
    result = solve(
        model, solve_started=started, time_limit=5, gap_tolerance=1e-4, abs_gap_tolerance=1e-6
    )
    assert result is None
    assert "name=finite-fibers applicable=0 acted=0 " in capfd.readouterr().out


def test_the_method_is_on_by_default(monkeypatch):
    monkeypatch.delenv("DISCOPT_FINITE_FIBERS", raising=False)
    # integer-quadratic and dual-gap budgets run first and would solve this
    # model themselves.
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "0")
    monkeypatch.setattr("discopt.modeling.core._DUALGAP_ENABLED", False)
    result = _marker_model().solve(time_limit=10)
    assert str(result.algorithm_route).startswith("finite-fibers")


def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "0")
    _marker_model().solve(time_limit=10)
    assert "name=finite-fibers" not in capfd.readouterr().out


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("tight", [False, True])
def test_native_witness_cancellation_does_not_depend_on_cached_tapes(
    monkeypatch, maximize, tight
):
    """The written objective cancels catastrophically; the solve canonicalizes it.

    A tape cached before the solve (here by ``verify_point``) used to survive that
    rewrite, so the native witness check read the rounded written form and the
    feature refused only when the caller had verified a point first. The result
    must not depend on that history, and the native check after the solve reads
    the canonical form, whose value is the exact one.
    """
    import numpy as np
    from discopt.validation.feasibility import verify_point

    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")

    def solved(verify_first):
        m = dm.Model()
        x = m.integer("x", lb=1, ub=2)
        large = 2.0 ** (26 if tight else 54)
        middle = (2.0**-30) * x * x if tight else x * x
        expression = (10 if tight else 1e12) - ((large * x) * x + middle - large * (x * x))
        (m.maximize if maximize else m.minimize)(-expression if maximize else expression)
        if verify_first:
            verify_point(m, np.array([2.0]), with_objective=True)
        result = m.solve(time_limit=10, threads=1, initial_solution={x: 2.0},
                         gap_tolerance=0 if tight else 1e-4,
                         abs_gap_tolerance=1e-9 if tight else 1e-6)
        native = verify_point(m, np.array([2.0]), with_objective=True).objective
        return result, native

    exact = float((F(10) - F(4) * F(2.0**-30)) if tight else F(10**12) - 4)
    exact = -exact if maximize else exact
    first, native_first = solved(True)
    fresh, native_fresh = solved(False)
    assert (first.status, first.algorithm_route, first.objective) == (
        fresh.status, fresh.algorithm_route, fresh.objective
    )
    assert str(fresh.algorithm_route).startswith("finite-fibers")
    assert native_first == native_fresh == pytest.approx(exact, abs=1e-9, rel=0)


def test_native_objective_far_from_the_exact_value_refuses():
    """Not a cancellation the canonicalization removes: (1e12 + 0.1) * x * x is
    evaluated natively about 6e-4 from its exact value, so the proof refuses."""
    import time

    import numpy as np
    from discopt.solvers.finite_fibers import solve as solve_finite_fibers
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.integer("x", lb=3, ub=4)
    m.minimize((1e12 + 0.1) * x * x)
    m._canonicalize_like_terms()
    native = verify_point(m, np.array([3.0]), with_objective=True).objective
    assert abs(F(native) - 9 * F(1e12 + 0.1)) > F(1, 10**9)
    assert solve_finite_fibers(
        m, solve_started=time.perf_counter(), time_limit=10,
        gap_tolerance=1e-4, abs_gap_tolerance=1e-6,
    ) is None


@pytest.mark.parametrize("maximize", [False, True])
def test_native_witness_objective_is_reported(maximize):
    import numpy as np
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.integer("x", lb=1, ub=2)
    expression = (x / 3.0) ** 2
    (m.maximize if maximize else m.minimize)(-expression if maximize else expression)
    native = verify_point(m, np.array([1.0]), with_objective=True)
    assert native.ok
    result = solve(m, solve_started=time.perf_counter(), time_limit=10,
                   gap_tolerance=1e-4, abs_gap_tolerance=1e-6)
    assert result is not None
    assert result.objective == native.objective
