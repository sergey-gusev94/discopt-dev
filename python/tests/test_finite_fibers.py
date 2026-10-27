"""Complete finite proofs against independent exhaustive original formulas."""

import math
import random
import subprocess
import sys
import time
from fractions import Fraction as F
from itertools import product

import discopt.modeling as dm
import pytest
from discopt.solvers.finite_fibers import _Budget, _quadratic_segments, prove


def proof(model, **kwargs):
    return prove(model, deadline=time.perf_counter() + 5, **kwargs)


def test_quadratic_feasible_intervals_match_integer_grid():
    rng = random.Random(825)
    budget = _Budget(math.inf)
    for _ in range(1500):
        a, b, c = (rng.randrange(-30, 31) for _ in range(3))
        lower = rng.randrange(-20, 1)
        upper = rng.randrange(0, 21)
        intervals = _quadratic_segments(a, b, c, lower, upper, budget)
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


def test_default_switch_does_not_import_feature(monkeypatch):
    monkeypatch.delenv("DISCOPT_FINITE_FIBERS", raising=False)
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
