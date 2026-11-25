"""Independent contracts for original-model quadratic certificates."""

import math
import os
from fractions import Fraction as F

import numpy as np
import pytest
from discopt._relax.dual_gap_budgets import (
    Engine,
    Interval,
    Refuse,
    Work,
    _rounded,
    capture,
    step,
)
from discopt.modeling.core import Model

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def default_solver_environment(monkeypatch):
    # Collection can install backend selectors (for example the reduced-LP
    # scipy backend). These tests exercise this entry step's default route.
    for key in list(os.environ):
        if key.startswith("DISCOPT_") and key not in {
            "DISCOPT_DUAL_GAP_BUDGETS",
            "DISCOPT_FEATURE_MARKERS",
        }:
            monkeypatch.delenv(key)


def engine(model):
    w = Work()
    source = capture(model, w)
    e = Engine(source)
    e.w = w
    e.iv = Interval(w)
    return e


@pytest.mark.parametrize("center", [-2.25, -0.5, 0.25, 1.25, 2.5])
def test_integer_optimum_against_brute_force(center):
    m = Model()
    x = m.integer("x", lb=-3, ub=3)
    m.minimize((x - center) ** 2)
    got = engine(m).run()
    exact = min((F(i) - F(center)) ** 2 for i in range(-3, 4))
    assert got.value == exact and got.exact_lower <= exact
    assert exact - got.exact_lower < F(1, 2**50)
    assert got.lower <= exact
    assert got.counters["completed"] > 0


def test_tolerance_band_leaf_blocks_exact_completion():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.subject_to(x >= 1.0000000005)
    m.minimize((x - 1) ** 2)
    from discopt.validation.feasibility import verify_point

    assert verify_point(m, np.asarray([1.0]), with_objective=True).ok
    got = engine(m).run()
    assert got.counters["ambiguous"] > 0 and got.value is None
    assert got.lower <= 0


def test_equal_optima_refuse_single_tuple_fixing():
    for center in [0.5, 0.5000001]:
        m = Model()
        x = m.integer("x", lb=0, ub=1)
        m.minimize((x - center) ** 2)
        got = engine(m).run()
        # A second distinct tuple blocks fixing even when its value differs
        # from the exact winner but lies inside the objective allowance.
        assert got.counters["ties"] and got.counters["fixings"] == 0
        assert got.value == min(F(center) ** 2, (1 - F(center)) ** 2)


def test_rounded_bound_violation_is_not_an_exact_winner():
    from discopt.validation.feasibility import verify_point

    for lower, integer in [(0.0000005, 0), (1.00005, 1)]:
        m = Model()
        x = m.integer("x", lb=lower, ub=integer + 2)
        m.minimize((x - integer) ** 2)
        assert verify_point(m, np.asarray([float(integer)]), with_objective=True).ok
        got = engine(m).run()
        assert got.value is None and got.lower <= 0
        assert got.counters["ambiguous"] > 0


def test_cancellation_envelope_covers_an_accepted_integer():
    m = Model()
    x = m.integer("x", lb=0, ub=2)
    m.subject_to((2**60 * x + x) - 2**60 * x <= 0)
    m.minimize((x - 1) ** 2)
    e = engine(m)
    e.setup()
    assert e.eta[0] > 1
    try:
        e.rounds()
    except Refuse:
        pass
    assert e.result.lower is None or e.result.lower <= 0


@pytest.mark.parametrize("operation", ["add", "sub", "mul", "div", "square"])
def test_nonfinite_intervals_refuse(operation):
    iv = Interval(Work())
    with pytest.raises(Refuse):
        if operation == "square":
            iv.square((math.nan, math.nan))
        else:
            getattr(iv, operation)((math.nan, math.nan), (1.0, 1.0))


def test_work_bit_and_domain_refusals():
    with pytest.raises(Refuse):
        Work(exact_limit=1).op("+", F(1), F(1))
    with pytest.raises(Refuse):
        Interval(Work(float_limit=1)).add((1.0, 1.0), (2.0, 2.0))
    with pytest.raises(Refuse):
        Work().op("*", F(2**4097), F(1))
    with pytest.raises(Refuse):
        Interval(Work()).div((1.0, 1.0), (-1.0, 1.0))


@pytest.mark.parametrize(
    "kind", ["linear", "indefinite", "continuous", "array", "unbounded", "opcode"]
)
def test_structural_refusals_leave_the_model(kind):
    m = Model()
    if kind == "continuous":
        x = m.continuous("x", lb=-2, ub=2)
    elif kind == "array":
        x = m.integer("x", shape=(2,), lb=-2, ub=2)
    elif kind == "unbounded":
        x = m.integer("x", lb=-math.inf, ub=math.inf)
    else:
        x = m.integer("x", lb=-2, ub=2)
    if kind == "opcode":
        from discopt.modeling import exp

        m.minimize(exp(x))
    elif kind == "array":
        m.minimize(x[0] ** 2 + x[1] ** 2)
    else:
        m.minimize(x if kind == "linear" else -(x * x) if kind == "indefinite" else x * x)
    rows = list(m._constraints)
    variables = list(m._variables)
    assert step(m, 10, 1e-4, None) is None
    assert m._constraints == rows and all(a is b for a, b in zip(m._variables, variables))


def test_no_incumbent_fallback_has_no_published_bound():
    m = Model()
    x = m.integer("x", lb=0, ub=2)
    m.subject_to(x >= 4)
    m.minimize(x * x)
    assert step(m, 10, 1e-4, None) is None
    assert "_dual_gap_bound" not in m.__dict__


def test_terminal_exact_model_result_and_attribution():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize((x - 1.25) ** 2)
    result = step(m, 20, 1e-4, None)
    assert result is not None and result.status == "optimal" and result.bound_valid
    assert result.objective == 0.0625 and result.bound <= 0.0625
    assert result.solver_stats["dual_gap_bound_contract"].startswith("exact stored model")
    counts = result.solver_stats["dual_gap_budgets"]
    assert counts["published"] == counts["incumbents"] == 1 and counts["fixings"] == 0


def test_deadline_and_opt_out_do_not_return_a_certificate():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize(x * x)
    assert step(m, 0, 1e-4, None) is None
    assert step(m, 10, 1e-4, None, allowed=False) is None


def test_environment_switches_keep_the_step_and_marker_contract(monkeypatch, capsys):
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize((x - 1.25) ** 2)
    # Other features' switches and route settings configure the ordinary solve,
    # which this step precedes; set either way, they leave its result unchanged.
    for name, values in (
        ("DISCOPT_PACKING_FLOORS", ("0", "1")),
        ("DISCOPT_POLAR_PAIR_CONES", ("0", "1")),
        ("DISCOPT_ALLOCATION_EXACT_SEARCH", ("0", "1")),
        ("DISCOPT_PEDIGREE_DEEP", ("0", "1")),
        ("DISCOPT_RECENTRE", ("0", "1")),
        ("DISCOPT_LP_MILP_BACKEND", ("highs", "rust")),
    ):
        for switch in values:
            monkeypatch.setenv(name, switch)
            result = step(m, 10, 1e-4, None)
            assert result is not None and result.objective == 0.0625
        monkeypatch.delenv(name)
    capsys.readouterr()
    monkeypatch.delenv("DISCOPT_FEATURE_MARKERS", raising=False)
    assert step(m, 10, 1e-4, None) is not None
    assert capsys.readouterr().out == ""
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    assert step(m, 10, 1e-4, None) is not None
    assert "acted=1" in capsys.readouterr().out


def test_solve_keeps_the_step_under_other_switches_and_honours_its_own(monkeypatch):
    import discopt.modeling.core as core

    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize((x - 1.25) ** 2)
    monkeypatch.setenv("DISCOPT_PACKING_FLOORS", "0")
    on = m.solve(time_limit=5)
    assert on.status == "optimal"
    assert on.objective == 0.0625
    assert on.algorithm_route == "dual-gap-budgets"
    monkeypatch.setattr(core, "_DUALGAP_ENABLED", False)
    off = m.solve(time_limit=5)
    assert off.algorithm_route != "dual-gap-budgets"


@pytest.mark.parametrize(
    "version,standard,accept",
    [
        ("2.34", True, True),
        ("2.39", True, True),
        ("2.28", True, False),
        ("2.40", True, False),
        ("2.34", False, False),
    ],
)
def test_server_and_local_arithmetic_contract(monkeypatch, version, standard, accept):
    from discopt._relax.dual_gap_budgets import check_arithmetic_environment
    from discopt.solvers import _float_environment

    monkeypatch.setattr(_float_environment, "glibc_version", lambda: version)
    monkeypatch.setattr(_float_environment, "standard_float_environment", lambda: standard)
    if accept:
        check_arithmetic_environment()
    else:
        with pytest.raises(Refuse):
            check_arithmetic_environment()


@pytest.mark.parametrize("mask", [1 << 6, 1 << 15, (1 << 6) | (1 << 15)])
def test_actual_x86_subnormal_modes_refuse_and_restore(mask):
    import ctypes
    import platform
    import struct

    from discopt._relax.dual_gap_budgets import check_arithmetic_environment

    if platform.machine() != "x86_64":
        pytest.skip("glibc x86_64 fenv_t layout")
    libc = ctypes.CDLL(None)
    saved = ctypes.create_string_buffer(128)
    assert libc.fegetenv(saved) == 0
    raw = bytearray(saved.raw)
    # glibc x86_64 fenv_t appends MXCSR at offset 28 after the x87 state.
    mxcsr = struct.unpack_from("<I", raw, 28)[0]
    struct.pack_into("<I", raw, 28, mxcsr | mask)
    changed = ctypes.create_string_buffer(bytes(raw))
    try:
        assert libc.fesetenv(changed) == 0
        with pytest.raises(Refuse, match="floating-point environment"):
            check_arithmetic_environment()
    finally:
        assert libc.fesetenv(saved) == 0
    check_arithmetic_environment()


@pytest.mark.parametrize("extra", [False, True])
def test_cancelled_carrier_occurrence_refuses_and_native_solve_survives(extra, monkeypatch):
    import discopt.modeling.core as core

    m = Model()
    x = m.integer("x", lb=0, ub=3)
    z = m.continuous("z", lb=-math.inf, ub=math.inf)
    m.minimize(z)
    m.subject_to((x - 1.25) ** 2 <= z)
    m.subject_to(z - z + (x if extra else 0) <= (2 if extra else 0))
    with pytest.raises(Refuse, match="carrier ownership"):
        capture(m, Work())
    assert step(m, 10, 1e-4, None) is None
    monkeypatch.setattr(core, "_DUALGAP_ENABLED", False)
    off = m.solve(time_limit=5)
    monkeypatch.setattr(core, "_DUALGAP_ENABLED", True)
    on = m.solve(time_limit=5)
    assert (on.status, on.objective) == (off.status, off.objective)


def test_unexpected_exception_is_a_refusal(monkeypatch, capsys):
    import discopt._relax.dual_gap_budgets as module

    m = Model()
    x = m.integer("x", lb=0, ub=2)
    m.minimize(x * x)

    def unexpected(*args):
        raise KeyError("unexpected capture failure")

    monkeypatch.setattr(module, "capture", unexpected)
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    assert step(m, 10, 1e-4, None) is None
    output = capsys.readouterr().out
    assert "acted=0" in output and "KeyError" in output


@pytest.mark.parametrize("coefficient", [-2, 1])
def test_nonunit_carrier_refuses(coefficient):
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    z = m.continuous("z", lb=-math.inf, ub=math.inf)
    m.minimize(z)
    m.subject_to((x - 1.25) ** 2 + 1 + coefficient * z <= 0)
    with pytest.raises(Refuse, match="carrier row"):
        capture(m, Work())
    assert step(m, 10, 1e-4, None) is None


def test_equality_band_is_not_exact_completion():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize((x - 1) ** 2)
    m.subject_to(x == 1.0000000005)
    got = engine(m).run()
    assert got.counters["ambiguous"] > 0 and got.value is None
    assert step(m, 10, 1e-4, None) is None


def test_budget_with_negative_lower_bounds_and_infinite_uppers():
    m = Model()
    x = m.integer("x", lb=-3, ub=math.inf)
    y = m.integer("y", lb=-4, ub=math.inf)
    m.subject_to(2 * x + y <= 1)
    m.minimize((x + 2.25) ** 2 + (y - 5.25) ** 2)
    got = engine(m).run()
    exact = min(
        (F(a) + F(2.25)) ** 2 + (F(b) - F(5.25)) ** 2
        for a in range(-3, 3)
        for b in range(-4, 8)
        if 2 * a + b <= 1
    )
    assert got.value == exact and got.exact_lower <= exact


def solve_exact(matrix, rhs):
    """Independent Gauss-Jordan oracle; no production factors or intervals."""
    a = [list(map(F, row)) + [F(value)] for row, value in zip(matrix, rhs)]
    for j in range(len(a)):
        pivot = next(i for i in range(j, len(a)) if a[i][j])
        a[j], a[pivot] = a[pivot], a[j]
        scale = a[j][j]
        a[j] = [v / scale for v in a[j]]
        for i in range(len(a)):
            if i != j:
                scale = a[i][j]
                a[i] = [v - scale * u for v, u in zip(a[i], a[j])]
    return [row[-1] for row in a]


def test_exact_residual_correction_and_center_against_independent_inverse():
    from discopt._relax.dual_gap_budgets import certify, factor

    # Off-grid rational minimizers make the tiny residual correction observable
    # to exact comparisons, even though a floating comparison would round it away.
    for scale in [F(1), F(2**24), F(1, 2**20)]:
        q = [[F(3) * scale, F(1)], [F(1), F(7) / scale]]
        b, c = [F(1), F(-2)], F(3, 8)
        sides, weights = [([F(2), F(-1)], F(5, 4))], [0.375]
        p = [b[i] - F(weights[0]) * sides[0][0][i] for i in range(2)]
        k = c + F(weights[0]) * sides[0][1]
        h = solve_exact(q, [-v / 2 for v in p])
        minimum = k + sum(p[i] * h[i] / 2 for i in range(2))
        w = Work()
        m, d = factor(q, w)
        cert = certify(q, b, c, sides, weights, m, d, w)
        assert cert["phi"] <= minimum
        for (lo, hi), value in zip(cert["h"], h):
            assert F(lo) <= value <= F(hi)


def test_published_diagnostic_bound_includes_near_integer_epigraph_point():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    z = m.continuous("z", lb=-math.inf, ub=math.inf)
    m.minimize(z)
    m.subject_to((x - 1.25) ** 2 <= z)
    got = Engine(capture(m, Work()), tolerance=1e-6, integrality=1e-6).run()
    y = F(1) + F(0.999e-6)
    accepted_carrier = (y - F(1.25)) ** 2 - F(0.999e-6)
    assert got.lower <= accepted_carrier < got.value


def test_large_easy_lattice_is_not_rejected_by_dimension():
    m = Model()
    xs = [m.integer(f"x{i}", lb=0, ub=2) for i in range(17)]
    m.minimize(sum(x * x for x in xs))
    result = step(m, 10, 1e-4, None)
    assert result is not None and result.objective == 0


def test_directional_stop_with_a_valid_widened_center(monkeypatch):
    import discopt._relax.dual_gap_budgets as module

    monkeypatch.setattr(module, "proposal", lambda q, b, sides, w: [0.0, 0.0, 8.0, 0.0])
    original = module.certify

    def widened(*args):
        cert = original(*args)
        lo, hi = cert["h"][1]
        cert["h"][1] = (lo, hi + 4.5)
        return cert

    monkeypatch.setattr(module, "certify", widened)
    m = Model()
    x = m.integer("x", lb=-1, ub=0)
    y = m.integer("y", lb=-3, ub=3)
    m.minimize((4 * x + y) ** 2 + (5 / 32) * x * x)
    got = engine(m).run()
    assert got.exact_lower is None or got.exact_lower <= 0
    answer = step(m, 30, 1e-4, None)
    assert answer is None or answer.objective == 0


def test_seeded_small_models_against_exact_and_near_integer_enumeration():
    import itertools
    import random

    rng = random.Random(70319)
    completed = 0
    tau = F(0.999e-6)
    for case in range(300):
        n = 1 + case % 3
        m = Model()
        xs = [m.integer(f"x{i}", lb=-1, ub=2) for i in range(n)]
        objective = sum(F(1, 4) * x * x for x in xs)
        for i in range(n):
            coefficients = [rng.randint(-2, 2) for _ in xs]
            objective += (
                sum(a * x for a, x in zip(coefficients, xs)) - rng.randint(-6, 6) / 4
            ) ** 2
        if case % 2:
            z = m.continuous("z", lb=-math.inf, ub=math.inf)
            m.minimize(z)
            m.subject_to(objective <= z)
        else:
            m.minimize(objective)
        anchor = [rng.randint(-1, 2) for _ in xs]
        coefficients = [rng.choice([-2, -1, 1, 2]) for _ in xs]
        affine = sum(a * x for a, x in zip(coefficients, xs))
        side = sum(a * x for a, x in zip(coefficients, anchor)) + rng.choice([-1, 0, 1]) * 0.5e-6
        if case % 8 == 0:
            m.subject_to(affine == side)
        elif case % 2:
            m.subject_to(affine <= side)
        else:
            m.subject_to(affine >= side)
        # Quadratic premise and both row orientations use the same independent
        # enumeration. Some instances have only tolerance-band feasible points.
        if case % 5 == 0:
            m.subject_to(sum(x * x for x in xs) <= sum(a * a for a in anchor) + 0.5e-6)
        source = capture(m, Work())
        e = Engine(source, tolerance=1e-6, integrality=1e-6)
        got = e.run()

        def value(poly, point):
            return sum(c * math.prod(point[i] for i in key) for key, c in poly.terms.items())

        exact_min = None
        accepted_min = None
        for point in itertools.product(range(-1, 3), repeat=n):
            feasible = all(
                (lo is None or value(p, point) >= lo) and (hi is None or value(p, point) <= hi)
                for p, lo, hi in source.rows
            )
            if feasible:
                v = value(source.objective, point)
                exact_min = v if exact_min is None else min(exact_min, v)
            for direction in itertools.product([-1, 0, 1], repeat=n):
                y = [F(x) + d * tau for x, d in zip(point, direction)]
                if not all(F(-1) - F(1e-6) <= v <= F(2) + F(1e-6) for v in y):
                    continue
                if all(
                    (lo is None or value(p, y) >= lo - F(1e-6))
                    and (hi is None or value(p, y) <= hi + F(1e-6))
                    for p, lo, hi in source.rows
                ):
                    v = value(source.objective, y) - (tau if source.carrier is not None else 0)
                    accepted_min = v if accepted_min is None else min(accepted_min, v)
        if got.exact_lower is not None and exact_min is not None:
            assert got.exact_lower <= exact_min, case
        if got.lower is not None and accepted_min is not None:
            assert got.lower <= accepted_min, case
        if got.value is not None:
            assert got.value == exact_min, case
        if got.counters["completed"]:
            completed += 1
    assert completed >= 100


@pytest.mark.parametrize("lower", [True, False])
def test_row_allowance_covers_native_error_and_integrality_movement(lower):
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    z = m.continuous("z", lb=-math.inf, ub=math.inf)
    m.minimize(z)
    m.subject_to((x - 1.25) ** 2 <= z)
    movement = 0.999e-6
    if lower:
        m.subject_to(8 * x >= 8 + 9 * movement)
    else:
        m.subject_to(8 * x <= 8 - 9 * movement)
    got = Engine(capture(m, Work()), tolerance=1e-6, integrality=1e-6).run()
    y = F(1) + (F(movement) if lower else -F(movement))
    assert got.lower is not None and got.lower <= (y - F(1.25)) ** 2 - F(movement)


def test_terminal_result_refuses_a_winner_above_the_certified_cutoff():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize((x + 1e-6) ** 2)
    m.subject_to(x * x >= 1)
    got = engine(m).run()
    assert got.value is not None and got.exact_lower < got.value
    assert step(m, 10, 1e-4, None) is None


@pytest.mark.parametrize("ok,objective", [(False, 0.0625), (True, None), (True, 1.0)])
def test_terminal_native_check_refusals(monkeypatch, ok, objective):
    from types import SimpleNamespace

    import discopt.validation.feasibility as feasibility

    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize((x - 1.25) ** 2)
    monkeypatch.setattr(
        feasibility, "verify_point", lambda *a, **k: SimpleNamespace(ok=ok, objective=objective)
    )
    assert step(m, 10, 1e-4, None) is None
    assert m._last_solve_result is None


def test_preview_is_only_a_work_gate(monkeypatch):
    import discopt._rust as native

    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize((x - 1.25) ** 2)
    # Permission from a faulty preview is not permission to publish a bound.
    monkeypatch.setattr(native, "dual_gap_preview", lambda *a: (True, 0, 0))
    m.subject_to(x == 1.0000000005)
    assert step(m, 10, 1e-4, None) is None


def test_preview_rejects_invalid_native_shapes():
    from discopt._rust import dual_gap_preview

    with pytest.raises(ValueError, match="invalid dual-gap"):
        dual_gap_preview([[([1, 1], 1.0)]], [], [], [0.0], [1.0])
    with pytest.raises(ValueError, match="invalid dual-gap"):
        dual_gap_preview([[([0, 0], math.nan)]], [], [], [0.0], [1.0])


def test_floating_capture_work_cap_is_independent_of_dimension():
    from discopt._relax.dual_gap_budgets import _PreviewWork

    work = _PreviewWork(float_limit=12)
    assert work.op("+", 1.0, 2.0) == 3.0
    assert work.op("*", 2.0, 3.0) == 6.0
    with pytest.raises(Refuse, match="interval work"):
        work.op("+", 1.0, 2.0)


def _offset_model(*offsets):
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    objective = (x - 1.25) ** 2
    for offset in offsets:
        objective = objective + offset
    m.minimize(objective)
    return m


def test_large_representable_optimum_publishes_a_closed_pair():
    # Reviewer's case: m = 2^30 + 1/16 is a binary64 number. The old gate moved
    # the bound one ulp (2.4e-7) down and published that gap as optimal.
    result = step(_offset_model(2.0**30), 10, 1e-4, None)
    assert result is not None and result.status == "optimal"
    assert result.objective == result.bound == 2.0**30 + 0.0625


def test_unrepresentable_large_optimum_refuses():
    # m = 2^30 + 1/16 + 0.1 needs more than 53 bits. Its nearest binary64
    # numbers are about 1.2e-7 apart, so no pair closes within 1e-9.
    m = _offset_model(2.0**30, 0.1)
    got = engine(m).run()
    assert got.winner is not None and got.value == got.exact_lower
    assert F(float(got.exact_lower)) != got.exact_lower
    assert step(m, 10, 1e-4, None) is None


def test_carrier_witness_is_the_smallest_binary64_above_the_optimum():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    t = m.continuous("t", lb=-math.inf, ub=math.inf)
    m.subject_to((x - 1.25) ** 2 + 2.0**30 - t <= 0)
    m.minimize(t)
    result = step(m, 10, 1e-4, None)
    assert result is not None and result.objective == result.bound == 2.0**30 + 0.0625


def _epigraph_model():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    t = m.continuous("t", lb=-math.inf, ub=math.inf)
    m.subject_to((x - 1.25) ** 2 - t <= 0)
    m.minimize(t)
    return m


def test_known_point_below_the_optimum_refuses():
    from types import SimpleNamespace

    # The verifier accepts t = 0.0625 - 5e-7 at x = 1, below m - 1e-9.
    m = _epigraph_model()
    m._last_solve_result = SimpleNamespace(x={"x": 1.0, "t": 0.0625 - 5e-7})
    assert step(m, 10, 1e-4, None) is None
    m._last_solve_result = SimpleNamespace(x={"x": 1.0, "t": 0.0625 - 1e-10})
    assert step(m, 10, 1e-4, None) is not None


def test_earlier_point_is_repriced_on_the_current_model():
    # The returned price and the verified price on the current model are both
    # compared. A raw price below m refuses even when the verified one does not.
    from types import SimpleNamespace

    m = _offset_model(1.0)
    m._last_solve_result = SimpleNamespace(objective=1.0625, x={"x": 1.0})
    result = step(m, 10, 1e-4, None)
    assert result is not None and result.objective == 1.0625
    m._last_solve_result = SimpleNamespace(objective=1.0625 - 1e-6, x={"x": 1.0})
    assert step(m, 10, 1e-4, None) is None


def test_unrepresentable_carrier_optimum_rounds_the_witness_up():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    t = m.continuous("t", lb=-math.inf, ub=math.inf)
    m.subject_to(((x - 1.25) ** 2 + 1e-18) - t <= 0)
    m.minimize(t)
    exact = engine(m).run().exact_lower
    # Round-to-nearest would store t = 1/16, which violates the row exactly.
    assert F(float(exact)) < exact
    result = step(m, 10, 1e-4, None)
    assert result is not None and float(result.x["t"]) == math.nextafter(0.0625, math.inf)
    assert F(result.objective) > exact >= F(result.bound)
    assert F(result.objective) - F(result.bound) <= F(1, 10**9)


def test_unverifiable_earlier_point_refuses():
    # A retained point that the strict verifier rejects (row violation 5e-6)
    # cannot be priced, so the exception refuses, whatever its fingerprint.
    from types import SimpleNamespace

    m = _epigraph_model()
    old = SimpleNamespace(x={"x": 1.0, "t": 0.062495})
    old._problem_fingerprint = "earlier"
    m._last_solve_result = old
    assert step(m, 10, 1e-4, None) is None


def test_recentred_twin_does_not_publish_its_own_optimum():
    # Reviewer's case: in the recentred coordinates the exact optimum differs
    # from the original model's price of the same witness by 2.9e-8.
    c = 2.0**30
    m = Model()
    x = m.integer("x", lb=c, ub=c + 3)
    m.minimize(64 * (0.1 * x - 0.1 * c - 0.075) ** 2 + 100)
    result = m.solve(time_limit=30)
    assert result.algorithm_route != "dual-gap-budgets"
    assert "dual_gap_budgets" not in (result.solver_stats or {})


def test_published_gap_is_capped_by_a_smaller_absolute_tolerance():
    # 1/16 + 1e-17 is not a binary64 number; its neighbours are 1.4e-17 apart.
    m = _offset_model(1e-17)
    got = engine(m).run()
    assert F(float(got.exact_lower)) != got.exact_lower
    # The witness is 3.9e-18 from m but the published pair is 1.4e-17 wide.
    assert step(m, 10, 1e-4, 5e-18) is None
    assert step(m, 10, 1e-4, None) is not None
    result = step(_offset_model(0.0), 10, 1e-4, 5e-18)
    assert result is not None and result.objective == result.bound == 0.0625


def test_rounded_bound_must_close_the_published_pair():
    # v = 2^30 + 1/16 is within 1e-12 of m, but the largest binary64 at most m
    # lies 2.4e-7 below v, so no published pair closes within 1e-9.
    m = _offset_model(2.0**30, -1e-12)
    got = engine(m).run()
    assert abs(F(2.0**30 + 0.0625) - got.exact_lower) < F(1, 10**11)
    assert step(m, 10, 1e-4, None) is None


def test_native_price_below_the_rounded_optimum_lowers_the_bound():
    m = _offset_model(-3.791, -1.673, 2.215)
    exact = engine(m).run().exact_lower
    result = step(m, 10, 1e-4, None)
    assert result is not None and result.bound == result.objective
    assert result.objective < _rounded(exact, -math.inf)
    assert exact - F(result.objective) <= F(1, 10**9)


def test_exact_leaf_never_raises_the_cutoff(monkeypatch):
    """An exact leaf below the cutoff shrinks it, but the outward enclosure of
    its value can lie above the cutoff; the search never raises it."""
    import discopt._relax.dual_gap_budgets as module

    center = 0.375
    values = {(F(i) - F(center)) ** 2 for i in range(-3, 4)}
    original = module.Interval.enc

    def widened(self, q):
        lo, hi = original(self, q)
        return (lo, hi + 0.5) if q in values else (lo, hi)

    monkeypatch.setattr(module.Interval, "enc", widened)
    m = Model()
    x = m.integer("x", lb=-3, ub=3)
    m.minimize((x - center) ** 2)
    got = engine(m).run()
    assert got.counters["completed"] > 0 and got.value == F(9, 64)
    # A raised cutoff admits another leaf and another tested value.
    assert got.counters["ties"] == 0 and got.counters["values"] == 3
    assert got.cutoff <= got.round_cutoff


def test_binary64_enclosure_above_the_cutoff_does_not_raise_it():
    """Ordinary rounding: the optimum lies strictly below the round's cutoff
    and the upper end of its enclosure strictly above it."""
    a = math.nextafter(0.5, 0.0)
    m = Model()
    x = m.integer("x", lb=-3, ub=3)
    m.minimize(1 + (x - a) ** 2)
    got = engine(m).run()
    assert got.value == 1 + F(a) ** 2
    assert got.value < got.round_cutoff
    assert got.cutoff <= got.round_cutoff
