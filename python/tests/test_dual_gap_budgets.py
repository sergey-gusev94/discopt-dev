"""Independent contracts for original-model quadratic certificates."""

import math
import os
from fractions import Fraction as F

import numpy as np
import pytest

from discopt._relax.dual_gap_budgets import Engine, Interval, Refuse, Work, capture, step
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
    m = Model()
    x = m.integer("x", lb=0, ub=1)
    m.minimize((x - 0.5) ** 2)
    got = engine(m).run()
    assert got.counters["ties"] and got.counters["fixings"] == 0
    assert got.value == F(1, 4)


def test_rounded_bound_violation_is_not_an_exact_winner():
    m = Model()
    x = m.integer("x", lb=0.0000005, ub=2)
    m.minimize(x * x)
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


def test_explicit_route_and_marker_contract(monkeypatch, capsys):
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize((x - 1.25) ** 2)
    monkeypatch.setenv("DISCOPT_RECENTRE", "0")
    assert step(m, 10, 1e-4, None) is None
    monkeypatch.delenv("DISCOPT_RECENTRE")
    monkeypatch.delenv("DISCOPT_FEATURE_MARKERS", raising=False)
    assert step(m, 10, 1e-4, None) is not None
    assert capsys.readouterr().out == ""
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    assert step(m, 10, 1e-4, None) is not None
    assert "acted=1" in capsys.readouterr().out


@pytest.mark.parametrize(
    "version,rounding,accept",
    [
        (b"2.34", 0, True),
        (b"2.39", 0, True),
        (b"2.28", 0, False),
        (b"2.40", 0, False),
        (b"2.34", 1024, False),
    ],
)
def test_server_and_local_arithmetic_contract(monkeypatch, version, rounding, accept):
    import ctypes
    import platform
    from discopt._relax.dual_gap_budgets import check_arithmetic_environment

    class Function:
        def __init__(self, value):
            self.value = value

        def __call__(self):
            return self.value

    class Libc:
        gnu_get_libc_version = Function(version)
        fegetround = Function(rounding)

    monkeypatch.setattr(ctypes, "CDLL", lambda _: Libc())
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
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
        with pytest.raises(Refuse, match="subnormal"):
            check_arithmetic_environment()
    finally:
        assert libc.fesetenv(saved) == 0
    check_arithmetic_environment()
