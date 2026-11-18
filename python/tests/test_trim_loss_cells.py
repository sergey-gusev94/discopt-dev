"""Discrete proof, source ownership, acceptance and entry-frame contracts."""

from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace
import json
import math
import os
import subprocess

import numpy as np
import pytest
from discopt import Model
from discopt.modeling import from_nl
from discopt.modeling.core import SolveResult
from discopt.solvers.trim_loss_cells import (
    Attempt,
    Budget,
    Certificate,
    Decoded,
    Refusal,
    Source,
    attempt,
    down,
    merge_bound,
    step,
    _closed,
    _exact_pair,
    _verification_budget,
)


def direct(
    caps=(3, 3),
    fees=(0, 10),
    demand=(3, 3),
    weights=(1, 1),
    lower=2,
    width=3,
    alpha=1,
    binary_content=False,
):
    m = Model()
    ys = []
    mus = []
    contents = []
    for j, cap in enumerate(caps):
        y = m.binary(f"y{j}")
        mu = m.integer(f"m{j}", lb=0, ub=cap)
        a = [
            m.binary(f"a{i}_{j}") if binary_content else m.integer(f"a{i}_{j}", lb=0, ub=width // w)
            for i, w in enumerate(weights)
        ]
        m.subject_to(y <= mu)
        m.subject_to(mu <= cap * y)
        m.subject_to(sum(w * v for w, v in zip(weights, a)) <= width)
        m.subject_to(sum(w * v for w, v in zip(weights, a)) >= lower)
        ys.append(y)
        mus.append(mu)
        contents.append(a)
    for i, d in enumerate(demand):
        m.subject_to(sum(mu * a[i] for mu, a in zip(mus, contents)) >= d)
    m.minimize(sum(alpha * mu + f * y for mu, f, y in zip(mus, fees, ys)))
    return m


def levels(shift=1, continuous_m=False):
    from discopt import sqrt

    m = Model()
    mu = []
    aa = []
    mx = []
    ax = []
    ys = []
    selectors = []
    for j in range(2):
        y = m.binary(f"y{j}")
        ys.append(y)
        pair = []
        groups = []
        for name, continuous in [("m", continuous_m), ("a", True)]:
            bs = [m.binary(f"{name}b{j}_{k}") for k in (1, 2)]
            x = (m.continuous if continuous else m.integer)(
                f"{name}X{j}", lb=shift**2, ub=(shift + 2) ** 2
            )
            m.subject_to(sum(bs) <= 1)
            m.subject_to(
                x == shift**2 + sum(((k + shift) ** 2 - shift**2) * b for k, b in zip((1, 2), bs))
            )
            pair.append((x, bs[0] + 2 * bs[1]))
            groups.append(bs)
        mx.append(pair[0][0])
        mu.append(pair[0][1])
        ax.append(pair[1][0])
        aa.append(pair[1][1])
        selectors.append(groups)
        m.subject_to(y <= mu[-1])
        m.subject_to(mu[-1] <= 2 * y)
        m.subject_to(aa[-1] >= 1)
        m.subject_to(aa[-1] <= 2)
    m.subject_to(
        sum(sqrt(x * z) - shift * (v + a) for x, z, v, a in zip(mx, ax, mu, aa)) >= 3 + 2 * shift**2
    )
    m.minimize(sum(mu) + 0.1 * ys[0] + 0.2 * ys[1])
    return m, mx, selectors


def decode(m):
    return Decoded(Source(m, Budget(60)))


@pytest.mark.parametrize("kind", ["few equalities", "mixed equality", "no selector"])
def test_structural_screen_refuses_missing_images_before_capture(kind, monkeypatch):
    import discopt.solvers.trim_loss_cells as feature

    m = Model()
    m.binary("b")
    x = m.continuous("x", lb=0, ub=2)
    if kind == "few equalities":
        m.subject_to(x <= 1)
    elif kind == "mixed equality":
        z = m.integer("z", lb=0, ub=2)
        m.subject_to(x + z == 1)
    else:
        m.subject_to(x == 1)
    m.minimize(x)
    original = (tuple(map(id, m._variables)), tuple(map(id, m._constraints)))
    monkeypatch.setattr(feature, "Source", lambda *args: pytest.fail("exact capture reached"))
    with pytest.raises(Refusal, match="^structural screen: continuous encoding$"):
        attempt(m, 60)
    assert original == (tuple(map(id, m._variables)), tuple(map(id, m._constraints)))


def test_structural_screen_passes_incidence_without_certifying_it():
    from discopt.solvers.trim_loss_cells import _structural_screen

    m = Model()
    b = m.binary("b")
    x = m.continuous("x", lb=0, ub=2)
    m.subject_to(x == b * b)
    m.minimize(x)
    _structural_screen(m, Budget(60))
    with pytest.raises(Refusal):
        attempt(m, 60)


def test_structural_screen_refuses_native_sos_rows_before_capture(monkeypatch):
    import discopt.solvers.trim_loss_cells as feature

    m = direct()
    m.sos1(m._variables[:2])
    monkeypatch.setattr(feature, "Source", lambda *args: pytest.fail("exact capture reached"))
    with pytest.raises(Refusal, match="^structural screen: nonalgebraic row$"):
        attempt(m, 60)


@pytest.mark.parametrize("location", ["objective", "row"])
def test_deep_expression_refuses_before_capture(location, monkeypatch):
    import discopt.solvers.trim_loss_cells as feature

    m = direct()
    expr = m._objective.expression
    for _ in range(769):
        expr = expr + 1
    if location == "objective":
        m.minimize(expr)
    else:
        m.subject_to(expr <= 1000)
    monkeypatch.setattr(feature, "Source", lambda *args: pytest.fail("exact capture reached"))
    with pytest.raises(Refusal, match="^structural screen: expression budget$"):
        attempt(m, 60)


@pytest.mark.parametrize("cancel", [False, True])
def test_structural_screen_polls_before_unbounded_walks(cancel, monkeypatch):
    import discopt.solvers.trim_loss_cells as feature

    m = direct()
    expr = m._objective.expression
    for _ in range(700):
        expr = expr + 1
    m.minimize(expr)
    b = Budget(60)
    real = b.charge
    calls = []

    def charge(n=1):
        calls.append(n)
        if len(calls) == 2:
            if cancel:
                raise KeyboardInterrupt()
            monkeypatch.setattr(feature.time, "perf_counter", lambda: b.start + 6)
        real(n)

    b.charge = charge
    with pytest.raises(KeyboardInterrupt if cancel else Refusal):
        feature._structural_screen(m, b)
    assert len(calls) == 2


def test_cost_order_and_original_witness():
    m = direct()
    a = attempt(m, 60)
    assert a.source.check(a.point) == 3
    assert a.bound <= 3 <= a.upper
    assert a.verdicts[-1][:2] == (3, 1)
    assert a.decoded.patterns == [(0, 2), (0, 3), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0)]


def test_exact_dyadic_cost_tie():
    alpha = 0.1
    m = direct(fees=(0, math.nextafter(alpha, math.inf)), alpha=alpha)
    a = attempt(m, 60)
    assert a.source.check(a.point) == 3 * F(alpha)
    assert a.verdicts[-1][:2] == (3, 1)


def test_signed_fees_and_repeated_columns():
    a = attempt(direct(caps=(1, 1), fees=(-4, -3), demand=(1,), weights=(1,), lower=1, width=1), 60)
    assert a.source.check(a.point) == -5
    assert a.verdicts[-1][:2] == (2, 2)


@pytest.mark.parametrize("shift,continuous", [(1, False), (1, True), (2, True)])
def test_finite_table_and_continuous_square(shift, continuous):
    m, _, _ = levels(shift, continuous)
    a = attempt(m, 60)
    assert a.source.check(a.point) == F(21, 10) + F(0.1) - F(1, 10)
    assert a.decoded.caps == [2, 2]
    assert a.decoded.patterns == [(1,), (2,)]
    assert a.bound <= 2.1 <= a.upper


def test_square_bounds_and_missing_level_refusal():
    m, xs, bs = levels()
    xs[0].ub = 4
    with pytest.raises(Refusal):
        decode(m)  # cheap slot loses its cap compatibility
    m, xs, bs = levels()
    bs[0][0][0].ub = 0
    with pytest.raises(Refusal, match="holes"):
        decode(m)


def test_unowned_cross_slot_and_duplicate_columns_refuse():
    m = direct()
    m.subject_to(m._variables[2] <= m._variables[6])
    with pytest.raises(Refusal):
        decode(m)
    m = direct()
    y, mu = m._variables[:2]
    m.subject_to(y + y - mu <= 0)
    with pytest.raises(Refusal, match="repeated"):
        decode(m)


def test_budget_refusal_does_not_mutate_source():
    m = direct()
    before = (tuple(m._variables), tuple(m._constraints), m._objective)
    b = Budget(0)
    with pytest.raises(Refusal, match="budget"):
        Source(m, b)
    assert tuple(map(id, m._variables)) == tuple(map(id, before[0]))
    assert tuple(map(id, m._constraints)) == tuple(map(id, before[1]))
    assert m._objective is before[2]


def test_accepted_point_is_the_snapped_claim():
    from discopt.validation.feasibility import verify_point

    m = direct(caps=(1,), fees=(0,), demand=(1,), weights=(1,), lower=1, width=1, alpha=1e6)
    a = attempt(m, 60)
    raw = np.array([float(v) for v in a.point])
    raw[1] -= 2**-21
    checked = verify_point(m, raw, with_objective=True)
    assert checked.ok and checked.objective == 1e6
    # The published bound also pays the raw, pre-snap objective, whose loss is
    # about 0.477 despite the snapped claim's tiny delta_f.
    assert a.bound <= checked.objective and a.bound <= 1e6 * float(raw[1])


def test_large_tolerance_amplification_refuses():
    m = direct(caps=(1,), fees=(0,), demand=(1,), weights=(1,), lower=2**21, width=2**21)
    # Avoid enumerating a huge box: the declared singleton still has a wide
    # native bound tolerance, so its exact pattern is not a native certificate.
    m._variables[2].lb = 2**21
    d = decode(m)
    with pytest.raises(Refusal):
        Certificate(d)


def test_gap_uses_actual_pair_and_contradicted_tree_bound_is_not_promoted():
    m = direct()
    a = attempt(m, 60)
    a.bound = down(F(3) - F(1, 1000))
    a.upper = 3.0
    assert _closed(3, a.bound, 1e-3, 1e-9)
    assert not _closed(3, a.bound, 1e-5, 1e-9)
    r = SolveResult(
        status="time_limit", objective=None, bound=100, bound_valid=False, gap_certified=False
    )
    r = merge_bound(r, a, 1e-5, 1e-9, m)
    assert r.bound == a.bound and r.bound_valid and r.bound_source == "trim_loss_cells"
    assert not r.gap_certified and r.gap > 0


def test_unaccompanied_objective_and_refuted_tree_bound_are_not_certificates():
    m = direct()
    a = attempt(m, 60)
    a.bound = down(F(3) - F(1, 1000))
    a.upper = 3.0
    r = SolveResult(
        status="time_limit",
        objective=2,
        bound=100,
        bound_valid=True,
        bound_source="bnb_tree",
        gap_certified=False,
    )
    r = merge_bound(r, a, 1e-5, 1e-9, m)
    assert r.objective == 3 and r.x
    assert r.bound == a.bound and r.bound_source == "trim_loss_cells"
    assert not r.gap_certified and r.gap > 0


def test_shared_activation_refuses_before_search(monkeypatch):
    import discopt._rust as rust
    from discopt.validation.feasibility import verify_point

    m = Model()
    y = m.binary("y")
    production = []
    rolls = []
    for j in range(2):
        mu = m.integer(f"m{j}", lb=0, ub=3)
        a = m.integer(f"a{j}", lb=1, ub=2)
        m.subject_to(y <= mu)
        m.subject_to(mu <= 3 * y)
        m.subject_to(a >= 1)
        m.subject_to(a <= 2)
        production.append(mu * a)
        rolls.append(mu)
    m.subject_to(sum(production) >= 8)
    m.minimize(sum(rolls) + y)
    accepted = verify_point(m, np.array([1.0, 2.0, 2.0, 2.0, 2.0]), with_objective=True)
    assert accepted.ok and accepted.objective == 5
    # Demand needs four rolls and forces y=1. Charging y twice would give
    # six; a witness-free frontier cannot rely on the witness-objective check.
    monkeypatch.setattr(rust, "trim_loss_search", lambda *args: pytest.fail("search reached"))
    with pytest.raises(Refusal, match="^shared activation$"):
        attempt(m, 60)


def test_incompatible_fee_order_refuses():
    with pytest.raises(Refusal, match="cap fee"):
        decode(direct(caps=(1, 2), fees=(0, 10)))


def test_nonrational_root_and_inactive_domain_refuse():
    m, xs, bs = levels()
    d = decode(m)
    c = next(
        c
        for c in d.counts.values()
        if c.selectors and c.x == next(i for i, v in enumerate(m._variables) if v is xs[0])
    )
    m._constraints[c.definition] = xs[0] == 1 + 3 * bs[0][0][0] + 7 * bs[0][0][1]
    with pytest.raises(Refusal):
        decode(m)
    m = direct()
    m._variables[1].lb = 1
    with pytest.raises(Refusal):
        decode(m)


def test_binary_product_factor_and_continuous_definition_accepted_point():
    from discopt.validation.feasibility import verify_point

    m = direct(
        caps=(1,), fees=(0,), demand=(1,), weights=(1,), lower=1, width=1, binary_content=True
    )
    a = attempt(m, 60)
    assert a.source.check(a.point) == 1
    m, xs, _ = levels(continuous_m=True)
    a = attempt(m, 60)
    p = np.array([float(v) for v in a.point])
    xindex = next(i for i, v in enumerate(m._variables) if v is xs[0])
    p[xindex] += 2**-25
    checked = verify_point(m, p, with_objective=True)
    assert checked.ok and a.bound <= checked.objective


def test_native_verification_tariff_contract():
    b = Budget(60)
    b.nodes = 4
    source = SimpleNamespace(
        b=b,
        variables=(0, 1),
        objective=("c", F(0)),
        rows=[SimpleNamespace(expr=("+", ("v", 0), ("v", 1)))],
    )
    work, storage = _verification_budget(source)
    assert (work, storage, b.work) == (32768, 8192, 256)


def test_unbudgeted_native_backend_refuses(monkeypatch):
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    with pytest.raises(Refusal, match="native verification backend"):
        attempt(direct(), 60)


def test_native_gap_refuses_direct_return_when_tighter_than_allowance(monkeypatch):
    import discopt.solvers.trim_loss_cells as tlc
    from discopt.validation.feasibility import verify_point

    m = direct()
    # Without the exact-optimum exception the paid pair does not close here.
    monkeypatch.setattr(tlc, "_exact_pair", lambda *args: None)
    signature = lambda self, time_limit=60, gap_tolerance=0, abs_gap_tolerance=1e-30: None
    result, args, kwargs = step(
        m, signature, (), {"time_limit": 60, "gap_tolerance": 0, "abs_gap_tolerance": 1e-30}
    )
    # Continuation adds no row to the model.
    assert result is None and len(m._constraints) == 10
    a, gap, absolute, _, _ = m._trim_loss_pending
    assert not _closed(a.upper, a.bound, gap, absolute)
    assert verify_point(m, [float(v) for v in a.point]).ok
    assert 0 <= kwargs.get("time_limit", args[0] if args else 0) < 60


@pytest.mark.skipif(not os.getenv("TRIMLOSS_BASE_PYTHON"), reason="explicit baseline environment")
def test_no_new_entry_frames_on_or_off():
    script = """import json
from discopt.modeling.core import Model
from discopt.solver import solve_model
out=[]
for f in (Model.solve,solve_model):
 while True:
  c=f.__code__;out.append((c.co_qualname,c.co_nlocals,c.co_stacksize,c.co_varnames,c.co_cellvars,c.co_freevars))
  if not hasattr(f,'__wrapped__'):break
  f=f.__wrapped__
print(json.dumps(out))"""
    import sys

    expected = subprocess.check_output(
        [os.environ["TRIMLOSS_BASE_PYTHON"], "-c", script],
        env={**os.environ, "DISCOPT_TRIM_LOSS_CELLS": "0"},
        text=True,
    )
    for switch in ("0", "1"):
        got = subprocess.check_output(
            [sys.executable, "-c", script],
            env={**os.environ, "DISCOPT_TRIM_LOSS_CELLS": switch},
            text=True,
        )
        assert json.loads(got) == json.loads(expected)


def test_facility_refusal_preserves_trim_loss_option_presence(monkeypatch):
    import inspect
    import discopt.modeling.core as core

    original = core._trim_loss_step
    forwarded = []

    def observe(model, fn, args, kwargs):
        forwarded.append(inspect.signature(fn).bind_partial(model, *args, **kwargs).arguments)
        return original(model, fn, args, kwargs)

    monkeypatch.setattr(core, "_trim_loss_step", observe)
    result = direct().solve(time_limit=60, threads=1)
    assert forwarded and "lazy_constraints" not in forwarded[0]
    assert "verify_incumbent" not in forwarded[0]
    assert result.status == "optimal" and result.node_count == 0
    assert result.bound_source == "trim_loss_cells" and result.gap_certified


@pytest.mark.parametrize("option,value", [
    ("sensitivity", True),
    ("skip_convex_check", True),
    ("node_callback", lambda *args: None),
    ("unknown_solve_option", None),
])
def test_nondefault_unsupported_options_still_refuse(monkeypatch, option, value):
    import inspect
    import discopt.solvers.trim_loss_cells as feature

    def unexpected_attempt(*args):
        pytest.fail("unsupported solve option reached exact search")

    monkeypatch.setattr(feature, "attempt", unexpected_attempt)
    m = direct()
    bound = inspect.signature(Model.solve).bind_partial(m, time_limit=60)
    bound.apply_defaults()
    args, kwargs = bound.args[1:], {**bound.kwargs, option: value}
    # Overrides of named parameters must not also be passed positionally.
    if option in bound.arguments:
        bound.arguments[option] = value
        args, kwargs = bound.args[1:], bound.kwargs
    result, kept_args, kept_kwargs = step(m, Model.solve, args, kwargs)
    assert result is None and kept_args == args and kept_kwargs == kwargs


TARGETS = {
    "tln2": ([15, 15], 2, 5.3),
    "tln4": ([12] * 4, 34, 8.3),
    "tln5": ([15] * 5, 78, 10.3),
    "tln6": ([16] * 6, 51, 15.3),
    "tln7": ([15] * 7, 94, 15),
    "tln12": ([48] * 12, 63, 90.5),
    "tls2": ([8, 7], 2, 5.3),
    "tls4": ([8, 7, 4, 2], 34, 8.3),
    "tls5": ([9, 6, 6, 3, 2], 78, 10.3),
    "tls6": ([9, 9, 8, 7, 4, 2], 51, 15.3),
    "tls7": ([9, 9, 9, 8, 8, 6, 5], 94, 15),
    "tls12": ([9] * 9 + [8] * 3, 63, 93.8),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", TARGETS)
def test_benchmark_nl_certificate(name):
    directory = Path(os.environ.get("MINLPLIB_NL_DIR", Path.home() / ".cache/minlplib/nl"))
    path = directory / (name + ".nl")
    if not path.exists():
        pytest.skip("MINLPLIB_NL_DIR is not populated")
    m = from_nl(str(path))
    a = attempt(m, 60)
    caps, patterns, z = TARGETS[name]
    assert a.decoded.caps == caps and len(a.decoded.patterns) == patterns
    # Enumerate all weak compositions up to the knife limit independently of
    # the production resource-pruned enumerator, then filter the resource band.
    widths, demands, lower, width, knife = {
        "2": ([460, 570], [8, 7], 1700, 1900, 5),
        "4": ([330, 360, 385, 415], [8, 7, 12, 11], 1700, 1900, 5),
        "5": ([330, 360, 370, 415, 435], [12, 6, 15, 6, 9], 1800, 2000, 5),
        "6": ([330, 360, 380, 430, 490, 530], [8, 16, 12, 7, 14, 16], 2100, 2200, 5),
        "7": ([550, 630, 685, 720, 760, 810, 850], [8, 11, 15, 5, 8, 12, 6], 3200, 3400, 6),
        "12": (
            [350, 450, 550, 650, 700, 740, 800, 840, 910, 960, 1010, 1060],
            [10, 28, 48, 28, 40, 30, 21, 22, 8, 8, 9, 8],
            2000,
            2100,
            5,
        ),
    }[name[3:]]
    d = a.decoded
    assert [v for _, v in d.demand_rows] == demands and d.knife == knife
    assert (list(d.weights), d.width) in ((widths, width), ([1] * len(widths), knife))
    content_caps = {
        "2": [4, 3],
        "4": [4, 5, 4, 2],
        "5": [3, 5, 5, 4, 3],
        "6": [2, 3, 3, 5, 3, 4],
        "7": [6, 5, 4, 4, 4, 4, 4],
        "12": [6, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1],
    }[name[3:]]
    for i, item in enumerate(d.items):
        cap = content_caps[i] if name.startswith("tls") else knife
        for x in item:
            assert sorted(d.counts[x].domain) == list(range(cap + 1))

    def compositions(length, remaining):
        if length == 0:
            yield ()
        else:
            for first in range(remaining + 1):
                for rest in compositions(length - 1, remaining - first):
                    yield (first, *rest)

    expected = {
        p
        for p in compositions(len(widths), knife)
        if lower <= sum(w * v for w, v in zip(widths, p)) <= width
    }
    assert set(map(tuple, d.patterns)) == expected
    assert a.point is not None
    exact = a.source.check(a.point)
    rolls, slots = {
        "2": (5, 2),
        "4": (8, 2),
        "5": (10, 2),
        "6": (15, 2),
        "7": (14, 4),
        "12": (86, 12 if name.startswith("tls") else 9),
    }[name[3:]]
    assert exact == F(rolls) + sum((F(j / 10) for j in range(1, slots + 1)), F(0))
    assert a.bound <= z <= a.upper
    if name == "tln12":
        assert [tuple(v) for v in a.verdicts] == [
            (86, 5, False),
            (86, 6, False),
            (87, 5, False),
            (86, 7, False),
            (87, 6, False),
            (88, 5, False),
            (86, 8, False),
            (87, 7, False),
            (88, 6, False),
            (86, 9, True),
        ]
    if name == "tls12":
        assert [tuple(v) for v in a.verdicts] == [(86, 12, True)]


def test_platform_rounding_refuses_and_restores():
    import ctypes
    from discopt.solvers.trim_loss_cells import _platform_contract

    libc = ctypes.CDLL(None)
    original = libc.fegetround()
    _platform_contract(Budget(60))
    try:
        assert libc.fesetround(0x400) == 0  # GNU x86 FE_DOWNWARD
        with pytest.raises(Refusal, match="floating platform"):
            _platform_contract(Budget(60))
    finally:
        assert libc.fesetround(original) == 0


def test_interrupted_certificate_cannot_cross_a_later_refusal(monkeypatch):
    import discopt.solvers.trim_loss_cells as tlc
    from discopt.solvers.trim_loss_cells import finish

    m = direct()
    monkeypatch.setattr(tlc, "_exact_pair", lambda *args: None)
    signature = lambda self, time_limit=60, gap_tolerance=0, abs_gap_tolerance=1e-30: None
    result, _, _ = step(m, signature, (), {"gap_tolerance": 0, "abs_gap_tolerance": 1e-30})
    assert result is None and "_trim_loss_pending" in m.__dict__
    # Interruption skips finish; a caller may then change the model before the
    # next solve.
    m.minimize(0)
    m._trim_loss_prework = 100
    ordinary = SolveResult(
        status="optimal",
        objective=0,
        bound=0,
        bound_valid=True,
        gap_certified=True,
        bound_source="bnb_tree",
    )
    refused = lambda self, time_limit=60, nlp_solver="pounce": None
    result, _, _ = step(m, refused, (), {"nlp_solver": "pounce"})
    assert result is None
    assert finish(m, ordinary) is ordinary
    assert ordinary.objective == ordinary.bound == 0 and ordinary.bound_source == "bnb_tree"
    assert "_trim_loss_prework" not in m.__dict__


def test_root_enclosures_do_not_step_through_underflow():
    from discopt.solvers.trim_loss_cells import sqrt_up, sqrt_down

    for q in (F(1, 2**1500), F(2**1500), F(2)):
        lo, hi = sqrt_down(q), sqrt_up(q)
        assert lo * lo <= q < hi * hi
        assert hi <= lo * (1 + F(1, 2**60))
    with pytest.raises(Refusal, match="root enclosure precision"):
        sqrt_up(F(1, 2**2044))


def guarded_model(kind=None):
    m = Model()
    ys, mus, aa = [], [], []
    for j in range(2):
        y = m.binary(f"y{j}")
        mu = m.integer(f"mu{j}", lb=0, ub=3)
        a = m.integer(f"a{j}", lb=0, ub=2)
        m.subject_to(y <= mu)
        m.subject_to(mu <= 3 * y)
        m.subject_to(a <= 2)
        m.subject_to(a >= 1)
        ys.append(y)
        mus.append(mu)
        aa.append(a)
    if kind == "heterogeneous patterns":
        m.subject_to(aa[0] <= 1)
    expr = mus[0] * aa[0] + mus[1] * aa[1]
    if kind == "finite grid identity":
        expr = mus[0] * mus[0] * aa[0] + mus[1] * mus[1] * aa[1]
    if kind == "unpaired affine use":
        expr = expr + 10 * ys[0]
    if kind == "duplicate slot term":
        expr = expr + mus[0] * aa[0]
    m.subject_to(expr >= (4 if kind == "heterogeneous patterns" else 8))
    obj = mus[0] + mus[1] + 10 * ys[1]
    if kind == "objective ownership":
        obj = obj - 5 * aa[1]
    if kind == "roll cost":
        obj = mus[0] + 0.25 * mus[1]
    m.minimize(obj)
    return m


def test_unowned_column_sos_and_two_sided_demand_have_distinct_refusals():
    m = guarded_model()
    m.binary("unused")
    with pytest.raises(Refusal, match="^unowned variable$"):
        decode(m)
    m = guarded_model()
    m._sos_constraints = [object()]
    with pytest.raises(Refusal, match="^nonalgebraic rows$"):
        decode(m)
    m = guarded_model()
    m._constraints[-1].sense = "=="
    with pytest.raises(Refusal, match="^demand sides$"):
        decode(m)


def test_original_row_checker_rejects_a_bounded_integral_noncovering_point():
    a = attempt(direct(), 60)
    point = list(a.point)
    for mu, y in zip(a.decoded.ms, a.decoded.ys):
        point[mu] = F(0)
        point[y] = F(0)
    with pytest.raises(Refusal, match="^original witness row$"):
        a.source.check(point)


def test_native_search_cost_and_native_point_verdict_are_checked(monkeypatch):
    import discopt._rust as native
    import discopt.solvers.trim_loss_cells as feature

    original = native.trim_loss_search

    def wrong_cost(*args):
        outcome, n, den, columns, verdicts, work = original(*args)
        return outcome, str(int(n) + int(den)), den, columns, verdicts, work

    monkeypatch.setattr(native, "trim_loss_search", wrong_cost)
    with pytest.raises(Refusal, match="^witness objective$"):
        attempt(direct(), 60)
    monkeypatch.setattr(native, "trim_loss_search", original)
    monkeypatch.setattr(
        feature, "_native_witness", lambda *args: SimpleNamespace(ok=False, objective=0)
    )
    with pytest.raises(Refusal, match="^native witness check$"):
        attempt(direct(), 60)


def test_witness_free_merge_rejects_an_ordinary_bound_above_its_checked_upper():
    m = direct()
    a = attempt(m, 60)
    point = {v.name: float(x) for v, x in zip(a.source.variables, a.point)}
    a.bound, a.point, a.upper = 1.0, None, None
    r = SolveResult(
        status="time_limit",
        objective=3.0,
        x=point,
        bound=4.0,
        bound_valid=True,
        bound_source="bnb_tree",
        gap_certified=False,
    )
    r = merge_bound(r, a, 0, 0, m)
    assert r.bound == 1 and r.objective == 3 and r.bound_source == "trim_loss_cells"
    assert r.bound_valid and not r.gap_certified


def test_partial_ordinary_point_cannot_supply_an_upper_certificate():
    m = direct()
    a = attempt(m, 60)
    a.bound, a.upper = down(F(3) - F(1, 1000)), 3.0
    r = SolveResult(
        status="time_limit",
        objective=0.0,
        x={a.source.variables[0].name: 0.0},
        bound=None,
        bound_valid=False,
        gap_certified=False,
    )
    r = merge_bound(r, a, 0, 0, m)
    assert r.objective == 3 and len(r.x) == len(a.source.variables)
    assert r.bound_valid and not r.gap_certified


@pytest.mark.parametrize(
    "guard",
    [
        "finite grid identity",
        "unpaired affine use",
        "duplicate slot term",
        "heterogeneous patterns",
        "objective ownership",
        "roll cost",
    ],
)
def test_each_soundness_guard_refuses_before_search(guard, monkeypatch):
    # These checks must run before either a witness or a witness-free frontier.
    import discopt._rust as rust

    monkeypatch.setattr(rust, "trim_loss_search", lambda *a: pytest.fail("search reached"))
    with pytest.raises(Refusal, match=guard):
        attempt(guarded_model(guard), 60)


def test_fractional_local_rows_refuse():
    m = direct(caps=(2,), fees=(0,), demand=(2, 0), weights=(1, 1), lower=0, width=2)
    a, b = m._variables[2:4]
    m.subject_to(2**-42 * a - 2**-42 * b <= 0)
    with pytest.raises(Refusal, match="noninteger local row"):
        decode(m)
    m = direct(
        caps=(15, 15, 15),
        fees=(0.1, 0.2, 0.3),
        demand=(40, 3),
        weights=(460, 570),
        lower=1700,
        width=1900,
    )
    for j in range(3):
        m.subject_to(0.1 * m._variables[4 * j + 1] <= 1)
    with pytest.raises(Refusal, match="noninteger local row"):
        decode(m)
    m = direct()
    m.subject_to(0.1 * m._variables[2] <= 0)
    with pytest.raises(Refusal, match="noninteger local row"):
        decode(m)


def linear_image(lower=1, upper=3):
    m = Model()
    y = m.binary("y")
    b1 = m.binary("b1")
    b2 = m.binary("b2")
    x = m.continuous("x", lb=lower, ub=upper)
    a = m.integer("a", lb=1, ub=2)
    m.subject_to(x == 1 + b1 + 2 * b2)
    m.subject_to(b1 + b2 <= 1)
    m.subject_to(y <= b1 + 2 * b2)
    m.subject_to(b1 + 2 * b2 <= 2 * y)
    m.subject_to(a >= 1)
    m.subject_to(a <= 2)
    m.subject_to(x * a - a >= 2)
    m.minimize(x)
    return m


@pytest.mark.parametrize("lower,upper", [(1, 2 - 2**-30), (1 + 2**-30, 3)])
def test_fractional_image_bounds_refuse(lower, upper):
    with pytest.raises(Refusal, match="fractional image bound"):
        decode(linear_image(lower, upper))


def test_continuous_objective_allowance_is_required():
    from discopt.validation.feasibility import verify_point

    m = linear_image()
    a = attempt(m, 60)
    point = np.array([float(x) for x in a.point])
    point[3] -= 2**-25
    native = verify_point(m, point, with_objective=True)
    assert native.ok and native.objective < 2
    assert a.bound < 2 and a.bound <= native.objective
    assert a.certificate.delta > 2**-25


def test_row_margin_refuses_at_its_own_guard():
    m = guarded_model()
    m.subject_to(1_000_000 * m._variables[2] <= 2_000_000)
    with pytest.raises(Refusal, match="row acceptance margin"):
        attempt(m, 60)


def test_invalid_ordinary_frontier_bound_never_acquires_validity():
    m = direct()
    a = attempt(m, 60)
    point = {v.name: np.asarray(float(x)) for v, x in zip(a.source.variables, a.point)}
    a.point = None
    a.upper = None
    a.bound = 1.0
    r = SolveResult(
        status="time_limit",
        objective=3,
        x=point,
        bound=2,
        bound_valid=False,
        bound_source="bnb_tree",
        gap_certified=False,
    )
    r = merge_bound(r, a, 1e-6, 1e-9, m)
    assert r.bound == 1 and r.bound_valid and r.bound_source == "trim_loss_cells"
    assert not r.gap_certified


def test_merge_refuses_beside_an_incumbent_that_fails_the_original_check():
    m = direct()
    a = attempt(m, 60)
    r = SolveResult(
        status="time_limit",
        objective=3,
        x={v.name: np.asarray(0.0) for v in a.source.variables},
        bound=2,
        bound_valid=False,
        bound_source="bnb_tree",
        gap_certified=False,
    )
    r = merge_bound(r, a, 1e-6, 1e-9, m)
    assert r.bound == 2 and not r.bound_valid and r.bound_source == "bnb_tree"
    assert r.solver_stats["trim_loss_cells/refused"] == "incumbent fails the original-model check"


def test_merge_refuses_and_reports_an_incumbent_below_the_bound():
    # A certificate whose allowances were short: the checked incumbent at 3
    # lies below its bound. The bound is withheld, never capped at 3.
    m = direct()
    a = attempt(m, 60)
    point = {v.name: np.asarray(float(x)) for v, x in zip(a.source.variables, a.point)}
    a.bound, a.point, a.upper = 3.5, None, None
    r = SolveResult(
        status="optimal",
        objective=3.0,
        x=point,
        bound=3.0,
        bound_valid=True,
        bound_source="bnb_tree",
        gap_certified=True,
    )
    r = merge_bound(r, a, 1e-4, 1e-6, m)
    assert r.bound == 3.0 and r.bound_source == "bnb_tree"
    assert r.solver_stats["trim_loss_cells/refused"] == "incumbent below the certified bound"


@pytest.mark.parametrize(
    "objective, returned", [(None, "none"), (2.0, "partial"), (None, "complete")]
)
def test_merge_refuses_without_a_returned_point_or_witness(objective, returned):
    # A bound used only at return covers the priced point the solve returns.
    # With no complete priced point and no witness of its own, the merge
    # publishes nothing and leaves the ordinary result as it is.
    m = direct()
    a = attempt(m, 60)
    a.bound, a.point, a.upper, a.native = 1.0, None, None, None
    x = {
        "none": None,
        "partial": {a.source.variables[0].name: 0.0},
        "complete": {v.name: 0.0 for v in a.source.variables},
    }[returned]
    r = SolveResult(
        status="time_limit",
        objective=objective,
        x=x,
        bound=0.5,
        bound_valid=True,
        bound_source="bnb_tree",
        gap_certified=False,
    )
    r = merge_bound(r, a, 1e-4, 1e-6, m)
    assert r.bound == 0.5 and r.bound_valid and r.bound_source == "bnb_tree"
    assert r.objective == objective and r.x == x and r.status == "time_limit"
    assert r.solver_stats["trim_loss_cells/refused"] == "no complete priced point returned"


def _setup_fee_model():
    # Reviewer's direct fixture: setup fees 1e8 and demands (1, 1).
    return direct(caps=(1,), fees=(1e8,), demand=(1, 1), weights=(1, 1), lower=1, width=2)


def test_published_bound_pays_the_raw_integer_objective():
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.validation.feasibility import verify_point

    m = _setup_fee_model()
    a = attempt(m, 60)
    assert a.point is not None
    y = [v.name for v in a.source.variables].index("y0")
    assert float(a.point[y]) == 1.0
    raw = np.array([float(v) for v in a.point])
    raw[y] = 0.999995
    # The verifier accepts the stored point, which keeps y unsnapped. The tree
    # prices that point about 500 below the certified exact optimum.
    assert verify_point(m, raw).ok
    priced = float(make_evaluator(m).evaluate_objective(raw))
    assert priced < float(a.upper) - 400
    assert a.bound <= priced
    # An earlier result holding that point, priced there, makes the exact
    # exception refuse; the direct return then publishes the paid bound.
    signature = lambda self, time_limit=60, gap_tolerance=1e-4, abs_gap_tolerance=None: None
    m._last_solve_result = SimpleNamespace(
        objective=priced, x={v.name: float(x) for v, x in zip(a.source.variables, raw)}
    )
    result, _, _ = step(m, signature, (), {"time_limit": 60})
    assert result is not None and result.status == "optimal"
    assert result.bound == a.bound <= priced


def test_direct_exact_optimum_publishes_the_native_price_within_epsilon():
    m = _setup_fee_model()
    signature = lambda self, time_limit=60, gap_tolerance=1e-4, abs_gap_tolerance=None: None
    result, _, _ = step(m, signature, (), {"time_limit": 60})
    assert result is not None and result.status == "optimal"
    # z = 1e8 + 1 is a binary64 number and the witness is priced exactly there.
    assert result.objective == result.bound == 1e8 + 1


def test_direct_exact_optimum_refuses_beyond_epsilon(monkeypatch):
    # A native price 1e-8 from z is outside epsilon = 1e-9: the exception
    # refuses and the paid bound, with its raw-integer payment, is published.
    m = _setup_fee_model()
    a = attempt(m, 60)
    a.native = float(a.exact) + 1.5e-8
    assert _exact_pair(a, None, []) is None
    a.native = float(a.exact)
    assert _exact_pair(a, None, []) == (1e8 + 1, 1e8 + 1)
    assert _exact_pair(a, 1e-30, []) == (1e8 + 1, 1e8 + 1)
    # A known price below z - epsilon, or an unchecked known point, refuses.
    assert _exact_pair(a, None, [F(1e8 + 1) - F(2, 10**9)]) is None
    assert _exact_pair(a, None, None) is None


def test_exact_return_reverifies_an_earlier_point_of_the_model():
    # Reviewer's case: objective x - 1e8 y. The earlier point has x 2^-21 below
    # its exact value; the verifier accepts it 4.8e-7 below the exact optimum,
    # so the exception refuses and the paid bound is published instead.
    m = linear_image()
    m.minimize(m._variables[3] - 1e8 * m._variables[0])
    a = attempt(m, 60)
    assert a.exact == -99999998
    names = [v.name for v in a.source.variables]
    point = dict(zip(names, (0.999995, 1.0, 0.0, 2 - 2**-21, 2.0)))
    old = SimpleNamespace(objective=None, x=point)
    m._last_solve_result = old
    signature = lambda self, time_limit=60, gap_tolerance=1e-4, abs_gap_tolerance=None: None
    result, _, _ = step(m, signature, (), {"time_limit": 60})
    assert result is not None and result.bound == a.bound < -99999998 - 1e-6
    # A point the verifier rejects is unchecked: the attempt refuses, nothing
    # is returned or queued for the merge at return.
    old.x = {name: 0.0 for name in names}
    result, _, _ = step(m, signature, (), {"time_limit": 60})
    assert result is None and "_trim_loss_pending" not in m.__dict__
    m._last_solve_result = None
    result, _, _ = step(m, signature, (), {"time_limit": 60})
    assert result is not None and result.bound == result.objective == -99999998


def test_inherited_tree_bound_is_compared_with_the_witness_price():
    # Reviewer's case: a valid-marked tree bound at the witness's rounded-up
    # upper lies one ulp above its native price and is not kept.
    m = _setup_fee_model()
    a = attempt(m, 60)
    assert a.upper > a.native
    r = SolveResult(
        status="time_limit", objective=None, bound=a.upper, bound_valid=True,
        bound_source="bnb_tree", gap_certified=False,
    )
    r = merge_bound(r, a, 0, 1e-30, m)
    assert r.bound == a.bound and r.bound_source == "trim_loss_cells"


def test_prepaid_scan_polls_deadline_and_propagates_cancellation(monkeypatch):
    m = Model()
    m.binary("unused")
    xs = []
    for i in range(40):
        a = m.integer(f"a{i}", lb=0, ub=2)
        c = m.integer(f"c{i}", lb=0, ub=2)
        m.subject_to(a * c >= 1)
        m.subject_to(a + c <= 2)
        xs.append(a)
    m.minimize(xs[0])
    b = Budget(60)
    s = Source(m, b)
    now = [b.start]
    polls = [0]
    real = b.poll
    monkeypatch.setattr("discopt.solvers.trim_loss_cells.time.perf_counter", lambda: now[0])

    def poll():
        polls[0] += 1
        if polls[0] == 3:
            now[0] = b.start + 6
        real()

    b.poll = poll
    with pytest.raises(Refusal, match="budget"):
        Decoded(s)
    assert polls[0] == 3
    now[0] = b.start

    def cancel():
        raise KeyboardInterrupt()

    b.poll = cancel
    with pytest.raises(KeyboardInterrupt):
        Decoded(s)


@pytest.mark.parametrize("public", [False, True])
@pytest.mark.parametrize("positional", [False, True])
def test_unrelated_model_refusal_preserves_budgets_and_argument_presence(public, positional):
    m = Model()
    x = m.continuous("x", lb=0, ub=2)
    m.minimize(x * x)

    def solve(self, time_limit=60.0, threads=1):
        pass

    def solve_model(model, time_limit=60.0, threads=1):
        pass

    args = (60.0,) if positional else ()
    kwargs = {"threads": 1} if positional else {"time_limit": 60.0, "threads": 1}
    result, forwarded_args, forwarded_kwargs = step(m, solve if public else solve_model, args, kwargs)
    assert result is None
    assert forwarded_args is args and forwarded_kwargs is kwargs
    assert "_trim_loss_prework" not in m.__dict__


def test_step_refuses_library_errors_and_respects_marker_switch(monkeypatch, capsys):
    import discopt.solvers.trim_loss_cells as module

    def fail(*args):
        raise ValueError("library refusal")

    monkeypatch.setattr(module, "attempt", fail)
    monkeypatch.delenv("DISCOPT_FEATURE_MARKERS", raising=False)
    step(direct(), lambda self, time_limit=60: None, (), {})
    assert capsys.readouterr().err == ""
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "0")
    step(direct(), lambda self, time_limit=60: None, (), {})
    assert capsys.readouterr().err == ""
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    step(direct(), lambda self, time_limit=60: None, (), {})
    assert "[feature] name=trim-loss-cells" in capsys.readouterr().err


def test_sol1_fractional_bound_keeps_an_accepted_cost_one_point():
    from discopt.validation.feasibility import verify_point

    m = Model()
    y = m.binary("y")
    b = m.binary("b")
    mu = m.integer("m", lb=0, ub=2)
    x = m.continuous("x", lb=1, ub=2 - 2**-30)
    m.subject_to(y <= mu)
    m.subject_to(mu <= 2 * y)
    m.subject_to(x - b == 1)
    m.subject_to(b <= 1)
    m.subject_to(x <= 2)
    m.subject_to(mu * x >= 2)
    m.minimize(mu)
    accepted = verify_point(m, [1, 1, 1, 2], with_objective=True)
    assert accepted.ok and accepted.objective == 1
    with pytest.raises(Refusal, match="fractional image bound"):
        attempt(m, 60)


def test_enormous_time_limit_refuses_without_a_rust_panic():
    result, _, _ = step(direct(), lambda self, time_limit=60: None, (), {"time_limit": 1e20})
    assert result is None


def test_finish_checks_the_incumbent_on_the_declared_model(monkeypatch):
    # Continuation through step and finish. The ordinary solve may append an
    # auxiliary column; the return check uses the declared snapshot.
    import discopt.solvers.trim_loss_cells as tlc
    from discopt.solvers.trim_loss_cells import finish

    m = direct()
    monkeypatch.setattr(tlc, "_exact_pair", lambda *args: None)
    signature = lambda self, time_limit=60, gap_tolerance=0, abs_gap_tolerance=1e-30: None
    result, _, _ = step(m, signature, (), {"gap_tolerance": 0, "abs_gap_tolerance": 1e-30})
    assert result is None
    a = m._trim_loss_pending[0]
    point = {v.name: np.asarray(float(x)) for v, x in zip(a.source.variables, a.point)}
    m.continuous("aux", lb=0, ub=1)
    ordinary = SolveResult(
        status="time_limit", objective=3.0, x=point, bound=2.5, bound_valid=True,
        bound_source="bnb_tree", gap_certified=False,
    )
    merged = finish(m, ordinary)
    assert merged.bound == a.bound and merged.bound_source == "trim_loss_cells"
    assert "trim_loss_cells/refused" not in (merged.solver_stats or {})


def test_inherited_tree_bound_is_compared_with_the_verified_price():
    # Reviewer's case: a setup fee of -1e8 at activation 0.999995. The verifier
    # prices the snapped point at -99999999; the raw point is priced 500 higher.
    # A tree bound at the raw price is above the verified price and is not kept.
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.validation.feasibility import verify_point

    m = direct(caps=(1,), fees=(-1e8,), demand=(1, 1), weights=(1, 1), lower=1, width=2)
    a = attempt(m, 60)
    y = [v.name for v in a.source.variables].index("y0")
    raw = np.array([float(v) for v in a.point])
    raw[y] = 0.999995
    checked = verify_point(m, raw, with_objective=True)
    priced = float(make_evaluator(m).evaluate_objective(raw))
    assert checked.ok and checked.objective < priced - 400
    a.point, a.upper = None, None
    r = SolveResult(
        status="time_limit",
        objective=priced,
        x={v.name: np.asarray(x) for v, x in zip(a.source.variables, raw)},
        bound=priced,
        bound_valid=True,
        bound_source="bnb_tree",
        gap_certified=False,
    )
    r = merge_bound(r, a, 1e-4, None, m)
    assert r.bound == a.bound <= checked.objective and r.bound_source == "trim_loss_cells"


def test_earlier_point_below_the_paid_bound_queues_nothing():
    # Reviewer's case: an earlier point priced below the paid bound must also
    # keep the certificate from the merge at return.
    from discopt.solvers.trim_loss_cells import finish

    m = direct()
    a = attempt(m, 60)
    point = {v.name: float(x) for v, x in zip(a.source.variables, a.point)}
    m._last_solve_result = SimpleNamespace(objective=float(a.bound) - 1, x=point)
    signature = lambda self, time_limit=60, gap_tolerance=0, abs_gap_tolerance=1e-30: None
    result, _, _ = step(m, signature, (), {"gap_tolerance": 0, "abs_gap_tolerance": 1e-30})
    assert result is None and "_trim_loss_pending" not in m.__dict__
    ordinary = SolveResult(status="time_limit", objective=None, bound=None, bound_valid=False)
    assert finish(m, ordinary) is ordinary and ordinary.bound is None


def test_a_recentred_twin_publishes_only_the_paid_pair(monkeypatch):
    # Shift 500 moves the integer levels, so the solve runs on the recentred
    # twin. Its exact optimum 2.1 holds for the twin's exact points, not the
    # original model's, so only the paid bound may be published.
    monkeypatch.setenv("DISCOPT_RECENTRE", "1")
    m, _, _ = levels(500)
    result = m.solve(time_limit=30)
    assert result.solver_stats["recentre/variables_moved"] >= 1
    assert result.algorithm_route == "trim_loss_cells"
    assert result.bound < 2.1 - 1e-6
