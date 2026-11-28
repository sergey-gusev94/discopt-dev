"""Exact search over openings for private quadratic allocation."""

import inspect
import itertools
import math
import os
import subprocess
import sys
import time
from fractions import Fraction as Q
from types import SimpleNamespace

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import allocation_exact as ax
from discopt._relax import allocation_projection as ap


def facility(cone, seed=0, F=5, J=6, sparse=False, opening_row=None):
    """A small squfl-like model: unit demands, unit links, square or cone costs."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.5, 30.0, size=(F, J)).round(3)
    fees = rng.uniform(1.0, 40.0, size=F).round(2)
    m = dm.Model()
    y = [m.binary(f"y{i}") for i in range(F)]
    cost = sum(float(fees[i]) * y[i] for i in range(F))
    for j in range(J):
        arcs = [i for i in range(F) if not sparse or (i + j) % 3]
        x = {i: m.continuous(f"x{i}_{j}", lb=0) for i in arcs}
        m.subject_to(sum(x.values()) == 1)
        for i in arcs:
            m.subject_to(x[i] - y[i] <= 0)
            if cone:
                t = m.continuous(f"t{i}_{j}", lb=0)
                m.subject_to(x[i] * x[i] - t * y[i] <= 0)
                cost = cost + float(q[i, j]) * t
            else:
                cost = cost + float(q[i, j]) * x[i] * x[i]
    if opening_row is not None:
        m.subject_to(opening_row(y))
    m.minimize(cost)
    return m


def enumerate_master(plan):
    """The exact master value of every opening vector, in rational arithmetic."""
    F = len(plan.fees)
    values = {}
    for bits in itertools.product((0, 1), repeat=F):
        value = plan.constant + sum((f for f, b in zip(plan.fees, bits) if b), Q(0))
        for block in plan.blocks:
            s = sum((a.weight**2 / ax._cost(a) for a in block.arcs if bits[a.selector]), Q(0))
            if s == 0:
                value = None
                break
            value += block.demand**2 / s
        if value is not None:
            values[bits] = value
    return values


def plan_of(m):
    return ap.recognize(m, time.perf_counter() + 5)


@pytest.mark.parametrize("cone", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("sparse", [False, True])
def test_search_bound_and_witness_match_rational_enumeration(cone, seed, sparse):
    m = facility(cone, seed=seed, sparse=sparse)
    plan = plan_of(m)
    exact = enumerate_master(plan)
    optimum = min(exact.values())
    opened, lower, upper, _ = ax.search(ax.Instance(plan), deadline=time.perf_counter() + 30)
    assert lower <= optimum <= upper
    assert upper - lower < Q(1, 10**12)
    x, value = ax.witness(m, plan, opened)
    assert value >= optimum and value - lower < Q(1, 10**12)
    # The witness is the source point of the opened set, written to model columns.
    names = [v.name for v in m._variables]
    assert {i for i in range(len(plan.fees)) if x[names.index(f"y{i}")] == 1} == set(opened)


@pytest.mark.parametrize("seed", range(6))
def test_lowered_node_bounds_never_exceed_any_completion(seed):
    """The binary64 node bound minus its margin is below every completion's value."""
    m = facility(True, seed=seed, F=6, J=5, sparse=seed % 2 == 1)
    plan = plan_of(m)
    instance = ax.Instance(plan)
    exact = enumerate_master(plan)
    rng = np.random.default_rng(seed)
    for _ in range(40):
        state = rng.integers(0, 3, size=instance.F)  # 0 closed, 1 open, 2 free
        on, free = state == 1, state == 2
        completions = [
            v
            for bits, v in exact.items()
            if all(b == 1 for b, s in zip(bits, state) if s == 1)
            and all(b == 0 for b, s in zip(bits, state) if s == 0)
        ]
        bounds = ax.node_bounds(instance, on, free)
        if bounds is None:
            assert not completions
            continue
        first, second, _, _ = bounds
        for value, margin in [first] + ([second] if second is not None else []):
            assert Q(value) - Q(margin) <= min(completions)


def exact_node_bounds(instance, on, free):
    """The two node bounds of :func:`ax.node_bounds` in rational arithmetic."""
    W = [[Q(float(w)) for w in row] for row in instance.W]
    D2 = [Q(float(d)) for d in instance.D2]
    f = [Q(float(v)) for v in instance.f]
    c0 = Q(instance.c0)
    J, F = len(D2), len(f)
    opened = [i for i in range(F) if on[i]]
    loose = [i for i in range(F) if free[i]]
    fees_open = sum((f[i] for i in opened), Q(0))
    SA = [sum((W[j][i] for i in opened + loose), Q(0)) for j in range(J)]
    first = c0 + fees_open + sum((min(Q(0), f[i]) for i in loose), Q(0))
    first += sum((D2[j] / SA[j] for j in range(J)), Q(0))
    SO = [sum((W[j][i] for i in opened), Q(0)) for j in range(J)]
    if not all(SO):
        return first, None
    delta = [
        sum((D2[j] * W[j][i] / (SO[j] * (SO[j] + W[j][i])) for j in range(J)), Q(0))
        for i in range(F)
    ]
    second = c0 + fees_open + sum((D2[j] / SO[j] for j in range(J)), Q(0))
    second += sum((min(Q(0), f[i] - delta[i]) for i in loose), Q(0))
    return first, second


@pytest.mark.parametrize("seed", range(4))
def test_node_bound_margins_cover_rounding_on_badly_scaled_data(seed):
    """|binary64 node bound - exact node bound| <= margin, data over 2**-60 .. 2**61."""
    rng = np.random.default_rng(seed)
    F, J = 7, 6

    def scaled(size, signed=False):
        values = rng.uniform(1, 2, size=size) * 2.0 ** rng.integers(-60, 61, size=size)
        return values * rng.choice([-1.0, 1.0], size=size) if signed else values

    W = scaled((J, F)) * (rng.random((J, F)) < 0.7)
    W[:, 0] = scaled(J)  # every customer keeps an arc
    instance = SimpleNamespace(
        F=F, W=W, D2=scaled(J), f=scaled(F, signed=True), c0=float(scaled(1, True)[0])
    )
    instance.N = 2 * F + J + 10
    checked = 0
    for _ in range(150):
        state = rng.integers(0, 3, size=F)
        on, free = state == 1, state == 2
        bounds = ax.node_bounds(instance, on, free)
        if bounds is None:
            continue
        first, second, _, _ = bounds
        exact_first, exact_second = exact_node_bounds(instance, on, free)
        assert abs(Q(first[0]) - exact_first) <= Q(first[1])
        assert (second is None) == (exact_second is None)
        if second is not None:
            assert abs(Q(second[0]) - exact_second) <= Q(second[1])
            checked += 1
    assert checked > 20


def test_exact_price_encloses_the_rational_value():
    m = facility(False, seed=3)
    plan = plan_of(m)
    instance = ax.Instance(plan)
    for bits, value in enumerate_master(plan).items():
        lo, hi = instance.exact_price(tuple(i for i, b in enumerate(bits) if b))
        assert lo <= value <= hi and hi - lo < Q(1, 10**15)


def test_arc_that_cannot_carry_its_demand_refuses():
    m = dm.Model()
    y = [m.binary(f"y{i}") for i in range(2)]
    x = [m.continuous(f"x{i}", lb=0) for i in range(2)]
    m.subject_to(x[0] + x[1] == 1)
    m.subject_to(x[0] - 0.5 * y[0] <= 0)
    m.subject_to(x[1] - y[1] <= 0)
    m.minimize(x[0] * x[0] + 2 * x[1] * x[1] + y[0] + y[1])
    with pytest.raises(ax.Refuse, match="whole demand"):
        ax.Instance(plan_of(m))


def test_search_budget_refuses():
    plan = plan_of(facility(False, seed=0))
    with pytest.raises(ax.Refuse, match="search budget"):
        ax.search(ax.Instance(plan), deadline=time.perf_counter() + 30, node_cap=1)


def test_search_past_its_deadline_refuses_before_any_pricing(monkeypatch):
    instance = ax.Instance(plan_of(facility(False, seed=0)))

    def priced(*_):
        raise AssertionError("priced after the deadline")

    monkeypatch.setattr(ax, "_float_price", priced)
    monkeypatch.setattr(instance, "exact_price", priced)
    with pytest.raises(ax.Refuse, match="search budget"):
        ax.search(instance, deadline=0.0, clock=lambda: 1.0)


def test_witness_refuses_a_violated_opening_row():
    # Recognition drops opening-only rows from the lower model; the witness
    # must still satisfy them exactly.
    m = facility(False, seed=0, opening_row=lambda y: sum(y) >= len(y))
    plan = plan_of(m)
    opened, *_ = ax.search(ax.Instance(plan), deadline=time.perf_counter() + 30)
    assert len(opened) < len(plan.fees)
    with pytest.raises(ax.Refuse, match="witness row"):
        ax.witness(m, plan, opened)


def run_attempt(monkeypatch, capsys, model, **kwargs):
    """Call the attempt in process; return its result, whether it kept the caller's
    argument objects, and the marker lines."""
    from discopt import solver

    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    args, kwargs = (model,), {"time_limit": 20.0, "threads": 1, **kwargs}
    result, args_out, kwargs_out = ax.attempt(inspect.signature(solver.solve_model), args, kwargs)
    kept = args_out is args and kwargs_out is kwargs
    return result, kept, capsys.readouterr().err


def outside_model():
    m = dm.Model()
    y = m.binary("y")
    x = m.continuous("x", lb=0, ub=2)
    m.subject_to(x + y >= 1)
    m.minimize(x * x * x + y)
    return m


def test_witness_above_the_published_bound_by_more_than_epsilon_refuses(monkeypatch, capsys):
    """The proved m equals the witness value, but its binary64 rounding lies
    5 * 2**-32 > 1e-9 below it, so the published pair would not close. The
    shared gate, which compares the stored point's exact objective with the
    final bound, refuses before the route's own check of the published bound."""
    q = 3.0 * 2**32
    m = dm.Model()
    y = m.binary("y")
    x = m.continuous("x", lb=0)
    m.subject_to(x == 1)
    m.subject_to(x - y <= 0)
    m.minimize((2.0**24 - q) + 5 * 2.0**-32 * y + q * x * x)
    result, _, err = run_attempt(monkeypatch, capsys, m)
    assert result is None
    assert "[allocationexact] refused: publication check" in err
    assert "applicable=1 acted=0" in err


def declared_relation(m):
    from discopt.mpec import complementarity

    x = next(v for v in m._variables if v.name == "x0_0")
    m._complementarities.append(complementarity(x, x, name="unlowered"))
    return m


@pytest.mark.parametrize(
    "case, options",
    [
        ("plain", {}),
        ("strategy", {"strategy": "invalid"}),
        ("strategy", {"strategy": "depth_first"}),
        ("max_nodes", {"max_nodes": 1}),
        ("gap", {"gap_tolerance": -1.0}),
        ("gap", {"gap_tolerance": math.nan}),
        ("relation", {}),
        ("outside", {}),
    ],
)
def test_attempt_declines_what_the_solve_entry_rejects(monkeypatch, capsys, case, options):
    if case == "outside":
        m = outside_model()
    elif case == "relation":
        m = declared_relation(facility(False, seed=0))
    else:
        m = facility(False, seed=0)
    attributes = set(vars(m))
    result, kept, err = run_attempt(monkeypatch, capsys, m, **options)
    if case == "plain":  # the same model and call with plain options act
        assert result is not None and result.status == "optimal"
        assert "applicable=1 acted=1" in err
        return
    assert result is None and kept
    assert "[feature] name=allocationexact applicable=0 acted=0" in err
    assert "refused:" not in err
    assert set(vars(m)) == attributes


DIRECT = """
import sys
sys.path.insert(0, {tests!r})
from test_allocation_exact import facility
from discopt.solver import solve_model
for options in ({{"strategy": "invalid"}}, {{"gap_tolerance": -1.0}}):
    try:
        r = solve_model(facility(False, seed=0), time_limit=20, threads=1, **options)
        print("SOLVED", list(options), r.status)
    except ValueError:
        print("VALUEERROR", list(options))
"""


def test_direct_solve_model_still_validates_with_the_switch_on():
    env = {**os.environ, "DISCOPT_ALLOCATION_EXACT_SEARCH": "1", "OMP_NUM_THREADS": "1"}
    script = DIRECT.format(tests=os.path.dirname(__file__))
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.splitlines()[:2] == [
        "VALUEERROR ['strategy']",
        "VALUEERROR ['gap_tolerance']",
    ], out.stdout


SOLVE = """
import sys
from fractions import Fraction as Q
sys.path.insert(0, {tests!r})
from test_allocation_exact import facility, enumerate_master, plan_of
row = {row}
m = facility({cone}, seed=1, opening_row=row)
values = enumerate_master(plan_of(m))
# With the opening row only the all-open vector is feasible.
optimum = values[max(values)] if row is not None else min(values.values())
r = m.solve(time_limit=20, threads=1)
print("RESULT", r.status, repr(r.objective), repr(r.bound), float(optimum), r.algorithm_route)
"""


def solve_in_subprocess(enabled, cone=True, row=None):
    """Solve with the switch set to ``enabled``, or unset (the default) when None."""
    env = {
        **os.environ,
        "DISCOPT_ALLOCATION_EXACT_SEARCH": enabled,
        "DISCOPT_FEATURE_MARKERS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    }
    if enabled is None:
        del env["DISCOPT_ALLOCATION_EXACT_SEARCH"]
    script = SOLVE.format(tests=os.path.dirname(__file__), cone=cone, row=row)
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stdout + out.stderr
    line = next(s for s in out.stdout.splitlines() if s.startswith("RESULT"))
    status, objective, bound, optimum = line.split()[1:5]
    return status, float(objective), float(bound), float(optimum), out.stderr


@pytest.mark.parametrize("cone", [False, True])
def test_solve_publishes_the_proved_optimum(cone):
    # The switch is on by default: with it unset the search acts.
    status, objective, bound, optimum, err = solve_in_subprocess(None, cone)
    assert "[feature] name=allocationexact applicable=1 acted=1" in err
    assert status == "optimal"
    assert bound <= objective and objective - bound <= 1e-9
    assert abs(objective - optimum) <= 1e-9 and bound <= optimum + 1e-12


def test_refused_attempt_leaves_a_correct_ordinary_solve():
    status, objective, bound, optimum, err = solve_in_subprocess(
        "1", False, row="lambda y: sum(y) >= len(y)"
    )
    assert "[feature] name=allocationexact applicable=1 acted=0" in err
    assert "[allocationexact] refused: witness row" in err
    assert status == "optimal" and abs(objective - optimum) <= 1e-4 * abs(optimum)


def test_switch_off_imports_nothing():
    script = (
        "import sys, discopt, discopt.solver as s;"
        "assert 'discopt._relax.allocation_exact' not in sys.modules;"
        "assert s._allocation_step is None"
    )
    env = {**os.environ, "DISCOPT_ALLOCATION_EXACT_SEARCH": "0"}
    env.pop("DISCOPT_ALLOCATION_PROJECTION_MASTER", None)
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stdout + out.stderr
