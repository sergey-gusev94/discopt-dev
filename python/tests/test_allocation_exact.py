"""Exact search over openings for private quadratic allocation."""

import itertools
import os
import subprocess
import sys
import time
from fractions import Fraction as Q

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
    W, D2, f, c0 = instance.W, instance.D2, instance.f, instance.c0
    for _ in range(40):
        state = rng.integers(0, 3, size=instance.F)  # 0 closed, 1 open, 2 free
        on, free = state == 1, state == 2
        completions = [
            v
            for bits, v in exact.items()
            if all(b == 1 for b, s in zip(bits, state) if s == 1)
            and all(b == 0 for b, s in zip(bits, state) if s == 0)
        ]
        SA = W @ (on | free)
        if not (SA > 0).all():
            assert not completions
            continue
        A = float((D2 / SA).sum())
        first = Q(c0 + float(f @ on) + float(np.minimum(0, f[free]).sum()) + A) - Q(
            ax._margin(instance.N, abs(c0) + float(np.abs(f[on | free]).sum()) + A)
        )
        assert first <= min(completions)
        SO = W @ on
        if (SO > 0).all():
            R = float((D2 / SO).sum())
            delta = (D2[:, None] * W / (SO[:, None] * (SO[:, None] + W))).sum(axis=0)
            second = Q(
                c0 + float(f @ on) + R + float(np.minimum(0, f[free] - delta[free]).sum())
            ) - Q(
                ax._margin(
                    instance.N,
                    abs(c0) + float(np.abs(f[on | free]).sum()) + R + float(delta[free].sum()),
                )
            )
            assert second <= min(completions)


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


def test_witness_refuses_a_violated_opening_row():
    # Recognition drops opening-only rows from the lower model; the witness
    # must still satisfy them exactly.
    m = facility(False, seed=0, opening_row=lambda y: sum(y) >= len(y))
    plan = plan_of(m)
    opened, *_ = ax.search(ax.Instance(plan), deadline=time.perf_counter() + 30)
    assert len(opened) < len(plan.fees)
    with pytest.raises(ax.Refuse, match="witness row"):
        ax.witness(m, plan, opened)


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
    env = {
        **os.environ,
        "DISCOPT_ALLOCATION_EXACT_SEARCH": enabled,
        "DISCOPT_FEATURE_MARKERS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    }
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
    status, objective, bound, optimum, err = solve_in_subprocess("1", cone)
    assert "[feature] name=allocationexact applicable=1 acted=1" in err
    assert status == "optimal"
    assert bound <= objective and objective - bound <= 1e-9
    assert abs(objective - optimum) <= 1e-9 and bound <= optimum + 1e-12


def test_refused_attempt_leaves_a_correct_ordinary_solve():
    status, objective, bound, optimum, err = solve_in_subprocess(
        "1", False, row="lambda y: sum(y) >= len(y)"
    )
    assert "[feature] name=allocationexact applicable=1 acted=0" in err
    assert "witness row" in err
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
