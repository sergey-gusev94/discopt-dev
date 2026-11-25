"""Objective-grid certificate (DISCOPT_PEDIGREE_GRID): proof, refusals and publication."""

import itertools
import random
import time
from fractions import Fraction as Q
from types import SimpleNamespace

import numpy as np
import pytest
from discopt import Model
from discopt._relax.pedigree_grid import grid_minimum
from discopt._relax.pedigree_lifting import attempt, plan


def _plan(costs, maximize=False, fixed=()):
    objective = {(i,): Q(c) for i, c in enumerate(costs)}
    objective[()] = Q(7)
    upper = [0 if i in fixed else 1 for i in range(len(costs))]
    return SimpleNamespace(objective=objective, upper=upper, maximize=maximize)


def test_certified_minimum_is_below_every_feasible_selection():
    rng = random.Random(5)
    certified = repaired = 0
    for _ in range(1500):
        n = rng.randint(1, 6)
        maximize = rng.random() < 0.5
        # Decimal costs moved off the 0.01 grid by up to 1e-9, as stored doubles do.
        # Few distinct grid values, so selections often tie on the grid.
        costs = [Q(rng.randint(-30, 30), 100) + Q(rng.randint(-10, 10), 10**10) for _ in range(n)]
        fixed = {i for i in range(n) if rng.random() < 0.2}
        p = _plan(costs, maximize, fixed)
        flip = -1 if maximize else 1

        def z(x):
            return flip * (Q(7) + sum(costs[i] * x[i] for i in range(n)))

        points = [x for x in itertools.product((0, 1), repeat=n) if not any(x[i] for i in fixed)]
        feasible = rng.sample(points, rng.randint(1, len(points)))
        best = min(z(x) for x in feasible)
        # The incumbent need not be the exact optimum: any tie on the grid.
        r = rng.choice([x for x in feasible if z(x) - best <= Q(1, 10**8)])
        # Any bound up to the optimum, with a gap from 0 to about the grid step.
        lower = best - Q(rng.choice([0, 1, 10**4, 10**6, 10**7]), 10**9)
        found = grid_minimum(p, z(r), lower)
        if found is None:
            continue
        certified += 1
        m, q, delta = found
        assert z(r) - lower + delta <= Q(1, 100 * q)
        assert m == z(r) - delta
        assert all(m <= z(x) for x in feasible)
        repaired += m <= best < z(r)
    assert certified > 500 and repaired > 10


def test_weak_open_node_bound_refuses():
    p = _plan([Q(-3), Q(2)])
    z = Q(7) + Q(-3)
    assert grid_minimum(p, z, z - Q(1, 10**6)) is not None
    # A time-limited search leaves the open-node bound D far below the incumbent.
    assert grid_minimum(p, z, z - Q(1, 2)) is None
    # Just above the margin at q = 1: 1/100.
    assert grid_minimum(p, z, z - Q(1, 100) - Q(1, 10**12)) is None


def test_off_grid_costs_refuse():
    # A cost of 1/3 is 1/(3q) from every decimal grid, above the 1% margin.
    p = _plan([Q(-1, 3), Q(1)])
    z = Q(7) - Q(1, 3)
    assert grid_minimum(p, z, z) is None
    # The cost found on the 0.001 grid certifies at q = 1000.
    p = _plan([Q(-1234, 1000), Q(1)])
    assert grid_minimum(p, Q(7) - Q(1234, 1000), Q(7) - Q(1234, 1000) - Q(1, 10**8))[1] == 1000


def test_fixed_zeros_do_not_enter_delta():
    p = _plan([Q(-1), Q(1, 3)], fixed={1})
    assert grid_minimum(p, Q(6), Q(6) - Q(1, 10**6)) == (Q(6), 1, Q(0))


def _family(objective, maximize=False):
    m = Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    (m.maximize if maximize else m.minimize)(objective(x))
    m.subject_to(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[0] * x[2] + x[1] * x[2] <= 1)
    m.subject_to(x[0] + x[1] + x[2] == 1)
    return m


def _attempt(m):
    import highspy

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    p = plan(m, time.perf_counter() + 10)
    return attempt(m, p, {}, time.perf_counter() + 10)


@pytest.mark.parametrize("maximize", [False, True])
def test_switch_publishes_the_proved_optimum(monkeypatch, capsys, maximize):
    sign = -1 if maximize else 1
    objective = lambda x: sign * (-1.25 * x[0] + x[1] + 0.5 * x[2])  # noqa: E731
    paid = _attempt(_family(objective, maximize))
    assert paid.objective == sign * -1.25 and paid.bound != paid.objective
    monkeypatch.setenv("DISCOPT_PEDIGREE_GRID", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    r = _attempt(_family(objective, maximize))
    assert "name=pedigree-grid applicable=1 acted=1" in capsys.readouterr().err
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == r.bound == sign * -1.25
    assert r.solver_stats["pedigree-grid/q"] == 100


def test_off_grid_costs_keep_the_paid_result(monkeypatch, capsys):
    objective = lambda x: -(1 / 3) * x[0] + x[1]  # noqa: E731
    paid = _attempt(_family(objective))
    monkeypatch.setenv("DISCOPT_PEDIGREE_GRID", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    r = _attempt(_family(objective))
    err = capsys.readouterr().err
    assert "name=pedigree-grid applicable=1 acted=0" in err
    assert "[pedigree-grid] refused: objective grid margin" in err
    assert (r.status, r.objective, r.bound) == (paid.status, paid.objective, paid.bound)


def test_known_point_below_the_optimum_keeps_the_paid_result(monkeypatch, capsys):
    from discopt.solvers import _publication

    objective = lambda x: -x[0] + x[1]  # noqa: E731
    paid = _attempt(_family(objective))
    monkeypatch.setenv("DISCOPT_PEDIGREE_GRID", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    # A prior solve's point, priced natively as given, lies below m - epsilon.
    monkeypatch.setattr(_publication, "start_points", lambda *a: [np.array([2.0, 0.0, 0.0])])
    m = _family(objective)
    r = _attempt(m)
    assert "[pedigree-grid] refused: exact-optimum publication check" in capsys.readouterr().err
    assert (r.status, r.objective, r.bound) == (paid.status, paid.objective, paid.bound)
    assert not getattr(m, "_nlp_evaluator_cache", None)


def test_switch_off_prints_no_grid_marker(monkeypatch, capsys):
    monkeypatch.delenv("DISCOPT_PEDIGREE_GRID", raising=False)
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    r = _attempt(_family(lambda x: -x[0] + x[1]))
    assert "pedigree-grid" not in capsys.readouterr().err
    assert r.bound < r.objective == -1
