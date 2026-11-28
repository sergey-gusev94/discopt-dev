"""Objective-grid certificate (DISCOPT_PEDIGREE_GRID): proof, refusals and publication."""

import itertools
import json
import os
import random
import subprocess
import sys
from fractions import Fraction as Q
from types import SimpleNamespace

import pytest
from discopt._relax.pedigree_grid import grid_minimum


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


def test_bound_above_the_incumbent_refuses(capsys):
    from discopt._relax.pedigree_grid import optimum

    p = _plan([Q(1)])
    # The selection x = 0 has value 7 < lower, so the premise failed; a bare
    # grid test would certify 8.
    assert grid_minimum(p, Q(8), Q(9)) is not None
    assert optimum(SimpleNamespace(), p, {}, [1], Q(8), Q(9)) is None
    assert "[pedigree-grid] refused: contract failure" in capsys.readouterr().err


class _FailingStderr:
    def __init__(self, error):
        self.error = error

    def write(self, text):
        raise self.error

    def flush(self):
        raise self.error


@pytest.mark.parametrize("logging_on", [False, True])
@pytest.mark.parametrize("error", [BrokenPipeError, RuntimeError])
@pytest.mark.parametrize("markers", ["0", "1"])
def test_failed_grid_writes_keep_the_paid_result(monkeypatch, markers, error, logging_on):
    import logging
    import time

    import numpy as np
    from discopt import Model
    from discopt._relax.pedigree_lifting import plan, publish
    from discopt.solvers import _publication

    m = Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    m.minimize(-1.25 * x[0] + x[1] + 0.5 * x[2])
    m.subject_to(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[0] * x[2] + x[1] * x[2] <= 1)
    m.subject_to(x[0] + x[1] + x[2] == 1)
    p = plan(m, time.perf_counter() + 10)
    r, z, allowance = np.array([1.0, 0.0, 0.0]), Q(-5, 4), Q(1, 10**6)
    # The backend's bound, paid + allowance, lies above the checked incumbent:
    # the grid refuses with a contract failure, reported even with markers off.
    paid = z - allowance / 2

    def solve():
        monkeypatch.setattr(_publication, "start_points", lambda *a: [])
        result = publish(m, p, {}, r, z, paid, Q(0), allowance, 0, 3, "time_limit")
        return result.status, result.objective, result.bound, result.algorithm_route

    monkeypatch.setenv("DISCOPT_PEDIGREE_GRID", "0")
    expected = solve()
    monkeypatch.setenv("DISCOPT_PEDIGREE_GRID", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", markers)
    with monkeypatch.context() as patch:
        broken = _FailingStderr(error)
        patch.setattr(sys, "stderr", broken)
        if logging_on:
            # The debug line about the failed write goes to the same broken
            # stream; logging's own error report then raises again.
            from discopt._relax import pedigree_grid

            logger, level = pedigree_grid._logger, pedigree_grid._logger.level
            handler = logging.StreamHandler()
            patch.setattr(logging, "raiseExceptions", True)
            logger.addHandler(handler)
            logger.setLevel(logging.DEBUG)
        try:
            assert solve() == expected
        finally:
            if logging_on:
                logger.removeHandler(handler)
                logger.setLevel(level)
    assert expected[3] == "pedigree-lifting: final checked HiGHS MILP"


def test_fixed_zeros_do_not_enter_delta():
    p = _plan([Q(-1), Q(1, 3)], fixed={1})
    assert grid_minimum(p, Q(6), Q(6) - Q(1, 10**6)) == (Q(6), 1, Q(0))


_SCRIPT = """
import json, os, sys, time
import numpy as np
from discopt import Model
from discopt._relax.pedigree_lifting import attempt, plan
from discopt.solvers import _publication

def run(grid):
    if grid is None:  # unset: the default
        os.environ.pop("DISCOPT_PEDIGREE_GRID", None)
    else:
        os.environ["DISCOPT_PEDIGREE_GRID"] = grid
    m = Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    m.SENSE(OBJECTIVE)
    m.subject_to(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[0] * x[2] + x[1] * x[2] <= 1)
    m.subject_to(x[0] + x[1] + x[2] == 1)
    r = attempt(m, plan(m, time.perf_counter() + 10), {}, time.perf_counter() + 10)
    print("--- end of arm", file=sys.stderr, flush=True)
    return dict(status=r.status, objective=r.objective, bound=r.bound,
                certified=r.gap_certified, q=r.solver_stats.get("pedigree-grid/q"),
                cache=bool(getattr(m, "_nlp_evaluator_cache", None)))

if KNOWN:
    # A prior solve's point, priced natively as given, lies below m - epsilon.
    _publication.start_points = lambda *a: [np.array([2.0, 0.0, 0.0])]
print(json.dumps([run("0"), run(SECOND_ARM)]))
"""


def _arms(objective, maximize=False, known=False, on="1"):
    """Switch off, then on, in one fresh process (HiGHS keeps process-wide state).

    ``on=None`` leaves the switch unset in the second arm.

    Returns both results and each arm's stderr."""
    import highspy

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    script = (
        _SCRIPT.replace("SENSE", "maximize" if maximize else "minimize")
        .replace("OBJECTIVE", objective)
        .replace("KNOWN", str(known))
        .replace("SECOND_ARM", repr(on))
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
        env={**os.environ, "DISCOPT_FEATURE_MARKERS": "1"},
    )
    off, on = json.loads(out.stdout.splitlines()[-1])
    err_off, err_on, _ = out.stderr.split("--- end of arm")
    return off, on, err_off, err_on


@pytest.mark.parametrize("maximize", [False, True])
def test_switch_publishes_the_proved_optimum(maximize):
    sign = -1 if maximize else 1
    off, on, err_off, err_on = _arms(f"{sign}*(-1.25*x[0]+x[1]+0.5*x[2])", maximize)
    assert off["objective"] == sign * -1.25 and off["bound"] != off["objective"]
    assert "pedigree-grid" not in err_off
    assert "name=pedigree-grid applicable=1 acted=1" in err_on
    assert on["status"] == "optimal" and on["certified"]
    assert on["objective"] == on["bound"] == sign * -1.25
    assert on["q"] == 100


def test_off_grid_costs_keep_the_paid_result():
    off, on, _, err_on = _arms("-(1/3)*x[0]+x[1]")
    assert "name=pedigree-grid applicable=1 acted=0" in err_on
    assert "[pedigree-grid] refused: objective grid margin" in err_on
    keys = ("status", "objective", "bound", "q")
    assert [on[k] for k in keys] == [off[k] for k in keys]


def test_known_point_below_the_optimum_keeps_the_paid_result():
    off, on, _, err_on = _arms("-x[0]+x[1]", known=True)
    assert "[pedigree-grid] refused: exact-optimum publication check" in err_on
    keys = ("status", "objective", "bound", "q")
    assert [on[k] for k in keys] == [off[k] for k in keys]
    assert not on["cache"]


def test_switch_is_on_by_default():
    off, on, err_off, err_on = _arms("-1.25*x[0]+x[1]+0.5*x[2]", on=None)
    assert "pedigree-grid" not in err_off
    assert "name=pedigree-grid applicable=1 acted=1" in err_on
    assert on["status"] == "optimal" and on["objective"] == on["bound"] == -1.25
