"""Exact station-pattern proofs (``DISCOPT_SHARED_SERVICE_MODELS``).

The proof's answers are compared with complete enumeration of small models
written in each of the four stored forms of the capacity law. The switch is
read when discopt is first imported, so solves with it on run in a fresh
process.
"""

from __future__ import annotations

import itertools
import json
import os
import random
import subprocess
import sys
import textwrap
import time
from fractions import Fraction as Q
from pathlib import Path

import discopt
import pytest
from discopt.solvers import station_patterns as sp

ITEMS = (Q(2), Q(3), Q(5, 2), Q(4), Q(3, 2))
COSTS = ((1, 4, 2, 3, 5), (3, 1, 4, 2, 2))
MODES = ((Q(8), Q(1), Q(1), Q(5)), (Q(20), Q(1), Q(2), Q(12)))  # K, alpha, c, b
SERVICE_COST = (Q(3), Q(5, 2), Q(2))


def service_model(form=1, items=ITEMS, costs=COSTS, extra_row=False, maximize=False):
    """A complete shared-service model with the capacity law in ``form`` (0-3)."""
    m = discopt.Model()
    n, stations = len(items), len(costs)
    z = [[m.binary(f"z{i}_{j}") for j in range(stations)] for i in range(n)]
    objective = 0
    for j in range(stations):
        s = m.continuous(f"s{j}", lb=0, ub=1000)
        ts, ys = [], []
        for k, (K, alpha, c, b) in enumerate(MODES):
            t = m.continuous(f"t{j}_{k}", lb=0, ub=10)
            y = m.binary(f"y{j}_{k}")
            alpha, c = float(alpha), float(c)
            if form == 0:
                m.subject_to(t - alpha * s / (c + s) <= 0)
            elif form == 1:
                m.subject_to(s * t + c * t - alpha * s <= 0)
            elif form == 2:
                m.subject_to(s * t + c * t - alpha * s * y <= 0)
            else:
                m.subject_to(s * t + c * t * y - alpha * s * y <= 0)
            m.subject_to(t - y <= 0)
            ts.append((float(K), t))
            ys.append(y)
            objective = objective + float(b) * y
        m.subject_to(sum(ys) <= 1)
        m.subject_to(
            sum(float(items[i]) * z[i][j] for i in range(n)) - sum(K * t for K, t in ts) <= 0
        )
        objective = objective + float(SERVICE_COST[j]) * s
        objective = objective + sum(float(costs[j][i]) * z[i][j] for i in range(n))
    for i in range(n):
        m.subject_to(sum(z[i]) == 1)
    if extra_row:
        m.subject_to(z[0][0] + z[1][1] <= 1)
    (m.maximize if maximize else m.minimize)(objective)
    return m


def pattern_cost(j, k, subset, items=ITEMS, costs=COSTS):
    """The exact least cost of a station pattern, independently of the module."""
    a = sum((Q(costs[j][i]) for i in subset), Q(0))
    if k < 0:
        return None if subset else Q(0)
    K, alpha, c, b = MODES[k]
    D = sum((items[i] for i in subset), Q(0))
    if D >= K * alpha or D > K:  # the off link caps the utilization at one
        return None
    return b + a + SERVICE_COST[j] * c * D / (K * alpha - D)


def enumerate_optimum(items=ITEMS, costs=COSTS):
    best = None
    n, stations = len(items), len(costs)
    for owner in itertools.product(range(stations), repeat=n):
        total = Q(0)
        for j in range(stations):
            subset = [i for i in range(n) if owner[i] == j]
            options = [pattern_cost(j, k, subset, items, costs) for k in range(-1, len(MODES))]
            options = [v for v in options if v is not None]
            if not options:
                break
            total += min(options)
        else:
            best = total if best is None else min(best, total)
    return best


def random_data(seed):
    rng = random.Random(seed)
    items = tuple(Q(rng.randint(2, 12), 2) for _ in range(6))
    costs = tuple(tuple(rng.randint(-2, 6) for _ in items) for _ in range(3))
    return items, costs


@pytest.mark.parametrize("form", [0, 1, 2, 3])
def test_capture_reads_every_capacity_form(form):
    source = sp.capture(service_model(form))
    assert source.items == len(ITEMS) and len(source.stations) == 2
    for st, F in zip(source.stations, SERVICE_COST):
        assert st.F == F and st.lo == 0 and st.d == list(ITEMS)
        assert [(m.K, m.alpha, m.c, m.b, m.upper) for m in st.modes] == [
            (K, alpha, c, b, Q(1)) for K, alpha, c, b in MODES
        ]


@pytest.mark.parametrize("change", ["extra_row", "maximize"])
def test_capture_refuses_models_outside_the_class(change):
    with pytest.raises(sp.Refuse):
        sp.capture(service_model(1, **{change: True}))


@pytest.mark.parametrize("form", [0, 1, 2, 3])
def test_proof_matches_enumeration_and_witness_is_exact(form):
    model = service_model(form)
    source = sp.capture(model)
    optimum, choice = sp.prove(source, sp.Work(time.perf_counter() + 60))
    assert optimum == enumerate_optimum()
    x = sp.point(source, choice)
    assert sp.check_witness(model, source, x, optimum)
    x[source.stations[0].s] -= Q(1, 10**12)  # below its least service: infeasible
    assert not sp.check_witness(model, source, x, optimum)


@pytest.mark.parametrize("seed", range(6))
def test_proof_matches_enumeration_on_random_data(seed):
    items, costs = random_data(seed)
    model = service_model(seed % 4, items, costs)
    source = sp.capture(model)
    optimum, choice = sp.prove(source, sp.Work(time.perf_counter() + 60))
    assert optimum == enumerate_optimum(items, costs)
    assert sp.check_witness(model, source, sp.point(source, choice), optimum)


@pytest.mark.parametrize("seed", range(4))
def test_exact_kernel_prices_and_lists_every_pattern(seed):
    """The kernel's minimum and threshold lists equal complete enumeration."""
    items, costs = random_data(seed)
    rng = random.Random(100 + seed)
    source = sp.capture(service_model(1, items, costs))
    pi = [Q(rng.uniform(-3, 9)) for _ in items]  # binary64 prices, read exactly
    work = sp.Work(time.perf_counter() + 60)
    for j, st in enumerate(source.stations):
        exact = sp._Station(st, pi)
        every = {}
        for k in range(-1, len(MODES)):
            for r in range(len(items) + 1):
                for subset in itertools.combinations(range(len(items)), r):
                    value = pattern_cost(j, k, subset, items, costs)
                    if value is not None:
                        every[(k, subset)] = value - sum((pi[i] for i in subset), Q(0))
        least = min(every.values())
        assert sp._station_minimum(exact, work) == least
        threshold = least + Q(rng.randint(1, 8))
        listed = {(k, items): value for k, items, value in sp._station_list(exact, threshold, work)}
        assert listed == {key: v for key, v in every.items() if v < threshold}


def test_cover_kernel_finds_the_least_excess_cover():
    from discopt._rust import service_cover

    patterns = [
        (0, [0, 1], "3", "1"),
        (1, [2], "0", "1"),
        (0, [0], "1", "2"),
        (1, [1, 2], "1", "3"),
        (0, [], "5", "1"),
        (1, [], "0", "1"),
    ]
    answer, _, complete = service_cover(3, 2, patterns, ("4", "1"), 10.0, 10**6)
    assert complete and answer[:2] == ("5", "6") and sorted(answer[2]) == [2, 3]
    answer, _, complete = service_cover(3, 2, patterns, ("5", "6"), 10.0, 10**6)
    assert complete and answer is None


def test_exhausted_work_refuses():
    source = sp.capture(service_model(1))
    with pytest.raises(sp.Refuse):
        sp.prove(source, sp.Work(time.perf_counter() - 1))


def _run(code, switch="1"):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(
        DISCOPT_SHARED_SERVICE_MODELS=switch,
        DISCOPT_FEATURE_MARKERS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    header = f"import sys\nsys.path.insert(0, {str(Path(__file__).parent)!r})\n"
    script = header + textwrap.dedent(code)
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


SOLVE = """
    import json
    from test_shared_service_models import service_model
    model = service_model({form})
    r = model.solve(time_limit=60, threads=1, **{options})
    print(json.dumps([r.status, r.objective, r.bound, r.algorithm_route, r.node_count]))
"""


@pytest.mark.parametrize("form", [0, 3])
def test_solve_publishes_the_proved_optimum(form):
    out = _run(SOLVE.format(form=form, options="{}"))
    status, objective, bound, route, nodes = json.loads(out.splitlines()[-1])
    assert "name=shared-service-models applicable=1 acted=1 " in out
    optimum = enumerate_optimum()
    assert status == "optimal" and route.startswith("shared-service-models") and nodes == 0
    assert bound <= objective and abs(Q(objective) - optimum) <= Q(1, 10**9)


def test_entry_publishes_only_without_a_cheaper_start_point():
    model = service_model(2)
    kwargs = {"time_limit": 60.0, "threads": 1, "max_nodes": 10}
    result = sp.try_solve(model, (), kwargs)
    assert result.status == "optimal" and kwargs["time_limit"] == 60.0
    assert abs(Q(result.objective) - enumerate_optimum()) <= Q(1, 10**9)
    # The all-zero point prices at zero, below the optimum: it may be an incumbent.
    kwargs = {"time_limit": 60.0, "initial_point": [0.0] * len(model._variables)}
    assert sp.try_solve(model, (), kwargs) is None
    assert kwargs["time_limit"] < 60.0  # the recognized attempt's time is charged
    kwargs = {"time_limit": 60.0, "solver": "bb"}
    assert sp.try_solve(model, (), kwargs) is None and kwargs["time_limit"] == 60.0


def test_proof_runs_after_another_highs_solve():
    # HiGHS refuses a run whose thread count differs from its global scheduler.
    out = _run(
        """
        import time
        from scipy.optimize import linprog
        from discopt.solvers import station_patterns as sp
        from test_shared_service_models import enumerate_optimum, service_model
        assert linprog([1.0], A_eq=[[1.0]], b_eq=[1.0]).success
        source = sp.capture(service_model(1))
        optimum, _ = sp.prove(source, sp.Work(time.perf_counter() + 60))
        print(optimum == enumerate_optimum())
        """
    )
    assert out.splitlines()[-1] == "True"


def test_switch_off_imports_nothing():
    out = _run(
        """
        from discopt.modeling import core
        from test_shared_service_models import service_model
        service_model(3).solve(time_limit=60, threads=1)
        print("installed" if hasattr(core, "_station_try_solve") else "clean")
    """,
        switch="0",
    )
    assert out.splitlines()[-1] == "clean" and "name=shared-service-models" not in out
