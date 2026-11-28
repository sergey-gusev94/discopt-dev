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


def service_model(
    form=1, items=ITEMS, costs=COSTS, extra_row=False, maximize=False, service=None, modes=MODES
):
    """A complete shared-service model with the capacity law in ``form`` (0-3).

    ``service`` holds the (lower, upper) bounds of each station's service.
    """
    m = discopt.Model()
    n, stations = len(items), len(costs)
    service = service or [(0, 1000)] * stations
    z = [[m.binary(f"z{i}_{j}") for j in range(stations)] for i in range(n)]
    objective = 0
    for j in range(stations):
        s = m.continuous(f"s{j}", lb=float(service[j][0]), ub=float(service[j][1]))
        ts, ys = [], []
        for k, (K, alpha, c, b) in enumerate(modes):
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


def pattern_cost(j, k, subset, items=ITEMS, costs=COSTS, service=None, modes=MODES):
    """The exact least cost of a station pattern, independently of the module."""
    lo, hi = service[j] if service else (0, 1000)
    a = sum((Q(costs[j][i]) for i in subset), Q(0))
    if k < 0:
        return None if subset else SERVICE_COST[j] * lo
    K, alpha, c, b = modes[k]
    D = sum((items[i] for i in subset), Q(0))
    if D >= K * alpha or D > K:  # the off link caps the utilization at one
        return None
    least = max(Q(lo), c * D / (K * alpha - D))
    return None if least > hi else b + a + SERVICE_COST[j] * least


def enumerate_optimum(items=ITEMS, costs=COSTS, service=None, modes=MODES):
    best = None
    n, stations = len(items), len(costs)
    for owner in itertools.product(range(stations), repeat=n):
        total = Q(0)
        for j in range(stations):
            subset = [i for i in range(n) if owner[i] == j]
            options = [
                pattern_cost(j, k, subset, items, costs, service, modes)
                for k in range(-1, len(modes))
            ]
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


def random_bounded_data(seed):
    """Random data with service floors, binding service ceilings and negative mode costs."""
    items, costs = random_data(seed)
    rng = random.Random(1000 + seed)
    service = [(Q(rng.randint(0, 4), 4), Q(rng.randint(6, 16), 4)) for _ in costs]
    modes = tuple((K, alpha, c, Q(rng.randint(-6, 6))) for K, alpha, c, _ in MODES)
    return items, costs, service, modes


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


@pytest.mark.parametrize("pool", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_proof_matches_enumeration_on_random_data(seed, pool):
    items, costs = random_data(seed)
    model = service_model(seed % 4, items, costs)
    source = sp.capture(model)
    optimum, choice = sp.prove(source, sp.Work(time.perf_counter() + 60, pool=pool))
    assert optimum == enumerate_optimum(items, costs)
    assert sp.check_witness(model, source, sp.point(source, choice), optimum)


@pytest.mark.parametrize("pool", [False, True])
@pytest.mark.parametrize("seed", range(10))  # ceilings bind at seeds 1 and 9
def test_proof_matches_enumeration_with_service_bounds(seed, pool):
    items, costs, service, modes = random_bounded_data(seed)
    model = service_model(seed % 4, items, costs, service=service, modes=modes)
    source = sp.capture(model)
    assert [(st.lo, st.hi) for st in source.stations] == service
    optimum, choice = sp.prove(source, sp.Work(time.perf_counter() + 60, pool=pool))
    assert optimum == enumerate_optimum(items, costs, service, modes)
    assert sp.check_witness(model, source, sp.point(source, choice), optimum)


@pytest.mark.parametrize("seed", range(6))
def test_pool_start_over_every_pattern_finds_the_optimum(seed):
    """Given every feasible pattern, the pool start is the enumerated optimum,
    at any item prices, and its value is the exact cost of its choice."""
    items, costs, service, modes = random_bounded_data(seed)
    source = sp.capture(service_model(seed % 4, items, costs, service=service, modes=modes))
    work = sp.Work(time.perf_counter() + 60, pool=True)
    chosen, upper = sp._greedy(source, work)
    pool = {}
    for j, st in enumerate(source.stations):
        for k in range(-1, len(st.modes)):
            for r in range(len(items) + 1):
                for subset in itertools.combinations(range(len(items)), r):
                    value = sp.cost(st, k, subset)
                    if value is not None:
                        pool[(j, k, subset)] = value
    rng = random.Random(seed)
    pi = [Q(rng.randint(-20, 20), 4) for _ in items]
    choice, value = sp._pool_start(source, pool, pi, chosen, upper, work)
    best = enumerate_optimum(items, costs, service, modes)
    assert value == best <= upper
    total = source.offset + sum(
        (sp.cost(st, k, subset) for st, (k, subset) in zip(source.stations, choice)), Q(0)
    )
    assert total == value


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
    """Run ``code`` with the switch set to ``switch``, or unset (the default) when None."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(DISCOPT_FEATURE_MARKERS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if switch is not None:
        env["DISCOPT_SHARED_SERVICE_MODELS"] = switch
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
    # The switch is on by default: with it unset the proof acts.
    out = _run(SOLVE.format(form=form, options="{}"), switch=None)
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
    assert model._last_solve_result is result
    # A stored last-solve point at zero prices at zero, below the optimum: it may
    # be an incumbent, so the proof publishes nothing.
    result.x = {name: 0.0 * value for name, value in result.x.items()}
    kwargs = {"time_limit": 60.0}
    assert sp.try_solve(model, (), kwargs) is None
    assert kwargs["time_limit"] < 60.0  # the recognized attempt's time is charged
    # Explicit start points and other options defer before any work.
    for option in ({"solver": "bb"}, {"initial_point": None}, {"warm_start": {}}):
        kwargs = {"time_limit": 60.0, **option}
        assert sp.try_solve(model, (), kwargs) is None and kwargs["time_limit"] == 60.0


def test_pool_start_is_on_by_default(monkeypatch):
    """Unset, DISCOPT_SHARED_SERVICE_MODELS_POOL starts the proof from the pool; =0 does not."""
    seen = []
    real = sp.Work

    def work(deadline, pool=False):
        seen.append(pool)
        return real(deadline, pool=pool)

    monkeypatch.setattr(sp, "Work", work)
    monkeypatch.delenv("DISCOPT_SHARED_SERVICE_MODELS", raising=False)
    for value in (None, "0"):
        if value is None:
            monkeypatch.delenv("DISCOPT_SHARED_SERVICE_MODELS_POOL", raising=False)
        else:
            monkeypatch.setenv("DISCOPT_SHARED_SERVICE_MODELS_POOL", value)
        result = sp.try_solve(service_model(2), (), {"time_limit": 60.0, "threads": 1})
        assert result.status == "optimal"
    assert seen == [True, False]


def test_invalid_options_are_rejected_as_with_the_switch_off():
    """The entry never answers a call that the ordinary route rejects."""
    code = """
        from test_shared_service_models import service_model
        for options in ({"warm_start": {}}, {"gap_tolerance": float("inf")}, {"max_nodes": "a"}):
            try:
                service_model(1).solve(time_limit=60, threads=1, **options)
                print("outcome returned")
            except Exception as exc:
                print("outcome", type(exc).__name__)
    """
    on, off = _run(code), _run(code, switch="0")
    outcomes = [line for line in on.splitlines() if line.startswith("outcome ")]
    assert outcomes == ["outcome TypeError", "outcome ValueError", "outcome TypeError"]
    assert [line for line in off.splitlines() if line.startswith("outcome ")] == outcomes
    assert "name=shared-service-models" not in on


def padded_model(pads):
    """``service_model(1)`` with ``pads`` zero terms summed into its objective."""
    from discopt.modeling.core import Constant, SumOverExpression

    model = service_model(1)
    objective = model._objective.expression
    model.minimize(SumOverExpression([objective] + [Constant(0.0)] * pads))
    return model


def decoded_operations(model):
    """The parser operations of decoding the objective and rows, as capture does."""
    from discopt._relax.shared_service import Parser

    parser = Parser(model)
    parser.expression(model._objective.expression)
    for con in model._constraints:
        parser.charge()
        parser.expression(con.body)
    return parser.operations


def test_capture_refuses_at_the_parser_budget():
    # Decoding leaves 100 to 160 operations, which the role checks then exceed.
    base, step = decoded_operations(padded_model(0)), decoded_operations(padded_model(1000))
    pads = (200_000 - 100 - base) * 1000 // (step - base)
    model = padded_model(pads)
    assert 200_000 - 160 < decoded_operations(model) <= 200_000 - 100
    with pytest.raises(sp.Refuse):
        sp.capture(model)
    kwargs = {"time_limit": 60.0, "threads": 1}
    assert sp.try_solve(model, (), kwargs) is None and kwargs == {"time_limit": 60.0, "threads": 1}


def rounding_model():
    """One station and one unit item, whose optimum binary64 sums round away.

    The proved witness has service 1/5, which binary64 stores 2^-56 high; times
    the service cost 5 * 2^30 the stored point's exact objective is 2^-24 above
    the optimum, while its binary64 price is the optimum.
    """
    m = discopt.Model()
    z = m.binary("z")
    s = m.continuous("s", lb=0, ub=1000)
    ts = [m.continuous(f"t{k}", lb=0, ub=10) for k in range(2)]
    ys = [m.binary(f"y{k}") for k in range(2)]
    for t, y in zip(ts, ys):
        m.subject_to(s * t + t - s <= 0)  # capacity 6 at unit utilization
        m.subject_to(t - y <= 0)
    m.subject_to(ys[0] + ys[1] <= 1)
    m.subject_to(z - 6.0 * ts[0] - 6.0 * ts[1] <= 0)
    m.subject_to(z == 1)
    m.minimize(5.0 * 2**30 * s - 2.0**30 * z + ys[0])
    return m


def test_stored_point_must_meet_the_optimum_exactly():
    import numpy as np
    from discopt.solvers._publication import exact_optimum

    model = rounding_model()
    source = sp.capture(model)
    optimum, choice = sp.prove(source, sp.Work(time.perf_counter() + 60))
    assert optimum == 0
    flat = np.asarray([float(v) for v in sp.point(source, choice)])
    stored = sp._evaluate(source.objective, [Q(v) for v in flat])
    assert stored - optimum == Q(1, 2**24)
    # Binary64 pricing alone would publish it; the stored objective refuses it.
    options = dict(gap_tolerance=1e-4, abs_gap_tolerance=None, exact=optimum, starts=[])
    assert exact_optimum(model, flat, 0.0, stored=(optimum, optimum), **options)
    assert exact_optimum(model, flat, 0.0, stored=(stored, stored), **options) is None
    assert sp.try_solve(model, (), {"time_limit": 60.0, "threads": 1}) is None
    # The solve continues on the ordinary route, as with the switch off.
    code = """
        import json
        from test_shared_service_models import rounding_model
        r = rounding_model().solve(time_limit=60, threads=1)
        print(json.dumps([r.status, r.objective, r.bound]))
    """
    on, off = _run(code), _run(code, switch="0")
    assert "name=shared-service-models applicable=1 acted=0 " in on
    assert on.splitlines()[-1] == off.splitlines()[-1]


def one_station_model():
    """One item and one station whose two legs of rounding add up past 1e-9.

    The stored point's exact objective lies 3.9e-10 above the exact optimum
    44/9 * 1e6 + 16777216, and rounding the bound down adds 8.3e-10: each leg
    is within the 1e-9 gap, their sum of 1.22e-9 is not.
    """
    m = discopt.Model()
    z = m.binary("z")
    s = m.continuous("s", lb=0, ub=10)
    ts = [m.continuous(f"t{k}", lb=0, ub=1) for k in range(2)]
    ys = [m.binary(f"y{k}") for k in range(2)]
    for t, y in zip(ts, ys):
        m.subject_to(s * t + t - s <= 0)
        m.subject_to(t - y <= 0)
    m.subject_to(ys[0] + ys[1] <= 1)
    m.subject_to(44 * z - 53 * ts[0] - 53 * ts[1] <= 0)
    m.subject_to(z == 1)
    m.minimize(1000000 * s + 16777216 * z + ys[1])
    return m


def test_stored_objective_must_close_on_the_final_published_bound():
    source = sp.capture(one_station_model())
    optimum, choice = sp.prove(source, sp.Work(time.perf_counter() + 60))
    assert optimum == Q(44, 9) * 10**6 + 16777216
    stored = sp._evaluate(source.objective, [Q(float(v)) for v in sp.point(source, choice)])
    bound = sp._down(optimum)
    assert stored - optimum <= Q(1, 10**9) and optimum - Q(bound) <= Q(1, 10**9)
    assert stored - Q(bound) > Q(1, 10**9)
    code = """
        import json
        from test_shared_service_models import one_station_model
        r = one_station_model().solve(time_limit=60, threads=1)
        print(json.dumps([r.status, r.objective, r.bound]))
    """
    on, off = _run(code), _run(code, switch="0")
    assert "name=shared-service-models applicable=1 acted=0 " in on
    assert on.splitlines()[-1] == off.splitlines()[-1]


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
