"""Exact layout bounds, source witnesses, refusal, and feature lifetime."""

import json
import os
import subprocess
import sys
from fractions import Fraction as Q
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from discopt import Model
from discopt.solvers.rectangle_layouts import (
    Budget,
    Layout,
    Refusal,
    down,
    dual,
    empty,
    polish,
    rounded,
    search,
)


def layout_model(hull=False):
    m = Model("renamed")
    x = [m.continuous(f"position_{i}", lb=0, ub=10) for i in range(4)]
    z = [m.binary(f"choice_{i}") for i in range(4)]
    m.subject_to(sum(z) == 1)
    for k, (i, j) in enumerate(((0, 1), (1, 0), (2, 3), (3, 2))):
        if hull:
            copies = []
            for center in (i, j):
                cp = [m.continuous(f"copy_{k}_{center}_{a}", lb=0, ub=8) for a in range(4)]
                for a in range(4):
                    m.subject_to(cp[a] <= 10 * z[a])
                m.subject_to(sum(cp) == x[center])
                copies.append(cp)
            m.subject_to(copies[1][k] - copies[0][k] >= z[k])
        else:
            m.subject_to(x[j] - x[i] >= 1 - 11 * (1 - z[k]))
    m.minimize(sum(3 * t * t - 2 * t for t in x) + 7)
    m._constraints.reverse()
    return m


def test_non_dyadic_optimum_and_exact_lift():
    m = layout_model()
    p = Layout(m, Budget())
    point, lower, maps = search(p, Budget())
    x, value = p.lift(point)
    assert lower == Q(22, 3)
    assert value >= lower and maps > 0
    assert 0 <= value - Q(down(lower)) <= Q(1, 10**9)
    from discopt.validation.feasibility import verify_point

    assert verify_point(m, np.array(x), with_objective=True).ok


def test_deep_reader_sum_is_bounded_without_recursive_parsing():
    m = layout_model()
    expression = m._objective.expression
    for _ in range(160):
        expression = expression + 0.0 * m._variables[0]
    m.minimize(expression)
    p = Layout(m, Budget())
    assert p.constant == 7 and p.n == 4


def test_single_element_vector_refuses_before_bound_conversion():
    m = Model()
    x = m.continuous("one_element_array", shape=(1,), lb=0, ub=1)
    m.binary("selector")
    m.minimize(x[0] * x[0])
    with pytest.raises(Refusal):
        Layout(m, Budget())


def test_hull_implied_caps_and_ownership():
    p = Layout(layout_model(True), Budget())
    assert p.hi == [8.0] * 4
    m = layout_model(True)
    m._variables[8].lb = np.array(-1.0)
    with pytest.raises(Refusal):
        Layout(m, Budget())


def test_exact_boundary_dual_and_graph():
    p = SimpleNamespace(
        n=2, c=[1.0, 1.0], e=[20.0, 20.0], lo=[0.0, 0.0], hi=[38.0, 38.0], edges=[], constant=Q(0)
    )
    p.feasible = lambda rows, x: all(Q(0) <= t <= Q(38) for t in x) and all(
        x[j] - x[i] >= Q(d) for i, j, d in rows
    )
    p.value = lambda x: sum(t * t + 20 * t for t in x)
    b = Budget()
    assert dual(p, [(0, 1, 5.0)], [], [30.0], b) == 125
    exact = polish(p, [(0, 1, 5.0)], [0.0, 5.0], b)
    assert exact[1] == 125 and rounded(p, [(0, 1, 5.0)], exact) == [0.0, 5.0]
    assert empty(p, [(0, 1, 40.0)], b)
    assert not empty(p, [(0, 1, 38.0)], b)
    with pytest.raises(Refusal):
        dual(p, [(0, 1, 5.0)], [], [], b)


def test_near_tolerance_native_point_is_not_an_exact_witness():
    from discopt.validation.feasibility import verify_point

    m = layout_model()
    p = Layout(m, Budget())
    point, _, _ = search(p, Budget())
    x, _ = p.lift(point)
    selected = next(b for b in p.partitions[0] if x[b] == 1.0)
    i, j, d = p.relations[selected]
    moved = list(point)
    moved[j] -= 1e-8
    candidate = list(x)
    candidate[p.centers[j]] = moved[j]
    assert verify_point(m, np.array(candidate)).ok
    with pytest.raises(Refusal):
        p.lift(moved)


def test_refusal_preserves_model_arguments_and_budgets(monkeypatch):
    import discopt._rectangle_layouts_entry as entry

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_RECTANGLE_LAYOUTS", "1")
    m = layout_model()
    before = (tuple(m._variables), tuple(m._constraints), m._objective, dict(m.__dict__))
    args = dict(model=m, time_limit=60.0, gap_tolerance=1e-4, kwargs={})
    saved = dict(args)
    monkeypatch.setattr(Budget, "step", lambda *args: (_ for _ in ()).throw(Refusal()))
    assert entry.prepare(args) is None
    assert args == saved
    assert tuple(m._variables) == before[0] and tuple(m._constraints) == before[1]
    assert m._objective is before[2] and m.__dict__ == before[3]


@pytest.mark.parametrize("existing_cache", [False, True])
def test_late_refusal_does_not_create_or_reorder_native_cache(monkeypatch, existing_cache):
    import discopt._rectangle_layouts_entry as entry
    import discopt.solver as solver
    from discopt._tape_nlp_evaluator import make_evaluator

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_RECTANGLE_LAYOUTS", "1")
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "tape")
    m = layout_model()
    if existing_cache:
        objective = m._objective
        make_evaluator(m)
        m.minimize(objective.expression + 1)
        make_evaluator(m)
        m._objective = objective
    before = dict(m.__dict__)
    order = list(getattr(m, "_tape_evaluator_cache", {}).items())
    args = dict(model=m, time_limit=60.0, gap_tolerance=1e-4, kwargs={})
    saved = dict(args)
    monkeypatch.setattr(solver, "_gap_values_converged", lambda *args: False)
    remaining = entry.prepare(args)
    assert isinstance(remaining, float) and 0 <= remaining < 60
    assert args == saved and m.__dict__ == before
    assert list(getattr(m, "_tape_evaluator_cache", {}).items()) == order


def test_explicit_jax_checker_and_builder_placeholder_refuse(monkeypatch):
    import discopt._rectangle_layouts_entry as entry

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_RECTANGLE_LAYOUTS", "1")
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    m = layout_model()
    assert entry.prepare(dict(model=m, time_limit=60.0, gap_tolerance=1e-4, kwargs={})) is None
    m._objective._is_placeholder = True
    with pytest.raises(Refusal):
        Layout(m, Budget())


def test_unreliable_proposal_and_extra_source_row_refuse():
    p = Layout(layout_model(), Budget())
    with pytest.raises(Refusal):
        search(p, Budget(), proposal=lambda *args: ([0.0] * 4, [], []))
    m = layout_model()
    m.subject_to(m._variables[0] + m._variables[2] <= 9)
    with pytest.raises(Refusal):
        Layout(m, Budget())


@pytest.mark.parametrize("startup", ["0", "1"])
@pytest.mark.parametrize("direct", [False, True])
def test_import_time_availability_snapshot(startup, direct):
    code = f"""import os
import discopt
{"import discopt.solver" if direct else ""}
from discopt import _rectangle_layouts_entry as entry
assert entry.AVAILABLE is {startup == "1"}
os.environ["DISCOPT_RECTANGLE_LAYOUTS"] = "1"
assert entry.AVAILABLE is {startup == "1"}
os.environ["DISCOPT_RECTANGLE_LAYOUTS"] = "0"
assert entry.prepare({{}}) is None
os.environ["DISCOPT_RECTANGLE_LAYOUTS"] = "1"
assert entry.AVAILABLE is {startup == "1"}
"""
    env = dict(os.environ, DISCOPT_RECTANGLE_LAYOUTS=startup)
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=30)


def test_completed_entry_checks_original_point(monkeypatch):
    import discopt._rectangle_layouts_entry as entry

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_RECTANGLE_LAYOUTS", "1")
    m = layout_model()
    r = entry.prepare(dict(model=m, time_limit=60.0, gap_tolerance=1e-4, kwargs={}))
    assert r is not None and r.status == "optimal" and r.bound_valid and r.gap_certified
    assert 0 <= r.objective - r.bound <= 1e-9
    assert r.bound <= 22 / 3 + 1e-14


@pytest.mark.parametrize("mode", ["worker", "inline"])
@pytest.mark.parametrize("switch", ["0", "1"])
def test_pinned_baseline_refusing_frame_chain(mode, switch, tmp_path):
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        pytest.skip("pinned CPython 3.12 baseline")
    root = Path(__file__).parent
    fixture = json.loads((root / "solve_frame_layout.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update({key: "0" for key in fixture["off_switches"]})
    env.update(
        DISCOPT_RECTANGLE_LAYOUTS=switch,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    output = tmp_path / "frames.json"
    subprocess.run(
        [sys.executable, str(root / "_frame_layout_probe.py"), mode, str(output)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    actual = json.loads(output.read_text())
    for row in actual:
        if row["name"] == "<module>":
            row["file"] = "<driver>"
        elif row["file"].endswith("/threading.py"):
            row["file"] = "stdlib/threading.py"
    assert actual == fixture["worker" if mode == "worker" else "inline_off"]


@pytest.mark.parametrize("bound", [-9.999e19, 9.999e19])
def test_default_or_unbounded_centre_box_refuses(bound):
    # Hull caps keep the effective box finite. A big-M fixture would already
    # refuse because widening its raw box breaks the redundancy check.
    m = layout_model(True)
    v = m._variables[0]
    if bound < 0:
        v.lb = np.array(bound)
    else:
        v.ub = np.array(bound)
    with pytest.raises(Refusal):
        Layout(m, Budget())


def test_admitted_failure_pays_elapsed_time_and_unexpected_exception(monkeypatch):
    import discopt._rectangle_layouts_entry as entry
    import discopt.solvers.rectangle_layouts as layout

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_RECTANGLE_LAYOUTS", "1")
    clock = [100.0]
    monkeypatch.setattr(entry.time, "perf_counter", lambda: clock[0])

    def fail(*args):
        clock[0] += 0.25
        raise KeyError("unrecognized proposal")

    monkeypatch.setattr(layout, "search", fail)
    args = dict(model=layout_model(), time_limit=60.0, gap_tolerance=1e-4, kwargs={})
    assert entry.prepare(args) == 59.75
    assert args["time_limit"] == 60.0
    args["time_limit"] = 0.1
    assert entry.prepare(args) == 0.0


@pytest.mark.parametrize(
    "switch,limit,delay,expected,clock_stop",
    [
        # Off: the fixed deadline, min(2 s, limit), binds on a slow machine.
        ("0", 60.0, 3.0, 57.0, 1),
        # On by default: the counters decide at 60 s, with a 10 s backstop.
        (None, 60.0, 3.0, "optimal", 0),
        # On: the backstop is never tighter than 2 s (10 s / 6 is 1.67 s) ...
        ("1", 10.0, 1.8, "optimal", 0),
        # ... and still refuses, charged, once a slow search passes it.
        ("1", 12.0, 3.0, 9.0, 1),
    ],
)
def test_work_limits_switch_sets_the_clock_backstop(
    monkeypatch, capsys, switch, limit, delay, expected, clock_stop
):
    import discopt._rectangle_layouts_entry as entry
    import discopt.solvers.rectangle_layouts as layout

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_RECTANGLE_LAYOUTS", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    if switch is None:
        monkeypatch.delenv("DISCOPT_RECTANGLE_LAYOUTS_WORK_LIMITS", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_RECTANGLE_LAYOUTS_WORK_LIMITS", switch)
    clock = [100.0]
    monkeypatch.setattr(entry.time, "perf_counter", lambda: clock[0])
    original = layout.search

    def slow(*args):
        clock[0] += delay
        return original(*args)

    monkeypatch.setattr(layout, "search", slow)
    r = entry.prepare(dict(model=layout_model(), time_limit=limit, gap_tolerance=1e-4, kwargs={}))
    if expected == "optimal":
        assert r is not None and not isinstance(r, float) and r.status == "optimal"
    else:
        assert r == expected
    assert f"clock_stop={clock_stop}" in capsys.readouterr().out


def test_recognition_cap_refuses_inside_the_walk():
    # Without the cap the walk runs to the end; with it, recognition refuses
    # at the first visit past the cap.
    full = Budget()
    Layout(layout_model(), full)
    assert full.visits > 6
    capped = Budget(recognition=5)
    with pytest.raises(Refusal):
        Layout(layout_model(), capped)
    assert capped.visits == 6


def test_remaining_time_is_used_by_ordinary_solve(monkeypatch):
    import inspect

    import discopt.solver as solver

    class Captured(BaseException):
        pass

    original_clock = solver.time.perf_counter
    observed = []

    def clock():
        frame = sys._getframe(1)
        if frame.f_code.co_name == "solve_model" and frame.f_locals.get("_spent") == 37.5:
            observed.append((frame.f_locals["time_limit"],
                             frame.f_locals["_ipx_entry_args"]["time_limit"]))
            raise Captured()
        return original_clock()

    monkeypatch.setattr(solver, "_rectangle_layouts_prepare", lambda args: 37.5)
    monkeypatch.setattr(solver.time, "perf_counter", clock)
    with pytest.raises(Captured):
        inspect.unwrap(solver.solve_model)(layout_model(), time_limit=60.0)
    assert observed == [(37.5, 37.5)]


def test_nested_solves_skip_gate(monkeypatch):
    import discopt._rectangle_layouts_entry as entry
    import discopt.debug as debug
    import discopt.solver as solver

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_RECTANGLE_LAYOUTS", "1")
    args = dict(model=layout_model(), time_limit=60.0, gap_tolerance=1e-4, kwargs={})
    monkeypatch.setattr(debug._TLS, "depth", 2, raising=False)
    assert entry.prepare(args) is None
    monkeypatch.setattr(debug._TLS, "depth", 1)
    token = solver._IPX_CHEAP_FIRST_IN_PROBE.set(True)
    try:
        assert entry.prepare(args) is None
    finally:
        solver._IPX_CHEAP_FIRST_IN_PROBE.reset(token)
    token = solver._IPX_RACE_ARM.set("role1")
    try:
        assert entry.prepare(args) is None
    finally:
        solver._IPX_RACE_ARM.reset(token)
