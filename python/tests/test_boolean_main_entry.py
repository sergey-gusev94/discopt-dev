"""Main integration: dynamic switches, precedence and unchanged caller budgets."""

from types import SimpleNamespace

import pytest
from discopt import _boolean_levels_entry as entry
from discopt.modeling.core import _SOLVE_DEPTH
from discopt.solvers import boolean_levels as levels
from test_boolean_levels import layered


@pytest.mark.parametrize("master", ["0", "1"])
@pytest.mark.parametrize("enabled", ["0", "1"])
def test_switches_are_read_after_import(monkeypatch, master, enabled):
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", master)
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", enabled)
    calls = []
    answer = SimpleNamespace(wall_time=0)
    monkeypatch.setattr(levels, "try_solve_levels", lambda *a, **k: calls.append(k) or answer)
    options = dict(model=layered(), time_limit=60)
    assert entry.attempt(options) is (answer if master == enabled == "1" else None)
    assert len(calls) == (master == enabled == "1")
    entry.clock_start(options["model"], 0)


def test_defaults_are_on_and_explicit_opt_outs_are_dynamic(monkeypatch):
    monkeypatch.delenv("DISCOPT_BOOLEAN_EXACT", raising=False)
    monkeypatch.delenv("DISCOPT_BOOLEAN_EXACT_LEVELS", raising=False)
    calls = []
    monkeypatch.setattr(levels, "try_solve_levels", lambda *a, **k: calls.append(True))
    options = dict(model=layered(), time_limit=60)
    assert entry.attempt(options) is None and calls == [True]
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "0")
    assert entry.attempt(options) is None and calls == [True]
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "0")
    assert entry.attempt(options) is None and calls == [True]
    entry.clock_start(options["model"], 0)


def test_refusal_preserves_arguments_and_debits_only_its_own_clock(monkeypatch):
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    clock = [100.0]
    monkeypatch.setattr(entry.time, "perf_counter", lambda: clock[0])

    def refuse(*args, **kwargs):
        clock[0] += 5
        return None

    monkeypatch.setattr(levels, "try_solve_levels", refuse)
    options = dict(model=layered(), time_limit=60)
    original = options.copy()
    assert entry.attempt(options) is None and options == original
    # Main's cycle preparation spent three seconds and already debited its
    # time_limit. Its ordinary clock starts at 108; charge only five extra.
    assert entry.clock_start(options["model"], 108) == 103
    assert entry.clock_start(options["model"], 108) == 108
    clock[0] = 100
    entry.attempt(options)
    # An enclosing polar clock already covers the entire level attempt.
    assert entry.clock_start(options["model"], 95) == 95


def test_public_attempt_is_not_repeated_in_its_worker(monkeypatch):
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    calls = []
    monkeypatch.setattr(levels, "try_solve_levels", lambda *a, **k: calls.append(True))
    model = layered()
    token = _SOLVE_DEPTH.set(1)
    try:
        assert entry.attempt(dict(self=model, time_limit=60)) is None
        assert entry.attempt(dict(model=model, time_limit=60)) is None
        assert calls == [True]
    finally:
        _SOLVE_DEPTH.reset(token)
    entry.clock_start(model, 0)


@pytest.mark.parametrize("option,value", [
    ("partitions", 4),
    ("gap_tolerance", -1),
    ("abs_gap_tolerance", -1),
    ("time_limit", float("nan")),
])
def test_public_options_are_checked_before_boolean_work(monkeypatch, option, value):
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    monkeypatch.setattr(levels, "try_solve_levels", lambda *a, **k: pytest.fail("invalid call"))
    with pytest.raises(ValueError, match=option):
        layered().solve(**{option: value})


@pytest.mark.parametrize("double,route", [(False, "exact-boolean-levels"), (True, "exact-boolean")])
def test_public_boolean_result_becomes_a_known_point(monkeypatch, double, route):
    from discopt.solvers._publication import start_points

    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    model = layered(double_first=double)
    result = model.solve(time_limit=60)
    assert result.algorithm_route == route
    assert result.objective == result.bound == 42 + int(double)
    assert result._judged_gap_tolerances == (1e-4, 1e-6)
    assert result.solver_stats["gap_criterion"] == "absolute" and result.gap == 0
    assert result.rust_time + result.python_time == pytest.approx(result.wall_time)
    if double:
        assert result.solver_stats["boolean_exact/reductions"] > 0
    assert result._model is model and model._last_solve_result is result
    assert len(start_points(model=model)) == 1
    # The saved carrier now prices above the proved maximum. Even an
    # infeasible known point must block publication on the unchanged model.
    result.x["z"][...] += 1
    assert levels.try_solve_levels(model, deadline=entry.time.perf_counter() + 60) is None
    assert model._last_solve_result is result


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("double,route", [(False, "exact-boolean-levels"), (True, "exact-boolean")])
def test_boolean_proof_cannot_certify_a_conservative_counterpart(monkeypatch, direct, double, route):
    from discopt import solver
    from discopt.ro import BoxUncertaintySet, RobustCounterpart
    from discopt.solvers._publication import start_points

    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    model = layered(double_first=double)
    z = model._objective.expression
    p = model.parameter("p", value=1.5)
    model.maximize(z - p * p + p)
    RobustCounterpart(model, BoxUncertaintySet(p, delta=0.5)).formulate()

    # For p in [1, 2] the worst case is z - 2. The restriction uses
    # different values of p in the two terms and proves only z - 3.
    with pytest.warns(UserWarning, match="conservative"):
        result = solver.solve_model(model, time_limit=60) if direct else model.solve(time_limit=60)
    assert result.algorithm_route == route
    assert result.status == "feasible" and result.objective == 39 + int(double)
    assert not result.gap_certified and not result.bound_valid
    assert result.bound is None and result.gap is None
    assert result.solver_stats["certificate/ro_conservative_rows"] == 1
    assert "gap_criterion" not in result.solver_stats
    if not direct:
        assert result._model is model and model._last_solve_result is result
        assert len(start_points(model=model)) == 1


def test_public_boolean_proof_respects_objective_resolution(monkeypatch):
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    model = layered(double_first=True)
    model.maximize(model._objective.expression + 2**40)
    result = model.solve(time_limit=60, gap_tolerance=0, abs_gap_tolerance=1e-6)
    assert result.algorithm_route == "exact-boolean"
    assert result.status == "feasible" and not result.gap_certified
    assert result.bound is None and not result.bound_valid
    assert result.solver_stats["certificate/objective_unresolved"] == 1
    assert "gap_criterion" not in result.solver_stats


@pytest.mark.parametrize("direct", [False, True])
def test_strict_reduction_can_exhaust_tables_before_levels(monkeypatch, direct):
    from discopt import solver
    from discopt.solvers import binary_aliases, boolean_exact

    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "1")
    model = layered(double_first=True, scalar_objective=True)
    # With scalar bits and no carrier the alias route can add rows, making
    # this source unrecognizable to levels if it gets first refusal.
    assert binary_aliases.prepare(model) is not None
    monkeypatch.setattr(boolean_exact, "_MAX_CELLS", 0)
    result = solver.solve_model(model, time_limit=60) if direct else model.solve(time_limit=60)
    assert result.algorithm_route == "exact-boolean-levels"
    assert result.gap_certified and result.bound_valid and result.node_count == 0
    assert result.objective == result.bound == 43


@pytest.mark.parametrize("enabled,remaining", [("0", 60), ("1", 55)])
def test_direct_alias_takeover_inherits_remaining_time(monkeypatch, enabled, remaining):
    from discopt import solver
    from discopt.solvers import binary_aliases

    class EnteredAliases(Exception):
        pass

    now = [100.0]

    def refuse(*args, **kwargs):
        now[0] += 5

    def transformed(*args, time_limit, **kwargs):
        assert time_limit == remaining
        raise EnteredAliases

    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", enabled)
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "1")
    monkeypatch.setattr(entry.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(levels, "try_solve_levels", refuse)
    monkeypatch.setattr(binary_aliases, "_call", transformed)
    with pytest.raises(EnteredAliases):
        solver.solve_model(layered(double_first=True, scalar_objective=True), time_limit=60)


@pytest.mark.parametrize("limit,allowance", [(4.0, 0.2), (60.0, 0.5)])
def test_early_generic_time_is_inside_level_allowance(monkeypatch, limit, allowance):
    import discopt._rust as native
    from discopt.solvers import boolean_exact

    now = [100.0]
    calls = []

    def refuse(poly, n, *, budget):
        calls.append(budget.deadline - now[0])
        now[0] = budget.deadline
        raise boolean_exact._Decline("deadline")

    monkeypatch.setattr(entry.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(boolean_exact, "solve_polynomial", refuse)
    monkeypatch.setattr(native, "boolean_levels_solve", lambda *args: calls.append(args[-1]))
    assert levels.try_solve_levels(layered(double_first=True), deadline=100 + limit) is None
    assert calls == pytest.approx([allowance, 0.45 * limit - allowance])


@pytest.mark.parametrize("route", ["public", "direct", "worker"])
def test_level_timing_and_gap_agree_across_entries(monkeypatch, route):
    from discopt import _rust, solver

    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    if route == "worker":
        monkeypatch.setattr(solver, "_DEEP_SOLVE_DEPTH_GATE", 0)
    now = [100.0]
    kernel = _rust.boolean_levels_solve
    recognize = levels._orders

    def orders(*args):
        now[0] += 1
        return recognize(*args)

    def timed_kernel(*args):
        now[0] += 2
        return kernel(*args)

    monkeypatch.setattr(entry.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(levels, "_orders", orders)
    monkeypatch.setattr(_rust, "boolean_levels_solve", timed_kernel)
    model = layered()
    options = dict(time_limit=60, gap_tolerance=0.002, abs_gap_tolerance=0)
    result = model.solve(**options) if route == "public" else solver.solve_model(model, **options)
    assert result.algorithm_route == "exact-boolean-levels"
    assert (result.rust_time, result.python_time, result.wall_time) == (2, 1, 3)
    assert result._judged_gap_tolerances == (0.002, 0.0)
    assert result.solver_stats["gap_criterion"] == "absolute"


def test_polynomial_refusal_belongs_to_one_source_and_owner(monkeypatch):
    from contextvars import copy_context

    from discopt import _rust
    from discopt.modeling.core import _solve_owns_model
    from discopt.solvers import boolean_exact

    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    monkeypatch.setattr(boolean_exact, "_MAX_CELLS", 0)
    monkeypatch.setattr(_rust, "boolean_levels_solve", lambda *a: None)
    model = layered(double_first=True)
    other = layered()
    with _solve_owns_model(model):
        assert entry.attempt(dict(model=model, time_limit=60)) is None
        worker = copy_context()
        assert worker.run(entry.tried_polynomial, model)
        with _solve_owns_model(other):
            assert not entry.tried_polynomial(model)
        assert entry.tried_polynomial(model)
        row = model._constraints[0]
        original = row.sense
        row.sense = "=="
        assert not entry.tried_polynomial(model)
        row.sense = original
        model.maximize(model._objective.expression + 1)
        assert not entry.tried_polynomial(model)
    # A later nested solve of the same object can skip the early gate entirely.
    assert not entry.tried_polynomial(model)
    assert not worker.run(entry.tried_polynomial, model)


def test_zero_action_budget_skips_both_proofs(monkeypatch):
    from discopt import _rust

    def unexpected(*args, **kwargs):
        pytest.fail("started a proof without an action budget")

    monkeypatch.setattr(levels, "try_solve_boolean", unexpected)
    monkeypatch.setattr(_rust, "boolean_levels_solve", unexpected)
    activity = {}
    result = levels.try_solve_levels(
        layered(double_first=True),
        deadline=entry.time.perf_counter() + 60,
        activity=activity,
        max_action_seconds=0,
    )
    assert result is None and "polynomial_seconds" not in activity


@pytest.mark.parametrize("expired", ["recognition", "starts"])
def test_expired_level_allowance_keeps_regular_polynomial_attempt(monkeypatch, expired):
    from discopt import _rust
    from discopt.modeling.core import _solve_owns_model
    from discopt.solvers import _publication

    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    now = [100.0]
    monkeypatch.setattr(entry.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(_rust, "boolean_levels_solve", lambda *a: None)
    model = layered(double_first=True)

    def slow(*args, **kwargs):
        now[0] = 127.0  # The level allowance is gone, the owner still has 33 seconds.
        return []

    if expired == "recognition":
        monkeypatch.setattr(model, "validate", slow)
    else:
        monkeypatch.setattr(_publication, "start_points", slow)
    with _solve_owns_model(model):
        assert entry.attempt(dict(model=model, time_limit=60)) is None
        assert now[0] == 127 and entry.clock_start(model, now[0]) == 100
        assert not entry.tried_polynomial(model)


def test_complete_level_result_precedes_cycle_preparation(monkeypatch):
    from discopt._relax import frustrated_cycles_entry as cycles

    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    monkeypatch.setenv("DISCOPT_FRUSTRATED_CYCLES", "1")
    monkeypatch.setattr(cycles, "enabled", lambda: True)
    monkeypatch.setattr(cycles, "prepare", lambda *a, **k: pytest.fail("cycles before exact DP"))
    result = layered(180).solve(time_limit=60, threads=1)
    assert result.algorithm_route == "exact-boolean-levels"
    assert result.objective == result.bound == 1074



@pytest.mark.parametrize("route", ["direct", "public"])
def test_level_refusal_resumes_cycles_before_inherited_completion(route):
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    # Select startup features before import, isolating the two real Boolean
    # routes while retaining main's enabled cycle-preparation entry.
    fixture = json.loads((Path(__file__).parent / "solve_frame_layout.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update({switch: "0" for switch in fixture["off_switches"]})
    env.update(
        DISCOPT_BOOLEAN_EXACT="1", DISCOPT_BOOLEAN_EXACT_LEVELS="1",
        DISCOPT_FRUSTRATED_CYCLES="1", DISCOPT_RECTANGLE_LAYOUTS="0",
        DISCOPT_DISSECTION_LAYOUTS="0", DISCOPT_FEATURE_MARKERS="0",
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    subprocess.run([sys.executable, "-c", r"""
import sys
import discopt.modeling as dm
import discopt.solver as solver
from discopt._relax import frustrated_cycles_entry as cycles
from discopt.solvers import boolean_levels as levels

events = []
real_levels = levels.try_solve_levels
real_inherited = solver._try_boolean_entry

def record_levels(*args, **kwargs):
    result = real_levels(*args, **kwargs)
    assert result is None, result
    events.append("levels-refused")
    return result

def record_preparation(model, time_limit, *args, **kwargs):
    # Observe placement, leaving the preparation's caller budget unchanged.
    events.append("cycles-prepared")
    return time_limit

def record_inherited(options):
    result = real_inherited(options)
    assert result is not None, events
    events.append("inherited-completed")
    return result

levels.try_solve_levels = record_levels
cycles.prepare = record_preparation
solver._try_boolean_entry = record_inherited
assert cycles.enabled()
model = dm.Model()
x = model.binary("x", shape=(2,))
model.minimize(x[0] * x[1] - x[0] - x[1])
result = (solver.solve_model if sys.argv[1] == "direct" else dm.Model.solve)(
    model, time_limit=60, threads=1)
assert result.status == "optimal", result
assert result.algorithm_route == "exact-boolean", result.algorithm_route
assert result.objective == result.bound == -1
assert events[0] == "levels-refused", events
assert events[-1] == "inherited-completed", events
assert events[1:-1] and set(events[1:-1]) == {"cycles-prepared"}, events
""", route], env=env, check=True, capture_output=True, text=True, timeout=90)


@pytest.mark.parametrize("integer_quadratic", ["1", "0"])
def test_shared_imports_are_not_incremental_marker_time(monkeypatch, integer_quadratic):
    import builtins

    real_import = builtins.__import__

    def timed_import(name, *args, **kwargs):
        assert name != "discopt._relax.integer_quadratic"
        if name == "discopt._solve_features":
            clock[0] += 0.020
        elif name == "discopt.solvers.boolean_levels":
            clock[0] += 0.125
        return real_import(name, *args, **kwargs)

    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", integer_quadratic)
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    clock = [100.0]
    monkeypatch.setattr(entry.time, "perf_counter", lambda: clock[0])

    def refused_witness(*args, activity, **kwargs):
        # A shared import consumed 250 ms, then actual validation took 5 ms.
        activity["shared_import_seconds"] = 0.250
        activity["applicable"] = True
        clock[0] += 0.255

    markers = []
    monkeypatch.setattr(levels, "try_solve_levels", refused_witness)
    monkeypatch.setattr(entry, "feature_marker", lambda name, **k: markers.append(k))
    options = dict(model=layered(), time_limit=60)
    monkeypatch.setattr(builtins, "__import__", timed_import)
    assert entry.attempt(options) is None
    assert clock[0] == pytest.approx(100.400)
    # Only the Boolean import and validation count toward the marker.
    assert markers[0]["seconds"] == pytest.approx(0.130)
    # The absolute solve deadline still pays all real elapsed time once.
    assert entry.clock_start(options["model"], clock[0]) == 100


def test_early_certificate_preserves_public_declaration_validation(monkeypatch):
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    model = layered(180)
    model._variables[1].name = model._variables[0].name
    assert levels.try_solve_levels(model, deadline=entry.time.perf_counter() + 60) is None
    with pytest.raises(ValueError, match="Duplicate variable name"):
        model.solve(time_limit=60, threads=1)


def test_level_action_uses_the_remaining_outer_deadline(monkeypatch):
    import discopt.modeling.core as core

    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    monkeypatch.setattr(entry.time, "perf_counter", lambda: 100.0)
    monkeypatch.setattr(core, "_polar_current_deadline", lambda: 130.0)
    calls = []
    monkeypatch.setattr(levels, "try_solve_levels", lambda *a, **k: calls.append(k["deadline"]))
    options = dict(model=layered(), time_limit=60)
    assert entry.attempt(options) is None and calls == [130.0]
    assert options["time_limit"] == 60
    entry.clock_start(options["model"], 100)
