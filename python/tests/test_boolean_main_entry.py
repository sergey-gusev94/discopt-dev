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


def test_shared_validation_import_is_not_incremental_marker_time(monkeypatch):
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
    assert entry.attempt(options) is None
    assert markers[0]["seconds"] == pytest.approx(0.005)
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
