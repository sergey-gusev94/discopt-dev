"""Fresh-process lifecycle witness; invoked by test_solve_feature_lifecycle."""
import contextlib
import io
import json
import os
import sys

mode, feature, entry, import_order = sys.argv[1:]
flags = json.loads(os.environ.pop("SOLVE_FEATURE_TEST_FLAGS"))
import discopt

# Model.solve has selected its body. Exercise both sides of the lazy solver import.
if import_order == "before":
    import discopt.solver as solver
for flag in flags:
    os.environ[flag] = "0"
if mode != "on":
    os.environ[feature] = "1"
import discopt.solver as solver
os.environ[feature] = "1"
from discopt.modeling import core
from discopt._relax import composite_envelopes as composite
from discopt._relax import frustrated_cycles as frustrated
from discopt._relax import frustrated_cycles_entry as frustrated_entry
from discopt._relax import nuclear_root_bounds as nuclear
from discopt._relax import shared_service
from discopt._relax import _chordal_shor_hooks as chordal
from discopt._relax import fractional_homogenization as fractional
from discopt.solvers import partition_patterns

if feature == "DISCOPT_FRUSTRATED_CYCLES":
    # Reproduce the old tests' cached-switch toggle too. It cannot install a scope.
    frustrated_entry.ENABLED = True

if mode == "selection":
    for fn in (core.Model.solve, solver.solve_model):
        while fn.__code__.co_qualname != "_solve_leaves_model_unchanged.<locals>.wrapper":
            fn = fn.__wrapped__
        expected = (6, 7) if os.environ["SOLVE_FEATURE_TEST_START"] == "off" else (13, 8)
        assert (fn.__code__.co_nlocals, fn.__code__.co_stacksize) == expected
    for factory, flag in ((solver._scoped_composite_envelopes, "DISCOPT_COMPOSITE_ENVELOPES"),
                          (solver._fractional_homogenization, "DISCOPT_FRACTIONAL_HOMOGENIZATION")):
        def original(model):
            return model
        assert (factory(original) is original) == (os.environ["SOLVE_FEATURE_TEST_START"] == "off")
    print("selection passed")
    raise SystemExit

if feature == "DISCOPT_COMPOSITE_ENVELOPES":
    import threading
    from collections import Counter
    from types import SimpleNamespace
    from discopt._relax.uniform_relax import build_uniform_relaxation
    counts = Counter()
    scalar_scopes = []
    def profile(frame, event, value):
        if frame.f_globals.get("__name__") != composite.__name__:
            return
        if event == "call":
            counts[frame.f_code.co_name] += 1
        elif event == "return" and frame.f_code.co_name == "scalar_range" and value is not None:
            scalar_scopes.append(composite._STATE.get() is not None)
    @contextlib.contextmanager
    def trace():
        sys.setprofile(profile)
        threading.setprofile(profile)
        try:
            yield
        finally:
            sys.setprofile(None)
            threading.setprofile(None)
    m = discopt.Model()
    x = m.continuous("x", lb=0, ub=8)
    m.minimize(x * discopt.modeling.exp(-x))
    def solve():
        options = dict(time_limit=10, threads=1, deterministic=True, max_nodes=1)
        return m.solve(**options) if entry == "model" else solver.solve_model(m, **options)
    os.environ[feature] = "0"
    with trace():
        ordinary = solve()
    assert not counts, counts
    counts.clear()
    os.environ[feature] = "1"
    output = io.StringIO()
    with contextlib.redirect_stdout(output), trace():
        result = solve()
        if mode == "off":
            # Visit each guard even if this one-node solve did not reach a
            # refinement stage. No call into composite is allowed here.
            import time
            started = time.perf_counter()
            tree = SimpleNamespace(seed_root_bound=lambda value: None)
            solver._prepare_composite_entry(dict(model=m, _solve_t0=started, time_limit=10))
            solver._keep_composite_literal(dict(model=m))
            solver._seed_composite_root(dict(model=m, lb=[0.], ub=[8.], tree=tree,
                                              t_start=started, time_limit=10))
            solver._refine_composite_root(m, [0.], [8.], tree, started + 10)
            build_uniform_relaxation(m)
    if mode == "off":
        assert not counts, counts
        assert "name=composite " not in output.getvalue(), output.getvalue()
        assert (result.status, result.objective, result.bound, result.node_count) == (
            ordinary.status, ordinary.objective, ordinary.bound, ordinary.node_count)
    else:
        assert counts and scalar_scopes and all(scalar_scopes), (counts, scalar_scopes)
        assert "name=composite applicable=1 acted=1 " in output.getvalue(), output.getvalue()
    assert composite._STATE.get() is None
    print("composite passed")
    raise SystemExit

calls = []
clock = [100.0]
# Constant time isolates feature budget writes from ordinary elapsed-time accounting.
import time
real_counter = time.perf_counter
time.perf_counter = lambda: clock[0]

def observe(module, name, label):
    original = getattr(module, name)
    def wrapped(*args, **kwargs):
        calls.append(label)
        return original(*args, **kwargs)
    setattr(module, name, wrapped)

def bound(*args, **kwargs):
    calls.append("DISCOPT_NUCLEAR_ROOT_BOUNDS")
    clock[0] += 2
    return (0, 1.3)
nuclear.eigenvalue_bound = bound
if hasattr(core, "_lowdim_try_solve"):
    observe(core, "_lowdim_try_solve", "DISCOPT_LOW_DIMENSION_ENGINE")
if hasattr(core, "_station_try_solve"):
    observe(core, "_station_try_solve", "DISCOPT_SHARED_SERVICE_MODELS")
observe(shared_service, "prepare", "DISCOPT_SHARED_SERVICE_PERSPECTIVE")
observe(frustrated, "prepare", "DISCOPT_FRUSTRATED_CYCLES")
observe(chordal, "prepare", "DISCOPT_CHORDAL_SHOR")
observe(fractional, "solve_with_fractional", "DISCOPT_FRACTIONAL_HOMOGENIZATION")

def trim(model, fn, args, kwargs):
    calls.append("DISCOPT_TRIM_LOSS_CELLS")
    raise AssertionError("a startup-off trim step ran")
if hasattr(core, "_trim_loss_step"):
    observe(core, "_trim_loss_step", "DISCOPT_TRIM_LOSS_CELLS")
else:
    core._trim_loss_step = trim

m = discopt.Model()
if feature == "DISCOPT_FRUSTRATED_CYCLES":
    x = [m.binary(f"x{i}") for i in range(3)]
    m.minimize(-sum(x) + x[0]*x[1] + x[1]*x[2] + x[0]*x[2])
else:
    x = m.continuous("carrier", lb=0, ub=10)
    m.minimize(-x)
    m.subject_to(x <= 9)

if feature == "DISCOPT_SHARED_SERVICE_PERSPECTIVE":
    # This preparation only runs with automatic solver selection.
    time.perf_counter = real_counter
    solve = m.solve if entry == "model" else lambda **kw: solver.solve_model(m, **kw)
    marker = "name=shared-service-perspective "
    if mode == "on":
        os.environ[feature] = "0"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            ordinary = solve(time_limit=20, threads=1)
        assert ordinary.objective == -9.0
        assert not calls and marker not in output.getvalue()
        os.environ[feature] = "1"
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = solve(time_limit=20, threads=1)
    assert result.objective == -9.0
    assert (feature in calls) == (mode == "on"), calls
    assert (marker in output.getvalue()) == (mode == "on"), output.getvalue()
    print("shared-service lifecycle passed")
    raise SystemExit

seen = []
nested = [False, False]
def route(model, **kwargs):
    seen.append(kwargs["time_limit"])
    if nested[0]:
        raise RuntimeError("caught nested backend error")
    if not nested[1]:
        nested[:] = [True, True]
        try:
            try:
                solver.solve_model(model, solver="pounce", time_limit=20, threads=1)
            except RuntimeError as exc:
                assert str(exc) == "caught nested backend error"
            else:
                raise AssertionError("nested route did not run")
        finally:
            nested[0] = False
    return core.SolveResult(status="time_limit", bound=-2., bound_valid=True,
                            bound_source="bnb_tree", gap_certified=False)
solver._solve_pounce_route = route

def solve():
    options = dict(solver="pounce", time_limit=20, threads=1)
    return m.solve(**options) if entry == "model" else solver.solve_model(m, **options)

marker = {"DISCOPT_LOW_DIMENSION_ENGINE": "low-dimension-engine",
              "DISCOPT_SHARED_SERVICE_MODELS": "shared-service-models",
              "DISCOPT_NUCLEAR_ROOT_BOUNDS": "nuclear-root-bounds",
              "DISCOPT_FRUSTRATED_CYCLES": "frustrated-cycles",
              "DISCOPT_SHARED_SERVICE_PERSPECTIVE": "shared-service-perspective",
              "DISCOPT_TRIM_LOSS_CELLS": "trim-loss-cells",
              "DISCOPT_CHORDAL_SHOR": "chordal-shor",
              "DISCOPT_FRACTIONAL_HOMOGENIZATION": "fractional-homogenization"}[feature]
core._PREWORK.seconds = 0.
if mode == "on":
    # An installed lifecycle must still respect its live off switch, before
    # enabling it again. Isolate budget writes with the same constant clock.
    os.environ[feature] = "0"
    disabled_output = io.StringIO()
    with contextlib.redirect_stdout(disabled_output):
        ordinary = solve()
    assert ordinary.bound == -2. and calls == [], calls
    assert seen == [20., 20.], seen
    assert core.last_solve_prework_seconds() == 0.
    assert f"name={marker} " not in disabled_output.getvalue(), disabled_output.getvalue()
    seen.clear()
    nested[:] = [False, False]
    os.environ[feature] = "1"
    if feature == "DISCOPT_FRUSTRATED_CYCLES":
        time.perf_counter = real_counter
output = io.StringIO()
with contextlib.redirect_stdout(output):
    result = solve()
if mode == "off":
    assert calls == [], calls
    assert seen == [20., 20.], seen
    assert core.last_solve_prework_seconds() == 0.
    assert result.status == "time_limit" and result.bound == -2.
    assert f"name={marker} " not in output.getvalue(), output.getvalue()
else:
    assert feature in calls, calls
    if feature == "DISCOPT_NUCLEAR_ROOT_BOUNDS":
        assert seen[0] == 18., seen
        assert result.bound_valid and result.bound >= -1.3
        assert core.last_solve_prework_seconds() >= 2.
    if feature == "DISCOPT_FRUSTRATED_CYCLES":
        assert result.bound == m._frustrated_cycles.raw_floor
        assert m._frustrated_cycles.finalized
        assert "name=frustrated-cycles applicable=1 acted=1 " in output.getvalue()
assert solver._NUCLEAR_BOUND.get() is None
assert partition_patterns._ACTIVE_REQUEST.get() is None
assert chordal._STATES.get() == {}
assert composite._STATE.get() is None
assert not hasattr(m, "_frustrated_cycles_session")
assert not hasattr(m, "_frustrated_cycles_entries")
if mode == "off":
    # Another solve must see the same unmodified ordinary path, after the error.
    assert solve().bound == -2.
    assert partition_patterns._ACTIVE_REQUEST.get() is None
print("lifecycle passed")
