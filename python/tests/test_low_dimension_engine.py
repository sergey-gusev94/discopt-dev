"""Contracts of the shared proof route, including refusal and frame layout."""

import inspect
import os
import subprocess
import sys
import time

import discopt.modeling as dm
import discopt.modeling.core as core
import pytest
from discopt.solvers import lowdim


def test_enabled_build_has_packed_native_engine():
    if os.environ.get("DISCOPT_LOW_DIMENSION_ENGINE", "1") == "1":
        assert lowdim.AVAILABLE, "enabled checks require the built proof library"
        assert core._LOWDIM_AVAILABLE
        assert lowdim._lib.ld_minimize_packed is not None


def test_owner_frame_matches_main_after_a_refusal(monkeypatch):
    from discopt import _solve_features
    from discopt.solvers import _publication

    monkeypatch.setattr(core, "_lowdim_try_solve", lowdim.try_solve, raising=False)
    monkeypatch.setattr(core, "_LOWDIM_AVAILABLE", True)
    monkeypatch.setattr(_solve_features, "OWNERSHIP_INSTALLED", True)
    wrapped = core._solve_leaves_model_unchanged(lambda *a, **k: None)
    while wrapped.__code__.co_qualname != "_solve_leaves_model_unchanged.<locals>.wrapper":
        wrapped = wrapped.__wrapped__
    code = wrapped.__code__
    assert (code.co_nlocals, code.co_cellvars, code.co_freevars, code.co_stacksize) == (
        13, (), ("fn",), 8
    )

    monkeypatch.setattr(core, "_LOCATION_ALLOCATION_AVAILABLE", False)
    monkeypatch.setattr(core, "_EXCLUSIVE_REGION_POINTS_AVAILABLE", False)
    monkeypatch.setattr(core, "_TOURS_AVAILABLE", False)
    monkeypatch.setattr(core, "_ONEHOT_TRANSPORT_ENABLED", False)
    monkeypatch.setattr(_solve_features, "enabled", lambda switch: switch == _solve_features.LOWDIM)
    monkeypatch.setattr(core, "_attach_block_duals", lambda *a: None)
    monkeypatch.setattr(core, "_check_feature_bounds", lambda *a: None)
    monkeypatch.setattr(core._dissection_layouts_entry, "AVAILABLE", False)
    fn = core._solve_leaves_model_unchanged(lambda model: [f.function for f in inspect.stack()])
    while fn.__code__.co_qualname != "_solve_leaves_model_unchanged.<locals>.wrapper":
        fn = fn.__wrapped__
    model = dm.Model()
    x = model.continuous("x", lb=-1, ub=1)
    model.minimize(x * x)
    try:
        chain = fn(model)
    finally:
        # The patched owner check would have closed this direct call's record.
        _publication.close_feature_bounds(model)
    assert "try_solve" not in chain and "_capture" not in chain
    assert chain[:2] == ["<lambda>", "wrapper"]


def test_refusal_leaves_budgets_and_model_untouched():
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x * x)
    model.subject_to(x >= 0.2)
    original = (tuple(model._variables), tuple(model._constraints), model._objective)
    for kw in ({}, {"time_limit": 123.0, "gap_tolerance": 1e-4}):
        before = dict(kw)
        t = time.monotonic()
        assert lowdim.try_solve(model, (), kw) is None
        assert time.monotonic() - t < 0.05
        assert kw == before
        assert (tuple(model._variables), tuple(model._constraints), model._objective) == original


def test_import_time_availability_snapshot(monkeypatch):
    before = lowdim.AVAILABLE
    monkeypatch.setenv("DISCOPT_LOW_DIMENSION_ENGINE", "0" if before else "1")
    assert lowdim.AVAILABLE == before
    # Availability cannot be enabled by changing the environment after import.
    command = (
        "import os; os.environ['DISCOPT_LOW_DIMENSION_ENGINE']='0'; "
        "from discopt.solvers import lowdim; "
        "os.environ['DISCOPT_LOW_DIMENSION_ENGINE']='1'; assert not lowdim.AVAILABLE"
    )
    subprocess.run([sys.executable, "-c", command], check=True)


@pytest.mark.skipif(not lowdim.AVAILABLE, reason="requires enabled native proof library")
def test_radial_route_native_check_and_both_senses():
    for maximize in (False, True):
        model = dm.Model()
        x = model.continuous("x", lb=-1, ub=1)
        r = dm.sqrt(x * x)
        kernel = (1 + 2 * r + 1.25 * x * x) * dm.exp(-2 * r)
        # Negative kernel is minimized at zero, with a narrow certified gap.
        (model.maximize if maximize else model.minimize)(kernel if maximize else -kernel)
        result = lowdim.try_solve(model, (), {"time_limit": 60.0, "gap_tolerance": 1e-6})
        assert result is not None
        assert result.status == "optimal" and result.gap_certified and result.bound_valid
        assert result.objective == pytest.approx(1 if maximize else -1, abs=1e-6)
        assert result.algorithm_route == "certified_low_dimension"


@pytest.mark.skipif(not lowdim.AVAILABLE, reason="requires enabled native proof library")
def test_native_objective_crossing_refuses(monkeypatch):
    from discopt.validation import feasibility

    model = dm.Model()
    x = model.continuous("x", lb=-1, ub=1)
    r = dm.sqrt(x * x)
    model.minimize(-(1 + 2 * r + 1.25 * x * x) * dm.exp(-2 * r))
    monkeypatch.setattr(
        feasibility, "verify_point", lambda *a, **k: feasibility.VerifyResult(True, -100.0)
    )
    assert lowdim.try_solve(model, (), {"time_limit": 60.0}) is None


def test_off_import_does_not_load_proof_library():
    command = (
        "import os,sys; os.environ['DISCOPT_LOW_DIMENSION_ENGINE']='0'; "
        "import discopt.modeling.core; assert 'discopt.solvers.lowdim' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", command], check=True)


def test_special_options_and_unlowered_relations_are_not_bypassed():
    model = dm.Model()
    x = model.continuous("x", lb=-1, ub=1)
    r = dm.sqrt(x * x)
    model.minimize(-(1 + 2 * r + 1.25 * x * x) * dm.exp(-2 * r))
    for kwargs in (
        {"unknown_option": True},
        {"max_nodes": 0},
        {"validate": True},
        {"deterministic": True},
    ):
        before = dict(kwargs)
        assert lowdim.try_solve(model, (), kwargs) is None
        assert kwargs == before


@pytest.mark.skipif(not lowdim.AVAILABLE, reason="requires enabled native proof library")
def test_refusal_marker_preserves_stdout(capsys):
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x * x)
    assert lowdim.try_solve(model, (), {}) is None
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[feature] name=low-dimension-engine" in captured.err


def test_capture_work_cap_before_conversion(monkeypatch):
    import discopt._rust as native
    from discopt.modeling.core import SumOverExpression

    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(dm.exp(SumOverExpression([x] * 200001)) * dm.sqrt(x * x))
    monkeypatch.setattr(native, "model_to_repr", lambda *a: pytest.fail("unbudgeted conversion"))
    with pytest.raises(lowdim.Decline):
        lowdim._capture(model, time.monotonic() + 1)


def test_missing_column_incidence_refuses_before_conversion(monkeypatch):
    import discopt._rust as native

    model, foreign = dm.Model(), dm.Model()
    model.continuous("x", lb=0, ub=1)
    other = foreign.continuous("x", lb=0, ub=1)
    model.minimize(dm.exp(other) * dm.sqrt(other * other))
    monkeypatch.setattr(native, "model_to_repr", lambda *a: pytest.fail("foreign column converted"))
    with pytest.raises(lowdim.Decline):
        lowdim._capture(model, time.monotonic() + 1)


def test_environment_deterministic_mode_refuses_without_charging(monkeypatch):
    model = dm.Model()
    x = model.continuous("x", lb=-1, ub=1)
    model.minimize(dm.exp(x) * dm.sqrt(x * x))
    monkeypatch.setenv("DISCOPT_DETERMINISTIC", "1")
    options = {"time_limit": 123.0}
    assert lowdim.try_solve(model, (), options) is None
    assert options == {"time_limit": 123.0}


def test_large_scalar_graph_refuses_before_native_conversion(monkeypatch):
    import discopt._rust as native
    from discopt.modeling.core import SumOverExpression

    model = dm.Model()
    x = model.continuous("x", lb=-1, ub=1)
    model.minimize(
        dm.exp(x) * dm.sqrt(x * x)
        + SumOverExpression([x + float(i) for i in range(15000)])
    )
    monkeypatch.setattr(native, "model_to_repr", lambda *a: pytest.fail("oversized conversion"))
    with pytest.raises(lowdim.Decline):
        lowdim._capture(model, time.monotonic() + 1)


def test_capture_reserves_vector_expansion_before_conversion(monkeypatch):
    import discopt._rust as native
    from discopt.modeling.core import SumExpression, SumOverExpression

    model = dm.Model()
    x = model.continuous("x", shape=(3,), lb=-1, ub=1)
    model.minimize(
        dm.exp(x[0]) * dm.sqrt(x[0] * x[0])
        + SumOverExpression([SumExpression(x + float(i)) for i in range(3000)])
    )
    monkeypatch.setattr(native, "model_to_repr", lambda *a: pytest.fail("unreserved expansion"))
    with pytest.raises(lowdim.Decline):
        lowdim._capture(model, time.monotonic() + 1)


def test_unused_parameters_refuse_before_conversion(monkeypatch):
    import numpy as np
    import discopt._rust as native

    model = dm.Model()
    x = model.continuous("x", lb=-1, ub=1)
    model.parameter("unused", np.zeros(1000000))
    r = dm.sqrt(x * x)
    model.minimize(-(1 + 2 * r + 1.25 * x * x) * dm.exp(-2 * r))
    monkeypatch.setattr(native, "model_to_repr", lambda *a: pytest.fail("parameter conversion"))
    options = {"time_limit": 60.0}
    with pytest.raises(lowdim.Decline):
        lowdim._capture(model, time.monotonic() + 1)
    assert lowdim.try_solve(model, (), options) is None
    assert options == {"time_limit": 60.0}


def _radial_model():
    model = dm.Model()
    x = model.continuous("x", lb=-1, ub=1)
    r = dm.sqrt(x * x)
    model.minimize(-(1 + 2 * r + 1.25 * x * x) * dm.exp(-2 * r))
    return model


@pytest.mark.skipif(not lowdim.AVAILABLE, reason="requires enabled native proof library")
def test_verify_point_rejection_blocks_result(monkeypatch):
    from types import SimpleNamespace
    from discopt.validation import feasibility

    monkeypatch.setattr(
        feasibility, "verify_point", lambda *a, **k: SimpleNamespace(ok=False, objective=-1.0)
    )
    assert lowdim.try_solve(_radial_model(), (), {"time_limit": 60.0}) is None


@pytest.mark.skipif(not lowdim.AVAILABLE, reason="requires enabled native proof library")
@pytest.mark.parametrize("fault", ["outside", "partial", "gap"])
def test_native_output_must_be_complete_and_in_original_box(monkeypatch, fault):
    import ctypes as C
    from types import SimpleNamespace
    from discopt.validation import feasibility

    native = lowdim._lib.ld_minimize_packed

    def altered(packed, inp, outptr):
        native(packed, inp, outptr)
        out = C.cast(outptr, C.POINTER(lowdim.Output)).contents
        assert out.status == 2
        if fault == "outside":
            out.point[0] = 1.000001  # native-tolerated, outside the stored box
        elif fault == "partial":
            out.status = 1
        else:
            out.lower = -2.0

    monkeypatch.setattr(lowdim._lib, "ld_minimize_packed", altered)
    monkeypatch.setattr(
        feasibility, "verify_point", lambda *a, **k: SimpleNamespace(ok=True, objective=-1.0)
    )
    assert lowdim.try_solve(_radial_model(), (), {"time_limit": 60.0}) is None


@pytest.mark.skipif(not lowdim.AVAILABLE, reason="requires enabled native proof library")
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_exact_box_boundary_and_known_tolerance_feasible_point(side):
    from discopt.validation.feasibility import verify_point

    model = dm.Model()
    x = model.continuous("x", lb=1, ub=2)
    # Keep the structural radial gate, with the minimum on the tested side.
    upper = side == "upper"
    model.minimize((-x if upper else x) + 0.0 * dm.exp(dm.sqrt(x * x)))
    result = lowdim.try_solve(
        model, (), {"time_limit": 60.0, "abs_gap_tolerance": 3.0, "gap_tolerance": 0.0}
    )
    assert result is not None
    assert result.bound <= result.objective
    assert result.objective - result.bound <= 1e-9
    accepted = 2 + 0.5 * (1e-6 + 2e-4) if upper else 1 - 0.5 * (1e-6 + 1e-4)
    verdict = verify_point(model, [accepted], with_objective=True)
    assert verdict.ok and verdict.objective < (-2 if upper else 1)
    # An earlier accepted point outside the exact box vetoes the exception.
    assert lowdim.try_solve(model, (), {
        "time_limit": 60.0, "initial_point": [accepted], "abs_gap_tolerance": 3.0
    }) is None


def test_nested_solve_declines_before_capture(monkeypatch):
    monkeypatch.setattr(lowdim, "AVAILABLE", True)
    monkeypatch.setattr(lowdim, "_capture", lambda *a: pytest.fail("nested capture"))
    token = core._SOLVE_DEPTH.set(2)
    try:
        assert lowdim.try_solve(_radial_model(), (), {"time_limit": 60.0}) is None
    finally:
        core._SOLVE_DEPTH.reset(token)


# Fault-injected engine outputs isolate publication from the box proof. The
# original model's native evaluator still prices witnesses and known points.
def _proposed_result(monkeypatch, coordinate, lower, upper=None):
    import ctypes as C

    def proposed(packed, inp, output):
        request = C.cast(inp, C.POINTER(lowdim.Input)).contents
        assert request.relative_gap == 0.0
        assert request.absolute_gap <= 5e-10
        result = C.cast(output, C.POINTER(lowdim.Output)).contents
        result.status = 2
        result.lower = lower
        result.upper = lower if upper is None else upper
        result.point[0] = coordinate

    monkeypatch.setattr(lowdim._lib, "ld_minimize_packed", proposed)


@pytest.mark.skipif(not lowdim.AVAILABLE, reason="requires enabled native proof library")
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("source", ["none", "same_initial", "same_warm", "initial", "warm", "last"])
def test_known_point_between_bound_minus_feastol_and_epsilon_refuses(monkeypatch, maximize, source):
    import numpy as np
    from discopt._evaluator_cache import solution_state_fingerprint
    from discopt.validation.feasibility import verify_point

    reference = _radial_model()
    if maximize:
        reference.maximize(-reference._objective.expression)
    native = verify_point(reference, [1e-4], with_objective=True).objective
    best = verify_point(reference, [0.0], with_objective=True).objective
    model = _radial_model()
    if maximize:
        model.maximize(-model._objective.expression)
    assert 1e-9 < abs(native - best) < 1e-6
    _proposed_result(monkeypatch, 1e-4, -native if maximize else native)
    options = {"time_limit": 60.0}
    previous = None
    if source == "same_initial":
        options["initial_point"] = [1e-4]
    elif source == "same_warm":
        options["warm_start"] = {"x": [1e-4]}
    elif source == "initial":
        options["initial_point"] = [0.0]
    elif source == "warm":
        options["warm_start"] = {"x": [0.0]}
    elif source == "last":
        previous = core.SolveResult(status="optimal", objective=best, x={"x": np.asarray(0.0)})
        previous._problem_fingerprint = solution_state_fingerprint(model)
        model._last_solve_result = previous
    before = set(vars(model))
    result = lowdim.try_solve(model, (), options)
    if source in {"none", "same_initial", "same_warm"}:
        assert result is not None
        assert result.objective == result.bound == native
    else:
        assert result is None
        assert set(vars(model)) == before
    if previous is not None:
        assert model._last_solve_result is previous


@pytest.mark.skipif(not lowdim.AVAILABLE, reason="requires enabled native proof library")
@pytest.mark.parametrize("maximize", [False, True])
def test_large_offset_native_objective_must_meet_absolute_closing_cap(monkeypatch, maximize):
    import math
    from discopt.validation.feasibility import verify_point

    model = _radial_model()
    expression = 1e8 + model._objective.expression
    (model.maximize if maximize else model.minimize)(-expression if maximize else expression)
    native = verify_point(model, [0.0], with_objective=True).objective
    internal = -native if maximize else native
    _proposed_result(monkeypatch, 0.0, math.nextafter(internal, -math.inf))
    assert lowdim.try_solve(model, (), {"time_limit": 60.0}) is None


@pytest.mark.skipif(not lowdim.AVAILABLE, reason="requires enabled native proof library")
def test_shared_publication_gate_is_required(monkeypatch):
    from discopt.solvers import _publication

    monkeypatch.setattr(_publication, "exact_optimum", lambda *a, **k: None)
    assert lowdim.try_solve(_radial_model(), (), {"time_limit": 60.0}) is None


def test_recentred_twin_refuses_before_capture(monkeypatch):
    from discopt.solvers import _publication

    monkeypatch.setattr(lowdim, "AVAILABLE", True)
    monkeypatch.setattr(lowdim, "_capture", lambda *a: pytest.fail("recentred capture"))
    with _publication.recentred_inner():
        options = {"time_limit": 123.0}
        assert lowdim.try_solve(_radial_model(), (), options) is None
        assert options == {"time_limit": 123.0}


@pytest.mark.skipif(not lowdim.AVAILABLE, reason="requires enabled native proof library")
def test_result_registers_bound_for_final_incumbent_guard(monkeypatch):
    from discopt.solvers import _publication

    import numpy as np
    from discopt.validation.feasibility import verify_point

    model = _radial_model()
    value = verify_point(model, [1e-4], with_objective=True).objective
    _proposed_result(monkeypatch, 1e-4, value)
    _publication.open_feature_bounds(model)
    try:
        result = lowdim.try_solve(model, (), {"time_limit": 60.0})
        assert result is not None
        # A later hook adopts a better point; the final guard prices it natively.
        result.x = {"x": np.asarray(0.0)}
        crossed = _publication.check_feature_bounds(model, result)
        assert crossed == ["low-dimension-engine"]
        assert not result.bound_valid and not result.gap_certified
        assert result.status == "feasible"
    finally:
        _publication.close_feature_bounds(model)


@pytest.mark.parametrize("options", [
    {"abs_gap_tolerance": 0.0}, {"warm_start": object()},
])
def test_unpublishable_requests_decline_before_capture(monkeypatch, options):
    monkeypatch.setattr(lowdim, "AVAILABLE", True)
    monkeypatch.setattr(lowdim, "_capture", lambda *a: pytest.fail("unpublishable capture"))
    assert lowdim.try_solve(_radial_model(), (), options) is None
