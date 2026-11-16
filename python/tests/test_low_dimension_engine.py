"""Contracts of the shared proof route, including refusal and frame layout."""

import inspect
import os
import subprocess
import sys
import time
from contextlib import contextmanager

import discopt.modeling as dm
import discopt.modeling.core as core
import pytest
from discopt.solvers import lowdim


def test_enabled_build_has_packed_native_engine():
    if os.environ.get("DISCOPT_LOW_DIMENSION_ENGINE") == "1":
        assert lowdim.AVAILABLE, "enabled checks require the built proof library"
        assert core._LOWDIM_AVAILABLE
        assert lowdim._lib.ld_minimize_packed is not None


def test_owner_frame_is_pinned_to_baseline(monkeypatch):
    monkeypatch.setattr(core, "_lowdim_try_solve", lowdim.try_solve, raising=False)
    code = core._solve_leaves_model_unchanged(lambda *a, **k: None).__code__
    assert code.co_varnames == (
        "model",
        "args",
        "kwargs",
        "owner",
        "result",
        "solution_state_fingerprint",
    )
    assert code.co_cellvars == ()
    assert code.co_freevars == ("fn",)
    assert code.co_stacksize == 7

    # Body and worker are unchanged; no helper remains on the ordinary stack.
    @contextmanager
    def owner(model):
        yield False

    original = core._solve_owns_model
    original_enabled = core._LOWDIM_AVAILABLE
    try:
        core._solve_owns_model = owner
        core._LOWDIM_AVAILABLE = True
        fn = core._solve_leaves_model_unchanged(lambda model: [f.function for f in inspect.stack()])
        model = dm.Model()
        x = model.continuous("x", lb=-1, ub=1)
        model.minimize(x * x)  # structural refusal
        chain = fn(model)
        assert "try_solve" not in chain and "_capture" not in chain
        assert chain[:2] == ["<lambda>", "wrapper"]
    finally:
        core._solve_owns_model = original
        core._LOWDIM_AVAILABLE = original_enabled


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
def test_widened_box_covers_native_accepted_boundary(side):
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
    accepted = 2 + 0.5 * (1e-6 + 2e-4) if upper else 1 - 0.5 * (1e-6 + 1e-4)
    verdict = verify_point(model, [accepted], with_objective=True)
    assert verdict.ok and verdict.objective < (-2 if upper else 1)
    assert result.bound <= verdict.objective
    returned = verify_point(model, [float(result.x["x"])], with_objective=True)
    assert result.objective == returned.objective
    assert result.node_count == 0
    assert result.solver_stats["lowdim/cells"] >= 1


def test_nested_solve_declines_before_capture(monkeypatch):
    monkeypatch.setattr(lowdim, "AVAILABLE", True)
    monkeypatch.setattr(lowdim, "_capture", lambda *a: pytest.fail("nested capture"))
    token = core._SOLVE_DEPTH.set(2)
    try:
        assert lowdim.try_solve(_radial_model(), (), {"time_limit": 60.0}) is None
    finally:
        core._SOLVE_DEPTH.reset(token)
