"""The strict final check of feature bounds against the final incumbent of a solve."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling.core import SolveResult
from discopt.solvers import _publication


def _model(sense="min", lb=0.0):
    m = dm.Model()
    x = m.continuous("x", lb=lb, ub=lb + 1)
    (m.minimize if sense == "min" else m.maximize)(x)
    return m


@pytest.fixture
def record():
    _publication.open_feature_bounds(None)
    yield
    _publication.close_feature_bounds()


@pytest.mark.parametrize("sense", ["min", "max"])
def test_a_crossing_feature_bound_withdraws_what_rests_on_it(record, sense):
    sign = 1 if sense == "min" else -1
    m = _model(sense)
    past = sign * np.nextafter(1.0, 2.0)
    _publication.record_feature_bound("bad", past, m)
    _publication.record_feature_bound("ok", sign * 0.5, m)
    result = SolveResult(status="optimal", objective=sign * 1.0, bound=past, x=None)
    result.root_bound = past
    assert _publication.check_feature_bounds(m, result) == ["bad"]
    assert result.bound is None and not result.bound_valid and result.bound_source is None
    assert result.root_bound is None and result.status == "feasible"
    assert result.solver_stats["certificate/feature_bound_crossing"] == "bad"
    # An independent bound that the incumbent does not refute stays; the
    # crossing is reported.
    kept = SolveResult(status="optimal", objective=sign * 1.0, bound=sign * 1.0, x=None)
    assert _publication.check_feature_bounds(m, kept) == ["bad"]
    assert kept.bound == sign * 1.0 and kept.status == "optimal"


def test_records_of_another_problem_are_not_compared(record):
    m, other = _model(), _model(lb=5.0)
    _publication.record_feature_bound("elsewhere", 5.0, other)
    result = SolveResult(status="optimal", objective=0.0, bound=0.0, x=None)
    assert _publication.check_feature_bounds(m, result) == []
    assert result.bound == 0.0


def test_the_checked_price_replaces_a_stale_reported_objective(record):
    m = _model(lb=1.0)
    stale = float(np.nextafter(1.0, 2.0))
    _publication.record_feature_bound("floor", stale, m)
    # The reported objective equals the floor; the native price at x = 1 is 1.
    result = SolveResult(status="optimal", objective=stale, bound=stale, x={"x": np.array(1.0)})
    assert _publication.check_feature_bounds(m, result) == ["floor"]
    assert result.bound is None


def test_a_record_outside_a_solve_is_dropped():
    _publication.close_feature_bounds()
    _publication.record_feature_bound("outside", 1.0, _model())
    assert _publication._feature_bounds().get() is None


def test_the_outermost_solve_checks_a_bound_installed_inside(monkeypatch):
    import discopt.solver as solver

    m = _model()
    original = solver.solve_model

    def solve_model(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        # A feature installs a floor above what a later step finds.
        _publication.record_feature_bound("stub-feature", 0.5, m)
        result._set_bound(0.5, valid=True, source="root_relaxation")
        return result

    monkeypatch.setattr(solver, "solve_model", solve_model)
    result = m.solve(time_limit=10, threads=1)
    assert result.objective == pytest.approx(0.0, abs=1e-9)
    assert result.solver_stats["certificate/feature_bound_crossing"] == "stub-feature"
    assert result.bound is None and result.status == "feasible"
    assert _publication._feature_bounds().get() is None
    monkeypatch.setattr(solver, "solve_model", original)
    plain = m.solve(time_limit=10, threads=1)
    assert "certificate/feature_bound_crossing" not in (plain.solver_stats or {})
    assert plain.status == "optimal"


def test_a_bound_a_finish_hook_installs_after_the_body_is_checked(monkeypatch):
    from discopt import _dissection_layouts_entry as entry

    m = _model()
    finish = entry.finish

    def late(model, result):
        result = finish(model, result)
        # The hook a dissection-layouts floor uses, after Model.solve's body.
        result._set_bound(0.5, valid=True, source="root_relaxation")
        _publication.record_feature_bound("late-hook", 0.5, model)
        return result

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setattr(entry, "finish", late)
    result = m.solve(time_limit=10, threads=1)
    assert result.solver_stats["certificate/feature_bound_crossing"] == "late-hook"
    assert result.bound is None and result.status == "feasible"


def test_a_failed_solve_closes_the_record():
    m = _model()
    with pytest.raises(ValueError):
        m.solve(time_limit=float("nan"))
    assert _publication._feature_bounds().get() is None


def test_a_published_bound_carried_from_another_representation_is_checked(record):
    m, other = _model(), _model(lb=5.0)
    # Recorded for a transformed model, published on this one unchanged.
    crossing = float(np.nextafter(0.0, 1.0))
    _publication.record_feature_bound("transferred", crossing, other)
    result = SolveResult(status="optimal", objective=0.0, bound=crossing, x={"x": np.array(0.0)})
    assert _publication.check_feature_bounds(m, result) == ["transferred"]
    assert result.bound is None


def test_a_weaker_published_bound_that_still_crosses_is_withdrawn(record):
    m = _model(lb=1.0)
    one_up, two_up = np.nextafter(1.0, 2.0), np.nextafter(np.nextafter(1.0, 2.0), 2.0)
    _publication.record_feature_bound("floor", float(two_up), m)
    result = SolveResult(
        status="optimal", objective=1.0, bound=float(one_up), x={"x": np.array(1.0)}
    )
    result.root_bound = float(one_up)
    assert _publication.check_feature_bounds(m, result) == ["floor"]
    assert result.bound is None and result.root_bound is None


def test_models_with_builder_rows_are_compared_only_with_themselves(record):
    m, other = _model(), _model()
    other._builder_linear_blocks.append(object())
    assert _publication.problem_digest(m) == _publication.problem_digest(m.clone())
    assert _publication.problem_digest(other) != _publication.problem_digest(m)


def test_an_unchecked_raw_price_does_not_refute_a_bound(record):
    m = dm.Model()
    z = m.binary("z")
    m.subject_to(1e8 * z <= 0)
    m.minimize(-z)
    _publication.record_feature_bound("floor", -2e-12, m)
    # Snapped, z = 0 verifies at price 0; the raw point misses its row by 500.
    result = SolveResult(status="optimal", objective=0.0, bound=-2e-12, x={"z": np.array(5e-6)})
    assert _publication.check_feature_bounds(m, result) == []
    assert result.bound == -2e-12


def test_a_closed_record_ignores_a_copied_context():
    import contextvars

    _publication.open_feature_bounds(None)
    copied = contextvars.copy_context()
    _publication.close_feature_bounds()
    copied.run(_publication.record_feature_bound, "late", 1.0, _model())
    assert copied.run(lambda: _publication._feature_bounds().get().items) == []


def test_a_nested_solve_of_another_model_keeps_the_callers_record(monkeypatch):
    import discopt.solver as solver

    m = _model()
    original = solver.solve_model

    def solve_model(model, *args, **kwargs):
        if model is m:
            _publication.record_feature_bound("stub-feature", 0.5, m)
            original(m.clone(), time_limit=5)  # a sub-solve of a copy
            result = original(model, *args, **kwargs)
            result._set_bound(0.5, valid=True, source="root_relaxation")
            return result
        return original(model, *args, **kwargs)

    monkeypatch.setattr(solver, "solve_model", solve_model)
    result = m.solve(time_limit=10, threads=1)
    assert result.solver_stats["certificate/feature_bound_crossing"] == "stub-feature"
    assert result.bound is None


def test_a_direct_solve_model_call_is_guarded_and_closes_its_record(monkeypatch):
    from discopt import _dissection_layouts_entry as entry
    from discopt.solver import solve_model

    m = _model()
    finish = entry.finish

    def late(model, result):
        result = finish(model, result)
        result._set_bound(0.5, valid=True, source="root_relaxation")
        _publication.record_feature_bound("late-hook", 0.5, model)
        return result

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setattr(entry, "finish", late)
    result = solve_model(m, time_limit=10)
    assert result.solver_stats["certificate/feature_bound_crossing"] == "late-hook"
    assert result.bound is None
    assert _publication._feature_bounds().get() is None


def test_a_solve_nested_in_a_direct_call_leaves_its_record_open(monkeypatch):
    from discopt import _dissection_layouts_entry as entry
    from discopt.solver import solve_model

    m, other = _model(), _model(lb=5.0)
    finish = entry.finish

    def late(model, result):
        result = finish(model, result)
        if model is m:
            other.solve(time_limit=5)  # an inner public solve of another model
            result._set_bound(0.5, valid=True, source="root_relaxation")
            _publication.record_feature_bound("late-hook", 0.5, model)
        return result

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setattr(entry, "finish", late)
    result = solve_model(m, time_limit=10)
    assert result.solver_stats["certificate/feature_bound_crossing"] == "late-hook"
    assert _publication._feature_bounds().get() is None


def test_the_reported_price_can_cross_even_when_the_verifier_price_does_not(record):
    m = dm.Model()
    z = m.binary("z")
    m.subject_to(1e8 * z <= 0)
    m.minimize(-z)
    _publication.record_feature_bound("floor", -2e-12, m)
    # The reported -5e-6 is the raw price; the verifier prices the point at 0.
    result = SolveResult(status="optimal", objective=-5e-6, bound=-2e-12, x={"z": np.array(5e-6)})
    assert _publication.check_feature_bounds(m, result) == ["floor"]
    assert result.bound is None


def test_a_closed_record_is_not_checked(record):
    m = _model()
    _publication.record_feature_bound("floor", 0.5, m)
    _publication._feature_bounds().get().open = False
    result = SolveResult(status="optimal", objective=0.0, bound=0.5, x=None)
    assert _publication.check_feature_bounds(m, result) == []


def test_the_digest_tells_summation_axes_apart():
    def build(axis):
        m = dm.Model()
        x = m.continuous("x", shape=(2, 2), lb=0, ub=1)
        m.subject_to(x.sum(axis=axis) >= np.array([1.0, 0.0]))
        m.minimize(x[0, 1])
        return m

    assert _publication.problem_digest(build(0)) != _publication.problem_digest(build(1))


@pytest.mark.parametrize("sense", ["min", "max"])
def test_crossed_seed_withdraws_a_bound_even_after_the_incumbent_is_repriced(record, sense):
    from discopt._rust import PyTreeManager

    m = _model(sense)
    if sense == "max":
        m.maximize(-m._variables[0])
    tree = PyTreeManager(1, [0.0], [1.0], [], [], "best_first")

    route = _publication.open_solve_route()
    try:
        tree.initialize()
        assert tree.inject_incumbent(np.array([0.2]), 0.2)
        assert _publication.seed_feature_bound(
            "bad-start", m, tree, 0.1, starts=[np.array([0.0])]
        ) is None
        assert _publication.seed_feature_bound("bad-tree-price", m, tree, 0.3) is None
        seed = _publication.seed_feature_bound("test-seed", m, tree, 0.1)
        assert seed is not None and not seed.crossed
        assert tree.inject_incumbent(np.array([0.1]), np.nextafter(0.1, 0.0))
    finally:
        _publication.close_solve_route(route)
    assert seed.crossed
    sign = 1 if sense == "min" else -1
    result = SolveResult(
        status="optimal", objective=sign * 0.2, bound=sign * 0.05,
        x={"x": np.array(0.2)},
    )
    result.root_bound = sign * 0.04
    assert _publication.check_feature_bounds(m, result) == ["test-seed"]
    assert result.bound is None and result.root_bound is None
    assert result.status == "feasible" and not result.gap_certified

    # The same evidence is kept when the final route reports neither price.
    result = SolveResult(status="node_limit", objective=None, bound=sign * 0.05)
    result.root_bound = sign * 0.04
    assert _publication.check_feature_bounds(m, result) == ["test-seed"]
    assert result.bound is None and result.root_bound is None


def test_sse_rounding_is_checked_independently_of_x87():
    import ctypes

    from discopt.solvers._float_environment import standard_float_environment

    if not standard_float_environment():
        pytest.skip("requires the default glibc x86-64 environment")
    libc = ctypes.CDLL(None)
    original = ctypes.create_string_buffer(32)
    assert libc.fegetenv(original) == 0
    changed = ctypes.create_string_buffer(original.raw, 32)
    mxcsr = int.from_bytes(original.raw[28:32], "little")
    changed[28:32] = (mxcsr | 0x4000).to_bytes(4, "little")  # SSE round upward
    try:
        assert libc.fesetenv(changed) == 0
        assert libc.fegetround() == 0
        assert not standard_float_environment()
    finally:
        libc.fesetenv(original)
    assert standard_float_environment()


def test_lift_route_refuses_added_rows_before_search_and_clears_its_scope(monkeypatch):
    import discopt.solver as solver

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=1, ub=2)
    m.subject_to(x**2 / y >= 0.5)
    row = m._constraints[0]
    m.minimize(x + y)
    apply_lift = _publication.apply_lift
    observed = []

    def watch_lift(source, proposed):
        assert not _publication.is_lifted()
        output = apply_lift(source, proposed)
        if output is not source:
            observed.append(_publication.is_lifted())
        return output

    monkeypatch.setattr(_publication, "apply_lift", watch_lift)
    augmented = m.clone()
    xx = augmented._variables[0]
    augmented.subject_to(xx <= 2)
    with pytest.raises(_publication.LiftedRowsRefused) as refusal:
        with _publication.require_unlifted_rows() as guard:
            solver.solve_model(augmented, time_limit=10, max_nodes=2, threads=1)
    assert refusal.value.guard is guard
    assert not observed and not _publication.is_lifted()

    # An unchanged affine row is safe to carry through the real rewrite.
    with _publication.require_unlifted_rows(preserved_rows=augmented._constraints[1:]):
        solver.solve_model(augmented, time_limit=10, max_nodes=2, threads=1)
    assert observed and all(observed)
    assert not _publication.is_lifted()

    # Affine syntax can also be redistributed by the factorable pass.
    augmented.subject_to(3 * (xx + augmented._variables[1]) <= 9)
    with pytest.raises(_publication.LiftedRowsRefused) as refusal:
        with _publication.require_unlifted_rows(preserved_rows=augmented._constraints[2:]) as guard:
            solver.solve_model(augmented, time_limit=10, max_nodes=2, threads=1)
    assert refusal.value.guard is guard
    assert m._constraints[0] is row and len(m._constraints) == 1
    assert not _publication.is_lifted()
