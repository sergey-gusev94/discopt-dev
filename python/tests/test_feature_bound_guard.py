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


def test_unreadable_owner_does_not_skip_the_crossing_check(record, monkeypatch, caplog):
    m, owner = _model(), _model(lb=5.0)
    digest = _publication.problem_digest

    def failing_digest(model):
        if model is owner:
            raise ValueError("unreadable feature-bound owner")
        return digest(model)

    monkeypatch.setattr(_publication, "problem_digest", failing_digest)
    _publication.record_feature_bound("unreadable-floor", 0.5, owner)
    result = SolveResult(status="optimal", objective=0.0, bound=0.25)
    result.root_bound = 0.125
    assert _publication.check_feature_bounds(m, result) == ["unreadable-floor"]
    assert result.bound is None and result.root_bound is None
    assert "Checking all records" in caplog.text
    assert "unreadable feature-bound owner" in caplog.text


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


@pytest.mark.parametrize("step", ["late-hook", "owner-check"])
def test_a_direct_solve_model_call_that_fails_after_ownership_closes_its_record(
    monkeypatch, step
):
    from discopt import _dissection_layouts_entry as entry
    from discopt.solver import solve_model

    def failing(*args):
        raise RuntimeError(step)

    if step == "late-hook":
        monkeypatch.setattr(entry, "AVAILABLE", True)
        monkeypatch.setattr(entry, "finish", failing)
    else:
        monkeypatch.setattr(_publication, "check_feature_bounds", failing)
    with pytest.raises(RuntimeError, match=step):
        solve_model(_model(), time_limit=10)
    # Ownership ended before the failing step; the record must not outlive it.
    assert _publication._feature_bounds().get() is None


def _ownership_left(m):
    import discopt.modeling.core as core

    return (
        id(m) in core._SOLVE_OWNED_MODELS.get(),
        id(m) in core._SOLVE_ENTRY_BOXES.get(),
        _publication._feature_bounds().get() is not None,
    )


@pytest.mark.parametrize("entry", ["Model.solve", "solve_model"])
def test_an_interrupt_while_the_owner_reads_the_bounds_leaves_nothing_owned(monkeypatch, entry):
    from discopt.solver import solve_model

    from _solve_entry import owned

    real_open, real_asarray = _publication.open_feature_bounds, np.asarray

    def interrupted(*args, **kwargs):
        monkeypatch.setattr(np, "asarray", real_asarray)
        raise KeyboardInterrupt

    def open_then_arm(model):
        real_open(model)
        monkeypatch.setattr(_publication, "open_feature_bounds", real_open)
        # The entry's next step reads the variable bounds with np.asarray.
        monkeypatch.setattr(np, "asarray", interrupted)

    m = _model()
    solve = m.solve if entry == "Model.solve" else (lambda **kw: solve_model(m, **kw))
    monkeypatch.setattr(_publication, "open_feature_bounds", open_then_arm)
    with pytest.raises(KeyboardInterrupt):
        solve(time_limit=10)
    assert np.asarray is real_asarray
    assert _ownership_left(m) == (False, False, False)
    # A retry owns the model again and runs its snapshot and checks.
    with owned(m) as owner:
        assert owner
    assert solve(time_limit=10).status == "optimal"
    assert _ownership_left(m) == (False, False, False)


def test_a_failed_restore_still_closes_the_record_and_ends_ownership():
    from discopt.modeling.core import _solve_owns_model

    class Broken(set):
        def clear(self):
            raise RuntimeError("restore failed")

    m = _model()
    with pytest.raises(RuntimeError, match="restore failed"):
        # A direct solve_model call's entry, outside any Model.solve.
        with _solve_owns_model(m) as owner:
            assert owner and _publication._feature_bounds().get() is not None
            m._names = Broken(m._names)
    assert _ownership_left(m) == (False, False, False)


def _interrupt_next_close(monkeypatch):
    """The next ``close_feature_bounds`` call is interrupted before it does anything."""
    real_close = _publication.close_feature_bounds

    def interrupted(model=None):
        monkeypatch.setattr(_publication, "close_feature_bounds", real_close)
        raise KeyboardInterrupt

    monkeypatch.setattr(_publication, "close_feature_bounds", interrupted)


def _recording_opens(monkeypatch):
    """The record installed after each ``open_feature_bounds`` call."""
    real_open, records = _publication.open_feature_bounds, []

    def recording(model):
        real_open(model)
        records.append(_publication._feature_bounds().get())

    monkeypatch.setattr(_publication, "open_feature_bounds", recording)
    return records


def test_an_interrupted_outer_close_does_not_leave_the_record_to_the_next_solve(monkeypatch):
    first, second = _model(), _model(lb=5.0)
    records = _recording_opens(monkeypatch)
    _interrupt_next_close(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        first.solve(time_limit=10)
    assert _publication._feature_bounds().get() is None
    assert not records[0].open
    # The next solve, of another model, opens and closes its own record.
    assert second.solve(time_limit=10).status == "optimal"
    assert records[1] is not records[0] and records[1].opener == id(second)
    assert not records[1].open
    assert _publication._feature_bounds().get() is None


def test_an_interrupted_nested_close_keeps_the_callers_record(monkeypatch):
    from discopt import _dissection_layouts_entry as entry
    from discopt.solver import solve_model

    m, other = _model(), _model(lb=5.0)
    finish, seen = entry.finish, []

    def late(model, result):
        result = finish(model, result)
        if model is m:
            caller = _publication._feature_bounds().get()
            _interrupt_next_close(monkeypatch)
            with pytest.raises(KeyboardInterrupt):
                other.solve(time_limit=5)
            seen.append(_publication._feature_bounds().get() is caller and caller.open)
            # The caller's record still guards its bounds.
            result._set_bound(0.5, valid=True, source="root_relaxation")
            _publication.record_feature_bound("late-hook", 0.5, model)
        return result

    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setattr(entry, "finish", late)
    result = solve_model(m, time_limit=10)
    assert seen == [True]
    assert result.solver_stats["certificate/feature_bound_crossing"] == "late-hook"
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
        with pytest.raises(TypeError, match="starts"):
            _publication.seed_feature_bound("missing-starts", m, tree, 0.1)
        assert _publication.seed_feature_bound("bad-tree-price", m, tree, 0.3, starts=[]) is None
        seed = _publication.seed_feature_bound("test-seed", m, tree, 0.1, starts=[])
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


def test_recentred_twin_cannot_seed_the_tree(record):
    from discopt._rust import PyTreeManager

    m = _model()
    tree = PyTreeManager(1, [0.0], [1.0], [], [], "best_first")
    tree.initialize()
    route = _publication.open_solve_route()
    try:
        root = tree.stats()["global_lower_bound"]
        with _publication.recentred_inner():
            assert _publication.seed_feature_bound("test", m, tree, 0.1, starts=[]) is None
        assert tree.stats()["global_lower_bound"] == root

        m._recentre_inner = True
        assert _publication.seed_feature_bound("test", m, tree, 0.1, starts=[]) is None
        assert tree.stats()["global_lower_bound"] == root

        m._recentre_inner = False
        assert _publication.seed_feature_bound("test", m, tree, 0.1, starts=[]) is not None
        assert tree.stats()["global_lower_bound"] == 0.1
    finally:
        _publication.close_solve_route(route)


@pytest.mark.parametrize("sense", ["min", "max"])
def test_a_polish_price_below_a_seed_latches_the_crossing(record, sense):
    from discopt._rust import PyTreeManager

    m = _model(sense)
    tree = PyTreeManager(1, [0.0], [1.0], [], [], "best_first")
    tree.initialize()
    lower = 0.125 if sense == "min" else -0.125
    route = _publication.open_solve_route()
    try:
        seed = _publication.seed_feature_bound("polish-seed", m, tree, lower, starts=[])
        assert seed is not None
        _publication.observe_price(lower)
        assert not seed.crossed
        _publication.observe_price(np.nextafter(lower, -np.inf))
        assert seed.crossed and tree.incumbent() is None
    finally:
        _publication.close_solve_route(route)

    for status in ("infeasible", "optimal"):
        result = SolveResult(status=status, bound=0.0)
        result.root_bound = 0.0
        if status == "infeasible":
            result.infeasibility_certificate = object()
        assert _publication.check_feature_bounds(m, result) == ["polish-seed"]
        assert result.status == "unknown"
        assert result.infeasibility_certificate is None
        assert result.bound is None and result.root_bound is None
        assert not result.gap_certified


@pytest.mark.parametrize(
    ("set_bits", "clear_bits"),
    [
        pytest.param(0x4000, 0, id="round-up"),
        pytest.param(0x8000, 0, id="ftz"),
        pytest.param(0x0040, 0, id="daz"),
        pytest.param(0, 0x0200, id="unmasked-divide-by-zero"),
    ],
)
def test_sse_controls_are_checked_independently_of_x87(set_bits, clear_bits):
    import ctypes

    from discopt.solvers._float_environment import standard_float_environment

    if not standard_float_environment():
        pytest.skip("requires the default glibc x86-64 environment")
    libc = ctypes.CDLL(None)
    original = ctypes.create_string_buffer(32)
    assert libc.fegetenv(original) == 0
    changed = ctypes.create_string_buffer(original.raw, 32)
    mxcsr = int.from_bytes(original.raw[28:32], "little")
    # Clear pending exception flags before testing an unmasked trap.
    changed[28:32] = ((mxcsr | set_bits) & ~(clear_bits | 0x003F)).to_bytes(4, "little")
    try:
        applied = libc.fesetenv(changed)
        x87_rounding = libc.fegetround()
        supported = standard_float_environment()
    finally:
        libc.fesetenv(original)
    assert applied == 0
    if set_bits:
        assert x87_rounding == 0
    assert not supported
    assert standard_float_environment()


@pytest.mark.parametrize("rewrite", ["factorable", "binary", "integer", "squared-cone"])
def test_lift_route_refuses_added_rows_before_search_and_clears_its_scope(monkeypatch, rewrite):
    import discopt.solver as solver

    def model():
        m = dm.Model()
        if rewrite == "factorable":
            x = m.continuous("x", lb=0, ub=2)
            y = m.continuous("y", lb=1, ub=2)
            m.subject_to(x**2 / y >= 0.5)
            m.minimize(x + 2 * y)
        elif rewrite == "binary":
            x, y, z = [m.binary(name) for name in ("x", "y", "z")]
            w = m.continuous("w", lb=0, ub=10)
            m.subject_to(w + x * y * z >= 1.5)
            m.minimize(w + x + y)
        elif rewrite == "squared-cone":
            x = m.continuous("x", lb=-1, ub=1)
            y = m.continuous("y", lb=-1, ub=1)
            t = m.continuous("t", lb=0, ub=10)
            m.subject_to(x**2 + y**2 + 0.09 <= t**2)
            m.minimize(x + t)
        else:
            x = m.integer("x", lb=0, ub=5)
            y = m.integer("y", lb=0, ub=4)
            w = m.continuous("w", lb=0, ub=10)
            m.subject_to(x * y >= 7)
            m.subject_to(w >= x + y)
            m.minimize(w + x)
        m.subject_to(x <= x.ub.item())
        return m

    apply_lift = _publication.apply_lift
    observed = []

    def watch_lift(source, proposed):
        output = apply_lift(source, proposed)
        if output is not source:
            observed.append(_publication.is_lifted())
        return output

    monkeypatch.setattr(_publication, "apply_lift", watch_lift)
    kwargs = dict(time_limit=10, max_nodes=2, threads=1, deterministic=True)
    with pytest.raises(_publication.LiftedRowsRefused) as refusal:
        with _publication.require_unlifted_rows() as guard:
            solver.solve_model(model(), **kwargs)
    assert refusal.value.guard is guard
    assert not observed and not _publication.is_lifted()

    solver.solve_model(model(), **kwargs)
    assert observed and all(observed)
    assert not _publication.is_lifted()


def test_rewrite_certificate_applies_only_to_first_rewrite_in_a_lone_guard():
    source, lifted, later = object(), object(), object()
    calls = []

    def admit(before, after):
        calls.append((before, after))
        return True

    route = _publication.open_solve_route()
    try:
        with _publication.require_unlifted_rows(admit) as guard:
            with _publication.require_unlifted_rows():
                with pytest.raises(_publication.LiftedRowsRefused) as refused:
                    _publication.apply_lift(source, lifted)
                assert refused.value.guard is guard
            assert not calls and not _publication.is_lifted()
            assert _publication.apply_lift(source, source) is source
            assert _publication.apply_lift(source, lifted) is lifted
            assert _publication.is_lifted()
            with pytest.raises(_publication.LiftedRowsRefused) as refused:
                _publication.apply_lift(lifted, later)
            assert refused.value.guard is guard
            assert calls == [(source, lifted)]
    finally:
        _publication.close_solve_route(route)
    assert not _publication.is_lifted()


@pytest.mark.parametrize("minimize", [True, False], ids=["min", "max"])
@pytest.mark.parametrize("magnitude", [1e15, np.inf], ids=["cutoff", "infinite"])
def test_epigraph_route_tracks_only_finite_binding_bounds(monkeypatch, minimize, magnitude):
    import discopt.solver as solver

    class EpigraphAdopted(Exception):
        pass

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(x * (1 - x) == 0)
    if minimize:
        z = m.continuous("z", lb=-magnitude, ub=1e15)
        m.subject_to(z == 2e15 * x**2 - 2e15)
        m.minimize(z)
    else:
        z = m.continuous("z", lb=-1e15, ub=magnitude)
        m.subject_to(z == 2e15 - 2e15 * x**2)
        m.maximize(z)

    debug = solver.logger.debug
    observed = []

    def stop_after_epigraph(message, *args, **kwargs):
        if message == "relaxed objective-defining equality to binding inequality":
            observed.append(_publication.is_lifted())
            raise EpigraphAdopted
        return debug(message, *args, **kwargs)

    monkeypatch.setattr(solver.logger, "debug", stop_after_epigraph)
    options = dict(time_limit=10, max_nodes=2, threads=1, deterministic=True)
    with pytest.raises(EpigraphAdopted):
        solver.solve_model(m, **options)
    assert observed == [np.isfinite(magnitude)]

    if np.isfinite(magnitude):
        with pytest.raises(_publication.LiftedRowsRefused) as refusal:
            with _publication.require_unlifted_rows() as guard:
                solver.solve_model(m, **options)
        assert refusal.value.guard is guard
        assert observed == [True]
    else:
        with pytest.raises(EpigraphAdopted):
            with _publication.require_unlifted_rows():
                solver.solve_model(m, **options)
        assert observed == [False, False]
