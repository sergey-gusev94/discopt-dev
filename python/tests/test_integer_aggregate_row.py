"""Observable affine implications, exact truth oracles and solve ownership."""

import inspect
import itertools
import random

import numpy as np
import pytest
from discopt import Model
from discopt._integer_aggregate_row import derive_rows, solve_with_rows
from discopt.modeling.core import BinaryOp, Constant, SolveResult


def integer_model():
    model = Model("integer-row")
    return model, model.integer("x", lb=-5, ub=5), model.integer("y", lb=-5, ub=5)


def cut_value(cut, point):
    return sum(weight * point[var.name] for (var, _), weight in zip(cut.coordinates, cut.weights))


def test_random_exact_integer_truth_oracle():
    rng = random.Random(928132)
    for _ in range(120):
        model, x, y = integer_model()
        weights = (rng.choice((-5, -3, -1, 1, 2, 4)), rng.choice((-4, -2, 1, 3, 5)))
        a = rng.choice((1, 2, 4))
        b, c = rng.randrange(-15, 16), rng.randrange(-15, 16)
        aggregate = weights[0] * x + weights[1] * y
        model.subject_to(a * aggregate**2 + b * aggregate + c <= 0)
        cuts, _ = derive_rows(model)
        assert len(cuts) == 1
        cut = cuts[0]
        for xv, yv in itertools.product(range(-5, 6), repeat=2):
            t = weights[0] * xv + weights[1] * yv
            expected = a * t * t + b * t + c <= 0
            actual = cut.lower <= cut_value(cut, {"x": xv, "y": yv}) <= cut.upper
            assert expected == actual


def test_rational_signed_weights_and_irrational_roots():
    model, x, y = integer_model()
    model.subject_to((0.5 * x - 1.5 * y - 2) ** 2 <= 0.5)
    (cut,) = derive_rows(model)[0]
    assert cut.weights == (1, -3)
    assert (cut.lower, cut.upper) == (3, 5)


def test_concave_lower_and_wrong_direction():
    model, x, y = integer_model()
    model.subject_to(-((x + y - 2) ** 2) >= -2)
    (cut,) = derive_rows(model)[0]
    assert (cut.lower, cut.upper) == (1, 3)
    other, u, v = integer_model()
    other.subject_to(-((u + v - 2) ** 2) <= -2)
    assert derive_rows(other)[0] == []


def test_equality_retains_two_root_condition_and_all_other_model_parts():
    model, x, y = integer_model()
    continuous = model.continuous("z", lb=-10, ub=10)
    model.subject_to((x + y) ** 2 == 4)
    model.subject_to(continuous >= (x - y) ** 2)
    model.minimize(continuous + x)
    original = tuple(model._constraints)
    objective = model._objective
    captured = []

    def solve(model, time_limit=3600):
        captured.extend(model._constraints)
        assert all(any(row is item for item in model._constraints) for row in original)
        assert model._objective is objective
        return SolveResult(status="feasible", objective=0, x={"x": np.array(0.0)})

    result = solve_with_rows(solve, (model,), {})
    assert len(captured) == len(original) + 2
    assert result.solver_stats["integer_aggregate_row/cuts"] == 1
    # The generated -2 <= x+y <= 2 is necessary, but x+y=0 must still fail
    # the untouched original equality. The presolver never replaces it.
    assert captured[0] is original[0]
    assert captured[0].sense == "=="


@pytest.mark.parametrize(
    "make",
    [
        lambda x, y: x * x + y * y <= 4,
        lambda x, y: (x + y) ** 2 + x <= 4,
        lambda x, y: (x + y) ** 2 >= 4,
        lambda x, y: BinaryOp("*", Constant(0), __import__("discopt").log(x)) + y * y <= 4,
        lambda x, y: BinaryOp("**", __import__("discopt").log(x), Constant(0)) + y * y <= 4,
        lambda x, y: (x + y) ** 3 <= 4,
    ],
)
def test_wrong_rank_alignment_directions_and_eager_domains_refuse(make):
    model, x, y = integer_model()
    model.subject_to(make(x, y))
    assert derive_rows(model)[0] == []


def test_continuous_row_factor_refuses_without_restricting_other_rows():
    model, x, y = integer_model()
    z = model.continuous("z", lb=-5, ub=5)
    model.subject_to((x + z) ** 2 <= 2)
    model.subject_to((x - y) ** 2 <= 2)
    cuts, _ = derive_rows(model)
    assert len(cuts) == 1
    assert all(var is not z for var, _ in cuts[0].coordinates)


def test_fraction_root_endpoint_arithmetic_and_empty_intervals():
    for a, b, c in ((1, 0, 1), (1, 1, 1), (4, -4, 1), (1, 0, -2), (1, 7, 11)):
        model, x, y = integer_model()
        model.subject_to(a * (x + y) ** 2 + b * (x + y) + c <= 0)
        (cut,) = derive_rows(model)[0]
        for t in range(-10, 11):
            assert (a * t * t + b * t + c <= 0) == (cut.lower <= t <= cut.upper)


def test_negative_array_indices_have_own_coordinates():
    model = Model()
    x = model.integer("x", shape=3, lb=-5, ub=5)
    model.subject_to((x[-1] - 2 * x[0]) ** 2 <= 2)
    (cut,) = derive_rows(model)[0]
    assert cut.coordinates == ((x, 0), (x, 2))
    assert cut.weights == (2, -1)
    assert (cut.lower, cut.upper) == (-1, 1)


def test_variable_bit_work_and_export_caps(monkeypatch):
    import discopt._integer_aggregate_row as feature

    model, x, y = integer_model()
    model.subject_to((x + y) ** 2 <= 2)
    monkeypatch.setattr(feature, "_MAX_WORK", 2)
    assert derive_rows(model)[0] == []
    monkeypatch.setattr(feature, "_MAX_WORK", 1_000_000)
    monkeypatch.setattr(feature, "_MAX_BITS", 4)
    model._constraints[:] = [(17 * x + y) ** 2 <= 2]
    assert derive_rows(model)[0] == []
    monkeypatch.setattr(feature, "_MAX_BITS", 2048)
    model._constraints[:] = [((2**54) * x + y) ** 2 <= 2]
    assert derive_rows(model)[0] == []
    monkeypatch.setattr(feature, "_MAX_VARIABLES", 1)
    model._constraints[:] = [(x + y) ** 2 <= 2]
    assert derive_rows(model)[0] == []


def test_diagnostics_withheld_and_nested_entry_does_not_duplicate_rows():
    model, x, y = integer_model()
    model.subject_to((x + y) ** 2 <= 2)
    count = []

    def inner(model, time_limit=3600):
        count.append(len(model._constraints))
        return SolveResult(
            status="feasible", constraint_duals={"cut": np.array(1.0)}, kkt={"x": 1.0}
        )

    def outer(model, time_limit=3600):
        return solve_with_rows(inner, (model,), {"time_limit": time_limit})

    result = solve_with_rows(outer, (model,), {})
    assert count == [3]
    assert result.constraint_duals is None and result.kkt is None
    assert result.solver_stats["integer_aggregate_row/diagnostics_withheld"] == 1


def test_existing_model_ownership_restores_source_on_success_and_exception():
    from discopt.modeling.core import _solve_leaves_model_unchanged

    model, x, y = integer_model()
    model.subject_to((x + y) ** 2 <= 2)
    source = tuple(model._constraints)

    def successful(model, time_limit=3600):
        assert len(model._constraints) == 3
        return SolveResult(status="feasible")

    wrapped = _solve_leaves_model_unchanged(lambda model: solve_with_rows(successful, (model,), {}))
    wrapped(model)
    assert tuple(model._constraints) == source

    def failing(model, time_limit=3600):
        assert len(model._constraints) == 3
        raise RuntimeError("backend failed")

    wrapped = _solve_leaves_model_unchanged(lambda model: solve_with_rows(failing, (model,), {}))
    with pytest.raises(RuntimeError, match="backend failed"):
        wrapped(model)
    assert tuple(model._constraints) == source


def test_off_switch_does_not_read_model_or_import_feature(monkeypatch):
    from discopt.solver import _with_integer_aggregate_rows

    monkeypatch.delenv("DISCOPT_INTEGER_AGGREGATE_ROW", raising=False)
    marker = object()

    def solve(model):
        return model

    assert _with_integer_aggregate_rows(solve)(marker) is marker


def test_expired_deadline_publishes_nothing():
    import time

    model, x, y = integer_model()
    model.subject_to((x + y) ** 2 <= 2)
    cuts, stats = derive_rows(model, deadline=time.perf_counter() - 1)
    assert cuts == [] and stats["integer_aggregate_row/cuts"] == 0


@pytest.mark.parametrize("direct", [False, True])
def test_public_and_direct_solve_apply_row_and_restore_model(monkeypatch, direct):
    from discopt.solver import solve_model

    model = Model("mixed-row-route")
    x = model.binary("x", shape=2)
    z = model.continuous("z", lb=0, ub=4)
    model.subject_to((x[0] + x[1] - 1) ** 2 <= 0.5)
    model.subject_to(z >= (x[0] - x[1]) ** 2)
    model.minimize(z + x[0])
    original = tuple(model._constraints)
    monkeypatch.setenv("DISCOPT_INTEGER_AGGREGATE_ROW", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    result = (
        solve_model(model, time_limit=100, max_nodes=100, deterministic=True)
        if direct
        else model.solve(time_limit=100, max_nodes=100, deterministic=True)
    )
    assert result.status == "optimal"
    assert result.objective == pytest.approx(1.0, abs=1e-6)
    assert result.solver_stats["integer_aggregate_row/cuts"] == 1
    assert tuple(model._constraints) == original


def test_named_options_forwarded_without_reinterpretation():
    model, x, y = integer_model()
    model.subject_to((x + y) ** 2 <= 2)
    initial_point, route_options, callback, decomposition = object(), object(), object(), object()

    def solve(
        model,
        time_limit=3600,
        initial_point=None,
        solver=None,
        decomposition=None,
        node_callback=None,
        **kwargs,
    ):
        assert initial_point is point
        assert solver == "custom-named-engine"
        assert decomposition is chosen_decomposition
        assert node_callback is callback
        assert kwargs["engine_options"] is route_options
        return SolveResult(status="feasible")

    point, chosen_decomposition = initial_point, decomposition
    solve_with_rows(
        solve,
        (model,),
        dict(
            initial_point=initial_point,
            solver="custom-named-engine",
            decomposition=decomposition,
            node_callback=callback,
            engine_options=route_options,
        ),
    )


@pytest.mark.parametrize("options", [{"warm_start": object()}, {"sensitivity": True}])
def test_unmapped_dual_requests_keep_ordinary_solve(options):
    model, x, y = integer_model()
    model.subject_to((x + y) ** 2 <= 2)

    def solve(model, time_limit=3600, warm_start=None, sensitivity=False):
        assert len(model._constraints) == 1
        assert warm_start is options.get("warm_start")
        assert sensitivity == options.get("sensitivity", False)
        return SolveResult(status="feasible")

    result = solve_with_rows(solve, (model,), options)
    assert not (result.solver_stats or {}).get("integer_aggregate_row/cuts")


@pytest.mark.parametrize("direct", [False, True])
def test_presolve_false_skips_recognition_on_both_entrypoints(monkeypatch, direct):
    import discopt._integer_aggregate_row as feature
    from discopt.solver import solve_model

    model = Model("no-row-presolve")
    x = model.binary("x", shape=2)
    model.subject_to((x[0] + x[1]) ** 2 <= 1)
    model.minimize(-x[0] - x[1])
    original = tuple(model._constraints)

    def forbidden(*args, **kwargs):
        raise AssertionError("presolve=False must not inspect source rows")

    monkeypatch.setattr(feature, "derive_rows", forbidden)
    monkeypatch.setenv("DISCOPT_INTEGER_AGGREGATE_ROW", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    function = solve_model if direct else lambda model, **kwargs: model.solve(**kwargs)
    result = function(model, presolve=False, time_limit=100, deterministic=True, max_nodes=100)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(-1.0, abs=1e-6)
    assert not (result.solver_stats or {}).get("integer_aggregate_row/cuts")
    assert tuple(model._constraints) == original


@pytest.mark.parametrize("method_entry", [False, True])
def test_preprocessing_time_is_charged_once_on_each_entry(monkeypatch, method_entry):
    import discopt._integer_aggregate_row as feature
    from discopt.modeling.core import _with_integer_aggregate_rows

    model, _, _ = integer_model()
    monkeypatch.setenv("DISCOPT_INTEGER_AGGREGATE_ROW", "1")
    clock = iter((10.0, 12.0, 12.0))
    monkeypatch.setattr(feature.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(feature, "derive_rows", lambda *args, **kwargs: ([], {}))

    def solve_model(model, time_limit=100):
        assert time_limit == 98.0
        return SolveResult(status="feasible", wall_time=5.0, python_time=3.0, rust_time=2.0)

    if method_entry:

        def solve(self, time_limit=100):
            # The inner direct entry shares this model, so it must not charge
            # another preprocessing interval or inspect the model again.
            return _with_integer_aggregate_rows(solve_model)(self, time_limit=time_limit)

        result = _with_integer_aggregate_rows(solve)(model, time_limit=100)
    else:
        result = _with_integer_aggregate_rows(solve_model)(model, time_limit=100)
    assert result.wall_time == 7.0
    assert result.python_time == 5.0
    assert result.rust_time == 2.0


def _solve_with_highs_options(model, options, entry):
    from discopt.solver import solve_model

    if entry == "model":
        return model.solve(time_limit=100, highs_options=options)
    if entry == "sparse":
        return solve_model(model, time_limit=100, highs_options=options)
    # A keyword remains a keyword at the public API even when every earlier
    # positional-or-keyword parameter was also supplied explicitly.
    prefix = {}
    for name, parameter in inspect.signature(solve_model).parameters.items():
        if name == "highs_options":
            break
        if name != "model":
            prefix[name] = parameter.default
    prefix["time_limit"] = 100
    return solve_model(model, **prefix, highs_options=options)


def _highs_options_model():
    model = Model("aggregate-highs-options")
    x = model.continuous("x", shape=2, lb=0, ub=10)
    model.subject_to(x.sum() >= 4)
    model.minimize(2 * x[0] + 3 * x[1])
    return model


@pytest.mark.parametrize("entry", ["full_prefix", "sparse", "model"])
def test_custom_highs_options_reach_actual_highs_route(monkeypatch, capfd, entry):
    monkeypatch.setenv("DISCOPT_INTEGER_AGGREGATE_ROW", "1")
    result = _solve_with_highs_options(_highs_options_model(), {"output_flag": True}, entry)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(8.0)
    assert "HiGHS" in capfd.readouterr().out


@pytest.mark.parametrize("enabled", [False, True])
def test_full_prefix_highs_options_keep_actual_reserved_option_validation(monkeypatch, enabled):
    monkeypatch.setenv("DISCOPT_INTEGER_AGGREGATE_ROW", "1" if enabled else "0")
    with pytest.raises(ValueError, match="highs_options.*threads.*cannot be set"):
        _solve_with_highs_options(_highs_options_model(), {"threads": 1}, "full_prefix")


def test_highs_scope_and_trailing_options_survive_without_mutating_request():
    from discopt.solver import _highs_route_options, _scoped_highs_options
    from discopt.solvers.lp_milp_highs import _USER_OPTIONS

    model, _, _ = integer_model()
    options = {"mip_detect_symmetry": False}
    trailing = object()

    @_scoped_highs_options
    def solve(model, time_limit=3600, highs_options=None, trailing=None):
        assert highs_options is options
        assert trailing is marker
        with _highs_route_options():
            assert _USER_OPTIONS.get() == (("mip_detect_symmetry", False),)
        return SolveResult(status="feasible")

    marker = trailing
    request = {"time_limit": 100, "highs_options": options, "trailing": trailing}
    before = dict(request)
    solve_with_rows(solve, (model,), request)
    assert request == before
    assert options == {"mip_detect_symmetry": False}
