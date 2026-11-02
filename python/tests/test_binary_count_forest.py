"""Count-forest proofs must agree with exhaustive original binary objectives."""

import math
import random
import re
import time
from fractions import Fraction
from itertools import product

import discopt.modeling as dm
import pytest
from discopt._relax.binary_count_forest import (
    _capture,
    _Decline,
    _evaluate,
    _minimize,
    _polynomial,
    _Work,
    try_solve,
)
from discopt.modeling.core import SumOverExpression


def _result(model, relative=1e-4, absolute=1e-6):
    return try_solve(model, time_limit=10, gap_tolerance=relative, abs_gap_tolerance=absolute)


def _model(unary, edges, maximize=False):
    model = dm.Model()
    variables = [model.binary(f"x{i}") for i in range(len(unary))]
    terms = [a * x for a, x in zip(unary, variables)]
    terms.extend(q * variables[i] * variables[j] for (i, j), q in edges.items())
    expression = SumOverExpression(terms)
    if maximize:
        model.maximize(-expression)
    else:
        model.minimize(expression)
    return model, variables


@pytest.mark.parametrize("maximize", [False, True])
def test_random_forests_match_exhaustive_binary_points(maximize):
    rng = random.Random(2093)
    for n in range(1, 10):
        for _ in range(8):
            unary = [Fraction(rng.randrange(-8, 9), 4) for _ in range(n)]
            edges = {(i, rng.randrange(i)): Fraction(rng.randrange(-8, 9), 4) for i in range(1, n)}
            model, _ = _model(unary, edges, maximize)
            work = _Work(time.perf_counter() + 20)
            descriptor, objective, _, _ = _capture(model, work)
            exact = min(_evaluate(objective, point, work) for point in product((0, 1), repeat=n))
            value, point, _, _ = _minimize(objective, len(descriptor), work)
            assert value == exact
            assert _evaluate(objective, point, work) == exact
            result = _result(model)
            assert result is not None
            assert result.bound_valid and result.gap_certified
            assert result.status == "optimal"


def test_grouped_dense_forest_allows_unequal_unary_costs():
    # Three dense types on a path. Positive internal weights require interior
    # counts, while mixed-sign cross edges exercise both message directions.
    groups = [range(0, 4), range(4, 7), range(7, 10)]
    unary = [-2.5, -1.5, 0.5, 1.5, -3, -2, 1, -4, -1, 2]
    edges = {}
    for group, internal in zip(groups, (2, -1, 3)):
        for i in group:
            for j in group:
                if i < j:
                    edges[i, j] = internal
    for left, right, cross in ((groups[0], groups[1], -0.5), (groups[1], groups[2], 0.25)):
        for i in left:
            for j in right:
                edges[i, j] = cross
    model, _ = _model(unary, edges)
    work = _Work(time.perf_counter() + 20)
    descriptor, objective, _, _ = _capture(model, work)
    expected = min(_evaluate(objective, p, work) for p in product((0, 1), repeat=10))
    value, point, types, messages = _minimize(objective, len(descriptor), work)
    assert value == expected
    assert _evaluate(objective, point, work) == expected
    assert types == 3 and messages > 0


def test_positive_uniform_clique_chooses_an_interior_count():
    n = 128
    model, _ = _model(
        [i - 64 for i in range(n)], {(i, j): 4 for i in range(n) for j in range(i + 1, n)}
    )
    # A longer caller deadline does not remove the internal deterministic cap;
    # run the kernel directly to avoid a wall-sensitive test on a slow CI host.
    work = _Work(time.perf_counter() + 30)
    descriptor, objective, _, _ = _capture(model, work)
    value, point, types, _ = _minimize(objective, len(descriptor), work)
    assert value == -442 and sum(point) == 13 and types == 1


def test_interaction_perturbation_creating_quotient_cycle_declines():
    model, _ = _model([0] * 4, {(0, 1): 1, (1, 2): 2, (2, 3): 3, (0, 3): 4})
    assert _result(model) is None


def test_more_than_eight_dense_types_declines():
    model, _ = _model([0] * 10, {(i, j): i + j + 1 for i in range(10) for j in range(i + 1, 10)})
    assert _result(model) is None


def test_original_row_must_accept_the_exact_attainer():
    model, (x, y) = _model([1, 2], {(0, 1): -0.25})
    model.subject_to(x + y >= 1)
    # Unconstrained optimum (0,0) fails the source row. This algorithm does not
    # claim constrained optimality merely from a separate objective bound.
    assert _result(model) is None
    model._constraints.clear()
    model.subject_to(x + y <= 1)
    result = _result(model)
    assert result is not None and result.objective == 0


@pytest.mark.parametrize(
    "kind",
    ["continuous", "array", "integer_domain", "hidden_domain", "cubic", "parameter", "nonfinite"],
)
def test_unsupported_source_refuses(kind):
    model = dm.Model()
    if kind == "continuous":
        x = model.continuous("x", lb=0, ub=1)
    elif kind == "array":
        x = model.binary("x", shape=(1,))[0]
    elif kind == "integer_domain":
        x = model.integer("x", lb=0, ub=2)
    elif kind == "nonfinite":
        x = model.integer("x", lb=-math.inf, ub=1)
    else:
        x = model.binary("x")
    expression = x * x
    if kind == "hidden_domain":
        expression += 0 * dm.log(x)
    elif kind == "cubic":
        y, z = model.binary("y"), model.binary("z")
        expression += x * y * z
    elif kind == "parameter":
        expression += model.parameter("p", value=1) * x
    model.minimize(expression)
    assert _result(model) is None


def test_exact_boolean_square_reduction_and_outward_publication():
    model = dm.Model()
    x = model.binary("x")
    model.minimize((x - 0.1) ** 2)
    result = _result(model)
    exact = Fraction(0.1) ** 2
    assert result is not None
    assert Fraction(result.bound) <= exact <= Fraction(result.objective)
    assert _result(model, relative=0, absolute=0) is None


def test_shared_additive_dag_is_accumulated_without_expansion():
    model = dm.Model()
    x, y = model.binary("x"), model.binary("y")
    shared = x - y
    for _ in range(24):
        shared = shared + shared
    model.minimize(shared + x * y)
    result = _result(model)
    assert result is not None and result.objective == -(2**24)
    assert float(result.x["x"]) == 0 and float(result.x["y"]) == 1


def test_broad_shared_sum_refuses_before_copying_or_traversing_terms():
    model = dm.Model()
    x = model.binary("x")

    class NoCopyList(list):
        def __iter__(self):
            raise AssertionError("the fanout must be admitted before copying terms")

    for terms in ([x] * 10_000, NoCopyList([x] * 10_000)):
        expression = SumOverExpression(terms)
        work = _Work(time.perf_counter() + 10, limit=32)
        with pytest.raises(_Decline):
            _polynomial(expression, (x,), work)
        assert work.operations <= work.limit


def test_custom_terms_container_cannot_underreport_its_fanout():
    model = dm.Model()
    x = model.binary("x")

    class HiddenFanout(list):
        def __len__(self):
            return 0

        def __iter__(self):
            raise AssertionError("custom term iterators must not run during capture")

    expression = SumOverExpression(HiddenFanout([x] * 10_000))
    with pytest.raises(_Decline):
        _polynomial(expression, (x,), _Work(time.perf_counter() + 10, limit=32))


def test_shared_sum_edges_are_charged_in_both_graph_walks():
    model = dm.Model()
    x = model.binary("x")
    expression = SumOverExpression([x] * 100)
    admitted = []

    class ObservedWork(_Work):
        def charge_fanout(self, count):
            admitted.append(count)
            super().charge_fanout(count)

    work = ObservedWork(time.perf_counter() + 10)
    assert _polynomial(expression, (x,), work) == {(0,): Fraction(100)}
    assert admitted.count(100) == 2


def test_expanded_nl_and_all_original_row_kinds(tmp_path, monkeypatch):
    from discopt.modeling import from_nl

    model, variables = _model(
        [i - 16 for i in range(32)], {(i, j): 4 for i in range(32) for j in range(i + 1, 32)}
    )
    model.subject_to(SumOverExpression(variables) >= 0)
    model.subject_to(SumOverExpression(variables) <= 32)
    model.subject_to(variables[0] - variables[0] == 0)
    path = str(tmp_path / "count-clique.nl")
    model.to_nl(path)
    monkeypatch.setenv("DISCOPT_BINARY_COUNT_FOREST", "1")
    result = from_nl(path).solve(time_limit=60, threads=1)
    assert result.algorithm_route == "binary-count-forest"
    assert result.status == "optimal" and result.objective == -34
    assert result.node_count == 0


def test_logical_rows_and_builder_storage_decline():
    import numpy as np

    model, (x, y) = _model([1, 2], {})
    model.sos1([x, y])
    assert _result(model) is None
    other = dm.Model()
    array = other.binary("x", shape=(2,))
    other.minimize(array[0] + array[1])
    other.add_linear_constraints(np.array([[1.0, 1.0]]), array, ">=", np.array([1.0]))
    assert _result(other) is None


def test_resource_and_source_change_refusal(monkeypatch):
    import discopt._relax.binary_count_forest as method

    model, (x,) = _model([1], {})
    with pytest.raises(_Decline):
        _capture(model, _Work(time.perf_counter() + 10, limit=1))
    assert try_solve(model, time_limit=0, gap_tolerance=1e-4, abs_gap_tolerance=1e-6) is None
    original = method._minimize

    def changed(*args):
        value = original(*args)
        model.subject_to(x >= 1)
        return value

    monkeypatch.setattr(method, "_minimize", changed)
    assert _result(model) is None


def test_solver_hook_preserves_invalid_options_and_explicit_tuning(monkeypatch):
    import discopt._relax.binary_count_forest as method
    from discopt.solver import solve_model
    from discopt.solver_tuning import SolverTuning

    model, _ = _model([-1, 2], {(0, 1): -0.5})
    monkeypatch.setenv("DISCOPT_BINARY_COUNT_FOREST", "1")
    result = solve_model(model, time_limit=30, incumbent_time_extension=10)
    assert result.algorithm_route == "binary-count-forest"
    assert result.solver_stats["binary_count_forest/closed"] == 1
    assert result.bound_source == "exact_search" and result.termination == "exhausted"
    with pytest.raises(ValueError, match="milp_backend"):
        solve_model(model, time_limit=30, milp_backend="invalid")
    with pytest.raises(ValueError, match="branching_rule"):
        solve_model(model, time_limit=30, branching_rule="invalid")

    def unexpected(*args, **kwargs):
        raise AssertionError("explicit tuning must retain its owning route")

    monkeypatch.setattr(method, "try_solve", unexpected)
    solve_model(model, time_limit=30, tuning=SolverTuning())


def test_disabled_switch_imports_no_feature_code(monkeypatch):
    import builtins

    from discopt.solver import solve_model

    model, _ = _model([-1, 2], {(0, 1): -0.5})
    monkeypatch.delenv("DISCOPT_BINARY_COUNT_FOREST", raising=False)
    original = builtins.__import__

    def checked(name, *args, **kwargs):
        assert name != "discopt._relax.binary_count_forest"
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked)
    solve_model(model, time_limit=30)


def _marker_model():
    return _model([1, -1, 1], {(1, 0): 1, (2, 1): -1})[0]


def test_marker_line_reports_the_gate_once_per_solve(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_BINARY_COUNT_FOREST", "1")
    result = _marker_model().solve(time_limit=10)
    assert result.algorithm_route == "binary-count-forest"
    lines = [ln for ln in capfd.readouterr().out.splitlines() if ln.startswith("[feature]")]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[feature\] name=binary-count-forest applicable=1 acted=1 seconds=\d+\.\d+", lines[0]
    )


def test_marker_line_says_a_refused_model_is_not_applicable(capfd):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    y = m.continuous("y", lb=0, ub=1)
    m.minimize(x * y)
    assert _result(m) is None
    assert "name=binary-count-forest applicable=0 acted=0 " in capfd.readouterr().out


def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.delenv("DISCOPT_BINARY_COUNT_FOREST", raising=False)
    _marker_model().solve(time_limit=10)
    assert "[feature]" not in capfd.readouterr().out
