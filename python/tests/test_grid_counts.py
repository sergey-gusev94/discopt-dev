"""Exact grid-clique recognition, count optimality, and public route contracts."""

import random
import re
import time
from itertools import combinations, product

import pytest
from discopt import Model
from discopt.modeling.core import BinaryOp, Constant
from discopt.solvers.grid_counts import solve_grid_counts


def assignment_grid(n=4, a=(1, 2), b=(0, 1), c=(0, -1), order=None):
    model = Model("arbitrary-assignment-name")
    x = [[model.binary(f"choice_{i}_{g}") for g in range(len(a))] for i in range(n)]
    for row in x:
        model.subject_to(sum(row) == 1)
    order = list(range(n)) if order is None else order
    position = {r: i for i, r in enumerate(order)}
    objective = sum(c[g] * x[i][g] for i in range(n) for g in range(len(a)))
    objective += sum(
        (a[g] * abs(position[i] - position[j]) + b[g]) * x[i][g] * x[j][g]
        for i, j in combinations(range(n), 2)
        for g in range(len(a))
    )
    model.minimize(objective)
    return model, x


def exact_solve(model):
    start = time.perf_counter()
    return solve_grid_counts(model, started=start, deadline=start + 10)


def test_count_optimum_matches_exhaustive_assignments():
    rng = random.Random(1914)
    for _ in range(12):
        a = [rng.randrange(4) for _ in range(3)]
        b = [rng.randrange(1, 4) for _ in range(3)]
        c = [rng.randrange(-10, 11) for _ in range(3)]
        order = rng.sample(range(6), 6)
        model, x = assignment_grid(6, a, b, c, order)
        result = exact_solve(model)
        assert result is not None and result.status == "optimal"
        position = {r: i for i, r in enumerate(order)}
        optimum = min(
            sum(c[assignment[i]] for i in range(6))
            + sum(
                a[assignment[i]] * abs(position[i] - position[j]) + b[assignment[i]]
                for i, j in combinations(range(6), 2)
                if assignment[i] == assignment[j]
            )
            for assignment in product(range(3), repeat=6)
        )
        assert result.objective == result.bound == optimum
        assert all(sum(float(result.x[v.name]) for v in row) == 1 for row in x)
        assert result.bound_source == "exact_search"
        assert result.node_count == 0


@pytest.mark.parametrize("n", [2, 3, 5])
def test_constant_cliques_and_tied_marginals(n):
    model, _ = assignment_grid(n, a=(0, 0), b=(2, 2), c=(1, 1))
    result = exact_solve(model)
    assert result is not None
    counts = [n // 2, n - n // 2]
    assert result.objective == n + sum(k * (k - 1) for k in counts)


def test_binary_squares_and_dyadic_coefficients():
    model, x = assignment_grid(a=(0.5, 0.5), b=(0.5, 0.5), c=(0, 0))
    model.minimize(model._objective.expression + sum(0.5 * v**2 for row in x for v in row))
    result = exact_solve(model)
    assert result is not None and result.objective == 4


@pytest.mark.parametrize("kind", ["zero_product", "zero_power", "row_domain"])
def test_domain_restrictions_are_checked_before_cancellation(kind):
    model, x = assignment_grid()
    undefined = BinaryOp("/", Constant(1), x[0][0])
    if kind == "zero_power":
        hidden = BinaryOp("**", undefined, Constant(0))
    else:
        hidden = BinaryOp("*", Constant(0), undefined)
    if kind == "row_domain":
        model._constraints[0].body = BinaryOp("+", model._constraints[0].body, hidden)
    else:
        model.minimize(BinaryOp("+", model._objective.expression, hidden))
    assert exact_solve(model) is None


@pytest.mark.parametrize(
    "mutation",
    [
        "extra_row",
        "continuous",
        "fixed",
        "nonuniform_linear",
        "missing_edge",
        "incompatible_grid",
        "overlap",
        "maximize",
        "nonrepresentable",
    ],
)
def test_unsupported_full_model_declines(mutation):
    model, x = assignment_grid()
    if mutation == "extra_row":
        model.subject_to(x[0][0] == 0)
    elif mutation == "continuous":
        from discopt.modeling.core import VarType

        x[0][0].var_type = VarType.CONTINUOUS
    elif mutation == "fixed":
        x[0][0].ub = 0
    elif mutation == "nonuniform_linear":
        model.minimize(model._objective.expression + x[0][0])
    elif mutation == "missing_edge":
        model.minimize(model._objective.expression - x[0][0] * x[1][0])
    elif mutation == "incompatible_grid":
        model.minimize(model._objective.expression + x[0][1] * x[2][1])
    elif mutation == "overlap":
        model._constraints[0] = x[0][0] + x[1][1] == 1
    elif mutation == "maximize":
        model.maximize(model._objective.expression)
    else:
        model.minimize(model._objective.expression + 2**60)
    assert exact_solve(model) is None


def test_budget_decline_leaves_model_unchanged():
    model, x = assignment_grid()
    roots = (model._objective.expression, tuple(c.body for c in model._constraints))
    start = time.perf_counter()
    assert solve_grid_counts(model, started=start, deadline=start - 1) is None
    assert model._objective.expression is roots[0]
    assert all(c.body is root for c, root in zip(model._constraints, roots[1]))
    assert all(float(v.lb) == 0 and float(v.ub) == 1 for row in x for v in row)


def test_intermediate_scalar_products_obey_coefficient_limit():
    model, _ = assignment_grid()
    objective = model._objective.expression
    for _ in range(600):
        objective = BinaryOp("*", Constant(2), objective)
    model.minimize(objective)
    assert exact_solve(model) is None


def test_shared_additive_dag_is_processed_without_path_expansion():
    model, _ = assignment_grid()
    objective = model._objective.expression
    for _ in range(35):
        objective = BinaryOp("+", objective, objective)
    model.minimize(objective)
    # Recognition does not expand the paths, but the native check of the
    # witness would: publication refuses instead.
    assert exact_solve(model) is None
    model, _ = assignment_grid()
    objective = model._objective.expression
    for _ in range(12):
        objective = BinaryOp("+", objective, objective)
    model.minimize(objective)
    result = exact_solve(model)
    assert result is not None and result.objective == result.bound == 2**13


def test_wide_sum_refuses_before_scheduling_its_children(monkeypatch):
    import discopt.solvers.grid_counts as grids
    from discopt.modeling.core import SumOverExpression

    model, x = assignment_grid()
    monkeypatch.setattr(grids, "_MAX_WORK", 100)
    parser = grids._Quadratic(model._variables, time.perf_counter() + 10)
    with pytest.raises(grids._Decline, match="expression fanout"):
        parser.parse(SumOverExpression([x[0][0]] * 101))
    assert parser.work == 1


def test_public_solve_uses_checked_original_result(monkeypatch):
    monkeypatch.setenv("DISCOPT_GRID_COUNTS", "1")
    # Binary aliases would transform this all-binary grid before the route under test.
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    model, _ = assignment_grid()
    result = model.solve(time_limit=100, deterministic=True, max_nodes=1)
    assert result.algorithm_route == "grid-counts: exact assignment clique proof"
    assert result.status == "optimal" and result.gap_certified and result.bound_valid
    assert result.objective == result.bound == 2
    assert result.solver_stats["grid_counts/solved"] == 1
    assert result.node_count == 0


@pytest.mark.parametrize(
    "options",
    [
        {"node_callback": lambda *a, **kw: None},
        {"cut_callback": lambda *a, **kw: None},
        {"incumbent_callback": lambda *a, **kw: True},
        {"lazy_constraints": lambda *a, **kw: []},
        {"nlp_bb": True},
        {"presolve": False},
        {"nlp_solver": "ipopt"},
    ],
)
def test_callbacks_and_explicit_routes_keep_ordinary_path(monkeypatch, options):
    import discopt.solver as solver
    import discopt.solvers.grid_counts as grids

    monkeypatch.setenv("DISCOPT_GRID_COUNTS", "1")
    # finite-fibers would solve this model before the ordinary route.
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "0")

    def bad_shortcut(*args, **kwargs):
        raise AssertionError("optional presolver must not run")

    def ordinary_path(*args, **kwargs):
        raise RuntimeError("ordinary route reached")

    monkeypatch.setattr(grids, "solve_grid_counts", bad_shortcut)
    monkeypatch.setattr(solver, "_declared_box_tightening", ordinary_path)
    model, _ = assignment_grid()
    with pytest.raises(RuntimeError, match="ordinary route reached"):
        solver.solve_model(model, time_limit=100, **options)


def test_off_switch_does_not_call_recognition(monkeypatch):
    import discopt.solver as solver
    import discopt.solvers.grid_counts as grids

    monkeypatch.setenv("DISCOPT_GRID_COUNTS", "0")
    # finite-fibers would solve this model before the ordinary route.
    monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "0")

    def recognition(*args, **kwargs):
        raise AssertionError("off path entered recognition")

    def ordinary(*args, **kwargs):
        raise RuntimeError("ordinary path")

    monkeypatch.setattr(grids, "solve_grid_counts", recognition)
    monkeypatch.setattr(solver, "_declared_box_tightening", ordinary)
    model, _ = assignment_grid()
    with pytest.raises(RuntimeError, match="ordinary path"):
        solver.solve_model(model)


def test_marker_line_reports_the_gate_once_per_solve(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    # This hook runs first and would print its own refusal line.
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "0")
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    monkeypatch.setenv("DISCOPT_GRID_COUNTS", "1")
    model, _ = assignment_grid()
    model.solve(time_limit=100)
    lines = [
        ln for ln in capfd.readouterr().out.splitlines()
        if ln.startswith("[feature] name=grid-counts ")
    ]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[feature\] name=grid-counts applicable=1 acted=1 seconds=\d+\.\d+", lines[0]
    )


def test_marker_line_says_an_unrecognized_model_is_not_applicable(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    model = Model("small")
    model.continuous("x", lb=0, ub=1)
    assert exact_solve(model) is None
    assert "name=grid-counts applicable=0 acted=0 " in capfd.readouterr().out
