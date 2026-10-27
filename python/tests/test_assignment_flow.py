"""Independent assignment enumeration and original-source publication contracts."""

import itertools
import random
import time
from fractions import Fraction

import pytest
from discopt import Model
from discopt.modeling.core import BinaryOp, Constant, SumOverExpression
from discopt.solvers.assignment_flow import (
    _check_prices,
    _flow,
    _Polynomial,
    _Refusal,
    _Work,
    try_assignment_flow,
)


def model_for(costs, b, *, constant=0):
    model = Model("unrecognized-name")
    columns = [{} for _ in costs]
    for item, row in enumerate(costs):
        for group in row:
            columns[item][group] = model.binary(f"x_{item}_{group}")
        model.subject_to(sum(columns[item].values()) == 1)
    objective = constant + sum(
        cost * columns[i][g] for i, row in enumerate(costs) for g, cost in row.items()
    )
    objective += sum(
        b[g] * columns[i][g] * columns[j][g]
        for i, j in itertools.combinations(range(len(costs)), 2)
        for g in columns[i].keys() & columns[j].keys()
    )
    model.minimize(objective)
    return model, columns


def solve(model):
    return try_assignment_flow(model, deadline=time.perf_counter() + 10)


def enumeration(costs, b):
    best = None
    for assignment in itertools.product(*(tuple(row) for row in costs)):
        counts = [assignment.count(g) for g in range(len(b))]
        value = sum(costs[i][g] for i, g in enumerate(assignment))
        value += sum(v * (k * (k - 1) // 2) for v, k in zip(b, counts))
        best = value if best is None else min(value, best)
    return best


def test_exact_flow_and_compact_prices_against_exhaustive_assignments():
    rng = random.Random(913018)
    for n in range(2, 8):
        for _ in range(15):
            groups = rng.randrange(2, 5)
            costs = [
                {
                    g: Fraction(rng.randrange(-30, 31), 4)
                    for g in rng.sample(range(groups), rng.randrange(1, groups + 1))
                }
                for _ in range(n)
            ]
            b = [Fraction(rng.randrange(5), 2) for _ in range(groups)]
            # Empty latent groups contribute nothing and are omitted by source
            # recognition, so keep the independent kernel inputs in that scope.
            if not all(any(g in row for row in costs) for g in range(groups)):
                continue
            work = _Work(time.perf_counter() + 10)
            assignment, prices = _flow(costs, b, work)
            value, _ = _check_prices(costs, b, assignment, prices, work)
            assert value == enumeration(costs, b)


def test_whole_model_missing_choices_arbitrary_costs_and_binary_squares():
    costs = [{0: 3, 1: -5}, {0: -8, 2: 7}, {1: 4, 2: -3}, {0: 2, 1: -1, 2: -2}]
    b = [2, 4, 3]
    model, columns = model_for(costs, b, constant=7)
    result = solve(model)
    assert result is not None
    assert result.objective == result.bound == 7 + enumeration(costs, b)
    assert result.bound_valid and result.gap_certified and result.node_count == 0
    assert result.bound_source == "exact_search"
    assert all(sum(float(result.x[v.name]) for v in row.values()) == 1 for row in columns)


def test_permuted_scaled_rows_and_tied_group_prices():
    costs = [{0: 0, 1: 0} for _ in range(7)]
    model, _ = model_for(costs, [2, 2])
    model._constraints.reverse()
    for constraint in model._constraints:
        constraint.body = -3 * constraint.body
    result = solve(model)
    assert result is not None and result.objective == 18


def test_singleton_choices_and_isolated_zero_curvature_columns():
    costs = [{0: -1}, {0: 4, 1: -2}, {0: 7, 1: 1, 2: -8}]
    model, _ = model_for(costs, [2, 0, 0])
    result = solve(model)
    assert result is not None and result.objective == enumeration(costs, [2, 0, 0])


@pytest.mark.parametrize(
    "mutation",
    [
        "extra_row",
        "negative_pair",
        "nonuniform_pair",
        "same_item_pair",
        "nonbinary",
        "fixed",
        "builder",
        "nonrepresentable",
    ],
)
def test_source_scope_refusals(mutation):
    model, x = model_for([{0: 0, 1: 0} for _ in range(4)], [2, 2])
    if mutation == "extra_row":
        model.subject_to(x[0][0] == 0)
    elif mutation == "negative_pair":
        model.minimize(model._objective.expression - 3 * x[0][0] * x[1][0])
    elif mutation == "nonuniform_pair":
        model.minimize(model._objective.expression + x[0][0] * x[1][0])
    elif mutation == "same_item_pair":
        model.minimize(model._objective.expression + x[0][0] * x[0][1])
    elif mutation == "nonbinary":
        from discopt.modeling.core import VarType

        x[0][0].var_type = VarType.CONTINUOUS
    elif mutation == "fixed":
        x[0][0].ub = 0
    elif mutation == "builder":
        model._builder_linear_objective = (object(),)
    else:
        model.minimize(model._objective.expression + 2**60)
    assert solve(model) is None


@pytest.mark.parametrize("hidden", ["zero_product", "zero_power", "cycle"])
def test_unsupported_domains_and_cycles_survive_cancellation(hidden):
    model, x = model_for([{0: 0, 1: 0} for _ in range(3)], [1, 1])
    bad = BinaryOp("/", Constant(1), x[0][0])
    if hidden == "cycle":
        bad = BinaryOp("+", Constant(1), Constant(0))
        bad.left = bad
    tail = (
        BinaryOp("*", Constant(0), bad)
        if hidden == "zero_product"
        else BinaryOp("**", bad, Constant(0))
    )
    model.minimize(BinaryOp("+", model._objective.expression, tail))
    assert solve(model) is None


def test_shared_additive_dag_and_source_fanout_limits(monkeypatch):
    import discopt.solvers.assignment_flow as flow

    model, _ = model_for([{0: 0, 1: 0} for _ in range(3)], [1, 1])
    objective = model._objective.expression
    for _ in range(30):
        objective = BinaryOp("+", objective, objective)
    model.minimize(objective)
    result = solve(model)
    assert result is not None and result.objective == 2**30
    monkeypatch.setattr(flow, "_MAX_PENDING", 100)
    parser = _Polynomial(model._variables, _Work(time.perf_counter() + 10))
    with pytest.raises(_Refusal, match="source fanout limit"):
        parser.extract(SumOverExpression([model._variables[0]] * 101))


def test_price_checker_rejects_wrong_assignment_or_prices():
    costs, b = [{0: 0, 1: 8}, {0: 0, 1: 8}], [2, 2]
    work = _Work(time.perf_counter() + 10)
    assignment, prices = _flow(costs, b, work)
    with pytest.raises(RuntimeError, match="price certificate"):
        _check_prices(costs, b, [1, 1], prices, work)
    with pytest.raises(RuntimeError, match="removal price"):
        _check_prices(costs, b, assignment, [Fraction(-1), Fraction(-1)], work)
    with pytest.raises(RuntimeError, match="dimensions"):
        _check_prices(costs, b, assignment[:-1], prices, work)


def test_budget_declines_without_model_mutation():
    model, columns = model_for([{0: 0, 1: 0} for _ in range(4)], [2, 2])
    root = model._objective.expression
    assert try_assignment_flow(model, deadline=time.perf_counter() - 1) is None
    assert model._objective.expression is root
    assert all(float(var.lb) == 0 and float(var.ub) == 1 for row in columns for var in row.values())


def test_public_env_switch_and_exact_source_authority(monkeypatch):
    monkeypatch.setenv("DISCOPT_ASSIGNMENT_FLOW", "1")
    model, _ = model_for([{0: -1, 1: 3}, {0: 2}, {0: 7, 1: -3}], [2, 2])
    result = model.solve(time_limit=100, deterministic=True, max_nodes=1)
    assert result.status == "optimal" and result.objective == result.bound == 0
    assert result.solver_stats["assignment_flow/solved"] == 1


@pytest.mark.parametrize(
    "options",
    [
        {"solver": "bb"},
        {"nlp_bb": True},
        {"nlp_solver": "ipopt"},
        {"node_callback": lambda *a, **kw: None},
        {"cut_callback": lambda *a, **kw: None},
        {"incumbent_callback": lambda *a, **kw: True},
        {"presolve": False},
    ],
)
def test_explicit_routes_preserve_the_ordinary_path(monkeypatch, options):
    import discopt.solver as solver
    import discopt.solvers.assignment_flow as flow

    monkeypatch.setenv("DISCOPT_ASSIGNMENT_FLOW", "1")
    monkeypatch.setattr(flow, "try_assignment_flow", lambda *a, **kw: pytest.fail("route bypass"))

    def ordinary(*args, **kwargs):
        raise RuntimeError("ordinary route")

    monkeypatch.setattr(solver, "_declared_box_tightening", ordinary)
    model, _ = model_for([{0: 0, 1: 0} for _ in range(3)], [2, 2])
    with pytest.raises(RuntimeError, match="ordinary route"):
        solver.solve_model(model, **options)


def test_off_path_does_not_import_optional_method(monkeypatch):
    import sys

    import discopt.solver as solver

    monkeypatch.delenv("DISCOPT_ASSIGNMENT_FLOW", raising=False)
    monkeypatch.setitem(sys.modules, "discopt.solvers.assignment_flow", None)

    def ordinary(*args, **kwargs):
        raise RuntimeError("ordinary route")

    monkeypatch.setattr(solver, "_declared_box_tightening", ordinary)
    model, _ = model_for([{0: 0, 1: 0} for _ in range(3)], [2, 2])
    with pytest.raises(RuntimeError, match="ordinary route"):
        solver.solve_model(model)
