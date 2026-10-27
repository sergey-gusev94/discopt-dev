"""Original-mask oracles and source/API contracts for the optional resource proof."""

import random
import time
from fractions import Fraction as Q

import discopt.modeling as dm
import discopt.solver as driver
import pytest
from discopt.modeling.core import BinaryOp, Constant, SumOverExpression, UnaryOp
from discopt.solvers import resource_band as band


def model_for(weights, fees, *, curvature=1, tilt=0, constant=0, capacity=257, maximize=False):
    model = dm.Model()
    variables = [model.binary(f"x{i}") for i in range(len(weights))]
    resource = sum(w * x for w, x in zip(weights, variables))
    model.subject_to(resource <= capacity)
    objective = (
        sum(p * x for p, x in zip(fees, variables))
        + curvature * resource**2
        + tilt * resource
        + constant
    )
    (model.maximize if maximize else model.minimize)(-objective if maximize else objective)
    return model, variables


def solve(model):
    return band.solve_resource_band(
        model, started=time.perf_counter(), deadline=time.perf_counter() + 10
    )


def oracle(weights, fees, curvature, tilt, constant, capacity):
    values = []
    for mask in range(1 << len(weights)):
        resource = sum(w for i, w in enumerate(weights) if mask >> i & 1)
        if resource <= capacity:
            value = sum(Q(p) for i, p in enumerate(fees) if mask >> i & 1)
            value += Q(curvature) * resource * resource + Q(tilt) * resource + Q(constant)
            values.append((value, mask))
    return min(values)


def test_random_original_mask_oracles_with_signed_fees_and_shuffled_groups():
    rng = random.Random(824631)
    accepted = 0
    for _ in range(90):
        counts = [rng.randrange(1, 4) for _ in range(rng.randrange(1, 4))]
        weights, total = [], 0
        for count in counts:
            weight = 1 + total
            weights.extend([weight] * count)
            total += weight * count
        weights += [0]
        rng.shuffle(weights)
        fees = [rng.randrange(-12, 13) for _ in weights]
        curvature, tilt = rng.randrange(1, 10), rng.randrange(-35, 20)
        capacity = rng.randrange(1, total + 1)
        # Weights larger than capacity are deliberately outside this producer.
        if max(weights) > capacity:
            continue
        model, variables = model_for(
            weights, fees, curvature=curvature, tilt=tilt, constant=7, capacity=capacity
        )
        result = solve(model)
        if result is None:  # Wide bands are legitimate source refusals.
            continue
        accepted += 1
        expected, mask = oracle(weights, fees, curvature, tilt, 7, capacity)
        assert result.objective == result.bound == expected
        assert result.bound_valid and result.gap_certified
        assert result.bound_source == "exact_search"
        assert result.solver_stats["resource_band/candidates"] <= 3
        assert sum(int(result.x[x.name]) << i for i, x in enumerate(variables)) == mask
    assert accepted >= 20


def test_one_local_pass_admits_a_source_with_a_wide_global_band():
    weights = [1 << i for i in range(10)]
    fees = [0] * 9 + [10**9]
    model, _ = model_for(weights, fees, tilt=-400, capacity=512)
    result = solve(model)
    assert result.objective == oracle(weights, fees, 1, -400, 0, 512)[0] == -40000
    assert result.solver_stats["resource_band/passes"] == 2
    assert result.solver_stats["resource_band/candidates"] == 1


def test_duplicate_fee_ties_use_original_mask_and_zero_weight_fee_is_retained():
    weights, fees = [3, 1, 3, 1, 9, 9, 0], [5, -1, -2, 4, 1, 3, -7]
    model, variables = model_for(
        weights, fees, curvature=100, tilt=-2800, constant=11, maximize=True
    )
    model.subject_to(sum(variables) <= 6)
    expected, mask = oracle(weights, fees, 100, -2800, 11, 257)
    result = solve(model)
    assert result.objective == result.bound == -expected
    assert sum(int(result.x[x.name]) << i for i, x in enumerate(variables)) == mask
    tied, tied_vars = model_for([1, 1, 3], [-1, -1, 0], curvature=10, tilt=-20)
    tied_result = solve(tied)
    assert [int(tied_result.x[x.name]) for x in tied_vars] == [1, 0, 0]


def test_four_way_flat_resource_minimum_has_no_partial_certificate():
    model, _ = model_for([192, 64, 64], [6, 4, 0], curvature=1 / 4096, tilt=-7 / 64, capacity=320)
    assert solve(model) is None


@pytest.mark.parametrize(
    "sense", ["scaled_upper", "negative_upper", "equality", "fractional_capacity"]
)
def test_exact_capacity_side_scale_constant_and_integral_rounding(sense):
    model, x = model_for([1, 1, 3], [0, 0, 0], tilt=-6, capacity=257)
    r = x[0] + x[1] + 3 * x[2]
    model._constraints.clear()
    if sense == "scaled_upper":
        model.subject_to(0.5 * r + 7 <= 8.5)
    elif sense == "negative_upper":
        model.subject_to(-r >= -3)
    elif sense == "equality":
        model.subject_to(r == 3)
    else:
        model.subject_to(r <= 3.5)
    result = solve(model)
    assert result is not None and result.objective == -9


def test_lower_only_capacity_does_not_create_a_relaxation_upper_bound():
    model, x = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    model._constraints = [x[0] + 2 * x[1] + 4 * x[2] >= 3]
    assert solve(model) is None


def test_extra_row_excluding_relaxed_attainer_declines_without_infeasibility():
    model, x = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    model.subject_to(x[0] == 0)  # Unique relaxed resource3 uses x0=1.
    before = [(id(v), float(v.lb), float(v.ub)) for v in x]
    assert solve(model) is None
    assert before == [(id(v), float(v.lb), float(v.ub)) for v in x]


@pytest.mark.parametrize(
    "damage", ["pair", "non_dense", "fixed", "parameter", "foreign", "builder", "vector"]
)
def test_unsupported_complete_sources_decline(damage):
    model, x = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    if damage == "pair":
        model._objective.expression += x[0] * x[2]
    elif damage == "non_dense":
        model, x = model_for([1, 3, 9], [0, 0, 0], tilt=-6)
    elif damage == "fixed":
        x[0].ub = 0
    elif damage == "parameter":
        model.parameter("not_in_objective", value=1)
    elif damage == "foreign":
        model._objective.expression += dm.Model().binary("foreign")
    elif damage == "builder":
        model._builder_linear_blocks.append(object())
    else:
        model.binary("unused_vector", shape=(2,))
    assert solve(model) is None


@pytest.mark.parametrize("outer", ["multiply_zero", "power_zero"])
def test_undefined_operands_are_not_erased(outer):
    model, x = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    invalid = BinaryOp("/", Constant(1), x[0])
    hidden = (
        BinaryOp("*", Constant(0), invalid)
        if outer == "multiply_zero"
        else BinaryOp("**", invalid, Constant(0))
    )
    model._objective.expression += hidden
    assert solve(model) is None


def test_shared_dag_is_bounded_and_expired_allowance_returns_no_result():
    model, _ = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    expression = model._objective.expression
    for _ in range(80):
        expression = BinaryOp("+", expression, expression)
    model._objective.expression = expression
    result = solve(model)
    assert result is None  # Exact value exceeds binary64 certificate sentinel.
    assert band.solve_resource_band(model, started=0, deadline=0) is None


def test_fanout_is_checked_before_iteration_and_cyclic_sources_decline():
    class Uniterable(list):
        def __iter__(self):
            raise AssertionError("must refuse this fanout before iterating")

    model, _ = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    # Exact list/tuple restriction also refuses arbitrary collection callbacks.
    model._objective.expression = SumOverExpression(Uniterable([Constant(0)] * 1025))
    assert solve(model) is None
    cycle = BinaryOp("+", Constant(0), Constant(1))
    cycle.left = cycle
    model._objective.expression = cycle
    assert solve(model) is None


def test_mutating_a_captured_literal_during_proof_withholds_result(monkeypatch):
    model, _ = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    original = band._band_optimum

    def mutate(*args):
        result = original(*args)
        model._objective.expression = model._objective.expression + 100
        return result

    monkeypatch.setattr(band, "_band_optimum", mutate)
    assert solve(model) is None


@pytest.mark.parametrize("offset", [1e19, -1e19, 1 / 3])
def test_publication_requires_exact_finite_binary64_objective_below_sentinel(offset):
    model, _ = model_for([1, 2, 4], [0, 0, 0], tilt=-6, constant=offset)
    if abs(offset) < 1:
        # 1/3 is represented in the source as an actual division, not rounded literal.
        model._objective.expression += BinaryOp("/", Constant(1), Constant(3)) - offset
    assert solve(model) is None


def test_public_nl_round_trip_and_exact_environment_option(tmp_path, monkeypatch):
    model, _ = model_for([1, 2, 4], [0, 0, 0], curvature=2, tilt=-10, constant=17)
    path = tmp_path / "resource.nl"
    model.to_nl(str(path))
    fresh = dm.from_nl(str(path))
    monkeypatch.setenv("DISCOPT_RESOURCE_BAND", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    result = fresh.solve(time_limit=600, max_nodes=3, threads=1, deterministic=True)
    assert result.algorithm_route.startswith("resource-band:")
    assert result.objective == 5 and result.bound == 5


@pytest.mark.parametrize(
    "options",
    [
        {"presolve": False},
        {"nlp_bb": False},
        {"initial_point": {"x0": 0}},
        {"iteration_callback": lambda *a: None},
        {"node_callback": lambda *a: None},
        {"warm_start": {"bad": 1}},
        {"subnlp_backend": "ipopt"},
        {"subnlp_options": {"max_iter": 1}},
        {"subnlp_frequency": 1},
        {"skip_convex_check": True},
        {"root_cut_rounds": 3},
    ],
)
def test_explicit_engine_and_callback_contracts_are_not_bypassed(options, monkeypatch):
    model, _ = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    monkeypatch.setenv("DISCOPT_RESOURCE_BAND", "1")

    def forbidden(*a, **k):
        raise AssertionError("requested options must bypass optional proof")

    monkeypatch.setattr(band, "solve_resource_band", forbidden)

    # Stop immediately after the optional hook, avoiding any downstream search.
    class PastHook(Exception):
        pass

    monkeypatch.setattr(
        driver, "_declared_box_tightening", lambda *a, **k: (_ for _ in ()).throw(PastHook())
    )
    with pytest.raises(PastHook):
        driver.solve_model(model, time_limit=600, **options)


def test_invalid_ordinary_options_still_raise_before_proof(monkeypatch):
    model, _ = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    monkeypatch.setenv("DISCOPT_RESOURCE_BAND", "1")
    with pytest.raises(ValueError, match="branching_rule"):
        model.solve(branching_rule="invalid")
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "invalid")
    with pytest.raises(ValueError):
        model.solve()


def test_disabled_switch_does_not_call_the_module(monkeypatch):
    model, _ = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    monkeypatch.setenv("DISCOPT_RESOURCE_BAND", "0")
    monkeypatch.setattr(
        band, "solve_resource_band", lambda *a, **k: pytest.fail("disabled proof ran")
    )

    class PastHook(Exception):
        pass

    monkeypatch.setattr(
        driver, "_declared_box_tightening", lambda *a, **k: (_ for _ in ()).throw(PastHook())
    )
    with pytest.raises(PastHook):
        driver.solve_model(model, time_limit=600)


def test_source_bit_work_and_node_allowances_decline_without_answer(monkeypatch):
    model, _ = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    model._objective.expression += Constant(float.fromhex("0x1p+700"))
    assert solve(model) is None
    reader = band._Reader([], time.perf_counter() + 10)
    reader.work = 200_000
    with pytest.raises(band._Decline):
        reader.step()
    expression = Constant(0)
    for _ in range(4100):
        expression = BinaryOp("+", expression, Constant(0))
    model._objective.expression = expression
    assert solve(model) is None


def test_role2_allowance_uses_deterministic_whole_solve_deadline(monkeypatch):
    model, _ = model_for([1, 2, 4], [0, 0, 0], tilt=-6)
    monkeypatch.setenv("DISCOPT_RESOURCE_BAND", "1")
    observed = []

    def inspect(model, *, started, deadline):
        observed.append((started, deadline))
        return None

    monkeypatch.setattr(band, "solve_resource_band", inspect)

    class PastHook(Exception):
        pass

    monkeypatch.setattr(
        driver, "_declared_box_tightening", lambda *a, **k: (_ for _ in ()).throw(PastHook())
    )
    with pytest.raises(PastHook):
        driver.solve_model(model, time_limit=600, deterministic=True)
    assert len(observed) == 1
    started, deadline = observed[0]
    assert deadline == started + 600


@pytest.mark.parametrize("outer", ["direct", "multiply_zero", "power_zero"])
def test_unsupported_unary_opcode_is_not_given_invented_semantics(outer):
    model, x = model_for([1, 2, 4], [0, 0, 0])
    invalid = UnaryOp("-", 6 * (x[0] + 2 * x[1] + 4 * x[2]))
    if outer == "multiply_zero":
        invalid = BinaryOp("*", Constant(0), invalid)
    elif outer == "power_zero":
        invalid = BinaryOp("**", invalid, Constant(0))
    model._objective.expression += invalid
    assert solve(model) is None


def test_total_source_edge_cap_precedes_shared_dag_stack_expansion():
    expression = Constant(0)
    for _ in range(100):
        expression = SumOverExpression([expression] * 256)
    reader = band._Reader([], time.perf_counter() + 10)
    with pytest.raises(band._Decline, match="source edge allowance"):
        reader.polynomial(expression)


def test_a_declined_capacity_direction_does_not_hide_the_next_checked_direction():
    model, x = model_for([1, 2], [0, 0], tilt=-6)
    model._constraints.insert(0, x[0] + 3 * x[1] <= 257)  # Non-dense alternative.
    result = solve(model)
    assert result is not None and result.objective == -9
