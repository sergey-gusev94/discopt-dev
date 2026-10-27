"""Original-assignment oracles for a resource-preserving binary frontier."""

import random
import sys
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solvers.count_frontier import (
    _Budget,
    _Decline,
    solve_count_polynomial,
    try_solve_count_frontier,
)


def evaluate(poly, bits):
    return sum(c for mask, c in poly.items() if mask & bits == mask)


def test_signed_resource_dp_against_complete_original_assignments():
    rng = random.Random(64111257)
    for n in range(2, 10):
        for _ in range(35):
            weights = [rng.randint(-3, 3) for _ in range(n)]
            if not any(weights):
                weights[0] = 1
            masks = [mask for mask in range(1 << n) if mask.bit_count() <= 4]
            poly = {mask: rng.randint(-17, 17) for mask in rng.sample(masks, min(20, len(masks)))}
            lower, upper = sorted([rng.randint(-7, 7), rng.randint(-7, 7)])
            candidates = [
                bits
                for bits in range(1 << n)
                if lower <= sum(w for i, w in enumerate(weights) if bits >> i & 1) <= upper
            ]
            answer = solve_count_polynomial(poly, weights, lower, upper)
            if not candidates:
                assert answer is None
            else:
                value, witness, _ = answer
                assert value == min(evaluate(poly, bits) for bits in candidates)
                assert witness in candidates and evaluate(poly, witness) == value


def path(n=64):
    m = dm.Model()
    x = m.binary("x", shape=(n,))
    m.subject_to(sum(x[i] for i in range(n)) == n // 2)
    objective = 128 * sum((x[i] - x[i + 1]) ** 2 for i in range(n - 1))
    objective -= sum((1 + i % 3) * x[i] for i in range(n))
    m.minimize(objective)
    return m


def test_64_bit_path_keeps_the_resource_while_forgetting_bits():
    result = try_solve_count_frontier(path())
    assert result is not None and result.status == "optimal"
    bits = result.x["x"].astype(int)
    assert sum(bits) == 32
    # One boundary costs128; allfields sum<128, so any two boundaries
    # cost more. The two end blocks have fields63 and64 respectively.
    assert result.objective == result.bound == 64
    assert result.gap_certified and result.bound_valid and result.node_count == 0
    assert result.solver_stats["count_frontier/separator"] == 1
    assert np.array_equal(bits, np.r_[np.zeros(32), np.ones(32)])


def test_resource_is_not_just_a_check_of_an_unconstrained_winner():
    m = path(4)
    result = try_solve_count_frontier(m)
    assert result is not None
    assert sum(result.x["x"]) == 2
    # All-one (unconstrained optimum) is infeasible; constrained blockwins.
    assert result.objective == 124


def test_negative_prefix_may_leave_the_final_interval_then_return():
    value, witness, _ = solve_count_polynomial({1: -10, 3: -1}, [-2, 2], 0, 0)
    assert value == -11 and witness == 3


def test_full_64_bit_witness_and_257_signed_total_values():
    weights = [4] * 32 + [-4] * 32
    poly = {1 << i: -1 for i in range(64)}
    value, witness, _ = solve_count_polynomial(poly, weights, 0, 0)
    assert value == -64 and witness == (1 << 64) - 1


def test_original_source_models_against_assignment_enumeration():
    rng = random.Random(113257)
    for _ in range(80):
        n = 6
        m = dm.Model()
        x = m.binary("x", shape=(n,))
        weights = [rng.choice([-3, -1, 1, 2]) for _ in range(n)]
        targetbits = rng.randrange(1 << n)
        target = sum(w for i, w in enumerate(weights) if targetbits >> i & 1)
        m.subject_to(sum(w * x[i] for i, w in enumerate(weights)) == target)
        terms = [
            (rng.randint(-9, 9), rng.sample(range(n), rng.choice([1, 2, 3]))) for _ in range(10)
        ]
        expression = 0
        for c, indices in terms:
            term = c
            for i in indices:
                term *= x[i]
            expression += term
        m.minimize(expression)
        expected = min(
            sum(c for c, indices in terms if all(bits >> i & 1 for i in indices))
            for bits in range(1 << n)
            if sum(w for i, w in enumerate(weights) if bits >> i & 1) == target
        )
        r = try_solve_count_frontier(m)
        # Cancellation may make a generated objective affine; that deliberate
        # scope refusal leaves the ordinary solver responsible for that model.
        if r is not None:
            assert r.objective == r.bound == expected


def test_primitive_integer_row_normalization_and_two_sided_range():
    m = dm.Model()
    x = m.binary("x", shape=(3,))
    m.subject_to(6 * x[0] - 6 * x[1] + 12 * x[2] >= 6)
    m.subject_to(-3 * x[0] + 3 * x[1] - 6 * x[2] >= -6)
    m.maximize(7 * x[0] * x[1] + x[2])
    r = try_solve_count_frontier(m)
    assert r is not None and r.objective == r.bound == 8


@pytest.mark.parametrize("sense", ["min", "max"])
def test_free_objective_carrier_original_replay(sense):
    m = dm.Model()
    x = m.binary("x", shape=(3,))
    z = m.continuous("z", lb=-np.inf, ub=np.inf)
    m.subject_to(sum(x[i] for i in range(3)) == 1)
    f = 2 * x[0] * x[1] - 3 * x[2] + 7
    m.subject_to(f <= z if sense == "min" else f >= z)
    (m.minimize if sense == "min" else m.maximize)(z)
    r = try_solve_count_frontier(m)
    assert r is not None and r.objective == (4 if sense == "min" else 7)


@pytest.mark.parametrize(
    "kind", ["integer", "extra", "fraction", "log", "degree", "builder", "nonzero_rhs", "parameter"]
)
def test_unsupported_original_sources_decline(kind):
    m = dm.Model()
    x = m.integer("x", shape=(2,), lb=0, ub=2) if kind == "integer" else m.binary("x", shape=(2,))
    m.subject_to(x[0] + x[1] == 1)
    objective = x[0] * x[1]
    if kind == "extra":
        m.subject_to(x[0] - x[1] <= 0)
    elif kind == "fraction":
        objective += 0.5 * x[0]
    elif kind == "log":
        objective += 0 * dm.log(x[0])
    elif kind == "degree":
        objective += (x[0] + x[1]) ** 5
    elif kind == "builder":
        m.add_linear_constraints(np.array([[1.0, 1.0]]), x, "<=", np.array([1.0]))
    elif kind == "nonzero_rhs":
        m._constraints[0].rhs = 1
    elif kind == "parameter":
        objective += m.parameter("p", 2) * x[0]
    m.minimize(objective)
    assert try_solve_count_frontier(m) is None


def test_carrier_must_be_unit_free_and_owned_by_one_row():
    for cost, lb in [(2, -np.inf), (1, 0)]:
        m = dm.Model()
        x = m.binary("x", shape=(2,))
        z = m.continuous("z", lb=lb, ub=np.inf)
        m.subject_to(x[0] + x[1] == 1)
        m.subject_to(x[0] * x[1] <= z)
        m.minimize(cost * z)
        assert try_solve_count_frontier(m) is None


def test_nl_roundtrip_explicit_integer_boolean_domain(tmp_path):
    from discopt.modeling import from_nl

    filename = tmp_path / "path.nl"
    path().to_nl(str(filename))
    m = from_nl(str(filename))
    # AMPL encodes nonlinear binary columns as bounded nonlinear integers.
    assert all(v.var_type is dm.VarType.INTEGER for v in m._variables)
    r = try_solve_count_frontier(m)
    assert r is not None and r.objective == 64 and r.node_count == 0


def test_caps_and_deadlines_decline_before_any_result():
    with pytest.raises(_Decline):
        solve_count_polynomial({1: 1}, [257], 0, 257)
    with pytest.raises(_Decline):
        solve_count_polynomial({1: 1}, [1] * 65, 0, 1)
    # Complete13vertex graph has an unaffordable separator in this order.
    poly = {(1 << i) | (1 << j): 1 for i in range(13) for j in range(i + 1, 13)}
    with pytest.raises(_Decline):
        solve_count_polynomial(poly, [1] * 13, 1, 1)
    assert try_solve_count_frontier(path(4), deadline=time.perf_counter() - 1) is None
    with pytest.raises(_Decline):
        solve_count_polynomial({3: 1}, [1, 1], 1, 1, budget=_Budget(work=3_999_999))


def test_deadline_interrupts_an_in_progress_table(monkeypatch):
    import discopt.solvers.count_frontier as feature

    allocations = 0
    full = feature.np.full

    def tracked_full(*args, **kwargs):
        nonlocal allocations
        allocations += 1
        return full(*args, **kwargs)

    monkeypatch.setattr(feature.np, "full", tracked_full)
    monkeypatch.setattr(feature.time, "perf_counter", lambda: 2 if allocations >= 4 else 0)
    with pytest.raises(_Decline, match="deadline"):
        solve_count_polynomial(
            {(1 << i) | (1 << (i + 1)): -1 for i in range(63)},
            [1] * 64,
            32,
            32,
            budget=_Budget(deadline=1),
        )
    assert allocations == 4


def test_hidden_domain_and_cycle_cannot_be_erased_by_zero_power():
    from discopt.modeling.core import BinaryOp, Constant, SumOverExpression

    m = path(4)
    cyclic = BinaryOp("+", Constant(1), Constant(2))
    cyclic.left = cyclic
    m.minimize(BinaryOp("**", cyclic, Constant(0)))
    assert try_solve_count_frontier(m) is None
    m.minimize(SumOverExpression([Constant(0)] * 9000))
    assert try_solve_count_frontier(m) is None


@pytest.mark.parametrize("kind", ["index", "sum"])
def test_undeclared_huge_base_is_refused_before_any_large_allocation(monkeypatch, kind):
    import discopt.solvers.count_frontier as feature
    from discopt.modeling.core import IndexExpression, SumExpression

    foreign = dm.Model().binary("foreign", shape=(1,))
    # The foreign leaf is not part of the declared problem. Its claimed size
    # must never determine this optional recognizer's allocation size.
    foreign._size = 10**12
    foreign._shape = (10**12,)
    original_arange = feature.np.arange

    def bounded_arange(size, *args, **kwargs):
        assert size <= 64
        return original_arange(size, *args, **kwargs)

    monkeypatch.setattr(feature.np, "arange", bounded_arange)
    m = path(4)
    leaf = IndexExpression(foreign, 0) if kind == "index" else SumExpression(foreign)
    m.minimize(leaf)
    assert try_solve_count_frontier(m) is None


@pytest.mark.parametrize(
    "index",
    [
        range(10**9),
        np.broadcast_to(np.array(0), (10**9,)),
        True,
        np.bool_(True),
        slice(None),
        np.array(0),
        [0],
        (0, 1),
    ],
)
def test_advanced_index_syntax_is_refused_before_numpy_indexing(monkeypatch, index):
    import discopt.solvers.count_frontier as feature
    from discopt.modeling.core import IndexExpression

    def allocation_would_be_wrong(*args, **kwargs):
        pytest.fail("source recognition allocated an index array")

    monkeypatch.setattr(feature.np, "arange", allocation_would_be_wrong)
    m = path(4)
    m.minimize(IndexExpression(m._variables[0], index, shape_hint=()))
    assert try_solve_count_frontier(m) is None


def test_full_integer_tuple_and_negative_coordinate_keep_c_order_semantics():
    m = dm.Model()
    x = m.binary("x", shape=(2, 3))
    m.subject_to(dm.sum(x) == 2)
    m.minimize(-3 * x[1, 2] * x[-1, np.int64(-2)])
    r = try_solve_count_frontier(m)
    assert r is not None and r.objective == -3
    assert r.x["x"][1, 2] == r.x["x"][1, 1] == 1


@pytest.mark.parametrize("index", [(2, 0), (0, -4), (True, 0), (0,), (0, 1, 2)])
def test_invalid_multidimensional_scalar_indices_decline(index):
    from discopt.modeling.core import IndexExpression

    m = dm.Model()
    x = m.binary("x", shape=(2, 3))
    m.subject_to(dm.sum(x) == 2)
    m.minimize(IndexExpression(x, index, shape_hint=()))
    assert try_solve_count_frontier(m) is None


@pytest.mark.parametrize("kind", ["large_variable", "large_bound", "mismatched_shape"])
def test_declared_bounds_are_capped_before_flattening(monkeypatch, kind):
    import discopt.solvers.count_frontier as feature

    m = dm.Model()
    x = m.binary("x", shape=(66,) if kind == "large_variable" else (2,))
    m.subject_to(x[0] + x[1] == 1)
    m.minimize(x[0] * x[1])
    if kind == "large_bound":
        x._lb = np.broadcast_to(np.array(0.0), (10**9,))
    elif kind == "mismatched_shape":
        x._lb = np.array([[0.0, 0.0]])

    def allocation_would_be_wrong(*args, **kwargs):
        pytest.fail("source recognition flattened an unadmitted bound")

    monkeypatch.setattr(feature.np, "ravel", allocation_would_be_wrong)
    assert try_solve_count_frontier(m) is None


def test_small_noncontiguous_declared_bounds_remain_supported():
    m = dm.Model()
    x = m.binary("x", shape=(2, 3))
    x.lb = np.zeros((3, 2)).T
    x.ub = np.ones((3, 2)).T
    m.subject_to(dm.sum(x) == 2)
    m.minimize(-x[0, 0] * x[1, 2])
    r = try_solve_count_frontier(m)
    assert r is not None and r.objective == -1


def test_disabled_switch_does_not_import_the_feature(monkeypatch):
    monkeypatch.delenv("DISCOPT_COUNT_FRONTIER", raising=False)
    monkeypatch.setitem(sys.modules, "discopt.solvers.count_frontier", None)
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    assert m.solve(time_limit=60, deterministic=True).status == "optimal"


def test_exact_environment_switch_activates_public_solve(monkeypatch):
    monkeypatch.setenv("DISCOPT_COUNT_FRONTIER", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    r = path(64).solve(time_limit=60, deterministic=True, max_nodes=0)
    assert r.algorithm_route == "count-frontier" and r.objective == 64
    assert r.solver_stats["count_frontier/activated"] == 1


def test_explicit_callback_or_solver_cannot_call_this_route(monkeypatch):
    import discopt.solvers.count_frontier as feature

    monkeypatch.setenv("DISCOPT_COUNT_FRONTIER", "1")

    def unexpected(*args, **kwargs):
        pytest.fail("explicit route/callback was intercepted")

    monkeypatch.setattr(feature, "try_solve_count_frontier", unexpected)
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    m.solve(time_limit=60, deterministic=True, node_callback=lambda *a, **k: None)


@pytest.mark.parametrize(
    "options",
    [
        {"presolve": False},
        {"ipopt_options": {}},
        {"pounce_options": {}},
        {"subnlp_options": {}},
        {"rens": False},
        {"rlt": False},
        {"warm_start": {}},
    ],
)
def test_explicit_route_controls_leave_the_optional_method_unused(monkeypatch, options):
    import discopt.solver as solver
    import discopt.solvers.count_frontier as feature

    monkeypatch.setenv("DISCOPT_COUNT_FRONTIER", "1")

    def unexpected(*args, **kwargs):
        pytest.fail("caller option was silently intercepted")

    monkeypatch.setattr(feature, "try_solve_count_frontier", unexpected)
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    solver.solve_model(m, time_limit=60, deterministic=True, **options)


@pytest.mark.parametrize(
    "options",
    [
        {"milp_backend": "unknown"},
        {"branching_rule": "unknown"},
    ],
)
def test_later_selector_validation_is_not_bypassed(monkeypatch, options):
    import discopt.solver as solver

    monkeypatch.setenv("DISCOPT_COUNT_FRONTIER", "1")
    with pytest.raises(ValueError):
        solver.solve_model(path(4), time_limit=60, deterministic=True, **options)
