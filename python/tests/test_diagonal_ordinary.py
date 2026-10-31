"""Bounded ordinary calls: one Model.solve per test, <=10s solver budget."""

import hashlib
import json
from pathlib import Path

import discopt.modeling as dm


def seed(offset=0):
    model = dm.Model()
    x = model.integer("x", lb=0, ub=3)
    y = model.integer("y", lb=0, ub=1e15)
    model.subject_to(-4 * x + y <= 0)
    model.minimize((6 * x) * x - 3 * y + offset)
    return model


def solve(model, **kwargs):
    result = model.solve(time_limit=10, threads=1, **kwargs)
    print(
        json.dumps(
            {
                k: getattr(result, k)
                for k in (
                    "status",
                    "objective",
                    "bound",
                    "bound_valid",
                    "gap_certified",
                    "gap",
                    "bound_source",
                    "termination",
                    "algorithm_route",
                    "error",
                    "solver_stats",
                )
            },
            default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x),
        )
    )
    return result


def test_authenticated_reader_to_model():
    path = Path(__file__).parent / "fixtures" / "diagonal_seed.nl"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "bb2f3752861e1bdf7e3d521f93c23c8a3fd522eca2183794d151542cd5ef914b"
    )
    model = dm.from_nl(str(path))
    result = solve(model)
    assert result.status == "optimal", result.error
    assert result.objective == -6
    assert result.bound <= -6 and -6 - result.bound <= 6e-8
    assert result.bound_valid and result.gap_certified
    assert result.algorithm_route == "source-bound:convex-diagonal-native-tree"
    assert [float(v) for v in result.x.values()] == [1.0, 4.0]
    assert result.solver_stats["source_domain"]["ub"] == [3.0, 1e15]
    assert result.solver_stats["exact_projection"]["derived_ub"] == [3.0, 12.0]


def test_offset_and_original_row_slots():
    model = seed(7)
    model.subject_to(model._variables[0] * 0 <= 1)
    result = solve(model)
    assert result.objective == 1 and result.status == "optimal", result.error
    assert result.bound <= 1 and 1 - result.bound < 1e-8
    assert result.solver_stats["backend_source_rows"] == [0, 1]


def test_continuous_numerical_value_and_half_factor():
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x * x - x + 2**-53)
    result = solve(model)
    assert result.status == "optimal", result.error
    assert abs(result.objective - (-0.25 + 2**-53)) < 1e-14
    assert abs(float(result.x["x"]) - 0.5) < 1e-7


def test_constant_contradiction():
    model = seed()
    model.subject_to(0 * model._variables[0] >= 1)
    result = solve(model)
    assert result.status == "infeasible" and result.x is None
    assert not result.bound_valid


def test_cross_term_cannot_gain_global_authority():
    model = dm.Model()
    x = model.integer("x", lb=0, ub=1)
    y = model.integer("y", lb=0, ub=1)
    model.minimize(x * y)
    result = solve(model)
    assert result.status != "optimal" and not result.bound_valid


def test_tiny_nonzero_refuses_backend_instead_of_deletion():
    model = seed()
    x, y = model._variables
    model.minimize(6 * x * x - 3 * y + 2**-54 * x)
    result = solve(model)
    assert result.status == "error" and "tiny nonzero" in result.error
    assert result.bound is None


def test_zero_budget_cannot_publish_proof():
    # One call with an earlier nested owner exercises earliest-deadline reuse.
    import pytest
    from discopt._source_capture import operation

    model = seed()
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model, 0):
            solve(model)


def test_no_nodes_keeps_uncertified_state():
    result = solve(seed(), max_nodes=0)
    assert result.status != "optimal" and result.objective is None
    assert not result.gap_certified and result.bound is None


def test_retained_4000_cancellation_safeguard():
    model = dm.Model()
    x0 = model.continuous("x0", lb=3, ub=6)
    a0, b0 = model.binary("a0"), model.binary("b0")
    x1 = model.continuous("x1", lb=3, ub=6)
    a1, b1 = model.binary("a1"), model.binary("b1")
    model.subject_to(a0 + b0 == 1)
    model.subject_to(x0 == 3 * a0 + 6 * b0)
    model.subject_to(a1 + b1 == 1)
    model.subject_to(x1 == 3 * a1 + 6 * b1)
    model.subject_to(x0 + x1 <= 9)
    shared = float(2**53) * a0
    model.subject_to(((shared + a0) - shared) - a0 == 0)
    model.minimize(6000 / x0 + 12000 / x1)
    result = solve(model)
    assert result.status == "feasible" and result.objective == 4000
    assert result.bound is None and not result.gap_certified
    assert result.solver_stats["original_rows"] == 6


def test_masked_undefined_objective_stays_refused():
    model = dm.Model()
    x = model.continuous("x", lb=-1, ub=-1)
    model.minimize(dm.sign(dm.log(x)))
    result = solve(model)
    assert result.x is None and result.objective is None
    assert result.status != "optimal" and not result.bound_valid
