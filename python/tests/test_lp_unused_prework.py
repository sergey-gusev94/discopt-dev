"""The optional LP shortcut removes unused seeds and preserves the LP input."""

from __future__ import annotations

import inspect

import discopt.modeling as dm
import discopt.qubo_primal as qubo_primal
import numpy as np
import pytest
from discopt import SolverTuning
from discopt._relax import primal_heuristics
from discopt.solvers import lp_milp_highs


def _lp():
    model = dm.Model("lp_unused_prework")
    x = model.continuous("x", shape=2, lb=0, ub=10)
    model.minimize(7 - 3 * x[0] - 2 * x[1])
    model.subject_to(x[0] + x[1] <= 4)
    model.subject_to(x[0] + 3 * x[1] <= 6)
    return model


@pytest.fixture
def seed_calls(monkeypatch):
    """Observe actual seed work; keep the original trivial feasibility test."""
    monkeypatch.setenv("DISCOPT_QUBO_PRIMAL", "1")
    monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL", "1")
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "highs")
    calls = {"qubo": 0, "trivial": 0}
    check = primal_heuristics._check_constraint_feasibility

    def qubo(*args, **kwargs):
        calls["qubo"] += 1
        return None

    def trivial(*args, **kwargs):
        calls["trivial"] += 1
        return check(*args, **kwargs)

    monkeypatch.setattr(qubo_primal, "qubo_local_search", qubo)
    monkeypatch.setattr(primal_heuristics, "_check_constraint_feasibility", trivial)
    return calls


def test_switch_is_off_by_default_and_explicit_tuning_wins(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_UNUSED_PREWORK", raising=False)
    assert not SolverTuning().lp_unused_prework
    monkeypatch.setenv("DISCOPT_LP_UNUSED_PREWORK", "1")
    assert SolverTuning().lp_unused_prework
    assert not SolverTuning(lp_unused_prework=False).lp_unused_prework
    monkeypatch.setenv("DISCOPT_LP_UNUSED_PREWORK", "0")
    assert not SolverTuning().lp_unused_prework
    assert SolverTuning(lp_unused_prework=True).lp_unused_prework


def test_new_switch_preserves_existing_positional_tuning_parameters():
    parameters = inspect.signature(SolverTuning).parameters
    assert parameters["lp_unused_prework"].kind is inspect.Parameter.KEYWORD_ONLY
    names = list(parameters)
    assert names.index("lp_cold_dual_start") == names.index("lp_row_logicals") + 1


@pytest.mark.parametrize("enabled", [False, True])
def test_lp_skips_seed_work_only_when_enabled(enabled, seed_calls):
    result = _lp().solve(time_limit=60, tuning=SolverTuning(lp_unused_prework=enabled))
    assert result.status == "optimal" and result.gap_certified
    assert result.objective == pytest.approx(-5)
    assert result.algorithm_route.startswith("highs-lp:")
    if enabled:
        assert seed_calls == {"qubo": 0, "trivial": 0}
    else:
        assert seed_calls["qubo"] == 1 and seed_calls["trivial"] > 0


def test_on_and_off_pass_identical_standard_form_and_preserve_callback_warning(
    monkeypatch, seed_calls
):
    payloads = []
    solve = lp_milp_highs.solve_lp_std

    def record(sf, **kwargs):
        payloads.append(
            {
                "c": sf.c.copy(),
                "A_data": sf.A.data.copy(),
                "A_indices": sf.A.indices.copy(),
                "A_indptr": sf.A.indptr.copy(),
                "A_shape": sf.A.shape,
                "b": sf.b.copy(),
                "xl": sf.xl.copy(),
                "xu": sf.xu.copy(),
                "int_idx": sf.int_idx.copy(),
                "obj_const": sf.obj_const,
            }
        )
        return solve(sf, **kwargs)

    monkeypatch.setattr(lp_milp_highs, "solve_lp_std", record)
    callback_calls = []
    results = []
    for enabled in (False, True):
        with pytest.warns(UserWarning, match="node_callback not called"):
            results.append(
                _lp().solve(
                    time_limit=60,
                    node_callback=lambda *args: callback_calls.append(args),
                    tuning=SolverTuning(lp_unused_prework=enabled),
                )
            )
    assert callback_calls == []
    assert len(payloads) == 2
    for name in payloads[0]:
        np.testing.assert_array_equal(payloads[0][name], payloads[1][name], err_msg=name)
    for result in results:
        assert result.status == "optimal" and result.gap_certified
        assert result.objective == pytest.approx(-5)
        np.testing.assert_allclose(result.x["x"], [4, 0])
    assert results[0].bound == results[1].bound


def test_native_lp_retains_seed_work(seed_calls):
    result = _lp().solve(
        time_limit=60,
        milp_backend="native",
        tuning=SolverTuning(lp_unused_prework=True),
    )
    assert result.status == "optimal"
    assert result.objective == pytest.approx(-5)
    assert seed_calls["qubo"] == 1 and seed_calls["trivial"] > 0


def test_quadratic_route_retains_seed_work(seed_calls):
    model = dm.Model("quadratic")
    x = model.continuous("x", shape=2, lb=0, ub=10)
    model.minimize((x[0] - 1) ** 2 + (x[1] - 2) ** 2)
    model.subject_to(x[0] + x[1] <= 4)
    result = model.solve(time_limit=60, tuning=SolverTuning(lp_unused_prework=True))
    assert result.status == "optimal"
    assert result.objective == pytest.approx(0, abs=1e-7)
    assert seed_calls["qubo"] == 1 and seed_calls["trivial"] > 0


def test_feasibility_callback_lp_retains_seed_work(seed_calls):
    callback_calls = []

    def accept(*args):
        callback_calls.append(args)
        return True

    result = _lp().solve(
        time_limit=60,
        max_nodes=20,
        incumbent_callback=accept,
        tuning=SolverTuning(lp_unused_prework=True, deterministic=True),
    )
    assert result.objective == pytest.approx(-5, abs=1e-5)
    assert callback_calls
    assert seed_calls["qubo"] == 1 and seed_calls["trivial"] > 0
