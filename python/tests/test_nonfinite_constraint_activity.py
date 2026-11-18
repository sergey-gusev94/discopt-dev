"""Non-finite activities cannot pass the in-tree gradient-error fallback."""

from types import SimpleNamespace

import numpy as np
import pytest

from discopt import solver
from discopt.solver import _check_constraint_feasibility
from discopt.validation import feasibility


@pytest.fixture(autouse=True)
def enable_activity_guard(monkeypatch):
    monkeypatch.setattr(solver, "_OPTION_ZONOTOPES_AVAILABLE", True)


@pytest.mark.parametrize("activity", [np.nan, np.inf, -np.inf])
def test_nonfinite_activity_refused_before_gradient_fallback(monkeypatch, activity):
    def no_gradient(*args):
        raise AssertionError("non-finite row reached the gradient screen")

    monkeypatch.setattr(feasibility, "screen_jacobian", no_gradient)
    evaluator = SimpleNamespace(n_constraints=1,
        evaluate_constraints=lambda _: np.array([activity]))
    with np.errstate(all="raise"):
        assert not _check_constraint_feasibility(evaluator, [1.0], [-1e20], [0.0])


def test_finite_accepted_residual_keeps_gradient_fallback(monkeypatch):
    calls = []

    def unavailable_gradient(*args):
        calls.append(True)
        raise RuntimeError("gradient unavailable")

    monkeypatch.setattr(feasibility, "screen_jacobian", unavailable_gradient)
    evaluator = SimpleNamespace(n_constraints=1,
        evaluate_constraints=lambda _: np.array([0.5e-4]))
    assert _check_constraint_feasibility(evaluator, [1.0], [-1e20], [0.0])
    assert calls == [True]


def test_switch_off_skips_the_additional_activity_check(monkeypatch):
    monkeypatch.setattr(solver, "_OPTION_ZONOTOPES_AVAILABLE", False)

    def extra_check(*args):
        raise AssertionError("switch-off path performed the activity check")

    monkeypatch.setattr(np, "isfinite", extra_check)
    evaluator = SimpleNamespace(n_constraints=1,
        evaluate_constraints=lambda _: np.array([0.0]))
    assert _check_constraint_feasibility(evaluator, [1.0], [-1e20], [0.0])
