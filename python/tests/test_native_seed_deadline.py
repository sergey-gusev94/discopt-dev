"""Native seed deadlines are absolute clocks, including in deterministic mode."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from discopt import Model
from discopt import solver as S


@pytest.fixture(params=[1000.0, 283106.0], ids=["offset-1000", "offset-283106"])
def clock(request, monkeypatch):
    now = [request.param]
    monkeypatch.setattr(S.time, "perf_counter", lambda: now[0])
    return now


@pytest.fixture
def seed_context(monkeypatch):
    original = S._tuning()
    token = S._ROLE1_DEADLINE.set(None)

    def configure(deterministic, deadline):
        monkeypatch.setattr(
            S, "_tuning", lambda: dataclasses.replace(original, deterministic=deterministic)
        )
        S._ROLE1_DEADLINE.set(deadline)

    yield configure
    S._ROLE1_DEADLINE.reset(token)


def _seed(outer_deadline=None):
    m = Model()
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.minimize(x)
    return S._native_kernel_seed(m, np.array([0.0]), np.array([1.0]), 1.0, 0.0, 1, outer_deadline)


@pytest.mark.parametrize(
    "deterministic,role1_delta,outer_delta,expected_delta",
    [
        (True, 45.0, None, 45.0),  # role 1 replaces the fixed 12-second stage cap
        (True, None, None, float("inf")),  # no configured clock
        (True, None, 3.0, 3.0),  # an explicit outer clock still applies
        (True, 45.0, 3.0, 3.0),
        (True, 3.0, 45.0, 3.0),
        (False, None, None, 12.0),  # normal mode keeps the fixed stage cap
        (False, None, 3.0, 3.0),
        (False, None, 45.0, 12.0),
    ],
)
def test_seed_passes_absolute_deadline_to_candidates(
    monkeypatch, clock, seed_context, deterministic, role1_delta, outer_delta, expected_delta
):
    start = clock[0]
    seed_context(deterministic, None if role1_delta is None else start + role1_delta)
    seen = []

    def candidates(model, lb, ub, n_orig, deadline):
        seen.append(deadline)
        yield np.array([0.5])

    monkeypatch.setattr(S, "_native_kernel_seed_candidates", candidates)
    value, point = _seed(None if outer_delta is None else start + outer_delta)
    assert seen == [start + expected_delta]
    assert value == 0.5  # candidate actually reached the unchanged verifier
    np.testing.assert_array_equal(point, [0.5])


@pytest.mark.parametrize(
    "deterministic,role1_delta,outer_delta",
    [(True, -1.0, None), (True, 0.0, None), (True, 45.0, -1.0), (False, None, -1.0)],
)
def test_expired_seed_clock_does_not_start_candidates(
    monkeypatch, clock, seed_context, deterministic, role1_delta, outer_delta
):
    start = clock[0]
    seed_context(deterministic, None if role1_delta is None else start + role1_delta)

    def must_not_run(*args, **kwargs):
        pytest.fail("seed candidates started after the deadline")

    monkeypatch.setattr(S, "_native_kernel_seed_candidates", must_not_run)
    assert _seed(None if outer_delta is None else start + outer_delta) == (None, None)


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("outer_delta", [None, 0.125])
def test_real_candidates_stop_at_user_clock(
    monkeypatch, clock, seed_context, deterministic, outer_delta
):
    """The real generator budgets its NLP and starts no later stage at expiry."""
    start = clock[0]
    role1 = start + 0.25
    outer = role1 if outer_delta is None else start + outer_delta
    seed_context(deterministic, role1)
    seen = []

    def backend(evaluator, x0, *, options):
        seen.append(options["max_wall_time"])
        clock[0] = outer
        return SimpleNamespace(x=x0)

    def must_not_run(*args, **kwargs):
        pytest.fail("seed started more NLP work at the user's deadline")

    import discopt._relax.primal_heuristics as primal
    import discopt.solvers.nlp_backend as nlp

    monkeypatch.setattr(S, "_make_evaluator", lambda model: object())
    monkeypatch.setattr(nlp, "get_nlp_solver", lambda name: backend)
    monkeypatch.setattr(primal, "subnlp", must_not_run)
    monkeypatch.setattr(primal, "continuous_multistart", must_not_run)
    assert _seed(outer) == (None, None)
    assert seen == [outer - start]
    assert clock[0] <= role1
