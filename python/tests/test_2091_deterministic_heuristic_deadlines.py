"""#2091: the native seed and root multistart take absolute deadlines.

In deterministic mode ``_role2_horizon`` returns a remaining duration. Both sites
read it as a ``time.perf_counter()`` value, so on a machine that had been up longer
than the time limit the deadline was already past and the heuristic did no work.
The result depended on machine uptime.
"""

import dataclasses
import time

import discopt._relax.primal_heuristics as primal
import discopt.modeling as dm
import numpy as np
import pytest
from discopt import solver as S

pytestmark = pytest.mark.smoke


@pytest.fixture(params=[1000.0, 283106.0], ids=["uptime-1000", "uptime-283106"])
def clock(request, monkeypatch):
    monkeypatch.setattr(S.time, "perf_counter", lambda: request.param)
    return request.param


@pytest.fixture
def seed(monkeypatch):
    """Run the seed under given clocks, and return what its candidates saw."""
    tuning = S._tuning()
    token = S._ROLE1_DEADLINE.set(None)
    seen = []

    def candidates(model, lb, ub, n_orig, deadline):
        seen.append(deadline)
        yield np.array([0.5])

    monkeypatch.setattr(S, "_native_kernel_seed_candidates", candidates)

    def run(deterministic, role1=None, outer=None):
        cfg = dataclasses.replace(tuning, deterministic=deterministic)
        monkeypatch.setattr(S, "_tuning", lambda: cfg)
        S._ROLE1_DEADLINE.set(role1)
        m = dm.Model()
        m.minimize(m.continuous("x", lb=0.0, ub=1.0))
        return S._native_kernel_seed(m, np.array([0.0]), np.array([1.0]), 1.0, 0.0, 1, outer), seen

    yield run
    S._ROLE1_DEADLINE.reset(token)


@pytest.mark.parametrize(
    "deterministic,role1,outer,expected",
    [
        (True, 45.0, None, 45.0),  # role 1 replaces the fixed stage cap
        (True, None, None, float("inf")),  # no clock configured
        (True, None, 3.0, 3.0),
        (True, 45.0, 3.0, 3.0),
        (True, 3.0, 45.0, 3.0),
        (False, None, None, S._NATIVE_SEED_HEURISTIC_S),  # normal mode is unchanged
        (False, None, 3.0, 3.0),
    ],
)
def test_seed_receives_an_absolute_deadline(clock, seed, deterministic, role1, outer, expected):
    (value, _), seen = seed(
        deterministic,
        None if role1 is None else clock + role1,
        None if outer is None else clock + outer,
    )
    assert seen == [clock + expected]
    assert value == 0.5


@pytest.mark.parametrize("role1,outer", [(-1.0, None), (0.0, None), (45.0, -1.0)])
def test_expired_seed_clock_starts_no_candidates(clock, seed, role1, outer):
    result, seen = seed(True, clock + role1, None if outer is None else clock + outer)
    assert result == (None, None)
    assert seen == []


def _nonconvex_continuous_model():
    m = dm.Model()
    x = m.continuous("x", lb=-2, ub=2)
    y = m.continuous("y", lb=-2, ub=2)
    m.subject_to(x**2 + y**2 >= 1)
    m.minimize((x - 0.3) * (y + 0.2) + dm.sin(3 * x) * dm.cos(2 * y))
    return m


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("time_limit", [20.0, float("inf")], ids=["clock", "no-clock"])
def test_root_multistart_receives_a_future_deadline(monkeypatch, deterministic, time_limit):
    """Through a real solve: a clock in the past, or a ``min`` with ``None``, skips it."""
    calls = []
    original = primal.continuous_multistart

    def spy(model, *args, deadline=None, **kwargs):
        calls.append(deadline - time.perf_counter())
        return original(model, *args, deadline=deadline, **kwargs)

    monkeypatch.setattr(primal, "continuous_multistart", spy)
    _nonconvex_continuous_model().solve(
        time_limit=time_limit, threads=1, deterministic=deterministic, max_nodes=5
    )
    assert len(calls) == 1
    assert calls[0] > 0.0
    if deterministic and time_limit == float("inf"):
        assert calls[0] == float("inf")
