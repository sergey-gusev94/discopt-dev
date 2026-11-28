"""#1917 -- a POUNCE node wave runs with pounce's tape evaluation serial.

Inside ``pounce.solve_nlp_batch`` a large tape (Jacobian >= 4096 nonzeros) is
evaluated with a nested Rayon ``par_iter`` that holds the GIL and the shared
``NlProblem``'s ``RefCell`` borrow; a worker waiting in it steals another wave
instance, whose callback reaches the borrowed tape: ``RefCell already
borrowed``, status -199, the node sentinel. On the syngas hull tape 13 of a
48-instance wave were lost that way. The collision needs a Rayon steal and is
not deterministic, so these tests pin the mechanism that removes it: every
``solve_nlp_batch`` call sees ``POUNCE_NL_PARALLEL_EVAL=0`` (serial and parallel
walks are bit-identical in pounce, so no number changes), the variable is gone
again afterwards, and a value the user set is left alone.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
from discopt import solver as S

pytestmark = pytest.mark.smoke

ENV = "POUNCE_NL_PARALLEL_EVAL"


def _recording_batch(seen):
    def solve_nlp_batch(problems, x0s, options, **kw):
        seen.append(os.environ.get(ENV))
        return [(np.asarray(x0, dtype=np.float64), {"status": 0}) for x0 in x0s]

    return solve_nlp_batch


def _run(seen, n=3):
    problems = [object()] * n
    x0s = [np.zeros(2)] * n
    out = S._solve_nlp_batch_by_deadline(
        _recording_batch(seen),
        problems,
        x0s,
        {"max_wall_time": 5.0},
        time.perf_counter() + 60.0,
    )
    assert len(out) == n


def test_wave_runs_with_serial_tape_eval(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    seen = []
    _run(seen)
    assert seen, "solve_nlp_batch was never called"
    assert all(v == "0" for v in seen), seen
    assert ENV not in os.environ, "the wave leaked the setting past its end"


def test_wave_restores_env_when_the_batch_raises(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)

    def boom(problems, x0s, options, **kw):
        assert os.environ.get(ENV) == "0"
        raise RuntimeError("wave failed")

    with pytest.raises(RuntimeError, match="wave failed"):
        S._solve_nlp_batch_by_deadline(
            boom, [object()], [np.zeros(2)], {"max_wall_time": 5.0}, time.perf_counter() + 60.0
        )
    assert ENV not in os.environ


@pytest.mark.parametrize("user_value", ["1", "0"])
def test_user_setting_is_left_alone(monkeypatch, user_value):
    monkeypatch.setenv(ENV, user_value)
    seen = []
    _run(seen)
    assert seen and all(v == user_value for v in seen), seen
    assert os.environ.get(ENV) == user_value


def test_overlapping_waves_keep_the_setting_until_the_last_exits(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    a, b = S._serial_tape_eval_in_wave(), S._serial_tape_eval_in_wave()
    a.__enter__()
    b.__enter__()
    a.__exit__(None, None, None)
    assert os.environ.get(ENV) == "0", "B lost the setting while still active"
    b.__exit__(None, None, None)
    assert ENV not in os.environ


def test_overlapping_waves_leave_the_users_setting_alone(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    a, b = S._serial_tape_eval_in_wave(), S._serial_tape_eval_in_wave()
    a.__enter__()
    b.__enter__()
    assert os.environ.get(ENV) == "1"
    a.__exit__(None, None, None)
    b.__exit__(None, None, None)
    assert os.environ.get(ENV) == "1"


def test_a_raising_wave_inside_another_keeps_the_outer_setting(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    with S._serial_tape_eval_in_wave():
        with pytest.raises(RuntimeError):
            with S._serial_tape_eval_in_wave():
                raise RuntimeError("wave failed")
        assert os.environ.get(ENV) == "0"
    assert ENV not in os.environ


def test_a_wave_whose_write_fails_leaves_no_count_and_the_next_restores(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    real_putenv = os.putenv

    def failing(key, value):
        monkeypatch.setattr(os, "putenv", real_putenv)
        raise OSError("putenv failed")

    monkeypatch.setattr(os, "putenv", failing)
    with pytest.raises(OSError, match="putenv failed"):
        with S._serial_tape_eval_in_wave():
            pytest.fail("the wave ran without its setting")
    assert ENV not in os.environ
    # The next wave sets the variable and removes it again on exit.
    seen = []
    _run(seen)
    assert seen and all(v == "0" for v in seen), seen
    assert ENV not in os.environ


def test_a_failed_removal_is_retried_by_the_next_wave(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    real_unsetenv = os.unsetenv

    def failing(key):
        monkeypatch.setattr(os, "unsetenv", real_unsetenv)
        raise OSError("unsetenv failed")

    monkeypatch.setattr(os, "unsetenv", failing)
    with pytest.raises(OSError, match="unsetenv failed"):
        with S._serial_tape_eval_in_wave():
            pass
    # The value left behind is still ours, not the user's: the next wave removes it.
    seen = []
    _run(seen)
    assert seen and all(v == "0" for v in seen), seen
    assert ENV not in os.environ


def _fail_one_removal(monkeypatch):
    real_unsetenv = os.unsetenv

    def failing(key):
        monkeypatch.setattr(os, "unsetenv", real_unsetenv)
        raise OSError("unsetenv failed")

    monkeypatch.setattr(os, "unsetenv", failing)
    with pytest.raises(OSError, match="unsetenv failed"):
        with S._serial_tape_eval_in_wave():
            pass
    assert os.environ.get(ENV) == "0"


def test_a_value_replaced_after_a_failed_removal_is_the_users(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    _fail_one_removal(monkeypatch)
    try:
        os.environ[ENV] = "1"
        seen = []
        _run(seen)
        assert seen and all(v == "1" for v in seen), seen
        assert os.environ.get(ENV) == "1"
    finally:
        os.environ.pop(ENV, None)


def test_a_value_cleared_after_a_failed_removal_gets_the_serial_setting(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    _fail_one_removal(monkeypatch)
    del os.environ[ENV]
    seen = []
    _run(seen)
    assert seen and all(v == "0" for v in seen), seen
    assert ENV not in os.environ
