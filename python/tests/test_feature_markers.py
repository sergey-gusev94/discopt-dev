"""The ``[feature]`` lines print only when the benchmark harness asks for them."""

from __future__ import annotations

import discopt.modeling as dm
import pytest


def _model():
    m = dm.Model()
    m.minimize(m.continuous("x", lb=0, ub=1))
    return m


@pytest.mark.unit
def test_a_normal_solve_prints_no_marker_line(monkeypatch, capfd):
    monkeypatch.delenv("DISCOPT_FEATURE_MARKERS", raising=False)
    _model().solve(time_limit=10)
    assert "[feature]" not in capfd.readouterr().out


@pytest.mark.unit
def test_the_variable_turns_the_marker_lines_on(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    _model().solve(time_limit=10)
    assert "[feature] name=boolean-exact " in capfd.readouterr().out
