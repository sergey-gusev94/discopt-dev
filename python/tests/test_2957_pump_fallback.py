"""A last iterate may rescue a failed pump, never displace an ordinary point."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import primal_heuristics as ph
from discopt.modeling import core
from discopt.solvers import NLPResult, SolveStatus
from discopt.validation.feasibility import declared_variables

pytestmark = pytest.mark.unit


def _model():
    m = dm.Model()
    b = m.binary("b")
    x = m.continuous("x", lb=-1.0, ub=1.0)
    m.subject_to(x * x + b >= 0.25)
    m.minimize((x + 2.5 * b - 1) ** 2 + (b - 0.4) ** 2)
    return m


def _pump(m, *results, deadline=None):
    pending = iter(results)

    def backend(ev, x0, options):
        status, x = next(pending)
        return NLPResult(status=status, x=np.array(x), objective=-1000.0)

    return ph.feasibility_pump(
        m, np.array([0.4, 0.0]), max_rounds=len(results), backend=backend, deadline=deadline
    )


def test_keep_verified_iterate_after_unsuccessful_rounds(monkeypatch):
    m = _model()
    monkeypatch.setenv("DISCOPT_PUMP_REPAIR", "0")
    out = _pump(m, (SolveStatus.ITERATION_LIMIT, [1e-8, 0.9959]), (SolveStatus.ERROR, [0, 1]))
    np.testing.assert_array_equal(out, [0, 0.9959])
    assert float(m._variables[0].ub) == 1


def test_expired_deadline_stops_optional_verification(monkeypatch):
    monkeypatch.setenv("DISCOPT_PUMP_REPAIR", "0")
    monkeypatch.setattr(ph, "_now", lambda: 10.0)
    limited = (SolveStatus.ITERATION_LIMIT, [0, 0.75])
    assert _pump(_model(), limited, deadline=10.0) is None


def test_repair_and_later_success_take_priority(monkeypatch):
    m = _model()
    limited = (SolveStatus.ITERATION_LIMIT, [0, 0.9959])
    monkeypatch.setattr(ph, "_repair_to_feasible", lambda *_: np.array([0.0, 1.0]))
    np.testing.assert_array_equal(_pump(m, limited), [0, 1])
    monkeypatch.setattr(ph, "_repair_to_feasible", lambda *_: None)
    np.testing.assert_array_equal(_pump(m, limited, (SolveStatus.OPTIMAL, [0, 0.9])), [0, 0.9])


@pytest.mark.parametrize(
    "x",
    [
        [0, 0],  # violated row
        [1, 0.75],  # feasible for the model but violates the fixing
        [0.2, 0.75],  # rounding alone would hide fractionality
        [0, 1.00005],  # inside the relative box allowance, outside the absolute one
        [0, np.nan],
        [0, np.inf],
        [0, 0.75, 1],
    ],
)
def test_reject_invalid_iterate(monkeypatch, x):
    monkeypatch.setenv("DISCOPT_PUMP_REPAIR", "0")
    assert _pump(_model(), (SolveStatus.ITERATION_LIMIT, x)) is None


def test_check_the_integer_realisation_and_its_objective(monkeypatch):
    monkeypatch.setenv("DISCOPT_PUMP_REPAIR", "0")
    m = _model()
    b, x = m._variables
    m.subject_to(x <= 1e7 * b)
    assert _pump(m, (SolveStatus.ITERATION_LIMIT, [1e-7, 0.75])) is None

    m = _model()
    m.minimize(dm.sqrt(m._variables[1]))
    with np.errstate(invalid="ignore"):
        assert _pump(m, (SolveStatus.ITERATION_LIMIT, [0, -0.75])) is None


@pytest.mark.parametrize("changed", ["rows", "objective", "bounds"])
def test_working_model_cannot_vouch_for_the_declared_model(monkeypatch, changed):
    monkeypatch.setenv("DISCOPT_PUMP_REPAIR", "0")
    m = _model()
    x = m._variables[1]
    if changed == "rows":
        m.subject_to(x >= 0.9)
    elif changed == "objective":
        m.minimize(x + 1)
    else:
        x.ub = np.asarray(0.74995)
    snapshot = ph.cached_evaluator(m), ["b", "x"]
    with core._pump_source_scope(m, snapshot, declared_variables(m), None):
        work = _model()
        assert _pump(work, (SolveStatus.ITERATION_LIMIT, [0, 0.75])) is None
    np.testing.assert_array_equal(_pump(work, (SolveStatus.ITERATION_LIMIT, [0, 0.75])), [0, 0.75])


def test_scoped_maximum_and_failed_snapshot(monkeypatch):
    monkeypatch.setenv("DISCOPT_PUMP_REPAIR", "0")
    m = _model()
    m.maximize(m._variables[1])
    snapshot = ph.cached_evaluator(m), ["b", "x"]
    candidate = (SolveStatus.ITERATION_LIMIT, [0, 0.75])
    with core._pump_source_scope(m, snapshot, declared_variables(m), None):
        with core._pump_source_scope(m, None, None, None):
            assert _pump(m, candidate) is None
        np.testing.assert_array_equal(_pump(m, candidate), [0, 0.75])


def test_check_integrality_even_for_an_unpinned_column(monkeypatch):
    monkeypatch.setenv("DISCOPT_PUMP_REPAIR", "0")
    monkeypatch.setenv("DISCOPT_LIFT_AFFINE_MONOMIALS", "1")
    m = dm.Model()
    b = m.binary("b")
    w = m.integer("w", lb=0, ub=1)
    m._implied_integer_auxes = {"w"}
    m.minimize(b + w)
    assert _pump(m, (SolveStatus.ITERATION_LIMIT, [0, 0.25])) is None
