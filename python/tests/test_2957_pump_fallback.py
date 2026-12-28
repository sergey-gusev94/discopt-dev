"""A last iterate can rescue a failed pump without suppressing fractional diving."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import debug, solver
from discopt._relax import primal_heuristics as ph
from discopt.modeling import core
from discopt.solvers import NLPResult, SolveStatus
from discopt.validation.feasibility import declared_variables, verify_point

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


@pytest.mark.parametrize("b", [0, 1])
def test_recentred_source_does_not_certify_a_mapped_iterate(monkeypatch, b):
    # Below half an ulp at c, the offset disappears on return. The row
    # fails for b=0. For b=1 the row holds but the objective changes.
    c, step = 2.0**33, 2.0**-21
    assert c + step == c

    def model(origin):
        m = dm.Model()
        bit = m.binary("b")
        x = m.continuous("x", lb=origin, ub=origin + 2)
        u = 2**21 * (x - origin)
        m.subject_to(u**2 + bit >= 1)
        m.minimize(-(u**2) + 2 * bit)
        return m

    class Checked(Exception):
        pass

    def probe(inner, **kwargs):
        assert inner._recentre_inner
        # A fresh working model need not carry the marker. Only the scope
        # installed by Model.solve identifies the recentred source.
        work = model(0.0)
        x = np.array([b, step])
        assert verify_point(work, x, with_objective=True).objective == 2 * b - 1
        mapped = verify_point(outer, [b, c], with_objective=True)
        if b == 0:
            assert not mapped.ok
        else:
            assert mapped.ok and mapped.objective == 2

        def backend(*args, **kwargs):
            return NLPResult(status=SolveStatus.ITERATION_LIMIT, x=x)

        assert ph.feasibility_pump(work, x, max_rounds=1, backend=backend) is None
        raise Checked

    monkeypatch.setenv("DISCOPT_PUMP_REPAIR", "0")
    monkeypatch.setenv("DISCOPT_RECENTRE", "1")
    monkeypatch.setenv("DISCOPT_RECENTRE_RATIO", "100")
    monkeypatch.setattr(solver, "solve_model", probe)
    outer = model(c)
    with pytest.raises(Checked):
        outer.solve(skip_convex_check=True)


@pytest.mark.parametrize("nlp_bb", [False, True])
@pytest.mark.parametrize(
    "dive_x, expired, best", [(1.0, False, 1.0), (0.5, False, 0.75), (0.5, True, 0.5)]
)
def test_root_dive_and_pump_reserve_compete(monkeypatch, nlp_bb, dive_x, expired, best):
    """Use synthetic projections and stop before the tree imports any nodes."""
    m = _model()
    solve_deadlines = []
    dives = []

    def stage_deadline(outer):
        solve_deadlines.append(outer)
        return outer - 1

    def root(*args, **kwargs):
        return NLPResult(status=SolveStatus.OPTIMAL, x=np.array([0.4, 0.0]), objective=0.0)

    def projection(ev, x0, options):
        return NLPResult(status=SolveStatus.ITERATION_LIMIT, x=np.array([0.0, 0.75]))

    def dive(model, seed, *, evaluator, deadline, **kwargs):
        dives.append(deadline)
        if expired:
            # The pump's grant expires during the dive, before the solve ends.
            monkeypatch.setattr(ph, "_now", lambda: deadline - 1)
        x = np.array([0.0, dive_x])
        return x, evaluator.evaluate_objective(x)

    class AtRoot(Exception):
        pass

    def checkpoint(phase, **kwargs):
        if phase == debug.Checkpoint.BEFORE_IMPORT:
            x, obj = kwargs["tree"].incumbent()
            assert len(dives) == 1 and dives == solve_deadlines
            np.testing.assert_array_equal(x, [0, best])
            assert obj == pytest.approx((1 - best) ** 2 + 0.4**2)
            raise AtRoot
        return False

    monkeypatch.setenv("DISCOPT_PUMP_REPAIR", "0")
    monkeypatch.setattr(solver, "_finder_stage_deadline", stage_deadline)
    monkeypatch.setattr(solver, "_solve_root_node_multistart", root)
    monkeypatch.setattr(solver, "_resolve_heuristic_backend", lambda _: projection)
    monkeypatch.setattr(ph, "integer_local_search", lambda *a, **k: None)
    monkeypatch.setattr(ph, "fractional_diving", dive)
    monkeypatch.setattr(debug, "fire", checkpoint)
    with pytest.raises(AtRoot):
        m.solve(
            nlp_bb=nlp_bb,
            time_limit=60,
            skip_convex_check=True,
            presolve=False,
            obbt_at_root=False,
            mccormick_bounds="none",
            subnlp_enabled=False,
            rens=False,
            max_nodes=1,
        )
