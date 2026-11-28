"""Certificate, numerical boundary, result provenance and import-time off contract."""

import functools
import inspect
import json
import os
import re
import subprocess
import sys
import time
import tracemalloc
from fractions import Fraction as Q

import numpy as np
import pytest
from discopt import Model
from discopt._relax.pedigree_lifting import (
    Refuse,
    facets,
    final_check,
    plan,
    prepare,
)


@pytest.fixture(autouse=True)
def _paid_route(monkeypatch):
    # These tests cover the paid result; test_pedigree_grid.py covers the
    # objective-grid certificate that DISCOPT_PEDIGREE_GRID=1 adds on top.
    monkeypatch.setenv("DISCOPT_PEDIGREE_GRID", "0")


@pytest.fixture
def fresh_highs_scheduler():
    """Start these in-process solves with no HiGHS thread scheduler.

    HiGHS owns one process-wide scheduler, and the adapter refuses one that
    another test on the same worker started with more threads (see
    test_incompatible_backend_scheduler_refuses_without_resetting_it). These
    tests check other refusals, so they begin from a reset scheduler.
    """
    import highspy

    highspy.Highs.resetGlobalScheduler(True)


def _run_step(original, *args, **kwargs):
    result, args, kwargs = prepare(inspect.signature(original), args, kwargs)
    return original(*args, **kwargs) if result is None else result


def family():
    m = Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    m.minimize(-x[0] + x[1])
    m.subject_to(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[0] * x[2] + x[1] * x[2] <= 1)
    m.subject_to(x[0] + x[1] + x[2] == 1)
    return m


def test_joint_hull_at_all_integer_states():
    for n in range(1, 9):
        for selected in (False, True):
            fs = facets(selected, n)
            for x in range(2 if selected else 1):
                for k in range(n + 1):
                    assert max(a * x + b * k - c for a, b, c in fs) == (2 * x + k) ** 2


def test_near_tolerance_extension_and_exact_projection():
    p = plan(family(), time.perf_counter() + 10)
    assert float(p.delta) == pytest.approx(28e-6)
    y = [Q(1) + Q(1, 10**6), -Q(1, 10**6), Q(0)]
    # Choose epigraph minima for both founders; all exported rows hold exactly.
    ext = y + [max(a * y[f] + b * y[2] - c for a, b, c in facets(True, 1)) for f in range(2)]
    for row, side, _ in p.rows[:5]:
        assert sum(v * ext[i] for i, v in row.items()) <= side
    assert sum(v * ext[i] for i, v in p.rows[4][0].items()) <= p.rows[4][1]


def test_refusals():
    m = family()
    # A side arbitrarily below the next lattice level cannot be certified.
    m._constraints[0].body = m._constraints[0].body + 1e-11
    with pytest.raises(Refuse, match="parity margin"):
        plan(m, time.perf_counter() + 10)
    m = family()
    m._constraints[0].body = m._constraints[0].body + 0.01 * m._variables[0] * m._variables[1]
    with pytest.raises(Refuse, match="quarter grid"):
        plan(m, time.perf_counter() + 10)
    with pytest.raises(Refuse, match="budget"):
        plan(family(), time.perf_counter() - 1)


@pytest.mark.parametrize("drift", [-2e-7, 2e-7])
@pytest.mark.parametrize("maximize", [False, True])
def test_final_bound_uses_actual_drift_both_senses(drift, maximize):
    p = plan(family(), time.perf_counter() + 10)
    p.maximize = maximize
    z = 1.0 if maximize else -1.0
    raw = np.array([1.0, 0.0, 0.0, 4.0, 0.0, z + drift])
    r, obj, lower, error, allowance = final_check(p, raw, z + drift, z - 0.1, 1e-6)
    assert obj == Q(z)
    assert lower <= obj - error - Q(1e-6) - allowance
    assert list(r) == [1, 0, 0]
    # Earlier invalid incumbents are irrelevant to this pure final-state check.
    bad = raw.copy()
    bad[:3] = [1, 1, 1]
    with pytest.raises(Refuse, match="original row"):
        final_check(p, bad, z + drift, z - 0.1, 1e-6)
    assert final_check(p, raw, z + drift, z - 0.1, 1e-6)[1] == obj


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("suboptimal", [False, True])
def test_corrected_minimum_retains_both_bounds(maximize, suboptimal):
    from discopt.solvers._gap import reported_gap

    m = family()
    x0, x1, _ = m._variables
    if maximize:
        m.maximize(1000 + x0 - x1)
    else:
        m.minimize(-1000 - x0 + x1)
    p = plan(m, time.perf_counter() + 10)
    # The child-only incumbent is feasible but one unit worse than the optimum.
    raw = np.array([0, 0, 1, 1, 1, -1000.0] if suboptimal else [1, 0, 0, 4, 0, -1001.0])
    backend_bound = -1001.0
    _, z, lower, error, allowance = final_check(p, raw, raw[-1], backend_bound, 1e-6)
    # The binaries' costs (1 each) and the constant 1000 move the bound by
    # (1 - 1e-5)*bound + 1e-5*const - ..., about 1e-5*1 plus evaluation error.
    assert 0 < allowance < Q(1, 10**4)
    if suboptimal:
        assert z == -1000
        assert lower == Q(-1001) - allowance  # The backend bound, below the incumbent.
        assert reported_gap(float(z), float(lower)) > 1e-4
        assert z - lower > Q(1e-6)
    else:
        assert z == -1001
        assert lower == z - error - Q(1e-6) - allowance < Q(backend_bound)


def test_missing_bound_wrong_incumbent_and_uncertain_original_refuse():
    p = plan(family(), time.perf_counter() + 10)
    raw = np.array([1.0, 0.0, 0.0, 4.0, 0.0, -1.0])
    with pytest.raises(Refuse):
        final_check(p, raw, -1, None, 1e-6)
    with pytest.raises(Refuse, match="cutoff incumbent"):
        final_check(p, raw, -2, -3, 1e-6)
    with pytest.raises(Refuse, match="sentinel"):
        final_check(p, raw, -1, 1e20, 1e-6)
    with pytest.raises(Refuse, match="above incumbent"):
        final_check(p, raw, -1, 0, 1e-6)
    p.original_rows.append(({(0,): Q(1)}, Q(1) - Q(1, 10**12), "<="))
    with pytest.raises(Refuse, match="exactly"):
        final_check(p, raw, -1, -2, 1e-6)


def test_remaining_time_fallback_and_no_mutation(monkeypatch):
    import discopt._relax.pedigree_lifting as feature

    m = family()
    constraints, variables = list(m._constraints), list(m._variables)
    received = []

    def original(model, time_limit=10.0):
        received.append(time_limit)
        return "fallback"

    def fail(*args):
        time.sleep(0.01)
        raise Refuse("invalid final rounding")

    monkeypatch.setattr(feature, "attempt", fail)
    assert _run_step(original, m, time_limit=10) == "fallback"
    assert 0 < received[0] < 9.995
    assert all(a is b for a, b in zip(m._constraints, constraints))
    assert all(a is b for a, b in zip(m._variables, variables))


def _fresh_attempt(options, conflict=False):
    # HiGHS owns one process-wide thread scheduler. The adapter requests one
    # thread and refuses an incompatible existing scheduler, without resetting
    # other users' state. Test the fresh solve in its promised fresh context.
    script = (
        "import json,time,highspy\n"
        "from discopt import Model\n"
        "from discopt._relax.pedigree_lifting import plan,attempt,Refuse\n"
        + inspect.getsource(family)
        + "\nm=family();t=time.perf_counter();p=plan(m,t+10)\n"
    )
    if conflict:
        script += (
            "h=highspy.Highs();h.setOptionValue('output_flag',False);"
            "h.setOptionValue('threads',2);h.addVar(0,1);h.run()\n"
        )
    script += (
        "try:\n"
        f" r=attempt(m,p,{options!r},t+10)\n"
        " print(json.dumps(dict(status=r.status,objective=r.objective,bound=r.bound,"
        "gap=r.gap,certified=r.gap_certified)))\n"
        "except Refuse as exc:\n"
        " print(json.dumps(dict(refused=str(exc))))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], text=True, capture_output=True, check=True, timeout=30
    )
    return json.loads(out.stdout.splitlines()[-1])


def test_live_fresh_backend_checked_result():
    import highspy

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    r = _fresh_attempt({})
    assert r["objective"] == -1
    assert r["bound"] <= -1
    assert r["status"] in ("optimal", "feasible")


def test_zero_requested_gap_is_not_replaced_by_default():
    import highspy

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    r = _fresh_attempt({"gap_tolerance": 0.0, "abs_gap_tolerance": 0.0})
    assert r["status"] == "feasible"
    assert r["gap"] > 0
    assert not r["certified"]


def test_incompatible_backend_scheduler_refuses_without_resetting_it():
    import highspy

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    assert _fresh_attempt({}, conflict=True) == {"refused": "backend error"}


def test_remaining_affine_rows_have_an_independent_rounding_contract():
    m = family()
    m.subject_to(0.1 * m._variables[0] <= 1)
    with pytest.raises(Refuse, match="affine row grid"):
        plan(m, time.perf_counter() + 10)
    m = family()
    x = m._variables[0]
    m.subject_to(2**60 * x + x - 2**60 * x <= 0)
    with pytest.raises(Refuse, match="repeated linear column"):
        plan(m, time.perf_counter() + 10)


def test_variable_budget_refuses_before_building_capture_tables():
    m = Model()
    m.binary("many", shape=(1_000_001,))
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    initial, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    try:
        with pytest.raises(Refuse, match="variable budget"):
            plan(m, time.perf_counter() + 10)
        _, peak = tracemalloc.get_traced_memory()
        assert peak - initial < 1_000_000
    finally:
        if not tracing:
            tracemalloc.stop()


def test_attempt_fallback_preserves_keyword_scopes(monkeypatch):
    import discopt._relax.pedigree_lifting as feature

    seen = []

    def body(model, time_limit=10.0, deterministic=False):
        return "ordinary"

    @functools.wraps(body)
    def original(*args, **kwargs):
        seen.append((args, kwargs))
        return body(*args, **kwargs)

    def fail(*args):
        raise Refuse("final incumbent refused")

    monkeypatch.setattr(feature, "attempt", fail)
    m = family()
    assert _run_step(original, m, time_limit=10.0, deterministic=True) == "ordinary"
    args, kw = seen[0]
    assert len(args) == 1 and args[0] is m
    assert kw["deterministic"] is True
    assert 0 < kw["time_limit"] < 10


def test_fast_refusal_keeps_budget_and_json_stdout_clean(capsys, monkeypatch):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    seen = []

    def original(model, time_limit=20.0, deterministic=False):
        seen.append((time_limit, deterministic))
        return "ordinary"

    m = Model()
    m.continuous("x", lb=0, ub=1)
    assert _run_step(original, m, time_limit=20.0, deterministic=True) == "ordinary"
    assert seen == [(20.0, True)]
    output = capsys.readouterr()
    assert output.out == ""
    assert re.fullmatch(
        r"\[feature\] name=pedigree-lifting applicable=0 acted=0 seconds=[0-9.]+\n", output.err
    )


@pytest.mark.parametrize("positional", [False, True])
def test_full_recognition_refusal_preserves_original_arguments(positional):
    # The binary-domain screen passes; a quadratic objective refuses the
    # pedigree formulation before a plan or backend solve is admitted.
    m = Model()
    x, y = m.binary("x"), m.binary("y")
    m.subject_to(x + y <= 1)
    m.minimize(x * y)

    def ordinary(model, time_limit=20.0, deterministic=False):
        pass

    args = (m, 20.0) if positional else (m,)
    kwargs = {"deterministic": True} if positional else {"time_limit": 20.0, "deterministic": True}
    result, forwarded_args, forwarded_kwargs = prepare(inspect.signature(ordinary), args, kwargs)
    assert result is None
    assert forwarded_args is args and forwarded_kwargs is kwargs


@pytest.mark.parametrize("kind", ["slice", "constant", "power", "rhs", "body"])
def test_non_scalar_capture_refuses_without_typeerror(kind):
    from discopt._relax.pedigree_lifting import Budget, capture

    m = family()
    if kind == "slice":
        X = m.binary("X", shape=(3, 2))
        with pytest.raises(Refuse, match="scalar"):
            capture(X[0], {}, Budget(time.perf_counter() + 10))
        m._constraints[0].body = X[0] ** 2 + X[1] ** 2 + X[2] ** 2 + X[0] * X[2] + X[1] * X[2]
    elif kind == "constant":
        from discopt.modeling.core import Constant

        with pytest.raises(Refuse, match="scalar"):
            capture(Constant(np.array([1.0])), {}, Budget(time.perf_counter() + 10))
        return
    elif kind == "power":
        m._constraints[0].body = m._variables[0] ** np.array([2.0])
    elif kind == "rhs":
        m._constraints[0].rhs = np.array([1.0])
    else:
        m._constraints[0].body = m.binary("y", shape=(1,))
    with pytest.raises(Refuse, match="scalar"):
        plan(m, time.perf_counter() + 10)
    assert _run_step(lambda model, time_limit=10: "ordinary", m) == "ordinary"


def test_negative_scalar_index_has_its_actual_column():
    from discopt._relax.pedigree_lifting import Budget, capture

    m = Model()
    x = m.binary("x", shape=(3,))
    assert capture(x[-1], {(id(x), j): j for j in range(3)}, Budget(time.perf_counter() + 10)) == {
        (2,): Q(1)
    }


def test_backend_stop_reasons_are_not_all_time_limits():
    import highspy
    from discopt._relax.pedigree_lifting import stop_reason

    for status, reason in (
        ("kOptimal", "unresolved"),
        ("kTimeLimit", "time_limit"),
        ("kIterationLimit", "iteration_limit"),
        ("kSolutionLimit", "solution_limit"),
        ("kInterrupt", "interrupted"),
    ):
        assert stop_reason(getattr(highspy.HighsModelStatus, status)) == reason


def test_near_zero_optimum_is_unresolved_after_cutoff_charge():
    # Exhausting the uncorrected tree does not close the charged zero-objective
    # interval. The stop label must not invent a time limit.
    script = """
import os, json
os.environ["DISCOPT_PEDIGREE_LIFTING"]="1"
from discopt import Model
m=Model(); x=[m.binary('x'+str(i)) for i in range(3)]
m.minimize(0*x[0]); m.subject_to(x[0]**2+x[1]**2+x[2]**2+x[0]*x[2]+x[1]*x[2]<=1)
r=m.solve(time_limit=10)
print(json.dumps([r.status,r.termination,r.gap_certified,r.objective,r.bound]))
"""
    out = subprocess.run(
        [sys.executable, "-c", script], text=True, capture_output=True, check=True, timeout=30
    )
    r = json.loads(out.stdout.splitlines()[-1])
    assert r[:4] == ["feasible", "unresolved", False, 0.0]
    assert r[4] < -1e-6


@pytest.mark.parametrize("kind", ["slice"])
def test_non_scalar_switch_on_falls_back_to_same_answer(kind):
    script = """
import json, numpy as np
from discopt import Model
m=Model()
if KIND == 'slice':
    X=m.binary('X',shape=(3,2)); y=m.binary('y')
    m.subject_to(X[0]**2+X[1]**2+X[2]**2+X[0]*X[2]+X[1]*X[2]<=1)
    m.subject_to(y-X[2]<=0); m.minimize(-y)
else:
    x=m.binary('x',shape=(2,)); m.minimize(-x[0])
    m.subject_to(x[0]**np.array([2.])+x[1]**2<=1)
r=m.solve(time_limit=20,threads=1,deterministic=True)
print(json.dumps([r.status,r.objective,r.bound]))
""".replace("KIND", repr(kind))
    results = []
    for switch in ("0", "1"):
        out = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "DISCOPT_PEDIGREE_LIFTING": switch},
            text=True,
            capture_output=True,
            check=True,
            timeout=40,
        )
        results.append(json.loads(out.stdout.splitlines()[-1]))
        if switch == "1":
            assert "acted=1" not in out.stderr
    assert results[0] == results[1]
    assert results[1][0:2] == ["optimal", -1.0]


def test_unknown_static_shape_refuses_before_the_ordinary_route():
    import discopt.modeling as dm

    m = Model()
    x = m.binary("x", shape=(3,))
    m.minimize(dm.sum(x))
    m.subject_to(dm.sum(x) >= 1)
    with pytest.raises(Refuse, match="scalar"):
        plan(m, time.perf_counter() + 10)
    assert _run_step(lambda model, time_limit=10: "ordinary", m) == "ordinary"


def test_pre_step_does_not_intercept_other_timing_layer_callables(monkeypatch):
    import discopt.solver as solver
    from discopt.modeling.core import SolveResult

    def unexpected(*args):
        pytest.fail("pedigree pre-step intercepted a different callable")

    expected = SolveResult(status="feasible", objective=-1, bound=-2)

    def fake(model):
        return expected

    monkeypatch.setattr(solver, "_pedigree_step", unexpected)
    assert solver._stamp_layer_timing(fake)(family()) is expected


@pytest.mark.parametrize("inner_raises", [False, True])
def test_refused_attempt_is_not_repeated_in_nested_solves(monkeypatch, inner_raises):
    import discopt._relax.pedigree_lifting as feature
    import discopt.solver as solver
    from discopt.modeling.core import SolveResult

    attempts = []

    def refuse(*args):
        attempts.append(1)
        raise Refuse("controlled refusal")

    monkeypatch.setattr(feature, "attempt", refuse)
    monkeypatch.setattr(
        solver, "_pedigree_step", functools.partial(prepare, inspect.signature(solver.solve_model))
    )

    def solve_model(model, time_limit=10, nested=False):
        solver._GAP_TOLERANCES.append((1e-4, 1e-6))
        if not nested:
            wrapped(model, nested=True)
            wrapped(model, nested=True)
        elif inner_raises:
            raise RuntimeError("inner solve")
        return SolveResult(status="feasible", objective=-1, bound=-2)

    wrapped = solver._stamp_layer_timing(solve_model)
    assert not solver._GAP_TOLERANCES
    for expected in (1, 2):
        if inner_raises:
            with pytest.raises(RuntimeError, match="inner solve"):
                wrapped(family())
        else:
            wrapped(family())
        assert len(attempts) == expected
        assert not solver._GAP_TOLERANCES


def _public(script):
    out = subprocess.run(
        [sys.executable, "-c", script],
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
        env={**os.environ, "DISCOPT_PEDIGREE_LIFTING": "1", "DISCOPT_FEATURE_MARKERS": "1"},
    )
    assert "name=pedigree-lifting applicable=1 acted=1" in out.stderr, out.stderr
    return json.loads(out.stdout.splitlines()[-1])


_PRICED = """
import json
from discopt import Model
m=Model(); x=[m.binary('x'+str(i)) for i in range(3)]
w=m.continuous('w', lb=0, ub=0)
m.minimize(OBJECTIVE)
m.subject_to(x[0]**2+x[1]**2+x[2]**2+x[0]*x[2]+x[1]*x[2]<=1)
m.subject_to(x[0]+x[1]+x[2]==1)
r=m.solve(time_limit=10)
print(json.dumps([r.status,r.objective,r.bound]))
"""


def _accepted(objective, point):
    from discopt.validation.feasibility import verify_point

    m = Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    w = m.continuous("w", lb=0, ub=0)
    m.minimize(objective(x, w))
    m.subject_to(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[0] * x[2] + x[1] * x[2] <= 1)
    m.subject_to(x[0] + x[1] + x[2] == 1)
    verdict = verify_point(m, np.array(point), with_objective=True)
    assert verdict.ok
    return verdict.objective


def test_priced_fixed_column_is_paid():
    # The private MILP fixes w = 0, but the verifier accepts w = 5e-7 at -51.
    status, objective, bound = _public(_PRICED.replace("OBJECTIVE", "-x[0]+x[1]-1e8*w"))
    accepted = _accepted(lambda x, w: -x[0] + x[1] - 1e8 * w, [1, 0, 0, 5e-7])
    assert accepted < -50
    assert bound <= accepted and objective == -1.0 and status == "feasible"


def test_binary_costs_pay_the_integrality_allowance():
    # The verifier accepts x0 = 1 + 9.9e-6 (bound and integrality allowances).
    status, objective, bound = _public(_PRICED.replace("OBJECTIVE", "-1e8*x[0]+x[1]"))
    _accepted(lambda x, w: -1e8 * x[0] + x[1], [1 + 9.9e-6, 0, 0, 0])
    # The verifier prices its snapped copy; the stored point keeps x0 unrounded.
    accepted = -1e8 * (1 + 9.9e-6)
    assert bound <= accepted and objective == -1e8
    # The paid bound still closes the relative gap: the feature keeps acting.
    assert status == "optimal"


def test_backend_crossing_refuses_without_slack():
    p = plan(family(), time.perf_counter() + 10)
    raw = np.array([1.0, 0.0, 0.0, 4.0, 0.0, -1.0])
    with pytest.raises(Refuse, match="contract failure"):
        final_check(p, raw, -1.0, -1.0 + 1e-12, 1e-6)
    assert final_check(p, raw, -1.0, -1.0, 1e-6)[2] < -1


def test_other_highs_version_refuses(monkeypatch):
    import highspy
    from discopt._relax.pedigree_lifting import attempt

    class Other(highspy.Highs):
        def version(self):
            return "1.16.0"

    monkeypatch.setattr(highspy, "Highs", Other)
    m = family()
    p = plan(m, time.perf_counter() + 10)
    with pytest.raises(Refuse, match="HiGHS cutoff adapter version"):
        attempt(m, p, {}, time.perf_counter() + 10)


def test_returned_point_must_pass_the_original_check(monkeypatch, fresh_highs_scheduler):
    import highspy
    from discopt._relax.pedigree_lifting import attempt
    from discopt.validation import feasibility

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    m = family()
    p = plan(m, time.perf_counter() + 10)
    assert attempt(m, p, {}, time.perf_counter() + 10).status == "optimal"
    monkeypatch.setattr(
        feasibility, "verify_point", lambda *a, **k: feasibility.VerifyResult(False, None, "x")
    )
    with pytest.raises(Refuse, match="original-model check"):
        attempt(m, p, {}, time.perf_counter() + 10)


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("costs", [(-3, 2, 5), (-(10**8) - 1, -(10**8), 0), (7, 1, 4), (-5, -2, 3)])
def test_paid_bound_lies_below_every_corner_of_the_accepted_box(costs, maximize):
    import itertools

    from discopt._relax.pedigree_lifting import paid

    p = plan(family(), time.perf_counter() + 10)
    p.maximize = maximize
    p.objective = {(i,): Q(c) for i, c in enumerate(costs)}
    p.objective[()] = Q(11)
    p.objective_visits = 16
    p.objective_magnitude = sum(abs(v) for v in p.objective.values())
    flip = -1 if maximize else 1

    def f(x):
        return flip * (p.objective[()] + sum(Q(c) * x[i] for i, c in enumerate(costs)))

    corners = list(itertools.product((0, 1), repeat=3))
    # Accepted moves: down to -1e-6 (bound) or up to 9.9e-6 around 0, and
    # within 9.9e-6 (integrality) around 1.
    near = {0: (Q(-1, 10**6), Q(99, 10**7)), 1: (1 - Q(99, 10**7), 1 + Q(99, 10**7))}
    # Rows may exclude corners: take each corner value as the bound and check
    # the accepted points around every corner that the bound admits.
    for lower in {f(r) for r in corners}:
        value, allowance = paid(p, lower)
        assert value <= lower and allowance >= 0
        for r in corners:
            if f(r) >= lower:
                for x in itertools.product(*(near[v] for v in r)):
                    assert value <= f(x)


def test_native_cancellation_in_the_objective_is_paid():
    from discopt._relax.pedigree_lifting import paid

    # a*x + x - a*x with a = 2**54 evaluates to 0 at x = 1; its exact value is 1.
    m = family()
    x0 = m._variables[0]
    m.minimize(2**54 * x0 + x0 - 2**54 * x0)
    p = plan(m, time.perf_counter() + 10)
    value, _ = paid(p, Q(1))
    assert value <= 0


def test_unrepresentable_paid_bound_refuses(fresh_highs_scheduler):
    import highspy
    from discopt._relax.pedigree_lifting import attempt

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    # The uncancelled magnitude 2**121 makes the evaluation payment about 1e22.
    m = family()
    x0 = m._variables[0]
    m.minimize(2**120 * x0 - 2**120 * x0 - x0)
    p = plan(m, time.perf_counter() + 10)
    with pytest.raises(Refuse, match="objective range"):
        attempt(m, p, {}, time.perf_counter() + 10)


def test_completion_uses_the_host_gap_test_on_the_published_pair(fresh_highs_scheduler):
    import highspy
    from discopt._relax.pedigree_lifting import attempt
    from discopt.solver import _gap_values_converged

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    # At 1e14 the exported bound lies an ulp-sized step below the exact one.
    m = family()
    x0, x1, _ = m._variables
    m.minimize(10**14 - x0 + x1)
    p = plan(m, time.perf_counter() + 10)
    options = {"gap_tolerance": 0, "abs_gap_tolerance": 0.731}
    r = attempt(m, p, options, time.perf_counter() + 10)
    assert (r.status == "optimal") == _gap_values_converged(r.objective, r.bound, 0, 0.731)
    assert r.gap_certified == (r.status == "optimal")


@pytest.mark.parametrize(
    "tolerances",
    ["gap_tolerance=0, abs_gap_tolerance=float('inf')", "gap_tolerance=float('inf')"],
)
def test_invalid_gap_tolerance_reaches_the_host_validator(tolerances):
    script = """
from discopt import Model
m=Model(); x=[m.binary('x'+str(i)) for i in range(3)]
m.minimize(10**14-x[0]+x[1])
m.subject_to(x[0]**2+x[1]**2+x[2]**2+x[0]*x[2]+x[1]*x[2]<=1)
m.subject_to(x[0]+x[1]+x[2]==1)
try:
    m.solve(time_limit=5, TOLERANCES)
except ValueError:
    print('rejected')
""".replace("TOLERANCES", tolerances)
    out = subprocess.run(
        [sys.executable, "-c", script],
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
        env={**os.environ, "DISCOPT_PEDIGREE_LIFTING": "1"},
    )
    assert out.stdout.splitlines()[-1] == "rejected", out.stdout + out.stderr


def test_underflow_scaled_by_later_constants_refuses():
    # Evaluated inner first, x2*2^-1020*2^-3 is subnormal (flushed to zero
    # under flush-to-zero), and the later 2^1023 restores the scale: x2 is lost.
    m = family()
    x0, x1, x2 = m._variables
    t = x2
    for e in [-170] * 6 + [-3] + [170] * 6 + [3]:
        t = t * 2.0**e
    m.minimize(-x0 + x1 + t)
    # The legacy capture bounds coefficient sizes and refuses this objective;
    # pedigree-deep's float capture is tested in test_pedigree_deep.py.
    with pytest.raises(Refuse, match="coefficient size"):
        plan(m, time.perf_counter() + 10)


def test_objective_product_of_two_subexpressions_is_weighted():
    from discopt.modeling.core import Constant

    # (x2*2^-160)*(2^80*2^80): a loss in the left factor is scaled by the
    # right factor's value, 2^160.
    m = family()
    x0, x1, x2 = m._variables
    m.minimize(-x0 + x1 + (x2 * 2.0**-160) * (Constant(2.0**80) * 2.0**80))
    p = plan(m, time.perf_counter() + 10)
    assert p.objective_weight >= 2**160


def test_float32_evaluation_refuses(monkeypatch):
    from types import SimpleNamespace

    from discopt._relax.pedigree_lifting import attempt

    m = family()
    p = plan(m, time.perf_counter() + 10)
    jax = SimpleNamespace(config=SimpleNamespace(jax_enable_x64=False))
    monkeypatch.setitem(sys.modules, "jax", jax)
    with pytest.raises(Refuse, match="binary64"):
        attempt(m, p, {}, time.perf_counter() + 10)


def test_fallback_keeps_a_default_absolute_tolerance():
    from discopt._relax.pedigree_lifting import resolved_arguments

    def ordinary(model, time_limit=1, gap_tolerance=1e-4, abs_gap_tolerance=None):
        pass

    options = {"abs_gap_tolerance": 1e-6, "gap_tolerance": 0.01}
    args, kwargs = resolved_arguments(
        inspect.signature(ordinary), (None,), {"abs_gap_tolerance": None}, options
    )
    assert kwargs["abs_gap_tolerance"] is None and "gap_tolerance" not in kwargs


@pytest.mark.parametrize("value", ["0", "false", "False", "off", "no", " true "])
def test_float32_environment_refuses_before_jax_loads(monkeypatch, value):
    from discopt._relax.pedigree_lifting import binary64_evaluation

    monkeypatch.delitem(sys.modules, "jax", raising=False)
    monkeypatch.setenv("JAX_ENABLE_X64", value)
    with pytest.raises(Refuse, match="binary64"):
        binary64_evaluation()


def test_jax_switched_to_64_bit_after_import_still_refuses(monkeypatch):
    from types import SimpleNamespace

    from discopt._relax.pedigree_lifting import binary64_evaluation

    # Evaluators cached while JAX_ENABLE_X64=0 keep float32 constants.
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    jax = SimpleNamespace(config=SimpleNamespace(jax_enable_x64=True))
    monkeypatch.setitem(sys.modules, "jax", jax)
    with pytest.raises(Refuse, match="binary64"):
        binary64_evaluation()


def test_previously_cached_evaluator_refuses():
    from collections import OrderedDict

    from discopt._relax.pedigree_lifting import attempt

    # Its build precision cannot be read back, so the feature does not rely on it.
    m = family()
    p = plan(m, time.perf_counter() + 10)
    m._nlp_evaluator_cache = OrderedDict(previous=object())
    with pytest.raises(Refuse, match="unverified precision"):
        attempt(m, p, {}, time.perf_counter() + 10)
