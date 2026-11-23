"""The common-denominator certificate and its actual imported-model consumers."""

import math
import time
from fractions import Fraction as Q

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt._relax import fractional_homogenization as fh
from discopt.export.nl import to_nl


def packet(model):
    return fh.recognize(model, fh.Work(time.perf_counter() + 20))


def ratio_model(sense="min", carrier=False, reverse=False, scale=1.0):
    m = dm.Model("fractional")
    x = m.continuous("x", lb=1, ub=3)
    f = (2 * x + 1) / (x + 1)
    if carrier:
        z = m.continuous("z", lb=-math.inf, ub=math.inf)
        body = scale * (f - z)
        less = (sense == "min") != reverse
        m.subject_to(body <= 0 if less else body >= 0)
        objective = 7 + 3 * z
    else:
        objective = 7 + 3 * f
    (m.minimize if sense == "min" else m.maximize)(objective)
    return m


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("scale", [0.125, 1.0, 16.0])
def test_actual_one_sided_carrier_direction_and_scale(sense, scale):
    p = packet(ratio_model(sense, True, scale=scale))
    assert p.carrier_kind == "quotient" and p.carrier_scale == Q(scale)
    with pytest.raises(fh.Refuse, match="opposite carrier"):
        packet(ratio_model(sense, True, reverse=True, scale=scale))


@pytest.mark.parametrize("sense", ["min", "max"])
def test_nl_import_and_original_offset(sense, tmp_path, monkeypatch):
    # Exercise the reader and real solve route, rather than a second formula
    # that restates the carrier lemma.
    path = tmp_path / "ratio.nl"
    path.write_text(to_nl(ratio_model(sense)))
    model = dm.from_nl(str(path))
    monkeypatch.setenv("DISCOPT_FRACTIONAL_HOMOGENIZATION", "1")
    result = model.solve(time_limit=10)
    assert result.bound_valid
    optimum = 11.5 if sense == "min" else 12.25
    if sense == "min":
        assert result.bound <= optimum
    else:
        assert result.bound >= optimum
    assert not hasattr(fh.attempt(model, 10), "point")


def test_dual_certificate_pays_every_residual_and_both_sides():
    rng = np.random.default_rng(731)
    for _ in range(30):
        A = rng.normal(size=(4, 5))
        lo = -rng.uniform(0, 3, 5)
        up = rng.uniform(0, 3, 5)
        lower = -rng.uniform(1, 4, 4)
        u = rng.uniform(1, 4, 4)
        c = rng.normal(size=5)
        pi = rng.normal(size=4)
        got = fh.verify_dual(sp.csr_matrix(A), lower, u, c, c, c, pi, lo, up, 3.0)
        exact = Q(3) + sum(
            Q(float(pi[i])) * Q(float(lower[i] if pi[i] >= 0 else u[i])) for i in range(4)
        )
        for j in range(5):
            residual = Q(float(c[j])) - sum(Q(float(pi[i])) * Q(float(A[i, j])) for i in range(4))
            exact += residual * Q(float(lo[j] if residual >= 0 else up[j]))
        assert Q(got) <= exact
        assert float(exact) - got < 1e-10


def test_dual_drops_multiplier_with_missing_selected_side():
    A = sp.csr_matrix([[2.0]])
    got = fh.verify_dual(
        A,
        np.array([-math.inf]),
        np.array([2.0]),
        np.array([1.0]),
        np.array([1.0]),
        np.array([1.0]),
        np.array([9.0]),
        np.array([0.0]),
        np.array([2.0]),
    )
    assert got <= 0 and got > -1e-12


def test_nonfinite_dual_refuses():
    with pytest.raises(fh.Refuse):
        fh.verify_dual(
            sp.eye(1),
            np.array([0.0]),
            np.array([1.0]),
            [1.0],
            [1.0],
            [1.0],
            [math.nan],
            [0.0],
            [1.0],
        )


def test_denominator_crossing_zero_refuses():
    m = dm.Model()
    x = m.continuous("x", lb=-1, ub=1)
    m.minimize(1 / x)
    with pytest.raises(fh.Refuse, match="denominator sign"):
        packet(m)


def test_accepted_integer_neighborhood_keeps_integer_just_outside_nominal_bound():
    m = dm.Model()
    x = m.integer("x", lb=1e-7, ub=2)
    m.minimize(x / (x + 1))
    p = packet(m)
    assert p.lo[0] < 0


def test_extra_nonlinear_row_has_only_a_bound_consumer():
    m = ratio_model()
    x = m._variables[0]
    m.subject_to(x * x <= 9)
    a = fh.attempt(m, 10)
    assert a.applicable and a.bound is not None
    assert not hasattr(a, "point")


def test_whole_production_term_matching():
    m = dm.Model()
    t = m.continuous("t", lb=0, ub=3)
    n = m.continuous("n", lb=1, ub=2)
    m.minimize(-n * (1 - dm.exp(-t / n)) / (1 + t))
    assert len(packet(m).rewards) == 1
    bad = dm.Model()
    t = bad.continuous("t", lb=0, ub=3)
    n = bad.continuous("n", lb=1, ub=2)
    bad.minimize(-n * (1 - dm.exp(-t / n) + t * t) / (1 + t))
    with pytest.raises(fh.Refuse):
        packet(bad)


def test_deterministic_limit_refuses_without_partial_certificate(monkeypatch):
    monkeypatch.setattr(fh, "_VISITS", 3)
    a = fh.attempt(ratio_model(), 10)
    assert a.bound is None


def test_switch_off_does_not_enter_feature(monkeypatch):
    monkeypatch.setenv("DISCOPT_FRACTIONAL_HOMOGENIZATION", "0")
    monkeypatch.setattr(fh, "solve_with_fractional", lambda *args: pytest.fail("off path entered"))
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    assert m.solve(time_limit=5).status == "optimal"


def test_large_objective_does_not_amplify_an_exact_premise_test():
    # x>=1 accepts this point. An exact use of that premise would publish
    # 5e8, overestimating this accepted objective by about 125.
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=2)
    m.subject_to(x >= 1)
    m.minimize(1e9 * x / (x + 1))
    accepted = np.array([1.0 - 0.5e-6])
    assert verify_point(m, accepted).ok
    a = fh.attempt(m, 10)
    actual = Q(10**9) * Q(float(accepted[0])) / (Q(float(accepted[0])) + 1)
    assert a.bound is not None and Q(a.bound) <= actual
    assert float(actual) < 5e8 - 100


def test_observed_or_integer_carrier_has_only_a_bound_consumer():
    for kind in ["finite", "integer"]:
        m = dm.Model()
        x = m.continuous("x", lb=1, ub=3)
        z = m.integer("z") if kind == "integer" else m.continuous("z", ub=2)
        m.subject_to(x / (x + 1) - z <= 0)
        m.minimize(z)
        p = packet(m)
        a = fh.attempt(m, 10)
        assert a.bound is not None


@pytest.mark.parametrize("kind", ["linear", "quadratic", "integer"])
def test_switch_on_is_identical_without_structure(monkeypatch, kind):
    fields = (
        "status",
        "objective",
        "bound",
        "node_count",
        "algorithm_route",
        "gap_certified",
        "bound_valid",
    )
    results = []
    for enabled in ["0", "1"]:
        monkeypatch.setenv("DISCOPT_FRACTIONAL_HOMOGENIZATION", enabled)
        m = dm.Model()
        x = m.binary("x") if kind == "integer" else m.continuous("x", lb=1, ub=3)
        m.minimize((x - 2) ** 2 if kind == "quadratic" else x)
        r = m.solve(time_limit=10, threads=1, deterministic=True, max_nodes=5)
        results.append(tuple(getattr(r, k) for k in fields))
    assert results[0] == results[1]


@pytest.mark.parametrize("old_bound", [None, math.nan, -math.inf, 1e20])
def test_invalid_native_bound_and_none_objective_keep_certificate(monkeypatch, old_bound):
    from discopt.modeling.core import SolveResult

    def native(
        model,
        time_limit=10,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
        threads=1,
        deterministic=True,
        max_nodes=5,
    ):
        return SolveResult(
            status="time_limit",
            bound=old_bound,
            objective=None,
            x=None,
            gap_certified=False,
            bound_valid=False,
        )

    monkeypatch.setattr(
        fh, "attempt", lambda *args: fh.Attempt(applicable=True, bound=-3.0, root_bound=-3.0)
    )
    out = fh.solve_with_fractional(native, ratio_model(), (), {})
    assert out.bound == -3 and out.bound_valid and out.objective is None
    assert not out.gap_certified


def test_unrecognized_model_preserves_exact_call_options(monkeypatch):
    received = []

    def native(
        model,
        time_limit=10,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
        threads=1,
        deterministic=True,
        max_nodes=5,
        **kwargs,
    ):
        received.append(kwargs)
        return "unchanged"

    monkeypatch.setattr(fh, "attempt", lambda *args: fh.Attempt())
    assert fh.solve_with_fractional(native, ratio_model(), (), {}) == "unchanged"
    assert received == [{}]


def test_recentred_twin_reports_refusal_and_runs_plain_solve(monkeypatch, capsys):
    from types import SimpleNamespace

    from discopt.solvers._publication import recentred_inner

    m = ratio_model()
    assert fh.attempt(m, 10).applicable
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")

    def attempt(*args, **kwargs):
        raise AssertionError("attempt called")

    received = []
    result = SimpleNamespace(solver_stats={})

    def native(
        model, time_limit=10, gap_tolerance=1e-4, abs_gap_tolerance=None,
        threads=1, deterministic=True, max_nodes=5,
    ):
        received.append((model, time_limit))
        return result

    monkeypatch.setattr(fh, "attempt", attempt)
    kwargs = {"time_limit": 7}
    with pytest.raises(AssertionError, match="attempt called"):
        fh.solve_with_fractional(native, m, (), kwargs)
    assert received == []
    capsys.readouterr()

    def check_refusal():
        received.clear()
        assert fh.solve_with_fractional(native, m, (), kwargs) is result
        assert received == [(m, 7)]
        assert result.solver_stats["fractional/refusal"] == "recentred twin"
        line, = capsys.readouterr().out.splitlines()
        assert line.startswith("[feature] name=fractional-homogenization applicable=0 acted=0 seconds=")

    with recentred_inner():
        check_refusal()
    m._recentre_inner = True
    check_refusal()


def test_construction_budget_stops_before_lp_acquisition(monkeypatch):
    m = ratio_model()
    for _ in range(60):
        m.subject_to(m._variables[0] <= 3)
    p = packet(m)
    p.work.visits = 0
    monkeypatch.setattr(fh, "_VISITS", 50)
    with pytest.raises(fh.Refuse, match="work limit"):
        fh.build_relaxation(p)


def test_emitted_storage_cap_stops_before_lp_acquisition(monkeypatch):
    m = ratio_model()
    for _ in range(12):
        m.subject_to(m._variables[0] <= 3)
    monkeypatch.setattr(fh, "_NONZEROS", 12)
    from discopt.solvers import lp_backend

    monkeypatch.setattr(
        lp_backend, "get_exact_lp_solver", lambda: pytest.fail("packet limit reached too late")
    )
    a = fh.attempt(m, 10)
    assert a.applicable and a.bound is None


@pytest.mark.parametrize("coefficient", [-1.0, 0.0])
def test_nonpositive_carrier_objective_coefficient_refuses(coefficient):
    m = ratio_model(carrier=True)
    m.minimize(coefficient * m._variables[1])
    a = fh.attempt(m, 10)
    assert not a.applicable and a.bound is None


def test_legacy_evaluator_refuses_without_enabling_native_tape(monkeypatch):
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    a = fh.attempt(ratio_model(), 10)
    assert not a.applicable and a.bound is None


@pytest.mark.parametrize("markers", [False, True])
def test_unrecognized_gate_cost_has_an_activity_marker(monkeypatch, capsys, markers):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1" if markers else "0")

    def native(
        model,
        time_limit=10,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
        threads=1,
        deterministic=True,
        max_nodes=5,
    ):
        return "unchanged"

    monkeypatch.setattr(fh, "attempt", lambda *args: fh.Attempt())
    assert fh.solve_with_fractional(native, ratio_model(), (), {}) == "unchanged"
    marker = capsys.readouterr().out.strip()
    if not markers:
        assert marker == ""
        return
    assert marker.startswith(
        "[feature] name=fractional-homogenization applicable=0 acted=0 seconds="
    )
    assert float(marker.rsplit("=", 1)[1]) >= 0


def test_objective_constant_cancellation_covers_actual_native_value():
    from discopt._tape_nlp_evaluator import make_evaluator

    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    m.minimize((1e12 + 1 / (x + 3)) - 1e12)
    native = make_evaluator(m).evaluate_objective(np.array([3.0]))
    assert native < 1 / 6 - 1e-5  # the stored evaluator really loses digits
    a = fh.attempt(m, 10)
    assert a.bound is not None and a.bound <= native and a.closed_by == "none"


def test_quotient_carrier_constant_cancellation_covers_native_accepted_point():
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    z = m.continuous("z", lb=-math.inf, ub=math.inf)
    m.subject_to((1e12 + 1 / (x + 3)) - 1e12 - z <= 0)
    m.minimize(z)
    accepted = np.array([3.0, (1e12 + 1 / 6) - 1e12])
    assert verify_point(m, accepted).ok
    a = fh.attempt(m, 10)
    assert a.bound is not None and a.bound <= accepted[1]


@pytest.mark.parametrize("where", ["objective", "row"])
def test_unverified_carrier_cancellation_refuses(where):
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=3)
    z = m.continuous("z", lb=-math.inf, ub=math.inf)
    if where == "row":
        m.subject_to(1 / (x + 3) - z + 1e12 * z - 1e12 * z <= 0)
        m.minimize(z)
    else:
        m.subject_to(1 / (x + 3) - z <= 0)
        m.minimize(z + 1e12 * x - 1e12 * x)
    a = fh.attempt(m, 10)
    assert not a.applicable and a.bound is None


@pytest.mark.parametrize("form", ["offset", "count", "time"])
def test_unverified_exponent_cancellation_refuses(form):
    m = dm.Model()
    t = m.continuous("t", lb=0, ub=3)
    n = m.continuous("n", lb=1, ub=2)
    argument = (
        -(t + 1e12 * n - 1e12 * n) / n
        if form == "count"
        else -(t + 1e12 * t - 1e12 * t) / n
        if form == "time"
        else -t / n + 1e12 - 1e12
    )
    m.minimize(-n * (1 - dm.exp(argument)) / (1 + t))
    a = fh.attempt(m, 10)
    assert not a.applicable and a.bound is None


def test_box_contains_the_actual_rounded_native_bound_threshold():
    # Native bound tolerances are evaluated in binary64 too; their rounded
    # threshold can exceed the exact-arithmetic tolerance sum.
    from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL, verify_point

    upper = 12.998689131086891
    native = upper + (ABS_TOL + BOUND_REL_TOL * abs(upper))
    exact = Q(upper) + Q(ABS_TOL) + Q(BOUND_REL_TOL) * Q(upper)
    assert Q(native) > exact
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=upper)
    m.minimize(1 / (x + 3))
    assert verify_point(m, np.array([native])).ok
    p = packet(m)
    assert p.up[0] >= Q(native)


@pytest.mark.parametrize("carrier", ["direct", "quotient", "product"])
@pytest.mark.parametrize("cancellation", ["constant", "coefficient"])
def test_denominator_cancellation_refuses_before_losing_source_paths(carrier, cancellation):
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.continuous("x", lb=1.005, ub=1.006)
    d = (1e14 + x) - 1e14 if cancellation == "constant" else (1e14 * x + x) - 1e14 * x
    if carrier == "direct":
        m.maximize(1 / d)
        native = make_evaluator(m).evaluate_objective(np.array([1.005]))
        # The tape exposes the normalized minimizing objective.
        assert native < -1 / 1.005 - 1e-3
    else:
        z = m.continuous("z", lb=-math.inf, ub=math.inf)
        if carrier == "quotient":
            m.subject_to(1 / d - z >= 0)
        else:
            m.subject_to(d * z == 1)
        m.maximize(z)
        assert verify_point(m, np.array([1.005, 1.0])).ok
    a = fh.attempt(m, 10)
    assert not a.applicable and a.bound is None


def test_shared_time_count_column_keeps_both_tangent_coefficients(monkeypatch):
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    n = m.continuous("n", lb=1, ub=2)
    m.minimize(-n * (1 - dm.exp(-n / n)) / (1 + n))
    witness = verify_point(m, np.array([2.0]), with_objective=True)
    assert witness.ok
    exact = -(2 / 3) * (1 - math.exp(-1))
    a = fh.attempt(m, 10)
    assert a.bound is not None and a.bound <= exact
    monkeypatch.setenv("DISCOPT_FRACTIONAL_HOMOGENIZATION", "1")
    r = m.solve(time_limit=5, threads=1, deterministic=True, max_nodes=1)
    assert r.bound_valid and r.bound <= exact


@pytest.mark.parametrize("ratio", [True, False])
def test_shared_expression_expansion_is_charged(monkeypatch, ratio):
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    numerator = x
    for _ in range(18):
        numerator = numerator + numerator
    m.minimize(numerator / (x + 1) if ratio else numerator)
    monkeypatch.setattr(fh, "_VISITS", 200)
    work = fh.Work(time.perf_counter() + 10)
    with pytest.raises(fh.Budget):
        fh.recognize(m, work)
    assert work.visits <= 202


def test_carrier_is_checked_before_unrelated_rows(monkeypatch):
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    z = m.continuous("z", lb=-math.inf, ub=math.inf)
    m.subject_to(x * x - z <= 0)
    for _ in range(100):
        m.subject_to(x + x <= 5)
    m.minimize(z)
    original = fh._ast
    parsed = []

    def counted(e, indices, work):
        parsed.append(e)
        return original(e, indices, work)

    monkeypatch.setattr(fh, "_ast", counted)
    a = fh.attempt(m, 10)
    assert not a.applicable and len(parsed) == 1  # objective only


def test_pounce_fallback_refuses_without_a_pivot_capped_backend(monkeypatch):
    from discopt.solvers import lp_backend

    monkeypatch.setattr(lp_backend, "_lp_simplex", lambda: None)
    a = fh.attempt(ratio_model(), 10)
    assert not a.applicable and a.bound is None and "pivot-capped" in a.reason

    def native(
        model,
        time_limit=10,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
        threads=1,
        deterministic=True,
        max_nodes=1,
    ):
        from discopt.modeling.core import SolveResult

        return SolveResult(status="feasible", wall_time=0)

    result = fh.solve_with_fractional(native, ratio_model(), (), {})
    assert result.status == "feasible" and result.bound is None


def test_failed_lp_reserves_its_full_pivot_grant(monkeypatch):
    from discopt.solvers import lp_backend
    from discopt.solvers.lp_pounce import LPResult, SolveStatus

    monkeypatch.setattr(fh, "_PIVOTS", 6)
    r = fh.build_relaxation(packet(ratio_model()))
    grants = []

    def failed(*args, **kwargs):
        grants.append(kwargs["max_iter"])
        return LPResult(status=SolveStatus.ITERATION_LIMIT)

    monkeypatch.setattr(lp_backend, "get_exact_lp_solver", lambda: failed)
    assert r.solve() == (None, None)
    with pytest.raises(fh.Budget):
        r.solve()
    assert grants == [6] and r.p.work.pivots == 6


def test_plain_sum_storage_and_nested_solves(monkeypatch, capsys):
    from discopt.modeling.core import SumOverExpression

    m = ratio_model()
    x = m._variables[0]
    m.subject_to(SumOverExpression([x, 2 * x]) <= 10)
    assert fh.attempt(m, 10).bound is not None
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    calls = []

    def child(model, **kwargs):
        calls.append("child")
        return "nested"

    def native(
        model,
        time_limit=10,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
        threads=1,
        deterministic=True,
        max_nodes=1,
    ):
        return fh.solve_with_fractional(child, model, (), {})

    monkeypatch.setattr(fh, "attempt", lambda *a: fh.Attempt(reason="test refusal"))
    assert fh.solve_with_fractional(native, m, (), {}) == "nested"
    assert calls == ["child"] and capsys.readouterr().out.count("[feature]") == 1


def test_real_backend_pivots_stay_within_the_complete_budget(monkeypatch):
    import discopt._rust as rust

    original = rust.solve_lp_warm_csc_py
    calls = []

    def counted(*args, **kwargs):
        out = original(*args, **kwargs)
        calls.append((kwargs["max_iter"], out[3]))
        return out

    monkeypatch.setattr(rust, "solve_lp_warm_csc_py", counted)
    monkeypatch.setattr(fh, "_PIVOTS", 6)
    m = dm.Model()
    x = m.binary("x")
    m.subject_to(x >= 0.4)
    m.minimize(x / (1 + x))
    fh.attempt(m, 10)
    assert calls and sum(count for grant, count in calls) <= 6


@pytest.mark.parametrize("admitted", [False, True])
def test_native_runtime_certificate_authority_survives_metadata_updates(monkeypatch, admitted):
    from discopt.modeling.core import SolveResult

    native_result = SolveResult(status="feasible", bound=-4, bound_valid=True)
    native_result._judged_gap_tolerances = (0.5, 1e-6)

    def native(
        model,
        time_limit=10,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
        threads=1,
        deterministic=True,
        max_nodes=1,
    ):
        return native_result

    out = fh.Attempt(applicable=admitted, bound=-3 if admitted else None)
    monkeypatch.setattr(fh, "attempt", lambda *args: out)
    result = fh.solve_with_fractional(native, ratio_model(), (), {})
    assert result._judged_gap_tolerances == (0.5, 1e-6)
    assert result.bound == (-3 if admitted else -4)
    if not admitted:
        assert result is native_result


def test_feature_gap_closure_records_its_own_tolerance_authority(monkeypatch):
    from discopt.modeling.core import SolveResult

    result = SolveResult(
        status="feasible", objective=1.0, bound=-4, bound_valid=True, x={"x": np.array(1.0)}
    )
    result._judged_gap_tolerances = (1e-4, 1e-6)

    def native(
        model,
        time_limit=10,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
        threads=1,
        deterministic=True,
        max_nodes=1,
    ):
        return result

    monkeypatch.setattr(fh, "attempt", lambda *args: fh.Attempt(applicable=True, bound=0.9))
    out = fh.solve_with_fractional(native, ratio_model(), (), {"gap_tolerance": 0.2})
    assert out.status == "optimal" and out.gap_certified
    assert out._judged_gap_tolerances == (0.2, 1e-6)


@pytest.mark.parametrize("grant", [1, 7, 11, 13, 100_000])
def test_proposal_grant_covers_real_rust_phases_and_never_runs_auxiliary_lps(grant):
    import json
    import os
    import subprocess
    import sys
    import textwrap

    # Fresh process: profiling and LP policy switches are initialized once. Wrap
    # real calls without replacing statuses, points, or any backend result.
    code = textwrap.dedent("""
        import json
        import sys
        import discopt.modeling as dm
        import discopt._rust as rust
        from discopt._relax import fractional_homogenization as fh
        from discopt.solvers import lp_milp_highs as hm

        calls, engines = [], []
        original_rust, original_highs = rust.solve_lp_warm_csc_py, hm._new_highs
        def counted(*args, **kwargs):
            before = rust.profile_counters_py()
            out = original_rust(*args, **kwargs)
            after = rust.profile_counters_py()
            delta = {k: after[k] - before[k] for k in after}
            actual = sum(delta[k] for k in ('Phase1Pivots', 'Phase2Pivots', 'DriveOutPivots'))
            calls.append(dict(grant=kwargs['max_iter'], strict=kwargs['strict_pivot_budget'],
                              status=out[0], reported=out[3], actual=actual, counters=delta))
            return out
        def captured(module, options):
            h = original_highs(module, options)
            engines.append(h)
            return h
        rust.solve_lp_warm_csc_py = counted
        hm._new_highs = captured
        rust.profile_reset_py()
        fh._PIVOTS = int(sys.argv[1])
        m = dm.Model()
        x = [m.continuous('x' + str(j), lb=0, ub=4) for j in range(3)]
        m.minimize(sum((j + 1) * v for j, v in enumerate(x)) / (1 + x[0]))
        rows = [
            ([0.0, 0.0, 2e-9], 2e11),
            ([-0.02, -1e-6, 3e8], -0.02),
            ([1e-12, 0.0, -3e6], 20.0),
            ([2e7, -1e-9, 0.0], -0.30000000000000004),
            ([0.03, -3e10, -1e-7], 0.0),
        ]
        for coefficients, rhs in rows:
            m.subject_to(sum(c * v for c, v in zip(coefficients, x)) <= rhs)
        a = fh.attempt(m, 10)
        print(json.dumps(dict(calls=calls, auxiliary=len(engines), bound=a.bound)))
    """)
    env = dict(os.environ, DISCOPT_PROFILE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    completed = subprocess.run([sys.executable, "-c", code, str(grant)], env=env,
                               capture_output=True, text=True, check=True, timeout=30)
    record = json.loads(completed.stdout.splitlines()[-1])
    assert record["auxiliary"] == 0 and record["bound"] is None
    assert len(record["calls"]) == 1
    call = record["calls"][0]
    assert call["strict"] and call["grant"] == grant
    assert 0 < call["actual"] == call["reported"] <= grant
    assert call["counters"]["LpDenseRetries"] == 0
    assert call["counters"]["EntryCols"] == 1
    if grant == 11:
        assert call["actual"] == grant
        assert call["status"] == "iter_limit"
        assert call["counters"]["Phase1Pivots"] > 0
        assert call["counters"]["Phase2Pivots"] > 0
    if grant >= 13:
        # The original-space audit rejects the first scaled result. Native
        # retries hid another 22 pivots here; strict proposals refuse instead.
        assert call["counters"]["ScaledOptimalOriginalAuditFail"] > 0
        assert call["status"] == "numerical"


@pytest.mark.parametrize("sense", ["min", "max"])
def test_crossing_feature_bound_is_refused_without_changing_native_result(
    monkeypatch, caplog, sense
):
    from discopt.modeling.core import SolveResult

    sign = 1 if sense == "min" else -1
    result = SolveResult(
        status="feasible",
        objective=sign * 1.0,
        bound=sign * 0.0,
        bound_valid=True,
        gap_certified=False,
        x={"x": np.array(1.0)},
    )

    def native(
        model,
        time_limit=10,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
        threads=1,
        deterministic=True,
        max_nodes=1,
    ):
        return result

    monkeypatch.setattr(fh, "attempt", lambda *args: fh.Attempt(applicable=True, bound=2.0))
    out = fh.solve_with_fractional(native, ratio_model(sense), (), {})
    assert out is result and out.bound == sign * 0.0 and out.status == "feasible"
    assert not out.gap_certified
    assert out.solver_stats["fractional/refusal"] == "feature bound crosses native incumbent"
    assert "crosses native incumbent" in caplog.text


def test_integer_coefficient_range_check_matches_the_fraction_contract():
    rng = np.random.default_rng(71)
    values = [
        Q(0),
        Q(1),
        -Q(1),
        Q(2) ** 128,
        -(Q(2) ** 128),
        Q(2) ** -128,
        -(Q(2) ** -128),
        Q(2) ** 129,
        Q(2) ** -129,
    ]
    for _ in range(200):
        values.append(
            Q(int(rng.integers(-(10**9), 10**9)), int(rng.integers(1, 10**9)))
            * Q(2) ** int(rng.integers(-200, 200))
        )
    for value in values:
        allowed = not value or fh._COEFF_LOW <= abs(value) <= fh._COEFF_HIGH
        if allowed:
            fh._check_coefficient(value)
        else:
            with pytest.raises(fh.Refuse, match="coefficient exponent"):
                fh._check_coefficient(value)
    # A ratio near one can still exceed the separate exact-arithmetic size cap.
    with pytest.raises(fh.Refuse, match="coefficient bits"):
        fh._check_coefficient(Q((1 << 2100) + 1, (1 << 2100) - 1))


def test_recognition_without_bound_preserves_native_call(monkeypatch):
    from discopt.modeling.core import SolveResult
    clock = [100.0]
    monkeypatch.setattr(fh.time, "perf_counter", lambda: clock[0])

    def no_bound(*args):
        clock[0] += 3.0
        return fh.Attempt(applicable=True, bound=None, reason="no certified bound")

    monkeypatch.setattr(fh, "attempt", no_bound)
    native_result = SolveResult(status="time_limit")
    model = ratio_model()
    options = {"time_limit": 60}

    def native(model, time_limit=60, gap_tolerance=1e-4, abs_gap_tolerance=None,
               threads=1, deterministic=False, max_nodes=100):
        assert time_limit == 60
        return native_result

    assert fh.solve_with_fractional(native, model, (), options) is native_result


def _search_route_model(kind):
    m = dm.Model()
    if kind == "quotient-only":
        # No premise row: only the carrier correction pays the carrier row.
        y = m.continuous("y", lb=1, ub=2)
        z = m.continuous("z", lb=-1e9, ub=1e9)
        m.subject_to(2 / (1 + 1e-6 * y) - z <= 0)
        m.minimize(1e8 * z)
        return m, [2.0, 2 / (1 + 2e-6) - 9e-5]
    if kind.startswith("max"):
        # Without an upper bound on x, its box comes from propagating x <= 1.
        x = m.continuous("x", lb=0, ub=math.inf if kind == "max-unbounded" else 3)
        m.subject_to(x <= 1)
        m.maximize(1e8 * (2 * x + 1) / (x + 1))
        return m, [1.00009]
    x = m.continuous("x", lb=0, ub=3)
    y = m.continuous("y", lb=1, ub=2)
    ratio = (x + 1) / (1 + 1e-6 * y)
    m.subject_to(x >= 1)
    if kind == "direct":
        m.minimize(1e8 * ratio)
        return m, [0.99991, 2.0]
    z = m.continuous("z", lb=-1e9, ub=1e9)
    if kind == "quotient":
        m.subject_to(ratio - z <= 0)
        point = [1.0, 2.0, 2 / (1 + 2e-6) - 9.9e-5]
    elif kind == "product":
        m.subject_to(z * (1 + 1e-6 * y) == x + 1)
        point = [1.0, 2.0, (2 - 9.9e-5) / (1 + 2e-6)]
    else:  # a premise row and the carrier row both miss
        m.subject_to(z * (1 + 1e-6 * y) == x + 1)
        point = [0.99991, 2.0, (1.99991 - 9.9e-5) / (1 + 2e-6)]
    m.minimize(1e8 * z)
    return m, point


@pytest.mark.parametrize(
    "kind", ["direct", "quotient", "quotient-only", "product", "both", "max", "max-unbounded"]
)
def test_premises_pay_the_search_routes_absolute_row_allowance(kind):
    from discopt.solver import (
        _check_constraint_feasibility,
        _infer_constraint_bounds,
        _make_evaluator,
    )

    m, point = _search_route_model(kind)
    # The search accepts this point: each missed row misses by less than 1e-4.
    point = np.array(point)
    evaluator = _make_evaluator(m)
    lower, upper = _infer_constraint_bounds(m)
    assert _check_constraint_feasibility(evaluator, point, lower, upper)
    # Minimization form, as the attempt's bound.
    value = float(evaluator.evaluate_objective(point))
    a = fh.attempt(m, 10)
    assert a.bound is not None and a.bound <= value


def test_the_search_allowance_matches_the_solver():
    from discopt.solver import _SOURCE_ROW_TOL

    assert float(fh._TREE_ROW_TOL) == _SOURCE_ROW_TOL


@pytest.mark.parametrize("point", [None, {"x": np.array(1.0)}])
def test_any_incumbent_below_the_bound_refuses_it_without_slack(monkeypatch, point):
    from discopt.modeling.core import SolveResult

    def native(
        model,
        time_limit=10,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
        threads=1,
        deterministic=True,
        max_nodes=5,
    ):
        return SolveResult(status="feasible", objective=-3.0 - 1e-12, bound=None, x=point)

    monkeypatch.setattr(
        fh, "attempt", lambda *args: fh.Attempt(applicable=True, bound=-3.0, root_bound=-3.0)
    )
    out = fh.solve_with_fractional(native, ratio_model(), (), {})
    assert out.bound is None or out.bound <= -3.0 - 1e-12
    assert out.solver_stats["fractional/refusal"] == "feature bound crosses native incumbent"


def _native_returning(result):
    def native(
        model,
        time_limit=10,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
        threads=1,
        deterministic=True,
        max_nodes=5,
    ):
        return result

    return native


def test_a_returned_point_the_verifier_rejects_refuses_the_floor(monkeypatch):
    from discopt.modeling.core import SolveResult

    # x = 0.5 lies outside the declared box [1, 3].
    native = _native_returning(
        SolveResult(status="feasible", objective=12.0, bound=None, x={"x": np.array(0.5)})
    )
    monkeypatch.setattr(
        fh, "attempt", lambda *args: fh.Attempt(applicable=True, bound=10.0, root_bound=10.0)
    )
    out = fh.solve_with_fractional(native, ratio_model(), (), {})
    assert out.solver_stats["fractional/refusal"] == "returned point fails the verifier"
    assert out.bound is None or out.bound < 10.0


def test_gap_closure_is_exact_at_the_callers_tolerance(monkeypatch):
    from discopt.modeling.core import SolveResult

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    native = _native_returning(
        SolveResult(status="feasible", objective=1.0, bound=None, x={"x": np.array(1.0)})
    )
    monkeypatch.setattr(
        fh, "attempt", lambda *args: fh.Attempt(applicable=True, bound=0.3, root_bound=0.3)
    )
    # In binary64, 1.0 - 0.3 <= 0.7 * 1.0 holds; exactly, it misses by 2**-54.
    out = fh.solve_with_fractional(native, m, (), {"gap_tolerance": 0.7, "abs_gap_tolerance": 0.0})
    assert out.bound == 0.3 and not out.gap_certified
