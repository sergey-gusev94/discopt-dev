"""Contracts for the exact phasor root certificate, independent of optimizer status."""

import math
from contextlib import contextmanager
from fractions import Fraction as Q

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax._chordal_shor_accept import accepted_domain
from discopt._relax._chordal_shor_hooks import (
    _STATES,
    State,
    _objective_witness,
    abandon,
    complete,
    tree_factory,
    witness,
)
from discopt._relax.chordal_shor import (
    Budget,
    Certificate,
    Refusal,
    check,
    downward,
    recognize,
    squared_endpoint_active,
)
from discopt.modeling.core import Constant
from discopt.solvers import _publication


def network(gap=0.0, polar=False, offset=0.0):
    m = dm.Model()
    y = m.continuous("y", lb=-4, ub=4)
    if polar:
        v = m.continuous("v", lb=0.5, ub=2)
        w = m.continuous("w", lb=0.5, ub=2)
        t = m.continuous("t", lb=-1, ub=1)
        s = m.continuous("s", lb=-1, ub=1)
        a = v * v
        b = w * w
        pair = v * w * dm.cos(t - s)
        z = m.continuous("z", lb=0.5, ub=2)
        q = m.continuous("q", lb=-1, ub=1)
        flow = m.continuous("flow", lb=-4, ub=4)
        m.subject_to(flow == w * z * dm.cos(s - q))
        m.subject_to(z * z <= 4)
        point = {"y": 1.0, "v": 1.0, "w": 1.0, "t": 0.0, "s": 0.0, "z": 1.0, "q": 0.0, "flow": 1.0}
    else:
        e = m.continuous("e", lb=-2, ub=2)
        f = m.continuous("f", lb=-2, ub=2)
        g = m.continuous("g", lb=-2, ub=2)
        h = m.continuous("h", lb=-2, ub=2)
        a = e * e + f * f
        b = g * g + h * h
        pair = e * g + f * h
        point = {"y": 1.0, "e": 1.0, "f": 0.0, "g": 1.0, "h": 0.0}
    m.subject_to(a <= 1)
    m.subject_to(a >= 1 + gap)
    m.subject_to(b <= 4)
    m.subject_to(y == pair)
    m.minimize(y + offset)
    return m, point


def test_signed_interval_kkt_counterexample():
    # min -p, p-v^2=0 at v=1: lambda=1, mu_upper=2 is KKT,
    # but the proposed squared-end multiplier has complementarity -3.
    assert -1 + 1 == 0 and -2 + 2 == 0
    assert Q(2) / (2 * Q(1)) * (Q(1) - Q(4)) == -3
    assert not squared_endpoint_active(-2, 1, 1, True)
    assert squared_endpoint_active(0, 1, 1, True)


def test_exact_binary64_and_downward_edges():
    assert Q(0.1) + Q(0.2) - Q(0.3) == Q(1, 1 << 55)
    assert downward(-Q(1, 1 << 2000)) == -math.ulp(0.0)
    with pytest.raises(Refusal):
        downward(-Q(1 << 2000))
    assert Q(downward(Q(1, 3))) <= Q(1, 3)


def test_original_native_recognition_and_scope():
    m, _ = network()
    p = recognize(m, Budget())
    assert len(p.buses) == 2 and p.rows
    # A discrete or unsupported product model must not partially change itself.
    m.binary("switch")
    before = (tuple(m._variables), tuple(m._constraints))
    with pytest.raises(Refusal):
        recognize(m, Budget())
    assert before == (tuple(m._variables), tuple(m._constraints))


def test_near_tolerance_witness_veto():
    m, point = network(5e-7)
    # Positive exact contradiction is insufficient: this boundary point is
    # accepted by the original native validator.
    point["e"] = math.sqrt(1 + 2.5e-7)
    point["y"] = point["e"]
    assert witness(m, point)
    assert not (Q(5, 10_000_000) - 2 * Q(1, 10000) > 0)
    assert witness(*network())


def test_crossing_clears_seeded_bounds_after_the_final_point_is_replaced():
    from discopt._rust import PyTreeManager

    m, final_point = network()
    # The seeded bound is only one binary64 step above the earlier incumbent.
    # The result builder discards that point and returns one priced at 1.
    lower = 0.5
    state = State(m, recognize(m, Budget()), Certificate(lower, Q(lower)), 0.0)
    with publication_attempt(state):
        tree = owned_tree(m, PyTreeManager, 5, [-2.0] * 5, [2.0] * 5, [], [], "best_first")
        tree.initialize()
        assert state.acted
        crossing = math.nextafter(lower, -math.inf)
        assert tree.inject_incumbent(np.array([crossing, 1.0, 0.0, crossing, 0.0]), crossing)
        # The tree's global bound can be capped at the discarded point's price.
        # Both returned bounds are consistent with the replacement point.
        result = dm.SolveResult(
            status="optimal", objective=1.0, bound=crossing, x=final_point,
            root_bound=lower, bound_valid=True, gap_certified=True,
        )
        assert complete(m, result) is result
        assert result.x == final_point and result.objective == 1.0
        assert result.bound is None and not result.bound_valid
        assert result.root_bound is None and result.root_gap is None
        assert not result.gap_certified and result.status == "feasible"
        assert result.solver_stats["certificate/feature_bound_crossing"] == "chordal-shor"


def test_reported_price_can_veto_bound_even_when_the_point_verifies_above_it():
    m, point = network()
    lower = 1.0
    state = State(m, recognize(m, Budget()), Certificate(lower, Q(lower)), 0.0)
    with publication_attempt(state):
        result = dm.SolveResult(
            status="feasible", objective=math.nextafter(lower, -math.inf), x=point,
        )
        complete(m, result)
        assert result.bound is None and not result.bound_valid
        assert result.solver_stats["certificate/feature_bound_crossing"] == "chordal-shor"
        assert not state.acted


def test_bound_survives_absent_or_invalid_native_bound():
    m, point = network(offset=3.0)
    p = recognize(m, Budget())
    for value in [None, float("nan"), -math.inf]:
        _STATES.set({id(m): State(m, p, Certificate(2.0, Q(2)), 0.0)})
        r = dm.SolveResult(
            status="time_limit", objective=4.0, bound=value, x=point, gap_certified=False
        )
        r = complete(m, r)
        assert r.bound == 2.0 and r.bound_valid
        abandon(m)


def test_refusal_and_exact_zero_margin():
    m, _ = network()
    p = recognize(m, Budget())
    c = check(
        p,
        [0.0] * len(p.rows),
        [0.0] * len(p.norms),
        Budget(),
        objective_free=True,
        allowances=[Q(0)] * len(p.rows),
    )
    assert not c.infeasible and c.exact <= 0
    with pytest.raises(Refusal):
        check(p, [math.nan] * len(p.rows), [0.0] * len(p.norms), Budget())
    with pytest.raises(Refusal):
        recognize(m, Budget(work=1))


def test_changed_tolerances_refuse_infeasibility(monkeypatch):
    from discopt.validation import feasibility

    m, _ = network()
    p = recognize(m, Budget())
    monkeypatch.setattr(feasibility, "ABS_TOL", 1e-3)
    with pytest.raises(Refusal, match="changed acceptance"):
        accepted_domain(m, p, Budget())


def test_enabled_wrapper_preserves_main_preparation_order(monkeypatch):
    from discopt._relax import _chordal_shor_hooks as hooks
    from discopt._relax import shared_service
    from discopt.modeling import core

    calls = []
    original_scope = core._solve_entry_scope

    @contextmanager
    def scope(fn, model, entry):
        calls.append("scope")
        with original_scope(fn, model, entry) as owner:
            yield owner
        calls.append("restored")

    def native(model):
        calls.append("native")
        # A nested entry must preserve native scope/retention without retrying
        # chordal recognition, even when the outer recognition refused.
        return core._solve_leaves_model_unchanged(lambda model: object())(model)

    def capture(model, args, kwargs):
        calls.append("chordal")
        return args, kwargs, None

    monkeypatch.setenv("DISCOPT_CHORDAL_SHOR", "1")
    monkeypatch.setenv("DISCOPT_SHARED_SERVICE_PERSPECTIVE", "1")
    monkeypatch.setattr(core, "_solve_entry_scope", scope)
    monkeypatch.setattr(
        core, "_retain_solve_entry_bound", lambda fn, result: calls.append("retain")
    )
    monkeypatch.setattr(shared_service, "prepare", lambda model: calls.append("shared") or [])
    monkeypatch.setattr(hooks, "prepare", capture)
    monkeypatch.setattr(hooks, "complete", lambda model, result: calls.append("complete") or result)
    model = dm.Model()
    core._solve_leaves_model_unchanged(native)(model)
    assert calls == ["chordal", "scope", "shared", "native", "scope", "retain",
                     "restored", "retain", "restored", "complete"]
    assert not hooks._STATES.get()


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("infeasible", [False, True])
def test_no_chordal_certificate_for_conservative_counterpart(monkeypatch, direct, infeasible):
    from discopt._relax import _chordal_shor_ipm as ipm
    from discopt.modeling.core import _counts_solve_depth, _solve_leaves_model_unchanged
    from discopt.ro import BoxUncertaintySet, RobustCounterpart

    m, point = network()
    y = m._variables[0]
    p = m.parameter("p", value=1.5)
    # min y = -2. On [1, 2], max(p*p - p) = 2, but the restriction uses
    # 4 - 1 = 3. This changes the minimum from 0 to 1 or makes the row infeasible.
    if infeasible:
        m.subject_to(y + p * p - p <= 0)
        native = dm.SolveResult(status="unknown")
    else:
        m.minimize(y + p * p - p)
        point.update(y=-2.0, g=-2.0)
        native = dm.SolveResult(status="feasible", objective=1.0, x=point)
        native._judged_gap_tolerances = (1e-3, 1e-6)
    RobustCounterpart(m, BoxUncertaintySet(p, delta=0.5)).formulate()

    # The balance equality and the two norm bounds prove y >= -2.
    monkeypatch.setenv("DISCOPT_CHORDAL_SHOR", "1")
    monkeypatch.setattr(ipm, "available", lambda: True)
    monkeypatch.setattr(ipm, "propose", lambda *a, **kw: ([0, -1], [-1, -0.25]))

    # Use the real owner exits around a search result with its proof withheld.
    @_solve_leaves_model_unchanged
    def solve_model(model, time_limit):
        return native

    @_counts_solve_depth
    @_solve_leaves_model_unchanged
    def solve(model, time_limit):
        return solve_model(model, time_limit)

    result = (solve_model if direct else solve)(m, time_limit=60)
    assert result is native and result.status == ("unknown" if infeasible else "feasible")
    assert result.bound is None and result.gap is None
    assert not result.bound_valid and not result.gap_certified


def test_refused_wrapper_keeps_positional_and_keyword_arguments(monkeypatch):
    from discopt._relax import _chordal_shor_hooks as hooks

    model = dm.Model()
    point = {"x": 1.0}
    seen = []

    def native(model, time_limit=3600, threads=1, initial_solution=None, **kwargs):
        return time_limit, threads, initial_solution, kwargs

    def refused(model, args, kwargs):
        seen.append((args, kwargs))
        return args, kwargs, None

    monkeypatch.setattr(hooks, "prepare", refused)
    result = hooks.owner_wrapper(native)(model, 600, 1, point, max_nodes=3)
    assert seen == [((), {"time_limit": 600, "initial_solution": point, "max_nodes": 3})]
    assert result == (600, 1, point, {"max_nodes": 3})


def test_optional_package_is_not_a_default_dependency():
    import importlib.metadata

    deps = importlib.metadata.requires("discopt")
    assert not any("clarabel" in d and "extra ==" not in d for d in deps)


def test_native_trig_premise():
    from discopt._relax._chordal_shor_accept import trig_premise, trig_ulp_limit
    from discopt.solvers._float_environment import glibc_version

    if not trig_premise():
        pytest.skip("documented platform adapter unavailable")
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 100
    ulps = trig_ulp_limit(glibc_version(), "x86_64")
    from discopt._tape_nlp_evaluator import make_evaluator

    for kind in ("sin", "cos"):
        m = dm.Model()
        x = m.continuous("x", lb=-16, ub=16)
        m.minimize(getattr(dm, kind)(x))
        ev = make_evaluator(m)
        points = np.concatenate(
            [
                np.linspace(-0.261, 0.261, 257),
                np.linspace(-16, 16, 129),
                [0.0, math.ulp(0.0), -0.26, 0.26],
            ]
        )
        for v in points:
            actual = float(ev.evaluate_objective(np.array([v])))
            exact = getattr(mp, kind)(mp.mpf(float(v)))
            assert abs(mp.mpf(actual) - exact) <= ulps * mp.mpf(math.ulp(float(exact)))


def test_ipm_bound_and_elastic_infeasibility():
    pytest.importorskip("clarabel")
    from discopt._relax._chordal_shor_ipm import propose

    # A feasible boundary model cannot produce a positive accepted-point proof.
    m, _ = network()
    b = Budget()
    p = recognize(m, b)
    d = accepted_domain(m, p, b)
    proposal = propose(p, b, elastic=True, bounds=d[0], norms=d[1], allowances=d[2])
    c = check(p, *proposal, b, objective_free=True, bounds=d[0], norms=d[1], allowances=d[2])
    assert not c.infeasible


@pytest.mark.parametrize("polar", [False, True])
def test_feasible_witness_veto_before_elastic_proposal(monkeypatch, polar):
    from discopt._relax import _chordal_shor_hooks as hooks
    from discopt._relax import _chordal_shor_ipm as ipm

    m, point = network(5e-7, polar=polar)
    if polar:
        point["v"] = math.sqrt(1 + 2.5e-7)
        point["y"] = point["v"]
    else:
        point["e"] = math.sqrt(1 + 2.5e-7)
        point["y"] = point["e"]
    supplied = {v: point[v.name] for v in m._variables}
    assert witness(m, supplied)
    attempts = []

    def proposal(problem, budget, **kwargs):
        attempts.append(kwargs.get("elastic", False))
        return None

    monkeypatch.setattr(ipm, "propose", proposal)
    monkeypatch.setattr(hooks, "local_proposal", lambda *args: None)
    m._initial_point = supplied
    args, kwargs, result = hooks.prepare(m, (), {"time_limit": 60})
    assert result is None and attempts == [False]
    abandon(m)


def test_optional_package_absent_is_inert(monkeypatch):
    import sys

    from discopt._relax._chordal_shor_ipm import propose

    m, _ = network()
    p = recognize(m, Budget())
    monkeypatch.setitem(sys.modules, "clarabel", None)
    assert propose(p, Budget()) is None


def test_elastic_certificate_distinguishes_exact_and_accepted_infeasibility():
    pytest.importorskip("clarabel")
    from discopt._relax._chordal_shor_ipm import propose

    for gap, expected in [(5e-7, False), (0.05, True)]:
        m, _ = network(gap)
        b = Budget()
        p = recognize(m, b)
        bounds, norms, allowances = accepted_domain(m, p, b)
        proposal = propose(p, b, elastic=True, bounds=bounds, norms=norms, allowances=allowances)
        c = check(
            p, *proposal, b, objective_free=True, bounds=bounds, norms=norms, allowances=allowances
        )
        assert c.infeasible is expected


def test_scaled_norm_does_not_exclude_native_boundary_witness():
    m, point = network(0.05)
    m._constraints[0].body = 1e-12 * m._constraints[0].body
    point["e"] = math.sqrt(1.05)
    point["y"] = point["e"]
    assert witness(m, point)
    b = Budget()
    p = recognize(m, b)
    bounds, norms, allowances = accepted_domain(m, p, b)
    assert norms[0][1] >= Q(1.05)


def test_objective_certificate_covers_points_discopt_accepts():
    """Regression: on exact domains the root bound was -2000000.0000093, while the
    verifier accepts a point at -2000001.47 (rows and bounds within tolerance)."""
    pytest.importorskip("clarabel")
    from discopt._relax import _chordal_shor_hooks as hooks
    from discopt.validation.feasibility import verify_point

    m, _ = network()
    m.minimize(1e6 * m._variables[0])
    e, g = math.sqrt(1 + 4.9e-7), 2 * (1 + 4.9e-7)
    point = {"y": -e * g, "e": -e, "f": 0.0, "g": g, "h": 0.0}
    accepted = verify_point(
        m, np.array([point[v.name] for v in m._variables]), with_objective=True
    )
    assert accepted and accepted.objective < -2_000_001
    _, _, result = hooks.prepare(m, (), {"time_limit": 60})
    state = _STATES.get()[id(m)]
    try:
        assert result is None and state.certificate is not None
        assert state.certificate.bound <= accepted.objective
    finally:
        abandon(m)


def _accepted_objective(m, point):
    from discopt.validation.feasibility import verify_point

    result = verify_point(m, np.array([point[v.name] for v in m._variables]), with_objective=True)
    assert result
    return result.objective


@pytest.mark.parametrize(
    "case",
    [
        "objective-rounding",
        "binary64-bound-end",
        "flattened-objective",
        "flattened-row",
        "literal-division",
        "subnormal-reciprocal",
    ],
)
def test_certificate_covers_native_rounding_of_accepted_points(case):
    """Native rounding of the objective (case 1) and of the verifier's bound end
    (case 2) let an accepted point beat a certificate of the exact objective."""
    pytest.importorskip("clarabel")
    from discopt._relax import _chordal_shor_hooks as hooks

    m, _ = network()
    y = m._variables[0]
    point = {"y": 2.0, "e": 1.0, "f": 0.0, "g": 2.0, "h": 0.0}
    if case == "objective-rounding":
        big = 2.0**32
        m.minimize((big * big - (big + y) * (big - y)) - y * y + 1e6)  # exactly 1e6
    elif case == "subnormal-reciprocal":
        # 1 / d is subnormal: rounding it costs far more than a relative ulp.
        n = float.fromhex("0x1.d87b8a8ed904fp+1022")
        d = float.fromhex("0x1.fffff1179dd76p+1023")
        m.minimize((Constant(n) / d) * 2.0**60)
    elif case == "literal-division":
        # Division by a literal is a product with a rounded reciprocal.
        objective = Constant(2.0**49)
        for _ in range(4):
            objective = objective / 0.9158607412824431
        m.minimize(objective)
    elif case.startswith("flattened"):
        # The tape flattens A + (t + (t + ...)) and loses every t, which a
        # per-node rounding bound in the original grouping does not see.
        big = 2.0**40
        t = Constant(0.49 * math.ulp(big))
        z = m.continuous("z", lb=0, ub=1)
        point["z"] = 0.0
        tail = z if case == "flattened-objective" else t
        for _ in range(8):
            tail = t + tail
        if case == "flattened-objective":
            m.minimize(big + tail)
        else:
            m.subject_to((big + tail) - big <= z)
            m.minimize(z)
    else:
        lb = -281474976710938.0
        x = m.continuous("x", lb=lb, ub=0)
        m.minimize(x - lb)
        point["x"] = float(np.float64(lb) - (1e-6 + 1e-4 * abs(np.float64(lb))))
    accepted = _accepted_objective(m, point)
    hooks.prepare(m, (), {"time_limit": 60})
    try:
        state = _STATES.get().get(id(m))
        if case == "subnormal-reciprocal":  # refusing is the fix here
            assert state is None
        else:
            assert state.certificate.bound <= accepted
    finally:
        abandon(m)


def test_bound_end_overflow_refuses_without_raising():
    import sys
    import warnings

    m, _ = network()
    m.continuous("big", lb=0, ub=sys.float_info.max)
    p = recognize(m, Budget())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(Refusal):
            accepted_domain(m, p, Budget())


def test_unavailable_witness_evaluator_is_no_witness(monkeypatch):
    from discopt._optional_jax import MissingJaxError
    from discopt._relax import _chordal_shor_hooks as hooks

    def missing(model):
        raise MissingJaxError("jax")

    monkeypatch.setattr("discopt._tape_nlp_evaluator.make_evaluator", missing)
    m, point = network()
    assert not hooks.witness(m, point)


def test_refused_objective_payment_keeps_the_local_contradiction(monkeypatch):
    """Without a Clarabel proposal, the local route proves infeasibility even
    when the objective payment refuses (a nonliteral divisor)."""
    from discopt._relax import _chordal_shor_hooks as hooks
    from discopt._relax import _chordal_shor_ipm as ipm

    monkeypatch.setattr(ipm, "propose", lambda *args, **kwargs: None)
    monkeypatch.setattr(ipm, "available", lambda: False)
    m, _ = network(0.05)
    m.minimize(m._variables[0] / (Constant(1) + Constant(1)))
    _, _, result = hooks.prepare(m, (), {"time_limit": 60})
    try:
        assert result is not None and result.status == "infeasible"
    finally:
        abandon(m)


def test_unavailable_evaluator_refuses_before_native_validation(monkeypatch):
    from discopt._optional_jax import MissingJaxError
    from discopt._relax import _chordal_shor_accept as accept
    from discopt._relax import _chordal_shor_hooks as hooks

    def missing(*args):
        raise MissingJaxError("jax")

    monkeypatch.setattr(accept, "accepted_domain", missing)
    m, _ = network()
    _, _, result = hooks.prepare(m, (), {"time_limit": 60, "gap_tolerance": -1})
    try:
        assert result is None and id(m) not in _STATES.get()
    finally:
        abandon(m)


@pytest.mark.parametrize("lb", [-4.0, -2.0, 0.5, 3.0, -1e-3, 1.0001000100010001e-6])
def test_accepted_box_contains_the_verifiers_binary64_bound_test(lb):
    """For lb = -4 the verifier's float threshold lies 9.6e-17 below the exact one;
    for lb = 1.0001000100010001e-6 the exact end is positive but the verifier
    accepts zero."""
    from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL

    m, _ = network()
    y = m._variables[0]  # its box comes from its bounds alone
    y.lb, y.ub = lb, 4.0
    p = recognize(m, Budget())
    low, high = accepted_domain(m, p, Budget())[0][0]
    lo, hi = np.float64(y.lb), np.float64(y.ub)
    assert low <= Q(float(lo - (ABS_TOL + BOUND_REL_TOL * abs(lo))))
    assert Q(float(hi + (ABS_TOL + BOUND_REL_TOL * abs(hi)))) <= high


def test_no_objective_bound_when_the_accepted_domain_refuses(monkeypatch):
    from discopt._relax import _chordal_shor_accept as accept
    from discopt._relax import _chordal_shor_hooks as hooks

    def refuse(*args):
        raise Refusal("acceptance domain not bounded")

    monkeypatch.setattr(accept, "accepted_domain", refuse)
    m, _ = network()
    _, _, result = hooks.prepare(m, (), {"time_limit": 60})
    try:
        assert result is None and id(m) not in _STATES.get()
    finally:
        abandon(m)


@pytest.mark.parametrize("native_crosses", [False, True])
def test_unused_certificate_crossing_preserves_valid_native_certification(
    native_crosses, caplog
):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=2)
    m.subject_to(x >= 1)
    m.minimize(1000 * x)
    point = {"x": 1 - 5e-7}
    assert witness(m, point)
    price = 1000 * point["x"]
    native_bound = math.nextafter(price, math.inf) if native_crosses else price
    with publication_attempt(State(m, None, Certificate(1000.0, Q(1000)), 0.0)):
        r = dm.SolveResult(
            status="optimal",
            objective=price,
            bound=native_bound,
            root_bound=native_bound,
            gap=0.0,
            root_gap=0.0,
            bound_valid=True,
            x=point,
            gap_certified=True,
            solver_stats={"certificate/feature_bound_crossing": "another-feature"},
        )
        complete(m, r)
        if native_crosses:
            assert not r.gap_certified and r.status == "feasible"
            assert not r.bound_valid and r.bound is r.root_bound is r.gap is r.root_gap is None
        else:
            assert r.gap_certified and r.status == "optimal"
            assert r.bound_valid and r.bound == r.root_bound == price
            assert r.gap == r.root_gap == 0.0
        assert r.solver_stats["certificate/feature_bound_crossing"] == (
            "another-feature,chordal-shor"
        )
        assert caplog.text.count("chordal-shor certificate bound contradicts") == 1


def test_maximization_can_certify_optimality():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=3)
    m.maximize(x)
    point = {"x": 3.0}
    assert _objective_witness(m, point, 3.0)
    assert not _objective_witness(m, point, -3.0)
    with publication_attempt(State(m, None, Certificate(-3.0, Q(-3)), 0.0)):
        r = dm.SolveResult(status="feasible", objective=3.0, x=point)
        complete(m, r)
        assert r.bound_valid and r.bound == 3.0
        assert r.status == "optimal" and r.gap_certified


def test_large_incumbent_keeps_bound_with_undefined_gap():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=2)
    m.minimize(2e19 * x)
    with publication_attempt(State(m, None, Certificate(0.0, Q(0)), 0.0)):
        r = dm.SolveResult(status="feasible", objective=2e19, x={"x": 1.0})
        complete(m, r)
        assert r.bound_valid and r.bound == 0.0
        assert r.status == "feasible" and r.gap is None


def test_existing_incumbent_is_checked_before_seeding():
    m, _ = network()
    p = recognize(m, Budget())

    class Native:
        def initialize(self):
            pass

        def incumbent(self):
            return np.ones(5), 999.9995

        def seed_root_bound(self, value):
            raise AssertionError("crossed seed was installed")

    state = State(m, p, Certificate(1000.0, Q(1000)), 0.0)
    with publication_attempt(state):
        owned_tree(m, lambda *args: Native(), 5).initialize()
        # A later result with a higher price cannot revive the refused seed.
        r = dm.SolveResult(status="time_limit", objective=1000.0)
        complete(m, r)
        assert r.bound is None and not state.acted


def test_finite_but_invalid_native_bound_is_replaced():
    m, _ = network()
    p = recognize(m, Budget())
    _STATES.set({id(m): State(m, p, Certificate(-1.0, Q(-1)), 0.0)})
    r = dm.SolveResult(status="unknown", bound=1e9, bound_valid=False)
    r = complete(m, r)
    assert r.bound == -1 and r.bound_valid
    abandon(m)


@pytest.mark.parametrize("option", ["node_callback", "tuning", "verify_incumbent"])
def test_custom_acceptance_or_mutating_callbacks_refuse(option, monkeypatch):
    from discopt._relax import _chordal_shor_hooks as hooks

    m, _ = network()
    options = {option: False if option == "verify_incumbent" else object(), "time_limit": 60}
    monkeypatch.setattr(
        hooks, "recognize", lambda *args: pytest.fail("custom contract reached gate")
    )
    a, k, result = hooks.prepare(m, (), options)
    assert a == () and k is options and result is None


def test_literal_norm_walk_is_bounded_on_shared_dags():
    from discopt._relax._chordal_shor_accept import _literal_norm

    m, _ = network()
    e, f = m._variables[1:3]
    expr = e * e + f * f
    for _ in range(300):
        expr = expr + expr
    index = {id(v): i for i, v in enumerate(m._variables)}
    assert _literal_norm(expr, index, {1, 2}, Budget(work=10000))
    with pytest.raises(Refusal):
        _literal_norm(expr, index, {1, 2}, Budget(work=10))


def test_infeasibility_reporting_and_conflicting_witness_veto(monkeypatch, caplog):
    pytest.importorskip("clarabel")
    from discopt._relax import _chordal_shor_hooks as hooks

    m, _ = network(0.05)
    _, _, result = hooks.prepare(m, (), {"time_limit": 60})
    assert result.status == "infeasible" and result.gap_certified
    assert result.x is None and result.objective is None and result.bound is None
    assert result._chordal_shor_certificate.exact > 0
    assert result._chordal_shor_signature
    assert m._last_solve_result is result
    feasible, point = network()
    b = Budget()
    p = recognize(feasible, b)
    d = accepted_domain(feasible, p, b)
    monkeypatch.setattr(hooks, "check", lambda *a, **k: Certificate(1.0, Q(1), True))
    assert hooks._contradiction(feasible, p, ([], []), d, b, [point], None) is None
    assert "feasible witness; vetoed" in caplog.text


def test_runtime_glibc_policy_and_unknown_version_refusal(monkeypatch):
    from discopt._relax import _chordal_shor_accept as adapter

    monkeypatch.setattr(adapter, "standard_float_environment", lambda: True)
    for version in ("2.34", "2.39"):
        assert adapter.trig_ulp_limit(version, "x86_64") == 4
        monkeypatch.setattr(adapter, "glibc_version", lambda v=version: v)
        assert adapter.trig_premise()
    monkeypatch.setattr(adapter, "glibc_version", lambda: "2.35")
    assert not adapter.trig_premise()
    monkeypatch.setattr(adapter, "glibc_version", lambda: "2.34")
    monkeypatch.setattr(adapter, "standard_float_environment", lambda: False)
    assert not adapter.trig_premise()


def test_early_infeasibility_does_not_swallow_native_option_validation(monkeypatch):
    from discopt._relax import _chordal_shor_hooks as hooks
    from discopt._relax import _chordal_shor_ipm as ipm

    m, _ = network(0.05)
    calls = []

    def proposal(problem, budget, **kwargs):
        calls.append(kwargs.get("elastic", False))
        return None

    monkeypatch.setattr(ipm, "propose", proposal)
    monkeypatch.setattr(hooks, "local_proposal", lambda *args: None)
    for option in [{"gap_tolerance": math.nan}, {"unknown_option": 1}, {"threads": 0}]:
        calls.clear()
        _, _, result = hooks.prepare(m, (), {"time_limit": 60, **option})
        assert result is None and calls == [False]
        abandon(m)


def test_failed_ipm_status_keeps_a_finite_exactly_checked_proposal(monkeypatch):
    clarabel = pytest.importorskip("clarabel")
    from discopt._relax._chordal_shor_ipm import propose

    real = clarabel.DefaultSolver

    class WithFailedStatus:
        def __init__(self, *args):
            self.inner = real(*args)

        def solve(self):
            result = self.inner.solve()
            from types import SimpleNamespace

            return SimpleNamespace(z=result.z, status="NumericalError")

    monkeypatch.setattr(clarabel, "DefaultSolver", WithFailedStatus)
    m, _ = network()
    b = Budget()
    p = recognize(m, b)
    proposal = propose(p, b)
    assert proposal is not None
    assert math.isfinite(check(p, *proposal, b).bound)


def kernel_problem(rows=(), objective=None, bounds=(), norms=()):
    from types import SimpleNamespace

    n = len(norms)
    return SimpleNamespace(
        rows=list(rows),
        objective=objective or {},
        bounds=list(bounds),
        norms=list(norms),
        voltage=set(),
        angles=set(),
        order=list(range(n)),
        cliques=[list(range(n))] if n else [],
        supports=[list(range(k, n)) for k in range(n)],
    )


def test_rational_network_vertex_and_clipping():
    p = kernel_problem(
        objective={(0, 0): Q(3), (0,): Q(1), (): Q(2)}, bounds=[(-math.inf, math.inf)]
    )
    c = check(p, [], [], Budget())
    assert Q(23, 12) - Q(1, 1 << 40) < c.exact <= Q(23, 12)
    p.bounds = [(Q(1), Q(2))]
    assert check(p, [], [], Budget()).exact == 6
    p.objective = {(0,): Q(1)}
    p.bounds = [(-math.inf, math.inf)]
    with pytest.raises(Refusal, match="uncancelled"):
        check(p, [], [], Budget())
    p.objective = {(0, 0): Q(-1)}
    with pytest.raises(Refusal, match="curvature"):
        check(p, [], [], Budget())


def test_coupled_two_bus_exact_shift_and_both_residual_endpoints():
    from discopt._relax.chordal_shor import Row

    # Unit bus norms: min 2|u|^2+3|v|^2+Re(u* v)/2 = 9/2.
    row = Row(
        {},
        {(0, 0): Q(2), (1, 1): Q(2), (2, 2): Q(3), (3, 3): Q(3), (0, 2): Q(1, 4), (1, 3): Q(1, 4)},
        Q(0),
        True,
        0,
        1,
    )
    p = kernel_problem([row], norms=[(Q(1), Q(1))] * 2)
    t = Q(1e-9)
    a = math.sqrt(0.25 + float(t))
    z = 0.25 / a
    b = math.sqrt(0.25 + float(t) - z * z)
    r0 = Q(1, 4) + t - Q(a) ** 2
    r1 = Q(1, 4) - Q(a) * Q(z)
    r2 = Q(1, 4) + t - Q(z) ** 2 - Q(b) ** 2
    assert r1 and r0 + r2  # the case must exercise actual nonzero residuals
    expected = Q(9, 2) - 2 * t - abs(r0) - 2 * abs(r1) - abs(r2)
    c = check(p, [1], [1.75, 2.75], Budget(), objective_free=True)
    assert c.exact == expected
    assert Q(9, 2) - Q(1, 1000000) < c.exact < Q(9, 2)
    # A vacuous inequality 0 <= 1 cannot contribute a negative multiplier.
    p.rows = [Row({}, {}, Q(1), False, 0, 1)]
    assert check(p, [-1], [0, 0], Budget()).exact == check(p, [0], [0, 0], Budget()).exact
    # Free slope includes both the objective and every dualized row.
    p.bounds = [(-math.inf, math.inf)]
    p.rows = [
        Row({(0,): Q(2)}, {(0, 2): Q(-1, 2), (1, 3): Q(-1, 2)}, Q(0), True, 0, 1),
        Row({(0,): Q(3)}, {}, Q(0), True, 1, 1),
    ]
    p.objective = {(0,): Q(1)}
    c = check(p, [0, 1], [-1, -1], Budget())
    assert -Q(2001, 1000) < c.exact <= -Q(2)


def test_overlapping_clique_residual_repair(monkeypatch):
    from discopt._relax import chordal_shor as kernel
    from discopt._relax.chordal_shor import Row

    a = {(i, i): Q(3 if i in (2, 3) else 2) for i in range(6)}
    a.update({(0, 2): Q(-1), (1, 3): Q(-1), (2, 4): Q(-1), (3, 5): Q(-1)})
    p = kernel_problem([Row({}, a, Q(3), True, 0, 1)], norms=[(Q(1), Q(1))] * 3)
    p.cliques = [[0, 1], [1, 2]]
    p.supports = [[0, 1], [1, 2], [2]]
    from types import SimpleNamespace

    monkeypatch.setattr(
        kernel,
        "math",
        SimpleNamespace(sqrt=lambda x: math.sqrt(x) / 2, isfinite=math.isfinite, inf=math.inf),
    )
    assert check(p, [1], [1, 1, 1], Budget(), objective_free=True).exact <= 0


@contextmanager
def publication_attempt(state):
    model = state.model
    token = _STATES.set({id(model): state})
    route = _publication.open_solve_route()
    _publication.open_feature_bounds(model)
    try:
        yield
    finally:
        _publication.close_solve_route(route)
        _publication.close_feature_bounds(model)
        _STATES.reset(token)


def owned_tree(model, native, *args):
    from discopt.modeling.core import _SOLVE_DEPTH, _SOLVE_OWNED_MODELS

    depth = _SOLVE_DEPTH.set(1)
    owner = _SOLVE_OWNED_MODELS.set({id(model)})
    try:
        return tree_factory(native)(*args)
    finally:
        _SOLVE_OWNED_MODELS.reset(owner)
        _SOLVE_DEPTH.reset(depth)


def test_tree_factory_rejects_other_owners_depths_sizes_and_objectives():
    from discopt._relax._chordal_shor_hooks import _Tree
    from discopt.modeling.core import _SOLVE_DEPTH, _SOLVE_OWNED_MODELS

    m, _ = network()
    p = recognize(m, Budget())
    _STATES.set({id(m): State(m, p, Certificate(0.0, Q(0)), 0)})
    native = object()
    factory = tree_factory(lambda *a: native)
    try:
        for depth, owners, size in [
            (2, {id(m)}, 5),
            (1, {id(m), -1}, 5),
            (1, {-1}, 5),
            (1, {id(m)}, 6),
        ]:
            d = _SOLVE_DEPTH.set(depth)
            o = _SOLVE_OWNED_MODELS.set(owners)
            try:
                assert factory(size) is native
            finally:
                _SOLVE_DEPTH.reset(d)
                _SOLVE_OWNED_MODELS.reset(o)
        assert isinstance(owned_tree(m, lambda *a: native, 5), _Tree)
        m.minimize(2 * m._variables[0])
        assert owned_tree(m, lambda *a: native, 5) is native
    finally:
        abandon(m)


def test_same_column_rewrite_refuses_tree_seed():
    from discopt._relax._chordal_shor_hooks import _Tree

    m, _ = network()
    rewritten, _ = network()
    rewritten.subject_to(rewritten._variables[0] >= 0)
    state = State(m, recognize(m, Budget()), Certificate(-2.0, Q(-2)), 0.0)
    native = object()
    with publication_attempt(state):
        assert isinstance(owned_tree(m, lambda *args: native, 5), _Tree)
        assert _publication.apply_lift(m, rewritten) is rewritten
        assert owned_tree(m, lambda *args: native, 5) is native
        r = dm.SolveResult(status="node_limit", objective=1.0)
        complete(m, r)
        assert r.bound_valid and r.bound == -2.0
        r = dm.SolveResult(status="node_limit", objective=math.nextafter(-2.0, -math.inf))
        complete(m, r)
        assert r.bound is None and not r.bound_valid
        assert r.solver_stats["certificate/feature_bound_crossing"] == "chordal-shor"


@pytest.mark.parametrize("start", ["initial_solution", "unreadable", "local", "infeasible_local"])
def test_prepare_known_points_guard_seed_and_return(monkeypatch, start):
    from discopt._relax import _chordal_shor_hooks as hooks
    from discopt._relax import _chordal_shor_ipm as ipm

    m, point = network()
    lower = math.nextafter(1.0, math.inf)
    monkeypatch.setattr(hooks, "check", lambda *a, **kw: Certificate(lower, Q(lower)))
    monkeypatch.setattr(hooks, "_pay_objective_error", lambda m, cert, domain, budget: cert)
    options = {"time_limit": 60, "max_nodes": 2}
    if start in ("local", "infeasible_local"):
        if start == "infeasible_local":
            point["g"] = 0.0  # The balance equality then fails.
        local = np.array([point[v.name] for v in m._variables])
        monkeypatch.setattr(ipm, "propose", lambda *a, **kw: None)
        monkeypatch.setattr(hooks, "local_proposal", lambda *a: ([], [], local))
    else:
        options["initial_solution"] = (
            {v: point[v.name] for v in m._variables}
            if start == "initial_solution" else {"y": 1.0}
        )
        monkeypatch.setattr(ipm, "propose", lambda *a, **kw: ([], []))

    _, _, early = hooks.prepare(m, (), options)
    assert early is None
    state = _STATES.get()[id(m)]
    abandon(m)

    class Native:
        def initialize(self):
            pass

        def incumbent(self):
            return None

        def seed_root_bound(self, value):
            assert start == "infeasible_local"
            assert value == lower

    with publication_attempt(state):
        r = dm.SolveResult(status="node_limit", objective=2.0)
        complete(m, r)
        assert r.bound == (lower if start == "infeasible_local" else None)
        owned_tree(m, lambda *a: Native(), len(m._variables)).initialize()
        assert state.seed_refused == (start != "infeasible_local")
        r = dm.SolveResult(status="node_limit", objective=2.0)
        complete(m, r)
        assert r.bound == (lower if start == "infeasible_local" else None)


def test_complete_keeps_stronger_native_bound_without_promoting_status():
    m, point = network()
    p = recognize(m, Budget())
    state = State(m, p, Certificate(0.0, Q(0)), 0)
    _STATES.set({id(m): state})
    try:
        r = dm.SolveResult(
            status="feasible",
            objective=1.0,
            bound=1.0,
            bound_valid=True,
            bound_source="lp_dual",
            x=point,
            gap_certified=False,
        )
        assert complete(m, r) is r
        assert r.status == "feasible" and r.bound == 1.0 and not r.gap_certified
        assert r.bound_source == "lp_dual"
        r = dm.SolveResult(status="infeasible", bound=None, gap_certified=True)
        complete(m, r)
        assert r.bound is None and r.status == "infeasible"
    finally:
        abandon(m)


@pytest.mark.parametrize("route", ["jax", "fallback"])
def test_acceptance_requires_actual_scalar_tape_evaluator(monkeypatch, route):
    import discopt._tape_nlp_evaluator as tape

    m, _ = network(polar=True)
    p = recognize(m, Budget())
    if route == "jax":
        monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    else:
        monkeypatch.setenv("DISCOPT_NLP_EVAL", "tape")
        monkeypatch.setattr(tape, "pounce_usable", lambda: False)
    monkeypatch.setattr(tape, "jax_fallback_evaluator", lambda model: object())
    with pytest.raises(Refusal, match="evaluator"):
        accepted_domain(m, p, Budget())


def test_recognition_exceptions_are_refusals(monkeypatch):
    from discopt._relax import _chordal_shor_hooks as hooks

    m, _ = network()
    for kind in (KeyError, AttributeError):

        def broken(*a):
            raise kind("malformed expression")

        monkeypatch.setattr(hooks, "recognize", broken)
        args, options, result = hooks.prepare(m, (), {"time_limit": 60})
        assert result is None and options == {"time_limit": 60}


def test_negative_curvature_and_trig_coefficients_refuse():
    m, _ = network()
    m.subject_to(-(m._variables[0] ** 2) <= 4)
    with pytest.raises(Refusal, match="curvature"):
        recognize(m, Budget())
    m, _ = network(polar=True)
    v, w, t, a = m._variables[1:5]
    m.subject_to(v * w * dm.cos(2 * t - 2 * a) <= 1)
    with pytest.raises(Refusal, match="coefficient"):
        recognize(m, Budget())


def test_allowance_bounds_roundoff_and_trig_components():
    from discopt._relax import _chordal_shor_accept as adapter

    # Native accepts a lower-bound violation inside its absolute+relative test.
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    m.subject_to(x * x <= 4)
    m.minimize(x)
    assert verify_point(m, np.array([1 - 5e-5])).ok
    base, _ = network()
    p = recognize(base, Budget())
    b, n, e = accepted_domain(base, p, Budget())
    y = next(i for i, v in enumerate(base._variables) if v.name == "y")
    assert b[y][0] < Q(-4) and b[y][1] > Q(4)
    base._variables[y].lb = 1
    point = {v.name: 0.0 for v in base._variables}
    point.update(y=1 - 5e-5, e=1, g=1 - 5e-5)
    assert witness(base, point)
    p = recognize(base, Budget())
    b, n, e = accepted_domain(base, p, Budget())
    assert b[y][0] <= Q(1 - 5e-5)
    # A singleton equality has its own permitted row residual.
    base.subject_to(base._variables[y] == 1)
    p = recognize(base, Budget())
    b, n, e = accepted_domain(base, p, Budget())
    assert b[y][0] <= Q(1 - 5e-5) and b[y][1] >= Q(1 + 5e-5)
    # Actual floating cancellation: (2^54+x)-2^54 can equal zero at x=1.
    expr = (2.0**54 + x) - 2.0**54
    _, error, _ = adapter.majorants(expr, {id(x): 0}, [(Q(1), Q(2))], Budget())
    assert error[1] >= 1
    # Norm expansion contains both the row tolerance and positive gamma repair.
    assert n[0][1] > Q(1) + Q(1, 10000) + Q(1, 1000000)
    polar, _ = network(polar=True)
    p = recognize(polar, Budget())
    bounds, _, _ = accepted_domain(polar, p, Budget())
    index = {id(v): i for i, v in enumerate(polar._variables)}
    trig = dm.cos(polar._variables[3] - polar._variables[4])
    _, error, _ = adapter.majorants(trig, index, bounds, Budget())
    assert error[1] >= Q(4, 1 << 52)
    assert adapter._TRIG >= Q(4, 1 << 52)


def test_syntactic_screen_refuses_large_affine_and_shared_dags():
    from discopt._relax.chordal_shor import _expression, _screen

    m = dm.Model()
    x = m.continuous("x", lb=-1, ub=1)
    m.minimize(x)
    expr = x
    for i in range(30):
        expr = expr + expr
    m.subject_to(expr <= 1)
    with pytest.raises(Refusal, match="seed"):
        _screen(m)
    v = m.continuous("array", shape=(2,))
    with pytest.raises(Refusal, match="array"):
        _expression(v, {id(v): 0}, Budget(), {})


@pytest.mark.parametrize("rewrite", [False, True], ids=["original", "squared_cone"])
def test_switch_on_model_solve_subprocess(rewrite):
    import inspect
    import json
    import os
    import subprocess
    import sys

    if rewrite:
        # The test requires the certificate to beat the tree's own root bound.
        # Without the interior-point proposal, the local fallback's certificate
        # on this model (-26.3) is weaker than the tree's (-3.5), so it is
        # correctly not installed.
        pytest.importorskip("clarabel")
    script = (
        "import discopt.modeling as dm, json, sys\n"
        + inspect.getsource(network)
        + """
from discopt._relax import _chordal_shor_hooks as hooks
from discopt._relax import soc_rewrite

rewrite = sys.argv[1] == "rewrite"
rewritten_rows = []
real_rewrite = soc_rewrite.rewrite_squared_soc_rows
def traced_rewrite(model, *args, **kwargs):
    rewritten, rows = real_rewrite(model, *args, **kwargs)
    if rows:
        assert len(rewritten._variables) == len(model._variables)
        rewritten_rows.extend(rows)
    return rewritten, rows
soc_rewrite.rewrite_squared_soc_rows = traced_rewrite

real_complete = hooks.complete
def traced_complete(model, result):
    state = hooks._STATES.get().get(id(model))
    if state is not None and state.certificate is not None:
        assert bool(rewritten_rows) == rewrite
        assert bool(state.seeds) == (not rewrite)
        result = real_complete(model, result)
        assert state.acted
        assert result.bound_valid
        assert state.certificate.bound <= result.bound <= -2.0
        if rewrite:
            assert result.bound == state.certificate.bound
            assert result.bound_source == "root_relaxation"
        assert hooks.witness(model, result.x)
        return result
    return real_complete(model, result)
hooks.complete = traced_complete
m, point = network()
# An exact optimum supplies a deterministic incumbent. The node limit tests seed
# consumption on the Python tree without waiting for its open gap to close.
point.update(y=-2.0, g=-2.0)
if rewrite:
    # The w**2 terms cancel in the phasor grammar. The squared-cone pass
    # still recognizes the row's syntax before expansion.
    w = m.continuous("w", lb=0, ub=2)
    e, f = m._variables[1:3]
    m.subject_to(e * e + f * f + w * w <= (w + 1) ** 2)
    point["w"] = 1.0
r = m.solve(time_limit=60, threads=1, max_nodes=1, deterministic=True,
            initial_solution={v: point[v.name] for v in m._variables})
print("RESULT", json.dumps([r.status, r.objective, r.bound, r.bound_source, r.gap_certified]))
n = dm.Model(); x = n.continuous("x", lb=0, ub=1); n.minimize(x)
s = n.solve(time_limit=10, threads=1)
print("REFUSED", json.dumps([s.status, s.objective, s.bound]))
"""
    )
    env = dict(
        os.environ,
        DISCOPT_CHORDAL_SHOR="1",
        DISCOPT_FEATURE_MARKERS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    command = [sys.executable, "-c", script, "rewrite" if rewrite else "original"]
    text = subprocess.check_output(command, env=env, text=True, timeout=45)
    result = json.loads(next(x[7:] for x in text.splitlines() if x.startswith("RESULT ")))
    assert result[0] in ("feasible", "optimal")
    assert result[4] == (result[0] == "optimal")
    assert abs(result[1] + 2) < 1e-4 and result[2] <= result[1]
    assert result[3] in ("root_relaxation", "bnb_tree")
    assert "name=chordal-shor applicable=1 acted=1" in text
    assert "name=chordal-shor applicable=0 acted=0" in text
    if not rewrite:
        off = subprocess.check_output(
            command, env={**env, "DISCOPT_CHORDAL_SHOR": "0"}, text=True, timeout=45,
        )
        assert next(x for x in text.splitlines() if x.startswith("REFUSED")) == next(
            x for x in off.splitlines() if x.startswith("REFUSED")
        )


def test_negative_equality_multiplier_charges_absolute_allowance():
    from discopt._relax.chordal_shor import Row

    p = kernel_problem([Row({}, {}, Q(-1), True, 0, 1)])
    c = check(p, [-1], [], Budget(), objective_free=True, allowances=[Q(2)])
    assert c.exact == -3 and not c.infeasible


def test_screen_unsupported_unary_operation_is_a_refusal():
    from discopt._relax.chordal_shor import _screen

    m = dm.Model()
    x = m.continuous("x", lb=-2, ub=2)
    m.subject_to(abs(x) <= 1)
    m.minimize(x)
    with pytest.raises(Refusal, match="seed"):
        _screen(m)


@pytest.mark.parametrize("positional", [False, True])
def test_recognized_model_without_certificate_keeps_original_call(monkeypatch, positional):
    from discopt._relax import _chordal_shor_hooks as feature
    from discopt._relax import _chordal_shor_ipm as ipm

    model, _ = network()
    clock = [100.0]
    monkeypatch.setattr(feature.time, "monotonic", lambda: clock[0])

    def no_proposal(*args, **kwargs):
        clock[0] += 0.25
        return None

    monkeypatch.setattr(ipm, "propose", no_proposal)
    monkeypatch.setattr(feature, "local_proposal", lambda *args: None)
    args = (60,) if positional else ()
    options = {} if positional else {"time_limit": 60}
    actual_args, actual_options, result = feature.prepare(model, args, options)
    assert result is None and actual_args is args and actual_options is options
    assert id(model) not in feature._STATES.get()
