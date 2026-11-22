"""Exact block decisions, scoped proofs, and independently enclosed planes."""

from fractions import Fraction as Q
from copy import copy
import math
import time

import discopt.modeling as dm
import pytest
from discopt._relax.convexity import rules
from discopt._relax.convexity.lattice import Curvature
from discopt._relax.convexity.termwise import (
    Budget,
    Collector,
    Refuse,
    ONE,
    _log_curvature,
    _log_point,
    affine_range,
    prepare,
    quadratic_minimum,
    valid_context,
    verified_support,
    support_function,
)


@pytest.fixture(autouse=True)
def _switch_default(monkeypatch):
    # The feature is on by default; its tests run with the default.
    monkeypatch.delenv("DISCOPT_TERMWISE_CONVEXITY", raising=False)


def cert(expr, model):
    state = prepare(model, time.perf_counter() + 5)
    assert state is not None
    return state, state.proofs.get(id(expr))


def test_canonical_collector_and_constant_denominator():
    m = dm.Model()
    t = m.continuous(name="t", lb=1, ub=2)
    x = m.continuous(name="x", lb=1, ub=2)
    indices = {id(t): 0, id(x): 1}
    box = {0: (Q(1), Q(2)), 1: (Q(1), Q(2))}
    a = 1 - t + (10 + 0.5 * t) * x / (1 + x)
    b = 1 - t + 10 * x * (1 + x) ** -1 + 0.5 * t * x * (1 + x) ** -1
    for e in (a, b, t * x):
        work = Budget(time.perf_counter() + 5)
        n, d = Collector(indices, work).rational(e)
        assert _log_curvature(n, d, box, work)[0] == Curvature.CONCAVE
    work = Budget(time.perf_counter() + 5)
    with pytest.raises(Refuse):
        Collector(indices, work).rational(x ** (1 - 2**-20))


def test_zero_slopes_and_half_infinite_quadratics():
    box = {0: (Q(1), None)}
    assert affine_range({(): Q(3), (0,): Q(0)}, box) == (3, 3)
    assert quadratic_minimum(Q(0), Q(0), Q(2), Q(1), None) == 2
    assert quadratic_minimum(Q(0), Q(-1), Q(0), Q(1), None) is None
    assert quadratic_minimum(Q(1), Q(-2), Q(1), Q(0), Q(2)) == 0
    assert quadratic_minimum(Q(-1), Q(0), Q(0), Q(0), None) is None


def test_context_bound_does_not_mutate_model_or_use_sign_lps(monkeypatch):
    m = dm.Model()
    t = m.continuous(name="t", lb=0)
    x = m.continuous(name="x", lb=0.1, ub=2)
    m.subject_to(t <= 1)
    atom = dm.log(1 - t + 0.5 * (10 + t) * x / (0.2 + x))
    m.minimize(-atom - dm.log(3 - t))
    declared = float(t.ub)

    def forbidden(*args, **kwargs):
        raise AssertionError("sign LP or interval certificate reached")

    import discopt.solvers.lp_pounce as lp
    import discopt._relax.convexity.certificate as certificate

    monkeypatch.setattr(lp, "solve_lp", forbidden)
    monkeypatch.setattr(certificate, "certify_convex", forbidden)
    objective, mask = rules.classify_model_parts(
        m, use_certificate=True, deadline=time.perf_counter() + 5
    )
    assert objective and all(mask)
    assert float(t.ub) == declared
    assert m._termwise_proofs.box[0][1] > 1
    assert valid_context(m, [0.5, 0.2])
    assert not valid_context(m, [2, 0.2])
    assert not valid_context(m, [math.nan, 0.2])


def test_entropy_unbounded_axes_and_verified_plane():
    m = dm.Model()
    x = m.continuous(name="x", lb=0.1)
    y = m.continuous(name="y", lb=0.1)
    expr = x * (2 + dm.log(3 * x / y))
    m.minimize(expr)
    state, proof = cert(expr, m)
    assert proof is not None and proof.curvature == Curvature.CONVEX
    row = verified_support(proof, state, [2.0, 1.0])
    assert row is not None
    slopes, intercept = row
    # At a rational ratio the reference value is an independently enclosed log.
    for xx, yy in [(2.0, 1.0), (1e12, 5e11), (0.1, 0.1), (5.0, 2.0)]:
        point = [xx, yy]
        true_lower = Q(xx) * (2 + _log_point(3 * Q(xx) / Q(yy), Budget(time.perf_counter() + 5)).lo)
        lhs = sum(Q(v) * Q(point[j]) for j, v in slopes.items()) + Q(intercept)
        assert lhs <= true_lower
    x.lb = 3
    # Recorded boxes do not silently enlarge; changed expression constants
    # invalidate the row even when object identity remains the same.
    original = proof.expression
    proof.expression = 2 * original
    assert verified_support(proof, state, [2.0, 1.0]) is None


def test_log_enclosure_contains_independent_rational_series():
    # log(2) bracket from an exact rational series, independent of fixed-point.
    z = Q(1, 3)
    reference = 2 * sum((z ** (2 * j + 1) / Q(2 * j + 1) for j in range(100)), Q(0))
    enclosed = _log_point(Q(2), Budget(time.perf_counter() + 5))
    assert enclosed.lo < reference < enclosed.hi
    for q in [Q(1), Q(1, 2**1000), Q(2**1000), Q(17, 3)]:
        result = _log_point(q, Budget(time.perf_counter() + 5))
        assert result.lo <= result.hi


def test_domain_rejection_and_budget_atomicity():
    m = dm.Model()
    x = m.continuous(name="x", lb=-1, ub=1)
    m.minimize(x * dm.log(x))
    state = prepare(m)
    assert state is not None and not state.seeds
    state = prepare(m, time.perf_counter() - 1)
    assert state is None


def test_partial_consumer_keeps_residual_and_projects_only_anchor():
    from discopt._relax.uniform_relax import build_uniform_relaxation

    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    atom = dm.log(10 - t + (100 + 0.5 * t) * x / (0.2 + x))
    m.minimize(-atom + dm.sin(x))
    state = prepare(m)
    proof = state.proofs[id(atom)]
    assert verified_support(proof, state, [3.0, 1.5]) is None
    point = [3.0, 1.5]
    assert support_function(proof, state)(point) is not None
    assert point == [3.0, 1.5]
    rel = build_uniform_relaxation(m)
    assert any(spec.support_fn is not None for spec in rel.composite_multivar_specs)
    assert rel.coverage is not None
    objective, _ = rules.classify_model_parts(m)
    assert not objective  # the sine residual prevents complete convexity


def test_the_switch_is_on_by_default():
    import discopt._relax.convexity.termwise as tw

    assert tw.enabled()


@pytest.mark.parametrize("switch", ["0", "false"])
def test_switch_off_does_not_prepare_context(monkeypatch, switch):
    import discopt._relax.convexity.termwise as tw

    monkeypatch.setenv("DISCOPT_TERMWISE_CONVEXITY", switch)

    def forbidden(*args, **kwargs):
        raise AssertionError("default-off path reached the provider")

    monkeypatch.setattr(tw, "prepare", forbidden)
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(x * x)
    assert rules.classify_model_parts(m)[0]
    assert getattr(m, "_termwise_proofs", None) is None


def test_accepted_bound_and_singleton_row_slack_are_in_every_support_box():
    from discopt.validation.feasibility import check_variable_bounds, verify_point
    from discopt._relax.convexity.termwise import certificate_for
    import numpy as np

    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    atom = dm.log(1 + t * x)
    m.minimize(-atom)
    point = np.array([1 - 0.5e-6, 1.0])
    assert check_variable_bounds(m, point)
    state = prepare(m)
    assert id(atom) not in state.proofs  # concavity fails on accepted slack

    m = dm.Model()
    t = m.continuous("t", lb=0.5)
    x = m.continuous("x", lb=1, ub=2)
    m.subject_to(t <= 1)
    atom = dm.log(t * x)
    m.minimize(-1e8 * atom)
    state = prepare(m)
    point = np.array([1 + 0.5e-6, 2 + 1e-6 + 1e-4 * 2])
    assert verify_point(m, point)
    proof = certificate_for(atom, m, [0.5, 1.0], [1.0, 2.0])
    assert proof is not None and proof.contains(point)
    slopes, intercept = verified_support(proof, state, point)
    # The row must remain valid at accepted points outside the exact premise.
    value = _log_point(Q(float(point[0])) * Q(float(point[1])), Budget(time.perf_counter() + 5)).hi
    plane = sum(Q(a) * Q(float(point[j])) for j, a in slopes.items()) + Q(intercept)
    assert plane >= value
    from discopt._relax.convexity import termwise
    from discopt._relax.convexity.termwise import verified_bound

    bound = verified_bound(m, point, time.perf_counter() + 5)
    if termwise._libm_premise():
        assert bound is not None
        assert Q(bound) <= -Q(100_000_000) * value
    else:
        assert bound is None  # the log premise refuses off the audited platforms
    # Keeping the t<=1 premise exact would overstate the bound by about 50
    # at this accepted point, even after widening x's declared upper bound.
    work = Budget(time.perf_counter() + 5)
    exact_premise_lower = -Q(100_000_000) * _log_point(state.box[1][1], work).hi
    accepted_upper = -Q(100_000_000) * _log_point(Q(float(point[0])) * Q(float(point[1])), work).lo
    assert exact_premise_lower > accepted_upper + 1


def test_verified_bound_refuses_missing_objective_and_unsupported_residual():
    from discopt._relax.convexity.termwise import verified_bound

    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    m.subject_to(dm.log(t * x) >= 0)
    prepare(m)
    assert verified_bound(m, [1.5, 1.5], time.perf_counter() + 1) is None
    m.minimize(-dm.log(t * x) + dm.exp(x))
    prepare(m)
    assert verified_bound(m, [1.5, 1.5], time.perf_counter() + 1) is None
    assert verified_bound(m, None, time.perf_counter() + 1) is None
    assert verified_bound(m, [1.5, 1.5], time.perf_counter() - 1) is None


def test_premise_mutations_withdraw_even_an_inside_anchor():
    from discopt._relax.convexity.termwise import certificate_for

    m = dm.Model()
    t = m.continuous("t", lb=0.5)
    x = m.continuous("x", lb=1, ub=2)
    row = t <= 1
    m.subject_to(row)
    atom = dm.log(t * x)
    m.minimize(-atom)
    state, proof = cert(atom, m)
    assert proof is not None
    point = [0.75, 1.5]
    assert verified_support(proof, state, point) is not None
    x.ub = 3
    assert verified_support(proof, state, point) is None
    assert certificate_for(atom, m) is None
    x.ub = 2
    row.body = t - 2
    assert verified_support(proof, state, point) is None
    assert not valid_context(m, point)


def test_retained_zero_dependency_is_in_the_proof_box():
    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    y = m.continuous("y", lb=1, ub=2)
    atom = dm.log(t * x + 0 * y)
    m.minimize(-atom)
    state, proof = cert(atom, m)
    assert proof is not None and set(proof.box) == {0, 1, 2}
    assert verified_support(proof, state, [1.5, 1.5, 1.5]) is not None


def test_new_blocks_do_not_promote_residuals_via_interval_ad(monkeypatch):
    import discopt._relax.convexity.certificate as certificate

    def forbidden(*args, **kwargs):
        raise AssertionError("new exact blocks reached the excluded interval producer")

    monkeypatch.setattr(certificate, "certify_convex", forbidden)
    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(-dm.log(t * x) + dm.sin(x))
    assert not rules.classify_model_parts(m, use_certificate=True)[0]


def test_vector_premise_refuses_the_scalar_bound_without_crashing():
    from discopt._relax.convexity.termwise import verified_bound
    from discopt.modeling.core import Constant
    import numpy as np

    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(-dm.log(t * x))
    m.subject_to(Constant(np.array([1.0, 2.0])) * t <= 5)
    prepare(m)
    assert verified_bound(m, [1.5, 1.5], time.perf_counter() + 1) is None


def test_bare_boolean_consumers_can_keep_the_baseline_verdict():
    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    atom = dm.log(10 - t + (100 + 0.5 * t) * x / (0.2 + x))
    m.minimize(-atom)
    assert rules.classify_model_parts(m)[0]
    state = m._termwise_proofs
    assert not rules.classify_model_parts(m, _termwise=False)[0]
    assert m._termwise_proofs is state
    assert verified_support(state.proofs[id(atom)], state, [1.5, 1.5]) is not None


def test_large_verified_range_does_not_use_native_gradient_enclosures(monkeypatch):
    from discopt._relax import uniform_relax as ur
    from discopt._relax.canonical_expr import canonicalize
    from discopt._relax.model_utils import flat_variable_bounds

    m = dm.Model()
    x = m.continuous("x", lb=1e14, ub=2e14)
    y = m.continuous("y", lb=1e14, ub=2e14)
    m.minimize(x * dm.log(x / y))
    assert prepare(m).acted

    def forbidden(*args, **kwargs):
        raise AssertionError("verified range reached the native enclosure producer")

    monkeypatch.setattr(ur, "_curvature_enclosure", forbidden)
    monkeypatch.setattr(ur, "convex_lift_vertex_enclosure_enabled", lambda: True)
    lo, hi = flat_variable_bounds(m)
    builder = ur._Builder(m, lo, hi)
    assert builder._try_convex_lift(canonicalize(m).objective) is None


def test_serialization_rebuilds_proofs_in_the_new_model():
    from discopt.serialize import dumps, loads

    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(-dm.log(t * x))
    assert prepare(m).acted
    restored = loads(dumps(m))
    assert not hasattr(restored, "_termwise_proofs")
    assert prepare(restored).acted


def _log_product_model():
    model = dm.Model()
    x = model.continuous("x", lb=-1, ub=1)
    t = model.continuous("t", lb=1, ub=2)
    atom = dm.log((x + 2) * t)
    model.minimize(-atom)
    return model, x, atom


def test_late_spatial_classification_drops_termwise_verdict(monkeypatch):
    from discopt import solver

    model, _, _ = _log_product_model()
    classify = solver._classify_model_convexity
    verdicts = []

    def record_classification(current, **kwargs):
        verdict = classify(current, **kwargs)
        if current is model:
            verdicts.append((kwargs.get("_allow_termwise", True), verdict[:2]))
        return verdict

    monkeypatch.setattr(solver, "_classify_model_convexity", record_classification)
    solver.solve_model(
        model, time_limit=12, max_nodes=2, threads=1, deterministic=True,
        skip_convex_check=True, lazy_constraints=lambda *_: [],
    )
    assert (True, (True, True)) in verdicts
    assert verdicts[-1] == (False, (True, False))


def test_failed_local_nlp_does_not_pass_termwise_verdict_to_nlp_bb(monkeypatch):
    from discopt import solver

    model, _, _ = _log_product_model()
    solve_continuous = solver._solve_continuous
    solve_nlp_bb = solver._solve_nlp_bb
    failed_once = False
    nlp_bb_verdicts = []

    def fail_first_local_nlp(*args, **kwargs):
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            return solver.SolveResult(status="error", x=None, objective=None)
        return solve_continuous(*args, **kwargs)

    def record_nlp_bb(*args, **kwargs):
        nlp_bb_verdicts.append(kwargs.get("precomputed_is_convex"))
        return solve_nlp_bb(*args, **kwargs)

    monkeypatch.setattr(solver, "_solve_continuous", fail_first_local_nlp)
    monkeypatch.setattr(solver, "_solve_nlp_bb", record_nlp_bb)
    solver.solve_model(
        model, time_limit=12, max_nodes=2, threads=1, deterministic=True,
        skip_convex_check=True,
    )
    assert failed_once
    assert True not in nlp_bb_verdicts


def _denominator_model():
    source, x, atom = _log_product_model()
    y = source.continuous("y", lb=1e12, ub=2e12)
    source.subject_to(x / y <= 0)
    return source, atom


def test_cleared_row_cannot_supply_termwise_allowances_for_its_source():
    import numpy as np

    from discopt._relax.convexity.termwise import certificate_for, verified_bound
    from discopt._relax.factorable_reform import factorable_reformulate
    from discopt.solvers import _publication
    from discopt.validation.feasibility import verify_point

    source, atom = _denominator_model()
    cleared = factorable_reformulate(source, clear_only=True)
    assert cleared is not source

    point = np.array([0.01, 2.0, 1e12])
    assert verify_point(source, point).ok
    assert not verify_point(cleared, point).ok
    # The cleared row is an ordinary affine premise when solved in its own
    # right. Neither its proof nor a previously cached one applies after lift.
    assert prepare(cleared).acted
    assert certificate_for(atom, cleared) is not None
    scope = _publication.open_solve_route()
    try:
        _publication.apply_lift(source, cleared)
        assert certificate_for(atom, cleared) is None
        assert verified_bound(cleared, [0.0, 2.0, 1e12], time.perf_counter() + 5) is None
        assert prepare(cleared) is None
    finally:
        _publication.close_solve_route(scope)


def test_solve_refuses_termwise_proofs_after_denominator_clearing(monkeypatch):
    from discopt._relax.convexity import termwise
    from discopt.solvers import _publication

    model, _ = _denominator_model()
    prepare_proof = termwise.prepare
    verify_bound = termwise.verified_bound
    preparations_after_lift = []
    bounds_after_lift = []

    def record_preparation(current, *args, **kwargs):
        state = prepare_proof(current, *args, **kwargs)
        if _publication.is_lifted():
            preparations_after_lift.append(state)
        return state

    def record_bound(current, *args, **kwargs):
        bound = verify_bound(current, *args, **kwargs)
        if _publication.is_lifted():
            bounds_after_lift.append(bound)
        return bound

    monkeypatch.setattr(termwise, "prepare", record_preparation)
    monkeypatch.setattr(termwise, "verified_bound", record_bound)
    result = model.solve(time_limit=12, max_nodes=2, threads=1, deterministic=True)
    assert preparations_after_lift and all(state is None for state in preparations_after_lift)
    assert all(bound is None for bound in bounds_after_lift)
    assert result.algorithm_route.startswith("spatial")


def test_shallow_copy_cannot_use_source_proof_state():
    from discopt._relax.convexity.termwise import certificate_for, verified_bound

    model, _, atom = _log_product_model()
    assert prepare(model).acted
    point = [0.0, 2.0]
    deadline = time.perf_counter() + 5
    assert certificate_for(atom, model) is not None
    assert valid_context(model, point)
    assert verified_bound(model, point, deadline) is not None

    copied = copy(model)
    assert copied._termwise_proofs is model._termwise_proofs
    assert certificate_for(atom, copied) is None
    assert not valid_context(copied, point)
    assert verified_bound(copied, point, deadline) is None


def test_expired_context_does_not_inspect_rows_and_all_visits_are_charged():
    class Untouchable:
        def __iter__(self):
            raise AssertionError("expired gate inspected rows")

    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(x*x)
    m._constraints = Untouchable()
    assert prepare(m, time.perf_counter()-1) is None
    from discopt._relax.convexity.termwise import _prepare
    m._constraints = [x+x <= 4]*20
    work = Budget(time.perf_counter()+5, visits=249_998)
    with pytest.raises(Refuse):
        _prepare(m, work)
    assert work.visits == 250_001


def test_affine_underflow_refuses_bound_and_full_solve_does_not_publish_it(monkeypatch):
    import numpy as np
    from discopt.validation.feasibility import verify_point
    from discopt._relax.convexity.termwise import verified_bound
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    m = dm.Model()
    t = m.continuous("t", lb=0.5, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    m.subject_to(1e300*(1e300*(1e-300*(1e-310*t))) <= 1e-10)
    m.minimize(-1e8*dm.log(t*x))
    witness = np.array([2., 2.])
    assert verify_point(m, witness)
    assert prepare(m).acted
    assert verified_bound(m, [1.5,1.5], time.perf_counter()+5) is None
    result = m.solve(time_limit=15, threads=1, deterministic=True, max_nodes=1)
    assert not result.bound_valid or result.bound <= -1e8*math.log(4)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_uncertified_termwise_nlp_falls_back_to_spatial_search(monkeypatch, nonlinear):
    m = dm.Model()
    t = m.continuous("t", lb=0.5, ub=3)
    x = m.continuous("x", lb=0.5, ub=3)
    m.minimize(-dm.log(t*x))
    m.subject_to(t*t+x*x <= 4 if nonlinear else t+x <= 2*math.sqrt(2))
    import discopt.warm_start as ws
    original = ws.prepare_warm_start
    observed = []

    def capture(model, point, **kwargs):
        if kwargs.get("route") == "Spatial B&B":
            observed.append(point)
        return original(model, point, **kwargs)

    monkeypatch.setattr(ws, "prepare_warm_start", capture)
    result = m.solve(time_limit=30, threads=1, deterministic=True)
    assert result.status == "optimal"
    assert result.node_count > 0 and result.bound_valid
    assert result.bound <= -math.log(2)+1e-7
    import numpy as np
    assert observed and np.asarray(observed[0]).shape == (2,)
    assert np.allclose(observed[0], math.sqrt(2), atol=1e-3)


def test_constant_weight_uses_its_proved_child(monkeypatch):
    import discopt._relax.convexity.termwise as tw
    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    atom = dm.log(t*x)
    wrapper = -2*atom
    m.minimize(wrapper)
    original = tw._entropy

    def check(expr, *args):
        assert expr is not wrapper, "proved log was recollected as entropy"
        return original(expr, *args)

    monkeypatch.setattr(tw, "_entropy", check)
    state = prepare(m)
    assert state is not None and id(atom) in state.proofs


def test_activity_marker_ends_after_seconds(monkeypatch, capsys):
    import re
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(-dm.log(t*x))
    assert prepare(m).acted
    assert re.fullmatch(
        r"\[feature\] name=termwiseconvexity applicable=1 acted=1 seconds=\d+\.\d+\n",
        capsys.readouterr().out,
    )


def test_recentred_twin_clears_proofs_and_reports_refusal(monkeypatch, capsys):
    from discopt.solvers._publication import recentred_inner

    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(-dm.log(t*x))

    def check_refusal():
        assert prepare(m) is None
        assert m._termwise_proofs is None
        line, = capsys.readouterr().out.splitlines()
        assert line.startswith("[feature] name=termwiseconvexity applicable=0 acted=0 seconds=")

    assert prepare(m) is not None
    capsys.readouterr()
    with recentred_inner():
        check_refusal()
    assert prepare(m) is not None
    capsys.readouterr()
    m._recentre_inner = True
    check_refusal()


def test_outer_box_checks_size_during_scaled_row_accumulation():
    import random
    from discopt._relax.convexity.termwise import _accepted_linear_rows, _outer_box
    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(-dm.log(t*x))
    rng = random.Random(1701)
    variables = [m.continuous(f"z{j}", lb=0) for j in range(256)]
    for z in variables:
        m.subject_to((rng.randrange(2**52, 2**53)/2**52)*z <= 1)
    m.subject_to(-sum(variables) <= 0)
    state = prepare(m)
    assert state is not None and state.acted
    rows = _accepted_linear_rows(m, state, Budget(time.perf_counter()+10))
    work = Budget(time.perf_counter()+10)
    with pytest.raises(Refuse, match="coefficient size"):
        _outer_box(rows, state.box, work)
    assert work.operations < 20*len(variables)


def test_outer_box_charges_missing_entries_before_accumulating():
    from discopt._relax.convexity.termwise import _outer_box
    reads = []

    class Source(dict):
        def copy(self):
            return self

        def __getitem__(self, key):
            reads.append(key)
            return super().__getitem__(key)

    work = Budget(time.perf_counter()+10, operations=1_999_960)
    with pytest.raises(Refuse, match="proof budget"):
        _outer_box([({j: Q(1) for j in range(20)}, Q(1))],
                   Source({j: (None, None) for j in range(20)}), work)
    assert 0 < len(reads) < 20


def test_verified_bound_pays_the_native_objective_evaluation_error(monkeypatch):
    import numpy as np
    from discopt._relax.convexity import termwise
    from discopt._relax.convexity.termwise import verified_bound
    from discopt.validation.feasibility import verify_point

    def build(objective):
        m = dm.Model()
        t = m.continuous("t", lb=1, ub=2)
        x = m.continuous("x", lb=1, ub=2)
        m.minimize(objective(t, x))
        assert prepare(m).acted
        return m

    # Exactly, the objective is 10 - log(t x) >= 8.61; binary64 loses it in 2**60.
    m = build(lambda t, x: (2**60 + (10 - dm.log(t * x))) - 2**60)
    native = verify_point(m, np.array([2.0, 2.0]), with_objective=True)
    assert native.ok and native.objective == 0
    bound = verified_bound(m, [2.0, 2.0], time.perf_counter() + 5)
    assert bound is None or bound <= native.objective
    # Without cancellation the charge is at rounding scale.
    m = build(lambda t, x: 10 - dm.log(t * x))
    bound = verified_bound(m, [2.0, 2.0], time.perf_counter() + 5)
    if not termwise._libm_premise():
        assert bound is None  # the log premise refuses off the audited platforms
        return
    monkeypatch.setattr(termwise, "_objective_error", lambda *args: Q(0))
    uncharged = verified_bound(m, [2.0, 2.0], time.perf_counter() + 5)
    assert bound is not None and uncharged - 1e-12 <= bound < uncharged


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize("exponents", [(400, 400, 383, -600, -600), (-600, -600, 600, 600)])
def test_a_folded_coefficient_out_of_range_refuses(sense, exponents):
    from discopt._relax.convexity.termwise import verified_bound

    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    y = m.continuous("y", lb=1, ub=2)
    e = 10 - dm.log(t * x)
    # The tape folds the factors outside in: 2**-600 * 2**-600 underflows (or,
    # in the second case, a later factor overflows) although every node value
    # of the stored expression is in range.
    for k in exponents:
        e = (2.0**k * e) + 0
    (m.minimize(e + y) if sense == "min" else m.maximize(-(e + y)))
    assert prepare(m).acted
    assert verified_bound(m, [2.0, 2.0, 1.0], time.perf_counter() + 5) is None
    # The public solve then falls back to the ordinary search, whose bound is
    # its own; none comes from the convexity proof.
    result = m.solve(time_limit=5, threads=1, deterministic=True)
    assert result.bound_source != "convex_proof"


def test_a_bound_above_the_incumbent_is_withdrawn_before_the_gap_test(monkeypatch):
    from discopt._relax.convexity import termwise

    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(10 - dm.log(t * x))
    calls = []

    def above(model, point, deadline):
        calls.append(point)
        return 100.0

    monkeypatch.setattr(termwise, "verified_bound", above)
    result = m.solve(time_limit=10, threads=1, deterministic=True)
    assert calls
    assert not (result.bound_valid and result.bound is not None and result.bound > result.objective)


def test_log_of_a_wide_positive_argument_charges_its_relative_error(monkeypatch):
    from discopt._relax.convexity import termwise
    from discopt._relax.convexity.termwise import verified_bound

    if not termwise._libm_premise():
        pytest.skip("log premise holds only on the audited platforms")
    m = dm.Model()
    t = m.continuous("t", lb=1e-3, ub=1e6)
    x = m.continuous("x", lb=1e-3, ub=1e6)
    # The argument spans 60 binades; its absolute error at the top exceeds
    # its least value, so only the relative error bounds the log.
    m.minimize(-dm.log(t * x))
    assert prepare(m).acted
    point = [1e6, 1e6]
    bound = verified_bound(m, point, time.perf_counter() + 5)
    monkeypatch.setattr(termwise, "_objective_error", lambda *args: Q(0))
    uncharged = verified_bound(m, point, time.perf_counter() + 5)
    assert bound is not None and uncharged - 1e-9 <= bound <= uncharged


@pytest.mark.parametrize("sense", ["min", "max"])
def test_rows_pay_the_absolute_fallback_without_a_jacobian_scale(sense):
    import numpy as np
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    t = m.continuous("t", lb=0.5, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    a = m.continuous("a", lb=0, ub=np.inf)
    b = m.continuous("b", lb=0, ub=np.inf)
    c = 2.0**30
    m.subject_to(c * (a - b) + c * (a - b) + 1e-8 <= 0)
    m.subject_to(1e-7 * (t - 1) <= 0)
    (m.minimize(10 - dm.log(t * x)) if sense == "min" else m.maximize(dm.log(t * x) - 10))
    # The Jacobian scale overflows, so the verifier tests the rows absolutely.
    point = np.array([2.0, 2.0, 1e299, 1e299])
    accepted = verify_point(m, point, with_objective=True)
    assert accepted.ok
    # Any bound from the convexity proof covers the point; the ordinary
    # search's own bound is outside this feature.
    result = m.solve(time_limit=8, threads=1, deterministic=True)
    if result.bound_source == "convex_proof":
        sign = 1 if sense == "min" else -1
        assert sign * result.bound <= sign * accepted.objective


def _reference_log(q):
    from decimal import Decimal, localcontext

    with localcontext() as context:
        context.prec = 200
        return Decimal(q.numerator).ln() - Decimal(q.denominator).ln()


def _decimal(q):
    from decimal import Decimal, localcontext

    with localcontext() as context:
        context.prec = 200
        return Decimal(q.numerator) / Decimal(q.denominator)


@pytest.mark.parametrize(
    "q",
    [
        Q(1), Q(2), Q(1, 2), Q(3), Q(1, 3), Q(5, 3), Q(5, 3) * 2**40, Q(3, 5) / 2**40,
        Q(2**53 + 1, 2**53), Q(2**53 - 1, 2**53), Q(2**64 + 1, 2**64 - 1),
        Q(2**64 - 1, 2**64 + 1), Q(2**200 + 1, 2**200),
        Q(1, 2**1074), Q(2**52 - 1, 2**1074), Q(1, 2**1022), Q(1, 2**5000),
        Q(2**1024 - 2**971), Q(2**5000), Q(2**5000 - 1), Q(10**300), Q(1, 10**300),
        Q(2**61 - 1, 2**60), Q(2**60 + 1, 2**60),
    ],
)
def test_coarse_log_contains_the_exact_logarithm(q):
    from discopt._relax.convexity.termwise import _COARSE_BITS, _coarse_log

    enclosed = _coarse_log(q, Budget(time.perf_counter() + 5))
    exact = _reference_log(q)
    assert _decimal(enclosed.lo) <= exact <= _decimal(enclosed.hi)
    # Each fixed-point step loses at most one unit, ln 2 included once per binade.
    binades = abs(q.numerator.bit_length() - q.denominator.bit_length()) + 1
    assert enclosed.hi - enclosed.lo <= Q(64 + 64 * binades, 2**_COARSE_BITS)
    if q == 1:
        assert enclosed.lo == enclosed.hi == 0


def test_coarse_log_contains_the_exact_logarithm_on_random_rationals():
    import random

    from discopt._relax.convexity.termwise import _coarse_log

    rng = random.Random(7)
    work = Budget(time.perf_counter() + 30)
    for _ in range(500):
        bits = rng.randrange(1, 300), rng.randrange(1, 300)
        q = Q(rng.randrange(1, 2 ** bits[0]), rng.randrange(1, 2 ** bits[1]))
        enclosed = _coarse_log(q, work)
        assert _decimal(enclosed.lo) <= _reference_log(q) <= _decimal(enclosed.hi)
    with pytest.raises(Refuse):
        _coarse_log(Q(0), work)


def _volume(box):
    volume = Q(1)
    for lo, hi in box.values():
        volume *= hi - lo
    return volume


def test_refined_pieces_cover_the_box_and_carry_the_hull_and_the_worst_spread():
    from discopt._relax.convexity.termwise import _PIECES, Enclosure, _refined_argument

    whole = {3: (Q(1, 1000), Q(1000)), 8: (Q(1), Q(2))}
    seen = []

    def piece(narrowed):
        seen.append(narrowed)
        (lo, hi), (c, d) = narrowed[3], narrowed[8]
        # Loose unless column 3 spans less than a factor of 40.
        spread = Q(1, 10**12) * (hi / lo) if hi / lo < 40 else Q(1, 10) / lo
        return Enclosure(lo * c, hi * d), spread

    first = piece(whole)
    hull, spread, pieces = _refined_argument(piece, whole, first, Budget(time.perf_counter() + 5))
    assert 1 < len(pieces) <= _PIECES
    for _, narrowed, _ in pieces:
        assert narrowed.keys() == whole.keys()
        assert all(whole[j][0] <= lo <= hi <= whole[j][1] for j, (lo, hi) in narrowed.items())
    # Every cell of the grid the split points make lies in exactly one piece,
    # and every grid point, which only closed halves cover, in at least one.
    cuts = {j: sorted({e for p in pieces for e in p[1][j]}) for j in whole}
    def inside(point, p):
        return all(p[1][j][0] <= point[j] <= p[1][j][1] for j in whole)
    for a, b in zip(cuts[3], cuts[3][1:]):
        for c, d in zip(cuts[8], cuts[8][1:]):
            assert sum(inside({3: (a + b) / 2, 8: (c + d) / 2}, p) for p in pieces) == 1
    for a in cuts[3]:
        for c in cuts[8]:
            assert any(inside({3: a, 8: c}, p) for p in pieces)
    assert sum(_volume(p[1]) for p in pieces) == _volume(whole)
    for b in seen:
        assert all(whole[j][0] <= lo <= hi <= whole[j][1] for j, (lo, hi) in b.items())
    assert spread == max(p[0] for p in pieces)
    assert hull == Enclosure(min(p[2].lo for p in pieces), max(p[2].hi for p in pieces))
    assert spread < first[1]


def test_refinement_that_cannot_reach_the_target_stays_sound_or_refuses():
    from discopt._relax.convexity.termwise import _PIECES, Enclosure, _refined_argument

    whole = {0: (Q(1), Q(4)), 1: (Q(-1), Q(1))}
    # Never reaches the target: the worst spread over the cover is returned.
    hull, spread, pieces = _refined_argument(
        lambda b: (Enclosure(b[0][0], b[0][1]), Q(1, 3)), whole,
        (Enclosure(Q(1), Q(4)), Q(1, 3)), Budget(time.perf_counter() + 5),
    )
    assert spread == Q(1, 3) and len(pieces) == _PIECES and hull == Enclosure(Q(1), Q(4))
    # A piece without any bound refuses the charge instead of dropping it.
    with pytest.raises(Refuse, match="logarithm domain"):
        _refined_argument(
            lambda b: (Enclosure(Q(1), Q(4)), None if b[0][0] == 1 else Q(0)), whole,
            (Enclosure(Q(1), Q(4)), None), Budget(time.perf_counter() + 5),
        )
    with pytest.raises(Refuse, match="unbounded"):
        _refined_argument(lambda b: None, {0: (None, Q(1))}, (Enclosure(Q(0), Q(1)), None),
                          Budget(time.perf_counter() + 5))


def _arki_argument(x, y):
    return Q(0.77) * x * (Q(3115.6) + y) / (Q(1.33375e-05) + x) - y + 100


def _arki_term(extra_columns=0):
    m = dm.Model()
    x = m.continuous("x", lb=4.9e-5, ub=100)
    y = m.continuous("y", lb=0.025, ub=100)
    others = [m.continuous(f"z{k}", lb=0, ub=1) for k in range(extra_columns)]
    argument = 0.77 * x * (3115.6 + y) / (1.33375e-05 + x) - y + 100
    for z in others:
        argument = argument + 1e-3 * z
    m.minimize(-dm.log(argument))
    variables = [x, y, *others]
    indices = {id(v): j for j, v in enumerate(variables)}
    box = {j: (Q(float(v.lb)), Q(float(v.ub))) for j, v in enumerate(variables)}
    return m, indices, box


def test_the_refined_charge_bounds_the_native_error_of_a_dependent_log_argument(monkeypatch):
    import random

    import numpy as np
    from discopt._relax.convexity import termwise
    from discopt._tape_nlp_evaluator import make_evaluator

    if not termwise._libm_premise():
        pytest.skip("log premise holds only on the audited platforms")
    m, indices, box = _arki_term()
    charge = termwise._objective_error(m, indices, box, Budget(time.perf_counter() + 10))
    monkeypatch.setattr(termwise, "_PIECES", 1)
    loose = termwise._objective_error(m, indices, box, Budget(time.perf_counter() + 10))
    # Interval dependency puts the least argument near 0.0015 over the whole
    # box; its true least value is about 1900.
    assert charge < Q(1, 10**8) < Q(1, 10**5) < loose
    evaluator = make_evaluator(m)
    rng = random.Random(3)
    xs = [4.9e-5 * (100 / 4.9e-5) ** (k / 12) for k in range(13)]
    xs += [rng.uniform(4.9e-5, 100) for _ in range(20)]
    ys = [0.025, 1.0, 50.0, 100.0] + [rng.uniform(0.025, 100) for _ in range(5)]
    for px in xs:
        for py in ys:
            qx, qy = Q(min(max(px, 4.9e-5), 100)), Q(py)
            argument = _arki_argument(qx, qy)
            native = evaluator.evaluate_objective(np.array([float(qx), float(qy)]))
            assert abs(_decimal(Q(native)) + _reference_log(argument)) <= _decimal(charge)


def test_a_log_argument_with_too_many_columns_keeps_the_whole_box_charge(monkeypatch):
    from discopt._relax.convexity import termwise

    if not termwise._libm_premise():
        pytest.skip("log premise holds only on the audited platforms")
    # Exactly _SPLIT_COLUMNS columns still refine; one more keeps the whole box.
    m, indices, box = _arki_term(extra_columns=termwise._SPLIT_COLUMNS - 2)
    work = Budget(time.perf_counter() + 10)
    assert termwise._objective_error(m, indices, box, work) < Q(1, 10**8)
    m, indices, box = _arki_term(extra_columns=termwise._SPLIT_COLUMNS - 1)
    charge = termwise._objective_error(m, indices, box, Budget(time.perf_counter() + 10))
    monkeypatch.setattr(termwise, "_PIECES", 1)
    assert charge == termwise._objective_error(m, indices, box, Budget(time.perf_counter() + 10))
    assert charge > termwise._SPREAD_TARGET


def test_a_positive_bound_below_binary64_still_splits():
    from discopt._relax.convexity import termwise
    from discopt._relax.convexity.termwise import _binades, _split

    tiny = Q(1, 2**1100)  # positive, but float() rounds it to 0
    assert _binades((tiny, Q(100))) > 1000
    low, high = _split((tiny, Q(100)))
    assert low[0] == tiny and low[1] == high[0] and high[1] == Q(100) and tiny < low[1] < 100
    huge = Q(2**1100)  # float() overflows
    low, high = _split((Q(1), huge))
    assert low[1] == high[0] == (1 + huge) / 2
    if not termwise._libm_premise():
        return
    # The split visits every column of the argument, this tiny one too.
    m, indices, box = _arki_term(extra_columns=1)
    box[2] = (tiny, Q(1))
    work = Budget(time.perf_counter() + 10)
    assert termwise._objective_error(m, indices, box, work) < Q(1, 10**8)


def test_the_verified_bound_runs_on_a_fresh_thread_off_the_main_thread(monkeypatch):
    import _thread
    import contextvars
    import threading

    from discopt._relax.convexity import termwise

    m = dm.Model()
    t = m.continuous("t", lb=1, ub=2)
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(10 - dm.log(t * x))
    assert prepare(m).acted
    marker = contextvars.ContextVar("marker")
    calls = []

    def route(*args):
        time.sleep(0.3)  # the caller must wait for the route to end
        calls.append((threading.get_ident(), marker.get()))
        return 1.5

    def from_thread():
        results = []

        def caller():
            marker.set("caller")
            try:
                results.append(termwise.verified_bound(m, [2.0, 2.0], time.perf_counter() + 5))
            except BaseException as exc:  # noqa: BLE001
                results.append(exc)
            results.append((threading.get_ident(), len(calls)))

        worker = threading.Thread(target=caller)
        worker.start()
        worker.join()
        return results

    monkeypatch.setattr(termwise, "_verified_bound", route)
    # Off the main thread: a fresh thread, in a copy of the caller's context,
    # and the caller returns only after the route has ended.
    value, (ident, seen) = from_thread()
    assert value == 1.5 and seen == 1 and calls[-1][1] == "caller" and calls[-1][0] != ident
    # On the main thread, where interrupts arrive: inline, as before.
    if threading.current_thread() is threading.main_thread():
        marker.set("caller")
        assert termwise.verified_bound(m, [2.0, 2.0], time.perf_counter() + 5) == 1.5
        assert calls[-1][0] == threading.get_ident()

    # No thread to spare: inline on the caller's thread.
    def no_thread(*args):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(_thread, "start_new_thread", no_thread)
    value, (ident, seen) = from_thread()
    assert value == 1.5 and calls[-1][0] == ident
    monkeypatch.undo()
    # Errors from the route reach the caller.
    monkeypatch.setattr(termwise, "_verified_bound", lambda *args: 1 / 0)
    assert isinstance(from_thread()[0], ZeroDivisionError)


@pytest.mark.parametrize("shape", ["arki", "disjoint"])
def test_each_piece_encloses_the_argument_over_its_own_box(monkeypatch, shape):
    from discopt._relax.convexity import termwise

    if not termwise._libm_premise():
        pytest.skip("log premise holds only on the audited platforms")
    if shape == "arki":
        m, indices, box = _arki_term()
        exact = _arki_argument
    else:
        # Exactly x, so the pieces' enclosures are disjoint; the absolute error
        # of 2**40 keeps every piece above the target, so all pieces are used.
        m = dm.Model()
        x = m.continuous("x", lb=1, ub=2**20)
        y = m.continuous("y", lb=1, ub=2)
        m.minimize(-dm.log(((x + 2**40) - 2**40) * y))
        indices, box = {id(x): 0, id(y): 1}, {0: (Q(1), Q(2**20)), 1: (Q(1), Q(2))}
        exact = lambda x, y: x * y  # noqa: E731
    seen = []
    original = termwise._refined_argument

    def recording(piece, whole, first, work):
        def recorded(narrowed):
            result = piece(narrowed)
            seen.append((narrowed, result))
            return result
        return original(recorded, whole, first, work)

    monkeypatch.setattr(termwise, "_refined_argument", recording)
    termwise._objective_error(m, indices, box, Budget(time.perf_counter() + 10))
    assert len(seen) >= 2
    for narrowed, (enclosure, _) in seen:
        (xl, xh), (yl, yh) = narrowed[0], narrowed[1]
        for x in (xl, (xl + xh) / 2, xh):
            for y in (yl, (yl + yh) / 2, yh):
                assert enclosure.lo <= exact(x, y) <= enclosure.hi


def test_the_split_charge_covers_a_cancellation_inside_the_log_argument():
    import numpy as np
    from discopt._relax.convexity import termwise
    from discopt._tape_nlp_evaluator import make_evaluator

    if not termwise._libm_premise():
        pytest.skip("log premise holds only on the audited platforms")
    m = dm.Model()
    x = m.continuous("x", lb=2.0**-24, ub=1)
    y = m.continuous("y", lb=1, ub=1)
    # 2**30 + 2**-24 rounds to 2**30: the native argument is 1, not 1 + 2**-24.
    m.minimize(dm.log(1 + (2**30 + x) * y - 2**30))
    indices = {id(x): 0, id(y): 1}
    box = {0: (Q(2) ** -24, Q(1)), 1: (Q(1), Q(1))}
    charge = termwise._objective_error(m, indices, box, Budget(time.perf_counter() + 10))
    evaluator = make_evaluator(m)
    for px in (2.0**-24, 2.0**-23, 2.0**-12, 0.5, 1.0):
        native = evaluator.evaluate_objective(np.array([px, 1.0]))
        exact = _reference_log(1 + Q(px))
        assert abs(_decimal(Q(native)) - exact) <= _decimal(charge)
    assert evaluator.evaluate_objective(np.array([2.0**-24, 1.0])) == 0.0


def test_a_split_that_refuses_keeps_the_whole_box_charge():
    from discopt._relax.convexity import termwise

    if not termwise._libm_premise():
        pytest.skip("log premise holds only on the audited platforms")
    m = dm.Model()
    x = m.continuous("x", lb=4.9e-5, ub=100)
    y = m.continuous("y", lb=0.025, ub=100)
    z = m.continuous("z", lb=1, ub=1)
    w = m.continuous("w", lb=0, ub=1)
    inner = dm.log(0.77 * x * (3115.6 + y) / (1.33375e-05 + x) - y + 100)
    # Inside a piece the inner log is not refined, so its argument's enclosure
    # reaches below zero there; the whole box, refined once, stays valid.
    m.minimize(-dm.log((2**30 + inner) * z - 2**30 + w))
    variables = [x, y, z, w]
    indices = {id(v): j for j, v in enumerate(variables)}
    box = {j: (Q(float(v.lb)), Q(float(v.ub))) for j, v in enumerate(variables)}
    charge = termwise._objective_error(m, indices, box, Budget(time.perf_counter() + 10))
    assert 0 < charge < Q(1, 10**4)

