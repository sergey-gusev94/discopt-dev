"""Observable source-certificate contracts, including the actual NL reader."""

import copy
import functools
import itertools
import math
import time
from fractions import Fraction
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import reciprocal_resource as rc


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv("DISCOPT_RECIPROCAL_RESOURCE_CERTIFICATE", "1")


@pytest.fixture(autouse=True)
def no_leftover_role1_deadline():
    """Start without a role-1 deadline that an earlier test may have left set."""
    from discopt import solver

    token = solver._ROLE1_DEADLINE.set(None)
    yield
    solver._ROLE1_DEADLINE.reset(token)


def small(costs=(6000.0, 12000.0), choices=(3.0, 6.0), budget=9.0, integer=False):
    m = dm.Model("arbitrary renamed source")
    xs, zs = [], []
    for r, c in enumerate(costs):
        x = m.continuous(f"length{r}", lb=min(choices), ub=max(choices))
        z = [
            (m.integer(f"s{r}_{k}", lb=0, ub=1) if integer else m.binary(f"s{r}_{k}"))
            for k in range(len(choices))
        ]
        m.subject_to(sum(z) == 1)
        m.subject_to(x == sum(d * v for d, v in zip(choices, z)))
        xs.append(x)
        zs.append(z)
    m.subject_to(sum(xs) <= budget)
    m.minimize(sum(c / x for c, x in zip(costs, xs)))
    # Python sum introduces a zero Constant: use the supported complete grammar.
    expr = costs[0] / xs[0]
    for c, x in zip(costs[1:], xs[1:]):
        expr = expr + c / x
    m.minimize(expr)
    return m, xs, zs


def attempt(m, **kwargs):
    now = time.perf_counter()
    return rc.try_solve(
        m, started=now, deadline=now + 30.0, gap_tolerance=1e-4, abs_gap_tolerance=None, **kwargs
    )


def test_actual_loaded_source_ordinary_delivery():
    m = dm.from_nl(str(Path(__file__).parent / "fixtures/reciprocal_resource.nl"))
    r = m.solve(time_limit=30, threads=1)
    assert r.algorithm_route == "reciprocal-resource-source-certificate"
    assert r.status == "optimal" and r.bound_valid and r.gap_certified
    exact = Fraction(101287662765296205629, 844424930131968)
    assert Fraction(r.bound) <= exact <= Fraction(r.objective)
    assert r.bound != r.objective and r.node_count == 0
    assert len(r.x) == 480 and r._model is m and m._last_solve_result is r
    from discopt.validation.feasibility import verify_point

    flat = np.array([r.x[v.name].item() for v in m._variables])
    assert verify_point(m, flat, with_objective=True).ok
    assert r.wall_time > 0 and 0 < r.rust_time < r.wall_time
    assert r.python_time + r.rust_time == r.wall_time
    assert r.solver_stats["gap_criterion"] == "absolute"
    assert r._judged_gap_tolerances == (1e-4, 1e-6)
    assert r.termination == "gap" and r.bound_source == "root_relaxation"


def _marker_lines(capfd):
    out = capfd.readouterr().out.splitlines()
    return [ln.split(" seconds=")[0] for ln in out if "reciprocal-resource-certificate" in ln]


def test_marker_line_reports_each_attempt(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = dm.from_nl(str(Path(__file__).parent / "fixtures/reciprocal_resource.nl"))
    m.solve(time_limit=30, threads=1)
    m, xs, zs = small(budget=1.0)
    assert attempt(m) is None
    m = dm.Model()
    m.minimize(m.continuous("x", lb=1, ub=2))
    assert attempt(m) is None
    name = "[feature] name=reciprocal-resource-certificate"
    assert _marker_lines(capfd) == [
        f"{name} applicable=1 acted=1",
        f"{name} applicable=1 acted=0",
        f"{name} applicable=0 acted=0",
    ]


def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_RECIPROCAL_RESOURCE_CERTIFICATE", "0")
    m, xs, zs = small()
    m.solve(time_limit=30, threads=1)
    assert _marker_lines(capfd) == []


@pytest.mark.parametrize("power", [60, 62])
def test_native_objective_must_agree_with_the_certified_value(power):
    # Exactly, ((6000/x + t) - t) is 6000/x. In floating point it is not.
    m, xs, _ = small()
    t = 2.0**power / xs[0]
    m.minimize(((6000.0 / xs[0] + t) - t) + 12000.0 / xs[1])
    assert attempt(m) is None


def test_renamed_permuted_and_changed_coefficients():
    m, xs, zs = small(costs=(6100.0, 12100.0))
    # Permute rows and expression order, with no fixture/name/position admission.
    m._constraints.reverse()
    m.minimize(12100.0 / xs[1] + 6100.0 / xs[0])
    r = m.solve(time_limit=30)
    values = [
        Fraction(c) / Fraction(d) + Fraction(e) / Fraction(f)
        for d, f in itertools.product((3, 6), repeat=2)
        if d + f <= 9
        for c, e in [(6100, 12100)]
    ]
    assert Fraction(r.bound) <= min(values) <= Fraction(r.objective)
    assert r.algorithm_route == "reciprocal-resource-source-certificate"


@pytest.mark.parametrize(
    "cost,choices,budget",
    [
        (-60.0, (3.0, 6.0), 3.0),
        (0.0, (3.0, 6.0), 3.0),
        (6000.0, (3.0, 3.0, 6.0), 3.0),
        (8190.0, (3.0, 6.0), 3.0),
    ],
)
def test_signed_zero_duplicate_and_tied_choices(cost, choices, budget):
    m, _, _ = small((cost,), choices, budget)
    r = attempt(m)
    assert r is not None and r.gap_certified
    expected = min(Fraction(cost) / Fraction(d) for d in choices if d <= budget)
    assert Fraction(r.bound) <= expected <= Fraction(r.objective)


def test_explicit_integer_unit_selectors():
    m, _, _ = small(integer=True)
    assert attempt(m) is not None


@pytest.mark.parametrize(
    "mutation",
    [
        "continuous",
        "fractional_box",
        "bad_length_box",
        "missing_link",
        "missing_onehot",
        "wrong_onehot",
        "extra_infeasible",
        "extra_variable",
        "extra_objective",
        "max",
        "offset",
        "nonlinear_extra",
    ],
)
def test_source_mutations_refuse(mutation):
    m, xs, zs = small()
    if mutation == "continuous":
        zs[0][0].var_type = dm.VarType.CONTINUOUS
    elif mutation == "fractional_box":
        zs[0][0].ub = 0.5
    elif mutation == "bad_length_box":
        xs[0].lb = 0
    elif mutation == "missing_link":
        del m._constraints[1]
    elif mutation == "missing_onehot":
        del m._constraints[0]
    elif mutation == "wrong_onehot":
        m._constraints[0] = 2 * zs[0][0] + zs[0][1] == 1
    elif mutation == "extra_infeasible":
        m.subject_to(xs[1] <= 3)
    elif mutation == "extra_variable":
        m.continuous("unowned", lb=0, ub=1)
    elif mutation == "extra_objective":
        m.minimize(m._objective.expression + xs[0])
    elif mutation == "max":
        m.maximize(m._objective.expression)
    elif mutation == "offset":
        m.minimize(m._objective.expression + 1)
    else:
        m.subject_to(xs[0] * xs[1] <= 100)
    assert attempt(m) is None


def test_all_supported_extra_rows_checked():
    m, xs, _ = small()
    m.subject_to(2 * xs[0] + xs[1] <= 12)
    assert attempt(m) is not None
    m.subject_to(xs[1] <= 3)
    assert attempt(m) is None


@pytest.mark.parametrize("budget", [8.0, 10.0, 5.0])
def test_nonattainment_is_refusal_never_infeasibility(budget):
    m, _, _ = small(budget=budget)
    assert attempt(m) is None


def test_false_producer_minimum_is_independently_rejected(monkeypatch):
    m, _, _ = small()
    monkeypatch.setattr(rc, "min", lambda values: max(values), raising=False)
    assert attempt(m) is None


def test_native_point_rejection_is_refusal(monkeypatch):
    from discopt.validation import feasibility

    m, _, _ = small()
    monkeypatch.setattr(
        feasibility, "verify_point", lambda *a, **kw: feasibility.VerifyResult(False)
    )
    assert attempt(m) is None


def test_copy_repeat_source_and_point_mutation():
    m, xs, _ = small()
    a = m.solve(time_limit=30)
    a.x[xs[0].name][...] = 100
    b = m.solve(time_limit=30)
    assert b.value(xs[0]) == 3 and b.x is not a.x
    clone = copy.deepcopy(m)
    assert clone.solve(time_limit=30).objective == b.objective
    # Direct DAG mutation must not reuse the evaluator or certificate.
    node = m._objective.expression.left
    node.left.value[...] = 1
    changed = attempt(m)
    assert changed is not None and changed.objective != b.objective
    assert Fraction(changed.bound) <= Fraction(6001, 3) <= Fraction(changed.objective)
    node.left.value[...] = 6000
    assert attempt(m) is not None
    m.subject_to(xs[1] <= 3)
    assert attempt(m) is None


@pytest.mark.parametrize("kind", ["deadline", "work", "bits", "dimensions", "storage", "depth"])
def test_resource_refusal(monkeypatch, kind):
    m, xs, _ = small()
    if kind == "deadline":
        now = time.perf_counter()
        assert (
            rc.try_solve(m, started=now, deadline=now, gap_tolerance=1e-4, abs_gap_tolerance=None)
            is None
        )
        return
    if kind == "work":
        monkeypatch.setattr(rc, "_MAX_WORK", 5)
    elif kind == "bits":
        m.minimize(math.ldexp(1.0, -500) / xs[0] + 12000.0 / xs[1])
    elif kind == "dimensions":
        monkeypatch.setattr(rc, "_MAX_COLUMNS", 2)
    elif kind == "storage":
        # Hits the pre-build n^2 cap without constructing 1000 expressions.
        m._variables.extend(m._variables * 170)
    else:
        expr = m._objective.expression
        for _ in range(130):
            expr = -expr
        m.minimize(expr)
    assert attempt(m) is None


def test_inherited_deadline_refusal(monkeypatch):
    from discopt import debug, solver
    from discopt._relax.deadline import deadline_scope

    m, _, _ = small()
    # These deadlines belong to an enclosing solve_model.
    monkeypatch.setattr(debug._TLS, "depth", 1, raising=False)
    with deadline_scope(0):
        assert attempt(m) is None
    token = solver._ROLE1_DEADLINE.set(time.perf_counter() - 1)
    try:
        assert attempt(m) is None
    finally:
        solver._ROLE1_DEADLINE.reset(token)
    assert attempt(m) is not None


def test_deadlines_left_outside_a_solve_are_ignored():
    # A role-1 or global deadline outside any solve is a leftover, for example
    # from a caller that set the context variable and never reset it.
    from discopt import solver
    from discopt._relax.deadline import deadline_scope
    from discopt.modeling import core

    m, _, _ = small()
    token = solver._ROLE1_DEADLINE.set(time.perf_counter() - 1)
    try:
        with deadline_scope(0):
            r = m.solve(time_limit=30)
        # Owning another model, as nonlinear_to_pwl's solve does, is not a solve.
        with core._solve_owns_model(dm.Model()):
            owned = m.solve(time_limit=30)
    finally:
        solver._ROLE1_DEADLINE.reset(token)
    for result in (r, owned):
        assert result.algorithm_route == "reciprocal-resource-source-certificate"
        assert result.status == "optimal"


def test_endpoint_direction_and_strict_zero_gap():
    for q in [
        Fraction(1, 3),
        Fraction(-1, 3),
        Fraction(1, 2**1100),
        Fraction(-1, 2**1100),
        Fraction(1) + Fraction(1, 2**54),
    ]:
        assert Fraction(rc._endpoint(q, False)) <= q <= Fraction(rc._endpoint(q, True))
    for q in [Fraction(10**400), Fraction(10**19), Fraction(-(10**19))]:
        with pytest.raises((rc._Refuse, OverflowError)):
            rc._endpoint(q, False)
    m = dm.from_nl(str(Path(__file__).parent / "fixtures/reciprocal_resource.nl"))
    now = time.perf_counter()
    assert (
        rc.try_solve(m, started=now, deadline=now + 30, gap_tolerance=0, abs_gap_tolerance=0)
        is None
    )


@pytest.mark.parametrize("flag", [None, "0", "true", "01"])
def test_exact_switch_only(monkeypatch, flag):
    m, _, _ = small()
    if flag is None:
        monkeypatch.delenv("DISCOPT_RECIPROCAL_RESOURCE_CERTIFICATE", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_RECIPROCAL_RESOURCE_CERTIFICATE", flag)
    monkeypatch.setattr(rc, "try_solve", lambda *a, **kw: pytest.fail("OFF discovered source"))
    # Stop at the ordinary solver seam so this test checks routing, not search.
    from discopt import solver

    monkeypatch.setattr(solver, "solve_model", lambda *a, **kw: dm.SolveResult(status="time_limit"))
    assert m.solve(time_limit=0).status == "time_limit"


def test_source_changed_during_native_validation_aborts(monkeypatch):
    from discopt.validation import feasibility

    m, _, _ = small()
    real = feasibility.verify_point
    coefficient = m._objective.expression.left.left
    old = coefficient.value.copy()

    def mutate(*args, **kwargs):
        verdict = real(*args, **kwargs)
        coefficient.value[...] = 1
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", mutate)
    try:
        with pytest.raises(ValueError, match="source changed"):
            attempt(m)
    finally:
        coefficient.value[...] = old


def test_deadline_spent_in_native_validation_refuses(monkeypatch):
    from discopt.validation import feasibility

    m, _, _ = small()
    real = feasibility.verify_point
    now = time.perf_counter()
    clock = [now]
    monkeypatch.setattr(rc.time, "perf_counter", lambda: clock[0])

    def expire(*args, **kwargs):
        verdict = real(*args, **kwargs)
        clock[0] = now + 31
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", expire)
    assert (
        rc.try_solve(m, started=now, deadline=now + 30, gap_tolerance=1e-4, abs_gap_tolerance=None)
        is None
    )


@pytest.mark.parametrize(
    "option",
    [
        dict(max_nodes=0),
        dict(node_callback=lambda *a: None),
        dict(nlp_bb=True),
        dict(solver="pounce"),
    ],
)
def test_requested_route_or_callbacks_are_not_bypassed(monkeypatch, option):
    from discopt import solver

    m, _, _ = small()
    monkeypatch.setattr(rc, "try_solve", lambda *a, **kw: pytest.fail("route bypass"))
    monkeypatch.setattr(
        solver,
        "solve_model",
        functools.wraps(solver.solve_model)(lambda *a, **kw: dm.SolveResult(status="time_limit")),
    )
    assert m.solve(time_limit=0, **option).status == "time_limit"


@pytest.mark.parametrize("phase", ["snapshot", "restoration"])
def test_owner_work_shares_certificate_deadline(monkeypatch, phase):
    import contextlib

    from discopt import solver
    from discopt.modeling import core

    m, _, _ = small()
    clock = [time.perf_counter()]
    monkeypatch.setattr(core._time, "perf_counter", lambda: clock[0])
    original = core._solve_owns_model

    @contextlib.contextmanager
    def spend(model):
        with original(model) as owner:
            if phase == "snapshot":
                clock[0] += 31
            yield owner
        if phase == "restoration":
            clock[0] += 31

    monkeypatch.setattr(core, "_solve_owns_model", spend)
    monkeypatch.setattr(
        solver,
        "solve_model",
        functools.wraps(solver.solve_model)(lambda *a, **kw: dm.SolveResult(status="time_limit")),
    )
    result = m.solve(time_limit=30)
    assert result.status == "time_limit" and not result.gap_certified
    assert m._last_solve_result is None


@pytest.mark.parametrize("price", [-1, float("nan"), 1 << 300])
def test_untrusted_price_refuses_invalid_proposals(monkeypatch, price):
    m, _, _ = small()
    monkeypatch.setattr(rc, "_PRICE", price)
    assert attempt(m) is None


@pytest.mark.parametrize(
    "edit",
    [
        "duplicate_name",
        "rename",
        "index",
        "size",
        "variable_placeholder",
        "objective_placeholder",
        "unattached_gdp",
    ],
)
def test_native_time_metadata_mutation_aborts(monkeypatch, edit):
    from discopt.validation import feasibility

    m, xs, zs = small()
    real = feasibility.verify_point

    def mutate(*args, **kwargs):
        verdict = real(*args, **kwargs)
        if edit == "duplicate_name":
            xs[0].name = zs[0][0].name
        elif edit == "rename":
            xs[0].name = "new_name"
        elif edit == "index":
            xs[0]._index = 1
        elif edit == "size":
            xs[0]._size = 2
        elif edit == "variable_placeholder":
            xs[0]._is_placeholder = True
        elif edit == "objective_placeholder":
            m._objective._is_placeholder = True
        else:
            m.disjunction([[xs[0] >= 6]])
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", mutate)
    with pytest.raises(ValueError, match="source changed"):
        attempt(m)


def test_native_gate_refreshes_existing_objective_cache(monkeypatch):
    from discopt._repr_cache import readonly_model_repr
    from discopt.validation import feasibility

    m, _, _ = small()
    readonly_model_repr(m)
    constant = m._objective.expression.left.left
    monkeypatch.setattr(constant, "value", np.asarray(1.0))
    native_values = []
    real = feasibility.verify_point

    def observe(*args, **kwargs):
        verdict = real(*args, **kwargs)
        native_values.append(verdict.objective)
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", observe)
    result = m.solve(time_limit=30)
    assert result.algorithm_route == "reciprocal-resource-source-certificate"
    assert native_values == [float(Fraction(6001, 3))]
    assert Fraction(result.bound) <= Fraction(6001, 3) <= Fraction(result.objective)


def test_native_gate_refreshes_existing_row_cache(monkeypatch):
    from discopt._repr_cache import readonly_model_repr
    from discopt.modeling.core import BinaryOp, Constant
    from discopt.validation import feasibility

    m, _, zs = small()
    # Exact affine identity; finite native evaluation must still judge the
    # current floating row, whose cancellation changes after the in-place edit.
    a = zs[0][0]
    coefficient = Constant(0.0)
    term = BinaryOp("*", coefficient, a)
    m.subject_to(((term + a) - term) - a == 0)
    readonly_model_repr(m)
    monkeypatch.setattr(coefficient, "value", np.asarray(float(2**53)))
    native_verdicts = []
    real = feasibility.verify_point

    def observe(*args, **kwargs):
        verdict = real(*args, **kwargs)
        native_verdicts.append(verdict)
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", observe)
    assert attempt(m) is None
    assert native_verdicts and not native_verdicts[0].ok
    assert "row" in native_verdicts[0].reason


def test_attached_debugger_receives_stop_request(monkeypatch):
    from discopt import debug
    from discopt.debug.engine import Control

    class Frontend:
        def __init__(self):
            self.events = []

        def interact(self, context, session):
            self.events.append(str(context.checkpoint))
            return Control.QUIT

    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    m, _, _ = small()
    frontend = Frontend()
    session = debug.DebugSession(frontend)
    with debug.attach(session):
        result = m.solve(time_limit=10, threads=1, max_nodes=1)
    assert result.termination == "interrupted"
    assert frontend.events and session.stop_requested
    assert result.algorithm_route != "reciprocal-resource-source-certificate"


def test_actual_native_timing_credits_survive_owner():
    from discopt import _timing

    m, _, _ = small()
    before = _timing.snapshot()
    result = m.solve(time_limit=30)
    spent = _timing.since(before)
    assert spent["rust"] > 0
    assert result.rust_time == spent["rust"] + spent["pounce"]
    assert result.python_time + result.rust_time == result.wall_time
    assert result.pounce_time <= result.rust_time


def test_refusal_does_not_leave_a_prior_source_native_memo(monkeypatch):
    from discopt._repr_cache import readonly_model_repr
    from discopt.validation import feasibility

    m, _, _ = small()
    real = feasibility.verify_point
    coefficient = m._objective.expression.left.left
    old = coefficient.value.copy()

    def mutate(*args, **kwargs):
        verdict = real(*args, **kwargs)
        coefficient.value[...] = 1
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", mutate)
    try:
        with pytest.raises(ValueError, match="source changed"):
            attempt(m)
        assert "_readonly_repr_cache" not in m.__dict__
        fresh = readonly_model_repr(m)
        assert fresh.evaluate_objective(np.array([3.0, 1.0, 0.0, 6.0, 0.0, 1.0])) == float(
            Fraction(6001, 3)
        )
    finally:
        coefficient.value[...] = old
        m.__dict__.pop("_readonly_repr_cache", None)


@pytest.mark.parametrize("edit", ["duplicate_name", "unattached_gdp"])
def test_invalid_native_time_source_edit_cannot_enter_fallback(monkeypatch, edit):
    from discopt.validation import feasibility

    m, xs, zs = small()
    real = feasibility.verify_point

    def mutate(*args, **kwargs):
        verdict = real(*args, **kwargs)
        if edit == "duplicate_name":
            xs[0].name = zs[0][0].name
        else:
            m.disjunction([[xs[0] >= 6]])
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", mutate)
    with pytest.raises(ValueError, match="source changed"):
        m.solve(time_limit=30)


def test_bounded_reauthentication_precedes_general_model_validation(monkeypatch):
    from discopt.validation import feasibility

    m, xs, _ = small()
    real = feasibility.verify_point

    def mutate(*args, **kwargs):
        verdict = real(*args, **kwargs)
        # Unsupported current bounds must be refused before general validation
        # can broadcast/copy them. Two elements stand in for an arbitrary size.
        xs[0]._lb = np.array([3.0, 3.0])
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", mutate)
    monkeypatch.setattr(m, "validate", lambda: pytest.fail("unbounded validation before refusal"))
    with pytest.raises(ValueError, match="source could not be reauthenticated"):
        attempt(m)


def test_native_callback_wrappers_release_the_evaluator(monkeypatch):
    import gc
    import weakref

    references = []
    original = rc._timed_native

    def observe(method):
        references.append(weakref.ref(method.__self__))
        return original(method)

    monkeypatch.setattr(rc, "_timed_native", observe)
    m, _, _ = small()
    enabled = gc.isenabled()
    gc.disable()
    try:
        assert attempt(m) is not None
        assert references and all(ref() is None for ref in references)
    finally:
        if enabled:
            gc.enable()


def test_uninterpreted_native_builder_is_not_source_admission():
    m, _, _ = small()
    m._get_builder()
    assert m._builder is not None and m._num_builder_constraint_rows() == 0
    assert attempt(m) is None


@pytest.mark.parametrize("source", ["affine_row", "reciprocal_sum"])
def test_equivalent_native_time_expression_edit_aborts(monkeypatch, source):
    from discopt.modeling.core import BinaryOp, Constant
    from discopt.validation import feasibility

    m, xs, zs = small()
    coefficient = Constant(0.0)
    if source == "affine_row":
        a = zs[0][0]
        term = BinaryOp("*", coefficient, a)
        m.subject_to(((term + a) - term) - a == 0)
    else:
        term = BinaryOp("/", coefficient, xs[0])
        m.minimize(((6000 / xs[0] + term) - term) + 12000 / xs[1])
    old = coefficient.value.copy()
    real = feasibility.verify_point
    observations = []

    def mutate(*args, **kwargs):
        verdict = real(*args, **kwargs)
        observations.append((verdict, args[1].copy()))
        coefficient.value[...] = float(2**60)
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", mutate)
    # The downstream solver must never consume a temporary changed source.
    from discopt import solver

    monkeypatch.setattr(
        solver, "solve_model", lambda *a, **kw: pytest.fail("changed-source fallback")
    )
    try:
        with pytest.raises(ValueError, match="source changed"):
            m.solve(time_limit=30)
        before, point = observations[0]
        assert before.ok and m._last_solve_result is None
        after = real(m, point, with_objective=True)
        if source == "affine_row":
            assert not after.ok and "row" in after.reason
        else:
            assert after.ok and after.objective != before.objective
    finally:
        coefficient.value[...] = old
        m.__dict__.pop("_readonly_repr_cache", None)


@pytest.mark.parametrize("native_exit", ["verdict", "rejection", "exception"])
def test_native_source_objective_replacement_cannot_reach_fallback(monkeypatch, native_exit):
    from discopt import solver
    from discopt.validation import feasibility

    m, xs, _ = small()
    original = m._objective
    real = feasibility.verify_point

    def replace(*args, **kwargs):
        verdict = real(*args, **kwargs)
        assert verdict.ok
        m.minimize(1 / xs[0])
        if native_exit == "exception":
            raise ValueError("native callback failed after source replacement")
        if native_exit == "rejection":
            return feasibility.VerifyResult(
                False, reason="native rejection after source replacement"
            )
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", replace)
    monkeypatch.setattr(
        solver, "solve_model", lambda *a, **kw: pytest.fail("changed-source fallback")
    )
    with pytest.raises(ValueError, match="source changed"):
        m.solve(time_limit=30)
    assert m._objective is original and m._last_solve_result is None


def test_expired_native_attempt_does_not_enter_fallback(monkeypatch):
    from discopt import solver
    from discopt.validation import feasibility

    m, _, _ = small()
    real = feasibility.verify_point
    now = time.perf_counter()
    clock = [now]
    monkeypatch.setattr(rc.time, "perf_counter", lambda: clock[0])

    def expire(*args, **kwargs):
        verdict = real(*args, **kwargs)
        clock[0] = now + 31
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", expire)
    monkeypatch.setattr(solver, "solve_model", lambda *a, **kw: pytest.fail("expired fallback"))
    result = m.solve(time_limit=30)
    assert result.status == "time_limit" and result.termination == "time_limit"
    assert result.x is None and result.bound is None and not result.gap_certified
    assert result.wall_time == 31 and m._last_solve_result is None


@pytest.mark.parametrize("refusal", ["native", "nonattainment"])
def test_refused_attempt_cost_survives_fallback(monkeypatch, refusal):
    from discopt import _timing, solver

    m, _, _ = small(budget=9.0 if refusal == "native" else 10.0)
    if refusal == "native":
        # The native check runs for real, so its work is charged; its verdict
        # then fails. A cancelling 2**53 row no longer makes it fail: on this
        # base, Model.solve's validate() rewrites like terms exactly, to 0.
        from discopt.validation import feasibility

        real_verify = feasibility.verify_point

        def reject(*args, **kwargs):
            verdict = real_verify(*args, **kwargs)
            return feasibility.VerifyResult(False, verdict.objective, "rejected by the test")

        monkeypatch.setattr(feasibility, "verify_point", reject)
    attempted = []
    real = rc.try_solve

    @functools.wraps(real)
    def observe(*args, **kwargs):
        started = time.perf_counter()
        result = real(*args, **kwargs)
        attempted.append(time.perf_counter() - started)
        assert result is None
        return result

    monkeypatch.setattr(rc, "try_solve", observe)
    # Isolate the owning timing boundary; the attempted verifier/native gate is
    # real. This seam supplies no incumbent, bound or certificate.
    monkeypatch.setattr(
        solver,
        "solve_model",
        functools.wraps(solver.solve_model)(lambda *a, **kw: dm.SolveResult(status="time_limit")),
    )
    before = _timing.snapshot()
    started = time.perf_counter()
    result = m.solve(time_limit=30)
    elapsed = time.perf_counter() - started
    spent = _timing.since(before)
    assert 0 < result.wall_time <= elapsed
    assert attempted and result.wall_time >= sum(attempted)
    assert result.python_time + result.rust_time == result.wall_time
    assert result.rust_time == spent["rust"] + spent["pounce"]
    if refusal == "native":
        assert result.rust_time > 0
    assert result.x is None and result.bound is None and not result.gap_certified


@pytest.mark.parametrize("refusal", ["unsupported", "nonattainment", "native_error"])
@pytest.mark.parametrize("status", ["feasible", "time_limit"])
def test_expired_fallback_keeps_result_and_owner_metadata(monkeypatch, refusal, status):
    from discopt import solver
    from discopt._evaluator_cache import solution_state_fingerprint
    from discopt.modeling import core
    from discopt.validation import feasibility

    m, xs, zs = small(budget=10.0)
    if refusal == "unsupported":
        m.minimize(xs[0] + xs[1])
    elif refusal == "native_error":
        m, xs, zs = small()
        monkeypatch.setattr(
            feasibility,
            "verify_point",
            lambda *a, **kw: (_ for _ in ()).throw(ValueError("native gate failed")),
        )
    point = {v.name: np.asarray(0.0) for v in m._variables}
    for x, group, choice in zip(xs, zs, (0, 1)):
        point[x.name] = np.asarray((3.0, 6.0)[choice])
        point[group[choice].name] = np.asarray(1.0)
    fallback = dm.SolveResult(
        status=status,
        x=point,
        objective=9.0 if refusal == "unsupported" else 4000.0,
        bound=0.0,
        node_count=7,
        root_bound=0.0,
        bound_valid=True,
        bound_source="root_relaxation",
        termination="time_limit",
        gap=1.0,
        algorithm_route="reciprocal-resource-source-certificate",
        solver_stats={"ordinary": 3.0},
        constraint_duals={"ordinary": np.asarray(2.0)},
    )
    fallback._model = m
    original_objective = m._objective
    clock = [time.perf_counter()]
    entry = clock[0]
    monkeypatch.setattr(core._time, "perf_counter", lambda: clock[0])
    real_attempt = rc.try_solve
    attempts = []

    def refuse(*a, **kw):
        result = real_attempt(*a, **kw)
        assert result is None
        attempts.append(True)
        clock[0] += 2.0
        return result

    monkeypatch.setattr(rc, "try_solve", refuse)
    budgets = []

    def ordinary(model, **kw):
        budgets.append(kw["time_limit"])
        clock[0] = entry + 31.0
        return fallback

    monkeypatch.setattr(solver, "solve_model", functools.wraps(solver.solve_model)(ordinary))
    # Isolate final-owner/result policy from independent ordinary primal repair.
    result = m.solve(time_limit=30, verify_incumbent=False)
    assert attempts and budgets and 0 < budgets[0] <= 28.0
    assert result is fallback and m._last_solve_result is fallback
    assert m._objective is original_objective
    assert result._problem_fingerprint == solution_state_fingerprint(m)
    assert result.x is point and result.node_count == 7 and result.bound == 0.0
    assert result.status == status and result.termination == "time_limit"
    assert result.solver_stats["ordinary"] == 3.0 and result.constraint_duals["ordinary"] == 2
    assert result.wall_time == 31.0 and result.rust_time + result.python_time == 31.0
    assert core._RECIPROCAL_SOURCE_CONTEXT.get() is None


@pytest.mark.parametrize("exit_kind", ["deadline", "role1", "global", "exception"])
def test_final_proof_guard_after_fingerprint_and_duals(monkeypatch, exit_kind):
    from discopt import solver
    from discopt.modeling import core

    m, _, _ = small()
    clock = [time.perf_counter()]
    entry = clock[0]
    monkeypatch.setattr(core._time, "perf_counter", lambda: clock[0])
    real = core._attach_block_duals
    seen = []

    def final(model, result):
        real(model, result)
        seen.append(result)
        assert type(result) is rc._CertificateResult and model._last_solve_result is result
        if exit_kind == "exception":
            raise RuntimeError("final owner failure")
        if exit_kind == "deadline":
            clock[0] = entry + 31
        elif exit_kind == "role1":
            monkeypatch.setattr(solver, "_role1_remaining", lambda: 0)
        else:
            monkeypatch.setattr("discopt._relax.deadline.deadline_exceeded", lambda: True)

    monkeypatch.setattr(core, "_attach_block_duals", final)
    if exit_kind == "exception":
        with pytest.raises(RuntimeError, match="final owner failure"):
            m.solve(time_limit=30)
    else:
        # Role-1 and global deadlines belong to an enclosing solve_model, so
        # solve inside one; elsewhere they are ignored.
        from discopt import debug

        monkeypatch.setattr(debug._TLS, "depth", 1, raising=False)
        result = m.solve(time_limit=30)
        assert result.status == "time_limit" and not result.gap_certified
        assert result.x is None and result.objective is None and result.bound is None
    assert seen and m._last_solve_result is None
    assert core._RECIPROCAL_SOURCE_CONTEXT.get() is None


@pytest.mark.parametrize("same_model", [True, False])
def test_nested_early_return_proof_uses_outer_deadline(monkeypatch, same_model):
    from discopt.modeling import core

    outer, _, _ = small()
    inner = outer if same_model else copy.deepcopy(outer)
    clock = [time.perf_counter()]
    entry = clock[0]
    monkeypatch.setattr(core._time, "perf_counter", lambda: clock[0])

    # Exercise the same owner wrapper as Model.solve, with a real nested proof.
    # The outer route returns early without making its own attempt.
    @core._solve_leaves_model_unchanged
    def solve(model, time_limit):
        clock[0] += 2
        result = inner.solve(time_limit=time_limit - 2)
        assert type(result) is rc._CertificateResult
        result.algorithm_route = "ordinary-looking-label"
        result = copy.copy(result)
        clock[0] = entry + 31
        model._last_solve_result = result
        return result

    result = solve(outer, 30)
    assert result.status == "time_limit" and result.x is None and result.bound is None
    assert outer._last_solve_result is None and result.wall_time == 31
    assert core._RECIPROCAL_SOURCE_CONTEXT.get() is None


def test_timing_setup_exception_does_not_leak_context(monkeypatch):
    from discopt import _timing
    from discopt.modeling import core

    m, _, _ = small()

    def fail():
        raise RuntimeError("timing setup failed")

    monkeypatch.setattr(_timing, "snapshot", fail)
    with pytest.raises(RuntimeError, match="timing setup failed"):
        m.solve(time_limit=30)
    assert core._RECIPROCAL_SOURCE_CONTEXT.get() is None
    assert id(m) not in core._SOLVE_OWNED_MODELS.get()
