"""Observable contracts of the optional additive log relaxation."""

import math
from fractions import Fraction

import numpy as np
import pytest
import discopt.modeling as dm
from discopt.gp.logspace import _log, _Plan, augment, Refusal


def test_directed_logs_and_repeated_factors():
    from decimal import Decimal, localcontext

    for q in [Fraction(1, 3), Fraction(2), Fraction(1000001, 1000000)]:
        with localcontext() as c:
            c.prec = 70
            true = (Decimal(q.numerator) / Decimal(q.denominator)).ln()
            assert Decimal(_log(q)) <= true <= Decimal(_log(q, True))
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=10)
    y = m.continuous("y", lb=1, ub=10)
    m.minimize(x**-0.075 * x**-0.36 / y + x + y)
    p = _Plan(m)
    assert any(a == Fraction(-0.075) + Fraction(-0.36) for k in p.objective for j, a in k)


def test_original_rows_objective_and_caller_unchanged():
    m = dm.Model()
    x = m.integer("x", lb=1, ub=5)
    y = m.integer("y", lb=1, ub=5)
    m.subject_to(x * y >= 3.5)
    m.minimize(3 * x + 2 * y)
    oldvars = list(m._variables)
    oldrows = list(m._constraints)
    obj = m._objective
    a = _Plan(m).build()
    assert a is not m and a._objective is obj
    assert a._constraints[: len(oldrows)] == oldrows
    assert m._variables == oldvars and m._constraints == oldrows and m._objective is obj
    assert len(a._variables) > len(m._variables)


def test_nonpositive_code_refuses_without_dropping_zero():
    m = dm.Model()
    n = m.continuous("n", lb=0, ub=3)
    v = m.continuous("v", lb=1, ub=2)
    b = m.binary("b", shape=(2,))
    m.subject_to(n == b[0] + 2 * b[1])
    m.minimize(n * v**0.6)
    assert augment(m) is m


def test_equality_can_remain_original_while_only_valid_additions_are_made():
    m = dm.Model()
    n = m.integer("n", lb=1, ub=2)
    y = m.continuous("y", lb=1, ub=2)
    m.subject_to(n * y == 1)
    m.minimize(n + y)
    a = _Plan(m).build()
    assert a is not m
    assert a._constraints[0] is m._constraints[0]
    # The identity lift of the physical point is valid. No replacement claims
    # that the false physical point n=2,y=1 satisfies the original equality.
    assert len(a._constraints) >= len(m._constraints)


def test_unsupported_and_cancelled_sources_refuse_transactionally():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    y = m.continuous("y", lb=1, ub=2)
    m.minimize((x - y + 2) * x)
    assert augment(m) is m
    m.minimize(dm.sin(x) + x * y)
    assert augment(m) is m


def test_small_complete_solve_filters_auxiliaries(monkeypatch):
    monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", "1")
    m = dm.Model()
    x = m.integer("x", lb=1, ub=5)
    y = m.integer("y", lb=1, ub=5)
    m.subject_to(x * y >= 3.5)
    m.subject_to(x**0.5 * y**0.5 >= 1.8)
    m.minimize(3 * x + 2 * y)
    r = m.solve(time_limit=15, threads=1, deterministic=True)
    assert r.status == "optimal" and r.objective == pytest.approx(10)
    assert set(r.x) == {"x", "y"}
    assert len(m._variables) == 2


def test_off_does_not_import_detector(monkeypatch):
    import sys

    monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", "0")
    # A poisoned module is harmless when the switch is off.
    monkeypatch.setitem(sys.modules, "discopt.gp.logspace", None)
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(x)
    assert m.solve(time_limit=5).objective == pytest.approx(1)


def test_identity_lift_contains_near_integral_physical_values():
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.integer("x", lb=1, ub=3)
    y = m.continuous("y", lb=0.5, ub=3)
    m.subject_to(x * y == 2)
    m.minimize(x + y)
    a = _Plan(m).build()
    assert a is not m
    for delta in [-5e-7, 5e-7]:
        physical = [2 + delta, 2 / (2 + delta)]
        point = np.zeros(sum(v.size for v in a._variables))
        point[:2] = physical
        offset = 2
        for v in a._variables[2:]:
            if v.name.startswith("_logspace_u_"):
                j = int(v.name.removeprefix("_logspace_u_"))
                point[offset] = math.log(physical[j])
            elif v.name.startswith("_logspace_integer_"):
                point[offset + 1] = 1  # interpretation k=2
            else:
                pytest.fail(v.name)
            offset += v.size
        assert verify_point(m, np.array(physical)).ok
        assert verify_point(a, point).ok


def test_unbounded_negative_powers_and_callback_refusal():
    from discopt.gp.logspace import solve_augmented

    m = dm.Model()
    x = m.continuous("x", lb=1)
    y = m.continuous("y", lb=1)
    m.subject_to(x**-0.1 * y**-0.2 <= 1)
    m.minimize(x + y)
    assert augment(m) is m  # preserve the existing continuous GP route
    assert solve_augmented(m, {"incumbent_callback": lambda: None}) is None


def test_allowances_follow_accepted_premises_with_large_coefficients():
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=3e-6)
    y = m.continuous("y", lb=0, ub=3e-6)
    z = m.continuous("z", lb=1, ub=2)
    m.subject_to(z <= 1e6 * x)
    m.subject_to(z <= 1e6 * y)
    m.subject_to(y <= x)  # accepted physical residual 5e-7
    m.subject_to(x * y >= 1e-13)
    m.minimize(x + y + z)
    physical = np.array([1.5e-6, 2e-6, 1.0])
    assert verify_point(m, physical).ok
    assert math.log(physical[1] / physical[0]) > 0.28  # no exact-premise log cut
    a = _Plan(m).build()
    assert a is not m
    point = np.zeros(sum(v.size for v in a._variables))
    point[:3] = physical
    for i, v in enumerate(a._variables[3:], 3):
        assert v.name.startswith("_logspace_u_")
        point[i] = math.log(physical[int(v.name.removeprefix("_logspace_u_"))])
    assert verify_point(a, point).ok


def test_builder_rows_are_retained_and_unattached_logic_refuses():
    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=1, ub=5)
    m.subject_to(x[0] * x[1] >= 3.5)
    m.add_linear_constraints(np.array([[1.0, 1.0]]), x, "<=", np.array([7.0]))
    m.minimize(x[0] + x[1])
    old = len(m._constraints)
    a = _Plan(m).build()
    assert a is not m and len(m._constraints) == old
    assert len(a._constraints) >= old + 1
    m.disjunction([[x[0] >= 4], [x[1] >= 4]])
    assert augment(m) is m


def test_switch_on_identity_on_a_signed_bilinear_model(monkeypatch):
    from discopt.solver import solve_model

    def solve(flag):
        monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", flag)
        m = dm.Model()
        x = m.continuous("x", lb=-1, ub=1)
        y = m.continuous("y", lb=-1, ub=1)
        m.minimize(x * y)
        r = solve_model(m, time_limit=30, max_nodes=10, threads=1, deterministic=True)
        return r.status, r.objective, r.bound, r.node_count

    assert solve("0") == solve("1")


def test_no_incumbent_or_invalid_bound_is_preserved(monkeypatch):
    from discopt.gp.logspace import solve_augmented
    from discopt.modeling.core import SolveResult
    import discopt.solver as solver

    m = dm.Model()
    x = m.integer("x", lb=1, ub=5)
    y = m.integer("y", lb=1, ub=5)
    m.subject_to(x * y >= 3.5)
    m.subject_to(x**0.5 * y**0.5 >= 1.8)
    m.minimize(3 * x + 2 * y)
    for point in (None, {"x": 2.0, "y": 2.0}):
        r = SolveResult(
            x=point,
            objective=10.0 if point else None,
            bound=None,
            bound_valid=False,
            gap=None,
            status="feasible" if point else "time_limit",
            wall_time=0.0,
            python_time=0.0,
        )

        def ordinary(augmented, **options):
            assert options.get("initial_point") is not None
            assert "solve_augmented" not in options
            return r

        monkeypatch.setattr(solver, "solve_model", ordinary)
        out = solve_augmented(m, {"model": m, "time_limit": 1.0, "kwargs": {}})
        assert out.bound is None and not out.bound_valid and out.objective == r.objective


def test_unrepresentable_positivity_inference_refuses_cleanly():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    y = m.continuous("y", lb=0, ub=2)
    m.subject_to(x**0.1 * y**1e-308 >= 2)
    m.minimize(x + y)
    assert augment(m) is m


def test_overflow_recovery_in_a_divisor_refuses():
    m = dm.Model()
    x = m.integer("x", lb=1000, ub=1001)
    y = m.continuous("y", lb=1, ub=1.01)
    m.minimize(1e308 / (x**103 * y))
    with np.errstate(over="ignore"):
        assert 1e308 / (np.float64(1000) ** 103 * np.float64(1)) == 0
    assert augment(m) is m


def test_free_carrier_needs_an_accepted_set_positivity_proof():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=1.001)
    y = m.continuous("y", lb=1, ub=1.001)
    t = m.continuous("t", lb=-math.inf)
    c = 1e-6 * (1 + 5e-7) / (1 - 1e-4 / (1 - 1e-4))
    m.subject_to(c * x**0.5 * y**0.5 <= t)
    m.minimize(t)
    assert augment(m) is m


def test_containing_log_bounds_include_absolute_plus_relative_bound_slack():
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.continuous("x", lb=1, ub=1)
    y = m.integer("y", lb=1, ub=3)
    m.subject_to(x**0.5 * y**0.5 >= 1)
    m.minimize(x + y)
    a = augment(m)
    assert a is not m
    plan = _Plan(m)
    # Both are accepted by the actual abs_tol + rel_tol * |bound| rule.
    # A rel_tol * max(1, |bound|) expansion is too narrow here.
    for value in [1 - 0.0001005, 1 + 0.0001005]:
        assert verify_point(m, np.array([value, 2.0])).ok
        assert plan.low[0] <= value <= plan.high[0]
        assert plan.ul[0] <= math.log(value) <= plan.uh[0]


def test_public_entry_augments_before_large_offset_recentering(monkeypatch, capsys):
    monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", "1")
    m = dm.Model()
    n = m.continuous("n", lb=1, ub=3)
    v = m.continuous("v", lb=300, ub=301)
    b = m.binary("b", shape=(2,))
    m.subject_to(n == 1 + b[0] + 2 * b[1])
    m.minimize(n * v**0.6)
    objective = m._objective
    from discopt.gp.logspace import solve_augmented

    # Model.solve carries decomposition controls in kwargs, unlike solve_model.
    assert solve_augmented(
        m, {"time_limit": 1, "kwargs": {"decomposition": object()}}, model_entry=True
    ) is None
    r = m.solve(time_limit=15, max_nodes=100, threads=1, deterministic=True)
    assert "name=logspace applicable=1 acted=1" in capsys.readouterr().err
    assert r.objective == pytest.approx(300**0.6, rel=1e-5)
    assert set(r.x) == {"n", "v", "b"}
    assert m._objective is objective and float(v.lb) == 300
    assert m._last_solve_result is r


def test_refused_public_entry_preserves_large_offset_recentering(monkeypatch):
    def run(flag):
        monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", flag)
        m = dm.Model()
        x = m.continuous("x", lb=300, ub=301)
        y = m.continuous("y", lb=-1, ub=1)
        m.minimize(x * y)
        r = m.solve(time_limit=30, max_nodes=10, threads=1, deterministic=True)
        return r.status, r.objective, r.bound, r.node_count, r.solver_stats.get("recentre/moved")
    assert run("0") == run("1")


@pytest.mark.parametrize("model_entry", [True, False])
def test_paid_denominator_clear_acts_at_both_solver_entries(monkeypatch, capsys, model_entry):
    from discopt.solver import solve_model
    from discopt.validation.feasibility import verify_point

    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")

    def run(flag):
        monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", flag)
        m = dm.Model()
        x = m.integer("x", lb=1, ub=4)
        y = m.continuous("y", lb=1, ub=4)
        m.subject_to(x / y >= 1.5)
        m.subject_to(x * y >= 3.5)
        m.minimize(3 * x + 2 * y)
        options = dict(time_limit=20, threads=1, deterministic=True, max_nodes=20)
        r = m.solve(**options) if model_entry else solve_model(m, **options)
        assert (float(x.lb), float(x.ub), float(y.lb), float(y.ub)) == (1, 4, 1, 4)
        assert {"x", "y"} <= set(r.x)
        assert not any(name.startswith("_logspace_") for name in r.x)
        assert verify_point(m, np.array([r.x["x"], r.x["y"]])).ok
        return r.status, r.objective, r.bound

    off = run("0")
    assert off[0] == "optimal"
    status, objective, bound = run("1")
    assert status == "optimal"
    assert (objective, bound) == pytest.approx(off[1:], abs=1e-7)
    markers = capsys.readouterr().err
    assert "[logspace-lift] admit=1" in markers
    assert "name=logspace applicable=1 acted=1" in markers


@pytest.mark.parametrize("model_entry", [True, False])
def test_squared_cone_rewrite_refuses_augmentation(monkeypatch, capsys, model_entry):
    from discopt._relax import soc_rewrite
    from discopt.solver import solve_model

    rewrite = soc_rewrite.rewrite_squared_soc_rows
    augmented_rewrites = []

    def observe(model, *args, **kwargs):
        rewritten, rows = rewrite(model, *args, **kwargs)
        if any(v.name.startswith("_logspace_") for v in model._variables):
            augmented_rewrites.extend(rows)
        return rewritten, rows

    monkeypatch.setattr(soc_rewrite, "rewrite_squared_soc_rows", observe)

    def run(flag):
        monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", flag)
        m = dm.Model()
        x = m.continuous("x", lb=1, ub=4)
        y = m.continuous("y", lb=1, ub=4)
        t = m.integer("t", lb=1, ub=4)
        m.subject_to(x**2 + y**2 <= 2 * t**2)
        m.subject_to(x * y >= 3.5)
        m.minimize(x + y + t)
        options = dict(time_limit=20, threads=1, deterministic=True, max_nodes=20)
        r = m.solve(**options) if model_entry else solve_model(m, **options)
        return r.status, r.objective, r.bound, r.root_bound, r.node_count

    off = run("0")
    assert run("1") == off
    assert augmented_rewrites
    markers = capsys.readouterr().err
    assert markers.count("name=logspace applicable=1 acted=0") == 2
    assert "name=logspace applicable=1 acted=1" not in markers


@pytest.mark.parametrize("standard,version", [(False, "2.39"), (True, "2.33")])
def test_unsupported_library_premise_refuses_before_recognition(monkeypatch, standard, version):
    import discopt.gp.logspace as logspace

    m = dm.Model()
    x = m.integer("x", lb=1, ub=4)
    y = m.continuous("y", lb=1, ub=4)
    m.minimize(x * y**0.5)
    monkeypatch.setattr(logspace, "standard_float_environment", lambda: standard)
    monkeypatch.setattr(logspace, "glibc_version", lambda: version)
    monkeypatch.setattr(logspace, "_Plan", lambda *_: pytest.fail("recognition ran"))
    assert logspace.augment(m) is m


def test_jax_refuses_before_recognition(monkeypatch):
    import discopt.gp.logspace as logspace

    m = dm.Model()
    m.minimize(1)
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    monkeypatch.setattr(logspace, "standard_float_environment", lambda: True)
    monkeypatch.setattr(logspace, "glibc_version", lambda: "2.39")
    monkeypatch.setattr(logspace, "_Plan", lambda *_: pytest.fail("recognition ran"))
    assert logspace.augment(m) is m


@pytest.mark.parametrize("unsupported", ["source", "augmented"])
def test_models_must_support_the_tape_evaluator(monkeypatch, unsupported):
    from discopt import _tape_nlp_evaluator as tape

    m = dm.Model()
    x = m.integer("x", lb=1, ub=4)
    y = m.continuous("y", lb=1, ub=4)
    m.minimize(x * y**0.5)
    assert augment(m) is not m
    build = tape.try_build

    def try_build(model):
        if (model is m) == (unsupported == "source"):
            return None
        return build(model)

    monkeypatch.setattr(tape, "try_build", try_build)
    assert augment(m) is m


def test_explicit_nlp_branch_and_bound_refuses_before_augmentation(monkeypatch):
    import discopt.gp.logspace as logspace

    monkeypatch.setattr(logspace, "augment", lambda *_: pytest.fail("augmentation ran"))
    assert logspace.solve_augmented(dm.Model(), {"nlp_bb": True}) is None


def test_source_row_width_limit(monkeypatch):
    import discopt.gp.logspace as logspace

    m = dm.Model()
    x = m.integer("x", lb=1, ub=4)
    y = m.continuous("y", lb=1, ub=4)
    m.subject_to(x * y**0.5 >= 2)
    m.minimize(x + y)
    assert augment(m) is not m
    monkeypatch.setattr(logspace, "MAX_MATRIX_CHECK_TERMS", 1)
    assert augment(m) is m


@pytest.mark.parametrize("exponent, lower, upper, value, physical_y", [
    (2, 1e-20, 1.0, 1e-20, 0.5),
    (4, 2e-6, 3e-6, 2e-6, 0.95),
])
def test_cancelled_raw_factors_do_not_hide_underflow(
    exponent, lower, upper, value, physical_y
):
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    n = m.integer("n", lb=1, ub=2)
    y = m.continuous("y", lb=0.5, ub=1.5)
    x = m.continuous("x", lb=lower, ub=upper)
    p = ((1e-300 * x**exponent) * x**-exponent) * 1e300
    m.subject_to(p <= n * y)
    m.subject_to(n**0.5 * y**0.5 >= 0.5)
    m.minimize(n + y)
    physical = np.array([1.0, physical_y, value])
    assert verify_point(m, physical).ok
    # The normalized left side is approximately 1, but its stored source
    # underflows before the final scale. An exact-premise log row cuts this
    # accepted point. Keep the raw factor's domain and refuse the action.
    assert augment(m) is m


@pytest.mark.parametrize("hybrid", [False, True])
def test_lift_remains_finite_at_the_largest_binary64_value(hybrid):
    from discopt.solver import _native_kernel_verify_point
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.continuous("x", lb=1, ub=math.inf)
    n = m.integer("n", lb=1, ub=2)
    physical = [np.finfo(float).max, 1.0]
    if hybrid:
        t = m.continuous("t", lb=0, ub=math.inf)
        m.subject_to(x * n**0.5 <= t)
        m.minimize(t)
        physical.append(np.finfo(float).max)
    else:
        m.subject_to(n**0.5 / x <= 1)
        m.minimize(1e-308 * x + n)
    physical = np.asarray(physical)
    assert _native_kernel_verify_point(m, physical)[0]
    a = augment(m)
    assert a is not m
    point = np.zeros(sum(v.size for v in a._variables))
    point[: len(physical)] = physical
    offset = len(physical)
    for v in a._variables[len(m._variables):]:
        if v.name.startswith("_logspace_u_"):
            j = int(v.name.removeprefix("_logspace_u_"))
            point[offset] = _log(Fraction(physical[j]))
        elif v.name.startswith("_logspace_integer_"):
            point[offset] = 1  # interpretation n=1
        else:
            pytest.fail(v.name)
        offset += v.size
    assert verify_point(a, point).ok


@pytest.mark.parametrize("affine, constant, weight, accepted", [
    (1e20, False, 1e4, True),
    (-1e20, False, 1e4, True),
    (np.finfo(float).max, False, 1e-300, True),
    (-np.finfo(float).max, False, 1e-300, False),
    (-1e20, True, 1e4, True),
])
def test_objective_comparison_contains_widely_scaled_source_points(
    affine, constant, weight, accepted
):
    from discopt.solver import _native_kernel_verify_point
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    n = m.integer("n", lb=1, ub=2)
    y = m.continuous("y", lb=1, ub=2)
    z = m.continuous("z", lb=1, ub=2)
    w = m.continuous("w", lb=1, ub=2)
    # The source groups its small terms before adding the large affine part.
    # Flattening the new row changes binary64 addition order.
    cost = weight * y * z**0.5 + weight * y * w**0.5
    m.minimize((affine + n if constant else affine * n) + cost)
    physical = np.ones(4)
    assert _native_kernel_verify_point(m, physical)[0]
    assert verify_point(m, physical).ok
    a = augment(m)
    if not accepted:
        assert a is m  # no safe finite-range envelope for the negative part
        return
    assert a is not m
    point = np.zeros(sum(v.size for v in a._variables))
    point[:4] = physical
    offset = 4
    for v in a._variables[4:]:
        assert v.name.startswith("_logspace_u_")
        j = int(v.name.removeprefix("_logspace_u_"))
        point[offset] = _log(Fraction(physical[j]))
        offset += v.size
    assert verify_point(a, point).ok


def test_convex_monomial_objective_preserves_the_ordinary_route(monkeypatch):
    def run(flag):
        monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", flag)
        m = dm.Model()
        n = m.integer("n", lb=1, ub=3)
        x = m.continuous("x", lb=1, ub=3)
        m.subject_to(n + x >= 3)
        m.minimize(n + 100 / (n * x**0.5))
        assert augment(m) is m
        r = m.solve(time_limit=30, max_nodes=100, threads=1, deterministic=True)
        return r.status, r.objective, r.bound, r.node_count
    assert run("0") == run("1")


@pytest.mark.parametrize("row", ["inequality", "equality", "upper", "lower"])
def test_unrelated_affine_rows_keep_their_ordinary_checks(monkeypatch, row):
    def build():
        m = dm.Model()
        n = m.integer("n", lb=1, ub=2)
        y = m.continuous("y", lb=1, ub=2)
        z = m.continuous("z", lb=0, ub=2)
        w = m.continuous("w", lb=0, ub=2)
        m.subject_to(n**0.5 * y**0.5 >= 1)
        unrelated = {"inequality": z <= w, "equality": z == w,
                     "upper": z <= 1, "lower": z >= 0}[row]
        m.subject_to(unrelated)
        m.minimize(n + y + z + w)
        return m, unrelated
    m, unrelated = build()
    a = augment(m)
    assert a is not m and a._constraints[1] is unrelated
    results = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", flag)
        m, _ = build()
        r = m.solve(time_limit=30, max_nodes=100, threads=1, deterministic=True)
        results.append(r)
    off, on = results
    assert off.status == on.status == "optimal"
    assert off.objective == pytest.approx(on.objective, abs=1e-6)
    assert off.bound == pytest.approx(on.bound, abs=1e-6)
    assert off.node_count == on.node_count


def test_builder_conversion_is_bounded_before_materialization(monkeypatch):
    m = dm.Model()
    x = m.continuous("x", shape=(512,), lb=1, ub=2)
    n = m.integer("n", lb=1, ub=2)
    m.subject_to(n**0.5 * x[0]**0.5 >= 1)
    m.minimize(n + x[0])
    m.add_linear_constraints(np.ones((1000, 512)), x, "<=", np.full(1000, 1024))
    def forbidden(*args, **kwargs):
        pytest.fail("oversized builder block was materialized")
    monkeypatch.setattr(m, "_builder_linear_constraints", forbidden)
    assert augment(m) is m


def test_fast_nonproduct_refusal_precedes_exact_arithmetic(monkeypatch):
    m = dm.Model()
    x = m.continuous("x", shape=(40,), lb=-2, ub=2)
    m.minimize(sum(x[j]**2 for j in range(40)))
    def forbidden(*args, **kwargs):
        pytest.fail("nonproduct model reached the exact parser")
    monkeypatch.setattr(_Plan, "parse", forbidden)
    assert augment(m) is m



def test_unsupported_sign_pattern_refuses_before_loading_verifier(monkeypatch):
    import builtins
    m = dm.Model()
    x = m.continuous("x", lb=-100, ub=100)
    y = m.continuous("y", lb=-100, ub=100)
    m.subject_to(x*y + x**2 + y**2 - 2*x - 2*y <= 1)
    m.minimize(x + y)
    original = builtins.__import__
    def checked(name, *args, **kwargs):
        if name.startswith("discopt.validation"):
            pytest.fail("unsupported sign pattern loaded the verifier")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", checked)
    assert augment(m) is m



@pytest.mark.parametrize("kind", ["either_or", "indicator"])
def test_logical_rows_refuse_before_the_syntax_scan(monkeypatch, kind):
    def build():
        m = dm.Model()
        x = m.continuous("x", lb=0, ub=10)
        if kind == "either_or":
            m.either_or([[x <= 1], [x >= 9]], name="mode")
        else:
            b = m.binary("b")
            m.subject_to(x >= 2)
            m.if_then(b, [x <= 1], name="only_if_b")
        m.minimize(x)
        return m
    m = build()
    assert augment(m) is m
    results = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", flag)
        r = build().solve(time_limit=30, threads=1, deterministic=True)
        results.append((r.status, r.objective, r.bound, r.node_count))
    assert results[0] == results[1]
    assert results[0][0] == "optimal"


def test_empty_builder_blocks_obey_the_metadata_cap(monkeypatch):
    m = dm.Model()
    x = m.continuous("x", shape=(1,), lb=1, ub=2)
    n = m.integer("n", lb=1, ub=2)
    m.subject_to(x[0]**0.5 * n**0.5 >= 1)
    m.minimize(n + x[0])
    m.add_linear_constraints(np.zeros((0, 1)), x, "<=", np.zeros(0))
    m._builder_linear_blocks *= 8193
    def forbidden(*args, **kwargs):
        pytest.fail("oversized builder metadata reached materialization")
    monkeypatch.setattr(m, "_builder_linear_constraints", forbidden)
    assert augment(m) is m


def _identity_lift(augmented, physical, chosen=None, rounded=False):
    """The lift u = log(x) with every integer table at the nearest integer.

    ``chosen`` gives the selected entry of a decoder table or a bit's value.
    ``rounded`` lifts integer columns at their rounded value, the copy that the
    verifier checks.
    """
    chosen = chosen or {}
    n = len(physical)
    point = np.zeros(sum(v.size for v in augmented._variables))
    point[:n] = physical
    offset = n
    for v in augmented._variables[n:]:
        if v.name.startswith("_logspace_u_"):
            j = int(v.name.removeprefix("_logspace_u_"))
            integer = augmented._variables[j].var_type != dm.VarType.CONTINUOUS
            point[offset] = math.log(round(physical[j]) if rounded and integer else physical[j])
        elif v.name.startswith("_logspace_integer_"):
            j = int(v.name.removeprefix("_logspace_integer_"))
            point[offset + round(physical[j]) - 1] = 1  # the tables start at 1 here
        elif v.name.startswith("_logspace_weights_"):
            point[offset + chosen[v.name]] = 1
        elif v.name.startswith("_logspace_bit_"):
            point[offset] = chosen[v.name]
        else:
            pytest.fail(v.name)
        offset += v.size
    return point


def _added_row_residuals(source, augmented, point):
    """Residuals of the added rows; the added columns must lie in their bounds."""
    from discopt._tape_nlp_evaluator import make_evaluator

    n = sum(v.size for v in source._variables)
    lower = np.concatenate([np.ravel(v.lb) for v in augmented._variables])[n:]
    upper = np.concatenate([np.ravel(v.ub) for v in augmented._variables])[n:]
    assert np.all(lower <= point[n:]) and np.all(point[n:] <= upper)
    values = make_evaluator(augmented).evaluate_constraints(point)
    rows = augmented._constraints
    out = [v if c.sense == "<=" else -v if c.sense == ">=" else abs(v) for c, v in zip(rows, values)]
    return np.array(out[len(source._constraints) :])


def test_factorable_quotient_uses_the_built_log_slack(monkeypatch, capsys):
    from discopt._relax.factorable_reform import factorable_reformulate
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.gp._logspace_lift import certify_factorable_lift
    from discopt.solvers._publication import apply_lift, require_unlifted_rows

    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = dm.Model()
    x = m.continuous("x", lb=10, ub=100)
    y = m.continuous("y", lb=100, ub=200)
    z = m.continuous("z", lb=10, ub=100)
    w = m.continuous("w", lb=100, ub=200)
    m.subject_to(x / y + z / w <= 1)
    m.minimize(x)
    plan = _Plan(m)
    augmented = plan.build()
    with require_unlifted_rows(certify_factorable_lift(augmented)):
        lifted = apply_lift(augmented, factorable_reformulate(augmented))
    assert lifted is not augmented
    assert lifted._constraints[2:] == augmented._constraints[1:]

    # The lifted rows are q*w - z = 0 and x + q*y - y <= 0. In exact
    # arithmetic the definition costs -log(1 - tol/z_min) and the
    # cleared row costs tol/y_min in units of the original row.
    absolute = float(plan.rowtau)
    allowance = math.log((1 + absolute / plan.low[1]) / (1 - absolute / plan.low[2]))
    marker = capsys.readouterr().err
    assert "[logspace-lift] admit=1 row=0" in marker
    needed = float(marker.split("eta_needed=")[1].split()[0])
    built = float(marker.split("eta_built=")[1].split()[0])
    assert allowance <= needed <= allowance + 3e-8  # evaluation and term-scaled checks
    assert needed < built

    residual = 9e-5
    quotient = 0.5 - residual / 120
    physical = [(1 - quotient) * 120 + residual, 120, 60, 120]
    identity = _identity_lift(augmented, physical)
    values = make_evaluator(lifted).evaluate_constraints(np.r_[identity, quotient])
    assert values[:2] == pytest.approx([-residual, residual])
    assert np.all(_added_row_residuals(m, augmented, identity) <= 0)


def test_factorable_lift_refuses_a_rewritten_two_term_bound():
    from discopt._relax.factorable_reform import factorable_reformulate
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.gp._logspace_lift import certify_factorable_lift
    from discopt.solver import (
        _check_constraint_feasibility,
        _infer_constraint_bounds,
        _point_within_variable_box,
    )
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    y = m.continuous("y", lb=1e-6, ub=2)
    z = m.continuous("z", lb=1, ub=2)
    m.binary("unused")
    m.subject_to((x * y) / y <= y)
    m.subject_to(x * z <= 4)
    m.minimize(y)
    augmented = _Plan(m).build()

    # Clearing the denominator lets this point pass the lifted source checks.
    physical = np.array([1.1, 5e-19, 1.1, 0.0])
    lifted = factorable_reformulate(m)
    evaluator = make_evaluator(lifted)
    assert _point_within_variable_box(evaluator, physical)
    assert _check_constraint_feasibility(
        evaluator, physical, *_infer_constraint_bounds(lifted, evaluator)
    )
    assert not verify_point(m, physical).ok

    # The plan's bound on log(y) came from that same row. Even at the
    # smallest permitted log(y), the added link to y is violated.
    point = _identity_lift(augmented, physical)
    column = next(i for i, v in enumerate(augmented._variables) if v.name == "_logspace_u_1")
    log_floor = float(augmented._variables[column].lb)
    assert point[column] < log_floor
    point[column] = log_floor
    assert np.max(_added_row_residuals(m, augmented, point)) > 1e-4

    assert not certify_factorable_lift(augmented)(augmented, factorable_reformulate(augmented))


def test_factorable_lift_refuses_a_rewritten_two_term_bound_after_fbbt(monkeypatch, capsys):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")

    def solve(flag):
        monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", flag)
        m = dm.Model()
        x = m.continuous("x", lb=1000, ub=2000)
        z = m.continuous("z", lb=0, ub=1000)
        y = m.continuous("y", lb=1, ub=2)
        m.subject_to(x * z / z - 2 * z <= 0)
        m.subject_to(x * y <= 4000)
        m.subject_to(x * y + 3 * y * z / x <= 4100)
        m.minimize(z)
        return m.solve(time_limit=20, threads=1, deterministic=True, max_nodes=20)

    off = solve("0")
    on = solve("1")
    markers = capsys.readouterr().err
    assert "[logspace-lift] admit=0 row 0 supplies an unsupported premise" in markers
    assert "name=logspace applicable=1 acted=1" not in markers
    assert (on.status, on.objective, on.bound, on.node_count) == (
        off.status, off.objective, off.bound, off.node_count
    )


@pytest.mark.parametrize("kind", ["equality", "hybrid", "positivity", "decoder", "added", "uncertified"])
def test_factorable_lift_refuses_uncertified_changed_rows(kind, monkeypatch, capsys):
    from dataclasses import replace

    from discopt._relax.factorable_reform import factorable_reformulate
    from discopt.gp._logspace_lift import certify_factorable_lift

    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = dm.Model()
    x = m.continuous("x", lb=0 if kind == "positivity" else 1, ub=4)
    y = m.continuous("y", lb=1, ub=2)
    z = m.continuous("z", lb=1, ub=2)
    if kind == "equality":
        m.subject_to(x / y == z)
    elif kind == "hybrid":
        t = m.continuous("t", lb=0, ub=10)
        m.subject_to(x * y / z <= t)
    elif kind == "positivity":
        m.subject_to(1 - (x**0.5 * y) / y <= 0)
    elif kind == "decoder":
        bit = m.binary("bit")
        m.subject_to((x * y) / y == 1 + bit)
    else:
        m.subject_to(x / z <= 4)
    m.subject_to(x * y <= 4)
    if kind == "uncertified":
        w = m.continuous("w", lb=-1, ub=2)
        m.subject_to(w <= 1)
    m.minimize(x)
    plan = _Plan(m)
    augmented = plan.build()
    if kind == "positivity":
        # Model the bound tightening before lifting so the auxiliary's
        # defining row passes its positivity check.
        x.lb = np.asarray(plan.low[0])
    lifted = factorable_reformulate(augmented)
    reason = "row 0 supplies an unsupported premise"
    if kind in ("added", "uncertified"):
        # Simulate a pass that rewrites a row it normally preserves and
        # reports the change in its provenance.
        source, definitions, rebuilt = lifted._factorable_provenance
        rows = list(rebuilt)
        i = len(rows) - 1 if kind == "added" else 2
        rows[i] = replace(rows[i], body=rows[i].body + 1)
        lifted._constraints[len(definitions) + i] = rows[i]
        lifted._factorable_provenance = source, definitions, tuple(rows)
        reason = (
            f"changed added row {i}" if kind == "added"
            else f"changed row {i} is not a certified GP premise"
        )

    assert not certify_factorable_lift(augmented)(augmented, lifted)
    assert reason in capsys.readouterr().err


def test_factorable_lift_refuses_when_the_admission_check_raises(monkeypatch):
    from discopt._relax.factorable_reform import factorable_reformulate
    from discopt.gp import _logspace_lift
    from discopt.solvers._publication import LiftedRowsRefused, apply_lift, require_unlifted_rows

    m = dm.Model()
    x = m.continuous("x", lb=1, ub=4)
    y = m.continuous("y", lb=1, ub=4)
    m.subject_to(x / y <= 2)
    m.subject_to(x * y <= 4)
    m.minimize(x)
    augmented = _Plan(m).build()
    lifted = factorable_reformulate(augmented)

    def fail(*args):
        raise IndexError("unexpected lifted row shape")

    monkeypatch.setattr(_logspace_lift, "_certify", fail)
    with pytest.raises(LiftedRowsRefused) as error:
        with require_unlifted_rows(_logspace_lift.certify_factorable_lift(augmented)) as guard:
            apply_lift(augmented, lifted)
    assert error.value.guard is guard


def test_factorable_powers_can_exceed_the_built_log_slack(monkeypatch, capsys):
    from discopt._relax.factorable_reform import factorable_reformulate
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.gp._logspace_lift import certify_factorable_lift
    from discopt.solver import _check_constraint_feasibility, _infer_constraint_bounds
    from discopt.solvers._publication import LiftedRowsRefused, apply_lift, require_unlifted_rows
    from discopt.validation.feasibility import verify_point

    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = dm.Model()
    x = m.continuous("x", lb=0.11, ub=1)
    y = m.continuous("y", lb=0.1, ub=10)
    z = m.continuous("z", lb=0.1, ub=2)
    m.subject_to(4 * x / y + 2 / (x**0.71 * y) + 0.0588 * z / x**1.3 <= 1)
    m.minimize(z)
    augmented = _Plan(m).build()
    with pytest.raises(LiftedRowsRefused) as error:
        with require_unlifted_rows(certify_factorable_lift(augmented)) as guard:
            apply_lift(augmented, factorable_reformulate(augmented))
    assert error.value.guard is guard
    marker = capsys.readouterr().err
    assert "[logspace-lift] admit=0 row=0" in marker
    assert "insufficient built allowance" in marker
    needed = float(marker.split("eta_needed=")[1].split()[0])
    built = float(marker.split("eta_built=")[1].split()[0])
    assert needed > built

    # Let both lifted powers rise within their defining row tolerances, then
    # set the quotient auxiliaries exactly using those perturbed values.
    a, b = 0.137724, 10
    first = a**0.71 + 9e-5
    second = a**1.3 + 9e-5
    c = (1 - 4 * a / b - 2 / (first * b)) * second / 0.0588 - 1e-6
    physical = [a, b, c]
    lifted = factorable_reformulate(m)
    lifted_point = np.r_[physical, first, 2 / (first * b), second, 0.0588 * c / second]
    evaluator = make_evaluator(lifted)
    sides = _infer_constraint_bounds(lifted, evaluator)
    assert _check_constraint_feasibility(evaluator, lifted_point, *sides)
    assert not verify_point(m, np.array(physical)).ok
    assert np.max(_added_row_residuals(m, augmented, _identity_lift(augmented, physical))) > 1e-4


@pytest.mark.parametrize("curved_z", [False, True])
def test_lifted_rows_contain_points_the_tree_row_check_accepts(curved_z):
    """The tree accepts an absolute 1e-4 row violation without rounding first.

    x = y = 1 violates x^2*y <= z (or <= z^1.5) by 9e-5. The original-model
    verifier rejects it, but the tree's row check keeps it, so every lifted row
    must hold exactly at its identity lift.
    """
    from discopt.solver import _check_constraint_feasibility
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = m.integer("x", lb=1, ub=2)
    y = m.integer("y", lb=1, ub=2)
    z = m.continuous("z", lb=0.1 if not curved_z else 1, ub=4)
    m.subject_to(x**2 * y <= (z**1.5 if curved_z else z))
    m.minimize(z + x + y)
    a = augment(m)
    assert a is not m
    zval = (1 - 9e-5) ** (2 / 3) if curved_z else 1 - 9e-5
    physical = np.array([1.0, 1.0, zval])
    assert not verify_point(m, physical).ok
    assert _check_constraint_feasibility(make_evaluator(m), physical, [-1e20], [0.0])
    residuals = _added_row_residuals(m, a, _identity_lift(a, physical))
    assert residuals.size and np.all(residuals <= 0)


def test_decoder_tables_contain_points_the_tree_row_check_accepts():
    """A binary decoder row t == 1 + b1 + 2*b2 violated by 9e-5 passes the tree."""
    from discopt.solver import _check_constraint_feasibility
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    t = m.continuous("t", lb=1, ub=4)
    b1 = m.binary("b1")
    b2 = m.binary("b2")
    x = m.integer("x", lb=1, ub=3)
    m.subject_to(t == 1 + b1 + 2 * b2)
    m.subject_to(x * t**0.5 >= 2)
    m.minimize(x + t)
    a = augment(m)
    assert a is not m and _Plan(m).codes
    physical = np.array([2 + 9e-5, 1.0, 0.0, 2.0])
    assert not verify_point(m, physical).ok
    assert _check_constraint_feasibility(make_evaluator(m), physical, [0.0, -1e20], [0.0, 0.0])
    # Table entry 2 is the code (b1, b2) = (1, 0), value 2.
    chosen = {"_logspace_weights_0": 2, "_logspace_bit_1": 1.0, "_logspace_bit_2": 0.0}
    residuals = _added_row_residuals(m, a, _identity_lift(a, physical, chosen))
    assert residuals.size and np.all(residuals <= 0)


def _snapping_model(case):
    m = dm.Model()
    if case == "carrier":
        w = m.integer("w", lb=1, ub=200)
        x = m.integer("x", lb=1, ub=2)
        y = m.integer("y", lb=1, ub=2)
        m.subject_to(w * w / y <= 10000 * x)
        m.minimize(-w + x + y)
        return m, [100.0, 1 - 9.9e-6, 1 - 9.9e-6]
    if case == "positivity":
        x = m.integer("x", lb=0, ub=4)
        z = m.continuous("z", lb=1, ub=2)
        m.subject_to(1000 * x**0.5 >= 1000)
        m.subject_to(x**0.5 * z <= 3)
        m.minimize(x + z)
        return m, [1 - 9.9e-6, 1.0]
    if case == "objective":
        x = m.integer("x", lb=1, ub=3)
        y = m.continuous("y", lb=1, ub=2)
        m.subject_to(x**2 * y >= 3.5)
        m.minimize(x**3 * y)
        return m, [2 - 9e-6, 1.0]
    x = m.integer("x", lb=1, ub=3)
    y = m.integer("y", lb=1, ub=2)
    m.subject_to(x**50 * y >= 2**50)
    m.minimize(x + y)
    return m, [2 - 9e-6, 1.0]


@pytest.mark.parametrize("case", ["carrier", "positivity", "power", "objective"])
def test_lift_contains_points_the_verifier_accepts_after_rounding(case):
    """The verifier checks rows at the rounded copy but keeps the unrounded point."""
    from discopt.validation.feasibility import verify_point

    m, physical = _snapping_model(case)
    physical = np.array(physical)
    a = augment(m)
    assert a is not m
    assert verify_point(m, physical).ok
    residuals = _added_row_residuals(m, a, _identity_lift(a, physical, rounded=True))
    assert residuals.size and np.all(residuals <= 0)


def test_compound_constant_exponents_refuse():
    m = dm.Model()
    x = m.continuous("x", lb=0.4, ub=0.6)
    y = m.integer("y", lb=1, ub=2)
    z = m.continuous("z", lb=0.1, ub=2)
    from discopt.modeling.core import Constant

    # Exactly near 1; natively the first product overflows.
    e = ((Constant(1e308) * Constant(1e308)) * Constant(1e-308)) * Constant(1e-308)
    m.subject_to(x**e * y <= z)
    m.minimize(x + y)
    assert augment(m) is m


def test_decoder_tube_is_cut_by_the_positive_target_box():
    m = dm.Model()
    t = m.continuous("t", lb=5e-5, ub=4)
    b1 = m.binary("b1")
    b2 = m.binary("b2")
    x = m.integer("x", lb=1, ub=3)
    m.subject_to(t == 0.00011 + b1 + 2 * b2)
    m.subject_to(x * t**0.5 >= 0.001)
    m.minimize(x + t)
    assert augment(m) is not m and _Plan(m).codes


def test_decoder_target_may_get_its_positive_floor_later():
    m = dm.Model()
    t = m.continuous("t", lb=-math.inf, ub=4)
    b = m.binary("b")
    x = m.integer("x", lb=1, ub=3)
    m.subject_to(t == 1 + b)
    m.subject_to(t**0.5 >= 1)
    m.subject_to(x * t**0.5 >= 0.9)
    m.minimize(x + t)
    assert augment(m) is not m and _Plan(m).codes


def test_huge_integer_exponent_in_the_objective_refuses_quickly():
    m = dm.Model()
    x = m.integer("x", lb=1.00010101, ub=2)
    y = m.continuous("y", lb=1, ub=2)
    m.subject_to(x * y >= 1.5)
    m.minimize(x**10000000000 * y)
    assert augment(m) is m


def test_failed_source_projection_withdraws_the_bound(monkeypatch):
    from discopt.gp.logspace import solve_augmented
    from discopt.modeling.core import SolveResult
    import discopt.solver as solver

    m = dm.Model()
    x = m.integer("x", lb=1, ub=5)
    y = m.integer("y", lb=1, ub=5)
    m.subject_to(x * y >= 3.5)
    m.subject_to(x**0.5 * y**0.5 >= 1.8)
    m.minimize(3 * x + 2 * y)
    # The mocked augmented search returns (1, 3), which fails x*y >= 3.5.
    r = SolveResult(
        status="optimal", objective=9.0, bound=9.0, x={"x": 1.0, "y": 3.0},
        bound_valid=True, root_bound=8.0, root_gap=1 / 9,
    )
    monkeypatch.setattr(solver, "solve_model", lambda augmented, **options: r)
    out = solve_augmented(m, {"model": m, "time_limit": 1.0, "kwargs": {}})
    assert out.status == "no_feasible_point" and out.x is None
    assert out.bound is None and not out.bound_valid and not out.gap_certified
    assert out.root_bound is None and out.root_gap is None
    assert out.solver_stats["logspace/rejected_projection_root_bound"] == 8.0


@pytest.mark.parametrize("rejected", [True, False])
def test_no_incumbent_withdraws_bounds_only_after_verification_failure(monkeypatch, rejected):
    from discopt.gp.logspace import solve_augmented
    from discopt.modeling.core import SolveResult

    m = dm.Model()
    x = m.integer("x", lb=1, ub=4)
    y = m.continuous("y", lb=1, ub=4)
    m.minimize(x * y**0.5)
    r = SolveResult(
        status="error" if rejected else "time_limit",
        error="inner verifier rejected the point" if rejected else None,
        x=None,
        incumbent_verification_failed=rejected,
        bound=9.0,
        bound_valid=True,
        bound_source="bnb_tree",
        root_bound=8.0,
        root_gap=0.2,
        gap=0.1,
        gap_certified=True,
        solver_stats={"gap_criterion": "relative"},
    )
    monkeypatch.setattr(dm.Model, "solve", lambda augmented, **options: r)
    out = solve_augmented(m, {"time_limit": 1.0}, model_entry=True)
    assert (out.status, out.error, out.incumbent_verification_failed) == (
        r.status, r.error, rejected
    )
    if rejected:
        assert out.x is None and out.bound is None and not out.bound_valid
        assert out.bound_source is None and out.root_bound is None and out.root_gap is None
        assert out.gap is None and not out.gap_certified
        assert out.solver_stats == {"logspace/rejected_projection_root_bound": 8.0}
    else:
        assert out is r and out.bound == 9.0 and out.bound_valid and out.root_bound == 8.0
