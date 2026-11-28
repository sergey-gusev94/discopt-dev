"""Observable certificate, interrupted-cover and reporting contracts."""

import itertools
import json
import os
import subprocess
import sys
import time
from fractions import Fraction as Q

import numpy as np
import pytest
from discopt.modeling import Model
from discopt.modeling.core import SolveResult
from discopt.solvers import exclusive_regions as er


def example(
    hull=False,
    capacity=True,
    *,
    row_scale=1,
    product_scale=1,
    body_scale=1,
    negate_product=False,
    denominator=(1e-4, 0.9999),
    bare_copy=False,
    continuous_selectors=False,
):
    m = Model()
    x = [m.continuous(f"p{i}", lb=0, ub=10) for i in range(2)]
    y = [
        [
            m.continuous(f"a{i}_{a}", lb=0, ub=1) if continuous_selectors else m.binary(f"a{i}_{a}")
            for a in range(3)
        ]
        for i in range(2)
    ]
    for line in y:
        m.subject_to(sum(line) == 1)
    if capacity:
        for a in range(3):
            m.subject_to(sum(line[a] for line in y) <= 1)
    for i in range(2):
        copies = []
        for a, c in enumerate([2.0, 5.0, 9.0]):
            z = y[i][a]
            if hull:
                v = m.continuous(f"copy{i}_{a}", lb=0, ub=10)
                copies.append(v)
                m.subject_to(v <= 10 * z)
                scale = denominator[0] + denominator[1] * z
                body = (v / scale - c) ** 2 - 1
                if bare_copy:
                    body = body + 20 * (v - v / scale)
                if body_scale != 1:
                    body = body_scale * body
                product = scale * body
                if product_scale != 1:
                    product = product_scale * product
                if negate_product:
                    product = -product
                extra = denominator[0] * (c * c - 1) * product_scale * body_scale
                m.subject_to(row_scale * (product + extra * z - extra) <= 0)
            else:
                m.subject_to((x[i] - c) ** 2 + 200 * z <= 201)
        if hull:
            m.subject_to(x[i] == sum(copies))
    distance = m.continuous("distance", lb=0, ub=10)
    m.subject_to(distance >= x[0] - x[1])
    m.subject_to(distance >= x[1] - x[0])
    m.minimize(distance)
    return m


def unsafe_membership(kind):
    """Native-accepted points that exposed incorrect certificates."""
    if kind in ["negated", "scaled", "conflated"]:
        m = example(
            hull=True,
            negate_product=kind == "negated",
            row_scale=1e-12 if kind == "scaled" else 1,
            denominator=(0.1, 0.85) if kind == "conflated" else (1e-4, 0.9999),
            bare_copy=kind == "conflated",
        )
        values = {"a0_0": 1, "a1_1": 1}
        if kind == "scaled":
            values.update(p0=3.1, p1=3.9, copy0_0=3.1, copy1_1=3.9, distance=0.8)
        elif kind == "conflated":
            values.update(p0=3.5, p1=3.5, copy0_0=3.5, copy1_1=3.5)
    else:
        m = Model()
        x = [m.continuous(f"p{i}", lb=0, ub=10) for i in range(2)]
        y = [[m.binary(f"a{i}_{a}") for a in range(3)] for i in range(2)]
        for line in y:
            m.subject_to(sum(line) == 1)
        for a in range(3):
            m.subject_to(sum(line[a] for line in y) <= 1)
        for i in range(2):
            copies = []
            for a, c in enumerate([2, 5, 9]):
                if kind == "mixed" and a == 0:
                    m.subject_to((x[i] - c) ** 2 + 200 * y[i][a] <= 201)
                    continue
                v = m.continuous(f"copy{i}_{a}", lb=0, ub=10)
                copies.append(v)
                m.subject_to(v <= 10 * y[i][a])
                t = 1e-4 + 0.9999 * y[i][a]
                E = 1e-4 * (c * c - 1)
                m.subject_to(t * ((v / t - c) ** 2 - 1) + E * y[i][a] <= E)
            q = m.continuous(f"extra{i}", lb=0, ub=10)
            m.subject_to(q <= 10 * y[i][1])
            m.subject_to(x[i] == sum(copies) + q)
        distance = m.continuous("distance", lb=0, ub=10)
        m.subject_to(distance >= x[0] - x[1])
        m.subject_to(distance >= x[1] - x[0])
        m.minimize(distance)
        values = {"p0": 8, "p1": 8, "a0_1": 1, "a1_2": 1, "copy0_1": 4, "copy1_2": 8, "extra0": 4}
    return m, np.array([values.get(v.name, 0.0) for v in m._variables])


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("mixed", "mixed object membership"),
        ("extra", "full aggregation"),
        ("negated", "positive perspective product"),
        ("scaled", "zero pair information"),
        ("conflated", "bare variable in perspective body"),
    ],
)
def test_accepted_counterexamples_refuse_and_never_publish_without_an_incumbent(kind, reason):
    from discopt.validation.feasibility import verify_point

    m, point = unsafe_membership(kind)
    native = verify_point(m, point, with_objective=True)
    assert native.ok and native.objective == pytest.approx(point[-1])
    with pytest.raises(er.Refusal, match=reason):
        er.certify(m, deadline=time.perf_counter() + 5)
    # Exercise the real public wrapper in a fresh interpreter with availability
    # enabled before import. There is no incumbent to trigger a publication guard.
    code = """
import json,runpy,sys
ns=runpy.run_path(sys.argv[1])
m,point=ns['unsafe_membership'](sys.argv[2])
r=m.solve(time_limit=2,threads=1,max_nodes=0)
assert r.objective is None, (r.status,r.objective)
assert r.bound is None or r.bound <= point[-1], (r.bound,r.bound_valid)
print('RESULT',json.dumps([r.status,r.objective,r.bound,r.bound_valid]))
"""
    completed = subprocess.run(
        [
            os.path.expanduser("~/agent-tools/solver.sh"),
            "25",
            sys.executable,
            "-c",
            code,
            __file__,
            kind,
        ],
        env={
            **os.environ,
            "DISCOPT_EXCLUSIVE_REGION_POINTS": "1",
            "DISCOPT_MILP_CONCURRENT_CROSS": "0",
            "DISCOPT_DETERMINISTIC": "1",
        },
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "RESULT" in completed.stdout


@pytest.mark.parametrize(
    "scales",
    [
        {"row_scale": 8},
        {"product_scale": 4},
        {"body_scale": 8},
        {"row_scale": 0.5, "product_scale": 0.25, "body_scale": 2},
        {"row_scale": 1 / 2048},
        {"product_scale": 1 / 2048},
    ],
)
def test_positive_whole_row_and_nested_product_scaling_cover_accepted_boundary(scales, monkeypatch):
    from discopt.validation.feasibility import verify_point

    m = example(hull=True, **scales)
    # Exercise the native small-row cap as well as the absolute row allowance.
    delta = 5e-5 if min(scales.values()) <= 1 / 2048 else 1e-7
    values = {
        "p0": 3 + delta,
        "p1": 4 - delta,
        "a0_0": 1,
        "a1_1": 1,
        "copy0_0": 3 + delta,
        "copy1_1": 4 - delta,
        "distance": 1 - 2 * delta,
    }
    point = np.array([values.get(v.name, 0.0) for v in m._variables])
    assert verify_point(m, point, with_objective=True).ok
    certificate = er.certify(m, deadline=time.perf_counter() + 5)
    assert 0.5 < certificate.cheap_floor <= certificate.floor <= point[-1]
    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")
    kwargs = {"time_limit": 5.0, "max_nodes": 0}
    try:
        er.prepare(m, (), kwargs, "solve")
        r = SolveResult(status="node_limit", objective=None, bound=None, gap_certified=False)
        er.finish(m, r)
        assert r.objective is None and 0.5 < r.bound <= point[-1] and r.bound_valid
    finally:
        er.cleanup(m)


def test_nonunit_selected_denominator_keeps_ratios_distinct():
    from discopt.validation.feasibility import verify_point

    m = example(hull=True, denominator=(0.1, 0.85))
    values = {
        "p0": 2.85,
        "p1": 3.8,
        "a0_0": 1,
        "a1_1": 1,
        "copy0_0": 2.85,
        "copy1_1": 3.8,
        "distance": 0.95,
    }
    point = np.array([values.get(v.name, 0.0) for v in m._variables])
    assert verify_point(m, point, with_objective=True).ok
    c = er.certify(m, deadline=time.perf_counter() + 5)
    assert 0 < c.cheap_floor <= c.floor <= point[-1]


def test_continuous_zero_one_selectors_are_not_integrality_premises(monkeypatch):
    from discopt.validation.feasibility import verify_point

    m = example(continuous_selectors=True)
    point = np.array([1 / 3 if v.name.startswith("a") else 0.0 for v in m._variables])
    assert verify_point(m, point, with_objective=True).ok
    with pytest.raises(er.Refusal, match="binary grid"):
        er.certify(m, deadline=time.perf_counter() + 5)
    kwargs = {"time_limit": 60.0}
    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")
    er.prepare(m, (), kwargs, "solve")
    assert kwargs == {"time_limit": 60.0}


def test_grid_screen_precedes_continuous_row_polynomial_expansion(monkeypatch):
    m = Model()
    x = m.continuous("x", lb=0, ub=10)
    m.binary("selector")
    m.subject_to(x * x <= 4)
    m.minimize(x)

    def expensive(*args, **kwargs):
        raise AssertionError("continuous/nonlinear row expanded before a grid was proved")

    monkeypatch.setattr(er.Parser, "poly", expensive)
    with pytest.raises(er.Refusal, match="grid"):
        er.capture(m, budget())


@pytest.mark.parametrize("hull", [False, True])
@pytest.mark.parametrize("route", ["verify", "internal"])
@pytest.mark.parametrize("near_binary", [False, True])
def test_native_acceptance_limit_stays_above_the_certificate(hull, route, near_binary):
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solver import _check_constraint_feasibility
    from discopt.validation.feasibility import verify_point

    m = example(hull)
    c = er.certify(m, deadline=time.perf_counter() + 5)
    z = 1 - 1e-5 if near_binary else 1.0
    ev = make_evaluator(m)
    lower, upper = [], []
    for start, stop, row in ev.constraint_row_map():
        lower += [-1e20 if row.sense == "<=" else 0.0] * (stop - start)
        upper += [1e20 if row.sense == ">=" else 0.0] * (stop - start)

    def point(delta):
        values = {
            "p0": 3 + delta,
            "p1": 4 - delta,
            "a0_0": z,
            "a1_1": z,
            "copy0_0": 3 + delta,
            "copy1_1": 4 - delta,
            "distance": 1 - 2 * delta,
        }
        return np.array([values.get(v.name, 0.0) for v in m._variables])

    def accepted(delta):
        p = point(delta)
        if route == "verify":
            return verify_point(m, p).ok
        return _check_constraint_feasibility(ev, p, lower, upper, tol=1e-4)

    lo, hi = 0.0, 0.1
    assert accepted(lo) and not accepted(hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid in [lo, hi]:
            break
        if accepted(mid):
            lo = mid
        else:
            hi = mid
    assert accepted(lo) and not accepted(hi)
    assert c.floor <= point(lo)[-1]


def budget(limit=1000000):
    return er.Budget(time.perf_counter() + 5, limit=limit)


def test_weighted_pair_and_joint_are_independent_lower_certificates():
    balls = (er.Ball((Q(0),), Q(1)), er.Ball((Q(5),), Q(1)), er.Ball((Q(9),), Q(1)))
    edges = {}
    pair = Q(0)
    for a, b in itertools.combinations(range(3), 2):
        value, edges[a, b] = er.pair_certificate(balls[a], balls[b], (Q(2),))
        pair += value
    joint = er.joint_certificate(balls, (Q(2),), edges)
    assert float(pair) == pytest.approx(24)
    assert pair <= joint <= Q(28)
    assert float(joint) == pytest.approx(28)
    # An unrestricted split remains a bound; large invalid edge proposals clip.
    bad = {p: (1e5,) for p in edges}
    assert er.joint_certificate(balls, (Q(2),), bad) <= Q(28)
    assert (
        er.joint_certificate(balls, (Q(2),), edges, box=((Q(0), Q(10)),), split=[[3], [-2], [4]])
        <= 28
    )


def test_coincident_centers_zero_radius_and_weight_rejection():
    point = er.Ball((Q(0), Q(0)), Q(0))
    other = er.Ball((Q(3), Q(4)), Q(0))
    assert er.pair_certificate(point, point, (Q(1), Q(1)))[0] == 0
    assert er.pair_certificate(point, other, (Q(2), Q(1)))[0] == 10
    with pytest.raises(er.Refusal):
        er.pair_certificate(point, point, (Q(0), Q(1)))
    q = Q(7, 13)
    root = er.sqrt_upper(q)
    assert root * root >= q and (root - Q(1, 1 << 128)) ** 2 <= q


def test_derivative_rounding_and_objective_cancellation_are_paid():
    # The mathematical derivative cancels; its floating evaluation still needs
    # an error allowance. Exact renamed expressions may safely reuse it.
    x = ("v", 0)
    term = ("*", ("q", Q(1 << 40)), x)
    tree = ("-", ("+", term, x), term)
    value_error, derivative_error, _ = er.floating_allowances(tree, [(Q(1), Q(2))], budget())
    assert value_error > 0 and derivative_error > 0
    m = example()
    t = m._variables[-1]
    m.minimize(((1e30 * t) + t) - 1e30 * t)
    # Exact expansion recovers objective t. The stored floating expression has
    # cancellation far larger than the geometric floor, so certification refuses.
    with pytest.raises(er.Refusal, match="positive floor"):
        er.certify(m, deadline=time.perf_counter() + 5)


def test_changed_native_rounding_mode_refuses():
    import ctypes
    import platform

    if sys.platform != "linux" or platform.machine() != "x86_64":
        pytest.skip("admitted glibc floating environment")
    library = ctypes.CDLL(None)
    previous = library.fegetround()
    try:
        assert library.fesetround(0x400) == 0  # FE_DOWNWARD on admitted x86_64 glibc
        with pytest.raises(er.Refusal, match="rounding"):
            er.certify(example(), deadline=time.perf_counter() + 5)
    finally:
        assert library.fesetround(previous) == 0


def test_native_binary64_tolerances_and_rounded_bound_endpoints_are_covered():
    from discopt.validation import feasibility

    assert er._BINARY_TOL >= Q.from_float(feasibility.INT_TOL)
    for side in [0.0, 1.0, -1.0, 1e20, -1e20]:
        native = 1e-6 + 1e-4 * abs(side)
        allowance = er.bound_allowance(Q.from_float(side))
        assert Q.from_float(side + native) - Q.from_float(side) <= allowance
        assert Q.from_float(side) - Q.from_float(side - native) <= allowance


def test_matrix_bound_check_at_zero_fits_the_envelope():
    from discopt.solver import _matrix_solution_feasible

    x = -(1e-6 + 5e-16)
    assert _matrix_solution_feasible([x], None, None, None, None, [(0, 1)])
    assert -er.bound_allowance(Q(0)) <= Q(x) <= 1 + er.bound_allowance(Q(1))


def test_out_of_range_derivative_refuses_even_with_small_weighted_terms():
    m = Model()
    v = m.continuous("v", lb=0, ub=2**-10)
    z = m.binary("z")
    m.subject_to((2.0**600) * ((2.0**430) * (v - (2.0**-10) * z)) <= 0)
    box = [(Q(0), Q(1, 1024)), (Q(0), Q(1))]
    work = budget()
    parser = er.Parser(m._variables, work)
    tree = parser.capture(m._constraints[0].body)
    p = parser.poly(tree)
    with pytest.raises(er.Refusal, match="matrix row scale overflow"):
        er.polynomial_allowance(p, tree, box, work)


def test_changed_native_verification_tolerances_refuse(monkeypatch):
    from discopt.validation import feasibility

    monkeypatch.setattr(feasibility, "INT_TOL", 0.1)
    with pytest.raises(er.Refusal, match="verification tolerances"):
        er.certify(example(), deadline=time.perf_counter() + 5)


@pytest.mark.parametrize("work", [1, 8, 100, 10000])
def test_interrupted_cover_bounds_every_completion(work):
    costs = [[Q(0) if a == b else Q((a - b) ** 2 + 1, 7) for b in range(6)] for a in range(6)]
    exact = min(
        sum(costs[a][b] for a, b in itertools.combinations(S, 2))
        for S in itertools.combinations(range(6), 3)
    )
    result = er.subset_floor(costs, 3, budget(work))
    assert 0 <= result.bound <= exact
    if work == 10000:
        assert float(result.bound) == pytest.approx(float(exact), abs=1e-10)


def test_interrupted_refinement_retains_the_leaf_in_process():
    costs = [[Q(abs(a - b)) for b in range(4)] for a in range(4)]

    def interrupted(_):
        raise er.Refusal("interrupted leaf")

    result = er.subset_floor(costs, 2, budget(), refine=interrupted)
    assert result.bound <= 1
    with pytest.raises(er.Refusal):
        er.subset_floor(costs, 5, budget())
    with pytest.raises(er.Refusal):
        er.subset_floor([], 2, budget())


@pytest.mark.parametrize("hull", [False, True])
def test_capture_and_native_tolerance_envelope_preserve_source(hull):
    m = example(hull)
    rows = tuple(m._constraints)
    boxes = [(v.lb.copy(), v.ub.copy()) for v in m._variables]
    result = er.certify(m, deadline=time.perf_counter() + 5)
    assert 0.9 < result.cheap_floor <= result.floor < 1
    assert tuple(m._constraints) == rows
    assert all(
        np.array_equal(v.lb, lo) and np.array_equal(v.ub, hi)
        for v, (lo, hi) in zip(m._variables, boxes)
    )
    if hull:
        # Positive off residuals do not imply infeasibility or erase the links.
        assert all(ball.radius > 1 for ball in result.envelope.balls)
    with pytest.raises(er.Refusal):
        er.capture(example(hull, capacity=False), budget())


def admitted(monkeypatch):
    m = example()
    certificate = er.certify(m, deadline=time.perf_counter() + 5)
    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")
    er._local.states = {
        id(m): {
            "certificate": certificate,
            "published": None,
            "failed": False,
            "verification_limit": 1.0,
        }
    }
    return m, certificate


def test_reporting_bound_keeps_absent_incumbent_and_stronger_valid_bound(monkeypatch):
    m, c = admitted(monkeypatch)
    r = SolveResult(status="time_limit", objective=None, bound=None, gap_certified=False)
    er.finish(m, r)
    assert r.objective is None and r.gap is None
    assert r.bound == c.floor and r.bound_valid and r.bound_source == "exclusive_region_certificate"
    r2 = SolveResult(
        status="time_limit",
        objective=None,
        bound=1.0,
        bound_valid=True,
        bound_source="bnb_tree",
        gap_certified=False,
    )
    er.finish(m, r2)
    assert r2.bound == 1.0 and r2.bound_source == "bnb_tree"
    er.cleanup(m)


def test_existing_and_later_low_incumbents_are_reported_without_capping(monkeypatch, caplog):
    m, c = admitted(monkeypatch)
    r = SolveResult(status="time_limit", objective=c.floor / 2, bound=0.0, gap_certified=False)
    er.finish(m, r)
    assert r.bound == 0.0 and er._local.states[id(m)]["failed"]
    assert "publication refused" in caplog.text
    er._local.states[id(m)]["failed"] = False
    r = SolveResult(status="time_limit", bound=None, gap_certified=False)
    er.finish(m, r)
    assert not er.observe_incumbent(m, c.floor / 2)
    assert r.bound == c.floor  # never manufacture a closed gap by capping
    assert "later incumbent" in caplog.text
    er.cleanup(m)


def test_refusal_leaves_all_arguments_and_budgets_untouched(monkeypatch):
    m = example(capacity=False)
    kwargs = {"time_limit": 3.0, "max_nodes": 5}
    before = dict(kwargs)
    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")
    er.prepare(m, (), kwargs, "solve")
    assert kwargs == before and id(m) not in getattr(er._local, "states", {})
    monkeypatch.setattr(er, "certify", lambda *a, **kw: (_ for _ in ()).throw(er.Refusal("budget")))
    er.prepare(example(), (), kwargs, "solve")
    assert kwargs == before


def test_reporting_union_checks_the_snapped_branch(monkeypatch):
    m, certificate = admitted(monkeypatch)
    values = {v.name: np.asarray(0.0) for v in m._variables}
    values.update(
        p0=np.asarray(3.0),
        p1=np.asarray(4.0),
        distance=np.asarray(1.0),
        a0_0=np.asarray(1.0 + 5e-6),
        a1_1=np.asarray(1.0 + 5e-6),
    )
    r = SolveResult(status="time_limit", objective=1.0, x=values, bound=0.0, gap_certified=False)
    er.finish(m, r)
    assert r.bound == certificate.floor and r.bound_valid
    er.cleanup(m)


def test_vector_and_unbounded_models_refuse_before_scalar_conversion(monkeypatch):
    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")
    m = Model()
    x = m.continuous("vector", shape=(2,), lb=0, ub=10)
    m.minimize(x.sum())
    kwargs = {"time_limit": 7.0}
    er.prepare(m, (), kwargs, "solve")
    assert kwargs == {"time_limit": 7.0}
    m = Model()
    x = m.continuous("free")
    m.minimize(x)
    er.prepare(m, (), kwargs, "solve")
    assert kwargs == {"time_limit": 7.0}


def test_indicator_and_disjunctive_rows_refuse_without_touching_budgets(monkeypatch):
    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")
    for disjunctive in [False, True]:
        m = example()
        x, z = m._variables[0], m._variables[2]
        if disjunctive:
            m.either_or([[x <= 4], [x >= 6]])
        else:
            m.if_then(z, [x <= 4])
        kwargs = {"time_limit": 7.0, "max_nodes": 2}
        before = dict(kwargs)
        er.prepare(m, (), kwargs, "solve")
        assert kwargs == before and id(m) not in getattr(er._local, "states", {})


def test_nested_subproblem_refuses_before_certificate_work(monkeypatch):
    from _solve_entry import owned
    from discopt.modeling.core import _solve_owns_model

    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")

    def unexpected(*a, **kw):
        raise AssertionError("nested problem reached certificate work")

    monkeypatch.setattr(er, "certify", unexpected)
    parent, child = example(), example()
    kwargs = {"time_limit": 7.0}
    with owned(parent), _solve_owns_model(child):
        er.prepare(child, (), kwargs, "solve")
    assert kwargs == {"time_limit": 7.0}


def test_custom_acceptance_options_refuse_before_certificate_work(monkeypatch):
    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")

    def unexpected(*a, **kw):
        raise AssertionError("unsupported option reached certificate work")

    monkeypatch.setattr(er, "certify", unexpected)
    for extra in [
        {"integer_tolerance": 0.1},
        {"feasibility_tolerance": 0.1},
        {"verify_incumbent": np.bool_(False)},
    ]:
        kwargs = {"time_limit": 7.0, **extra}
        before = dict(kwargs)
        er.prepare(example(), (), kwargs, "solve")
        assert kwargs == before


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="pinned CPython 3.12 frame contract")
@pytest.mark.parametrize("startup", ["0", "1"])
def test_import_lifecycle_and_baseline_entry_frame_fingerprints(startup):
    code = """
import os,json,sys
from discopt.modeling import Model
from discopt.modeling import core
from discopt.solver import solve_model
os.environ['DISCOPT_EXCLUSIVE_REGION_POINTS']='1'
chains=[]
for fn in [Model.solve,solve_model]:
    chain=[]
    while fn is not None:
        c=fn.__code__
        chain.append([c.co_nlocals,c.co_stacksize,len(c.co_cellvars),len(c.co_freevars)])
        fn=getattr(fn,'__wrapped__',None)
    chains.append(chain)
print(json.dumps([core._EXCLUSIVE_REGION_POINTS_AVAILABLE,
                  'discopt.solvers.exclusive_regions' in sys.modules,chains]))
"""
    # This assertion pins the baseline startup path. Select it explicitly;
    # unrelated default-on features choose a different ownership wrapper.
    from pathlib import Path

    fixture = json.loads((Path(__file__).parent / "solve_frame_layout.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update({switch: "0" for switch in fixture["off_switches"]})
    env["DISCOPT_EXCLUSIVE_REGION_POINTS"] = startup
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    available, loaded, chains = json.loads(result.stdout.strip().splitlines()[-1])
    assert available == loaded == (startup == "1")
    # Captured from the frozen baseline. These include every existing wrapper,
    # not only the feature's immediate caller, and pin their chunk sizes.
    assert chains == [
        [[4, 5, 0, 1], [6, 7, 0, 1], [144, 12, 20, 0]],
        [
            [6, 7, 0, 1],
            [7, 6, 0, 2],
            [2, 5, 0, 1],
            [33, 7, 0, 1],
            [8, 8, 5, 1],
            [5, 5, 0, 1],
            [3, 6, 0, 1],
            [3, 5, 0, 1],
            [8, 5, 0, 1],
            [10, 9, 0, 2],
            [3, 5, 0, 1],
            [995, 22, 58, 0],
        ],
    ]


@pytest.mark.parametrize("old", [None, 0.0, 0.999])
def test_native_optimal_result_is_preserved(monkeypatch, old):
    m, _ = admitted(monkeypatch)
    r = SolveResult(status="optimal", objective=1.0, bound=old, gap_certified=True)
    before = vars(r).copy()
    er.finish(m, r)
    assert vars(r) == before
    er.cleanup(m)


@pytest.mark.parametrize("refuse", [False, True])
def test_shared_verifier_import_is_not_feature_time_but_keeps_entry_deadline(monkeypatch, refuse):
    import builtins
    from types import SimpleNamespace

    model = example()
    clock = [100.0]
    monkeypatch.setattr(er, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    real_import = builtins.__import__

    def importing(name, *args, **kwargs):
        result = real_import(name, *args, **kwargs)
        if name == "discopt.validation":
            clock[0] += 0.4
        return result

    monkeypatch.setattr(builtins, "__import__", importing)
    capture, envelope = er.capture, er.envelope

    def captured(model, budget):
        assert budget.deadline == 104.0
        clock[0] += 0.125
        return capture(model, budget)

    def enclosed(source, budget):
        assert budget.deadline == 104.0
        clock[0] += 0.25
        if refuse:
            raise er.Refusal("after shared import")
        return envelope(source, budget)

    monkeypatch.setattr(er, "capture", captured)
    monkeypatch.setattr(er, "envelope", enclosed)
    markers = []
    monkeypatch.setattr(er, "marker", lambda applicable, acted, seconds: markers.append(seconds))
    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")
    kwargs = {"time_limit": 60.0}
    try:
        er.prepare(model, (), kwargs, "solve")
        if refuse:
            assert kwargs == {"time_limit": 60.0}
        else:
            assert kwargs["time_limit"] == pytest.approx(59.225)
            result = SolveResult(status="node_limit", objective=None, bound=None)
            er.finish(model, result)
        assert markers == pytest.approx([0.375])
    finally:
        er.cleanup(model)


def test_unused_return_verification_budget_is_not_charged(monkeypatch):
    m = example()
    c = er.certify(m, deadline=time.perf_counter() + 5)
    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")
    monkeypatch.setattr(er, "certify", lambda *args, **kwargs: c)
    kwargs = {"time_limit": 60.0}
    try:
        er.prepare(m, (), kwargs, "solve")
        assert 59.95 < kwargs["time_limit"] <= 60.0
    finally:
        er.cleanup(m)


def test_matrix_row_term_limit_counts_literal_columns():
    rows = [("v", i) for i in range(1001)]
    box = [(Q(0), Q(1))] * 1001
    assert er.floating_allowances(("sum", *rows[:-1]), box, budget())[2] == 1000
    with pytest.raises(er.Refusal, match="matrix row term limit"):
        er.floating_allowances(("sum", *rows), box, budget())
