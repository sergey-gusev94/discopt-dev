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


def example(hull=False, capacity=True):
    m = Model()
    x = [m.continuous(f"p{i}", lb=0, ub=10) for i in range(2)]
    y = [[m.binary(f"a{i}_{a}") for a in range(3)] for i in range(2)]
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
                scale = 1e-4 + 0.9999 * z
                extra = 1e-4 * (c * c - 1)
                m.subject_to(scale * ((v / scale - c) ** 2 - 1) + extra * z <= extra)
            else:
                m.subject_to((x[i] - c) ** 2 + 200 * z <= 201)
        if hull:
            m.subject_to(x[i] == sum(copies))
    distance = m.continuous("distance", lb=0, ub=10)
    m.subject_to(distance >= x[0] - x[1])
    m.subject_to(distance >= x[1] - x[0])
    m.minimize(distance)
    return m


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
    value_error, derivative_error = er.floating_allowances(tree, [(Q(1), Q(2))], budget())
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

    if sys.platform != "linux" or er.platform.machine() != "x86_64":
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
    assert r.bound == c.floor and r.bound_valid and r.bound_source == "root_relaxation"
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
    from discopt.modeling.core import _solve_owns_model

    monkeypatch.setenv("DISCOPT_EXCLUSIVE_REGION_POINTS", "1")

    def unexpected(*a, **kw):
        raise AssertionError("nested problem reached certificate work")

    monkeypatch.setattr(er, "certify", unexpected)
    parent, child = example(), example()
    kwargs = {"time_limit": 7.0}
    with _solve_owns_model(parent), _solve_owns_model(child):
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
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DISCOPT_EXCLUSIVE_REGION_POINTS": startup},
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
