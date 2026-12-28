"""Contracts for independent, tolerance-paid neighborhood tour certificates."""

import inspect
import os
import subprocess
import sys
import json
from pathlib import Path
from fractions import Fraction as F

import numpy as np
import pytest
from discopt import Model
import discopt.modeling as dm
from discopt.solvers import neighborhood_tours as nt


def model(n=3, extra=None, reverse=False):
    m = Model()
    p = [m.continuous(f"p{i}", lb=-2, ub=10 * n) for i in range(n)]
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if extra is not None:
        edges.append(extra)
        if extra[0] != extra[1]:
            edges.append((2, 3) if extra[0] < extra[1] else (3, 2))
    y = [m.binary(f"y{k}") for k in range(len(edges))]
    for i in range(n):
        m.subject_to((p[i] - 10 * i) ** 2 <= 1)
        # The parallel binary is deliberately included at BOTH endpoints.
        m.subject_to(sum(y[k] for k, (a, b) in enumerate(edges) if i in (a, b)) == 2)
    m.minimize(
        sum(
            y[k] * dm.sqrt((p[b] - p[a]) ** 2 if reverse else (p[a] - p[b]) ** 2)
            for k, (a, b) in enumerate(edges)
        )
    )
    return m


@pytest.mark.parametrize("edge", [(0, 1), (1, 0), (0, 0)])
def test_simple_graph_gate_with_consistent_degree_rows(edge):
    m = model(4, edge)
    if edge[0] != edge[1]:
        from discopt.validation.feasibility import verify_point

        # Two parallel two-cycles are feasible at cost 32. A simple four-cycle
        # has cost at least 56; enumerating only simple cycles would be wrong.
        point = np.array([1.0, 9.0, 21.0, 29.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        checked = verify_point(m, point, with_objective=True)
        assert checked.ok and checked.objective == 32
    with pytest.raises(nt.Refusal, match="parallel|self-loop|non-pair"):
        nt.Capture(m)


def test_direction_and_private_region_contract():
    c = nt.Capture(model(reverse=True))
    assert c.edges == [(0, 1), (0, 2), (1, 2)]
    assert c.allowance > F(1, 10**5) * c.sum_G
    # verify_point's scale/distance band can exceed the targeted 1e-4 band.
    assert c.regions[2]["r2"][0] > 1 + F(1, 10**4)


def test_near_tolerance_native_accepted_point_is_preserved():
    from discopt.validation.feasibility import verify_point

    m = model()
    point = np.array([1 + 2e-8, 9.0, 19.0, 1.0, 1.0, 1.0])
    checked = verify_point(m, point, with_objective=True)
    assert checked.ok, checked.reason
    c = nt.Capture(m)
    lower, *counts = c.bound(2.0)
    near_integer_objective = 2 * (19 - point[0]) * (1 - 9e-6)
    assert lower <= near_integer_objective < 36
    assert counts[-2] and not counts[-1]


@pytest.mark.parametrize("q", [F(0), F(1, 2**1074), F(2), F(10**100)])
def test_roots_are_upper_certificates_at_zero_and_tiny_values(q):
    r = nt.rootup(q)
    assert r >= 0 and r * r >= q
    with pytest.raises(nt.Refusal, match="domain"):
        nt.rootup(-F(1, 2**1074))


def test_zero_length_norm_uses_holder_error():
    m = model()
    c = nt.Capture(m)
    p = m._variables[0]
    interval, error = c.eval(dm.sqrt((p - p) ** 2))
    assert interval[0] == 0 and error > 0


def ordinary(model, time_limit=60, **kwargs):
    return None


@pytest.mark.parametrize(
    "args,kwargs", [((60,), {}), ((), {"time_limit": 60}), ((), {"time_limit": None})]
)
def test_refusal_retains_argument_objects_and_model(monkeypatch, args, kwargs):
    monkeypatch.setattr(nt, "neighborhood_tours_enabled", lambda: True)
    m = Model()
    x = m.continuous("x", lb=-1, ub=1)
    m.minimize(dm.sin(x))
    before = tuple(m._variables), tuple(m._constraints), m._objective
    got_args, got_kwargs = nt.prepare(m, ordinary, args, kwargs)
    assert got_args is args and got_kwargs is kwargs
    assert before == (tuple(m._variables), tuple(m._constraints), m._objective)
    assert nt._PLANS.get() is None


def test_default_on_can_be_disabled_and_reenabled():
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    script = """import os
from discopt._solve_features import NEIGHBORHOOD_TOURS_AVAILABLE, neighborhood_tours_enabled
assert NEIGHBORHOOD_TOURS_AVAILABLE and neighborhood_tours_enabled()
os.environ['DISCOPT_NEIGHBORHOOD_TOURS'] = '0'
assert not neighborhood_tours_enabled()
os.environ['DISCOPT_NEIGHBORHOOD_TOURS'] = '1'
assert neighborhood_tours_enabled()
"""
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=30)


def test_startup_availability_snapshot():
    script = """import os
from discopt._solve_features import neighborhood_tours_enabled
os.environ['DISCOPT_NEIGHBORHOOD_TOURS']='1'
assert not neighborhood_tours_enabled()
"""
    env = {**os.environ, "DISCOPT_NEIGHBORHOOD_TOURS": "0"}
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=20)


def test_unsupported_arithmetic_refuses_before_exact_capture(monkeypatch):
    monkeypatch.setattr(nt, "neighborhood_tours_enabled", lambda: True)

    def refuse():
        raise nt.Refusal("unsupported arithmetic")

    def unexpected(*args):
        pytest.fail("capture ran before its arithmetic precondition")

    monkeypatch.setattr(nt, "platform_contract", refuse)
    monkeypatch.setattr(nt, "Capture", unexpected)
    args, kwargs = (), {"time_limit": 60}
    got_args, got_kwargs = nt.prepare(model(), ordinary, args, kwargs)
    assert got_args is args and got_kwargs is kwargs


def test_baseline_wrapper_frame_fingerprint():
    # Main has other installed lifecycles. Isolate this feature against the
    # unchanged baseline contract in a fresh process, as in the full-chain test.
    here = Path(__file__).parent
    fixture = json.loads((here / "solve_frame_layout.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update({flag: "0" for flag in fixture["off_switches"]})
    env.update(DISCOPT_NEIGHBORHOOD_TOURS="1", DISCOPT_DISSECTION_LAYOUTS="0",
               DISCOPT_RECTANGLE_LAYOUTS="0", DISCOPT_FRUSTRATED_CYCLES="0",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    script = """import inspect
from discopt import Model
wrapper = Model.solve.__wrapped__.__code__
assert wrapper.co_varnames == ('model', 'args', 'kwargs', 'owner', 'result', 'solution_state_fingerprint')
assert (wrapper.co_stacksize, wrapper.co_freevars, wrapper.co_cellvars) == (7, ('fn',), ())
assert '_tours' not in ' '.join(inspect.unwrap(Model.solve).__code__.co_varnames)
"""
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=30)


def test_interrupted_search_never_publishes_visited_leaf_minimum():
    from discopt._rust import neighborhood_tours_bound

    c = nt.Capture(model(5))
    centers = [nt.enclosure(x) for r in c.regions for x in r["center"]]
    radii = [nt.enclosure(x) for r in c.regions for x in r["r2"]]
    value, nodes, leaves, evaluations, complete, wall_stop = neighborhood_tours_bound(
        5, 1, centers, radii, c.edges, [], [], [], 2.0, maxnodes=0
    )
    assert not complete and nodes == 1 and leaves == 0 and evaluations > 0
    assert 0 <= value <= 76


def test_keep_incumbent_fallback_withholds_bound():
    from discopt.modeling.core import SolveResult

    # The ordinary fallback's result must retain its independent provenance.
    m = model()
    proof = nt.Proof(35.0, 0.01, m, (), None, 1, 1, 1, True)
    nt._PLANS.set({id(m): proof})
    nt.refuse_incumbent_fallback()
    assert proof.refused == "keep-the-incumbent fallback"
    result = SolveResult(
        status="node_limit",
        bound=10.0,
        bound_valid=True,
        bound_source="root_relaxation",
    )
    nt.finish(m, result)
    assert result.bound == 10 and result.bound_source == "root_relaxation"
    assert nt._PLANS.get() is None


def test_bound_publication_uses_native_provenance_and_gap_formula():
    from discopt.modeling.core import SolveResult
    from discopt.solvers._gap import reported_gap

    m = model()
    nt._PLANS.set({id(m): nt.Proof(0.25, 0.01, m, (), None, 1, 1, 1, True)})
    result = SolveResult(
        status="node_limit",
        objective=0.5,
        bound=0.1,
        bound_valid=True,
        bound_source="root_relaxation",
    )
    nt.finish(m, result)
    assert (
        result.bound == 0.25
        and result.bound_source == "neighborhood_tours"
        and result.bound_valid
    )
    assert result.gap == reported_gap(0.5, 0.25)
    assert nt._PLANS.get() is None


def test_admitted_plan_and_late_refusal_preserve_budgets(monkeypatch):
    monkeypatch.setattr(nt, "neighborhood_tours_enabled", lambda: True)
    monkeypatch.setattr(nt, "platform_contract", lambda: None)
    monkeypatch.setattr(nt.Capture, "bound", lambda *args: (35.0, 1, 1, 1, True, False))
    m = model()
    args, kwargs = (3600.0,), {"max_nodes": 2}
    got_args, got_kwargs = nt.prepare(m, ordinary, args, kwargs)
    assert got_args is args and got_kwargs is kwargs
    assert id(m) in nt._PLANS.get()
    nt.refuse_incumbent_fallback()
    nt.abort(m)
    assert nt._PLANS.get() is None


def test_recentred_twin_refuses_tour_session(monkeypatch):
    from discopt.solvers._publication import recentred_inner

    monkeypatch.setattr(nt, "neighborhood_tours_enabled", lambda: True)
    m = model()
    args, kwargs = (60.0,), {"max_nodes": 2}
    try:
        nt.prepare(m, ordinary, args, kwargs)
        assert id(m) in nt._PLANS.get()
    finally:
        nt.abort(m)

    def check_refusal():
        got_args, got_kwargs = nt.prepare(m, ordinary, args, kwargs)
        assert got_args is args and got_kwargs is kwargs
        assert nt._PLANS.get() is None

    with recentred_inner():
        check_refusal()
    m._recentre_inner = True
    check_refusal()


def test_bound_publication_retains_default_absolute_gap_near_zero():
    from discopt.modeling.core import SolveResult

    m = model()
    nt._PLANS.set({id(m): nt.Proof(0.0, 0.01, m, (), None, 1, 1, 1, True)})
    result = SolveResult(
        status="optimal",
        objective=5e-7,
        bound=-1e-7,
        bound_valid=True,
        bound_source="root_relaxation",
        gap=0.0,
    )
    nt.finish(m, result)
    assert result.bound == 0 and result.gap == 0 and result.status == "optimal"


@pytest.mark.parametrize("probe_directory", ["neutral", "discopt"])
@pytest.mark.parametrize("route", ["inline", "worker"])
@pytest.mark.parametrize("switch", ["0", "1"])
def test_pinned_baseline_active_frame_chain(route, switch, probe_directory, tmp_path):
    from discopt.solver import _stack_chunks_thrash

    here = Path(__file__).parent
    output = tmp_path / "chain.json"
    probe = tmp_path / probe_directory / "_neighborhood_frame_probe.py"
    probe.parent.mkdir()
    probe.write_text((here / "_neighborhood_frame_probe.py").read_text())
    fixture = json.loads((here / "solve_frame_layout.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update({flag: "0" for flag in fixture["off_switches"]})
    env.update({
        "DISCOPT_DISSECTION_LAYOUTS": "0",
        "DISCOPT_RECTANGLE_LAYOUTS": "0",
        "DISCOPT_FRUSTRATED_CYCLES": "0",
        "DISCOPT_NEIGHBORHOOD_TOURS": switch,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    })
    subprocess.run(
        [
            sys.executable,
            str(probe),
            route,
            str(output),
        ],
        env=env,
        check=True,
        timeout=60,
    )
    expected = json.loads((here / "data/neighborhood_tours_frames.json").read_text())[
        route
    ]
    if _stack_chunks_thrash():
        # The same two frames sit just outside the solve body on either route.
        expected[2:2] = fixture[route][2:4]
    assert json.loads(output.read_text()) == expected


def test_jacobian_error_does_not_cancel_with_exact_polynomial_terms():
    m = model()
    c = nt.Capture(m)
    p = m._variables[0]
    plain = (p - 1) ** 2
    cancelled = plain + 1e12 * p - 1e12 * p
    assert c.poly(plain) == c.poly(cancelled)
    assert c.row_band(cancelled, c.poly(cancelled)) > c.row_band(plain, c.poly(plain))


def test_polynomial_budget_counts_repeated_large_negations():
    m = Model()
    p = [[m.continuous(f"p{i}_{k}", lb=-2, ub=30) for k in range(16)] for i in range(3)]
    edges = [(0, 1), (0, 2), (1, 2)]
    y = [m.binary(f"y{e}") for e in range(3)]
    for i in range(3):
        m.subject_to(sum((v - 10 * i) ** 2 for v in p[i]) <= 1)
        m.subject_to(sum(y[e] for e, pair in enumerate(edges) if i in pair) == 2)
    m.minimize(
        sum(
            y[e] * dm.sqrt(sum((p[i][k] - p[j][k]) ** 2 for k in range(16)))
            for e, (i, j) in enumerate(edges)
        )
    )
    c = nt.Capture(m)
    terms = [v for block in p for v in block]
    while len(terms) > 1:
        terms = [
            terms[k] + terms[k + 1] if k + 1 < len(terms) else terms[k]
            for k in range(0, len(terms), 2)
        ]
    expression = terms[0] ** 2
    for _ in range(100):
        expression = -expression
    with pytest.raises(nt.Refusal, match="polynomial budget"):
        c.poly(expression)


@pytest.mark.parametrize("sign", [-1, 1])
def test_outward_endpoint_refuses_infinity(sign):
    with pytest.raises(nt.Refusal, match="nonfinite outward endpoint"):
        nt.enclosure(sign * (F(sys.float_info.max) + 1))


def test_public_overflow_refusal_preserves_ordinary_solve(monkeypatch):
    import math

    monkeypatch.setattr(nt, "neighborhood_tours_enabled", lambda: True)
    m = Model()
    p = [m.continuous(f"p{i}", lb=-1, ub=31) for i in range(3)]
    y = [m.binary(f"y{i}") for i in range(3)]
    edges = [(0, 1), (0, 2), (1, 2)]
    for i in range(3):
        m.subject_to(
            (math.ldexp(1.0, -1022) * p[i] ** 2 + 0.0125) - 0.0125
            <= float.fromhex("0x1.fffcb923a2986p+1")
        )
        m.subject_to(sum(y[e] for e, pair in enumerate(edges) if i in pair) == 2)
    m.minimize(
        sum(y[e] * dm.sqrt((p[i] - p[j]) ** 2) for e, (i, j) in enumerate(edges))
    )
    args, kwargs = (), {"time_limit": 60.0, "threads": 1, "max_nodes": 1}
    a, k = nt.prepare(m, ordinary, args, kwargs)
    assert a is args and k is kwargs and nt._PLANS.get() is None
    result = m.solve(**kwargs)
    assert result.status == "optimal" and result.objective == 0.0


def test_unexpected_prepare_exception_refuses(monkeypatch):
    monkeypatch.setattr(nt, "neighborhood_tours_enabled", lambda: True)

    def fail(*args):
        raise AttributeError("unexpected private preflight failure")

    monkeypatch.setattr(nt.copy, "deepcopy", fail)
    m = model()
    args, kwargs = (), {"time_limit": 60.0}
    a, k = nt.prepare(m, ordinary, args, kwargs)
    assert a is args and k is kwargs and nt._PLANS.get() is None


def test_unexpected_finish_exception_preserves_result(monkeypatch):
    from discopt.modeling.core import SolveResult
    from discopt.solvers import _gap

    m = model()
    nt._PLANS.set({id(m): nt.Proof(0.25, 0.01, m, (), None, 1, 1, 1, True)})
    result = SolveResult(
        status="node_limit",
        objective=0.5,
        bound=0.1,
        bound_valid=True,
        bound_source="root_relaxation",
        gap=0.4,
    )
    before = dict(vars(result))

    def fail(*args, **kwargs):
        raise RuntimeError("unexpected gap failure")

    monkeypatch.setattr(_gap, "reported_gap", fail)
    nt.finish(m, result)
    assert vars(result) == before and nt._PLANS.get() is None


def test_safety_cap_and_stop_diagnostic(monkeypatch, capsys):
    monkeypatch.setattr(nt, "neighborhood_tours_enabled", lambda: True)
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    seen = []

    def bound(self, seconds):
        seen.append(seconds)
        return 35.0, 1, 0, 256, False, True

    monkeypatch.setattr(nt.Capture, "bound", bound)
    m = model()
    nt.prepare(m, ordinary, (), {"time_limit": 60.0})
    assert 20 < seen[0] <= 30
    from discopt.modeling.core import SolveResult

    result = SolveResult(
        status="node_limit", bound=0.0, bound_valid=True, bound_source="root_relaxation"
    )
    nt.finish(m, result)
    assert result.solver_stats["neighborhoodtours/wall_stop"]
    assert "wall_stop=1" in capsys.readouterr().err


def test_initial_floor_safety_stop_is_logged_as_refusal(monkeypatch, capsys):
    monkeypatch.setattr(nt, "neighborhood_tours_enabled", lambda: True)
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")

    def stop(*args):
        raise nt.Refusal("wall safety cap")

    monkeypatch.setattr(nt.Capture, "bound", stop)
    args, kwargs = (), {"time_limit": 60.0}
    m = model()
    a, k = nt.prepare(m, ordinary, args, kwargs)
    assert a is args and k is kwargs and nt._PLANS.get() is None
    assert "wall_stop=1 refusal=wall safety cap" in capsys.readouterr().err


def test_failed_native_bound_update_preserves_ordinary_result(monkeypatch):
    from discopt.modeling.core import SolveResult

    m = model()
    nt._PLANS.set({id(m): nt.Proof(0.25, 0.01, m, (), None, 1, 1, 1, True)})
    result = SolveResult(
        status="node_limit",
        objective=0.5,
        bound=0.1,
        bound_valid=True,
        bound_source="root_relaxation",
        gap=0.4,
    )
    before = dict(vars(result))

    def fail(self, bound, **kwargs):
        self.bound = bound
        raise RuntimeError("failed private update")

    monkeypatch.setattr(SolveResult, "_set_bound", fail)
    nt.finish(m, result)
    assert vars(result) == before and nt._PLANS.get() is None


def test_diagnostic_io_failure_preserves_the_completed_result(monkeypatch):
    from discopt.modeling.core import SolveResult

    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")

    def fail(*args, **kwargs):
        raise OSError("closed diagnostic stream")

    monkeypatch.setattr(nt, "print", fail, raising=False)
    m = model()
    nt._PLANS.set({id(m): nt.Proof(0.25, 0.01, m, (), None, 1, 1, 1, True)})
    result = SolveResult(
        status="node_limit",
        objective=0.5,
        bound=0.1,
        bound_valid=True,
        bound_source="root_relaxation",
    )
    nt.finish(m, result)
    assert result.status == "node_limit" and result.bound == 0.25
    assert nt._PLANS.get() is None
