"""Packing certificates: an independent small-model oracle and entry contracts."""

import json
import math
import os
import subprocess
import sys
from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from discopt import Model
from discopt import _dissection_layouts_entry as entry
from discopt.modeling.core import SolveResult
from discopt.solvers import _layout_proof as proof
from discopt.solvers import dissection_layouts as adapter
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.unit


def budget(limit=proof.MAX_WORK):
    return proof.Budget(proof.CLOCK() + 10, limit)


def rooms(outline=(1, 2), area=1, lower=0.1, fixed=False, bigm=None):
    """Write the source independently of the decoder, with two private rooms."""
    m = Model()
    b = [m.integer(f"b{k}", lb=0, ub=100) for k in range(2)]
    wh = [
        (m.continuous(f"w{i}", lb=lower, ub=1), m.continuous(f"h{i}", lb=lower, ub=2))
        for i in range(2)
    ]
    xy = [(m.continuous(f"X{i}"), m.continuous(f"Y{i}")) for i in range(2)]
    d = [m.continuous("Dx"), m.continuous("Dy")]
    W, H = outline
    Mx, My = outline if bigm is None else bigm
    if fixed:
        W = m.continuous("outline_x", lb=W, ub=W)
        H = m.continuous("outline_y", lb=H, ub=H)
    for (w, h), (x, y) in zip(wh, xy):
        m.subject_to(w / 2 - x <= 0)
        m.subject_to(w / 2 + x - W <= 0) if fixed else m.subject_to(w / 2 + x <= W)
        m.subject_to(h / 2 - y <= 0)
        m.subject_to(h / 2 + y - H <= 0) if fixed else m.subject_to(h / 2 + y <= H)
        m.subject_to(area / w - h <= 0)
        m.subject_to(area / h - w <= 0)
    (w, h), (v, k) = wh
    (x, y), (z, t) = xy
    m.subject_to(w / 2 + v / 2 - x + z - Mx * b[0] - Mx * b[1] <= 0)
    m.subject_to(w / 2 + v / 2 + x - z - Mx * b[0] + Mx * b[1] <= Mx)
    m.subject_to(h / 2 + k / 2 - y + t + My * b[0] - My * b[1] <= My)
    m.subject_to(h / 2 + k / 2 + y - t + My * b[0] + My * b[1] <= 2 * My)
    for p, q, dist in ((x, z, d[0]), (y, t, d[1])):
        m.subject_to(p - q - dist <= 0)
        m.subject_to(q - p - dist <= 0)
    m.minimize(10 * d[0] + d[1])
    return m, b, wh, xy, d


def outer(m):
    source = adapter.capture(m, budget())
    return proof.envelope(source, adapter.tolerances()[2], budget())


def values(m, b, wh, xy, d, eps):
    # A strictly positive-slack or exact two-room layout; deliberately violate
    # both area rows, separation and epigraphs by accepted sub-micro residuals.
    width = 1 - 3 * eps
    height = 1 / width - 0.9 * eps
    second = 1 - 0.9 * eps
    point = {b[0].name: 1 + 0.99e-5, b[1].name: 1 + 0.99e-5}
    for (w, h), (x, y), (ww, hh, xx, yy) in zip(
        wh, xy, ((width, height, 0.5, height / 2), (1, second, 0.5, height + second / 2))
    ):
        point.update({w.name: ww, h.name: hh, x.name: xx, y.name: yy})
    point[d[0].name] = -0.4e-6
    point[d[1].name] = abs(point[xy[0][1].name] - point[xy[1][1].name]) - 0.4e-6
    return np.array(
        [point[v.name] if v.name in point else float(v.lb) + 1e-6 for v in m._variables]
    )


@pytest.mark.parametrize("outline,area", [((1, 2), 1), ((1, 2.01), 1), ((2, 2), 1), ((1, 2), 0.99)])
@pytest.mark.parametrize("eps", [0, 2e-7, 7e-7])
def test_independent_accepted_point_envelope(outline, area, eps):
    m, b, wh, xy, d = rooms(outline, area)
    point = values(m, b, wh, xy, d, eps)
    # Native publication snaps integer columns; check the original unsnapped
    # point too. Neither this projection nor its validity uses the decoder's
    # allowance formulas or an LP result.
    verdict = verify_point(m, point, with_objective=True)
    assert verdict.ok, verdict.reason
    env = outer(m)
    z = [Q(float(point[i])) for i in env.original_columns]
    z += [abs(z[i] - z[j]) for pair, col in env.distance_columns for i, j in [tuple(pair)]]
    assert all(lo <= x <= u for x, (lo, u) in zip(z, env.bounds))

    def evaluate(r):
        return sum(a * z[j] for j, a in r.terms)

    assert all(evaluate(r) <= r.rhs for r in env.rows)
    assert all(any(evaluate(r) <= r.rhs for r in group) for group in env.groups)
    # Independent geometric objective is 10*horizontal + vertical separation.
    geometric = 10 * abs(point[6] - point[8]) + abs(point[7] - point[9])
    original = 10 * point[10] + point[11]
    assert Q(float(original)) >= Q(float(geometric)) - env.distance_loss - Q(1, 10**12)


def test_independent_allowance_and_rounding_oracle():
    m, *_ = rooms()
    env = outer(m)
    # Compute necessary width lower bound independently from the source and
    # profile, including the opposite reciprocal. Tests a builder error that
    # would incorrectly narrow an accepted width or omit its evaluation error.
    rho = Q(1, 8192)
    loose_low = Q(0.1) - rho * (1 + Q(0.1)) / (1 - rho)
    loose_high = Q(2) + rho * (1 + Q(2)) / (1 - rho)
    tau = rho * (1 + 1 / loose_low + loose_high)
    implied = 1 / (loose_high + tau)
    assert env.bounds[env.dimensions[0][0]][0] <= implied
    r = proof.Row(((0, Q(1, 3)), (1, Q(-7, 11))), Q(-1, 13))
    box = [(Q(-2), Q(3)), (Q(-5), Q(2))]
    rounded = proof.rounded_row(r, box)
    for x in (Q(-2), Q(3)):
        for y in (Q(-5), Q(2)):
            error = sum((b - a) * v for (_, a), (_, b), v in zip(r.terms, rounded.terms, (x, y)))
            assert rounded.rhs >= r.rhs + error


def test_tiling_margin_is_required():
    source = adapter.capture(rooms()[0], budget())
    assert proof.envelope(source, Q(1, 100000), budget()).margin > 0
    source = adapter.capture(rooms(area=0.000001, lower=0.001)[0], budget())
    with pytest.raises(proof.Refuse, match="tiling margin"):
        proof.envelope(source, adapter.tolerances()[2], budget())


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unknown", "offset", "shared"])
def test_source_mutations_refuse(mutation):
    m, b, wh, xy, d = rooms()
    if mutation == "missing":
        m._constraints.pop(12)
    elif mutation == "duplicate":
        m.subject_to(xy[0][0] + xy[0][0] <= 4)
    elif mutation == "unknown":
        m.subject_to(b[0] + xy[0][0] <= 5)
    elif mutation == "offset":
        m.minimize(10 * d[0] + d[1] + 1)
    else:
        m.subject_to(d[0] + b[0] <= 2)
    a = adapter.analyze(m, 0.1)
    assert a.floor is None
    assert a.reason


def test_checker_against_rational_box_formula():
    env = proof.Envelope(
        [(Q(-2), Q(3)), (Q(0), Q(4))],
        [Q(1, 3), Q(2)],
        [proof.Row(((0, Q(1)), (1, Q(-2))), Q(1))],
        [],
        [],
        [],
        Q(0),
        Q(1),
        [],
        [],
    )
    check = proof.Checker(env, budget())
    for dual in (-1.1, 0, 0.5):
        lam = Q(max(0, round(-dual * (1 << proof.DUAL_BITS))), 1 << proof.DUAL_BITS)
        cost = [Q(v, 1 << check.bits) for v in check.cost]
        for contradiction in (False, True):
            c = [Q(0), Q(0)] if contradiction else cost
            exact = (
                -lam + min((c[0] + lam) * -2, (c[0] + lam) * 3) + min(Q(0), (c[1] - 2 * lam) * 4)
            )
            assert Q(check.check([dual], (0,), contradiction), check.denominator) == exact
    with pytest.raises(proof.Refuse, match="dimensions"):
        check.check([], (0,))
    # A positive certificate of infeasibility: x <= -3 on [-2,3].
    env.rows = [proof.Row(((0, Q(1)),), Q(-3))]
    check = proof.Checker(env, budget())
    assert check.check([-1], (0,), True) > 0


def test_interrupted_frontier_keeps_valid_bound():
    env = outer(rooms()[0])
    b = budget(15000)
    floor, calls, frontier = proof.search(env, b)
    # All exact layouts have feasible value 1; no interrupted certificate may
    # replace a pending low-bound node by its explored children's bounds.
    assert floor <= 1
    assert frontier > 0
    assert calls >= 0


def test_actual_tolerances_are_outward():
    from discopt.validation import feasibility as f

    absolute, relative, eta = adapter.tolerances()
    assert absolute > Q(f.ABS_TOL)
    assert relative > Q(f.BOUND_REL_TOL)
    assert eta > Q(f.INT_TOL)
    assert relative < proof.RHO


def test_existing_incumbent_guard(monkeypatch):
    m = rooms()[0]
    m._last_solve_result = SimpleNamespace(objective=0.5)
    monkeypatch.setattr(adapter, "search", lambda *args: (Q(1), 1, 4))
    a = adapter.analyze(m, 1)
    assert a.applicable and a.floor is None
    assert "incumbent below" in a.reason


def attach(m, floor):
    r = adapter.Analysis(
        applicable=True, floor=Q(floor), signature=adapter.fingerprint(m, budget())
    )
    token = entry._SCOPES.set((dict(model=m, analysis=r, reported=False, started=entry.CLOCK()),))
    return r, token


@pytest.mark.parametrize("incumbent", [0.5, 1 + 5e-10, math.nan])
def test_publication_incumbent_guard(monkeypatch, incumbent):
    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_DISSECTION_LAYOUTS", "1")
    m = rooms()[0]
    a, token = attach(m, 1)
    result = SimpleNamespace(status="time_limit", objective=incumbent, bound=0, root_bound=0)
    try:
        assert entry.finish(m, result).bound == 0
        assert a.reason
    finally:
        entry._SCOPES.reset(token)


@pytest.mark.parametrize("objective", [None, 3.0])
def test_publication_preserves_status_and_source(monkeypatch, objective):
    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_DISSECTION_LAYOUTS", "1")
    m = rooms()[0]
    a, token = attach(m, Q(1, 3))
    signature = adapter.fingerprint(m, budget())
    result = SolveResult(
        status="node_limit",
        objective=objective,
        bound=None,
        root_bound=None,
        gap=None,
        root_gap=None,
        solver_stats={},
        wall_time=0,
    )
    try:
        entry.finish(m, result)
        assert result.status == "node_limit"
        assert Q(result.bound) <= Q(1, 3)
        assert result.bound > 0
        assert result.bound_valid
        assert result.bound_source == "root_relaxation"
        assert adapter.fingerprint(m, budget()) == signature
    finally:
        entry._SCOPES.reset(token)


def test_changed_declared_model_refuses(monkeypatch):
    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_DISSECTION_LAYOUTS", "1")
    m = rooms()[0]
    a, token = attach(m, 1)
    m._variables[2].ub = 2
    result = SimpleNamespace(status="time_limit", objective=3, bound=0)
    try:
        assert entry.finish(m, result).bound == 0
        assert a.reason == "declared source changed"
    finally:
        entry._SCOPES.reset(token)


@pytest.mark.parametrize("admitted", [False, True])
def test_only_structural_refusal_refunds_preparation(monkeypatch, admitted):
    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_DISSECTION_LAYOUTS", "1")
    m = rooms()[0]
    times = iter([10.0, 10.1, 10.2, 10.3])

    def clock():
        return next(times)

    monkeypatch.setattr(entry, "CLOCK", clock)
    monkeypatch.setattr(entry.time, "perf_counter", clock)
    monkeypatch.setattr(
        adapter, "analyze", lambda *args: adapter.Analysis(applicable=admitted, reason="stopped")
    )
    options = {"max_nodes": 100}
    entry.begin(m)
    try:
        start = entry.prepare(m, 5.0, 60, threads=1, kwargs=options)
        assert start == pytest.approx(5.0 if admitted else 5.3)
        assert options == {"max_nodes": 100}
        assert entry._current(m)["analysis"].floor is None
    finally:
        entry.end(m)
    assert entry._SCOPES.get() == ()


@pytest.mark.parametrize("startup", ["0", "1"])
def test_import_snapshot_and_reenable(startup):
    code = """import os
from discopt import _dissection_layouts_entry as e
assert e.AVAILABLE == (os.environ['DISCOPT_DISSECTION_LAYOUTS']=='1')
os.environ['DISCOPT_DISSECTION_LAYOUTS']='0'
assert not e.enabled()
os.environ['DISCOPT_DISSECTION_LAYOUTS']='1'
assert e.enabled() == e.AVAILABLE
"""
    env = dict(os.environ, DISCOPT_DISSECTION_LAYOUTS=startup)
    subprocess.run(
        [sys.executable, "-c", code], env=env, check=True, timeout=30, capture_output=True
    )


@pytest.mark.parametrize("startup", ["0", "1"])
@pytest.mark.parametrize("route", ["inline", "worker"])
def test_pinned_baseline_frame_chain(tmp_path, startup, route):
    if sys.version_info[:2] != (3, 12):
        pytest.skip("pinned CPython 3.12 contract")
    root = Path(__file__).parent
    fixture = json.loads((root / "dissection_frame_layout.json").read_text())
    out = tmp_path / "frames.json"
    subprocess.run(
        [sys.executable, str(root / "_dissection_frame_probe.py"), route, str(out)],
        # Inherited experiment flags must not select a different path.
        env={
            **{k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")},
            **dict.fromkeys(
                json.loads((root / "solve_frame_layout.json").read_text())["off_switches"], "0"
            ),
            "DISCOPT_DISSECTION_LAYOUTS": startup,
            # Polar-pair refuses these models and must keep the pinned chain.
            "DISCOPT_POLAR_PAIR_CONES": "1",
            "DISCOPT_POLAR_SHARING": "1",
            "DISCOPT_POLAR_PAIR_PERSPECTIVE": "1",
        },
        check=True,
        timeout=60,
        capture_output=True,
    )
    actual = json.loads(out.read_text())
    for row in actual:
        if row["name"] == "<module>":
            row["file"] = "<driver>"
        elif row["file"].endswith("/threading.py"):
            row["file"] = "stdlib/threading.py"
    assert actual == fixture[route]


def test_interruption_retains_the_last_pending_node(monkeypatch):
    import highspy

    # A complete four-way cover whose last child contains x=0. The other
    # children certify x>=1/2, 3/4 and 1. Dropping the current node on an
    # interruption would therefore publish the false bound 1/2.
    env = proof.Envelope(
        [(Q(0), Q(1))] + [(Q(0), Q(0))] * 3,
        [Q(1), Q(0), Q(0), Q(0)],
        [],
        [
            tuple(
                proof.Row(((0, Q(-1)), (1, Q(0)), (2, Q(0)), (3, Q(0))), -v)
                for v in (Q(1, 2), Q(3, 4), Q(1), Q(0))
            )
        ],
        [],
        [],
        Q(0),
        Q(1),
        [],
        [],
    )
    b = budget()
    original = highspy.Highs

    class Interrupted(original):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def run(self):
            result = super().run()
            self.calls += 1
            if self.calls == 5:
                b.limit = b.work
            return result

    monkeypatch.setattr(highspy, "Highs", Interrupted)
    lower, calls, frontier = proof.search(env, b)
    assert calls == 5
    assert frontier == 1
    assert lower <= 0


def test_nested_scaling_refuses_underflow_amplification():
    m, b, wh, xy, d = rooms()
    # The native first multiplication can underflow before later scaling.
    m.minimize(((1e-300 * d[0]) * 1e300) * 1e300 + d[1])
    a = adapter.analyze(m, 0.1)
    assert a.floor is None and a.reason == "nested scaling program"


def test_exception_and_disabled_nested_scope_cleanup(monkeypatch):
    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_DISSECTION_LAYOUTS", "1")
    m = rooms()[0]
    entry.begin(m)
    try:
        assert entry._current(m) is not None
        monkeypatch.setenv("DISCOPT_DISSECTION_LAYOUTS", "0")
        entry.begin(m)
        assert entry._current(m) is None
        entry.end(m)
        assert entry._current(m) is not None
    finally:
        entry.end(m)
    assert entry._SCOPES.get() == ()


@pytest.mark.parametrize("fixed", [False, True])
def test_outline_and_big_m_are_separate_and_fixed_bounds_are_widened(fixed):
    m, b, wh, xy, d = rooms(outline=(1.1, 2.1), bigm=(1, 2), fixed=fixed)
    point = values(m, b, wh, xy, d, 2e-7)
    verdict = verify_point(m, point, with_objective=True)
    assert verdict.ok, verdict.reason
    env = outer(m)
    z = [Q(float(point[i])) for i in env.original_columns]
    z += [abs(z[i] - z[j]) for pair, col in env.distance_columns for i, j in [tuple(pair)]]
    assert all(sum(a * z[j] for j, a in row.terms) <= row.rhs for row in env.rows)
    assert all(
        any(sum(a * z[j] for j, a in row.terms) <= row.rhs for row in group) for group in env.groups
    )


def test_proposals_preserve_the_global_scheduler_convention(monkeypatch):
    import highspy

    original = highspy.Highs
    options = []

    class Observed(original):
        def setOptionValue(self, key, value):
            options.append((key, value))
            return super().setOptionValue(key, value)

    monkeypatch.setattr(highspy, "Highs", Observed)
    proof.search(outer(rooms()[0]), budget(15000))
    # The existing backend forbids changing the process-wide thread setting;
    # local serial proposals must leave later native LP/MILP calls untouched.
    assert ("parallel", "off") in options
    assert not any(key == "threads" for key, value in options)


@pytest.mark.parametrize(
    "options",
    [
        {"kwargs": {"mip_nlp_options": {"feasibility_tol": 1}}},
        {"kwargs": {"highs_options": {}}},
        {"tuning": object()},
        {"nlp_bb": False},
        {"llm": True},
    ],
)
def test_unsupported_publication_options_leave_budgets_untouched(monkeypatch, options):
    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_DISSECTION_LAYOUTS", "1")
    m = rooms()[0]
    monkeypatch.setattr(adapter, "analyze", lambda *args: pytest.fail("unsupported route admitted"))
    entry.begin(m)
    try:
        assert entry.prepare(m, 7.0, 60.0, **options) == 7.0
        assert entry._current(m)["analysis"] is None
    finally:
        entry.end(m)


@pytest.mark.parametrize("native_valid", [False, True])
@pytest.mark.parametrize("native_bound", [1, 2])
def test_native_bound_at_least_floor_keeps_entire_result(
    monkeypatch, capsys, native_valid, native_bound
):
    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_DISSECTION_LAYOUTS", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = rooms()[0]
    a, token = attach(m, 1)
    result = SolveResult(status="time_limit", objective=3, bound=None, gap_certified=False)
    result._set_bound(native_bound, valid=native_valid, source="bnb_tree" if native_valid else None)
    result.root_bound = 2
    result.gap = 0.0  # A native absolute-gap stamp must survive unchanged too.
    result.root_gap = 0.0
    result.wall_time = 0.125
    result.solver_stats = {"native": 42}
    before = deepcopy(vars(result))
    monkeypatch.setattr(
        adapter, "fingerprint", lambda *args: pytest.fail("unused publication audit")
    )
    try:
        assert entry.finish(m, result) is result
        assert vars(result) == before
        assert "applicable=1 acted=0" in capsys.readouterr().out
    finally:
        entry._SCOPES.reset(token)


@pytest.mark.parametrize("native_valid", [False, True])
def test_only_higher_floor_is_published(monkeypatch, capsys, native_valid):
    monkeypatch.setattr(entry, "AVAILABLE", True)
    monkeypatch.setenv("DISCOPT_DISSECTION_LAYOUTS", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = rooms()[0]
    a, token = attach(m, 1)
    result = SolveResult(status="time_limit", objective=3, bound=None, gap_certified=False)
    result._set_bound(0.5, valid=native_valid, source="bnb_tree" if native_valid else None)
    result.root_bound = 0.25
    try:
        entry.finish(m, result)
        assert result.bound == 1
        assert result.root_bound == 1
        assert result.bound_valid
        assert result.bound_source == "root_relaxation"
        assert not result.gap_certified
        assert result.solver_stats["dissection-layouts/floor"] == 1
        assert "applicable=1 acted=1" in capsys.readouterr().out
    finally:
        entry._SCOPES.reset(token)


@pytest.mark.parametrize("earlier", ["defaults", "off"])
def test_default_on_scope_survives_main_dispatch(earlier):
    root = Path(__file__).parent
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    if earlier == "off":
        env.update(
            dict.fromkeys(
                json.loads((root / "solve_frame_layout.json").read_text())["off_switches"], "0"
            )
        )
    env["PYTHONPATH"] = os.pathsep.join((str(root), env.get("PYTHONPATH", "")))
    code = """
from test_dissection_layouts import rooms
from discopt import _dissection_layouts_entry as entry
assert entry.AVAILABLE and entry.enabled()
seen = {"prepare": 0, "finish": 0}
prepare, finish = entry.prepare, entry.finish
def observed_prepare(model, *args, **kwargs):
    assert entry._current(model) is not None
    seen["prepare"] += 1
    return prepare(model, *args, **kwargs)
def observed_finish(model, result):
    assert entry._current(model) is not None
    seen["finish"] += 1
    return finish(model, result)
entry.prepare, entry.finish = observed_prepare, observed_finish
result = rooms()[0].solve(time_limit=30, threads=1, max_nodes=100)
assert result.status != "error", result
assert seen["prepare"] > 0 and seen["finish"] > 0, seen
assert entry._SCOPES.get() == ()
print(seen)
"""
    subprocess.run(
        [sys.executable, "-c", code], env=env, check=True, capture_output=True, timeout=60
    )
