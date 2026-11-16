"""Contracts for source-preserving private-copy compaction."""

import copy
import math
import time
from fractions import Fraction as Q
from types import SimpleNamespace

import numpy as np
import pytest
from discopt import Model
from discopt import _onoff_hull as h
from discopt.modeling.core import SolveResult


def model(*, integer=False, unbounded=False):
    m = Model("two hull alternatives")
    x = m.continuous("x", lb=-2, ub=2)
    w = m.continuous("w", lb=-2, ub=2)
    v0 = m.continuous("v0", lb=-2, ub=2)
    v1 = m.continuous("v1", lb=-2, ub=2)
    u0 = m.continuous("u0", lb=-2, ub=2)
    u1 = m.continuous("u1", lb=-2, ub=2)
    y0 = m.integer("y0", lb=0, ub=1) if integer else m.binary("y0")
    y1 = m.integer("y1", lb=0, ub=1) if integer else m.binary("y1")
    z = m.continuous("z", lb=0, ub=math.inf if unbounded else 4)
    m.subject_to(y0 + y1 == 1)
    m.subject_to(x - v0 - v1 == 0)
    m.subject_to(w - u0 - u1 == 0)
    for v, y in [(v0, y0), (v1, y1), (u0, y0), (u1, y1)]:
        m.subject_to(v <= 2 * y)
        m.subject_to(v >= -2 * y)
    m.subject_to(v0 + u0 >= 0.5 * y0)
    m.subject_to(v1 + u1 <= -0.5 * y1)
    m.subject_to((x + w) * (x + w) <= z)
    m.minimize(z)
    return m


def certificate(m):
    return h.capture(m, h.Budget(time.perf_counter() + 10))


def evaluate(p, values):
    return sum(c * math.prod(values[i] for i in key) for key, c in p.items())


@pytest.mark.parametrize("integer", [False, True])
def test_private_block_and_exact_binary_lift(integer):
    m = model(integer=integer)
    c = certificate(m)
    assert len(c.blocks) == 1
    assert len(c.blocks[0].copies) == 4
    compact = h.transform(m, certificate=c)
    assert len(compact._variables) == 5
    point = {
        "x": np.asarray(0.5),
        "w": np.asarray(0.0),
        "y0": np.asarray(1.0),
        "y1": np.asarray(0.0),
        "z": np.asarray(0.25),
    }
    point = h.lift(c, point)
    checked, obj = h.checked(m, point)
    assert obj == 0.25 and float(checked["v0"]) == 0.5 and float(checked["v1"]) == 0
    for x, y in [(Q(1, 2), 0), (Q(-1, 2), 1)]:
        rows, _, _, _ = h.compaction_rows(c, False)
        vals = {i: Q(0) for i in range(len(c.variables))}
        vals.update(
            {
                i: x if v.name == "x" else Q(int(v.name == f"y{y}"))
                for i, v in enumerate(c.variables)
            }
        )
        assert all(evaluate(p, vals) <= 0 for p, _ in rows)


def test_near_tolerance_accepted_point_survives_shadow_rows():
    m = model()
    c = certificate(m)
    x = 0.5 - 4e-7
    point = {
        "x": x,
        "w": 0.0,
        "v0": x,
        "v1": 0.0,
        "u0": 0.0,
        "u1": 0.0,
        "y0": 1.0,
        "y1": 0.0,
        "z": x * x,
    }
    _, obj = h.checked(m, point)
    assert obj < 0.25
    rows, _, _, _ = h.compaction_rows(c, True)
    values = {i: Q(point[v.name]) for i, v in enumerate(c.variables)}
    assert all(evaluate(p, values) <= 0 for p, _ in rows)
    plain, _, _, _ = h.compaction_rows(c, False)
    assert any(evaluate(p, values) > 0 for p, _ in plain)


def test_shadow_point_is_not_an_original_proposal():
    m = model()
    with pytest.raises(h.Refusal, match="original proposal"):
        h.checked(
            m,
            {
                "x": 0.0,
                "w": 0.0,
                "v0": 0.0,
                "v1": 0.0,
                "u0": 0.0,
                "u1": 0.0,
                "y0": 1.0,
                "y1": 0.0,
                "z": 0.0,
            },
        )


def test_nonlinear_perspective_block_keeps_a_native_accepted_boundary_point():
    m = model()
    v = {v.name: v for v in m._variables}
    # Replace the two linear term rows by genuine quadratic perspectives.
    m._constraints = m._constraints[:-3] + m._constraints[-1:]
    for suffix in ("0", "1"):
        t = 0.5 + 0.5 * v["y" + suffix]
        m.subject_to((v["v" + suffix] ** 2 + v["u" + suffix] ** 2) / t <= v["y" + suffix])
    c = certificate(m)
    assert len(c.blocks) == 1 and len(c.blocks[0].terms) == 2
    point = dict(x=1 + 2e-7, w=0, v0=1 + 2e-7, v1=0, u0=0, u1=0, y0=1, y1=0)
    point["z"] = point["x"] ** 2
    checked, _ = h.checked(m, point)
    assert checked is not None
    values = {i: Q(point[v.name]) for i, v in enumerate(c.variables)}
    plain, _, _, _ = h.compaction_rows(c, False)
    assert any(evaluate(p, values) > 0 for p, _ in plain)
    relaxed, _, _, _ = h.compaction_rows(c, True)
    assert all(evaluate(p, values) <= 0 for p, _ in relaxed)


def test_empty_intersection_and_objective_copies_refuse():
    with pytest.raises(h.Refusal, match="empty term box"):
        h.intersect({0: (Q(0), Q(1))}, {0: (Q(2), Q(3))})
    m = model()
    m.minimize(next(v for v in m._variables if v.name == "v0"))
    with pytest.raises(h.Refusal, match="no private hull"):
        certificate(m)


def test_source_records_are_invalidated_and_input_is_unchanged():
    from discopt.transformations import create_using, model_fingerprint

    m = model()
    c = certificate(m)
    m._source_nl = "sentinel.nl"
    before = model_fingerprint(m)
    compact = create_using("core.onoff_hull", m, certificate=c)
    assert model_fingerprint(m) == before and m._source_nl == "sentinel.nl"
    assert getattr(compact, "_source_nl", None) is None
    assert all(v.name not in ("v0", "v1") for v in compact._variables)


def test_refusal_leaves_model_arguments_and_budget_unchanged(monkeypatch):
    from discopt.transformations import model_fingerprint

    m = Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x * x)
    opts = {"time_limit": 37.0, "threads": 1, "gap_tolerance": 0.003, "kwargs": {"max_nodes": 19}}
    saved = copy.deepcopy(opts)
    before = model_fingerprint(m)
    assert h.prepare(m, opts) is None
    assert opts == saved and model_fingerprint(m) == before
    assert not getattr(h._STATE, "active", False)


def test_loosened_shadow_does_not_supply_proposals_or_close_a_paid_gap(monkeypatch):
    import discopt.transformations as transformations

    m = model()
    calls = []
    good = {
        "x": np.asarray(0.5),
        "w": np.asarray(0.0),
        "y0": np.asarray(1.0),
        "y1": np.asarray(0.0),
        "z": np.asarray(0.25),
    }
    bad = {
        "x": np.asarray(0.0),
        "w": np.asarray(0.0),
        "y0": np.asarray(1.0),
        "y1": np.asarray(0.0),
        "z": np.asarray(0.0),
    }

    def create(name, source, **kw):
        assert source is m
        return SimpleNamespace(
            solve=lambda **opts: SolveResult(
                status="optimal",
                objective=0.0 if kw["relaxed"] else 0.25,
                bound=0.24 if kw["relaxed"] else 0.25,
                bound_valid=True,
                x=bad if kw["relaxed"] else good,
                node_count=1,
            )
        )

    def original(**kw):
        calls.append(kw)
        assert all(hasattr(v, "name") for v in kw["initial_solution"])
        return SolveResult(
            status="time_limit",
            objective=None,
            bound=0.1,
            bound_valid=True,
            x=None,
            node_count=1,
        )

    monkeypatch.setattr(transformations, "create_using", create)
    monkeypatch.setattr(m, "solve", original)
    out = h.prepare(
        m,
        {
            "time_limit": 60.0,
            "threads": 1,
            "gap_tolerance": 0.0,
            "abs_gap_tolerance": 0.0,
            "kwargs": {},
        },
    )
    assert out.status == "time_limit" and out.objective == 0.25
    assert calls and 0 <= calls[0]["time_limit"] <= 60
    assert float(out.x["x"]) == 0.5 and out.bound <= 0.24


def test_nonnegative_objective_caps_cover_native_bound_slack():
    m = model(unbounded=True)
    c = certificate(m)
    caps = h.objective_caps(c, 1.0)
    zi = next(i for i, v in enumerate(c.variables) if v.name == "z")
    assert caps[zi] >= 1 and math.isfinite(float(caps[zi]))
    assert h.up_grid(Q(1, 3)) >= Q(1, 3)


def test_interval_value_error_and_path_derivative_enclose_arithmetic():
    x = ("v", 0)
    e = ("/", ("*", x, x), ("+", ("n", Q(1, 1000)), ("*", ("n", Q(999, 1000)), ("v", 1))))
    box = {0: (Q(-2), Q(2)), 1: (Q(0), Q(1))}
    v, g, err, _ = h.interval_ad(e, box)
    for a in [-2.0, -0.5, 0.0, 0.5, 2.0]:
        for y in [0.0, 0.25, 1.0]:
            exact = Q(a) ** 2 / (Q(1, 1000) + Q(999, 1000) * Q(y))
            native = a * a / (0.001 + 0.999 * y)
            assert v[0] <= exact <= v[1]
            assert abs(Q(native) - exact) <= err
            assert abs(2 * Q(a) / (Q(1, 1000) + Q(999, 1000) * Q(y))) <= h.ivabs(g[0])


def test_refusal_does_not_spend_the_original_route_clock(monkeypatch):
    import sys

    from discopt.modeling import core

    class Captured(BaseException):
        pass

    clock = [100.0]
    seen = []
    m = Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x * x)

    def declined(source, entry):
        assert source is m and entry["time_limit"] == 37
        clock[0] += 17
        return None

    def observe(frame, event, arg):
        if event == "call" and frame.f_code.co_name == "use_counts":
            parent = frame.f_back
            if parent.f_code.co_qualname == "Model.solve":
                seen.append(
                    (
                        parent.f_locals["_t_solve0"],
                        parent.f_locals["time_limit"],
                        parent.f_locals["kwargs"],
                    )
                )
                raise Captured()

    monkeypatch.setattr(core, "_time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(core, "_onoff_hull_step", declined)
    sys.setprofile(observe)
    try:
        with pytest.raises(Captured):
            m.solve(time_limit=37, max_nodes=19)
    finally:
        sys.setprofile(None)
    assert seen == [(117.0, 37, {"max_nodes": 19})]


def test_array_columns_refuse_before_scalar_bound_conversion():
    m = Model()
    b = m.binary("b", shape=(3,))
    m.minimize(b.sum())
    with pytest.raises(h.Refusal, match="scalar columns"):
        certificate(m)


def test_column_conversion_checks_the_gate_deadline(monkeypatch):
    m = model()
    for i in range(100):
        m.continuous(f"unused{i}", lb=0, ub=1)
    clock = [0.0]
    converted = []

    def counted(value):
        converted.append(value)
        clock[0] += 1
        return Q(value)

    monkeypatch.setattr(h, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(h, "dyadic", counted)
    with pytest.raises(h.Refusal, match="recognition budget"):
        h.capture(m, h.Budget(5.0))
    assert len(converted) == 6


def test_column_preflight_checks_the_gate_deadline(monkeypatch):
    from discopt.modeling.core import VarType

    clock = [0.0]
    seen = []

    class Column:
        var_type = VarType.BINARY
        lb, ub = 0.0, 1.0

        @property
        def shape(self):
            seen.append(self)
            clock[0] += 1
            return ()

    m = model()
    m._variables = [Column() for _ in range(100)]
    monkeypatch.setattr(h, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    with pytest.raises(h.Refusal, match="recognition budget"):
        h.capture(m, h.Budget(5.0))
    assert len(seen) == 6


def test_constraint_preflight_stops_before_expression_work(monkeypatch):
    m = model()
    m._constraints = [m._constraints[0]] * 100
    monkeypatch.setattr(h, "_MAX_VISITS", 60)

    def unexpected(*args, **kwargs):
        pytest.fail("expression work began after preflight exhausted its budget")

    monkeypatch.setattr(h, "ast", unexpected)
    with pytest.raises(h.Refusal, match="recognition budget"):
        certificate(m)


def test_deterministic_request_refuses_before_capture(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("a deterministic request entered the wall-clock transformation")

    monkeypatch.setattr(h, "capture", unexpected)
    entry = {"deterministic": True, "time_limit": 37, "kwargs": {"max_nodes": 19}}
    before = copy.deepcopy(entry)
    assert h.prepare(model(), entry) is None
    assert entry == before


def test_shared_expression_walks_have_bounded_work():
    node = ("v", 0)
    for _ in range(100):
        node = ("+", node, node)
    budget = h.Budget(time.perf_counter() + 10)
    assert h.poly(node, budget=budget) == {(0,): Q(2**100)}
    assert budget.visits < 500
    assert h.support(node) == {0}
    affine_budget = h.Budget(time.perf_counter() + 10)
    assert h.affine_program(node, affine_budget)
    assert affine_budget.visits < 500
    m = model()
    x = m._variables[0]
    emit_budget = h.Budget(time.perf_counter() + 10)
    rebuilt = h.build_expression(node, {0: x}, emit_budget)
    assert emit_budget.visits < 500
    tree = h.ast(rebuilt, {id(x): 0}, h.Budget(time.perf_counter() + 10), {})
    assert h.poly(tree) == {(0,): Q(2**100)}


@pytest.mark.parametrize("walk", ["support", "affine", "emit"])
def test_shared_walk_uses_the_callers_remaining_work(walk):
    node = ("v", 0)
    for _ in range(100):
        node = ("+", node, node)
    budget = h.Budget(time.perf_counter() + 10, visits=h._MAX_VISITS - 5)
    with pytest.raises(h.Refusal, match="recognition budget"):
        if walk == "support":
            h.support(node, budget)
        elif walk == "affine":
            h.affine_program(node, budget)
        else:
            h.build_expression(node, {0: model()._variables[0]}, budget)


@pytest.mark.parametrize("factor", [3, -3])
def test_active_slice_keeps_enclosing_coefficient_and_sign(factor):
    m = model()
    v = {x.name: x for x in m._variables}
    m._constraints = m._constraints[:-3] + m._constraints[-1:]
    for suffix in ("0", "1"):
        t = 0.5 + 0.5 * v["y" + suffix]
        m.subject_to(factor * (v["v" + suffix] ** 2 + v["u" + suffix] ** 2) / t <= v["y" + suffix])
    if factor < 0:
        with pytest.raises(h.Refusal, match="no private hull"):
            certificate(m)
    else:
        c = certificate(m)
        assert all(
            any(a == factor for k, a in p.items() if len(k) == 2) for _, _, p in c.blocks[0].terms
        )


def test_missing_incidence_does_not_conflate_same_name_columns():
    m = model()
    other = Model()
    external = other.continuous("v0", lb=-2, ub=2)
    m._constraints[0].body = m._constraints[0].body + external
    with pytest.raises(h.Refusal, match="non-scalar variable"):
        certificate(m)
