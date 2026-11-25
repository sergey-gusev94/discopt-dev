"""Observable certificate, source-snapshot and fixed-row contracts."""

import re
import time
from fractions import Fraction as Q

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.pump_floors import Budget, Capture, Row, certificate, derive, export, prepare
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.validation.feasibility import declared_variables, verify_point


@pytest.fixture(autouse=True)
def feature_markers(monkeypatch):
    # The marker tests read the lines that the benchmark harness asks for.
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")


def fixture_model():
    m = dm.Model("two affinity-law pumps")
    w = m.continuous("speed", lb=1, ub=1)
    X = m.continuous("pipe", lb=0, ub=2)
    loss = m.continuous("loss", lb=0, ub=10)
    D = m.continuous("network_head", lb=0, ub=12)
    base = m.continuous("base", lb=1, ub=1)
    T = m.continuous("outfall", lb=0, ub=2)
    m.subject_to(T >= base)
    m.subject_to(loss == 0.25 * X**2)
    m.subject_to(D == T + loss)
    qs = []
    ps = []
    for i in range(2):
        y = m.binary(f"on{i}")
        q = m.continuous(f"flow{i}", lb=0, ub=1)
        H = m.continuous(f"head{i}", lb=0, ub=3)
        P = m.continuous(f"power{i}", lb=0, ub=5)
        m.subject_to(q >= 0.25 * y)
        m.subject_to(q <= y)
        m.subject_to(H == w**2 + q**2)
        m.subject_to(H - D >= -10 * (1 - y))
        m.subject_to(P >= y * w**3 + q * w**2 + q**3)
        qs.append(q)
        ps.append(P)
    m.subject_to(X == qs[0] + qs[1])
    m.minimize(ps[0] + ps[1])
    return m


def capture(m):
    e = make_evaluator(m)
    variables = declared_variables(m)
    c = Capture(m, e, variables, Budget(time.perf_counter() + 30))
    return c, e, variables


def test_singleton_and_cancellation():
    budget = Budget(time.perf_counter() + 30)
    assert certificate([0, 1, 0, 0], [1, 0, 0], Q(1), Q(1), Q(1), Q(1), Q(1), Q(1), Q(1), budget)
    assert not certificate(
        [0, 1, 0, 0], [1, 0, 0], Q(1), Q(1), Q(1), Q(1), Q(1), Q(1), Q(2), budget
    )
    a = [Q(2**60 + 256), Q(-1), Q(-(2**60)), Q(0)]
    assert not certificate(a, [1, 0, 0], Q(1), Q(1), Q(1), Q(1), Q(1), Q(1), Q(256), budget)
    assert certificate(a, [1, 0, 0], Q(1), Q(1), Q(1), Q(1), Q(1), Q(1), Q(255), budget)


def test_size_one_vector_refuses_without_entering_scalar_arithmetic(capsys):
    m = dm.Model("vector column")
    x = m.continuous("x", shape=(1,), lb=np.array([0.0]), ub=np.array([1.0]))
    m.minimize(x[0] ** 2)
    e = make_evaluator(m)
    prepare(m, (e, [v.name for v in m._variables]), declared_variables(m), time.perf_counter() + 30)
    assert m._pump_floor_rows == ()
    features, refusals = markers(capsys.readouterr().err)
    assert [f[:3] for f in features] == [("pumpfloors", "0", "0")]
    assert refusals == [("pumpfloors", "structural screen")]


def test_certificate_state_is_session_local(monkeypatch):
    import copy
    import pickle

    from discopt.modeling.core import _pump_floors_prepare
    from discopt.serialize import dumps, loads

    m = fixture_model()
    _, e, variables = capture(m)
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    assert m._pump_floor_rows and m._pump_floor_premises
    for other in (copy.deepcopy(m), pickle.loads(pickle.dumps(m)), loads(dumps(m))):
        assert not hasattr(other, "_pump_floor_rows")
        assert not hasattr(other, "_pump_floor_premises")
    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "0")
    _pump_floors_prepare(m, None, None, time.perf_counter() + 30)
    assert not hasattr(m, "_pump_floor_rows")


def test_shared_speed_and_one_sided_head():
    m = fixture_model()
    cap, e, variables = capture(m)
    rows, counts = derive(cap)
    assert counts == {"pumps": 2, "stations": 1}
    assert len(rows) == 11
    # Feasible point lies on the station friction graph. Check the original
    # snapshot first and then every final binary64 row, not just exact formulas.
    values = {"speed": 1, "pipe": 1, "loss": 0.25, "network_head": 1.25, "base": 1, "outfall": 1}
    for i in range(2):
        values.update({f"on{i}": 1, f"flow{i}": 0.5, f"head{i}": 1.25, f"power{i}": 1.625})
    x = np.array([values[v.name] for v in m._variables])
    assert verify_point(m, x, evaluator=e, variables=variables).ok
    assert all(sum(a * x[j] for j, a in row) >= side for row, side in rows)


def test_source_snapshot_survives_mutable_bound_rewrite():
    m = fixture_model()
    cap, e, variables = capture(m)
    old = derive(cap)[0]
    # FBBT is allowed to mutate the live model. Its tightened bounds must not
    # become premises in rows whose contract is the original verification box.
    m._variables[0].lb = 0.99
    cap2 = Capture(m, e, variables, Budget(time.perf_counter() + 30))
    assert derive(cap2)[0] == old


def test_export_covers_signed_coefficient_rounding():
    box = [(Q(-1), Q(2)), (Q(-3), Q(4))]
    row, side = export({0: Q(1, 3), 1: Q(-7, 9)}, Q(-2), box)
    # Exact worst coefficient perturbation over the full signed accepted box.
    scale = Q(1)  # max coefficient below one -> frexp exponent zero.
    exact = {0: Q(1, 3), 1: Q(-7, 9)}
    loss = sum(abs(Q(a) - exact[j] / scale) * max(abs(box[j][0]), abs(box[j][1])) for j, a in row)
    assert Q(side) <= Q(-2) / scale - loss


def test_evaluation_graph_preserves_amplified_cancellation():
    m = fixture_model()
    cap, _, _ = capture(m)
    # ((A+x)-A)*B: collecting its polynomial before bounding float error
    # would miss cancellation amplified by B.
    A = Q(2**60)
    B = Q(2**40)
    nodes = (
        ("var", 0),
        ("const", A),
        ("sum", ((0, Q(1)), (1, Q(1))), Q(0)),
        ("sum", ((2, Q(1)), (1, Q(-1))), Q(0)),
        ("const", B),
        ("prod", (3, 4), Q(1)),
    )
    row = Row({(0,): B}, Q(0), True, nodes)
    band, _ = cap.band(row)
    exact = Q(float((float(A) + 1) - float(A))) * B
    assert band >= abs(B - exact)


def test_native_fixed_rows_are_identical_for_probe_and_real_boxes(monkeypatch):
    from discopt._relax.uniform_relax import build_uniform_relaxation

    m = fixture_model()
    cap, e, variables = capture(m)
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "1")
    n = len(m._variables)
    a = build_uniform_relaxation(m, box=(np.ones(n), np.full(n, 7.0)))
    b = build_uniform_relaxation(m)
    k = len(m._pump_floor_rows)
    assert k == 11
    assert np.array_equal(a.model._A_ub[-k:, :n].toarray(), b.model._A_ub[-k:, :n].toarray())
    assert np.array_equal(a.model._b_ub[-k:], b.model._b_ub[-k:])
    assert len(a.nonenvelope_rows) >= k


def test_native_builder_declined_side_leaves_the_ordinary_relaxation(monkeypatch):
    from discopt._relax.uniform_relax import build_uniform_relaxation

    m = fixture_model()
    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "1")
    ordinary = build_uniform_relaxation(m)
    _, e, variables = capture(m)
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    # This valid but vacuous row has a finite binary64 side beyond the native
    # builder's supported range. Its refusal must leave a usable relaxation.
    m._pump_floor_rows = (export({0: Q(1)}, Q(-1e20), [(Q(0), Q(2))]),)
    refused = build_uniform_relaxation(m)
    assert np.array_equal(ordinary.model._A_ub.toarray(), refused.model._A_ub.toarray())
    assert np.array_equal(ordinary.model._b_ub, refused.model._b_ub)
    assert ordinary.nonenvelope_rows == refused.nonenvelope_rows


def test_native_accepted_link_tolerance_is_preserved():
    import math

    m = dm.Model("accepted head link residual")
    w = m.continuous("w", lb=0.5, ub=1)
    q = m.continuous("q", lb=0, ub=1)
    H = m.continuous("H", lb=0, ub=3)
    D = m.continuous("D", lb=2, ub=2)
    P = m.continuous("P", lb=0, ub=5)
    y = m.binary("y")
    m.subject_to(q >= 0.25 * y)
    m.subject_to(q <= y)
    m.subject_to(H == w**2 + q**2)
    m.subject_to(P >= q * w**2 + q**3)
    m.subject_to(H - D >= -2000 * (1 - y))
    m.minimize(P)
    cap, e, variables = capture(m)
    rows, counts = derive(cap)
    assert counts["pumps"] == 1
    x = np.array([math.sqrt(0.99992), 1.0, 1.99992, 2.0, 1.99992, 1.0])
    assert verify_point(m, x, evaluator=e, variables=variables).ok
    assert len(rows) == 1
    row, side = rows[0]
    assert sum(a * x[j] for j, a in row) < 0  # Unweakened row rejects the accepted point.
    assert sum(a * x[j] for j, a in row) >= side


def test_ungated_positive_speed_block():
    m = dm.Model("unconditional affinity law")
    w = m.continuous("w", lb=0.9, ub=1)
    q = m.continuous("q", lb=0.5, ub=1)
    H = m.continuous("H", lb=0, ub=3)
    D = m.continuous("D", lb=1, ub=1)
    P = m.continuous("P", lb=0, ub=5)
    m.subject_to(H <= w**2 + q**2)
    m.subject_to(H >= D)
    m.subject_to(P >= q * w**2 + q**3)
    m.minimize(P)
    cap, _, _ = capture(m)
    rows, counts = derive(cap)
    assert counts["pumps"] == 1 and len(rows) == 1


def test_model_solve_entry_frames_unchanged():
    # These locals are the cause of the CPython frame-chunk regression. Global
    # step calls add no solve-frame locals, with either switch value. Compare
    # with the integration target, which includes earlier enabled features.
    import ast
    import hashlib
    import json
    import sys
    from pathlib import Path

    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        pytest.skip("the pinned frame contract is for CPython 3.12")
    root = Path(__file__).resolve().parents[2]
    fixture = json.loads((Path(__file__).parent / "solve_frame_layout.json").read_text())

    def locals_in(source, name):
        tree = ast.parse(source)
        node = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
        )
        code = compile(ast.Module(body=[node], type_ignores=[]), "<frame audit>", "exec")
        fn = next(c for c in code.co_consts if hasattr(c, "co_varnames"))
        layout = (fn.co_varnames, fn.co_cellvars, fn.co_stacksize)
        return hashlib.sha256(json.dumps(layout).encode()).hexdigest()

    for path, name in [
        ("python/discopt/modeling/core.py", "solve"),
        ("python/discopt/solver.py", "solve_model"),
        ("python/discopt/modeling/_recentre.py", "solve_recentred"),
    ]:
        assert locals_in((root / path).read_text(), name) == fixture["locals_fingerprints"][path]


def test_incomplete_station_refuses_only_station_family():
    m = fixture_model()
    m._constraints.pop()
    byname = {v.name: v for v in m._variables}
    m.subject_to(byname["pipe"] == byname["flow0"])
    cap, _, _ = capture(m)
    rows, counts = derive(cap)
    assert counts == {"pumps": 2, "stations": 0} and len(rows) == 2


def test_carry_keeps_rows_only_with_column_identities():
    from discopt._relax.pump_floors import carry

    m = fixture_model()
    _, e, variables = capture(m)
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    assert len(m._pump_floor_rows) == 11
    # Rebuilding without reordering retains the fixed rows. A changed column
    # identity refuses the carry rather than guessing a remapping.
    target = dm.Model("append-only lift")
    target._variables = list(m._variables)
    carry(m, target)
    assert target._pump_floor_rows == m._pump_floor_rows
    assert target._pump_floor_premises is m._pump_floor_premises
    target._variables = target._variables[::-1]
    del target._pump_floor_rows
    carry(m, target)
    assert not hasattr(target, "_pump_floor_rows")


def test_nary_sum_objective_has_identical_certificate():
    from discopt.modeling.core import SumOverExpression

    m = fixture_model()
    cap, _, _ = capture(m)
    old = derive(cap)[0]
    byname = {v.name: v for v in m._variables}
    m.minimize(SumOverExpression([byname["power0"], byname["power1"]]))
    cap, _, _ = capture(m)
    assert derive(cap)[0] == old


def test_original_rhs_scale_is_not_lost_when_collecting_constants():
    from discopt.modeling.core import Constraint

    m = dm.Model("native side with a body constant")
    v = m.continuous("v", lb=0, ub=3)
    m._constraints.append(Constraint(body=v + 1000, sense=">=", rhs=1002))
    m.minimize(v)
    cap, e, variables = capture(m)
    point = np.array([1.99993])
    assert verify_point(m, point, evaluator=e, variables=variables).ok
    row = cap.rows[0]
    assert row.side == Q(-2) and row.native_side == Q(1002)
    assert cap.residual(row) >= Q(2) - Q(float(point[0]))


def test_failed_floating_proposal_refuses(monkeypatch):
    import pytest
    from discopt._relax.pump_floors import Refusal, propose

    def fail(_):
        raise np.linalg.LinAlgError("proposal root finder failed")

    monkeypatch.setattr(np.polynomial.Polynomial, "roots", fail)
    with pytest.raises(Refusal, match="proposal"):
        propose(
            [Q(1), Q(1), Q(0), Q(1)],
            [Q(1), Q(0), Q(1)],
            Q(1),
            Q(1),
            Q(1, 4),
            Q(1),
            Q(1),
            Q(1),
            Budget(time.perf_counter() + 10),
        )


def tight_station_model(scale=1, base=0.5, resistance=0.5, qu=1, total_lower=1):
    m = dm.Model("tight station")
    q = [m.continuous(f"q{i}", lb=qu / 5, ub=qu) for i in range(2)]
    w = m.continuous("w", lb=1 if base < 1 else 30, ub=2 if base < 1 else 40)
    H = [m.continuous(f"H{i}", lb=0, ub=10 if base < 1 else 2000) for i in range(2)]
    D = m.continuous("D", lb=0, ub=100 if base < 1 else 2000)
    L = m.continuous("L", lb=0, ub=100 if base < 1 else 1000)
    V = m.continuous("V", lb=0, ub=100 if base < 1 else 0.001)
    T = m.continuous("T", lb=base, ub=base)
    X = m.continuous("X", lb=total_lower, ub=10 if base < 1 else 2 * qu)
    P = [
        m.continuous(
            f"P{i}", lb=0.4 * scale if scale > 1 else 0, ub=0.8 * scale if scale > 1 else 20
        )
        for i in range(2)
    ]
    for i in range(2):
        m.subject_to(H[i] <= w**2 - q[i] ** 2)
        m.subject_to(H[i] >= D)
        m.subject_to(P[i] >= scale * (q[i] * w**2 - q[i] ** 3))
    m.subject_to(D == L + T)
    m.subject_to(V == X**2)
    m.subject_to(L == resistance * V)
    m.subject_to(X == q[0] + q[1])
    m.minimize(P[0] + P[1])
    return m


def tight_values(m, q=0.5, base=0.5, resistance=0.5, loss=None, scale=1):
    import math

    if loss is None:
        loss = (2 * q) ** 2
    d = base + resistance * loss
    vals = dict(
        q0=q,
        q1=q,
        w=math.sqrt(d + q * q),
        H0=d,
        H1=d,
        D=d,
        L=resistance * loss,
        V=loss,
        T=base,
        X=2 * q,
        P0=scale * q * d,
        P1=scale * q * d,
    )
    return np.array([vals[v.name] for v in m._variables])


def assert_stored_rows(m, x, expected_stations=1):
    from discopt._relax.uniform_relax import build_uniform_relaxation

    e = make_evaluator(m)
    variables = declared_variables(m)
    assert verify_point(m, x, evaluator=e, variables=variables).ok
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    rows = m._pump_floor_rows
    assert m._pump_floor_counts["stations"] == expected_stations
    assert rows
    assert all(sum(Q(a) * Q(float(x[j])) for j, a in row) >= Q(side) for row, side in rows)
    import os
    from unittest.mock import patch

    with patch.dict(os.environ, DISCOPT_PUMP_FLOORS="1"):
        lp = build_uniform_relaxation(m)
    assert np.all(
        lp.model._A_ub[-len(rows) :, : len(x)] @ x <= lp.model._b_ub[-len(rows) :] + 1e-12
    )
    return rows


def test_tight_optimal_station_witness_checks_every_native_row(monkeypatch):
    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "1")
    m = tight_station_model()
    x = tight_values(m)
    assert sum(x[i] for i, v in enumerate(m._variables) if v.name.startswith("P")) == 1
    assert len(assert_stored_rows(m, x)) == 11


@pytest.mark.parametrize("duplicate", [False, True])
def test_shared_flow_and_redundant_power_rows_refuse_station(duplicate):
    # opus1 dup.cip: the true optimum is .75; both power columns use one q.
    m = dm.Model("duplicate flow")
    q = m.continuous("q", lb=0.5, ub=1)
    w = m.continuous("w", lb=1, ub=2)
    H = m.continuous("H", lb=0, ub=10)
    D = m.continuous("D", lb=0, ub=100)
    L = m.continuous("L", lb=0, ub=100)
    T = m.continuous("T", lb=0.5, ub=0.5)
    X = m.continuous("X", lb=0, ub=10)
    ps = [m.continuous(f"P{i}", lb=0, ub=10) for i in range(2)]
    m.subject_to(H <= w**2 - q**2)
    m.subject_to(H >= D)
    m.subject_to(D == L + T)
    m.subject_to(L == X**2)
    m.subject_to(X == q)
    for P in ps:
        m.subject_to(P >= q * w**2 - q**3)
    if duplicate:
        m.subject_to(2 * ps[0] >= 2 * q * w**2 - 2 * q**3)
    m.minimize(ps[0] + ps[1])
    x = np.array([0.5, 1, 0.75, 0.75, 0.25, 0.5, 0.5, 0.375, 0.375])
    rows = assert_stored_rows(m, x, expected_stations=0)
    assert len(rows) == (3 if duplicate else 2)


@pytest.mark.parametrize(
    "case", ["head_direction", "link_direction", "head_side", "power_side", "foreign_gate"]
)
def test_invalid_premises_refuse_all_pump_and_station_rows(case):
    m = fixture_model()
    v = {v.name: v for v in m._variables}
    from discopt.modeling.core import Constraint

    changed = []
    for c in m._constraints:
        # Rebuild the two pump blocks so only the selected premise is invalid.
        if any(c is m._constraints[i] for i in (5, 10)):
            continue
        if any(c is m._constraints[i] for i in (6, 11)):
            continue
        if any(c is m._constraints[i] for i in (7, 12)):
            continue
        changed.append(c)
    m._constraints = changed
    for i in range(2):
        q, w, H, D, P, y = [
            v[n] for n in (f"flow{i}", "speed", f"head{i}", "network_head", f"power{i}", f"on{i}")
        ]
        m.subject_to(
            Constraint(
                H - w**2 - q**2 - (1 if case == "head_side" else 0),
                ">=" if case == "head_direction" else "==",
                0,
            )
        )
        m.subject_to(
            Constraint(H - D + 10 * (1 - y), "<=" if case == "link_direction" else ">=", 0)
        )
        gate = v[f"on{1 - i}"] if case == "foreign_gate" else y
        m.subject_to(
            Constraint(
                P - gate * w**3 - q * w**2 - q**3 - (1 if case == "power_side" else 0), ">=", 0
            )
        )
    cap, _, _ = capture(m)
    rows, counts = derive(cap)
    assert rows == () and counts["pumps"] == counts["stations"] == 0


@pytest.mark.parametrize("inequality", [False, True])
def test_opus2_head_side_accepted_probe_refuses(inequality):
    m = dm.Model("opus2 head_side.py")
    w = m.continuous("speed", lb=1, ub=1)
    X = m.continuous("pipe", lb=0, ub=2)
    loss = m.continuous("loss", lb=0, ub=10)
    D = m.continuous("D", lb=0, ub=12)
    base = m.continuous("base", lb=1.8125, ub=1.8125)
    T = m.continuous("T", lb=0, ub=4)
    m.subject_to(T >= base)
    m.subject_to(loss == 0.25 * X**2)
    m.subject_to(D == T + loss)
    qs = []
    ps = []
    for i in range(2):
        y = m.binary(f"y{i}")
        q = m.continuous(f"q{i}", lb=0, ub=1)
        H = m.continuous(f"H{i}", lb=0, ub=3)
        P = m.continuous(f"P{i}", lb=0, ub=5)
        m.subject_to(q >= 0.25 * y)
        m.subject_to(q <= y)
        m.subject_to(H <= w**2 + q**2 + 1 if inequality else H == w**2 + q**2 + 1)
        m.subject_to(H - D >= -10 * (1 - y))
        m.subject_to(P >= 0.0078125 * y * w**3 + q**3)
        qs.append(q)
        ps.append(P)
    m.subject_to(X == qs[0] + qs[1])
    m.subject_to(qs[0] + qs[1] >= 0.25)
    m.minimize(ps[0] + ps[1])
    vals = dict(
        speed=1,
        pipe=0.25,
        loss=0.25 * 0.25**2,
        D=1.8125 + 0.25 * 0.25**2,
        base=1.8125,
        T=1.8125,
        y0=1,
        q0=0.25,
        H0=2.0625,
        P0=0.0234375,
        y1=0,
        q1=0,
        H1=2,
        P1=0,
    )
    cap, e, variables = capture(m)
    x = np.array([vals[v.name] for v in m._variables])
    assert verify_point(m, x, evaluator=e, variables=variables).ok
    assert derive(cap)[0] == ()


def test_station_family_refuses_when_the_tree_allowance_moves_the_loss():
    # See the tree-route test below; the pump rows keep the verifier witness.
    m = tight_station_model(base=1000, resistance=1e6, qu=0.005, total_lower=0)
    x = tight_values(m, q=0.005, base=1000, resistance=1e6, loss=0.0000991)
    rows = assert_stored_rows(m, x, expected_stations=0)
    assert len(rows) == 2
    assert (
        sum(x[i] for i, v in enumerate(m._variables) if v.name.startswith("P"))
        < 1000 * 0.01 + 1e6 * 0.01**3
    )


def tree_accepts(model, x):
    from discopt.solver import _check_constraint_feasibility, _point_within_variable_box

    e = make_evaluator(model)
    lower = [0.0 if c.sense == "==" else -1e20 for c in model._constraints]
    upper = [0.0 if c.sense != ">=" else 1e20 for c in model._constraints]
    for i, c in enumerate(model._constraints):
        assert c.rhs == 0
        if c.sense == ">=":
            lower[i] = 0.0
    return _point_within_variable_box(e, x) and _check_constraint_feasibility(e, x, lower, upper)


def tree_point(m):
    """A point the tree accepts and the verifier rejects: V == X**2 is off by 9e-5.

    That lowers the loss L = 1e6*V by 90 and the total power from 11 to 10.1.
    """
    import math

    q, X = 0.005, 0.01
    V = X * X - 9e-5
    D = 1e6 * V + 1000
    vals = dict(q0=q, q1=q, w=math.sqrt(D + q * q), H0=D, H1=D, D=D, L=1e6 * V, V=V)
    vals.update(T=1000, X=X, P0=q * D, P1=q * D)
    return np.array([vals[v.name] for v in m._variables])


def test_rows_contain_points_the_tree_row_check_accepts():
    m = tight_station_model(base=1000, resistance=1e6, qu=0.005, total_lower=0)
    x = tree_point(m)
    cap, e, variables = capture(m)
    assert not verify_point(m, x, evaluator=e, variables=variables).ok
    assert tree_accepts(m, x)
    rows, counts = derive(cap)
    assert counts["pumps"] == 2 and counts["stations"] == 0 and rows
    assert all(sum(Q(a) * Q(float(x[j])) for j, a in row) >= Q(side) for row, side in rows)


def prepare_twin(rc):
    e = make_evaluator(rc.model)
    variables = declared_variables(rc.model)
    names = [v.name for v in rc.model._variables]
    prepare(rc.model, (e, names), variables, time.perf_counter() + 30)
    return e, variables


def inner_point(rc, model, x):
    zmap = rc.to_inner({v.name: np.array(x[i]) for i, v in enumerate(model._variables)})
    return np.array([float(zmap[v.name]) for v in rc.model._variables])


def test_recentred_twin_rows_keep_the_points_its_checks_accept():
    """Recentring shifts the fixed outfall head; the twin's own rows are the premises."""
    from discopt.modeling._recentre import recentre

    m = tight_station_model(base=1000, resistance=1e6, qu=0.005, total_lower=0)
    rc = recentre(m)
    assert rc is not None and set(rc.shifts) == {"T"}
    inner, inner_variables = prepare_twin(rc)
    rows = rc.model._pump_floor_rows
    assert rc.model._pump_floor_counts == {"pumps": 2, "stations": 0} and rows
    verified = inner_point(
        rc, m, tight_values(m, q=0.005, base=1000, resistance=1e6, loss=0.0000991)
    )
    assert verify_point(rc.model, verified, evaluator=inner, variables=inner_variables).ok
    accepted = inner_point(rc, m, tree_point(m))
    assert tree_accepts(rc.model, accepted)
    for z in (verified, accepted):
        assert all(sum(Q(a) * Q(float(z[j])) for j, a in row) >= Q(side) for row, side in rows)


def test_recentred_priced_power_refuses_in_the_twin():
    # A shifted power column folds a constant into the power row, which the
    # recognizer does not admit; the twin is solved without rows.
    from discopt.modeling._recentre import recentre

    m = tight_station_model(scale=1e6)
    rc = recentre(m)
    assert rc is not None and {"P0", "P1"} <= set(rc.shifts)
    prepare_twin(rc)
    assert rc.model._pump_floor_rows == ()


def test_unset_switch_is_on(monkeypatch):
    from discopt.modeling.core import _pump_floors_prepare

    monkeypatch.delenv("DISCOPT_PUMP_FLOORS", raising=False)
    m = fixture_model()
    _, e, variables = capture(m)
    names = [v.name for v in m._variables]
    _pump_floors_prepare(m, (e, names), variables, time.perf_counter() + 30)
    assert getattr(m, "_pump_floor_rows", ())


def test_switch_zero_is_off(monkeypatch):
    from discopt.modeling.core import _pump_floors_prepare

    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "0")
    m = fixture_model()
    _, e, variables = capture(m)
    names = [v.name for v in m._variables]
    _pump_floors_prepare(m, (e, names), variables, time.perf_counter() + 30)
    assert not getattr(m, "_pump_floor_rows", ())


def factorable_station_model(cube_exponent=None):
    """The tight station with every monomial defined by its own column.

    The benchmark's water networks are stored this way, so the factorable
    pass leaves the model unchanged and the search checks its rows as stored.
    ``cube_exponent(m)`` replaces the literal exponent of the cubic definitions.
    """
    m = dm.Model("factorable station")
    q = [m.continuous(f"q{i}", lb=0.001, ub=0.005) for i in range(2)]
    w = m.continuous("w", lb=30, ub=40)
    w2 = m.continuous("w2", lb=900, ub=1600)
    H = [m.continuous(f"H{i}", lb=0, ub=2000) for i in range(2)]
    D = m.continuous("D", lb=0, ub=2000)
    L = m.continuous("L", lb=0, ub=1000)
    V = m.continuous("V", lb=0, ub=0.001)
    T = m.continuous("T", lb=1000, ub=1000)
    X = m.continuous("X", lb=0, ub=0.01)
    P = [m.continuous(f"P{i}", lb=0, ub=20) for i in range(2)]
    m.subject_to(w**2 - w2 == 0)
    cube = 3 if cube_exponent is None else cube_exponent(m)
    for i in range(2):
        qq = m.continuous(f"qq{i}", lb=0, ub=1)
        qw = m.continuous(f"qw{i}", lb=0, ub=10)
        q3 = m.continuous(f"q3{i}", lb=0, ub=1)
        m.subject_to(q[i] ** 2 - qq == 0)
        m.subject_to(q[i] * w2 - qw == 0)
        m.subject_to(q[i] ** cube - q3 == 0)
        m.subject_to(H[i] - w2 + qq <= 0)
        m.subject_to(H[i] - D >= 0)
        m.subject_to(P[i] - qw + q3 >= 0)
    m.subject_to(D - L - T == 0)
    m.subject_to(X**2 - V == 0)
    m.subject_to(L - 1e6 * V == 0)
    m.subject_to(X - q[0] - q[1] == 0)
    m.minimize(P[0] + P[1])
    return m


def test_recentred_solve_certifies_the_twin_it_searches(monkeypatch):
    """The rows are certified on, and emitted only into, the model the tree searches."""
    import discopt._relax.pump_floors as pf

    monkeypatch.setenv("DISCOPT_DETERMINISTIC", "1")
    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "0")
    off = factorable_station_model().solve(time_limit=60)
    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "1")
    m = factorable_station_model()
    prepared, emitted = [], []
    original_prepare, original_emit = pf.prepare, pf.emit

    def record_prepare(model, *args):
        original_prepare(model, *args)
        prepared.append((model, len(model._pump_floor_rows)))

    def record_emit(ctx, model):
        before = len(ctx.rows)
        original_emit(ctx, model)
        emitted.append((model, len(ctx.rows) - before))

    monkeypatch.setattr(pf, "prepare", record_prepare)
    monkeypatch.setattr(pf, "emit", record_emit)
    result = m.solve(time_limit=60)
    assert len(prepared) == 1 and prepared[0][1] > 0
    twin, count = prepared[0]
    assert twin is not m and getattr(twin, "_recentre_inner", False)
    assert any(model is twin and rows == count for model, rows in emitted)
    assert all(model is twin and rows == count for model, rows in emitted if rows)
    assert result.status == off.status == "optimal"
    assert result.objective == pytest.approx(off.objective, rel=1e-6, abs=1e-6)
    assert result.bound <= off.objective + 1e-6


def test_emit_refuses_a_replaced_premise_row(monkeypatch):
    from discopt.modeling.core import Constraint

    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "1")
    m = fixture_model()
    _, e, variables = capture(m)
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    assert len(emitted_rows(m)) == 11
    # A presolve rewrite builds a new constraint object; the search then
    # checks a row that the certificate did not read.
    old = m._constraints[1]
    m._constraints[1] = Constraint(old.body, old.sense, old.rhs, old.name)
    assert emitted_rows(m) == []
    m._constraints[1] = old
    m._constraints.append(Constraint(old.body, old.sense, old.rhs, "added"))
    assert len(emitted_rows(m)) == 11  # Added rows only remove accepted points.


def test_emit_refuses_a_loosened_bound(monkeypatch):
    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "1")
    m = fixture_model()
    _, e, variables = capture(m)
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    pipe = next(v for v in m._variables if v.name == "pipe")
    pipe.ub = 1.5
    assert len(emitted_rows(m)) == 11  # Tightening only removes accepted points.
    pipe.ub = 2.5
    assert emitted_rows(m) == []


def test_emit_refuses_after_a_tracked_rewrite(monkeypatch):
    """A lifted search checks lifted rows; their residuals are not paid."""
    from discopt.solvers import _publication

    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "1")
    m = fixture_model()
    _, e, variables = capture(m)
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    token = _publication.open_solve_route()
    try:
        assert len(emitted_rows(m)) == 11
        _publication.apply_lift(m, dm.Model("lifted"))
        assert emitted_rows(m) == []
    finally:
        _publication.close_solve_route(token)


def test_lifted_search_with_scaled_lift_keeps_no_rows(monkeypatch):
    """Rows carried into a factorable lift would exclude points its tree accepts."""
    from discopt._relax.factorable_reform import factorable_reformulate
    from discopt.modeling.core import carry_validation_guards
    from discopt.solvers import _publication

    monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "1")
    m = tight_station_model(scale=100)
    v = {x.name: x for x in m._variables}
    w = v["w"]
    w.lb, w.ub = 0.01, 0.02
    for i in range(2):
        q, H, P = v[f"q{i}"], v[f"H{i}"], v[f"P{i}"]
        m._constraints[3 * i] = H <= 10000 * w**2 - q**2
        m._constraints[3 * i + 2] = P >= 100 * (q * 10000 * w**2 - q**3)
    _, e, variables = capture(m)
    prepare(m, (e, [x.name for x in m._variables]), variables, time.perf_counter() + 30)
    assert m._pump_floor_rows
    token = _publication.open_solve_route()
    try:
        lifted = _publication.apply_lift(m, factorable_reformulate(m))
        if lifted is m:
            pytest.skip("the factorable pass left this model unchanged")
        carry_validation_guards(m, lifted)
        assert emitted_rows(lifted) == []
    finally:
        _publication.close_solve_route(token)


def emitted_rows(model):
    from types import SimpleNamespace

    from discopt._relax.pump_floors import emit

    ctx = SimpleNamespace(rows=[], nonenvelope_rows=[])
    ctx.add_row = lambda row, side: ctx.rows.append((row, side))
    emit(ctx, model)
    return ctx.rows


def literal_constants_exponent(m):
    from discopt.modeling.core import Constant

    return (Constant(2**56) + Constant(3)) - Constant(2**56)


def column_exponent(m):
    a = 2**56 * m.continuous("z", lb=0.5, ub=2)
    return (a + 3) - a


@pytest.mark.parametrize("cube_exponent", [literal_constants_exponent, column_exponent])
def test_computed_exponent_is_not_a_premise(cube_exponent):
    """Exactly the exponent is 3; the tape computes it in binary64 as 0.

    The cubic definitions then accept q3 = 1 at every flow, and the power
    rows P >= q*w2 - q3 accept a price of 1 below the affinity law.
    """
    import math

    m = factorable_station_model(cube_exponent)
    q = 0.005
    w2 = 1100 + q * q
    vals = dict(w=math.sqrt(w2), w2=w2, D=1100.0, L=100.0, V=1e-4, T=1000.0, X=0.01, z=1.0)
    for i in range(2):
        vals.update({f"q{i}": q, f"qq{i}": q * q, f"q3{i}": 1.0, f"H{i}": 1100.0})
        vals.update({f"qw{i}": q * w2, f"P{i}": q * w2 - 1})
    x = np.array([vals[v.name] for v in m._variables])
    _, e, variables = capture(m)
    assert verify_point(m, x, evaluator=e, variables=variables).ok
    assert tree_accepts(m, x)
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    for row, side in emitted_rows(m):
        assert sum(Q(a) * Q(float(x[j])) for j, a in row.items()) <= Q(side)


# The run harness's marker patterns (minlp-bench bench.py).
FEATURE_LINE = re.compile(
    r"^\[feature\] name=(\S+) applicable=([01]) acted=([01]) "
    r"seconds=((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)[ \t]*\r?$",
    re.M,
)
REFUSAL_LINE = re.compile(r"^\[(\S+)\] refused: (.*)$", re.M)


def markers(text):
    assert all(
        FEATURE_LINE.match(line) or REFUSAL_LINE.match(line) or line.startswith("[pumpfloors] ")
        for line in text.splitlines()
    )
    return FEATURE_LINE.findall(text), REFUSAL_LINE.findall(text)


def prepared_fixture(capsys):
    m = fixture_model()
    _, e, variables = capture(m)
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    assert len(m._pump_floor_rows) == 11
    return m, capsys.readouterr().err


def test_markers_need_the_marker_switch(monkeypatch, capsys):
    # Pump floors is on by default; an ordinary solve prints no marker lines.
    monkeypatch.delenv("DISCOPT_FEATURE_MARKERS")
    m, err = prepared_fixture(capsys)
    assert emitted_rows(m)
    assert err == "" and capsys.readouterr().err == ""


def test_certification_alone_does_not_report_action(capsys):
    _, err = prepared_fixture(capsys)
    features, refusals = markers(err)
    assert [f[:3] for f in features] == [("pumpfloors", "1", "0")]
    assert refusals == []


def test_first_build_with_rows_reports_action_once(capsys):
    m, _ = prepared_fixture(capsys)
    assert emitted_rows(m) and emitted_rows(m)
    features, refusals = markers(capsys.readouterr().err)
    assert features == [("pumpfloors", "1", "1", "0.000000000")]
    assert refusals == []


def test_withheld_rows_report_the_reason_once(capsys):
    from discopt.modeling.core import Constraint

    m, _ = prepared_fixture(capsys)
    old = m._constraints[1]
    m._constraints[1] = Constraint(old.body, old.sense, old.rhs, old.name)
    assert emitted_rows(m) == [] and emitted_rows(m) == []
    features, refusals = markers(capsys.readouterr().err)
    assert features == []
    assert refusals == [("pumpfloors", "withheld reason=row after_use=0")]


def test_rows_withheld_after_use_say_so(capsys):
    from discopt.solvers import _publication

    m, _ = prepared_fixture(capsys)
    token = _publication.open_solve_route()
    try:
        assert len(emitted_rows(m)) == 11
        _publication.apply_lift(m, dm.Model("lifted"))
        assert emitted_rows(m) == []
    finally:
        _publication.close_solve_route(token)
    features, refusals = markers(capsys.readouterr().err)
    assert [f[2] for f in features] == ["1"]
    assert refusals == [("pumpfloors", "withheld reason=lifted after_use=1")]


def test_emit_withholds_after_a_column_type_change(capsys):
    # Binary snapping bands assume the captured integrality; a column made
    # continuous accepts fractional points the certificate never priced.
    from discopt.modeling.core import VarType

    m, _ = prepared_fixture(capsys)
    on = next(v for v in m._variables if v.name == "on0")
    on.var_type = VarType.CONTINUOUS
    assert emitted_rows(m) == []
    assert markers(capsys.readouterr().err)[1] == [
        ("pumpfloors", "withheld reason=type after_use=0")
    ]


def test_libm_versions_are_explicit_and_runtime_checked(monkeypatch):
    import discopt._relax.pump_floors as pf

    for version in ["2.34", "2.39"]:
        monkeypatch.setattr(pf.platform, "libc_ver", lambda: ("glibc", version))
        assert derive(capture(fixture_model())[0])[1]["pumps"] == 2
    monkeypatch.setattr(pf.platform, "libc_ver", lambda: ("glibc", "2.40"))
    with pytest.raises(pf.Refusal, match="power evaluation"):
        capture(fixture_model())
    assert not pf.covered_libm(("musl", "2.34"), "x86_64")
    assert not pf.covered_libm(("glibc", "2.34"), "aarch64")


def test_nary_shared_edges_and_intermediates_are_budgeted():
    from discopt._relax.pump_floors import Exhausted
    from discopt.modeling.core import SumOverExpression

    m = dm.Model("long source sum")
    x = m.continuous("x", lb=0, ub=1)
    p = m.continuous("p", lb=0, ub=1)
    m.minimize(p)
    m.subject_to(SumOverExpression([x] * 10000) <= 1)
    e = make_evaluator(m)
    budget = Budget(time.perf_counter() + 30)
    cap = Capture(m, e, declared_variables(m), budget)
    assert budget.work >= 10000 and cap.visits >= 10000
    budget.deadline = time.perf_counter() - 1
    with pytest.raises(Exhausted, match="deadline"):
        cap.band(cap.rows[0])
    budget.deadline = time.perf_counter() + 30
    before = budget.work
    cap.band(cap.rows[0])  # No denominator growth across the 10000 children.
    assert budget.work - before >= 10000
    from discopt._relax.pump_floors import Row

    bad = Row({(0,): Q(1)}, Q(0), False, (("var", 0), ("sum", ((0, Q(1, 2**4097)),), Q(0))))
    with pytest.raises(Exhausted, match="bit size"):
        cap.band(bad)


def test_unequal_pump_prices_keep_tight_station_witness():
    m = tight_station_model()
    v = {v.name: v for v in m._variables}
    m._constraints[5] = v["P1"] >= 2 * (v["q1"] * v["w"] ** 2 - v["q1"] ** 3)
    x = tight_values(m)
    x[next(i for i, v in enumerate(m._variables) if v.name == "P1")] = 1
    assert len(assert_stored_rows(m, x)) == 11


def accepted_floor_rows(model, point, monkeypatch, *, native=True):
    """Check the source first, then prepared rows and their native LP storage."""
    from discopt._relax.uniform_relax import build_uniform_relaxation

    x = np.asarray(point, dtype=float)
    evaluator = make_evaluator(model)
    variables = declared_variables(model)
    assert verify_point(model, x, evaluator=evaluator, variables=variables).ok
    prepare(
        model, (evaluator, [v.name for v in model._variables]), variables, time.perf_counter() + 30
    )
    rows = model._pump_floor_rows
    for row, side in rows:
        assert sum(Q(a) * Q(float(x[j])) for j, a in row) >= Q(side)
    if native:
        monkeypatch.setenv("DISCOPT_PUMP_FLOORS", "1")
        lp = build_uniform_relaxation(model)
        if rows:
            assert np.all(
                lp.model._A_ub[-len(rows) :, : len(x)] @ x <= lp.model._b_ub[-len(rows) :] + 1e-12
            )
    return rows


@pytest.mark.parametrize("premise", ["head", "power", "link"])
def test_scaled_premise_acceptance_errors(premise, monkeypatch):
    import math

    model = dm.Model(f"accepted scaled {premise}")
    d, flow = 0.001, 0.1
    speed = math.sqrt(d + flow**2)
    q = model.continuous("q", lb=0.05, ub=0.2)
    w = model.continuous("w", lb=0.9 * speed, ub=1.1 * speed)
    h = model.continuous("H", lb=0, ub=0.002)
    head = model.continuous("D", lb=d, ub=d)
    p = model.continuous("P", lb=0, ub=0.0002)
    model.subject_to((0.001 if premise == "head" else 1) * (h - w**2 + q**2) <= 0)
    model.subject_to((0.001 if premise == "power" else 1) * (p - q * w**2 + q**3) >= 0)
    if premise == "link":
        y = model.binary("y")
        model.subject_to(q >= 0.05 * y)
        model.subject_to(q <= 0.2 * y)
        model.subject_to(h - head >= -100 * (1 - y))
    else:
        model.subject_to(h >= head)
    model.minimize(p)
    gap = 9e-6 if premise == "power" else 9e-5
    point = [
        flow,
        speed if premise == "power" else math.sqrt(d + flow**2 - gap),
        d - gap if premise == "link" else d,
        d,
        flow * (d - gap),
    ]
    if premise == "power":
        point[4] = flow * d - gap
    if premise == "link":
        point.append(1)
    assert not accepted_floor_rows(model, point, monkeypatch)


def test_accepted_head_bound_enters_the_certificate_domain(monkeypatch):
    import math

    model = dm.Model("accepted D below its declared singleton")
    q = model.continuous("q", lb=0.004, ub=0.006)
    w = model.continuous("w", lb=0.01, ub=0.01)
    h = model.continuous("H", lb=0, ub=0.0002)
    d = model.continuous("D", lb=0.000075, ub=0.000075)
    p = model.continuous("P", lb=0, ub=1)
    model.subject_to(1e6 * (h - w * w + q * q) <= 0)
    model.subject_to(1e6 * (h - d) >= 0)
    model.subject_to(p >= 1e6 * (q * w * w - 3 * q**3))
    model.minimize(p)
    head = 0.000075 - 9e-7
    flow = math.sqrt(0.0001 - head)
    accepted_floor_rows(
        model, [flow, 0.01, head, head, 1e6 * (flow * 0.0001 - 3 * flow**3)], monkeypatch
    )


def test_scaled_lift_jacobian_acceptance_band(monkeypatch):
    model = dm.Model("amplified cubic definition residual")
    q = model.continuous("q", lb=0.25, ub=1)
    w = model.continuous("w", lb=0.5, ub=2)
    z = model.continuous("z", lb=0, ub=1)
    h = model.continuous("H", lb=0, ub=5)
    d = model.continuous("D", lb=0.75, ub=0.75)
    p = model.continuous("P", lb=0, ub=5)
    model.subject_to(1e6 * (z - q**3) == 0)
    model.subject_to(1e6 * (h - w * w + q * q) <= 0)
    model.subject_to(1e6 * (h - d) >= 0)
    model.subject_to(1e6 * (p - q * w * w + q**3 - 1e4 * (z - q**3)) >= 0)
    model.minimize(p)
    assert not accepted_floor_rows(model, [0.5, 1, 0.125 - 1e-7, 0.75, 0.75, 0.374], monkeypatch)


def test_accepted_speed_outside_declared_singleton(monkeypatch):
    import math

    model = dm.Model("accepted speed needs widened box")
    q = model.continuous("q", lb=0.49, ub=0.51)
    w = model.continuous("w", lb=1, ub=1)
    h = model.continuous("H", lb=0, ub=1)
    d = model.continuous("D", lb=0.75, ub=0.75)
    p = model.continuous("P", lb=0, ub=0.1)
    model.subject_to(1e6 * (h - w * w + q * q) <= 0)
    model.subject_to(1e6 * (h - d) >= 0)
    model.subject_to(1e6 * (p - q * w * w + 3.9 * q**3) >= 0)
    model.minimize(p)
    speed = 1.00009
    flow = math.sqrt(speed * speed - 0.75)
    accepted_floor_rows(
        model, [flow, speed, 0.75, 0.75, flow * speed * speed - 3.9 * flow**3], monkeypatch
    )


def test_off_pump_can_have_negative_accepted_power(monkeypatch):
    model = dm.Model("off pump with accepted positive flow")
    q = model.continuous("q", lb=0, ub=1)
    w = model.continuous("w", lb=1, ub=1)
    h = model.continuous("H", lb=0, ub=2)
    d = model.continuous("D", lb=1, ub=1)
    p = model.continuous("P", lb=-0.01, ub=2)
    y = model.binary("y")
    model.subject_to(q >= 0.5 * y)
    model.subject_to(0.01 * (q - y) <= 0)
    model.subject_to(h <= w * w + q * q)
    model.subject_to(h - d >= -(1 - y))
    model.subject_to(p >= q**3 - 0.24 * q * w * w)
    model.minimize(p)
    flow = 9e-5
    assert not accepted_floor_rows(model, [flow, 1, 1, 1, flow**3 - 0.24 * flow, 0], monkeypatch)


def test_unbounded_cancellation_lift_refuses_a_finite_box(monkeypatch):
    import math

    model = dm.Model("unbounded checked lift with amplified cancellation")
    q = model.continuous("q", lb=0.00005, ub=0.0002)
    w = model.continuous("w", lb=0.01, ub=2)
    z = model.continuous("z", lb=-math.inf, ub=math.inf)
    h = model.continuous("H", lb=0, ub=5)
    d = model.continuous("D", lb=1, ub=1)
    p = model.continuous("P", lb=0, ub=0.001)
    model.subject_to(z + 1e16 * z - 1e16 * z - q**2 == 0)
    model.subject_to(h == w * w + z)
    model.subject_to(h >= d)
    model.subject_to(p >= q * w * w + q**3)
    model.minimize(p)
    assert not accepted_floor_rows(
        model, [0.0001, 0.01, 1, 1.0001, 1, 1.0001e-8], monkeypatch, native=False
    )
    assert capture(model)[0].box[2] is None


def test_scaled_station_alias_needs_its_residual_band(monkeypatch):
    import math

    model = dm.Model("accepted pipe flow differs from pump total")
    qs = [model.continuous(f"q{i}", lb=0.0001, ub=0.001) for i in range(2)]
    w = model.continuous("w", lb=0.5, ub=2)
    hs = [model.continuous(f"H{i}", lb=0, ub=5) for i in range(2)]
    d = model.continuous("D", lb=0, ub=5)
    loss = model.continuous("L", lb=0, ub=5)
    square = model.continuous("V", lb=0, ub=0.00001)
    base = model.continuous("T", lb=0.5, ub=0.5)
    total = model.continuous("X", lb=0, ub=0.002)
    ps = [model.continuous(f"P{i}", lb=0, ub=0.01) for i in range(2)]
    for q, h, p in zip(qs, hs, ps):
        model.subject_to(1e6 * (h - w * w + q * q) <= 0)
        model.subject_to(1e6 * (h - d) >= 0)
        model.subject_to(1e6 * (p - q * w * w + q**3) >= 0)
    model.subject_to(1e6 * (d - loss - base) == 0)
    model.subject_to(1e6 * (square - total**2) == 0)
    model.subject_to(1e6 * (loss - 1e6 * square) == 0)
    model.subject_to(0.01 * (total - qs[0] - qs[1]) == 0)
    model.minimize(ps[0] + ps[1])
    flow, pipe = 0.0005, 0.00091
    head = 0.5 + 1e6 * pipe * pipe
    rows = accepted_floor_rows(
        model,
        [
            flow,
            flow,
            math.sqrt(head + flow * flow),
            head,
            head,
            head,
            1e6 * pipe * pipe,
            pipe * pipe,
            0.5,
            pipe,
            flow * head,
            flow * head,
        ],
        monkeypatch,
    )
    assert len(rows) == 2  # Only independently valid pump rows.


def test_emit_refuses_reordered_columns_at_an_accepted_point(monkeypatch):
    from types import SimpleNamespace

    from discopt._relax.pump_floors import emit

    model = dm.Model("stale LP column order")
    q = model.continuous("q", lb=0.25, ub=1)
    w = model.continuous("w", lb=0.5, ub=2)
    h = model.continuous("H", lb=0, ub=5)
    d = model.continuous("D", lb=2, ub=2)
    p = model.continuous("P", lb=0, ub=5)
    model.subject_to(h <= w * w - q * q)
    model.subject_to(h >= d)
    model.subject_to(p >= q * w * w - q**3)
    model.minimize(p)
    point = np.array([0.5, 1.5, 2, 2, 1])
    assert accepted_floor_rows(model, point, monkeypatch)
    model._variables[0], model._variables[4] = model._variables[4], model._variables[0]
    point[[0, 4]] = point[[4, 0]]
    assert verify_point(
        model, point, evaluator=make_evaluator(model), variables=declared_variables(model)
    ).ok
    ctx = SimpleNamespace(rows=[], nonenvelope_rows=[])
    ctx.add_row = lambda row, side: ctx.rows.append((row, side))
    emit(ctx, model)
    assert not ctx.rows


def balanced_addition(terms):
    if len(terms) == 1:
        return terms[0]
    split = len(terms) // 2
    return balanced_addition(terms[:split]) + balanced_addition(terms[split:])


@pytest.mark.parametrize("quarters,head", [(1024, 10000), (4096, 1000000)])
def test_flattened_balanced_addition_covers_native_acceptance(quarters, head, monkeypatch):
    import math

    from discopt.modeling.core import Constant

    model = dm.Model("native flattened signed sum")
    q = model.continuous("q", lb=0.5, ub=1)
    w = model.continuous("w", lb=0.9 * math.sqrt(head), ub=1.1 * math.sqrt(head))
    h = model.continuous("H", lb=0, ub=2 * head)
    d = model.continuous("D", lb=head, ub=head)
    p = model.continuous("P", lb=0, ub=2 * head)
    large, negative_large, small, negative_small = map(Constant, [2.0**54, -(2.0**54), 0.25, -0.25])
    body = balanced_addition(
        [large]
        + [small] * quarters
        + [negative_large]
        + [negative_small] * quarters
        + [h, -(w**2), q**2]
    )
    model.subject_to(body <= 0)
    model.subject_to(h >= d)
    model.subject_to(p >= q * w**2 - q**3)
    model.minimize(p)
    point = np.array([1, math.sqrt(head - quarters / 4 + 1), head, head, head - quarters / 4])
    cap, _, _ = capture(model)
    exact_residual = Q(point[2]) - Q(point[1]) ** 2 + Q(point[0]) ** 2
    assert cap.residual(cap.rows[0]) >= exact_residual
    accepted_floor_rows(model, point, monkeypatch)


@pytest.mark.parametrize("nonlinear_objective", [False, True])
def test_screen_refuses_before_exact_capture(monkeypatch, nonlinear_objective):
    import discopt._relax.pump_floors as pf

    m = dm.Model("outside the pump operating domains")
    if nonlinear_objective:
        x = m.continuous("x", lb=1, ub=2)
        m.minimize(x * x)
    else:
        x = m.binary("x")
        p = m.continuous("P", lb=-100, ub=100)
        m.subject_to(p >= x * x)
        m.minimize(p)
    evaluator = make_evaluator(m)

    def forbidden(*args):
        pytest.fail("screen rejection entered exact capture")

    monkeypatch.setattr(pf, "Capture", forbidden)
    pf.prepare(
        m,
        (evaluator, [v.name for v in m._variables]),
        declared_variables(m),
        time.perf_counter() + 30,
    )
    assert not m._pump_floor_rows


def test_support_screen_skips_bands_and_bound_sweeps(monkeypatch):
    m = dm.Model("bilinear model with positive operating bounds")
    q = m.continuous("q", lb=0, ub=2)
    w = m.continuous("w", lb=1, ub=2)
    p = m.continuous("P", lb=0, ub=5)
    m.subject_to(p >= q * w)
    m.minimize(p)
    cap, _, _ = capture(m)

    def forbidden(*args):
        pytest.fail("noncubic model entered tolerance or domain arithmetic")

    monkeypatch.setattr(cap, "band", forbidden)
    monkeypatch.setattr(cap, "linear_bounds", forbidden)
    assert derive(cap)[0] == ()


def test_support_screen_keeps_a_cubic_visible_only_through_a_lift(monkeypatch):
    import math

    m = dm.Model("cubic power through a square lift")
    q = m.continuous("q", lb=0.5, ub=1)
    w = m.continuous("w", lb=1, ub=2)
    z = m.continuous("z", lb=0, ub=4)
    h = m.continuous("H", lb=0, ub=5)
    d = m.continuous("D", lb=1, ub=1)
    p = m.continuous("P", lb=0, ub=5)
    m.subject_to(z == w * w)
    m.subject_to(h <= w * w - q * q)
    m.subject_to(h >= d)
    m.subject_to(p >= q * z)
    m.minimize(p)
    # The raw rows have degree at most two; support substitution must keep it.
    point = [0.5, math.sqrt(1.25), 1.25, 1, 1, 0.625]
    assert len(accepted_floor_rows(m, point, monkeypatch)) == 1


@pytest.mark.parametrize("maximize", [False, True])
def test_screen_rejects_unpriced_or_maximized_power_before_constraint_parse(monkeypatch, maximize):
    import discopt._relax.pump_floors as pf

    m = dm.Model("unpriced or maximized power")
    q = m.continuous("q", lb=0.5, ub=1)
    w = m.continuous("w", lb=1, ub=2)
    m.subject_to(q * w * w <= 5)
    if maximize:
        m.maximize(q)
    else:
        m.minimize(-q)
    evaluator = make_evaluator(m)

    class NoConstraintParse:
        def __init__(self):
            self.calls = 0

        def constraint_row_map(self):
            self.calls += 1
            pytest.fail("screen rejection parsed constraints")

    no_parse = NoConstraintParse()
    # prepare requires the production evaluator's type; the proposal itself can
    # be checked with a sentinel evaluator after the necessary prefix screen.
    if maximize:
        assert not pf.screen(m, declared_variables(m))
    else:
        assert not pf.preflight(m, no_parse, declared_variables(m), time.perf_counter() + 30)
    assert no_parse.calls == 0
    pf.prepare(
        m,
        (evaluator, [v.name for v in m._variables]),
        declared_variables(m),
        time.perf_counter() + 30,
    )
    assert not m._pump_floor_rows


def test_rejected_feature_skips_column_scans_in_repeated_lp_builds():
    from discopt._relax.pump_floors import emit

    class RejectedModel:
        _pump_floor_rows = ()

        @property
        def _variables(self):
            pytest.fail("an empty feature row set scanned the LP columns")

        @property
        def _pump_floor_columns(self):
            pytest.fail("an empty feature row set read captured columns")

    emit(None, RejectedModel())
