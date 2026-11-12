"""Observable certificate, source-snapshot and fixed-row contracts."""

import time
from fractions import Fraction as Q

import discopt.modeling as dm
import numpy as np
from discopt._relax.pump_floors import Budget, Capture, Row, certificate, derive, export, prepare
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.validation.feasibility import declared_variables, verify_point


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


def test_size_one_vector_refuses_without_entering_scalar_arithmetic():
    m = dm.Model("vector column")
    x = m.continuous("x", shape=(1,), lb=np.array([0.0]), ub=np.array([1.0]))
    m.minimize(x[0] ** 2)
    e = make_evaluator(m)
    prepare(m, (e, [v.name for v in m._variables]), declared_variables(m), time.perf_counter() + 30)
    assert m._pump_floor_rows == ()


def test_certificate_state_is_session_local(monkeypatch):
    import copy
    import pickle

    from discopt.modeling.core import _pump_floors_prepare
    from discopt.serialize import dumps, loads

    m = fixture_model()
    _, e, variables = capture(m)
    prepare(m, (e, [v.name for v in m._variables]), variables, time.perf_counter() + 30)
    assert m._pump_floor_rows
    m._pump_floor_verification = (e, variables, object())
    for other in (copy.deepcopy(m), pickle.loads(pickle.dumps(m)), loads(dumps(m))):
        assert not hasattr(other, "_pump_floor_rows")
        assert not hasattr(other, "_pump_floor_verification")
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
    # This valid but vacuous row has a finite binary64 side beyond the native
    # builder's supported range. Its refusal must leave a usable relaxation.
    m._pump_floor_rows = (export({0: Q(1)}, Q(-1e20), [(Q(0), Q(2))]),)
    m._pump_floor_columns = tuple(m._variables)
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
    # step calls add no solve-frame locals, with either switch value.
    import ast
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]

    def locals_in(source, name):
        tree = ast.parse(source)
        node = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
        )
        code = compile(ast.Module(body=[node], type_ignores=[]), "<frame audit>", "exec")
        fn = next(c for c in code.co_consts if hasattr(c, "co_varnames"))
        return fn.co_varnames, fn.co_cellvars

    for path, name in [
        ("python/discopt/modeling/core.py", "solve"),
        ("python/discopt/solver.py", "solve_model"),
        ("python/discopt/modeling/_recentre.py", "solve_recentred"),
    ]:
        base = subprocess.check_output(["git", "show", f"baseline:{path}"], cwd=root, text=True)
        assert locals_in(base, name) == locals_in((root / path).read_text(), name)


def test_incomplete_station_refuses_only_station_family():
    m = fixture_model()
    m._constraints.pop()
    byname = {v.name: v for v in m._variables}
    m.subject_to(byname["pipe"] == byname["flow0"])
    cap, _, _ = capture(m)
    rows, counts = derive(cap)
    assert counts == {"pumps": 2, "stations": 0} and len(rows) == 2


def test_recentred_rows_keep_original_snapshot_and_column_order():
    from discopt._relax.pump_floors import carry, prepare_recentred
    from discopt.modeling._recentre import recentre

    m = fixture_model()
    m.continuous("offset", lb=1e6, ub=1e6 + 1)
    rc = recentre(m)
    assert rc is not None
    prepare_recentred(m, rc, time.perf_counter() + 30)
    assert len(m._pump_floor_rows) == len(rc.model._pump_floor_rows) == 11
    assert m._pump_floor_verification[0] is not None
    # Rebuilding without reordering retains the fixed rows. A changed column
    # identity refuses the carry rather than guessing a remapping.
    target = dm.Model("append-only lift")
    target._variables = list(rc.model._variables)
    carry(rc.model, target)
    assert target._pump_floor_rows == rc.model._pump_floor_rows
    target._variables = target._variables[::-1]
    del target._pump_floor_rows
    carry(rc.model, target)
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
