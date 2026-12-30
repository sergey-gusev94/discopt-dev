"""Exact projected hull, accepted-point containment and refusal contracts."""

import os
import subprocess
import sys
from fractions import Fraction as Q
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.option_hull import Refusal, Work
from discopt._relax.option_zonotopes import _clone, capture, enter, prepare
from discopt.transformations import model_fingerprint


@pytest.fixture(autouse=True)
def _option_hooks(monkeypatch):
    """Exercise the installed feature even in a startup-off test process."""
    from discopt import _solve_features as features

    if features.AVAILABLE[features.OPTION]:
        return

    import discopt.solver as solver
    from discopt._relax import option_zonotopes as option

    # A late environment change alone cannot install the two guarded imports.
    monkeypatch.setattr(features, "AVAILABLE", {**features.AVAILABLE, features.OPTION: True})
    monkeypatch.setattr(solver, "_OPTION_ZONOTOPES_AVAILABLE", True)
    monkeypatch.setattr(solver, "_OptionBudget", option.PreparationBudget, raising=False)
    monkeypatch.setattr(solver, "_option_zonotopes_enter", option.enter_for_solve, raising=False)


def model(*, shared=False, scale=1.0, null=False):
    m = dm.Model("choices")
    x = m.continuous("x", lb=0, ub=10)
    z = m.continuous("z", lb=0, ub=20)
    y = [m.binary("a"), m.binary("b")]
    m.subject_to(scale * (y[0] + y[1]) <= scale if null else scale * (y[0] + y[1]) == scale)
    for yy, a in zip(y, [1.0, 2.0]):
        m.subject_to(z - a * x <= 40 * (1 - yy))
        m.subject_to(a * x - z <= 40 * (1 - yy))
    if shared:
        w = m.continuous("w", lb=0, ub=10)
        m.subject_to(x + w <= 10)
    m.maximize(z - x)
    return m, x, z, y


def test_exact_hull_and_native_accepted_point_containment():
    m, x, z, y = model()
    before = model_fingerprint(m)
    cuts, details = prepare(m)
    assert cuts and details and model_fingerprint(m) == before
    # Source accepts small integer/row residuals. Every added row must contain
    # them exactly (not relying on the new row's own solver tolerance).
    from discopt.warm_start import check_feasibility

    for yy, zz in [
        ([1.0, 0.0], 2.0 + 5e-5),
        ([0.0, 1.0], 4.0 + 5e-5),
        ([1.0 - 1e-6, 1e-6], 2.0 + 5e-5),
    ]:
        point = np.array([2.0, zz, *yy])
        assert check_feasibility(m, point)[0]
        assert all(sum(Q(v) * Q(float(point[i])) for i, v in a.items()) <= Q(b) for a, b in cuts)
    # The fractional output-without-input point passes the source big-M model
    # but is excluded by a certified coupling row.
    bad = [0.0, 10.0, 0.5, 0.5]
    assert any(sum(v * bad[i] for i, v in a.items()) > b + 1e-3 for a, b in cuts)


@pytest.mark.parametrize("null", [False, True])
@pytest.mark.parametrize("scale", [1.0, 0.01, 100.0])
def test_native_boundary_extrema_for_every_option_and_published_normal(null, scale):
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solver import _check_constraint_feasibility, _is_integer_feasible_solution
    from scipy.optimize import linprog

    m, *_ = model(scale=scale, null=null)
    cuts, details = prepare(m)
    assert cuts and details  # a refused attempt cannot pass containment vacuously
    rows, lb, ub, *_ = capture(m, Work())
    A = np.array([[float(r.a.get(i, 0)) for i in range(4)] for r in rows])
    # Independent LPs maximize each stored cut over a thin native acceptance
    # neighbourhood. The native check, rather than the LP, admits each point.
    b = np.array([float(r.b) + 0.9999e-4 for r in rows])
    ev = make_evaluator(m)
    cl, cu = [], []
    for start, end, con in ev.constraint_row_map():
        sense = getattr(con.sense, "value", con.sense)
        cl += [float(con.rhs) if sense in ("==", ">=") else -np.inf] * (end - start)
        cu += [float(con.rhs) if sense in ("==", "<=") else np.inf] * (end - start)
    seen = set()
    for option in range(2 + null):
        bounds = [
            (float(lower) - 0.999e-6, float(upper_bound) + 0.999e-6)
            for lower, upper_bound in zip(lb, ub)
        ]
        for k in range(2):
            center = float(option == k)
            bounds[2 + k] = (center - 0.9999e-5, center + 0.9999e-5)
        for a, _ in cuts:
            result = linprog(
                [-a.get(i, 0.0) for i in range(4)],
                A_ub=A,
                b_ub=b,
                bounds=bounds,
                method="highs",
                options={"primal_feasibility_tolerance": 1e-9},
            )
            assert result.success
            point = result.x
            assert _check_constraint_feasibility(ev, point, cl, cu)
            assert _is_integer_feasible_solution(point, [2, 3], [1, 1])
            assert all(
                sum(Q(v) * Q(float(point[i])) for i, v in c.items()) <= Q(side) for c, side in cuts
            )
            seen.add(option)
    assert seen == set(range(2 + null))


@pytest.mark.parametrize("null", [False, True])
@pytest.mark.parametrize("size", [1.0, 1e5])
def test_exact_envelope_vertices_and_literal_rounding(null, size):
    """Reconstruct the proof envelope, without a floating interior margin.

    Each stage has its own contract: supports contain rational vertices,
    stored coefficients represent those supports, and the final side contains
    the literal evaluation interval. Thus a later reserve cannot mask a lost
    earlier reserve. Large sides exercise the magnitude-dependent routes.
    """
    from dataclasses import replace
    from math import inf, nextafter

    from discopt._relax.option_hull import components, discopt_certificate, polytope, support_dual

    m = dm.Model("exact envelope")
    x = m.continuous("x", lb=0, ub=10 * size)
    z = m.continuous("z", lb=0, ub=20 * size)
    a, b = m.binary("a"), m.binary("b")
    m.subject_to(a + b <= 1 if null else a + b == 1)
    for y, slope in [(a, 1), (b, 2)]:
        m.subject_to(z - slope * x + 40 * size * y <= 40 * size)
        m.subject_to(slope * x - z + 40 * size * y <= 40 * size)
    m.subject_to(x - 4 * size * a <= 3 * size)
    rows, lb, ub, integer, _ = capture(m, Work())
    comp = next(components(rows, lb, ub, integer, Work()))
    w = Work(100_000_000)
    eps, unit = Q(1e-5), Q(1, 2**53)
    alpha, beta = [], []
    # Independent statement of the native route union. Keep the individual
    # terms: their use in a certificate, rather than their constants, is tested.
    for side, C, row in zip(comp.b, comp.C, comp.source):
        if row is None:
            alpha.append(max(Q(1e-4), Q(1, 10**6) + abs(side) * Q(1e-4)))
            beta.append(Q(1e-9) + Q(1, 2**51))
        else:
            ops = 4 * row.operations + 8
            gamma = ops * unit / (1 - ops * unit)
            alpha.append(
                max(Q(1e-4), max(Q(1), abs(side)) / 10**6)
                + eps * sum(map(abs, C))
                + (Q(1, 10**6) + gamma)
                * (
                    row.constant_magnitude
                    + (1 + eps) * sum(row.magnitude.get(i, 0) for i in comp.selectors)
                )
                + row.underflow + Q(ops, 2**1074)
            )
            beta.append(
                (Q(1, 10**6) + gamma) * sum(row.magnitude.get(i, 0) for i in comp.variables)
            )
    opts = [[v - C[k] for v, C in zip(comp.b, comp.C)] for k in range(len(comp.selectors))]
    if null:
        opts.append(comp.b)
    B, q = Q(0), Q(0)
    for bb, points in zip(opts, comp.fullpoints):
        for j in range(len(comp.variables)):
            for sign in [-1, 1]:
                n = [Q(sign if i == j else 0) for i in range(len(comp.variables))]
                dual = support_dual(comp.A, bb, points, n, w)
                B = max(B, sum(v * (bb[i] + alpha[i]) for i, v in dual))
                q = max(q, sum(v * beta[i] for i, v in dual))
    assert 0 < q < 1
    radius = B / (1 - q)
    delta = [a + b * radius for a, b in zip(alpha, beta)]
    vertices = [polytope(comp.A, [b + d for b, d in zip(bb, delta)], 2, w)[0] for bb in opts]

    def outward(value):
        rounded = float(value)
        return Q(nextafter(rounded, inf) if Q(rounded) < value else rounded)

    support_round = difference_round = side_round = False
    for normal in [(Q(1, 3), Q(1, 7)), (Q(-17, 13), Q(1, 11)), (Q(5, 19), Q(-7, 3))]:
        # Isolate serialization from admission depth, whose tests use real
        # comparison polytopes. Stored normals here are exactly representable.
        normal = tuple(Q(float(v)) for v in normal)
        testcomp = replace(comp, candidates=[normal], comparison=[tuple(10**9 * v for v in normal)])
        cuts, detail = discopt_certificate(testcomp, Work())
        assert len(cuts) == 1
        assert abs(Q(detail["radius"]) - radius) <= Q(np.spacing(float(radius)))
        coeff, side = cuts[0]
        # Recover only the positive dyadic scale from the stored flow normal.
        sc = Q(coeff[comp.variables[0]]) / normal[0]
        h = []
        for bb, points, corners in zip(opts, comp.fullpoints, vertices):
            dual = support_dual(comp.A, bb, points, normal, w)
            exact_support = sum(v * (bb[i] + delta[i]) for i, v in dual)
            h.append(outward(exact_support))
            support_round |= h[-1] != exact_support
            assert all(sum(n * v for n, v in zip(normal, point)) <= h[-1] for point in corners)
        ds = [outward(v) for v in h] if not null else [Q(float(v - h[-1])) for v in h[:-1]]
        difference_round |= null and any(d != v - h[-1] for d, v in zip(ds, h))
        base = (h[-1] if null else Q(0)) + eps * sum(map(abs, ds))
        if null:
            base += (1 + eps) * sum(abs(d - (v - h[-1])) for d, v in zip(ds, h))
        expected = {i: n for i, n in zip(comp.variables, normal) if n}
        expected.update({i: -v for i, v in zip(comp.selectors, ds) if v})
        assert {i: Q(v) for i, v in coeff.items()} == {i: v * sc for i, v in expected.items()}
        mag = (
            sum(abs(v) * (radius if i in comp.variables else 1 + eps) for i, v in expected.items())
            * sc
        )
        base *= sc
        ops = 4 * len(expected) + 8
        gamma = ops * unit / (1 - ops * unit)
        required = base + (gamma * (mag + abs(base)) + Q(ops, 2**1074)) / (1 - gamma)
        assert Q(side) >= required
        side_round |= Q(side) != required
        for k, corners in enumerate(vertices):
            ys = [
                Q(j == k) + (eps if coeff.get(i, 0) >= 0 else -eps)
                for j, i in enumerate(comp.selectors)
            ]
            for point in corners:
                activity = sum(Q(coeff.get(i, 0)) * v for i, v in zip(comp.variables, point))
                activity += sum(Q(coeff.get(i, 0)) * v for i, v in zip(comp.selectors, ys))
                assert activity <= Q(side)
    assert support_round and side_round
    if null:
        assert difference_round


def test_support_certificate_rejects_a_corrupted_inverse(monkeypatch):
    import discopt._relax.option_hull as hull

    A = [[Q(1), Q(0)], [Q(-1), Q(0)], [Q(0), Q(1)], [Q(0), Q(-1)]]
    points = [(Q(0), Q(0)), (Q(1), Q(0)), (Q(0), Q(1)), (Q(1), Q(1))]
    monkeypatch.setattr(hull, "inverse", lambda *args: [[Q(2), Q(0)], [Q(0), Q(2)]])
    with pytest.raises(Refusal, match="dual identity"):
        hull.support_dual(A, [Q(1), Q(0), Q(1), Q(0)], points, [Q(1), Q(1)], Work())


@pytest.mark.parametrize("null", [False, True])
def test_validator_boundary_uses_its_looser_bound_route(null):
    from discopt.validation.feasibility import verify_point

    m, *_ = model(scale=0.01, null=null)
    cuts, details = prepare(m)
    assert cuts and details
    eps = 0.9999e-5
    if null:
        points = [np.array([-0.999e-6, 20.0 + 0.9999 * 0.002001, eps, 0.0])]
    else:
        x = 10.0 + 0.9999 * 0.001001
        points = [np.array([x, x, 1 - eps, 0.0])]
    for point in points:
        assert verify_point(m, point).ok
        assert all(
            sum(Q(v) * Q(float(point[i])) for i, v in a.items()) <= Q(side) for a, side in cuts
        )


def test_integrality_payment_on_a_shared_box_facet():
    from discopt.validation.feasibility import verify_point

    m = dm.Model("box and triangle")
    x = m.continuous("x", lb=0, ub=10)
    z = m.continuous("z", lb=0, ub=10)
    a, b = m.binary("a"), m.binary("b")
    m.subject_to(0.01 * (a + b) == 0.01)
    m.subject_to(x + z + 40 * a <= 60)  # first option is the whole box
    m.subject_to(x + z + 40 * b <= 50)  # second option is a triangle
    m.maximize(x + z)
    cuts, details = prepare(m)
    assert cuts and details
    point = np.array([10.0 + 0.9999 * 0.001001, 0.0, 1.0 - 0.9999e-5, 0.0])
    assert verify_point(m, point).ok
    assert all(
        sum(Q(v) * Q(float(point[i])) for i, v in row.items()) <= Q(side) for row, side in cuts
    )


def test_expired_deadline_refuses_before_a_result():
    m, *_ = model(null=True)
    before = model_fingerprint(m)
    with pytest.raises(Refusal, match="work/deadline"):
        prepare(m, deadline=0.0)
    assert model_fingerprint(m) == before


@pytest.mark.parametrize("bad_first", [False, True])
def test_an_empty_option_drops_only_its_own_component(bad_first):
    from discopt.warm_start import check_feasibility

    m = dm.Model("independent components")
    y = [m.binary("a"), m.binary("b")]
    m.subject_to(sum(y) == 1)
    good = None
    bad = None
    for broken in [bad_first, not bad_first]:
        name = "bad" if broken else "good"
        x = m.continuous(name + "_x", lb=0, ub=10)
        z = m.continuous(name + "_z", lb=0, ub=20)
        for yy, slope in zip(y, [1.0, 2.0]):
            m.subject_to(z - slope * x <= 40 * (1 - yy))
            m.subject_to(slope * x - z <= 40 * (1 - yy))
        if broken:
            m.subject_to(x <= 1 - 2 * y[0])  # this option is empty only in this component
            bad = (x, z)
        else:
            good = (x, z)
    m.maximize(good[1] - good[0])
    before = model_fingerprint(m)
    cuts, details = prepare(m)
    assert cuts and len(details) == 1 and model_fingerprint(m) == before
    indices = {id(v): i for i, v in enumerate(m._variables)}
    assert all(not ({indices[id(v)] for v in bad} & a.keys()) for a, _ in cuts)
    point = np.zeros(6)
    point[indices[id(y[1])]] = 1.0
    point[indices[id(good[0])]] = 2.0
    point[indices[id(good[1])]] = 4.0
    assert check_feasibility(m, point)[0]
    assert all(sum(Q(v) * Q(float(point[i])) for i, v in a.items()) <= Q(b) for a, b in cuts)


def test_component_refusal_does_not_swallow_the_rational_bit_limit(monkeypatch):
    import discopt._relax.option_hull as hull

    def exhausted(*args):
        raise Refusal("rational bit limit")

    m, *_ = model()
    monkeypatch.setattr(hull, "polytope", exhausted)
    with pytest.raises(Refusal, match="rational bit limit"):
        prepare(m)


def test_refused_model_is_not_prepared_again_and_cache_does_not_retain_it(monkeypatch):
    import gc
    import weakref

    import discopt._relax.option_zonotopes as feature

    m = model()[0]
    before = model_fingerprint(m)
    calls = 0

    def refused(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise Refusal("no compact option")

    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setattr(feature, "prepare", refused)
    entry = {"model": m, "time_limit": 61.0, "incumbent_time_extension": 7.0}
    saved = dict(entry)
    assert enter(entry) is None and enter(entry) is None
    assert calls == 1 and entry == saved and model_fingerprint(m) == before
    ref = weakref.ref(m)
    entry.clear()
    saved.clear()
    del m
    gc.collect()
    assert ref() is None


def test_shared_capacity_and_nonlinear_psi_counterexample():
    # No nonlinear psi shortcut is implemented. The generic polytope path must
    # recover the shared-capacity relation and exclude the exact counterexample.
    m = dm.Model("shared")
    w = m.continuous("w", lb=0, ub=1)
    u = m.continuous("u", lb=0, ub=1)
    v = m.continuous("v", lb=0, ub=1)
    a = m.binary("a")
    b = m.binary("b")
    m.subject_to(a + b == 1)
    m.subject_to(v <= 1 - a)
    m.subject_to(u <= 1 - b)
    m.subject_to(w + u <= 1 + (1 - a))
    m.subject_to(w + v <= 1 + (1 - b))
    m.maximize(w + u + v)
    cuts, _ = prepare(m)
    assert cuts
    point = [0.5, 0.5, 0.5, 0.5, 0.5]
    assert Q(1, 2) + max(Q(1, 2), Q(1, 2)) == 1  # erroneous norm test
    assert Q(1, 2) + Q(1, 2) + Q(1, 2) > 1  # linear capacity functional
    assert any(sum(z * point[i] for i, z in c.items()) > s + 1e-3 for c, s in cuts)


def test_scaled_partition_refuses_ambiguous_acceptance():
    m, *_ = model(scale=1e-12)
    cuts, _ = prepare(m)
    assert not cuts


@pytest.mark.parametrize("kind", [dm.VarType.CONTINUOUS, dm.VarType.INTEGER, dm.VarType.BINARY])
def test_selectors_require_native_checked_integer_types(kind):
    from discopt.solver import _integer_column_mask, _is_integer_feasible_solution
    from discopt.warm_start import check_feasibility

    m, _, _, y = model()
    for yy in y:
        yy.var_type = kind
    point = np.array([0.0, 10.0, 0.5, 0.5])
    cuts, _ = prepare(m)
    assert check_feasibility(m, point)[0]  # row and bound checks
    integer = np.flatnonzero(_integer_column_mask(m, len(point)))
    integral = _is_integer_feasible_solution(point, integer, np.ones(len(integer), dtype=int))
    if kind is dm.VarType.CONTINUOUS:
        # Binary bounds and an exact simplex alone do not imply checked
        # integrality. No option certificate may exclude this accepted point.
        assert integral
        assert not cuts
    else:
        assert not integral
        assert cuts


def test_clone_preserves_source_and_clears_source_records():
    m, *_ = model()
    m._source_nl_path = "not-a-real-file"
    m._source_nl_sha256 = "old"
    cuts, _ = prepare(m)
    before = model_fingerprint(m)
    c = _clone(m, cuts)
    assert model_fingerprint(m) == before
    assert m._source_nl_path == "not-a-real-file"
    assert not hasattr(c, "_source_nl_path") and not hasattr(c, "_source_nl_sha256")
    assert len(c._variables) == len(m._variables)
    assert len(c._constraints) > len(m._constraints)


def test_work_refusal_and_callback_refusal_leave_input_and_budgets(monkeypatch):
    m, *_ = model()
    before = model_fingerprint(m)
    with pytest.raises(Refusal):
        prepare(m, work_limit=0)
    assert model_fingerprint(m) == before
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    d = {
        "model": m,
        "time_limit": 61.0,
        "incumbent_time_extension": 7.0,
        "node_callback": lambda _: None,
    }
    saved = dict(d)
    assert enter(d) is None
    assert d == saved and model_fingerprint(m) == before


def test_recentred_twin_refuses_before_preparing_rows(monkeypatch, capsys):
    from discopt._relax import option_zonotopes
    from discopt.solvers._publication import recentred_inner

    m, *_ = model()
    assert prepare(m)[0]
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    entry = {"model": m, "time_limit": 60}

    def prepare_rows(*args, **kwargs):
        raise AssertionError("prepare called")

    monkeypatch.setattr(option_zonotopes, "prepare", prepare_rows)
    with pytest.raises(AssertionError, match="prepare called"):
        enter(entry)
    capsys.readouterr()

    def check_refusal():
        assert enter(entry) is None
        line, = capsys.readouterr().out.splitlines()
        assert line.startswith("[feature] name=option-zonotopes applicable=0 acted=0 seconds=")

    with recentred_inner():
        check_refusal()
    m._recentre_inner = True
    check_refusal()


def test_scalar_menu_not_in_multidimensional_gate():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=4)
    y = [m.binary("a"), m.binary("b")]
    m.subject_to(sum(y) == 1)
    m.subject_to(x <= 2 * y[0] + 4 * y[1])
    m.minimize(x)
    assert not prepare(m)[0]


def test_sparse_basis_skips_trivial_arithmetic_but_charges_every_entry(monkeypatch):
    from discopt._relax.option_hull import dot, inverse

    # After a row swap, both pivots are one and only a subtraction is needed.
    a = [[Q(0), Q(1)], [Q(1), Q(1)]]
    work = Work(limit=15)  # Three augmented rows of four, then a two-term dot and its result.

    def redundant(*args):
        pytest.fail("unexpected rational product or quotient")

    with monkeypatch.context() as patch:
        patch.setattr(Q, "__mul__", redundant)
        patch.setattr(Q, "__truediv__", redundant)
        inv = inverse(a, work)
        assert dot(a[0], inv[1], work) == 0
    assert inv == [[-1, 1], [1, 0]]
    assert work.left == 0


def test_unit_pivot_still_checks_unchanged_coefficients():
    from discopt._relax.option_hull import rank

    with pytest.raises(Refusal, match="rational bit limit"):
        rank([[Q(1), Q(1, 2**4096)]], Work())


def test_exact_arithmetic_rejects_singular_and_corrupt_claims():
    from discopt._relax.option_hull import inverse, support_dual

    w = Work()
    assert inverse([[Q(1), Q(2)], [Q(2), Q(4)]], w) is None
    A = [[Q(1), Q(0)], [Q(-1), Q(0)], [Q(0), Q(1)], [Q(0), Q(-1)]]
    b = [Q(1), Q(0), Q(1), Q(0)]
    p = [(Q(0), Q(0)), (Q(1), Q(0)), (Q(0), Q(1)), (Q(1), Q(1))]
    n = [Q(1, 3), Q(2, 7)]
    lam = support_dual(A, b, p, n, w)
    assert [sum(v * A[i][j] for i, v in lam) for j in range(2)] == n
    broken = [(i, v + 1) for i, v in lam]
    assert [sum(v * A[i][j] for i, v in broken) for j in range(2)] != n


def test_solve_body_frame_layout_matches_pinned_baseline():
    # No CPython-version-dependent numeric fixture: compare the actual pinned
    # source's compiled bodies, including cell layout and maximum stack size.
    import types

    root = Path(__file__).resolve().parents[2]
    base = subprocess.check_output(
        ["git", "show", "a624e0f2:python/discopt/solver.py"], cwd=root, text=True
    )
    current = (root / "python/discopt/solver.py").read_text()

    def body(src):
        code = compile(src, "solver.py", "exec")
        return next(
            c
            for c in code.co_consts
            if isinstance(c, types.CodeType) and c.co_name == "solve_model"
        )

    a, b = body(base), body(current)
    for key in ["co_nlocals", "co_cellvars", "co_freevars", "co_stacksize"]:
        assert getattr(a, key) == getattr(b, key), key
    assert set(a.co_varnames) == set(b.co_varnames)


def test_import_time_availability_snapshot():
    script = """
import os
import discopt
os.environ['DISCOPT_OPTION_ZONOTOPES']='1'
import discopt.solver as s
assert not s._OPTION_ZONOTOPES_AVAILABLE
os.environ['DISCOPT_OPTION_ZONOTOPES']='1'
assert not s._OPTION_ZONOTOPES_AVAILABLE
assert not hasattr(s,'_option_zonotopes_enter')
assert not hasattr(s,'_OptionBudget')
from discopt import _solve_features as features
assert not features.enabled(features.OPTION)
"""
    env = dict(
        os.environ, DISCOPT_OPTION_ZONOTOPES="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=30)


@pytest.mark.parametrize(
    "points",
    [
        [[(Q(0), Q(0), Q(0))], [(Q(1), Q(0), Q(0))]],
        [[(Q(0), Q(0), Q(0)), (Q(1), Q(0), Q(0))], [(Q(0), Q(0), Q(0)), (Q(-1), Q(0), Q(0))]],
        [
            [(Q(0), Q(0), Q(0)), (Q(1), Q(0), Q(0)), (Q(0), Q(1), Q(0))],
            [(Q(0), Q(0), Q(0)), (Q(0), Q(0), Q(1))],
        ],
    ],
)
def test_three_dimensional_finite_rows_match_disaggregated_support(points):
    from discopt._relax.option_hull import normals
    from scipy.optimize import linprog

    dirs = normals(points, 3, Work())
    assert dirs
    for weights in [(1.0, 0.0), (0.0, 1.0), (0.25, 0.75), (0.5, 0.5)]:
        # Independent convex-combination formulation with one column per
        # option vertex; no projected geometry is used by the oracle.
        columns = [p for pts in points for p in pts]
        eq = np.zeros((2, len(columns)))
        offset = 0
        for k, pts in enumerate(points):
            eq[k, offset : offset + len(pts)] = 1
            offset += len(pts)
        for n in dirs:
            c = [-float(sum(a * b for a, b in zip(n, p))) for p in columns]
            result = linprog(c, A_eq=eq, b_eq=weights, bounds=(0, None), method="highs")
            expected = sum(
                w * float(max(sum(a * b for a, b in zip(n, p)) for p in pts))
                for w, pts in zip(weights, points)
            )
            assert result.success and -result.fun == pytest.approx(expected, abs=1e-9)
        sides = [
            sum(
                w * float(max(sum(a * b for a, b in zip(n, p)) for p in pts))
                for w, pts in zip(weights, points)
            )
            for n in dirs
        ]
        for objective in [(1.0, 2.0, 3.0), (-2.0, 1.0, -3.0), (3.0, -2.0, 1.0)]:
            c = [-sum(a * float(b) for a, b in zip(objective, p)) for p in columns]
            oracle = linprog(c, A_eq=eq, b_eq=weights, bounds=(0, None), method="highs")
            projected = linprog(
                -np.array(objective),
                A_ub=np.array(dirs, dtype=float),
                b_ub=sides,
                bounds=[(None, None)] * 3,
                method="highs",
            )
            assert oracle.success and projected.success
            assert projected.fun == pytest.approx(oracle.fun, abs=1e-9)


def test_opaque_evaluator_refuses_before_cloning():
    m, x, *_ = model()
    opaque = dm.custom(lambda x: x, name="caller-owned")
    m.maximize(opaque(x))
    before = model_fingerprint(m)
    with pytest.raises(Refusal, match="opaque evaluator"):
        prepare(m)
    assert model_fingerprint(m) == before


def test_scalar_array_index_capture_has_no_array_expansion():
    from discopt._relax.option_zonotopes import _affine

    m = dm.Model()
    x = m.continuous("x", shape=(2, 3), lb=0, ub=1)
    a, *_ = _affine(x[1, -1], {id(x): 0}, Work())
    assert a == {5: Q(1)}
    with pytest.raises(Refusal, match="nonscalar index"):
        _affine(x[:, 1], {id(x): 0}, Work())


def test_column_capture_limit_refuses_before_expanding_bounds():
    m = dm.Model()
    x = m.continuous("x", shape=(262145,), lb=0, ub=1)
    m.minimize(x[0])
    with pytest.raises(Refusal, match="column capture budget"):
        prepare(m)


def test_cancelled_variable_is_not_a_constant_multiplier_or_hidden_premise():
    from discopt._relax.option_zonotopes import _affine

    m, x, z, _ = model()
    t = m.continuous("nuisance", lb=0, ub=1)
    offsets = {id(v): i for i, v in enumerate(m._variables)}
    with pytest.raises(Refusal, match="nonlinear multiplication"):
        _affine((1e16 * t + 1 - 1e16 * t) * x, offsets, Work())
    # A literal evaluation at x=t=1 gives zero, while its exact collection is x.
    m.subject_to(x + 1e16 * t - 1e16 * t <= 0)
    rows, *_ = capture(m, Work())
    assert not any(r.a == {0: Q(1)} and r.b == 0 for r in rows)


def test_invalid_bound_state_is_preserved_and_preparation_charged_once(monkeypatch):
    from types import SimpleNamespace

    import discopt._relax.option_zonotopes as feature
    import discopt.solver as solver

    m, *_ = model()
    before = model_fingerprint(m)
    calls = []
    preparations = []
    expected = SimpleNamespace(x=None, objective=None, bound=None, wall_time=0.1)

    def solve(**args):
        calls.append(args)
        assert len(calls) == 1, "an admitted inner solve re-entered the feature"
        assert enter(args) is None
        return expected

    def prepare_once(*args, **kwargs):
        preparations.append(True)
        assert len(preparations) == 1, "an admitted inner solve prepared the clone again"
        return prepare(*args, **kwargs)

    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setattr(solver, "solve_model", solve)
    monkeypatch.setattr(feature, "prepare", prepare_once)
    entry = {"model": m, "time_limit": 60.0, "kwargs": {}}
    assert enter(entry) is expected
    assert expected.bound is None and expected.objective is None
    assert len(calls) == 1 and calls[0]["model"] is not m
    assert len(preparations) == 1
    assert 0 < calls[0]["time_limit"] < 60 and entry["time_limit"] == 60
    assert model_fingerprint(m) == before


@pytest.mark.parametrize("primary,extension", [(60.0, 0.0), (3.0, 5.0), (1.0, 5.0)])
def test_source_check_failure_falls_back_with_only_the_remaining_budget(
    monkeypatch, capsys, primary, extension
):
    from types import SimpleNamespace

    import discopt._relax.option_zonotopes as feature
    import discopt.solver as solver

    m, *_ = model()
    cuts, details = prepare(m)
    clock = [0.0]
    calls = []

    def prepared(*a, **kw):
        clock[0] += 0.25
        return cuts, details

    def solve(**args):
        calls.append(args)
        clock[0] += 2.0 if len(calls) == 1 else 1.5
        if len(calls) == 1:
            return SimpleNamespace(
                x={"x": 2.0, "z": 200.0, "a": 1.0, "b": 0.0},
                objective=198.0,
                bound=198.0,
                wall_time=2.0,
            )
        return SimpleNamespace(x=None, objective=None, bound=None, wall_time=1.5)

    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setattr(feature, "prepare", prepared)
    monkeypatch.setattr(feature.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(solver, "solve_model", solve)
    result = enter(
        {"model": m, "time_limit": primary, "incumbent_time_extension": extension, "kwargs": {}}
    )
    assert calls[0]["time_limit"] == primary - 0.25
    if primary > 2.25:
        assert len(calls) == 2 and calls[1]["model"] is m
        assert calls[1]["time_limit"] == primary - 2.25
        assert calls[1]["incumbent_time_extension"] == extension
        assert result.wall_time == 3.75
    else:
        # A rejected point cannot fund a retry from the incumbent reserve.
        assert len(calls) == 1 and result.status == "time_limit"
        assert result.wall_time == 2.25 and result.x is None
    assert result.bound is None and result.objective is None
    assert not feature._ACTIVE.get()
    assert capsys.readouterr().out.splitlines() == [
        "[feature] name=option-zonotopes applicable=1 acted=0 seconds=0.250000000",
        "[feature] name=option-zonotopes applicable=1 acted=0 seconds=2.000000000",
    ]


@pytest.mark.parametrize("rejection", ["lift", "source"])
@pytest.mark.parametrize("owner", ["polar", "role"])
def test_rejected_clone_cannot_restart_an_expired_source(monkeypatch, rejection, owner):
    import discopt.solver as solver
    from discopt._relax import option_zonotopes as option
    from discopt.solvers._publication import apply_lift

    source = model()[0]
    clock = [100.0]
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setattr(option.time, "perf_counter", lambda: clock[0])
    if owner == "polar":
        monkeypatch.setattr(solver, "_polar_current_deadline", lambda: 102.0)
    else:
        monkeypatch.setattr(solver, "_role1_deadline", lambda: 102.0)

    def reject(model, **kwargs):
        assert model is not source, "an expired retry entered solve_model"
        assert kwargs["time_limit"] == 1.0
        assert kwargs["incumbent_time_extension"] == 1.0
        clock[0] += 2.0
        if rejection == "lift":
            apply_lift(model, object())
            pytest.fail("the clone accepted a lifted row")
        return solver.SolveResult(
            status="optimal",
            x={"x": 2.0, "z": 200.0, "a": 1.0, "b": 0.0},
            objective=198.0,
            bound=198.0,
            gap_certified=True,
        )

    monkeypatch.setattr(solver, "solve_model", reject)
    result = enter(dict(model=source, time_limit=1.0, incumbent_time_extension=5.0))
    assert result.status == "time_limit" and result.node_count == 0
    assert result.wall_time == result.python_time == 2.0
    assert result.x is None and result.objective is None and result.bound is None
    assert not result.bound_valid and not result.gap_certified and not option._ACTIVE.get()


def test_bound_profile_contains_the_native_representability_floor():
    from discopt._relax.option_hull import _BOUND_SLOPE
    from discopt.solver import _FEAS_SUM_FLOOR, _matrix_solution_feasible

    assert _BOUND_SLOPE >= Q(1e-9) + Q(_FEAS_SUM_FLOOR)
    # Two ulps of residual: the native floor admits it even with tol=rtol=0.
    x = np.array([1e16])
    bounds = np.array([[0.0, 1e16 - 4.0]])
    assert _matrix_solution_feasible(x, None, None, None, None, bounds, tol=0, rtol=0)


def test_outward_conversion_is_checked_on_rationals_and_subnormals():
    from discopt._relax.option_hull import upper

    for value in [Q(1, 3), Q(-1, 3), Q(1, 2**1075)]:
        assert Q(upper(value)) >= value


def test_sos_constraints_refuse_without_reading_an_algebraic_body(monkeypatch):
    m, x, z, _ = model()
    m.sos1([x, z])
    before = model_fingerprint(m)
    with pytest.raises(Refusal, match="unsupported constraint kind"):
        prepare(m)
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    entry = {"model": m, "time_limit": 60.0, "incumbent_time_extension": 7.0}
    saved = dict(entry)
    assert enter(entry) is None and entry == saved
    assert model_fingerprint(m) == before


def test_native_canonical_sum_rows_preserve_hull_detection():
    from discopt.modeling.core import SumOverExpression

    m, *_ = model()
    for con in m._constraints:
        con.body = SumOverExpression([con.body])
    before = model_fingerprint(m)
    cuts, details = prepare(m)
    assert cuts and details and model_fingerprint(m) == before


def test_amplified_underflow_is_paid_before_publication(monkeypatch):
    from discopt._relax.option_zonotopes import _affine
    from discopt.validation.feasibility import verify_point

    m, *_ = model()
    for con in m._constraints[1:]:
        # Preserve the exact stored row but lose its floating activity before
        # the final two factors amplify the lost intermediate value.
        con.body = (((con.body * 1e-300) * 1e-100) * 1e300) * 1e100
    m._canonicalize_like_terms()
    offsets = {id(v): i for i, v in enumerate(m._variables)}
    with pytest.raises(Refusal, match="scalar product range"):
        _affine(m._constraints[1].body, offsets, Work())
    # The retained arithmetic path still propagates ordinary underflow rather
    # than relying on the extreme-chain refusal for its error calculation.
    expr = (m._variables[0] * 1e-200) * 1e100
    assert _affine(expr, offsets, Work())[5] >= Q(1, 2**1074) * Q(1e100)
    # This native route accepts the point that the old cuts excluded.
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    monkeypatch.setenv("JAX_DISABLE_JIT", "1")
    point = np.array([0.0, 10.0, 1.0, 0.0])
    assert verify_point(m, point).ok
    with pytest.raises(Refusal, match="unsupported evaluator"):
        prepare(m)
    # Under the supported route, either the amplified allowance contains the
    # point or the numerically shallow component refuses; no unsafe old row.
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "tape")
    cuts, _ = prepare(m)
    assert all(sum(Q(v)*Q(float(point[i])) for i,v in c.items()) <= Q(b) for c,b in cuts)


def test_rounding_environment_refusal_precedes_capture():
    import ctypes

    libc = ctypes.CDLL(None)
    original = libc.fegetround()
    m = model()[0]
    before = model_fingerprint(m)
    # Linux/x86 FE_UPWARD. The guard must observe rather than change the mode.
    try:
        assert libc.fesetround(0x800) == 0
        with pytest.raises(Refusal, match="rounding mode"):
            prepare(m)
        assert libc.fegetround() == 0x800
    finally:
        libc.fesetround(original)
    assert model_fingerprint(m) == before


def test_in_tree_absolute_row_boundary_is_in_the_cut_envelope():
    # Native checks plus exact envelope vertices protect the absolute route,
    # even when the verifier would reject the unrounded row residual.
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solver import _check_constraint_feasibility
    from discopt.validation.feasibility import verify_point

    m, *_ = model()
    point = np.array([2.0, 2.0 + 0.9999e-4, 1.0, 0.0])
    ev = make_evaluator(m)
    lo, hi = [], []
    for start, end, con in ev.constraint_row_map():
        sense = getattr(con.sense, "value", con.sense)
        lo.extend([float(con.rhs) if sense in ("==", ">=") else -np.inf] * (end-start))
        hi.extend([float(con.rhs) if sense in ("==", "<=") else np.inf] * (end-start))
    assert _check_constraint_feasibility(ev, point, lo, hi)
    assert not verify_point(m, point).ok
    cuts, details = prepare(m)
    assert cuts and details
    assert all(sum(Q(v)*Q(float(point[i])) for i,v in c.items()) <= Q(b) for c,b in cuts)


@pytest.mark.parametrize(
    "options,backend,message",
    [
        ({"pounce_scaling": {}}, "highs", "pounce_scaling"),
        ({"solver": "auto"}, "highs", "Unknown solver"),
        ({"milp_backend": "bad"}, "highs", "milp_backend"),
        ({"milp_cuts": False}, "highs", "milp_cuts"),
        ({"branching_rule": "bad"}, "highs", "branching_rule"),
        ({"lp_spatial": True, "lp_spatial_cut_rounds": "bad"}, "highs", "invalid literal"),
        ({}, "bad", "DISCOPT_LP_MILP_BACKEND"),
    ],
)
def test_expired_option_budget_preserves_dispatch_errors(monkeypatch, options, backend, message):
    import discopt.solver as solver

    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", backend)
    # The caller supplied time, but its enclosing deadline has already passed.
    monkeypatch.setattr(solver, "_polar_current_deadline", lambda: 0.0)
    with pytest.raises(ValueError, match=message):
        solver.solve_model(model()[0], time_limit=10.0, **options)


@pytest.mark.parametrize(
    "refusal,cost,limit,outer,remaining,reserve",
    [
        ("empty", 3.0, 10.0, None, 7.0, 3.0),
        ("work", 3.0, 10.0, 108.0, 5.0, 0.0),
        ("later", 3.0, 10.0, 111.0, 7.0, 1.0),
        ("paid", 3.0, 10.0, None, 7.0, 3.0),
        ("partial", 3.0, 10.0, 104.0, 1.0, 0.0),
        ("last", 3.0, 10.0, 104.0, 1.0, 0.0),
        ("deadline", 10.0, 10.0, None, 0.0, 0.0),
        ("role", 2.0, 10.0, 102.0, 0.0, 0.0),
        ("expired", 0.0, 10.0, 100.0, 0.0, 0.0),
        ("clone", 11.0, 10.0, None, 0.0, 0.0),
        ("empty", 3.0, float("inf"), None, float("inf"), 3.0),
    ],
)
def test_refused_preparation_keeps_the_call_deadline(
    monkeypatch, refusal, cost, limit, outer, remaining, reserve
):
    import threading

    import discopt.solver as solver
    from discopt._relax import factorable_reform, option_zonotopes as option
    from discopt.modeling.core import _PREWORK, last_solve_prework_seconds

    m = model()[0]
    caller = threading.get_ident()
    worker = refusal in ("work", "later")
    later = {"later": 1.0, "paid": 1.0, "last": 1.0, "partial": 0.75}.get(refusal, 0.0)
    if worker:
        monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "0")
        monkeypatch.setattr(
            factorable_reform, "_max_expr_node_count", lambda model: sys.getrecursionlimit()
        )
    monkeypatch.setattr(_PREWORK, "seconds", 0.0)
    clock = [100.0]
    monkeypatch.setattr(option.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(option.time, "monotonic", lambda: clock[0] + 500)
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    if refusal == "role":
        monkeypatch.setattr(solver, "_role1_deadline", lambda: outer)
    else:
        monkeypatch.setattr(solver, "_polar_current_deadline", lambda: outer)

    def screen(model, *, deadline):
        assert refusal != "expired", "preparation started after the outer deadline"
        assert (threading.get_ident() != caller) == worker
        assert deadline == min(100.0 + limit, outer if outer is not None else float("inf"))
        if refusal == "clone":
            return [object()], []
        clock[0] += cost
        Work(limit=int(refusal != "work"), deadline=deadline).charge()
        return [], []

    def clone(model, cuts):
        clock[0] += cost
        return model

    monkeypatch.setattr(option, "prepare", screen)
    monkeypatch.setattr(option, "_clone", clone)
    monkeypatch.setattr(option, "_check_tape", lambda model: None)
    monkeypatch.setattr(solver, "_PARTITION_PATTERNS", False)
    monkeypatch.setattr(solver, "_binary_aliases_requested", lambda: False)
    monkeypatch.setattr(solver, "_mixfix_prepare", None)
    monkeypatch.setattr(solver, "_prepare_nuclear_entry", lambda entry: (None, limit))
    monkeypatch.setattr(solver, "_try_logspace_entry", lambda entry: None)

    def rectangle(entry):
        assert remaining > 0.0, "exhausted preparation started another route"
        assert entry["time_limit"] == remaining
        assert entry["incumbent_time_extension"] == reserve
        assert entry["_ipx_entry_args"]["time_limit"] == remaining
        assert entry["_ipx_entry_args"]["incumbent_time_extension"] == reserve
        clock[0] += later
        if refusal == "paid":
            return entry["time_limit"] - later

    cycles = []

    def prepare_cycles(model, time_limit, outer, gap_tolerance, abs_gap_tolerance):
        assert model is m and not outer
        assert time_limit == remaining - later > 0.0
        cycles.append(time_limit)
        return time_limit

    monkeypatch.setattr(solver, "_rectangle_layouts_prepare", rectangle)
    monkeypatch.setattr(solver._frustrated_cycles, "enabled", lambda: True)
    monkeypatch.setattr(solver._frustrated_cycles, "prepare", prepare_cycles)
    monkeypatch.setattr(solver, "_prepare_composite_entry", lambda entry: None)
    monkeypatch.setattr(solver, "_try_integer_quadratic_entry", lambda entry: None)

    def route(model, **options):
        assert options["root_cut_rounds"] == 2
        assert model._solve_deadline == solver._role1_deadline() == 100.0 + cost + remaining
        assert options["time_limit"] == model._solve_deadline - clock[0] > 0.0
        clock[0] += 1.0
        return solver.SolveResult(status="time_limit", node_count=2, wall_time=1.0)

    monkeypatch.setattr("discopt._relax.lp_spatial_bb.solve_lp_spatial_bb", route)
    options = dict(time_limit=limit, incumbent_time_extension=3.0,
                   deterministic=True, lp_spatial=True, lp_spatial_cut_rounds=2)
    result = solver.solve_model(m, **options)
    assert result.status == "time_limit"
    assert cycles == ([remaining - later] if remaining > later else [])
    assert last_solve_prework_seconds() == cost + later
    assert result.wall_time == clock[0] - 100.0
    assert result.rust_time + result.python_time == result.wall_time
    if remaining > later:
        assert result.node_count == 2
    else:
        assert result.wall_time == cost + later
        assert result.node_count == 0 and result.x is None
        assert result.bound is None and not result.bound_valid
    assert m in option._REFUSED


@pytest.mark.parametrize("shift", [0.0, 1.0, 3.5])
def test_option_budget_counts_one_boolean_attempt_and_keeps_cycle_reserve(monkeypatch, shift):
    import discopt.solver as solver
    from discopt._relax import option_zonotopes as option
    from discopt.solvers import boolean_levels

    m = model()[0]
    clock = [100.0]
    monkeypatch.setattr(option.time, "perf_counter", lambda: clock[0])
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")

    # A pending allocation charge can backdate the ordinary search clock.
    anchor = solver._allocation_clock_start
    monkeypatch.setattr(solver, "_allocation_clock_start", lambda m, start: anchor(m, start) - shift)

    def boolean(*args, **kwargs):
        clock[0] += 2.0

    def decline(m, *, deadline):
        assert deadline == 110.0
        clock[0] += 3.0
        return [], []

    def rectangle(entry):
        assert entry["time_limit"] == entry["_ipx_entry_args"]["time_limit"] == 5.0
        clock[0] += 0.75

    def cycles(source, time_limit, outer, gap_tolerance, abs_gap_tolerance):
        assert source is m and not outer and time_limit == 4.25
        assert (gap_tolerance, abs_gap_tolerance) == (0.002, 0.003)
        clock[0] += 0.5
        return time_limit - 0.5 - 0.25  # Keep 0.25 for the exit certificate.

    def search(entry):
        assert entry["time_limit"] == entry["_ipx_entry_args"]["time_limit"] == 3.5
        assert entry["_solve_t0"] + entry["time_limit"] == 109.75 - shift
        assert entry["incumbent_time_extension"] == 3.0
        return solver.SolveResult(status="time_limit", node_count=1)

    monkeypatch.setattr(boolean_levels, "try_solve_levels", boolean)
    monkeypatch.setattr(option, "prepare", decline)
    monkeypatch.setattr(solver, "_rectangle_layouts_prepare", rectangle)
    monkeypatch.setattr(solver._frustrated_cycles, "enabled", lambda: True)
    monkeypatch.setattr(solver._frustrated_cycles, "prepare", cycles)
    monkeypatch.setattr(solver, "_prepare_composite_entry", lambda entry: None)
    monkeypatch.setattr(solver, "_try_integer_quadratic_entry", search)
    result = solver.solve_model(
        m, time_limit=10.0, incumbent_time_extension=3.0,
        gap_tolerance=0.002, abs_gap_tolerance=0.003,
    )
    assert result.node_count == (1 if shift < 3.5 else 0)
    assert result.wall_time == result.python_time == 6.25


@pytest.mark.parametrize("initial,inherited", [(0.0, False), (1.0, False), (0.0, True)])
def test_only_an_initially_empty_budget_keeps_zero_limit_dispatch(monkeypatch, initial, inherited):
    import discopt.solver as solver
    from discopt._relax import option_zonotopes as option

    m = model()[0]
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setattr(solver, "_mixfix_prepare", lambda m, entry: (None, 0.0))

    def dispatch(entry):
        assert entry["time_limit"] == 0.0
        raise ValueError("zero-limit diagnostic")

    monkeypatch.setattr(solver, "_rectangle_layouts_prepare", dispatch)
    if initial == 0.0 and not inherited:
        with pytest.raises(ValueError, match="zero-limit diagnostic"):
            solver.solve_model(m, initial)
        return

    # A clone may already have spent its allowance before the timing wrapper.
    token = option._ACTIVE.set((m, float("inf")) if inherited else None)
    try:
        result = solver.solve_model(m, time_limit=initial, incumbent_time_extension=5.0)
    finally:
        option._ACTIVE.reset(token)
    assert result.status == "time_limit" and result.node_count == 0 and not result.bound_valid


@pytest.mark.parametrize("debit", [False, True])
@pytest.mark.parametrize("retry", [False, True])
def test_option_budget_survives_clone_and_source_entry(monkeypatch, retry, debit):
    import discopt.solver as solver
    from discopt._relax import option_zonotopes as option
    from discopt.solvers._publication import apply_lift

    source, clone = model()[0], model()[0]
    clock = [100.0]
    monkeypatch.setattr(option.time, "perf_counter", lambda: clock[0])
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setattr(option, "_clone", lambda m, cuts: clone)
    monkeypatch.setattr(option, "_check_tape", lambda m: None)

    def prepare(m, *, deadline):
        assert m is source and deadline == 104.0
        clock[0] += 3.0
        return [object()], []

    def setup(entry):
        if option._ACTIVE.get():
            if debit and entry["model"] is (source if retry else clone):
                # Spend the primary allowance before the option handoff. It
                # takes zero ticks itself, but the layer must report this time.
                assert entry["incumbent_time_extension"] == 5.0
                assert entry["time_limit"] == 104.0 - clock[0] > 0.0
                clock[0] = 104.0
                return entry["time_limit"]
            clock[0] += 0.125  # Elapsed since solve_model received its duration.

    def rectangle(entry):
        assert entry["time_limit"] == 104.0 - clock[0] > 0.0
        assert entry["incumbent_time_extension"] == 5.0
        if retry and entry["model"] is clone:
            clock[0] += 0.25
            apply_lift(clone, object())
        assert entry["model"] is (source if retry else clone)
        clock[0] = 104.0

    def late(*args, **kwargs):
        pytest.fail("started another phase after the original deadline")

    monkeypatch.setattr(option, "prepare", prepare)
    monkeypatch.setattr(solver, "_try_logspace_entry", setup)
    monkeypatch.setattr(solver, "_rectangle_layouts_prepare", rectangle)
    monkeypatch.setattr(solver._frustrated_cycles, "enabled", lambda: True)
    monkeypatch.setattr(solver._frustrated_cycles, "prepare", late)
    monkeypatch.setattr(solver, "_prepare_composite_entry", late)
    result = solver.solve_model(source, time_limit=4.0, incumbent_time_extension=5.0)
    assert result.status == "time_limit" and result.wall_time == result.python_time == 4.0
    assert result.node_count == 0 and result.x is None and not result.bound_valid
    assert not option._ACTIVE.get()


def test_direct_prework_belongs_to_one_outer_call(monkeypatch):
    import discopt.solver as solver
    from discopt._relax import option_zonotopes as option
    from discopt.modeling.core import _PREWORK, _SOLVE_DEPTH, last_solve_prework_seconds

    clock = [100.0]
    monkeypatch.setattr(option.time, "perf_counter", lambda: clock[0])
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setattr(_PREWORK, "seconds", 0.0)
    first, second, nested, public = (model()[0] for _ in range(4))

    def refuse(source, *, deadline):
        clock[0] += 2.0 if source is first else 3.0
        return [], []

    def finish(entry):
        if entry["model"] is second:
            solver.solve_model(nested, time_limit=5.0)
        return solver.SolveResult(status="time_limit")

    monkeypatch.setattr(option, "prepare", refuse)
    monkeypatch.setattr(solver, "_prepare_composite_entry", lambda entry: None)
    monkeypatch.setattr(solver, "_try_integer_quadratic_entry", finish)
    solver.solve_model(first, time_limit=10.0)
    assert last_solve_prework_seconds() == 2.0
    solver.solve_model(second, time_limit=10.0)
    assert last_solve_prework_seconds() == 3.0

    # Model.solve has already charged its own prework before the handoff.
    token = _SOLVE_DEPTH.set(1)
    try:
        _PREWORK.seconds = 1.0
        solver.solve_model(public, time_limit=10.0)
        assert last_solve_prework_seconds() == 4.0
    finally:
        _SOLVE_DEPTH.reset(token)


@pytest.mark.parametrize("admitted", [False, True])
def test_option_preparation_inherits_an_earlier_direct_boolean_attempt(monkeypatch, admitted):
    import discopt.solver as solver
    from discopt import _boolean_levels_entry as boolean
    from discopt._relax import option_zonotopes as option
    from discopt.solvers import boolean_levels

    m = model()[0]
    clock = [100.0]
    monkeypatch.setattr(option.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(option.time, "monotonic", lambda: clock[0] + 500)
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "1")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT_LEVELS", "1")
    monkeypatch.setattr(solver, "_polar_current_deadline", lambda: 111.0)

    def decline(*args, **kwargs):
        clock[0] += 2.0

    def prepare(model, *, deadline):
        assert deadline == 110.0
        Work(deadline=deadline).charge()
        clock[0] += 3.0
        return ([object()] if admitted else []), []

    def solve(**args):
        assert args["time_limit"] == 5.0
        assert args["incumbent_time_extension"] == 1.0
        clock[0] += 1.0
        return solver.SolveResult(status="time_limit", wall_time=1.0)

    monkeypatch.setattr(boolean_levels, "try_solve_levels", decline)
    monkeypatch.setattr(option, "prepare", prepare)
    monkeypatch.setattr(option, "_clone", lambda model, cuts: model)
    monkeypatch.setattr(option, "_check_tape", lambda model: None)
    entry = dict(model=m, time_limit=10.0, incumbent_time_extension=3.0)
    assert boolean.attempt(entry) is None
    assert clock[0] == 102.0
    monkeypatch.setattr(solver, "solve_model", solve)
    result = option.enter_for_solve(entry)
    if admitted:
        assert result.wall_time == 6.0
    else:
        assert result.start == 100.0 and result.deadline == 110.0
    assert boolean.clock_start(m, clock[0]) == clock[0]


def test_main_entry_order_and_budget_transport(monkeypatch):
    # Stop after the option gate: no native solve and no timing-dependent test.
    import discopt.solver as solver
    from types import SimpleNamespace

    m = model()[0]
    calls = []
    expected = SimpleNamespace()
    monkeypatch.setattr(solver, "_PARTITION_PATTERNS", True)
    monkeypatch.setattr(solver, "_binary_aliases_requested", lambda: True)
    def earlier(name, remaining):
        def run(entry, *args):
            calls.append(name)
            entry["time_limit"] = remaining
            return None
        return run
    monkeypatch.setattr(solver, "_partition_enter", earlier("partition", 17.0))
    monkeypatch.setattr(solver, "_solve_with_binary_aliases", earlier("aliases", 13.0))
    def option(entry):
        calls.append("option")
        assert entry["time_limit"] == 13.0
        assert entry["incumbent_time_extension"] == 3.0
        assert entry["model"] is m
        return expected
    monkeypatch.setattr(solver, "_option_zonotopes_enter", option)
    assert solver.solve_model(m, time_limit=20.0, incumbent_time_extension=3.0) is expected
    assert calls == ["partition", "aliases", "option"]


@pytest.mark.parametrize("unavailable", [True, False])
def test_tape_request_cannot_silently_fall_back_to_jax(monkeypatch, unavailable):
    import discopt._tape_nlp_evaluator as tape
    import discopt._relax.option_zonotopes as feature

    m = model()[0]
    before = model_fingerprint(m)
    before_keys = set(vars(m))
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "tape")
    if unavailable:
        monkeypatch.setattr(tape, "_POUNCE_USABLE", False)
    else:
        monkeypatch.setattr(tape, "try_build", lambda _: None)
    with pytest.raises(Refusal, match="unsupported evaluator"):
        prepare(m)
    assert set(vars(m)) == before_keys and model_fingerprint(m) == before
    entry = {"model": m, "time_limit": 10.0, "incumbent_time_extension": 3.0}
    assert enter(entry) is None and entry["time_limit"] == 10.0


def test_tape_reassociated_overflow_chain_cannot_publish_excluding_cuts():
    from discopt.validation.feasibility import verify_point

    m, *_ = model()
    for con in m._constraints[1:]:
        con.body = (((con.body * 1e200) * 1e200) * 1e-300) * 1e-100
    m._canonicalize_like_terms()
    point = np.array([0.0, 10.0, 1.0, 0.0])
    # The native tape folds constants in an order producing zero. Written-order
    # overflow would reject this point, which is why checking only that order
    # cannot authorize a cut.
    assert verify_point(m, point).ok
    cuts, _ = prepare(m)
    assert all(sum(Q(v)*Q(float(point[i])) for i,v in c.items()) <= Q(b) for c,b in cuts)


def test_inapplicable_models_do_not_import_the_ordinary_solve_backend(monkeypatch):
    import discopt._tape_nlp_evaluator as tape
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    def extra_import():
        raise AssertionError("shared backend import charged to a refused gate")
    monkeypatch.setattr(tape, "tape_backend_requested", extra_import)
    assert prepare(m) == ([], [])


@pytest.mark.parametrize("factor", [0.2, -0.85, 1.0, -1.0])
def test_single_input_contraction_needs_no_declared_upper_bound(factor):
    from discopt._relax.option_zonotopes import _affine
    m = dm.Model()
    x = m.continuous("unbounded", lb=0)
    exact = _affine(factor*x, {id(x): 0}, Work(), limits=[None])
    assert exact[0] == {0: Q(factor)}
    for v in [0.0, np.nextafter(0.0, 1.0), 1.0, np.finfo(float).max]:
        value = float(factor*v)
        assert np.isfinite(value)
        error = abs(Q(value)-Q(factor)*Q(v))
        assert error <= Q(16, 2**53)*abs(Q(factor)*Q(v)) + exact[5]
    with pytest.raises(Refusal, match="unbounded product operand"):
        _affine(2*x, {id(x): 0}, Work(), limits=[None])
    with pytest.raises(Refusal, match="unbounded product operand"):
        _affine((x+1)*0.5, {id(x): 0}, Work(), limits=[None])
    with pytest.raises(Refusal, match="unbounded product operand"):
        _affine((x*0.5)*2, {id(x): 0}, Work(), limits=[None])


def test_choice_hull_with_row_bounded_contracted_inputs():
    from discopt.warm_start import check_feasibility
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=np.inf)
    z = m.continuous("z", lb=0, ub=np.inf)
    a,b = m.binary("a"),m.binary("b")
    m.subject_to(a+b == 1)
    m.subject_to(x <= 10)
    m.subject_to(z <= 20)
    for y,slope in [(a,0.5),(b,0.75)]:
        m.subject_to(z-slope*x <= 40*(1-y))
        m.subject_to(slope*x-z <= 40*(1-y))
    m.maximize(z)
    cuts,details = prepare(m)
    assert cuts and details
    p=np.array([0.0,10.0,0.5,0.5])
    assert any(sum(v*p[i] for i,v in c.items()) > side+1e-3 for c,side in cuts)
    for slope,ys in [(0.5,[1.0,0.0]),(0.75,[0.0,1.0])]:
        p=np.array([2.0,2*slope+5e-5,*ys])
        assert check_feasibility(m,p)[0]
        assert all(sum(Q(v)*Q(float(p[i])) for i,v in c.items()) <= Q(side) for c,side in cuts)


def test_two_input_scaling_rows_keep_unbounded_flow_relations():
    from discopt._relax.option_zonotopes import _affine
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solver import _check_constraint_feasibility

    m=dm.Model()
    x=m.continuous("x",lb=0)
    z=m.continuous("z",lb=0)
    w=m.continuous("w",lb=0)
    offsets={id(x):0,id(z):1,id(w):2}
    limits=[None,None,None]
    row=_affine(z-2*x,offsets,Work(),limits,side=Q(0))
    assert row[0] == {1:Q(1),0:Q(-2)}
    # Negative overflow is already exact for the admitted two-input row, even
    # on matrix routes that can accept a signed infinite upper activity.
    m.subject_to(z-2*x <= 0)
    m.minimize(z)
    ev=make_evaluator(m)
    point=np.array([np.finfo(float).max,np.finfo(float).max,0.0])
    assert not np.isfinite(ev.evaluate_constraints(point)[0])
    assert Q(point[1])-2*Q(point[0]) <= 0
    # The in-tree route refuses non-finite activities before the fallback.
    from types import SimpleNamespace
    negative_overflow = SimpleNamespace(n_constraints=1,
        evaluate_constraints=lambda _: np.array([-np.inf]))
    with np.errstate(invalid="ignore"):
        assert not _check_constraint_feasibility(negative_overflow,point,[-np.inf],[0.0])
    finite_point=np.array([1.0,1.0,0.0])
    assert _check_constraint_feasibility(ev,finite_point,[-np.inf],[0.0])
    # Three unbounded contributions could hide a positive exact residual
    # behind a negative overflowing product, so those rows remain refused.
    with pytest.raises(Refusal,match="unbounded scaled row"):
        _affine(z-2*x+w,offsets,Work(),limits,side=Q(0))
    with pytest.raises(Refusal,match="unbounded scaled row"):
        _affine(2*z-2*x,offsets,Work(),limits,side=Q(0))
    with pytest.raises(Refusal,match="unbounded scaled row"):
        _affine(0.6*z+0.4*z-2*x,offsets,Work(),limits,side=Q(0))
    with pytest.raises(Refusal,match="unbounded scaled row"):
        _affine(z-2*x,offsets,Work(),limits,side=Q(2**901))
    with pytest.raises(Refusal,match="unbounded product operand"):
        _affine((x+z)*0.5,offsets,Work(),limits,side=Q(0))
    # The matrix route's representability floor must itself remain finite.
    with pytest.raises(Refusal, match="unbounded scaled row"):
        _affine(float(2**100)*x, offsets, Work(), limits, side=Q(1))
    edge = _affine(float(2**50)*x, offsets, Work(), limits, side=Q(1))
    floor = float(edge[0][0]) * (2**-51 * np.finfo(float).max)
    assert np.isfinite(floor)


def test_full_choice_hull_with_row_bounded_expanding_input():
    m,x,z,y=model()
    x.ub=np.array(np.inf)
    z.ub=np.array(np.inf)
    m.subject_to(x <= 10)
    m.subject_to(z <= 20)
    cuts,details=prepare(m)
    assert cuts and details
    p=[0.0,10.0,0.5,0.5]
    assert any(sum(v*p[i] for i,v in a.items()) > b+1e-3 for a,b in cuts)


def test_contracted_inputs_still_require_a_safe_whole_row():
    from discopt._relax.option_zonotopes import _affine

    m = dm.Model()
    xs = [m.continuous(f"x{i}", lb=-np.inf, ub=np.inf) for i in range(4)]
    offsets = {id(x): i for i, x in enumerate(xs)}
    limits = [None] * 4
    x, y, z, w = xs
    # Every product is finite, but a partial sum of the negative terms can
    # overflow before the positive terms cancel it. This is not a premise.
    with pytest.raises(Refusal, match="unbounded scaled row"):
        _affine(-0.9*x-0.9*y+z+w, offsets, Work(), limits, side=Q(1))
    # Even contractions cannot collect repeated occurrences of an input.
    with pytest.raises(Refusal, match="unbounded scaled row"):
        _affine(0.6*x+0.4*x-0.9*y, offsets, Work(), limits, side=Q(0))
    # Two single-occurrence contractions are safe: neither product can
    # overflow, and any signed overflow in their sum has the exact sign.
    row = _affine(0.6*x-0.9*y, offsets, Work(), limits, side=Q(0))
    assert row[0] == {0: Q(0.6), 1: -Q(0.9)}
    # Unit coefficients need the same summation check even without products.
    with pytest.raises(Refusal, match="unbounded scaled row"):
        _affine(-x-y+z+w, offsets, Work(), limits, side=Q(1))
    # A finite declared bound near MAX does not prevent sum overflow.
    huge = [Q(float(np.finfo(float).max))] * 4
    with pytest.raises(Refusal, match="product operand range"):
        _affine(-0.75*x-0.75*y+0.75*z+0.75*w, offsets, Work(), huge, side=Q(0))
    with pytest.raises(Refusal, match="row operand range"):
        _affine(-x-y+z+w, offsets, Work(), huge, side=Q(1))



def test_factorable_work_discards_the_augmented_attempt(monkeypatch, capfd):
    import discopt.solver as solver
    from discopt.solvers._publication import is_lifted

    def nonconvex():
        m, *_ = model()
        w = m.continuous("w", lb=0, ub=2)
        v = m.continuous("v", lb=1, ub=2)
        m.subject_to(w**2 / v >= 0.5)
        return m

    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    kwargs = dict(time_limit=30, max_nodes=2, threads=1, deterministic=True)
    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "0")
    off = solver.solve_model(nonconvex(), **kwargs)
    capfd.readouterr()

    monkeypatch.setenv("DISCOPT_OPTION_ZONOTOPES", "1")
    source = nonconvex()
    rows = tuple(source._constraints)
    assert prepare(source)[0]
    guarded = solver.solve_model(source, **kwargs)

    markers = [
        line for line in capfd.readouterr().out.splitlines()
        if line.startswith("[feature] name=option-zonotopes ")
    ]
    assert len(markers) == 1 and "applicable=1 acted=0" in markers[0]
    for attr in ("status", "objective", "bound", "root_bound", "node_count"):
        assert getattr(guarded, attr) == getattr(off, attr), attr
    assert len(source._constraints) == len(rows)
    assert all(row is original for row, original in zip(source._constraints, rows))
    assert not is_lifted()
