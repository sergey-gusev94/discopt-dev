"""Polar pair validity and the exported-row numerical contract."""

import functools
import math
from fractions import Fraction as F
import numpy as np
import pytest
from discopt._relax.polar_pair import direction, certified_row, supports, ACTIVE


def scoped(fn):
    """Run ``fn`` inside the scope hooks that ``Model.solve``'s entry calls."""
    from discopt._relax import polar_pair as pp

    @functools.wraps(fn)
    def entry(model, *args, **kwargs):
        pp.begin(model)
        try:
            return fn(model, *args, **kwargs)
        finally:
            pp.end(model)

    return entry


@pytest.fixture(autouse=True)
def dynamic_polar_entry_points(monkeypatch):
    # Production reads the switches at import. These tests change them
    # in-process, so they open Model.solve's entry hooks and give direct
    # relaxation builds the scope of a public solve.
    from discopt._relax import polar_pair as pp, uniform_relax

    monkeypatch.setattr(pp, "AVAILABLE", True)
    monkeypatch.setattr(
        uniform_relax, "build_uniform_relaxation", scoped(uniform_relax.build_uniform_relaxation)
    )


def test_switches_off_at_import_leave_the_entry_points_unwrapped():
    import os
    import subprocess
    import sys

    code = """
from discopt import Model, solver
from discopt._relax import polar_pair as pp, spatial_producer, uniform_relax
assert not pp.AVAILABLE
for f in (Model.solve, solver.solve_model, solver._root_relaxation_lower_bound,
          spatial_producer.build_spatial_kernel_spec, uniform_relax.build_uniform_relaxation):
    while f is not None:
        assert 'polar_pair' not in f.__code__.co_filename, f
        f = getattr(f, '__wrapped__', None)
print('unwrapped')
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_POLAR")}
    env.update(DISCOPT_POLAR_PAIR_CONES="0", DISCOPT_POLAR_SHARING="0",
               DISCOPT_POLAR_PAIR_PERSPECTIVE="0")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, check=True)
    assert out.stdout.strip() == "unwrapped"


def test_switches_are_on_by_default():
    # The minlp-bench decision turned all three switches on: unset means "1".
    import os
    import subprocess
    import sys

    code = """
import discopt.modeling as dm
from discopt import Model
from discopt._relax import polar_pair as pp
assert pp.AVAILABLE
builds = []
original = pp.build
def build(ctx, dag):
    before = len(ctx.rows)
    original(ctx, dag)
    builds.append((pp.ACTIVE.get(), len(ctx.rows) - before))
pp.build = build
m = Model("polar")
x = m.continuous("x", lb=0.9, ub=1.1)
y = m.continuous("y", lb=0.9, ub=1.1)
a = m.continuous("a", lb=-0.26, ub=0.26)
p = x * y * dm.cos(a)
q = x * y * dm.sin(a)
m.subject_to(p + q >= 0)
m.subject_to(x * y * dm.cos(-a) - x * y * dm.sin(-a) >= 0)
m.minimize(p + q)
m.solve(time_limit=10, threads=1, max_nodes=5)
assert any(active and rows > 0 for active, rows in builds), builds
print("admitted", len(builds))
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", DISCOPT_FEATURE_MARKERS="1")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, check=True, timeout=120)
    assert out.stdout.splitlines()[-1].startswith("admitted")
    assert "[feature] name=polarpair applicable=1 acted=1" in out.stdout + out.stderr


@pytest.mark.parametrize("route", ["worker", "inline"])
def test_refused_solve_keeps_the_switch_off_caller_chain(route, tmp_path):
    # CPython 3.12's speed of unchanged code can depend on the stack position
    # it runs at, so a refused solve must run in the frames of a solve with the
    # switches off: the pinned chain of test_solve_frame_layout.
    import json
    import os
    import pathlib
    import subprocess
    import sys

    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        pytest.skip("the recorded solve-frame contract is for CPython 3.12")
    root = pathlib.Path(__file__).parent
    expected = json.loads((root / "solve_frame_layout.json").read_text())[route]
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    # The integration reference includes the composite wrapper.
    env["DISCOPT_COMPOSITE_ENVELOPES"] = "1"
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1",
               DISCOPT_POLAR_PAIR_CONES="1", DISCOPT_POLAR_SHARING="1",
               DISCOPT_POLAR_PAIR_PERSPECTIVE="1")
    output = tmp_path / "frames.json"
    subprocess.run([sys.executable, str(root / "_frame_layout_probe.py"), route, str(output)],
                   env=env, check=True, capture_output=True, text=True, timeout=90)
    actual = json.loads(output.read_text())
    for row in actual:
        if row["name"] == "<module>":
            row["file"] = "<driver>"
        elif row["file"].endswith("/threading.py"):
            row["file"] = "stdlib/threading.py"
    assert actual == expected


def test_unbounded_square_cleanup_witness_is_refused():
    a, b, c = F(1, 2**21), F(0), 1 - F(1, 2**40)
    assert a * a + b * b + c * c < 1
    proposal = {0: 2 * a, 1: 2 * b, 2: c - 1, 3: -c - 1}
    assert certified_row(proposal) is None
    point = [F(2**22), F(0), F(2**44), F(1)]
    assert sum(proposal[i] * point[i] for i in proposal) < 0
    assert F(1, 2**20) * point[0] - 2 * point[3] == 2


@pytest.mark.parametrize("n", [2, 3])
def test_directions_certify_stored_dyadics(n):
    for values in [(1e300, -1e300, 1e-300)[:n], (3, 4, -5)[:n], (0, 0, 1)[:n]]:
        d = direction(values)
        if any(values):
            assert d is not None and sum(v * v for v in d) <= 1
            assert all(F(float(v)) == v for v in d)
        else:
            assert d is None


def test_rotated_supports_allow_signed_and_zero_factors():
    specs = [(0, 1, 1, 2, None, 3)]
    cuts = supports(specs, np.array([2.0, 3.0, 1.0, 1.0]))
    assert cuts
    for xi, xj in [(-2, 3), (2, -3), (-2, -3), (0, 5), (1e6, 1e-6)]:
        for phi in [-3.0, 0.0, 0.2, 2.0]:
            p = xi * xj * math.cos(phi)
            q = xi * xj * math.sin(phi)
            point = [p, q, xi * xi, xj * xj]
            for row, rhs in cuts:
                assert sum(v * point[i] for i, v in row.items()) <= rhs + 1e-9 * max(
                    1, xi * xi, xj * xj
                )


@pytest.mark.parametrize("sign", [-1, 1])
def test_one_scale_support(sign):
    cuts = supports([(0, 1, 1, 2, sign, None)], np.array([3.0, 4.0, sign * 2.0]))
    assert cuts
    for phi in [-2.0, 0.0, 0.7]:
        x = sign * 2
        point = [x * math.cos(phi), x * math.sin(phi), x]
        assert all(
            sum(v * point[i] for i, v in row.items()) <= rhs + 1e-12
            for row, rhs in cuts
        )


def test_scope_leaves_trig_ranges_and_routes_unchanged(monkeypatch):
    # The rows use no trigonometric range, so the scope keeps the ordinary
    # interval enclosures and the ordinary engine routing.
    from discopt import solver
    from discopt._relax.convexity import interval as iv

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    box = iv.Interval(np.asarray(0.25), np.asarray(0.5))
    off = [(fn(box).lo, fn(box).hi) for fn in (iv.sin, iv.cos)]
    token = ACTIVE.set(True)
    try:
        assert [(fn(box).lo, fn(box).hi) for fn in (iv.sin, iv.cos)] == off
        assert solver._native_kernel_bypass_reasons(
            mccormick_bounds="auto", initial_point=None, lazy_constraints=None,
            incumbent_callback=None, node_callback=None, kwargs={},
        ) == []
    finally:
        ACTIVE.reset(token)


def test_native_build_sharing_and_cones(monkeypatch):
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax.uniform_relax import build_uniform_relaxation

    m = Model("polar")
    x = m.continuous("x", lb=0.9, ub=1.1)
    y = m.continuous("y", lb=0.9, ub=1.1)
    a = m.continuous("a", lb=-0.26, ub=0.26)
    p = x * y * dm.cos(a)
    q = x * y * dm.sin(a)
    m.subject_to(p + q >= 0)
    m.subject_to(x * y * dm.cos(-a) - x * y * dm.sin(-a) >= 0)
    m.minimize(p + q)
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    monkeypatch.setenv("DISCOPT_POLAR_SHARING", "1")
    rel = build_uniform_relaxation(m)
    assert rel.model._polar_specs


def test_disabled_build_does_not_run_polar_gate(monkeypatch):
    from discopt._relax import polar_pair as pp
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax.uniform_relax import build_uniform_relaxation

    for k in ("DISCOPT_POLAR_PAIR_CONES", "DISCOPT_POLAR_SHARING"):
        monkeypatch.setenv(k, "0")
    monkeypatch.setattr(
        pp, "prefilter", lambda m: (_ for _ in ()).throw(AssertionError("off scanned"))
    )
    m = Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x * x)
    rel = build_uniform_relaxation(m)
    assert rel.n_orig == 1
    assert not hasattr(rel.model, "_polar_specs") and not hasattr(
        rel.model, "_polar_counts"
    )


def test_sign_crossing_one_scale_refuses(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation

    m = Model()
    x = m.continuous("x", lb=-1, ub=1)
    a = m.continuous("a", lb=-2, ub=2)
    m.minimize(x * dm.cos(a))
    m.subject_to(x * dm.sin(a) >= -0.5)
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    assert not getattr(build_uniform_relaxation(m).model, "_polar_specs", ())


@pytest.mark.parametrize("binary_kind", ["binary", "integer"])
def test_factored_switch_exposure_has_both_native_pair_classes(
    monkeypatch, binary_kind
):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation

    m = Model()
    x = m.continuous("x", lb=0.9, ub=1.1)
    y = m.continuous("y", lb=0.9, ub=1.1)
    z = m.binary("z") if binary_kind == "binary" else m.integer("z", lb=0, ub=1)
    a = m.continuous("a", lb=-0.26, ub=0.26)
    m.minimize(z * (x * x - x * y * dm.cos(a)))
    m.subject_to(z * (y * y + x * y * dm.sin(a)) >= -0.1)
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_PERSPECTIVE", "1")
    original = (tuple(m._variables), tuple(m._constraints), m._objective)
    rel = build_uniform_relaxation(m)
    assert original == (tuple(m._variables), tuple(m._constraints), m._objective)
    specs = rel.model._polar_specs
    assert len(specs) >= 2 and rel.model._polar_counts["perspective"] > 0
    assert len(m._variables) == 4 and len(m._constraints) == 1


def test_factored_one_scale_is_recognized_before_preprocessing(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation

    m = Model()
    r = m.continuous("r", lb=0.1, ub=2)
    a = m.continuous("a", lb=-0.2, ub=0.2)
    b = m.continuous("b", lb=-0.2, ub=0.2)
    # The mixed nontrigonometric term must remain in the additive identity.
    m.minimize(r * (dm.cos(a) + dm.cos(b)))
    m.subject_to(r * (dm.sin(a) + dm.sin(b) + a) >= -0.1)
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    rel = build_uniform_relaxation(m)
    assert rel.model._polar_counts["base"] == 2


def test_refused_outer_solve_cannot_activate_on_inherited_bounds(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    outer = Model()
    x = outer.continuous("x", lb=0, ub=1)
    outer.minimize(x)
    inner = Model()
    r = inner.continuous("r", lb=0, ub=1)
    a = inner.continuous("a", lb=-1, ub=1)
    inner.minimize(r * dm.cos(a))
    inner.subject_to(r * dm.sin(a) >= 0)

    @scoped
    def solve_model(model):
        return build_uniform_relaxation(inner)

    assert not getattr(solve_model(outer).model, "_polar_specs", ())


def test_canonicalization_budget_refuses_before_preprocessing(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax import canonical_expr as ce
    from discopt._relax.polar_pair import ACTIVE

    m = Model()
    x = m.continuous("x", lb=0, ub=1)
    a = m.continuous("a", lb=0, ub=1)
    m.minimize(x * dm.cos(a))
    m.subject_to(x * dm.sin(a) >= 0)
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")

    def exhausted(*args, **kwargs):
        raise ce.RelaxationBuildAborted("budget")

    monkeypatch.setattr(ce, "canonicalize", exhausted)

    @scoped
    def solve_model(model):
        return ACTIVE.get()

    assert solve_model(m) is False


def test_near_tolerance_bound_point_keeps_its_one_scale_lift(monkeypatch):
    from discopt import Model
    from discopt.validation.feasibility import check_variable_bounds, ABS_TOL
    from discopt._relax.polar_pair import radius_margin

    m = Model()
    m.continuous("r", lb=0, ub=1)
    r = -0.75 * ABS_TOL
    assert check_variable_bounds(m, np.array([r])).ok
    sign, margin = radius_margin(0.0, 1.0)
    point = np.array([-r, 0.0, r])  # phi=pi, exact sine is zero
    old = certified_row({0: F(1), 2: F(-1)})
    assert sum(v * point[i] for i, v in old[0].items()) > ABS_TOL
    rows = supports([(0, 1, 1, 2, sign, None, margin)], np.array([3.0, 4.0, 0.0]))
    assert rows
    assert all(sum(v * point[i] for i, v in row.items()) <= rhs for row, rhs in rows)


def test_angle_model_row_is_not_a_new_exact_premise(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.polar_pair import ACTIVE, STATE, State, build
    from discopt._relax.uniform_relax import _Builder
    from discopt._relax.model_utils import flat_variable_bounds
    from discopt.validation.feasibility import verify_point, ABS_TOL

    m = Model()
    r = m.continuous("r", lb=1, ub=2)
    a = m.continuous("a", lb=-2, ub=2)
    m.subject_to(a <= 0.26)
    m.minimize(r * dm.cos(a))
    m.subject_to(r * dm.sin(a) >= 0)
    # The source row accepts this angle; no feature transfer or chord excludes it.
    point = np.array([1.0, 0.26 + 0.75 * ABS_TOL])
    assert verify_point(m, point).ok
    lb, ub = flat_variable_bounds(m)
    ctx = _Builder(m, lb, ub)
    arg = next(
        n.children[0]
        for n in ctx._analysis.dag.nodes
        if n.kind == "call" and n.payload == "cos"
    )
    before = ctx.bounds(arg)
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    token = ACTIVE.set(True)
    state = STATE.set(State(m, tuple(zip(lb, ub))))
    try:
        build(ctx, ctx._analysis.dag)
    finally:
        STATE.reset(state)
        ACTIVE.reset(token)
    assert ctx.bounds(arg) == before


def test_square_secant_preserves_a_near_tolerance_bound_point():
    from discopt import Model
    from discopt._relax.polar_pair import State, new_square
    from discopt._relax.uniform_relax import _Builder
    from discopt._relax.model_utils import flat_variable_bounds
    from discopt.validation.feasibility import check_variable_bounds, ABS_TOL

    m = Model()
    x = m.continuous("x", lb=-16, ub=0)
    m.minimize(x)
    lb, ub = flat_variable_bounds(m)
    ctx = _Builder(m, lb, ub)
    state = State(m, tuple(zip(lb, ub)))
    point = 0.75 * ABS_TOL
    assert check_variable_bounds(m, np.array([point])).ok
    # The exact-box secant amplifies the accepted upper-bound violation 16-fold.
    assert point * point + 16 * point > 10 * ABS_TOL
    col = new_square(ctx, state, 0)
    assert col is not None
    lifted = np.array([point, point * point])
    assert ctx.col_lb[col] <= lifted[col] <= ctx.col_ub[col]
    assert all(
        sum(v * lifted[j] for j, v in row.items()) <= rhs for row, rhs in ctx.rows
    )


def test_separation_preserves_none_and_invalid_objective_results():
    from types import SimpleNamespace as S
    from discopt._relax.polar_pair import separate

    invalid = S(
        status="optimal", x=np.array([2.0, 3.0, 1.0, 1.0]), objective=None, bound=None
    )
    milp = S(
        _polar_specs=[(0, 1, 1, 2, None, 3)],
        _c=np.zeros(4),
        _A_ub=None,
        _b_ub=None,
        solve=lambda **kw: invalid,
    )
    assert separate(milp, None, "simplex", None) is None
    no_point = S(status="optimal", x=None, objective=None, bound=None)
    assert separate(milp, no_point, "simplex", None) is no_point
    # A re-solve with no valid objective cannot replace the earlier result.
    old = S(
        status="optimal", x=np.array([2.0, 3.0, 1.0, 1.0]), objective=1.0, bound=0.9
    )
    assert separate(milp, old, "simplex", None) is old
    assert separate(milp, invalid, "simplex", None) is invalid
    for failed in (
        None,
        S(status="optimal", x=old.x, objective=2.0, bound=None),
        S(status="optimal", x=None, objective=2.0, bound=1.1),
        S(status="optimal", x=old.x, objective=2.0, bound=0.8),
        S(status="optimal", x=old.x, objective=2.0, bound=float("nan")),
    ):
        milp.solve = lambda **kw: failed
        assert separate(milp, old, "simplex", None) is old


def test_spent_time_share_adds_no_rows_and_separates_no_supports(monkeypatch):
    from types import SimpleNamespace as S
    from discopt._relax.polar_pair import STATE, State, build, separate
    from discopt._relax.uniform_relax import _Builder
    from discopt._relax.model_utils import flat_variable_bounds

    m = _matched_model()
    lb, ub = flat_variable_bounds(m)
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    state = State(m, tuple(zip(lb, ub)), seconds=1.0)
    state.work_limit = 1.0
    calls = []
    milp = S(_polar_specs=[(0, 1, 1, 2, None, 3)], _c=np.zeros(4), _A_ub=None,
             _b_ub=None, solve=lambda **kw: calls.append(kw))
    res = S(status="optimal", x=np.array([2.0, 3.0, 1.0, 1.0]), objective=1.0, bound=0.9)
    ctx = _Builder(m, lb, ub)
    rows = len(ctx.rows)
    token = ACTIVE.set(True)
    stoken = STATE.set(state)
    try:
        build(ctx, ctx._analysis.dag)
        assert separate(milp, res, "simplex", None) is res
    finally:
        STATE.reset(stoken)
        ACTIVE.reset(token)
    assert len(ctx.rows) == rows and not state.plans and not state.acted
    assert milp._A_ub is None and not calls


def test_admitted_solve_sets_its_time_share(monkeypatch):
    from discopt._relax import polar_pair as pp

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    seen = []

    @scoped
    def solve_model(model, time_limit=None):
        pp.solve_clock_start(model, "solve", time_limit)
        seen.append(pp.STATE.get().work_limit)

    solve_model(_matched_model(), time_limit=60.0)
    solve_model(_matched_model())
    assert seen == [pp.WORK_FRACTION * 60.0, math.inf]


class _Reached(Exception):
    pass


def test_root_relaxation_fallback_and_kernel_specs_run_without_the_feature(monkeypatch):
    from discopt import solver
    from discopt._relax import milp_relaxation, model_utils, polar_pair as pp, spatial_producer

    seen = []

    def reached(*args, **kwargs):
        seen.append(pp.ACTIVE.get())
        raise _Reached

    monkeypatch.setattr(milp_relaxation, "build_milp_relaxation", reached)
    monkeypatch.setattr(model_utils, "flat_variable_bounds", reached)
    model = _matched_model()
    calls = (
        lambda: solver._root_relaxation_lower_bound(model, np.zeros(1), np.ones(1), 1.0),
        lambda: spatial_producer.build_spatial_kernel_spec(model),
    )
    for active in (True, False):
        token = pp.ACTIVE.set(active)
        try:
            for call in calls:
                with pytest.raises(_Reached):
                    call()
            assert pp.ACTIVE.get() is active
        finally:
            pp.ACTIVE.reset(token)
    assert seen == [False, False, False, False]


def _solve_entry(entry, body):
    """``Model.solve``'s outermost frame around ``body``: the depth wrapper, or
    facility-lagrangian's replacement of it."""
    import discopt._relax.facility_lagrangian as facility
    from discopt.modeling.core import _counts_solve_depth

    def host(self, time_limit=60, gap_tolerance=1e-4, **kwargs):
        return body(self)

    wrapper = _counts_solve_depth(host)
    return facility.enabled_solve(wrapper) if entry == "facility" else wrapper


def _assert_entry_closed_and_gates_again(entry):
    from discopt._relax import polar_pair as pp
    from discopt.modeling.core import SolveResult, _SOLVE_DEPTH

    assert _SOLVE_DEPTH.get() == 0
    assert pp._SCOPES.get() == ()
    assert not pp.BLOCKED.get() and not pp.ACTIVE.get() and pp.STATE.get() is None
    seen = []

    def body(model):
        seen.append((_SOLVE_DEPTH.get(), pp.ACTIVE.get(), pp.STATE.get() is not None))
        return SolveResult(status="time_limit")

    _solve_entry(entry, body)(_matched_model())
    assert seen == [(1, True, True)]
    assert _SOLVE_DEPTH.get() == 0 and pp._SCOPES.get() == ()


@pytest.mark.parametrize("entry", ["plain", "facility"])
def test_interrupt_in_the_gate_leaves_no_solve_state(monkeypatch, entry):
    from discopt._relax import polar_pair as pp

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")

    def interrupted(model, *, gate_start):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(pp, "admission", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _solve_entry(entry, lambda model: pytest.fail("solved"))(_matched_model())
    _assert_entry_closed_and_gates_again(entry)


@pytest.mark.parametrize("entry", ["plain", "facility"])
def test_failed_marker_write_leaves_no_solve_state(monkeypatch, entry):
    import builtins
    from discopt._relax import polar_pair as pp
    from discopt.modeling.core import SolveResult

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")

    def broken(*args, **kwargs):
        if args and str(args[0]).startswith("[feature] name=polarpair"):
            raise BrokenPipeError
        builtins.print(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pp, "print", broken, raising=False)
        with pytest.raises(BrokenPipeError):
            _solve_entry(entry, lambda model: SolveResult(status="time_limit"))(_matched_model())
    _assert_entry_closed_and_gates_again(entry)


@pytest.mark.parametrize("entry", ["plain", "facility"])
def test_interrupt_in_dissection_setup_leaves_no_solve_state(monkeypatch, entry):
    from discopt import _dissection_layouts_entry as dissection

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")

    def interrupted(model):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(dissection, "AVAILABLE", True)
        patch.setattr(dissection, "begin", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _solve_entry(entry, lambda model: pytest.fail("solved"))(_matched_model())
    assert dissection._SCOPES.get() == ()
    # The second solve gates again instead of inheriting the first one's scope.
    _assert_entry_closed_and_gates_again(entry)


@pytest.mark.parametrize("entry", ["plain", "facility"])
def test_failed_dissection_marker_write_leaves_no_solve_state(monkeypatch, entry):
    import builtins

    from discopt import _dissection_layouts_entry as dissection
    from discopt.modeling.core import SolveResult

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    monkeypatch.setenv("DISCOPT_DISSECTION_LAYOUTS", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")

    def broken(*args, **kwargs):
        if args and str(args[0]).startswith("[feature] name=dissection-layouts"):
            raise BrokenPipeError
        builtins.print(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(dissection, "AVAILABLE", True)
        patch.setattr(dissection, "print", broken, raising=False)
        with pytest.raises(BrokenPipeError):
            _solve_entry(entry, lambda model: SolveResult(status="time_limit"))(_matched_model())
    assert dissection._SCOPES.get() == ()
    _assert_entry_closed_and_gates_again(entry)


@pytest.mark.parametrize("entry", ["plain", "facility"])
def test_interrupt_in_teardown_leaves_no_solve_state(monkeypatch, entry):
    from discopt import _dissection_layouts_entry as dissection
    from discopt.modeling.core import SolveResult
    from discopt.solvers import _publication

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")

    def interrupted(model=None):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(dissection, "AVAILABLE", True)
        patch.setattr(_publication, "close_feature_bounds", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _solve_entry(entry, lambda model: SolveResult(status="time_limit"))(_matched_model())
    # The steps after the interrupted one still ran.
    assert dissection._SCOPES.get() == ()
    _assert_entry_closed_and_gates_again(entry)


class _InterruptAfter:
    """A context variable whose ``n``-th ``set`` (or ``reset``) takes effect and
    then raises KeyboardInterrupt, as an interrupt arriving right after it would."""

    def __init__(self, var, n=1, method="set"):
        self.var, self.n, self.method = var, n, method

    def get(self, *default):
        return self.var.get(*default)

    def _count(self, result, method):
        if method == self.method:
            self.n -= 1
            if self.n == 0:
                raise KeyboardInterrupt
        return result

    def set(self, value):
        return self._count(self.var.set(value), "set")

    def reset(self, token):
        return self._count(self.var.reset(token), "reset")


def _scope_state():
    from discopt import _dissection_layouts_entry as dissection
    from discopt._relax import polar_pair as pp
    from discopt.modeling.core import _SOLVE_DEPTH

    polar = (pp.ACTIVE, pp.STATE, pp.BLOCKED, pp.ENTRY_CLOCK, pp.ROUTE_CLOCK, pp.DEADLINE)
    polar += (pp._SCOPES,)
    return (_SOLVE_DEPTH.get(), *(v.get() for v in polar), dissection._SCOPES.get())


def _plain_model():
    from discopt import Model

    model = Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x)
    return model


def _interrupt_point(patch, point):
    """Make the entry's commit at ``point`` take effect and then be interrupted."""
    import discopt.modeling.core as core
    from discopt import _dissection_layouts_entry as dissection
    from discopt._relax import polar_pair as pp

    module, name, n = {
        "polar-refusal": (pp, "BLOCKED", 1),
        "polar-admission": (pp, "ACTIVE", 1),
        "polar-scope": (pp, "_SCOPES", 1),
        "depth": (core, "_SOLVE_DEPTH", 1),
        "dissection": (dissection, "_SCOPES", 1),
    }[point]
    patch.setattr(dissection, "AVAILABLE", True)
    patch.setattr(module, name, _InterruptAfter(getattr(module, name), n))


@pytest.mark.parametrize("entry", ["plain", "facility"])
@pytest.mark.parametrize(
    "point", ["polar-refusal", "polar-admission", "polar-scope", "depth", "dissection"]
)
def test_interrupt_after_a_setup_commit_restores_the_prior_state(monkeypatch, entry, point):
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    model = _plain_model() if point == "polar-refusal" else _matched_model()
    before = _scope_state()
    with monkeypatch.context() as patch:
        _interrupt_point(patch, point)
        with pytest.raises(KeyboardInterrupt):
            _solve_entry(entry, lambda model: pytest.fail("solved"))(model)
    assert _scope_state() == before
    _assert_entry_closed_and_gates_again(entry)


@pytest.mark.parametrize("entry", ["plain", "facility"])
@pytest.mark.parametrize("point", ["polar-scope", "depth", "dissection"])
def test_interrupted_nested_entry_keeps_the_parent_state(monkeypatch, entry, point):
    from discopt._relax import polar_pair as pp
    from discopt.modeling.core import SolveResult

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    seen = []

    def outer(model):
        parent = _scope_state()
        with monkeypatch.context() as patch:
            _interrupt_point(patch, point)
            with pytest.raises(KeyboardInterrupt):
                _solve_entry(entry, lambda model: pytest.fail("solved"))(_matched_model())
        seen.append((_scope_state() == parent, pp.STATE.get() is not None))
        return SolveResult(status="time_limit")

    _solve_entry(entry, outer)(_matched_model())
    # The parent stays admitted, with its depth and scopes as before.
    assert seen == [(True, True)]
    _assert_entry_closed_and_gates_again(entry)


@pytest.mark.parametrize("entry", ["plain", "facility"])
@pytest.mark.parametrize("point", ["polar-pop", "polar-reset", "dissection-lookup"])
def test_interrupt_in_a_teardown_step_still_closes_the_scopes(monkeypatch, entry, point):
    from discopt import _dissection_layouts_entry as dissection
    from discopt._relax import polar_pair as pp
    from discopt.modeling.core import SolveResult

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")

    def interrupted(model):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(dissection, "AVAILABLE", True)
        if point == "polar-pop":
            # The first set is begin's push, the second end's pop.
            patch.setattr(pp, "_SCOPES", _InterruptAfter(pp._SCOPES, 2))
        elif point == "polar-reset":
            # ROUTE_CLOCK is reset first of the admitted solve's five tokens.
            patch.setattr(pp, "ROUTE_CLOCK", _InterruptAfter(pp.ROUTE_CLOCK, 1, "reset"))
        else:
            patch.setattr(dissection, "_current", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _solve_entry(entry, lambda model: SolveResult(status="time_limit"))(_matched_model())
    assert dissection._SCOPES.get() == ()
    _assert_entry_closed_and_gates_again(entry)


class _InterruptOnGet:
    """A context variable whose ``n``-th ``get`` after :meth:`arm` raises
    KeyboardInterrupt, as an interrupt arriving at that line would."""

    def __init__(self, var, n):
        self.var, self.n, self.left = var, n, None

    def arm(self):
        self.left = self.n

    def get(self, *default):
        if self.left is not None:
            self.left -= 1
            if self.left == 0:
                self.left = None
                raise KeyboardInterrupt
        return self.var.get(*default)

    def set(self, value):
        return self.var.set(value)

    def reset(self, token):
        return self.var.reset(token)


def _arm_teardown_interrupt(patch, point):
    """Make the teardown step at ``point`` be interrupted before its own ``try``;
    return the arming call for the solve body."""
    from discopt import _dissection_layouts_entry as dissection
    from discopt._relax import polar_pair as pp

    patch.setattr(dissection, "AVAILABLE", True)
    if point == "polar-end":
        # end()'s first line reads the scope stack.
        proxy = _InterruptOnGet(pp._SCOPES, 1)
        patch.setattr(pp, "_SCOPES", proxy)
    else:
        # end()'s lookup reads the stack once; the pop in its finally reads it again.
        proxy = _InterruptOnGet(dissection._SCOPES, 2)
        patch.setattr(dissection, "_SCOPES", proxy)
    return proxy.arm


@pytest.mark.parametrize("entry", ["plain", "facility"])
@pytest.mark.parametrize("point", ["polar-end", "dissection-end"])
def test_interrupt_before_a_teardown_steps_try_restores_the_prior_state(
    monkeypatch, entry, point
):
    from discopt.modeling.core import SolveResult

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    before = _scope_state()

    with monkeypatch.context() as patch:
        arm = _arm_teardown_interrupt(patch, point)

        def body(model):
            arm()
            return SolveResult(status="time_limit")

        with pytest.raises(KeyboardInterrupt):
            _solve_entry(entry, body)(_matched_model())
    assert _scope_state() == before
    _assert_entry_closed_and_gates_again(entry)


@pytest.mark.parametrize("entry", ["plain", "facility"])
@pytest.mark.parametrize("point", ["polar-end", "dissection-end"])
def test_interrupt_before_a_nested_teardown_steps_try_keeps_the_parent_state(
    monkeypatch, entry, point
):
    from discopt._relax import polar_pair as pp
    from discopt.modeling.core import SolveResult

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    seen = []

    def outer(model):
        parent = _scope_state()
        with monkeypatch.context() as patch:
            arm = _arm_teardown_interrupt(patch, point)

            def inner(model):
                arm()
                return SolveResult(status="time_limit")

            with pytest.raises(KeyboardInterrupt):
                _solve_entry(entry, inner)(_matched_model())
        seen.append((_scope_state() == parent, pp.STATE.get() is not None))
        return SolveResult(status="time_limit")

    _solve_entry(entry, outer)(_matched_model())
    assert seen == [(True, True)]
    _assert_entry_closed_and_gates_again(entry)


def _frames_above():
    """How many frames lie above the caller's frame."""
    import sys

    frame, count = sys._getframe(1), 0
    while frame.f_back is not None:
        frame, count = frame.f_back, count + 1
    return count


@pytest.mark.parametrize("entry", ["plain", "facility"])
def test_recursion_probe_sees_the_baseline_caller_depth(monkeypatch, entry):
    """At the probe's boundary the gate decides inline or worker as in the baseline.

    The probe ``sys._getframe(limit - 8 * depth - 64)`` succeeds when that many
    frames lie above the gate. The baseline calls the gate as wrapper -> begin
    -> admission, or wrapper -> enter -> __init__ -> begin -> admission with
    facility-lagrangian, so any extra frame moves the boundary by one.
    """
    import sys

    from discopt._relax import canonical_expr
    from discopt._relax import polar_pair as pp
    from discopt._relax.convexity import rules
    from discopt.modeling.core import SolveResult

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    model = _matched_model()
    depth = pp.prefilter(model).depth
    limit = sys.getrecursionlimit()
    routes = []

    class Stop(Exception):
        pass

    def route(name):
        def stop(*args, **kwargs):
            sys.setrecursionlimit(limit)
            routes.append(name)
            raise Stop  # the gate refuses; the solve continues as usual

        return stop

    monkeypatch.setattr(canonical_expr, "canonicalize", route("inline"))
    monkeypatch.setattr(rules, "_run_with_deep_recursion", route("worker"))
    solve = _solve_entry(entry, lambda model: SolveResult(status="time_limit"))
    gate = _frames_above() + (3 if entry == "plain" else 5)
    try:
        for frames in (gate + 1, gate):
            sys.setrecursionlimit(frames + 8 * depth + 64)
            solve(model)
    finally:
        sys.setrecursionlimit(limit)
    assert routes == ["inline", "worker"]


def test_direct_solve_model_calls_do_not_admit():
    # Admission is decided only at Model.solve's entry; a direct solve_model
    # call runs the ordinary solver even with the switches on at import.
    import os
    import subprocess
    import sys

    code = """
import discopt.modeling as dm
from discopt import Model
from discopt._relax import polar_pair as pp
from discopt.solver import solve_model
assert pp.AVAILABLE
builds = []
original = pp.build
def build(ctx, dag):
    before = len(ctx.rows)
    original(ctx, dag)
    builds.append((pp.ACTIVE.get(), len(ctx.rows) - before))
pp.build = build
# Through Model.solve this model is admitted and its builds add rows.
m = Model("polar")
x = m.continuous("x", lb=0.9, ub=1.1)
y = m.continuous("y", lb=0.9, ub=1.1)
a = m.continuous("a", lb=-0.26, ub=0.26)
p = x * y * dm.cos(a)
q = x * y * dm.sin(a)
m.subject_to(p + q >= 0)
m.subject_to(x * y * dm.cos(-a) - x * y * dm.sin(-a) >= 0)
m.minimize(p + q)
solve_model(m, time_limit=10, threads=1, max_nodes=5)
assert builds and all(b == (False, 0) for b in builds), builds
print("ordinary", len(builds))
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", DISCOPT_FEATURE_MARKERS="1",
               DISCOPT_POLAR_PAIR_CONES="1", DISCOPT_POLAR_SHARING="1",
               DISCOPT_POLAR_PAIR_PERSPECTIVE="1")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, check=True, timeout=120)
    assert out.stdout.splitlines()[-1].startswith("ordinary")
    assert "polarpair" not in out.stdout + out.stderr


def test_orientation_key_keeps_the_signed_affine_offset(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation

    m = Model()
    r = m.continuous("r", lb=0, ub=1)
    a = m.continuous("a", lb=-1, ub=1)
    m.minimize(r * dm.cos(a + 0.2))
    m.subject_to(r * dm.sin(-a - 0.2) >= -0.5)
    m.subject_to(r * dm.sin(-a + 0.2) >= -0.5)  # a different complete angle
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    rel = build_uniform_relaxation(m)
    assert len(rel.model._polar_specs) == 1
    assert rel.model._polar_specs[0][2] == -1


def test_native_copy_uses_only_the_identical_original_variable_prefix(monkeypatch):
    from discopt import Model
    import discopt.modeling as dm
    from discopt._relax.uniform_relax import build_uniform_relaxation
    from discopt._relax.model_utils import flat_variable_bounds
    from discopt._relax.polar_pair import State, STATE, original_columns
    from types import SimpleNamespace as S

    m = Model()
    r = m.continuous("r", lb=0, ub=1)
    a = m.continuous("a", lb=-1, ub=1)
    m.minimize(r * dm.cos(a))
    m.subject_to(r * dm.sin(a) >= 0)
    lb, ub = flat_variable_bounds(m)
    state = State(m, tuple(zip(lb, ub)))
    copy = Model()
    copy._variables = list(m._variables)
    copy._rebuild_name_index()
    copy._objective = m._objective
    copy._constraints = list(m._constraints)
    assert original_columns(state, S(model=copy))
    assert not original_columns(
        state, S(model=S(_variables=list(reversed(copy._variables))))
    )
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    token = STATE.set(state)
    active = ACTIVE.set(True)
    try:
        rel = build_uniform_relaxation(copy)
    finally:
        ACTIVE.reset(active)
        STATE.reset(token)
    assert rel.model._polar_specs


@pytest.mark.parametrize("matched", [False, True])
def test_public_solve_scopes_only_matched_models_before_the_convex_probe(
    monkeypatch, matched
):
    from discopt import Model
    import discopt.modeling as dm
    from discopt.solvers import _convex_kernel as ck

    m = Model()
    r = m.continuous("r", lb=1, ub=2)
    a = m.continuous("a", lb=-0.1, ub=0.1)
    b = a if matched else m.continuous("b", lb=-0.1, ub=0.1)
    m.minimize(r * dm.cos(a))
    m.subject_to(r * dm.sin(b) >= -0.5)
    seen = []

    def probe(*args, **kwargs):
        seen.append(ACTIVE.get())
        return None

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    monkeypatch.setenv("DISCOPT_CONVEX_KERNEL", "1")
    monkeypatch.setattr(ck, "try_convex_solve", probe)
    m.solve(time_limit=2, threads=1, max_nodes=1)
    assert seen and all(v is matched for v in seen)


def test_aliased_diagonal_columns_refuse_before_coefficient_collection():
    # u_i and u_j represented by one column require exact coefficient merging.
    # Overwriting c-1 with -(c+1) at c=0 would produce 2*p-u<=0, which cuts
    # the exact graph point p=u=1, q=0. Refusal preserves that point.
    point = np.array([1.0, 0.0, 1.0])
    assert 2 * point[0] - point[2] > 0
    assert supports([(0, 1, 1, 2, None, 2)], point) == []


def _two_scale_model():
    import discopt.modeling as dm
    from discopt import Model

    model = Model()
    x = model.continuous("x", lb=0.9, ub=1.1)
    y = model.continuous("y", lb=0.9, ub=1.1)
    angle = model.continuous("angle", lb=-0.26, ub=0.26)
    model.minimize(x * y * dm.cos(angle))
    model.subject_to(x * y * dm.sin(angle) >= -0.5)
    return model


@pytest.mark.parametrize("replacement_safe", [0.1, None])
def test_node_retains_the_strongest_safe_certificate(monkeypatch, replacement_safe):
    """A better vertex is insufficient when the native safe bound deteriorates."""
    from discopt._relax.mccormick_lp import MccormickLPRelaxer
    from discopt._relax.milp_relaxation import MilpRelaxationModel, MilpRelaxationResult

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    model = _two_scale_model()
    calls = []

    def numerical_result(lp, **kwargs):
        point = np.zeros(len(lp._c))
        point[:3] = [1.0, 1.0, 0.0]
        for p, q, sg, u, sign, v, *tail in lp._polar_specs:
            point[p], point[q], point[u], point[v] = 2.0, 3.0, 1.0, 1.0
        initial = not calls
        calls.append(True)
        return MilpRelaxationResult(
            status="optimal",
            objective=1.0 if initial else 2.0,
            bound=1.0 if initial else 2.0,
            x=point,
            safe_bound=0.9 if initial else replacement_safe,
        )

    monkeypatch.setattr(MilpRelaxationModel, "solve", numerical_result)
    monkeypatch.setattr(
        "discopt._relax.mccormick_lp._verified_free_column_bound",
        lambda *args: (None, None),
    )

    @scoped
    def solve_model(model):
        relaxer = MccormickLPRelaxer(model, build_incremental=False)
        result = relaxer.solve_at_node(
            np.array([0.9, 0.9, -0.26]),
            np.array([1.1, 1.1, 0.26]),
            time_limit=2,
            separate=False,
            rigorous_only=True,
        )
        assert result.status == "optimal" and result.lower_bound >= 0.9
        assert np.array_equal(result.x, [1.0, 1.0, 0.0])

    solve_model(model)
    assert len(calls) >= 2


@pytest.mark.parametrize("expired", [False, True])
def test_cold_nodes_after_stop_use_ordinary_certificate_selection(monkeypatch, expired):
    from discopt._relax import polar_pair as pp
    from discopt._relax.mccormick_lp import MccormickLPRelaxer
    from discopt._relax.milp_relaxation import MilpRelaxationModel, MilpRelaxationResult
    from discopt._relax.model_utils import flat_variable_bounds

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    builds = []
    post_bound = 0.49975

    def initial(lp, **kwargs):
        builds.append(hasattr(lp, "_polar_specs"))
        if len(builds) == 2:
            return MilpRelaxationResult(status="numerical")
        x = np.zeros(len(lp._c))
        x[:2] = 1.0
        return MilpRelaxationResult(
            status="optimal", x=x, objective=0.5, bound=0.5, safe_bound=0.5,
            reduced_costs=np.ones_like(x),
        )

    def separated(lp, varmap, res, deadline):
        if res.status != "optimal":
            return res
        x = res.x.copy()
        x[0] = 0.95
        return MilpRelaxationResult(
            status="optimal", x=x, objective=0.5, bound=0.5, safe_bound=post_bound,
        )

    monkeypatch.setattr(MilpRelaxationModel, "solve", initial)

    @scoped
    def check(model):
        nonlocal post_bound
        relaxer = MccormickLPRelaxer(model, build_incremental=False)
        monkeypatch.setattr(relaxer, "_separate_rlt", separated)
        node = functools.partial(
            relaxer.solve_at_node, *flat_variable_bounds(model),
            rigorous_only=True, want_marginals=True, skip_pool_separators=True,
        )
        # A participating LP keeps the stronger pre-cut certificate.
        first = node()
        assert first.lower_bound == 0.5 and first.x[0] == 1.0
        retry = node(time_limit=0.0 if expired else None)
        assert pp.STATE.get().stopped
        if expired:
            assert retry.lower_bound is None and len(builds) == 2
        else:
            assert retry.lower_bound == post_bound and retry.x[0] == 0.95
        later = node()
        assert later.lower_bound == post_bound and later.x[0] == 0.95
        # The DBBT side channel always uses the original reduced-cost pair.
        assert later.safe_bound == 0.5 and np.array_equal(later.reduced_costs, np.ones(3))
        post_bound = None
        fallback = node()
        assert fallback.lower_bound == 0.5 and fallback.x[0] == 1.0
        assert builds == [True, True] + [False] * (2 if expired else 3)

    check(_two_scale_model())


def _polar_node_solves(monkeypatch, *, earlier_rows, adds_rows, time_limit=5.0, solve_deadline=None):
    """Solve one node of a polar-pair solve whose first LP gives no bound.

    Returns the result, the state and, per LP solve, the feature's switch and
    the rows that solve added.
    """
    from discopt._relax import polar_pair as pp
    from discopt._relax.mccormick_lp import MccormickLPRelaxer, MccormickLPResult

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    state = pp.State(_matched_model(), ())
    state.build_rows = earlier_rows
    results = [MccormickLPResult(status="uncertified"),
               MccormickLPResult(status="optimal", lower_bound=0.5)]
    calls = []

    def checked(self, lb, ub, limit, **kwargs):
        active = pp.ACTIVE.get()
        added = 3 if active and adds_rows and not state.spent() else 0
        state.build_rows += added
        calls.append((active, added, limit))
        kwargs["out_cuts"].append("cut")
        return results[len(calls) - 1]

    monkeypatch.setattr(MccormickLPRelaxer, "_solve_at_node_checked", checked)
    relaxer = object.__new__(MccormickLPRelaxer)
    relaxer._rigorous_only = False
    cuts = []
    token, stoken = pp.ACTIVE.set(True), pp.STATE.set(state)
    try:
        res = relaxer.solve_at_node(np.zeros(2), np.ones(2), time_limit, out_cuts=cuts,
                                    solve_deadline=solve_deadline)
    finally:
        pp.STATE.reset(stoken)
        pp.ACTIVE.reset(token)
    return res, state, calls, cuts


def test_unbounded_node_that_added_rows_is_solved_again_without_the_feature(monkeypatch):
    res, state, calls, cuts = _polar_node_solves(monkeypatch, earlier_rows=0, adds_rows=True)
    # The second solve runs with the feature off, adds no rows and has fresh cuts.
    assert [(active, added) for active, added, _ in calls] == [(True, 3), (False, 0)]
    assert 0.0 < calls[1][2] <= 5.0 and cuts == ["cut"]
    assert res.lower_bound == 0.5 and state.stopped and state.spent()


def test_unbounded_node_without_new_rows_keeps_the_feature(monkeypatch):
    # Rows built at an earlier node do not stop the feature at a node that added none.
    res, state, calls, _ = _polar_node_solves(monkeypatch, earlier_rows=4, adds_rows=False)
    assert len(calls) == 1 and res.status == "uncertified" and not state.stopped


@pytest.mark.parametrize("spent", ["time_limit", "solve_deadline"])
def test_unbounded_node_with_its_time_spent_is_not_solved_again(monkeypatch, spent):
    import time

    limits = {"time_limit": 0.0} if spent == "time_limit" else {
        "solve_deadline": time.perf_counter() - 1.0}
    res, state, calls, _ = _polar_node_solves(monkeypatch, earlier_rows=0, adds_rows=True, **limits)
    assert len(calls) == 1 and res.status == "uncertified" and state.stopped


def test_build_reuses_recognition_without_expression_roundtrips(monkeypatch):
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import CanonicalDAG
    from discopt._relax.uniform_relax import build_uniform_relaxation

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    model = Model()
    x = model.continuous("x", lb=0.9, ub=1.1)
    y = model.continuous("y", lb=0.9, ub=1.1)
    a = model.continuous("a", lb=-0.2, ub=0.2)
    model.minimize(x * (2 * dm.cos(a) + 3 * dm.sin(a)))
    original_build = pp.build
    plans = []

    def build(ctx, dag):
        # Only the new feature is forbidden from using the quadratic roundtrip.
        with monkeypatch.context() as patch:
            patch.setattr(
                CanonicalDAG, "cnode_of", lambda *args: pytest.fail("DAG rescan")
            )
            original_build(ctx, dag)
        state = pp.STATE.get()
        plans.append((id(state.plans[id(dag)]), state.recognition_work))

    monkeypatch.setattr(pp, "build", build)

    @scoped
    def solve_model(model):
        build_uniform_relaxation(model)
        build_uniform_relaxation(model)

    solve_model(model)
    assert plans[0] == plans[1]


def test_canonical_work_budget_is_deterministic():
    from discopt import Model
    from discopt._relax.canonical_expr import canonicalize, RelaxationBuildAborted

    model = Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize((x + 1) * (x + 2))
    for _ in range(2):
        with pytest.raises(RelaxationBuildAborted):
            canonicalize(model, max_work=1)
        assert canonicalize(model, max_work=1000).objective is not None


def _matched_model():
    import discopt.modeling as dm
    from discopt import Model

    model = Model()
    r = model.continuous("radius", lb=0, ub=2)
    a = model.continuous("angle", lb=-1, ub=1)
    model.minimize(r * dm.cos(a))
    model.subject_to(r * dm.sin(a) >= -0.5)
    return model


def test_exhausted_native_plan_is_charged_and_not_retried(monkeypatch):
    """Exercise the actual 16300-pair reservation boundary, not a fake limit."""
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import canonicalize, RelaxationBuildAborted
    from discopt.solver import _scoped_deep_recursion

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    model = Model()
    r = model.continuous("radius", lb=0, ub=2)
    for k in range(16300):
        a = model.continuous(f"angle{k}", lb=-1, ub=1)
        model.subject_to(r * dm.cos(a) >= -0.5)
        model.subject_to(r * dm.sin(a) >= -0.5)
    model.minimize(r)

    def solve(model):
        # Exercise plan reservation directly: this deliberately large synthetic
        # model now exceeds the earlier admission copy budget.
        dag = _scoped_deep_recursion(canonicalize)(model)
        work = [pp.MAX_VISITS]
        list(pp.recognitions(dag, work))
        from discopt._relax.model_utils import flat_variable_bounds
        lb, ub = flat_variable_bounds(model)
        state = pp.State(model, tuple(zip(lb, ub)), recognition_work=pp.MAX_VISITS - work[0])
        before = state.recognition_work
        with pytest.raises(RelaxationBuildAborted):
            pp.prepare(dag, state)
        assert before < state.recognition_work == pp.MAX_VISITS
        assert state.plans[id(dag)].dag is dag
        assert isinstance(state.plans[id(dag)], pp.RefusedPlan)
        interned = len(dag._intern)
        from discopt._relax.canonical_expr import _Canonicalizer

        monkeypatch.setattr(
            _Canonicalizer, "_mk", lambda *a: pytest.fail("retried interning")
        )
        monkeypatch.setattr(
            pp, "recognitions", lambda *a: pytest.fail("retried recognition")
        )
        with pytest.raises(RelaxationBuildAborted):
            pp.prepare(dag, state)
        assert len(dag._intern) == interned
        assert state.recognition_work == pp.MAX_VISITS
        # A different DAG is declined before even accessing its nodes.
        with pytest.raises(RelaxationBuildAborted):
            pp.prepare(object(), state)

    solve(model)


def test_recognition_refusal_is_cached_before_final_reservation(monkeypatch):
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import canonicalize, RelaxationBuildAborted

    model = _matched_model()
    dag = canonicalize(model)
    state = pp.State(
        model, ((0.0, 2.0), (-1.0, 1.0)), recognition_work=pp.MAX_VISITS - 2
    )
    with pytest.raises(RelaxationBuildAborted):
        pp.prepare(dag, state)
    assert state.recognition_work == pp.MAX_VISITS
    assert isinstance(state.plans[id(dag)], pp.RefusedPlan)
    monkeypatch.setattr(pp, "recognitions", lambda *a: pytest.fail("retried scan"))
    with pytest.raises(RelaxationBuildAborted):
        pp.prepare(dag, state)


def test_term_refusal_charges_work_and_pins_the_dag(monkeypatch):
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import canonicalize, RelaxationBuildAborted

    model = _matched_model()
    dag = canonicalize(model)
    state = pp.State(model, ((0.0, 2.0), (-1.0, 1.0)))
    monkeypatch.setattr(pp, "MAX_TERMS", 1)
    with pytest.raises(RelaxationBuildAborted):
        pp.prepare(dag, state)
    used = state.recognition_work
    assert 0 < used < pp.MAX_VISITS
    assert state.plans[id(dag)].dag is dag
    monkeypatch.setattr(pp, "recognitions", lambda *a: pytest.fail("retried scan"))
    with pytest.raises(RelaxationBuildAborted):
        pp.prepare(dag, state)
    assert state.recognition_work == used


@pytest.mark.parametrize("admitted", [True, False])
@pytest.mark.parametrize("call", ["keyword", "positional", "default", "spent"])
def test_only_admitted_gate_changes_the_solve_budget(monkeypatch, admitted, call):
    from discopt._relax import polar_pair as pp

    model = _matched_model()
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    clock = [10.0]
    monkeypatch.setattr(pp.time, "perf_counter", lambda: clock[0])
    original = pp.prefilter

    def timed_gate(model):
        clock[0] += 5.0
        return original(model) if admitted else False

    monkeypatch.setattr(pp, "prefilter", timed_gate)

    def solve_model(model, time_limit=60.0):
        start = pp.solve_clock_start(model, "solve_model")
        return max(0.0, time_limit - (clock[0] - start))

    @scoped
    def solve(model, time_limit=60.0):
        start = pp.solve_clock_start(model, "solve")
        assert time_limit == (2.0 if call == "spent" else 60.0)
        # The owner's clock includes the gate. STATE/BLOCKED inheritance avoids
        # a second gate; the nested owner receives the remaining budget once.
        remaining = max(0.0, time_limit - (clock[0] - start))
        return solve_model(model, time_limit=remaining)

    invoke = solve
    if call == "keyword":
        result = invoke(model, time_limit=60.0)
    elif call == "positional":
        result = invoke(model, 60.0)
    elif call == "spent":
        result = invoke(model, time_limit=2.0)
    else:
        result = invoke(model)
    assert result == ((0.0 if call == "spent" else 55.0) if admitted
                      else (2.0 if call == "spent" else 60.0))
    assert clock[0] == 15.0
    assert pp.ENTRY_CLOCK.get() is None


def test_feature_marker_matches_protocol(monkeypatch, capsys):
    import re
    from discopt._relax import polar_pair as pp

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")

    @scoped
    def solve_model(model):
        pp.STATE.get().applicable = pp.STATE.get().acted = True

    solve_model(_matched_model())
    lines = capsys.readouterr().err.splitlines()
    feature = [s for s in lines if s.startswith("[feature]")]
    assert len(feature) == 1
    assert re.fullmatch(
        r"\[feature\] name=polarpair applicable=1 acted=1 seconds=\d+\.\d+", feature[0]
    )
    assert any(s.startswith("[polarpair] build_rows=") for s in lines)


def test_feature_marker_with_benchmark_parser(monkeypatch, capsys):
    """Optional cross-repository contract; local campaign sets this explicit path."""
    import importlib.util
    import os
    import sys
    from pathlib import Path
    from discopt._relax import polar_pair as pp

    parser_path = os.environ.get("MINLP_BENCH_PARSER")
    if not parser_path:
        pytest.skip("set MINLP_BENCH_PARSER to minlp-bench/bench.py for integration")
    monkeypatch.syspath_prepend(str(Path(parser_path).parent))
    spec = importlib.util.spec_from_file_location("polar_bench_parser", parser_path)
    bench = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, bench)
    spec.loader.exec_module(bench)
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")

    @scoped
    def solve_model(model):
        pp.STATE.get().applicable = pp.STATE.get().acted = True

    solve_model(_matched_model())
    output = capsys.readouterr().err
    parsed = bench.parse_features(output)
    assert parsed["polarpair"]["applicable"] == 1
    assert parsed["polarpair"]["acted"] == 1
    assert parsed["polarpair"]["seconds"] >= 0
    monkeypatch.setattr(pp, "prefilter", lambda model: False)
    solve_model(_matched_model())
    refused = bench.parse_features(capsys.readouterr().err)["polarpair"]
    assert refused["applicable"] == refused["acted"] == 0
    assert refused["seconds"] >= 0


def test_snapshot_reservation_refuses_before_copying_nodes():
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import RelaxationBuildAborted

    class Dag:
        _intern = {0: None, 1: None, 2: None}

        @property
        def nodes(self):
            pytest.fail("copied an unaffordable intern snapshot")

    model = _matched_model()
    state = pp.State(
        model, ((0.0, 2.0), (-1.0, 1.0)), recognition_work=pp.MAX_VISITS - 2
    )
    dag = Dag()
    with pytest.raises(RelaxationBuildAborted):
        pp.prepare(dag, state)
    assert state.recognition_work == pp.MAX_VISITS
    assert state.plans[id(dag)].dag is dag
    with pytest.raises(RelaxationBuildAborted):
        pp.prepare(dag, state)


@pytest.mark.parametrize(
    "enabled,gate_seconds,setup_seconds",
    [(True, 0.5, 0.0), (True, 0.5, 0.25), (True, 5.0, 0.0),
     (True, 5.0, 0.25), (False, 0.5, 0.25)],
)
def test_refused_gate_keeps_switch_off_convex_kernel_budgets(
    monkeypatch, enabled, gate_seconds, setup_seconds
):
    """Run the actual spec builder, route probe and native convex tree.

    The model has no polar pair. Simulate a slow gate and kernel setup to
    expose any deadline that would change its ordinary native-tree budget.
    """
    import discopt.modeling as dm
    import discopt.solver as solver
    from discopt import Model
    from discopt._relax import polar_pair as pp
    from discopt.solvers import _convex_kernel as ck

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    monkeypatch.setenv("DISCOPT_CONVEX_KERNEL", "1")
    monkeypatch.setenv("DISCOPT_CONVEX_KERNEL_RESERVE_FRAC", "0")
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", str(int(enabled)))
    monkeypatch.setenv("DISCOPT_POLAR_SHARING", str(int(enabled)))
    model = Model()
    x = model.continuous("x", lb=0, ub=10)
    k = model.integer("k", lb=0, ub=3)
    model.subject_to(k <= x)
    model.subject_to(dm.exp(x) <= 5)
    model.maximize(x + k)
    clock = [10.0]
    requested = 2.0
    monkeypatch.setattr(pp.time, "perf_counter", lambda: clock[0])
    native_gate = pp.prefilter
    native_spec = ck.build_convex_spec
    native_probe = solver._convex_route_preempts_kernel
    native_tree = ck.solve_convex_tree
    calls = {"gate": 0, "spec": 0, "probe": [], "tree": []}

    def gate(model):
        calls["gate"] += 1
        clock[0] += gate_seconds
        return native_gate(model)

    def spec(model):
        calls["spec"] += 1
        result = native_spec(model)
        assert result is not None
        clock[0] += setup_seconds
        return result

    def probe(model, options, time_limit):
        calls["probe"].append(time_limit)
        assert time_limit == requested
        assert pp.current_deadline() is None and not pp.ACTIVE.get()
        reason = native_probe(model, options, time_limit=time_limit)
        assert reason is None
        clock[0] += setup_seconds
        return reason

    def tree(spec, **kwargs):
        budget = kwargs["time_limit_s"]
        calls["tree"].append(budget)
        assert budget == requested
        assert pp.current_deadline() is None and not pp.ACTIVE.get()
        result = native_tree(spec, **kwargs)
        clock[0] += budget
        return result

    monkeypatch.setattr(pp, "prefilter", gate)
    monkeypatch.setattr(ck, "build_convex_spec", spec)
    monkeypatch.setattr(solver, "_convex_route_preempts_kernel", probe)
    monkeypatch.setattr(ck, "solve_convex_tree", tree)
    result = model.solve(time_limit=requested, threads=1, deterministic=True)
    assert calls["gate"] == int(enabled)
    assert calls["spec"] == len(calls["probe"]) == len(calls["tree"]) == 1
    assert calls["tree"] == [requested]
    assert result.status == "optimal"
    assert clock[0] == 10.0 + (gate_seconds if enabled else 0) + 2 * setup_seconds + requested
    assert pp.ENTRY_CLOCK.get() is None and pp.STATE.get() is None
    assert not pp.BLOCKED.get()


@pytest.mark.parametrize("enabled", [False, True])
def test_refused_streaming_keeps_switch_off_budget(monkeypatch, enabled):
    from discopt import Model
    from discopt._relax import polar_pair as pp

    for name in ("DISCOPT_POLAR_PAIR_CONES", "DISCOPT_POLAR_SHARING"):
        monkeypatch.setenv(name, str(int(enabled)))
    clock = [10.0]
    monkeypatch.setattr(pp.time, "perf_counter", lambda: clock[0])
    native_gate = pp.prefilter
    calls = []

    def gate(model):
        clock[0] += 3.0
        return native_gate(model)

    def stream(model, **kwargs):
        calls.append(kwargs["time_limit"])
        return iter(())

    monkeypatch.setattr(pp, "prefilter", gate)
    monkeypatch.setattr(Model, "_solve_streaming", stream)
    model = Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x)
    assert list(model.solve(time_limit=10.0, stream=True)) == []
    assert calls == [10.0]


@pytest.mark.parametrize("route", ["direct", "gurobi"])
@pytest.mark.parametrize("requested", [2.0, 10.0])
def test_refused_explicit_routes_keep_switch_off_budget(monkeypatch, route, requested):
    from discopt import Model
    import discopt.solver as solver
    from discopt.modeling.core import SolveResult
    from discopt._relax import polar_pair as pp
    from discopt.solvers import LPResult, SolveStatus, direct, gurobi

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    clock = [10.0]
    monkeypatch.setattr(pp.time, "perf_counter", lambda: clock[0])
    native_gate = pp.prefilter
    calls = []

    def gate(model):
        clock[0] += 3.0
        return native_gate(model)

    def backend(*args, **kwargs):
        calls.append(kwargs["time_limit"])
        if route == "gurobi":
            return LPResult(status=SolveStatus.TIME_LIMIT)
        return SolveResult(status="time_limit")

    monkeypatch.setattr(pp, "prefilter", gate)
    monkeypatch.setattr(direct, "solve_direct", backend)
    monkeypatch.setattr(gurobi, "solve_lp", backend)
    model = Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x)
    result = model.solve(time_limit=requested, solver=route)
    assert result.status == "time_limit"
    assert calls == [requested]
    assert pp.ENTRY_CLOCK.get() is None and pp.STATE.get() is None
    assert not pp.BLOCKED.get()


def test_refused_lp_keeps_switch_off_certificate_deadline(monkeypatch):
    """A refused LP keeps the ordinary backend and exact-certificate budgets."""
    from discopt import Model
    import discopt.solver as solver
    from discopt._relax import polar_pair as pp
    from discopt.solvers import lp_simplex

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    model = Model()
    x = model.continuous("x", lb=-1e20, ub=1e20)
    u = model.continuous("u", lb=-1e20, ub=1e20)
    v = model.continuous("v", lb=-1e20, ub=1e20)
    model.subject_to(x + u == 1)
    model.subject_to(u + v == 2)
    model.minimize(x + 2 * u + v)  # identically 3 on the feasible set
    clock = [10.0]
    monkeypatch.setattr(pp.time, "perf_counter", lambda: clock[0])
    native_gate = pp.prefilter
    native_lp = lp_simplex.solve_lp
    native_certificate = solver._native_lp_ns_certificate
    calls = {"backend": [], "certificate": []}

    def gate(model):
        clock[0] += 3.0
        return native_gate(model)

    def backend(**kwargs):
        calls["backend"].append(kwargs["time_limit"])
        assert pp.current_deadline() is None
        assert kwargs["time_limit"] == 10.0
        result = native_lp(**kwargs)
        assert np.allclose(result.dual_values, [1.0, 1.0])
        # Exercise exact dual correction; primal point/objective stay native.
        result.dual_values[0] += 1e-8
        clock[0] += 4.5
        return result

    def certificate(*args):
        calls["certificate"].append((clock[0], args[-1]))
        assert args[-1] == 23.0
        assert pp.remaining_time_limit(None, args[-1]) == 5.5
        return native_certificate(*args)

    monkeypatch.setattr(pp, "prefilter", gate)
    monkeypatch.setattr(lp_simplex, "solve_lp", backend)
    monkeypatch.setattr(solver, "_native_lp_ns_certificate", certificate)
    options = dict(time_limit=10, threads=1, deterministic=True,
                   milp_backend="native", skip_convex_check=True)
    result = model.solve(**options)
    assert calls == {"backend": [10.0], "certificate": [(17.5, 23.0)]}
    assert result.status == "optimal" and result.gap_certified
    assert result.objective == pytest.approx(3.0)
    assert result.bound == pytest.approx(3.0)
    assert pp.current_deadline() is None
    assert pp.ENTRY_CLOCK.get() is None and pp.STATE.get() is None
    assert not pp.BLOCKED.get()


@pytest.mark.parametrize("reason", ["prefilter", "canonical_budget", "matching_budget", "term_cap", "mismatch"])
def test_refused_public_recognition_preserves_count_cache_and_budget(monkeypatch, reason):
    """Cold counts remain ordinary preprocessing, even after a refused public gate."""
    import discopt.modeling as dm
    import discopt.solver as solver
    from discopt import Model
    from discopt.modeling.core import SolveResult
    from discopt._relax import polar_pair as pp, factorable_reform as fr, canonical_expr as ce

    monkeypatch.setenv("DISCOPT_CONVEX_KERNEL", "0")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    monkeypatch.setattr(fr, "_ROOT_COUNT_CACHE", ((), {}))
    clock = [10.0]
    monkeypatch.setattr(pp.time, "perf_counter", lambda: clock[0])
    native_count, native_canon, native_rec = fr._expr_node_count, ce.canonicalize, pp.recognitions
    grants, gate_counts = [], []

    def count(*args, **kwargs):
        clock[0] += 1.0
        if not pp.BLOCKED.get() and pp.enabled():
            gate_counts.append(1)
        return native_count(*args, **kwargs)

    def backend(model, **kwargs):
        assert pp.ENTRY_CLOCK.get() is pp.DEADLINE.get() is pp.STATE.get() is None
        assert not pp.ACTIVE.get()
        grants.append(kwargs["time_limit"])
        return SolveResult(status="time_limit")

    def canon(model, **kwargs):
        if reason == "canonical_budget" and not pp.BLOCKED.get():
            kwargs["max_work"] = 1
        return native_canon(model, **kwargs)

    monkeypatch.setattr(fr, "_expr_node_count", count)
    monkeypatch.setattr(solver, "solve_model", backend)
    monkeypatch.setattr(ce, "canonicalize", canon)
    monkeypatch.setattr(pp, "recognitions", lambda dag, work: native_rec(
        dag, [1] if reason == "matching_budget" else work))
    if reason == "prefilter":
        monkeypatch.setattr(pp, "prefilter", lambda model: False)
    if reason == "term_cap":
        monkeypatch.setattr(pp, "MAX_TERMS", 1)

    def model():
        m = Model()
        r = m.continuous("r", lb=-1, ub=1)
        a = m.continuous("a", lb=-1, ub=1)
        m.minimize(r * dm.cos(a))
        m.subject_to(r * dm.sin(a) >= -2)
        return m

    # Keep an unrelated model's cache warm while recognition runs; it must
    # neither evict that cache nor leave the refused model warm for later solves.
    warm = model()
    fr._max_expr_node_count(warm)
    prior = fr._ROOT_COUNT_CACHE
    gate_counts.clear()
    for enabled in (False, True):
        for name in ("DISCOPT_POLAR_PAIR_CONES", "DISCOPT_POLAR_SHARING", "DISCOPT_POLAR_PAIR_PERSPECTIVE"):
            monkeypatch.setenv(name, str(int(enabled)))
        m = model()
        m.solve(time_limit=10, threads=1, deterministic=True)
        assert grants[-1] == 8.0
        # Recognition of another model cannot evict the counts that this solve
        # needs again. The subsequent off solve must still get its warm grant.
        before = fr._ROOT_COUNT_CACHE

        @scoped
        def solve(model):
            assert fr._ROOT_COUNT_CACHE is before
            return not pp.ACTIVE.get()

        solve(model())
        assert fr._ROOT_COUNT_CACHE is before
        monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "0")
        monkeypatch.setenv("DISCOPT_POLAR_SHARING", "0")
        monkeypatch.setenv("DISCOPT_POLAR_PAIR_PERSPECTIVE", "0")
        m.solve(time_limit=10, threads=1, deterministic=True)
    assert prior[0]  # the control began with a real populated cache
    assert grants == [8.0, 10.0, 8.0, 10.0]
    assert not gate_counts  # recognition never computes expanded tree counts
    assert not pp.BLOCKED.get()


@pytest.mark.parametrize("kind", ["disjunction", "indicator", "logical"])
def test_unsupported_original_constraint_refuses_before_canonicalization(monkeypatch, kind):
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax import polar_pair as pp, canonical_expr as ce

    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    native_canon = ce.canonicalize

    def canon(*args, **kwargs):
        if pp.enabled() and not pp.BLOCKED.get():
            pytest.fail("unsupported original rows reached polar canonicalization")
        return native_canon(*args, **kwargs)

    monkeypatch.setattr(ce, "canonicalize", canon)
    results = []
    for enabled in (False, True):
        for name in ("DISCOPT_POLAR_PAIR_CONES", "DISCOPT_POLAR_SHARING", "DISCOPT_POLAR_PAIR_PERSPECTIVE"):
            monkeypatch.setenv(name, str(int(enabled)))
        m = Model()
        x = m.continuous("x", lb=0, ub=1)
        m.minimize(x)
        m.subject_to(dm.sin(x) >= -2)
        m.subject_to(dm.cos(x) >= -2)
        if kind == "disjunction":
            m.either_or([[x >= 0], [x <= 1]])
        elif kind == "indicator":
            m.if_then(m.binary("z"), [x >= 0])
        else:
            b = m.boolean("b")
            m.logical(b | ~b)
        r = m.solve(time_limit=10, threads=1, deterministic=True, max_nodes=1)
        results.append((r.status, r.objective, r.bound, r.node_count, r.root_bound,
                        r.algorithm_route, r.gap_certified))
    assert results[0][0] == "optimal"
    assert results[0] == results[1]
    assert not pp.BLOCKED.get()


@pytest.mark.parametrize("phase", ["prefilter", "canonicalize", "recognitions", "flat_variable_bounds", "binary_indices"])
def test_unexpected_gate_error_refuses_but_ordinary_error_propagates(monkeypatch, phase):
    from discopt._relax import polar_pair as pp, canonical_expr as ce, model_utils

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    owner = ce if phase == "canonicalize" else model_utils if phase == "flat_variable_bounds" else pp

    def broken(*args, **kwargs):
        raise RuntimeError("gate failure")

    monkeypatch.setattr(owner, phase, broken)
    calls = []

    @scoped
    def solve(model):
        calls.append(model)
        assert pp.BLOCKED.get() and not pp.ACTIVE.get()
        assert pp.ENTRY_CLOCK.get() is pp.DEADLINE.get() is pp.STATE.get() is None
        return "ordinary"

    m = _matched_model()
    assert solve(m) == "ordinary"

    @scoped
    def solve_model(model):
        calls.append(model)
        raise ValueError("ordinary failure")

    with pytest.raises(ValueError, match="ordinary failure"):
        solve_model(m)
    assert calls == [m, m]
    assert not pp.BLOCKED.get()


def test_declined_solve_releases_recognition_dag(monkeypatch):
    import gc
    import weakref
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax import polar_pair as pp, canonical_expr as ce

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    native = ce.canonicalize
    dags = []

    def canon(*args, **kwargs):
        dag = native(*args, **kwargs)
        dags.append(weakref.ref(dag))
        return dag

    monkeypatch.setattr(ce, "canonicalize", canon)
    m = Model()
    r = m.continuous("r", lb=-1, ub=1)
    a = m.continuous("a", lb=-1, ub=1)
    m.minimize(r * dm.cos(a))
    m.subject_to(r * dm.sin(a) >= -2)

    @scoped
    def solve(model):
        gc.collect()
        assert dags and all(ref() is None for ref in dags)
        assert pp.BLOCKED.get() and not pp.ACTIVE.get()

    solve(m)


@pytest.mark.parametrize("vector", [False, True])
def test_recognition_leaves_model_local_caches_unchanged(monkeypatch, vector):
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax import polar_pair as pp

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    m = Model()
    r = m.continuous("r", shape=(2,) if vector else (), lb=-1, ub=1)
    a = m.continuous("a", shape=(2,) if vector else (), lb=-1, ub=1)
    p, q = r * dm.cos(a), r * dm.sin(a)
    m.minimize(dm.sum(p) if vector else p)
    m.subject_to(q >= -2)
    roots = m._expressions_children_first()
    missing = object()

    def snapshot():
        return (getattr(m, "_flat_var_offsets_cache", missing),
                tuple((id(n), getattr(n, "_scalarize_shape", missing)) for n in roots),
                tuple(tuple((k, id(v)) for k, v in var._elem_cache.items()) for var in m._variables))

    before = snapshot()

    @scoped
    def solve(model):
        assert not pp.ACTIVE.get() and pp.BLOCKED.get()
        assert snapshot() == before

    # Refusal must leave both cold memos and any later warm memos intact.
    solve(m)
    from discopt._relax.canonical_expr import canonicalize
    canonicalize(m)
    before = snapshot()
    solve(m)


@pytest.mark.parametrize("rows", [1000, 3000000])
def test_builder_rows_refuse_without_copy_or_replay(monkeypatch, rows):
    """Bulk rows do not count as DAG nodes, but must never escape the gate cap."""
    import scipy.sparse as sp
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax import polar_pair as pp

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    m = Model()
    r = m.continuous("r", shape=(1,), lb=-1, ub=1)
    a = m.continuous("a", lb=-1, ub=1)
    m.minimize(r[0] * dm.cos(a))
    m.subject_to(r[0] * dm.sin(a) >= -2)
    m.add_linear_constraints(sp.csr_matrix(np.ones((rows, 1))), r, "<=", 1)
    assert len(m._expressions_children_first()) == 9 and not pp.prefilter(m)
    copied = []
    replayed = []
    native_clone, native_replay = Model.clone, Model._replay_builder

    def clone(model):
        copied.append(sum(A.shape[0] for A, *_ in model._builder_linear_blocks))
        return native_clone(model)

    def replay(model):
        replayed.append(sum(A.shape[0] for A, *_ in model._builder_linear_blocks))
        return native_replay(model)

    monkeypatch.setattr(Model, "clone", clone)
    monkeypatch.setattr(Model, "_replay_builder", replay)

    @scoped
    def solve(model):
        assert pp.BLOCKED.get() and not pp.ACTIVE.get()
        return "ordinary"

    assert solve(m) == "ordinary"
    assert copied == replayed == []


@pytest.mark.parametrize("payload", ["array", "container", "tuple_dag", "custom"])
def test_recognition_ignores_unrelated_model_metadata(monkeypatch, payload):
    from discopt import Model
    from discopt._relax import polar_pair as pp

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    m = _matched_model()

    class Custom:
        def __deepcopy__(self, memo):
            pytest.fail("unknown copy protocol ran")

    m.extra = (np.zeros(pp.MAX_VISITS, dtype=np.uint8) if payload == "array" else
               [None] * pp.MAX_VISITS if payload == "container" else Custom())
    if payload == "tuple_dag":
        m.extra = (None, None)
        for _ in range(21):
            m.extra = (m.extra, m.extra)
    copies = []
    monkeypatch.setattr(Model, "clone", lambda model: copies.append(model))

    state = pp.admission(m, gate_start=pp.time.perf_counter())
    assert state is not None
    assert copies == []


@pytest.mark.parametrize("rows", [1000, 200000, 3000000])
def test_prefilter_reserves_duplicate_constraint_roots(monkeypatch, rows):
    """Few nodes cannot hide an arbitrarily long expression-backed row list."""
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax import polar_pair as pp

    m = Model()
    r = m.continuous("r", shape=(1,), lb=-1, ub=1)
    a = m.continuous("a", lb=-1, ub=1)
    m.minimize(r[0] * dm.cos(a))
    m.subject_to(r[0] * dm.sin(a) >= -2)
    m.subject_to([r[0] <= 1] * rows)
    assert m._builder is None and len(m._expressions_children_first()) == 11
    reads = []

    class CountedRows(list):
        def __iter__(self):
            for row in super().__iter__():
                reads.append(None)
                yield row

    m._constraints = CountedRows(m._constraints)
    expected = rows == 1000
    assert bool(pp.prefilter(m)) == expected
    assert len(reads) == (rows + 1 if expected else 0)
    if expected:
        return
    reads.clear()
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    monkeypatch.setattr(Model, "clone", lambda model: pytest.fail("clone ran"))

    @scoped
    def solve(model):
        assert pp.BLOCKED.get() and not pp.ACTIVE.get()
        assert pp.ENTRY_CLOCK.get() is pp.DEADLINE.get() is None
        return "ordinary"

    assert solve(m) == "ordinary" and reads == []


@pytest.mark.parametrize("collection", ["variables", "args", "terms"])
def test_prefilter_reserves_other_raw_collections(monkeypatch, collection):
    from discopt.modeling.core import FunctionCall, SumOverExpression
    from discopt._relax import polar_pair as pp

    m = _matched_model()
    reads = []

    class CountedReferences(list):
        def __iter__(self):
            for item in super().__iter__():
                reads.append(None)
                yield item

    refs = CountedReferences([m._variables[0]] * (pp.MAX_PREFILTER_WORK + 1))
    if collection == "variables":
        m._variables = refs
    elif collection == "args":
        expr = FunctionCall("sin", m._variables[0])
        expr.args = refs
        m.minimize(expr)
    else:
        m.minimize(SumOverExpression(refs))
    assert not pp.prefilter(m)
    assert reads == []


def test_prefilter_shares_allowance_across_roots_and_children(monkeypatch):
    from discopt.modeling.core import SumOverExpression
    from discopt._relax import polar_pair as pp

    m = _matched_model()
    native = pp.prefilter
    # The model passes before adding repeated roots. Each collection alone is
    # affordable, but the combined raw scan must refuse before reading terms.
    assert native(m)
    terms = [m._objective.expression] * 12
    m.minimize(SumOverExpression(terms))
    m._constraints *= 12
    monkeypatch.setattr(pp, "MAX_PREFILTER_WORK", 25)
    assert not native(m)


def test_recognition_copy_reservation_is_counted(monkeypatch):
    from discopt._relax import polar_pair as pp, canonical_expr as ce

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    m = _matched_model()
    work = pp.prefilter(m).copy_work
    budgets = []
    native = ce.canonicalize

    def canonicalize(model, **kwargs):
        budgets.append(kwargs["max_work"])
        return native(model, **kwargs)

    monkeypatch.setattr(ce, "canonicalize", canonicalize)
    state = pp.admission(m, gate_start=pp.time.perf_counter())
    assert state is not None and state.copy_work == work > 0
    assert budgets == [pp.MAX_VISITS]


def test_foreign_owners_refuse_before_any_clone_walk(monkeypatch):
    """Shared expressions cannot make cloning rescan foreign owner models."""
    import discopt.modeling as dm
    from discopt import Model
    from discopt.modeling.core import SumOverExpression
    from discopt._relax import polar_pair as pp
    import discopt.serialize as ser

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    owners = [Model() for _ in range(160)]
    xs = [m.continuous("x", lb=-1, ub=1) for m in owners]
    e = xs[0]
    for _ in range(18000):
        e = -e
    common = SumOverExpression([e, *xs[1:]])
    for m in owners:
        m.subject_to(common <= 1)
    m = owners[0]
    r = m.continuous("r", lb=-1, ub=1)
    m.minimize(r * dm.cos(xs[0]))
    m.subject_to(r * dm.sin(xs[0]) >= -2)
    assert not pp.prefilter(m)
    reads = 0
    native = ser._children

    def children(node):
        nonlocal reads
        reads += 1
        if reads > pp.MAX_PREFILTER_WORK:
            raise RuntimeError("clone work audit exceeded raw allowance")
        return native(node)

    monkeypatch.setattr(ser, "_children", children)

    @scoped
    def solve(model):
        assert pp.BLOCKED.get() and not pp.ACTIVE.get()
        assert pp.ENTRY_CLOCK.get() is pp.DEADLINE.get() is None
        return "ordinary"

    assert solve(m) == "ordinary"
    assert reads == 0  # refused in the single scalar prefilter


@pytest.mark.parametrize("form", ["row", "sum", "norm", "slice", "contraction"])
def test_array_probe_refuses_without_scalar_expansion(monkeypatch, form):
    import discopt.modeling as dm
    from discopt.modeling.core import SumExpression, FunctionCall
    from discopt._relax import polar_pair as pp, canonical_expr as ce, scalarize as sz

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    m = _matched_model()
    x = m.continuous("x", shape=(2,), lb=-1, ub=1)
    e = x
    for _ in range(21):
        e = e + e
    if form in ("row", "slice"):
        m.subject_to((e[:] if form == "slice" else e) <= 1)
    else:
        m.minimize({"sum": lambda: SumExpression(e),
                    "norm": lambda: FunctionCall("norm2", e),
                    "contraction": lambda: e @ x}[form]())
    # Keep the polar pair in the raw graph even when replacing the objective.
    a, r = m._variables[:2]
    m.subject_to(r * dm.cos(a) >= -2)
    calls, units = 0, 0
    native = ce._Canonicalizer._charge

    def charged(self, amount=1):
        nonlocal calls, units
        calls += 1
        units += amount
        return native(self, amount)

    monkeypatch.setattr(ce._Canonicalizer, "_charge", charged)
    for owner, name in ((sz, "_elem"), (ce, "scalar_elements"),
                        (ce, "scalar_matmul_contraction"), (ce, "static_shape")):
        monkeypatch.setattr(owner, name, lambda *a: pytest.fail("array helper ran"))

    @scoped
    def solve(model):
        assert pp.BLOCKED.get() and not pp.ACTIVE.get()
        assert pp.ENTRY_CLOCK.get() is pp.DEADLINE.get() is None
        return "ordinary"

    assert solve(m) == "ordinary"
    assert calls < 100 and units < 200  # O(raw DAG), zero scalar elements


@pytest.mark.parametrize("depth", [17, 200])
def test_probe_keys_use_dag_ids_with_linear_work(monkeypatch, depth):
    import discopt.modeling as dm
    from discopt._relax import polar_pair as pp, canonical_expr as ce

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    m = _matched_model()
    a, r = m._variables[:2]
    e = a
    for _ in range(depth):
        e = dm.sin(e) + dm.cos(e)
    m.subject_to(e >= -2)
    calls, chars, units, entries = 0, 0, 0, 0
    native_sort, native_charge, native_mk = ce._sort_key, ce._Canonicalizer._charge, ce._Canonicalizer._mk

    def sort(node):
        nonlocal calls, chars
        key = native_sort(node)
        assert len(key) <= 32
        calls += 1
        chars += len(key)
        return key

    def charge(self, amount=1):
        nonlocal units
        units += amount
        return native_charge(self, amount)

    def mk(self, kind, key, children, payload):
        nonlocal entries
        # Intern signatures have bounded depth. Child keys contain no keys.
        pending = [(key, 0)]
        while pending:
            value, level = pending.pop()
            entries += 1
            assert level <= 4
            if type(value) is tuple:
                pending.extend((v, level + 1) for v in value)
        node = native_mk(self, kind, key, children, payload)
        assert len(node.key) == 2
        assert all(type(k) in (str, int, float) for k in node.key)
        return node

    monkeypatch.setattr(ce, "_sort_key", sort)
    monkeypatch.setattr(ce._Canonicalizer, "_charge", charge)
    monkeypatch.setattr(ce._Canonicalizer, "_mk", mk)
    # A matched positive model proves this exercises the full probe, rather
    # than relying on a swallowed audit exception to get a refusal.
    assert pp.admission(m, gate_start=pp.time.perf_counter()) is not None
    assert calls <= 4 * depth + 30
    assert chars <= 32 * calls
    assert units <= 100 * depth + 300
    assert entries <= 100 * depth + 300


def test_probe_hash_collisions_spend_the_canonical_budget(monkeypatch):
    from discopt._relax import canonical_expr as ce

    monkeypatch.setattr(ce._ProbeKey, "__hash__", lambda self: 0)
    budget = [500]
    canon = ce._Canonicalizer(_matched_model(), work_budget=budget, scalar_probe=True)
    with pytest.raises(ce.RelaxationBuildAborted):
        for i in range(500):
            canon._var(i)
    # A collision storm must stop inside the lookup, before building 500 nodes.
    assert len(canon._intern) < 50 and budget[0] < 0


def test_prefilter_refuses_hidden_expression_record_metadata():
    import discopt.modeling as dm
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import RelaxationBuildAborted

    m = _matched_model()
    m._objective.expression.extra = dm.sin(m._variables[0])
    with pytest.raises(RelaxationBuildAborted):
        pp.prefilter(m)


def test_recognition_depth_visits_shared_nodes_once(monkeypatch):
    import discopt.modeling as dm
    from discopt._relax import polar_pair as pp
    import discopt.serialize as ser

    m = _matched_model()
    e = m._variables[0]
    for _ in range(200):
        e = dm.sin(e) + dm.cos(e)
    m.subject_to(e >= -2)
    reads = 0
    native = ser._children

    def children(node):
        nonlocal reads
        reads += 1
        return native(node)

    monkeypatch.setattr(ser, "_children", children)
    probe = pp.prefilter(m)
    assert probe.depth == 402
    assert len(probe.records) <= 3 * 200 + 15
    assert reads == 0  # no separate depth or clone discovery walk


def test_recognition_clone_copies_only_charged_records(monkeypatch):
    from discopt import Model
    from discopt._relax import polar_pair as pp

    m = _matched_model()
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    monkeypatch.setattr(Model, "clone", lambda m: pytest.fail("generic clone ran"))
    copied = pp.recognition_clone(m, pp.prefilter(m))
    assert copied is not m
    assert all(v is not old and v.model is copied for v, old in zip(copied._variables, m._variables))
    assert copied._objective.expression is not m._objective.expression
    assert pp.admission(m, gate_start=pp.time.perf_counter()) is not None


def test_budgeted_plan_canonicalizer_keeps_ordinary_content_keys():
    from discopt._relax import canonical_expr as ce

    m = _matched_model()
    ordinary = ce._Canonicalizer(m)
    budgeted = ce._Canonicalizer(m, work_budget=[10000])
    assert ordinary.canon(m._objective.expression).key == budgeted.canon(m._objective.expression).key


def test_scalar_probe_refuses_undeclared_variables_before_error_formatting(monkeypatch):
    from discopt import Model
    from discopt._relax import polar_pair as pp

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    m = _matched_model()
    orphan = m.continuous("orphan" + "x" * 1000000, lb=-1, ub=1)
    m._variables.pop()
    m.subject_to(orphan >= 0)
    native = Model._flat_var_offset

    def offset(model, var):
        if var.name.startswith("orphan"):
            pytest.fail("undeclared variable reached offset error formatting")
        return native(model, var)

    monkeypatch.setattr(Model, "_flat_var_offset", offset)

    @scoped
    def solve(model):
        assert pp.BLOCKED.get() and not pp.ACTIVE.get()
        return "ordinary"

    assert solve(m) == "ordinary"


def test_scaled_product_chain_refuses_before_oversized_rational_multiply(monkeypatch):
    import discopt.modeling as dm
    from discopt import Model
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import RelaxationBuildAborted

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    m = Model()
    a = m.continuous("a", lb=-1, ub=1)
    r = m.continuous("r", lb=-1, ub=1)
    m.minimize(r * dm.cos(a))
    m.subject_to(r * dm.sin(a) >= -2)
    e, trig = r, dm.sin(a)
    for _ in range(400):
        e = trig * (1e-300 * e)
    m.subject_to(e >= -1)
    calls = []
    native = F.__mul__

    def multiply(a, b):
        operands = (a.numerator, a.denominator, b.numerator, b.denominator)
        assert max(v.bit_length() for v in operands) <= pp.MAX_RATIONAL_BITS
        result = native(a, b)
        assert max(result.numerator.bit_length(), result.denominator.bit_length()) <= pp.MAX_RATIONAL_BITS
        calls.append(1)
        return result

    monkeypatch.setattr(F, "__mul__", multiply)
    # Direct admission must report the intended refusal, not swallow an audit
    # assertion as the public optional-gate wrapper would.
    with pytest.raises(RelaxationBuildAborted, match="rational bit budget"):
        pp.admission(m, gate_start=pp.time.perf_counter())
    assert calls


@pytest.mark.parametrize("operation,method", [
    ("_rational_mul", "__mul__"),
    ("_rational_add", "__add__"),
])
@pytest.mark.parametrize("denominator", [False, True])
def test_rational_binary_operations_reserve_intermediate_bits(monkeypatch, operation, method, denominator):
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import RelaxationBuildAborted

    half = pp.MAX_RATIONAL_BITS // 2
    a = F(1, 2**half) if denominator else F(2**half)
    b = F(1, 2**half)
    if operation == "_rational_mul" and not denominator:
        b = a
    # Even cancellation or Fraction's gcd optimization must not be needed to
    # establish the size bound: refuse before entering its arithmetic method.
    monkeypatch.setattr(F, method, lambda *args: pytest.fail("unchecked arithmetic ran"))
    with pytest.raises(RelaxationBuildAborted, match="rational bit budget"):
        getattr(pp, operation)(a, b)


def test_angle_negation_checks_operand_bits(monkeypatch):
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import RelaxationBuildAborted

    a = F(-(2**pp.MAX_RATIONAL_BITS))
    node = object()
    monkeypatch.setattr(pp, "affine", lambda *args: ({0: a}, F(0)))
    monkeypatch.setattr(F, "__neg__", lambda *args: pytest.fail("unchecked negation ran"))
    with pytest.raises(RelaxationBuildAborted, match="rational bit budget"):
        pp.angle(node)


@pytest.mark.parametrize("constant", [False, True])
def test_match_sort_reserves_fraction_cross_products(constant):
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import RelaxationBuildAborted

    a, b = F(2**(pp.MAX_RATIONAL_BITS // 2)), F(1, 2**(pp.MAX_RATIONAL_BITS // 2))
    angles = [(((0, F(1)),), v) if constant else (((0, v),), F(0)) for v in (a, b)]
    hits = [((0,), angle, "sin", 1) for angle in angles]
    with pytest.raises(RelaxationBuildAborted, match="rational bit budget"):
        sorted(hits, key=pp._match_sort_key)


def test_rational_gate_operations_preserve_exact_values_and_order():
    from discopt._relax import polar_pair as pp

    # Near the admitted bit boundary, both signs, equal fractions and all
    # fields in the match key retain the ordinary tuple ordering.
    a, b = F(2**8190 - 1, 2**8190), F(1, 2**8190)
    assert pp._rational_mul(a, b) == a * b
    assert pp._rational_add(a, b) == 1
    assert pp._rational_neg(a) == -a
    angles = [(((i, v),), c) for i in (0, 1) for v in (-a, b, a) for c in (-b, b)]
    hits = [(sc, angle, kind, sign) for sc in ((0,), (1, 2)) for angle in angles
            for kind in ("sin", "cos") for sign in (-1, 1)]
    assert sorted(reversed(hits), key=pp._match_sort_key) == sorted(hits)


@pytest.mark.parametrize("value", [float.fromhex("0x1.fffffffffffffp+1023"),
                                   float.fromhex("0x0.0000000000001p-1022")])
def test_gate_float_to_rational_has_fixed_binary64_size(value):
    from discopt._relax import polar_pair as pp
    from discopt._relax.canonical_expr import CNode

    node = CNode("const", ("const", value), (), value)
    coefficients, constant = pp.affine(node)
    assert not coefficients and constant == F(value)
    assert max(constant.numerator.bit_length(), constant.denominator.bit_length()) <= 1075


def test_budgeted_canonicalize_uses_explicit_probe_keys():
    from discopt._relax.canonical_expr import canonicalize

    m = _matched_model()
    ordinary = canonicalize(m)
    budgeted = canonicalize(m, max_work=10000)
    probe = canonicalize(m, max_work=10000, scalar_probe=True)
    assert ordinary.objective.key == budgeted.objective.key
    assert probe.objective.key != ordinary.objective.key


def test_shallow_probe_accounts_for_deep_caller(monkeypatch):
    import discopt.modeling as dm
    from discopt._relax import polar_pair as pp
    from discopt._relax.convexity import rules

    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    m = _matched_model()
    e = m._variables[0]
    for _ in range(88):
        e = dm.sin(e)
    m.subject_to(e >= -2)
    assert pp.prefilter(m).depth < 100
    native = rules._run_with_deep_recursion
    calls = []
    def run(fn, *, depth_need):
        calls.append(depth_need)
        return native(fn, depth_need=depth_need)
    monkeypatch.setattr(rules, "_run_with_deep_recursion", run)
    def descend(n):
        return descend(n - 1) if n else pp.admission(m, gate_start=pp.time.perf_counter())
    # Earlier solver tests can raise the process recursion limit. Establish
    # the finite headroom this probe needs, then restore the caller's setting.
    import sys
    previous_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(1000)
        assert descend(300) is not None
        assert len(calls) == 1
    finally:
        sys.setrecursionlimit(previous_limit)


def _switched_model(z_lb=0):
    from discopt import Model
    import discopt.modeling as dm

    m = Model()
    x = m.continuous("x", lb=0.9, ub=1.1)
    y = m.continuous("y", lb=0.9, ub=1.1)
    z = m.binary("z") if z_lb == 0 else m.integer("z", lb=z_lb, ub=1)
    a = m.continuous("a", lb=-0.26, ub=0.26)
    m.minimize(z * (x * x - x * y * dm.cos(a)))
    m.subject_to(z * (y * y + x * y * dm.sin(a)) >= -0.1)
    return m


def test_switched_supports_keep_a_slightly_negative_accepted_switch(monkeypatch):
    """The bound check accepts z = -1e-6 for a [0, 1] switch."""
    from discopt._relax.uniform_relax import build_uniform_relaxation
    from discopt.validation.feasibility import check_variable_bounds

    m = _switched_model()
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_PERSPECTIVE", "1")
    rel = build_uniform_relaxation(m)
    assert rel.model._polar_counts["perspective"] == 1
    z, xi, xj = -1e-6, 1.1, 1.1
    assert check_variable_bounds(m, np.array([xi, xj, z, 0.0])).ok
    n = len(rel.model._c)
    switched = [s for s in rel.model._polar_specs if rel.model._bounds[s[3]][0] < 0.5]
    assert len(switched) == 1  # the unswitched squares start at 0.81
    for p, q, sg, u, sign, v, rhs in switched:
        point = np.zeros(n)
        point[[p, q, u, v]] = z * xi * xj, 0.0, z * xi * xi, z * xj * xj
        proposal = np.zeros(n)
        proposal[[p, q, u, v]] = 2.0, 3.0, 1.0, 1.0
        cuts = supports([(p, q, sg, u, sign, v, rhs)], proposal)
        assert cuts
        for row, side in cuts:
            assert sum(F(c) * F(point[j]) for j, c in row.items()) <= F(side)
        # Here both switched squares are the feature's own columns.
        assert rel.model._bounds[u][0] <= point[u] and rel.model._bounds[v][0] <= point[v]


def test_switch_without_a_declared_nonnegative_bound_refuses(monkeypatch):
    """An integer counted as binary only from its current bounds has no proved range."""
    from discopt._relax import polar_pair as pp
    from discopt._relax.uniform_relax import build_uniform_relaxation

    m = _switched_model(z_lb=-1)
    monkeypatch.setattr(pp, "binary_indices", lambda model: {2})
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_CONES", "1")
    monkeypatch.setenv("DISCOPT_POLAR_PAIR_PERSPECTIVE", "1")
    rel = build_uniform_relaxation(m)
    assert rel.model._polar_counts["perspective"] == 0
