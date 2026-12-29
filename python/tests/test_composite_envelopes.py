"""Observable bounds, exact structure refusals, and independent numerical oracles."""

import math
from contextlib import contextmanager
from dataclasses import replace
from decimal import Context, Decimal
from fractions import Fraction as F

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt._relax import composite_envelopes as ce
from discopt._relax.uniform_relax import _get_analysis_cache, build_uniform_relaxation
from discopt.modeling.core import Constant, SolveResult, SumOverExpression
from discopt.solvers import _publication


@pytest.fixture(autouse=True)
def _composite_hooks(monkeypatch):
    """Install the opt-in scope for tests that toggle the switch after import."""
    import discopt.solver as solver
    from discopt import _solve_features as features

    if not features.AVAILABLE[features.COMPOSITE]:
        monkeypatch.setattr(features, "AVAILABLE", {**features.AVAILABLE, features.COMPOSITE: True})
        wrapped = solver._scoped_composite_envelopes(solver.solve_model)
        monkeypatch.setattr(solver, "solve_model", wrapped)


def test_emitted_marker_ends_after_seconds(monkeypatch, capsys):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    with ce.solve_scope():
        state = ce._STATE.get()
        state.applicable = state.acted = True
        state.seconds = .125
    output = capsys.readouterr().out
    prefix = "[feature] name=composite applicable=1 acted=1 seconds="
    assert output.startswith(prefix) and output.endswith("\n")
    seconds = output[len(prefix):-1]
    assert seconds == seconds.strip() and float(seconds) == .125


def test_elementary_enclosures_against_high_precision():
    oracle = Context(prec=100)
    for x in [-700.0, -9.75, -0.01, 0.0, 0.3, 3.0, 700.0]:
        interval = ce.iv(x).exp()
        expected = oracle.exp(Decimal.from_float(x))
        assert interval.lo <= expected <= interval.hi
    for x in [math.nextafter(0.0, 1.0), 1e-120, 0.2, 1.0, 3.0, 1e120]:
        interval = ce.iv(x).log()
        expected = oracle.ln(Decimal.from_float(x))
        assert interval.lo <= expected <= interval.hi
    assert ce.IV(Decimal(-2), Decimal(3)).power(2).floats() == (0.0, 9.0)
    assert ce.IV(Decimal(-2), Decimal(3)).power(3).floats() == (-8.0, 27.0)


def _profile_model():
    m = Model()
    x = m.continuous("x", lb=0, ub=8)
    m.minimize(x * dm.exp(-x))
    return m


def test_scalar_range_and_backtracking():
    m = _profile_model()
    analysis = _get_analysis_cache(m)
    node = analysis.dag.objective
    first = ce.scalar_range(node, [0.0], [8.0], analysis)
    assert first[0] <= 0 and 1 / math.e <= first[1] < 0.369
    child = ce.scalar_range(node, [2.0], [4.0], analysis)
    assert child[0] <= 4 * math.exp(-4) and child[1] >= 2 * math.exp(-2)
    assert child == first
    assert ce.scalar_range(node, [0.0], [8.0], analysis) == first
    analysis.composite.scalar_work = 10_000_000
    assert ce.scalar_range(node, [0.0], [8.0], analysis) == first


def test_real_column_and_linear_link(monkeypatch):
    m = _profile_model()
    expr = m._objective.expression
    y = m.continuous("y", lb=-10, ub=10)
    m.subject_to(y == expr)
    m.maximize(y)
    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "1")
    relaxation = build_uniform_relaxation(m)
    result = relaxation.model.solve(backend="simplex")
    assert result.status == "optimal"
    # This solves for the USER column through its retained row, rather than
    # reading a range off an unrelated private auxiliary.
    assert 1 / math.e - 1e-6 <= -result.bound < 0.369
    assert any(u < 0.369 and u >= 1 / math.e for lower, u in relaxation.model._bounds[2:])


def test_twins_use_ordinary_column_ranges(monkeypatch):
    from discopt.modeling._recentre import recentre
    from discopt.solvers._publication import recentred_inner

    m = Model()
    x = m.continuous("x", lb=1000, ub=1008)
    y = m.continuous("y", lb=-10, ub=10)
    z = x - 1000
    m.subject_to(y == z * dm.exp(-z))
    m.maximize(y)
    rc = recentre(m, ratio=100)
    assert rc is not None
    twin = rc.model

    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "0")
    ordinary = build_uniform_relaxation(twin).model._bounds
    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "1")
    certified = build_uniform_relaxation(twin).model._bounds
    assert certified != ordinary
    with recentred_inner():
        assert build_uniform_relaxation(twin).model._bounds == ordinary


@pytest.mark.parametrize(
    "expr", [lambda x: dm.sin(x) ** 2, lambda x: x * dm.log(x), lambda x: dm.sqrt(x - 1) * x]
)
def test_unsupported_or_unestablished_domain_refuses(expr):
    m = Model()
    x = m.continuous("x", lb=-2, ub=2)
    m.minimize(expr(x))
    a = _get_analysis_cache(m)
    assert ce.scalar_range(a.dag.objective, [-2], [2], a) is None


def test_exact_ridge_direction_and_refusal():
    def model(perturb):
        m = Model()
        x = m.continuous("x", lb=1, ub=2)
        y = m.continuous("y", lb=1, ub=2)
        m.minimize((x + 2 * y) * dm.log(2 * x + perturb * y))
        return m

    m = model(4.0)
    a = _get_analysis_cache(m)
    r = ce.scalar_range(a.dag.objective, [1, 1], [2, 2], a)
    assert r is not None
    m = model(math.nextafter(4.0, math.inf))
    a = _get_analysis_cache(m)
    assert ce.scalar_range(a.dag.objective, [1, 1], [2, 2], a) is None


@pytest.mark.parametrize(
    "g,H,expected",
    [
        ([F(0), F(0)], [[F(2), F(0)], [F(0), F(0)]], F(0)),
        ([F(0), F(0)], [[F(0), F(1)], [F(1), F(0)]], F(-1)),
        ([F(1), F(-2)], [[F(0), F(0)], [F(0), F(0)]], F(-3)),
    ],
)
def test_exact_quadratic_faces(g, H, expected):
    assert ce.quadratic_minimum(F(0), g, H, [F(1), F(1)], ce.Budget()) == expected


def _radial_model(a=2.0, b=0.75, profile_a=None):
    m = Model()
    x = m.continuous("x", lb=-2, ub=2)
    y = m.continuous("y", lb=-2, ub=2)
    q = (x - 0.25) ** 2 + 2 * (y + 0.5) ** 2
    r = dm.sqrt(q)
    profile_a = a if profile_a is None else profile_a
    kernel = (1 + profile_a * r + b * q) * dm.exp(-a * r)
    m.minimize(
        kernel
        - 0.3
        * (
            (1 + a * dm.sqrt(q + (x + 1) ** 2) + b * (q + (x + 1) ** 2))
            * dm.exp(-a * dm.sqrt(q + (x + 1) ** 2))
        )
    )
    return m


def test_literal_capture_nonideal_profile_and_exact_centre():
    m = _radial_model()
    state = ce.Budget()
    radial = ce.capture_radial(m, state)
    assert len(radial.atoms) == 2
    # a^2 != 3b is allowed. Exercise a centre of one atom with the other off-centre.
    data, lam = ce._radial_data(radial, state)
    v, g, H = ce._coefficients(radial, data, (F(1, 4), F(-1, 2)), state)
    assert all(x.lo.is_finite() and x.hi.is_finite() for x in [v, *g, *H[0], *H[1]])
    assert lam.lo >= 0


def test_twin_refuses_radial_capture_and_cached_root_bound():
    from discopt.solvers._publication import recentred_inner

    m = _radial_model()
    lb, ub = [-2, -2], [2, 2]
    with _radial_search(m):
        with recentred_inner():
            ce.prepare_radial(m)
        assert not ce._STATE.get().radial_cache
        ce.prepare_radial(m)
        ce._STATE.get().exact = 980_000
        assert ce.root_certificate(m, lb, ub) is not None
        assert ce.keep_literal_objective(m)
        tree = _SeedTree()
        ce.seed_radial_root(m, lb, ub, tree, None)
        assert len(tree.published) == 1
        twin_tree = _SeedTree()
        with recentred_inner():
            assert ce.root_certificate(m, lb, ub) is None
            assert not ce.keep_literal_objective(m)
            ce.seed_radial_root(m, lb, ub, twin_tree, None)
        assert twin_tree.published == []
        m._recentre_inner = True
        assert ce.root_certificate(m, lb, ub) is None
        assert not ce.keep_literal_objective(m)


def test_almost_matching_profile_is_refused():
    with pytest.raises(ce.Refuse, match="cancellation"):
        ce.capture_radial(_radial_model(profile_a=math.nextafter(2.0, math.inf)), ce.Budget())


def test_root_cover_contains_subset_and_survives_budget():
    m = _radial_model()
    with ce.solve_scope():
        ce.prepare_radial(m)
        state = ce._STATE.get()
        state.exact = 980_000
        certificate = ce.root_certificate(m, [-1, -1], [1, 1])
        assert certificate is not None and certificate.contains([-1, -1], [1, 1])
        assert not certificate.contains([-3, -1], [1, 1])
        assert certificate.leaves >= 1
        # This compares with high-precision actual values at independent points.
        ctx = Context(prec=80)
        for x, y in [(-1.0, -0.2), (0.0, 0.0), (0.25, -0.5), (1.0, 1.0)]:
            xx, yy = Decimal.from_float(x), Decimal.from_float(y)
            q = ctx.add(
                ctx.power(ctx.subtract(xx, Decimal(".25")), 2),
                ctx.multiply(2, ctx.power(ctx.add(yy, Decimal(".5")), 2)),
            )
            q2 = ctx.add(q, ctx.power(ctx.add(xx, Decimal(1)), 2))

            def kernel(q):
                r = ctx.sqrt(q)
                return ctx.multiply(
                    ctx.add(ctx.add(1, ctx.multiply(2, r)), ctx.multiply(Decimal(".75"), q)),
                    ctx.exp(ctx.multiply(-2, r)),
                )

            true = ctx.subtract(kernel(q), ctx.multiply(Decimal.from_float(0.3), kernel(q2)))
            assert Decimal.from_float(certificate.lower) <= true
        # The cached proof remains usable with zero remaining exact/atom work.
        state.atoms = 2_000_000
        state.exact = 1_000_000
        assert ce.root_certificate(m, [-1, -1], [1, 1]) is certificate


def test_switch_does_not_reuse_other_mode_bounds(monkeypatch):
    m = _profile_model()
    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "0")
    native = _get_analysis_cache(m)
    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "1")
    assert _get_analysis_cache(m) is not native


def test_only_completed_certificate_can_preserve_literal_model():
    m = _radial_model()
    with _radial_search(m):
        ce.prepare_radial(m)
        assert not ce.keep_literal_objective(m)
        ce._STATE.get().exact = 980_000
        certificate = ce.root_certificate(m, [-2, -2], [2, 2])
        assert certificate is not None
        assert ce.keep_literal_objective(m)
        m.maximize(m._objective.expression)
        assert not ce.keep_literal_objective(m)
        assert ce.root_certificate(m, [-2, -2], [2, 2]) is None


def test_root_floor_gap_and_child_inheritance():
    from discopt._rust import PyTreeManager

    tree = PyTreeManager(1, [-1.0], [1.0], [], [], "best_first")
    tree.initialize()
    lower = 1.0
    tree.seed_root_bound(lower)
    incumbent = math.nextafter(lower, -math.inf)
    tree.inject_incumbent(np.array([0.0]), incumbent)
    assert tree.gap() == 0.0
    assert tree.stats()["global_lower_bound"] <= lower
    # A seed cannot be weakened by another root source.
    tree.seed_root_bound(-5.0)
    assert tree.stats()["global_lower_bound"] >= incumbent


def test_inherited_scalar_range_survives_deadline_and_work_cap():
    m = _profile_model()
    analysis = _get_analysis_cache(m)
    node = analysis.dag.objective
    root = ce.scalar_range(node, [0.0], [8.0], analysis)
    analysis.composite.scalar_work = 10_000_000
    assert ce.scalar_range(node, [1.0], [2.0], analysis, deadline=0.0) == root


@pytest.mark.parametrize("entropy", ["0", "1"])
def test_composite_and_native_entropy_are_sound_together(monkeypatch, entropy):
    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "1")
    monkeypatch.setenv("DISCOPT_ENTROPY_ATOM", entropy)
    m = Model()
    x = m.continuous("x", lb=0.1, ub=1.0)
    m.minimize(x * dm.log(x))
    rel = build_uniform_relaxation(m)
    result = rel.model.solve(backend="simplex")
    assert result.bound <= -1 / math.e + 1e-8
    assert result.bound > -0.370


def test_switch_on_is_identical_without_composite_structure(monkeypatch):
    records = []
    for enabled in ["0", "1"]:
        monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", enabled)
        m = Model()
        x = m.continuous("x", lb=-1, ub=2)
        y = m.continuous("y", lb=-2, ub=1)
        m.minimize(x * y)
        result = m.solve(threads=1, deterministic=True, time_limit=30, max_nodes=5)
        records.append((result.status, result.objective, result.bound, result.node_count))
    assert records[0] == records[1]


def test_missing_objective_and_unusable_bounds_refuse():
    empty = Model()
    with ce.solve_scope():
        ce.prepare_radial(empty)
        assert ce.root_certificate(empty, [], []) is None
        assert not ce.keep_literal_objective(empty)
    m = _profile_model()
    analysis = _get_analysis_cache(m)
    assert ce.scalar_range(analysis.dag.objective, [-math.inf], [math.inf], analysis) is None


@pytest.mark.parametrize("native_atom", ["0", "1"])
def test_composite_and_native_xexp_are_sound_together(monkeypatch, native_atom):
    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "1")
    monkeypatch.setenv("DISCOPT_XEXP_ATOM", native_atom)
    m = Model()
    x = m.continuous("x", lb=-1.5, ub=0.2)
    m.minimize((2 * x + 0.5) * dm.exp(2 * x + 0.5))
    result = build_uniform_relaxation(m).model.solve(backend="simplex")
    assert result.bound <= -1 / math.e + 1e-8
    assert result.bound > -0.372


def test_literal_identity_does_not_expand_shared_dag():
    m = Model()
    x = m.continuous("x", lb=-1, ub=1)
    value = x
    for _ in range(64):
        value = (value + value) * 0.5
    q = value**2
    state = ce.Budget()
    literal = ce._literal(dm.sqrt(q) + dm.sqrt(q), state)
    assert ce._key(literal.children[0]) == ce._key(literal.children[1])
    assert state.visits < 1000


def test_scalar_covers_native_bound_allowance(monkeypatch):
    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "1")
    from types import SimpleNamespace

    from discopt.solver import _point_within_variable_box

    m = Model()
    x = m.continuous("x", lb=1.0002, ub=1.0003)
    m.minimize((1000 * (x - 1)) * dm.exp(-10000 * (x - 1)))
    a = _get_analysis_cache(m)
    p = 1.0003009
    assert _point_within_variable_box(SimpleNamespace(variable_bounds=([1.0002], [1.0003])), [p])
    lower, upper = ce.scalar_range(a.dag.objective, [1.0002], [1.0003], a)
    actual = 1000 * (p - 1) * math.exp(-10000 * (p - 1))
    assert lower <= actual <= upper
    relaxation = build_uniform_relaxation(m)
    assert any(lo <= actual <= hi for lo, hi in relaxation.model._bounds[1:])


@pytest.mark.parametrize("shared", [True, False])
def test_complete_literal_recognition_is_bounded(shared):
    m = Model()
    x = m.continuous("x", lb=.1, ub=.9)
    value = x
    for _ in range(28 if shared else 1500):
        value = value * (value if shared else .99)
    m.minimize(value)
    with ce.solve_scope():
        ce.prepare_radial(m)
        state = ce._STATE.get()
        assert state.visits <= ce._RECOGNITION_BUDGET + 1
        assert not state.radial_cache


def test_partial_radial_budget_leaves_native_solve_time(monkeypatch):
    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "1")
    monkeypatch.setattr(ce, "_RADIAL_FIRST", 8)
    monkeypatch.setattr(ce, "_RADIAL_STEP", 8)
    m = _radial_model()
    r = m.solve(time_limit=10, threads=1, deterministic=True, max_nodes=1)
    assert r.bound is not None
    assert r.objective is not None


def test_explicit_zero_in_radial_radius():
    m = Model()
    x = m.continuous("x", lb=-1, ub=1)
    q = sum([x**2])
    r = dm.sqrt(q)
    m.minimize((1 + 2*r + q) * dm.exp(-2*r))
    assert ce.capture_radial(m, ce.Budget()).atoms


class _SeedTree:
    def __init__(self, *, finished=False):
        self.published = []
        self.price = None
        self.finished = finished

    def incumbent(self):
        return None if self.price is None else (None, self.price)

    def seed_root_bound(self, lower):
        self.published.append(lower)

    def is_finished(self):
        return self.finished


@contextmanager
def _radial_search(model, *, capture_starts=True):
    _publication.open_feature_bounds(model)
    route = _publication.open_solve_route()
    try:
        with ce.solve_scope():
            if capture_starts:
                ce.capture_radial_starts(model, None, None)
            yield
    finally:
        _publication.close_solve_route(route)
        _publication.close_feature_bounds(model)


@pytest.mark.parametrize("finished", [False, True])
def test_continuation_stops_on_native_completion_or_stalled_cover(monkeypatch, finished):
    m = _profile_model()
    tree = _SeedTree(finished=finished)
    calls = []
    certificate = ce.RootCertificate(-2.0, (0,), ((-1.0, 9.0),), 3)

    def proposal(*args, **kwargs):
        calls.append(kwargs.get("refine", False))
        # Simulate a child that consumed work, but could not certify. The parent
        # cover stays complete and unchanged. Retrying it cannot improve it.
        ce._STATE.get().atoms += 1
        return certificate

    monkeypatch.setattr(ce, "root_certificate", proposal)
    with _radial_search(m):
        ce.seed_radial_root(m, [0.0], [8.0], tree, None)
        ce.refine_after_root(m, [0.0], [8.0], tree, None)
        ce.refine_after_root(m, [0.0], [8.0], tree, None)
    assert calls == ([False] if finished else [False, False, True])
    assert tree.published == [-2.0]


@pytest.mark.parametrize("warm", [False, True])
def test_radial_seed_refuses_a_cheaper_entry_point(monkeypatch, warm):
    m = _steep_radial_model()
    tree = _SeedTree()
    point = np.array([1.001])
    overprice = math.nextafter(_native_objective(m, point), math.inf)
    certificate = ce.RootCertificate(overprice, (0,), ((1.0, 1.001),), 1)
    monkeypatch.setattr(ce, "root_certificate", lambda *a, **kw: certificate)

    with _radial_search(m):
        ce.capture_radial_starts(m, None if warm else point, {"x": point} if warm else None)
        ce.seed_radial_root(m, [1.0], [1.001], tree, None)
        assert tree.published == []
        assert not ce._STATE.get().acted


@pytest.mark.parametrize("cheaper_start", [False, True])
def test_radial_literal_retention_counts_as_action(cheaper_start):
    m = _steep_radial_model()
    point = np.array([1.001])
    with _radial_search(m):
        ce.capture_radial_starts(m, point, None)
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [1.0], [1.001])
        assert certificate is not None
        state = ce._STATE.get()
        if cheaper_start:
            key = id(m._objective.expression)
            expr, variables, radial, _ = state.radial_cache[key]
            overprice = math.nextafter(_native_objective(m, point), math.inf)
            state.radial_cache[key] = expr, variables, radial, replace(certificate, lower=overprice)
        assert ce.keep_literal_objective(m) is (not cheaper_start)
        assert state.acted is (not cheaper_start)


def test_radial_refuses_without_captured_starts():
    m = _steep_radial_model()
    tree = _SeedTree()
    with _radial_search(m, capture_starts=False):
        ce.prepare_radial(m)
        assert ce.root_certificate(m, [1.0], [1.001]) is not None
        assert not ce.keep_literal_objective(m)
        ce.seed_radial_root(m, [1.0], [1.001], tree, None)
        assert not tree.published
        assert not ce._STATE.get().acted


@pytest.mark.parametrize("point_key", ["initial_point", "warm_start"])
@pytest.mark.parametrize("native_options", [None, "pounce_options", "ipopt_options"])
def test_solve_model_radial_entry_points(monkeypatch, tmp_path, point_key, native_options):
    from discopt.solver import solve_model

    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "1")
    seed = ce.seed_feature_bound
    seen = []

    def observe(*args, starts, **kwargs):
        seen.append(starts)
        return seed(*args, starts=starts, **kwargs)

    monkeypatch.setattr(ce, "seed_feature_bound", observe)
    point = np.array([1.0005])
    options = {point_key: point if point_key == "initial_point" else {"x": point}}
    if native_options:
        options[native_options] = {"nlp_native": True}
    path = tmp_path / "radial.nl"
    _steep_radial_model().to_nl(path)
    model = dm.from_nl(str(path))
    solve_model(
        model, time_limit=10, max_nodes=2, threads=1, skip_convex_check=True,
        lazy_constraints=lambda ctx, model: [], **options,
    )
    if native_options:
        assert not seen
    else:
        assert seen
        for starts in seen:
            assert len(starts) == 1
            np.testing.assert_array_equal(starts[0], point)


@pytest.mark.parametrize("refinement_allowed", [False, True])
def test_radial_seed_and_refinement_are_recorded_and_guarded(monkeypatch, refinement_allowed):
    m = _profile_model()
    tree = _SeedTree()

    def proposal(*args, refine=False):
        return ce.RootCertificate(1.0 if refine else 0.0, (0,), ((-1.0, 9.0),), 1 + refine)

    monkeypatch.setattr(ce, "root_certificate", proposal)
    with _radial_search(m):
        ce.seed_radial_root(m, [0.0], [8.0], tree, None)
        # Accept the refinement only while no incumbent beats it.
        tree.price = 2.0 if refinement_allowed else 0.5
        ce.refine_after_root(m, [0.0], [8.0], tree, None)
        assert tree.published == ([0.0, 1.0] if refinement_allowed else [0.0])
        # The final check withdraws a result that used a crossed seed even
        # when the seed's value is absent from the published bounds.
        _publication.observe_price(0.5 if refinement_allowed else -1.0)
        result = SolveResult(status="optimal", objective=0.5, bound=0.25, x={"x": np.array(0.5)})
        result.root_bound = 0.25
        assert _publication.check_feature_bounds(m, result) == ["composite"]
        assert result.status == "feasible"
        assert result.bound is None and result.root_bound is None


def test_radial_seed_refuses_after_a_model_rewrite():
    m = _steep_radial_model()
    tree = _SeedTree()
    with _radial_search(m):
        ce.prepare_radial(m)
        assert ce.root_certificate(m, [1.0], [1.001]) is not None
        _publication.apply_lift(m, Model())
        assert not ce.keep_literal_objective(m)
        ce.seed_radial_root(m, [1.0], [1.001], tree, None)
        assert tree.published == []


def test_radial_recapture_discards_previous_sense_cover():
    m = Model()
    x = m.continuous("x", lb=-.1, ub=.1)
    q = x**2
    r = dm.sqrt(q)
    m.minimize((1 + 2*r + q) * dm.exp(-2*r))
    with ce.solve_scope():
        ce.prepare_radial(m)
        first = ce.root_certificate(m, [-.1], [.1])
        assert first is not None and first.lower > .9
        m.maximize(m._objective.expression)
        ce.prepare_radial(m)
        second = ce.root_certificate(m, [-.1], [.1])
        # Internally maximize certifies -F. At x=0 the exact value is -1;
        # reusing the former positive lower bound would be invalid.
        assert second is None or second.lower <= -1


def test_cached_scalar_range_survives_lookup_exhaustion():
    m = _profile_model()
    a = _get_analysis_cache(m)
    node = a.dag.objective
    root = ce.scalar_range(node, [0.0], [8.0], a)
    a.composite.scalar_lookups = ce._SCALAR_LOOKUPS
    work = a.composite.scalar_work
    for _ in range(10):
        assert ce.scalar_range(node, [2.0], [3.0], a, deadline=0.0) == root
    assert ce.scalar_range(node, [-1.0], [9.0], a) is None
    assert a.composite.scalar_work == work


def _scalar_template_analysis(names):
    m = Model()
    xs = [m.continuous(name, lb=0.1, ub=4) for name in names]
    m.minimize(sum(x / (1 + x) ** 2 for x in xs))
    return _get_analysis_cache(m)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_scalar_template_hit_survives_lookup_exhaustion(monkeypatch, order):
    monkeypatch.setattr(ce, "_SCALAR_LOOKUPS", 2)
    a = _scalar_template_analysis("xy")
    first, second = (a.dag.objective.children[i] for i in order)
    lb, ub = [0.1, 0.1], [4, 4]
    root = ce.scalar_range(first, lb, ub, a)
    assert root is not None
    work = a.composite.scalar_work
    assert ce.scalar_range(second, lb, ub, a) == root
    assert a.composite.scalar_work == work

    for node in (first, second):
        assert ce.scalar_range(node, lb, [3, 3], a) == root
        assert ce.scalar_range(node, lb, [5, 5], a) is None


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2)])
def test_scalar_template_fallback_allows_tighter_children(order):
    a = _scalar_template_analysis("xyz")
    first, second, third = (a.dag.objective.children[i] for i in order)
    lb, ub = [0.1] * 3, [4] * 3
    root = ce.scalar_range(first, lb, ub, a)
    assert root is not None
    for node in (second, third):
        assert ce.scalar_range(node, lb, ub, a) == root

    # A fresh root takes priority. A template root still allows refinement.
    assert ce.scalar_range(first, [2] * 3, ub, a) == root
    assert ce.scalar_range(second, [2] * 3, ub, a, deadline=0.0) == root
    child = ce.scalar_range(second, [2] * 3, ub, a)
    assert root[0] < child[0] <= 4 / 25
    assert 2 / 9 <= child[1] < root[1]
    work = a.composite.scalar_work
    assert ce.scalar_range(third, [2] * 3, ub, a) == child
    assert a.composite.scalar_work == work

    # Neither a fresh child nor a second template hit may erase sibling coverage.
    a.composite.scalar_work = ce._SCALAR_BUDGET
    assert ce.scalar_range(second, [3] * 3, ub, a) == child
    for node in (second, third):
        assert ce.scalar_range(node, lb, [1] * 3, a) == root
        assert ce.scalar_range(node, [0] * 3, ub, a) is None


def test_scalar_template_survives_partial_work():
    a = _scalar_template_analysis("xy")
    first, second = a.dag.objective.children
    lb, ub = [0.1] * 2, [4] * 2
    root = ce.scalar_range(first, lb, ub, a)
    assert root is not None
    assert ce.scalar_range(second, lb, ub, a) == root

    # Three opcodes cover [2, 4] once, with both endpoints worse than the root.
    a.composite.scalar_work = ce._SCALAR_BUDGET - 3
    assert ce.scalar_range(second, [2] * 2, ub, a) == root
    assert a.composite.scalar_work == ce._SCALAR_BUDGET
    assert ce.scalar_range(second, [3] * 2, ub, a) == root
    assert ce.scalar_range(second, lb, [1] * 2, a) == root
    assert ce.scalar_range(second, [0] * 2, ub, a) is None


def test_scalar_template_intersection_is_node_local():
    a = _scalar_template_analysis("xyzw")
    first, fresh, cached, independent = a.dag.objective.children
    lb, ub = [0.1] * 4, [4] * 4
    root = ce.scalar_range(first, lb, ub, a)
    for node in (fresh, cached):
        assert ce.scalar_range(node, lb, ub, a) == root

    # One evaluation improves only the lower endpoint. Leave one opcode
    # so another node can still hit the shared template but cannot evaluate.
    a.composite.scalar_work = ce._SCALAR_BUDGET - 4
    child = [2.5] * 4
    result = ce.scalar_range(fresh, child, ub, a)
    assert ce.scalar_range(cached, child, ub, a) == result
    raw = ce.scalar_range(independent, child, ub, a)
    assert root[0] < raw[0] <= 4 / 25 and raw[1] > root[1]
    assert result == (raw[0], root[1])

    # The independent node gets the outer template after the child.
    assert ce.scalar_range(independent, lb, ub, a) == root
    a.composite.scalar_lookups = ce._SCALAR_LOOKUPS
    for node in (fresh, cached, independent):
        assert ce.scalar_range(node, [3] * 4, ub, a) == result
        assert ce.scalar_range(node, lb, [1] * 4, a) == root
    assert a.composite.scalar_work == ce._SCALAR_BUDGET - 1


def test_scalar_template_intersects_earlier_cached_children(monkeypatch):
    a = _scalar_template_analysis("xy")
    first, second = a.dag.objective.children
    lb, ub = [0.1] * 2, [4] * 2
    root = ce.scalar_range(first, lb, ub, a)
    monkeypatch.setattr(ce, "_SCALAR_CALL", 3)
    left = ce.scalar_range(second, lb, [1] * 2, a)
    right = ce.scalar_range(second, [2] * 2, ub, a)
    assert left[0] < root[0] and right[1] > root[1]

    # Backtracking installs a template that covers both old child boxes.
    work = a.composite.scalar_work
    assert ce.scalar_range(second, lb, ub, a) == root
    assert ce.scalar_range(second, lb, [1] * 2, a) == root
    a.composite.scalar_lookups = ce._SCALAR_LOOKUPS
    assert ce.scalar_range(second, [3] * 2, ub, a) == root
    assert a.composite.scalar_work == work


def test_many_component_walk_is_charged_before_native_search(monkeypatch):
    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "1")
    monkeypatch.setattr(ce, "_RADIAL_COMPONENT_FIRST", 1000)
    monkeypatch.setattr(ce, "_RADIAL_COMPONENT_SHORT", 1000)
    m = Model()
    x = m.continuous("x", lb=-1, ub=1)
    y = m.continuous("y", lb=-1, ub=1)
    q = dm.sum((1/400) * (x - (i % 7 - 3)/10)**2 for i in range(400)) + y**2
    r = dm.sqrt(q)
    m.minimize((1 + 20*r + q) * dm.exp(-20*r))
    with ce.solve_scope():
        ce.prepare_radial(m, solve_seconds=10)
        state = ce._STATE.get()
        assert state.applicable
        ce.root_certificate(m, [-1, -1], [1, 1])
        assert state.components == 0 and not state.radial_cache
    state = ce.Budget(component_limit=1000, component_stop=1000)
    radial = ce.capture_radial(m, state)
    data, _ = ce._radial_data(radial, state)
    assert state.components == 401
    with pytest.raises(ce.Refuse, match="component cap"):
        ce._coefficients(radial, data, (F(0), F(0)), state)
    assert state.atoms == 0  # reserve the entire component walk before starting
    result = m.solve(time_limit=10, threads=1, deterministic=True, max_nodes=1)
    assert result.bound is not None and result.node_count >= 1


@pytest.mark.parametrize("entry", ["model", "solver"])
@pytest.mark.parametrize("order", ["before", "after"])
@pytest.mark.parametrize("startup", ["off", "others_on"])
def test_late_enable_cannot_enter_any_composite_consumer(entry, order, startup):
    from discopt import _solve_features
    from test_solve_feature_lifecycle import probe

    # The fresh-process probe counts all calls into composite_envelopes, rather
    # than successful scalar returns, including every solver consumer and the
    # uniform-relaxation state_for path.
    probe("off", _solve_features.COMPOSITE, entry, order, startup)


def _accepted_by_bounds(m, p):
    from discopt.validation.feasibility import check_variable_bounds

    return check_variable_bounds(m, np.asarray(p, dtype=np.float64)).ok


def test_scalar_range_covers_relative_bound_allowance():
    # Reviewer's case: the verifier accepts x = 1.00035, 5e-5 above the bound,
    # where the objective is about 30% below the endpoint value.
    m = Model()
    x = m.continuous("x", lb=1.0002, ub=1.0003)
    m.minimize((1e11 * (x - 1)) * dm.exp(-1e4 * (x - 1)))
    a = _get_analysis_cache(m)
    p = 1.00035
    assert _accepted_by_bounds(m, [p])
    lower, _ = ce.scalar_range(a.dag.objective, [1.0002], [1.0003], a)
    assert lower <= 1e11 * (p - 1) * math.exp(-1e4 * (p - 1))


def _steep_radial_model():
    m = Model()
    x = m.continuous("x", lb=1.0, ub=1.001)
    r = dm.sqrt(x**2)
    m.minimize(1e8 * ((1 + 10 * r) * dm.exp(-10 * r)))
    return m


def _native_objective(m, p):
    from discopt.validation.feasibility import verify_point

    checked = verify_point(m, np.asarray(p, dtype=np.float64), with_objective=True)
    assert checked.ok
    return checked.objective


def test_radial_root_covers_relative_bound_allowance():
    m = _steep_radial_model()
    p = 1.001 + 1e-6 + 1e-4 * 1.001 - 1e-12
    assert _accepted_by_bounds(m, [p])
    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [1.0], [1.001])
        assert certificate is not None and ce._STATE.get().radial_cache
    # Before the fix the 1e-6 box gave a root bound about 40 above this point.
    assert certificate.lower <= _native_objective(m, [p])


def test_radial_root_pays_native_objective_evaluation():
    # (2^52 + K) - 2^52 cancels exactly in the literal capture, but native
    # evaluation rounds 2^52 + K to 2^52, so the accepted point x = 2 has value 0
    # while the real minimum of K = (1 + r) exp(-r) over [1, 2] is about 0.406.
    m = Model()
    x = m.continuous("x", lb=1.0, ub=2.0)
    r = dm.sqrt(x**2)
    m.minimize((2.0**52 + (1 + r) * dm.exp(-r)) - 2.0**52)
    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [1.0], [2.0])
        assert certificate is not None
    assert _native_objective(m, [2.0]) == 0.0
    assert certificate.lower <= 0.0
    # The feature still acts. The charge is gamma_N times the 2^53 magnitude
    # of the cancelling sum, with N bounding the tape's possible operations.
    assert certificate.lower >= -1000


def test_radial_root_refuses_amplified_underflow():
    # Reviewer's case, rescaled to stay in range: the partial product
    # 1e-160 * 1e-163 is subnormal, about 1% off, and the later factors 1e150
    # and 1e140 scale that error with the value.
    m = Model()
    x = m.continuous("x", lb=1.0, ub=1.001)
    r = dm.sqrt(x**2)
    m.minimize(1e150 * (1e140 * (1e-160 * (1e-163 * (1 + 10 * r)))) * dm.exp(-10 * r))
    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [1.0], [1.001])
    # Constants this far from 1 exceed the scale the error bound admits.
    assert certificate is None


def test_evaluation_error_covers_sampled_native_values():
    # Compare native binary64 values with 80-digit values at sampled points.
    m = _radial_model()
    state = ce.Budget()
    radial = ce.capture_radial(m, state)
    radial.box = tuple((ce._accepted(lo, -1), ce._accepted(hi, 1)) for lo, hi in radial.box)
    err = ce.evaluation_error(m, radial, state)
    from discopt._tape_nlp_evaluator import make_evaluator

    evaluator = make_evaluator(m)
    ctx = Context(prec=80)

    def kernel(q):
        r = ctx.sqrt(q)
        return ctx.multiply(
            ctx.add(ctx.add(1, ctx.multiply(2, r)), ctx.multiply(Decimal(".75"), q)),
            ctx.exp(ctx.multiply(-2, r)),
        )

    rng = np.random.default_rng(0)
    for x, y in rng.uniform(-2, 2, size=(50, 2)):
        xx, yy = Decimal.from_float(float(x)), Decimal.from_float(float(y))
        q = ctx.add(
            ctx.power(ctx.subtract(xx, Decimal(".25")), 2),
            ctx.multiply(2, ctx.power(ctx.add(yy, Decimal(".5")), 2)),
        )
        q2 = ctx.add(q, ctx.power(ctx.add(xx, Decimal(1)), 2))
        true = ctx.subtract(kernel(q), ctx.multiply(Decimal.from_float(0.3), kernel(q2)))
        native = Decimal.from_float(float(evaluator.evaluate_objective(np.array([x, y]))))
        assert abs(native - true) <= err


def test_partial_product_overflow_refuses_the_radial_route():
    # 1e200 * 1e200 overflows in left-to-right order although the full product
    # is finite; the error bound refuses rather than assume an order.
    m = Model()
    x = m.continuous("x", lb=1.0, ub=1.001)
    r = dm.sqrt(x**2)
    m.minimize(1e-300 * (1e200 * (1e200 * (1 + 10 * r))) * dm.exp(-10 * r))
    state = ce.Budget()
    radial = ce.capture_radial(m, state)
    with pytest.raises(ce.Refuse, match="overflow|scale"):
        ce.evaluation_error(m, radial, state)


def _radial_refuses(objective, lb, ub):
    m = Model()
    x = m.continuous("x", lb=lb, ub=ub)
    r = dm.sqrt(x**2) if lb >= 1 else dm.sqrt((x / 65536) ** 2)
    m.minimize(objective(x, r))
    with ce.solve_scope():
        ce.prepare_radial(m)
        return ce.root_certificate(m, [lb], [ub]) is None


def test_folded_constants_and_reciprocal_overflow_refuse():
    # Reviewer's cases: the tape may fold 2e-100 * 1e-224 to zero, and
    # 1/1e-310 overflows although (1e-300 x) / 1e-310 is finite.
    assert _radial_refuses(
        lambda x, r: 2e-100 * (1e-224 * x + 1e-290) + 1e-320 * ((1 + r) * dm.exp(-r)),
        65536.0, 65537.0,
    )
    assert _radial_refuses(
        lambda x, r: (1e-300 * x) / 1e-310 + (1 + 10 * r) * dm.exp(-10 * r), 1.0, 1.001
    )


def test_reuse_compares_the_accepted_box_of_every_input():
    # Reviewer's case: widening x to 1.00108 must not reuse the certificate for
    # [1, 1.001], and widening a cancelled column y must not either.
    m = _steep_radial_model()
    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [1.0], [1.001])
        assert certificate is not None and certificate.contains([1.0], [1.001])
        assert not certificate.contains([1.0], [1.00108])
        m._variables[0].ub = 1.00108
        ce.prepare_radial(m)
        again = ce.root_certificate(m, [1.0], [1.00108])
        assert again is None or again.lower <= _native_objective(m, [1.001181108])
    m = Model()
    x = m.continuous("x", lb=1.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=0.0)
    r = dm.sqrt(x**2)
    m.minimize((2.0**52 * y + (1 + r) * dm.exp(-r)) - 2.0**52 * y)
    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [1.0, 0.0], [2.0, 0.0])
        assert certificate is not None
        assert not certificate.contains([1.0, 0.0], [2.0, 1.0])
        y.ub = 1.0
        ce.prepare_radial(m)
        again = ce.root_certificate(m, [1.0, 0.0], [2.0, 1.0])
        assert again is None or again.lower <= _native_objective(m, [2.0, 1.0])


def test_radial_root_pays_tape_distribution_of_constant_scales():
    # Reviewer's case: the tape distributes 0.5 over the 32-term sum and adds
    # each 0.25 to 2^52 separately, so the native value at x = .5 is A + 1
    # while the literal real value is A + 8 + K.
    A = 2.0**52
    m = Model()
    x = m.continuous("x", lb=0.5, ub=0.500001)
    r = dm.sqrt((1 + 1e-4 * x) ** 2)
    m.minimize(A + 0.5 * sum([x] * 32) + (1 + r) * dm.exp(-r))
    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [0.5], [0.500001])
    assert certificate is not None
    assert certificate.lower <= _native_objective(m, [0.5])


@pytest.mark.parametrize("arena", ["0", "1"])
@pytest.mark.parametrize("prefix", ["shared", "division", "zero", "maximize", "singleton"])
def test_radial_prefix_charge_bounds_native_tape(monkeypatch, arena, prefix):
    monkeypatch.setenv("DISCOPT_ARENA_TAPE", arena)
    m = Model()
    x = m.continuous("x", lb=1.0, ub=1.001)
    r = dm.sqrt(x**2)
    kernel = (1 + r) * dm.exp(-r)
    summand = 2.0**30 + x
    if prefix == "shared":
        objective = 0.25 * (summand + summand) + kernel
    elif prefix == "division":
        objective = (summand + kernel) / 3.0
    elif prefix == "zero":
        objective = Constant(0.0) * (summand + kernel) + kernel
    elif prefix == "maximize":
        objective = 0.25 * (summand + kernel)
    else:
        objective = SumOverExpression([Constant(0.25)]) * (summand + kernel)
    maximize = prefix == "maximize"
    (m.maximize if maximize else m.minimize)(objective)

    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [1.0], [1.001])
    assert certificate is not None
    for point in [1.0, 1.0005, 1.001]:
        native = _native_objective(m, [point])
        assert certificate.lower <= (-native if maximize else native)


def _cancelling_radial_model(scale, constant, singleton_sum):
    m = Model()
    x = m.continuous("x", lb=1.0, ub=1.001)
    r = dm.sqrt(x**2)
    a = Constant(constant)
    scale = Constant(scale)
    if singleton_sum:
        scale = SumOverExpression([scale])
    m.minimize(scale * (a - a) + (1 + r) * dm.exp(-r))
    return m


@pytest.mark.parametrize("arena", ["0", "1"])
def test_radial_prefix_charge_is_finite_for_large_cancelling_terms(monkeypatch, arena):
    monkeypatch.setenv("DISCOPT_ARENA_TAPE", arena)
    m = _cancelling_radial_model(1e110, 1e115, False)
    state = ce.Budget()
    radial = ce.capture_radial(m, state)
    error = ce.evaluation_error(m, radial, state)
    native = Decimal.from_float(_native_objective(m, [1.0]))
    oracle = Context(prec=80)
    exact = oracle.multiply(2, oracle.exp(Decimal(-1)))
    assert error.is_finite()
    assert abs(oracle.subtract(native, exact)) <= error


@pytest.mark.parametrize("singleton_sum", [False, True])
def test_radial_root_refuses_overflow_in_distributed_cancelling_terms(singleton_sum):
    # POUNCE distributes the scale over the two cancelling terms, which
    # overflow. The old evaluation scale cap also refused this case.
    from discopt._tape_nlp_evaluator import make_evaluator

    m = _cancelling_radial_model(1e150, 1e159, singleton_sum)
    assert not math.isfinite(make_evaluator(m).evaluate_objective(np.array([1.0])))
    with ce.solve_scope():
        ce.prepare_radial(m)
        assert ce.root_certificate(m, [1.0], [1.001]) is None


def test_radial_premise_is_rechecked_before_reuse():
    # Reviewer's case: a row the tape cannot compile, added after capture,
    # moves pricing to another evaluator; the certificate is no longer used.
    m = _steep_radial_model()
    with _radial_search(m):
        ce.prepare_radial(m)
        assert ce.root_certificate(m, [1.0], [1.001]) is not None
        assert ce.keep_literal_objective(m)
        x = m._variables[0]
        m.subject_to(dm.custom(lambda v: v)(x) <= 2)
        assert ce.root_certificate(m, [1.0], [1.001]) is None
        assert not ce.keep_literal_objective(m)


def test_radial_root_pays_expanded_shared_sums():
    # Reviewer's case: t = x doubled 11 times by t = t + t is 28 distinct
    # nodes but 2048 additions once the tape expands it.
    A = 2.0**52
    m = Model()
    x = m.continuous("x", lb=0.5, ub=0.500001)
    r = dm.sqrt((1 + 1e-4 * x) ** 2)
    t = x
    for _ in range(11):
        t = t + t
    m.minimize(A + 0.5 * t + (1 + r) * dm.exp(-r))
    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [0.5], [0.500001])
    assert certificate is None or certificate.lower <= _native_objective(m, [0.5])


def test_weighted_square_underflow_is_paid():
    # Reviewer's case: y^2 underflows to zero before the weight 1e40.
    m = Model()
    x = m.continuous("x", lb=0.0, ub=1e-7)
    y = (1e-154 + 1e-156 * x) - (1e-154 - 1.5e-162)
    r = dm.sqrt(1e40 * y**2)
    m.minimize(-((1 + 1e142 * r) * dm.exp(-1e142 * r)))
    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [0.0], [1e-7])
    assert certificate is None or certificate.lower <= _native_objective(m, [0.0])


def test_containment_refuses_unrepresentable_widening():
    m = _steep_radial_model()
    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [1.0], [1.001])
    assert not certificate.contains([1.0], [1.7976931348623157e308])


def test_kernel_centre_in_the_box_keeps_the_charge_small():
    # The radius sqrt(sum d_i y_i^2) is charged by Minkowski's inequality, not
    # sqrt(e), so a centre inside the box does not dominate the bound.
    m = _radial_model()
    state = ce.Budget()
    radial = ce.capture_radial(m, state)
    radial.box = tuple((ce._accepted(lo, -1), ce._accepted(hi, 1)) for lo, hi in radial.box)
    assert ce.evaluation_error(m, radial, state) < 1e-8


def test_square_underflow_between_constant_factors_is_paid():
    # Reviewer's case: 1e-20 * y^2 underflows and the factor 1e20 then scales
    # its rounding error, although the combined weight is about one.
    m = Model()
    x = m.continuous("x", lb=0.0, ub=1e-7)
    y = 1e-153 + 1e-155 * x
    r = dm.sqrt(1e20 * (1e-20 * y**2))
    m.minimize(-((1 + 1e153 * r) * dm.exp(-1e153 * r)))
    with ce.solve_scope():
        ce.prepare_radial(m)
        certificate = ce.root_certificate(m, [0.0], [1e-7])
    assert certificate is None or certificate.lower <= _native_objective(m, [0.0])
