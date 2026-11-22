"""The nuclear eigenvalue bound: recognition, refusal, the exact value and the switch."""

import math
import time
from fractions import Fraction

import discopt.modeling as dm
import pytest
from discopt._relax.nuclear_root_bounds import eigenvalue_bound
from discopt.modeling.core import BinaryOp, Constant, SumOverExpression

#: Two nodes, two burn times, one fresh type ``f`` and one reloaded type ``h``
#: whose predecessor is ``f``.
K, RATE, PEAK = 1.2, 0.15288, 0.6
V = (1.0, 1.0)
G = ((1.1, 0.3), (0.2, 0.9))


def _reload_model(change=None, matrix=G, rates=(RATE, RATE)):
    """A complete reload model; ``change`` names one defect to build instead."""
    m = dm.Model()
    nodes, times = range(2), range(3)
    phi_lb = -1.0 if change == "free flux" else 0.0
    k_lb = -1.0 if change == "negative fuel" else 0.0
    k = {(i, t): m.continuous(f"k{i}{t}", lb=k_lb) for i in nodes for t in times}
    phi = {(i, t): m.continuous(f"phi{i}{t}", lb=phi_lb) for i in nodes for t in times}
    if change == "shared flux":
        phi[1, times[-1]] = phi[0, times[-1]]
    lam_lb = -1.0 if change == "negative eigenvalue" else 0.0
    lam = {}
    for t in times:
        if change == "integer carrier" and t == times[-1]:
            lam[t] = m.integer(f"lam{t}", lb=lam_lb, ub=10)
        else:
            lam[t] = m.continuous(f"lam{t}", lb=lam_lb)
    selector_ub = 2 if change == "wide selector" else 1
    y = {(i, s): m.integer(f"y{i}{s}", lb=0, ub=selector_ub) for i in nodes for s in ("f", "h")}
    kappa = m.continuous("kappa", lb=-10, ub=10)
    last = times[-1]
    m.minimize(-lam[1] if change == "objective" else -lam[last])
    for i in nodes:
        for t in times[:-1]:
            m.subject_to(k[i, t + 1] == k[i, t] - rates[i] * phi[i, t] * k[i, t])
    for t in times:
        for i in nodes:
            g = matrix[i] if change != "negative matrix" else (matrix[i][0], -matrix[i][1])
            m.subject_to(lam[t] * phi[i, t] == sum(g[j] * phi[j, t] * k[j, t] for j in nodes))
            m.subject_to(phi[i, t] * k[i, t] <= PEAK)
        m.subject_to(sum(V[i] * phi[i, t] * k[i, t] for i in nodes) == 1)
    for i in nodes:
        fresh = 1.1 if change == "two fresh values" and i == 1 else K
        m.subject_to(k[i, 0] == fresh * y[i, "f"] + y[i, "h"] * kappa)
        if change != "no node row":
            m.subject_to(y[i, "f"] + y[i, "h"] == 1)
    for s in ("f", "h"):
        m.subject_to(sum(V[i] * y[i, s] for i in nodes) == 1)
    source = "h" if change == "cycle" else "f"
    weight = 2.0 if change == "average weight" else 1.0
    other = (lambda i: 1 - i) if change == "swapped average" else (lambda i: i)
    m.subject_to(kappa == sum(weight * V[i] * y[i, source] * k[other(i), last] for i in nodes))
    return m, lam[last]


def _bound(model):
    return eigenvalue_bound(model, deadline=time.perf_counter() + 60)


@pytest.mark.unit
def test_bound_is_finite_and_containing():
    model, lam = _reload_model()
    index, upper = _bound(model)
    assert model._variables[index] is lam
    assert 0 <= upper < 2
    assert float(lam.ub) > upper


@pytest.mark.unit
def test_recentred_twin_refuses_eigenvalue_bound():
    from discopt.solvers._publication import recentred_inner

    model, _ = _reload_model()
    assert _bound(model) is not None
    with recentred_inner():
        assert _bound(model) is None
    model._recentre_inner = True
    assert _bound(model) is None


@pytest.mark.unit
def test_rows_written_in_another_order_or_scale_are_recognized():
    model, _ = _reload_model()
    reference = _bound(model)
    model._constraints.reverse()
    for row in model._constraints:
        row.body = (-3 if row.sense == "==" else 2) * row.body
    assert _bound(model) is not None
    # Stored row scaling changes the native tolerance allowance.
    assert abs(_bound(model)[1] - reference[1]) < 0.01


@pytest.mark.unit
@pytest.mark.parametrize("large_cancellation", [False, True])
def test_divisor_that_is_constant_only_after_cancellation_is_refused(large_cancellation):
    model, _ = _reload_model()
    z = model.continuous("z", lb=-0.75, ub=0.125)
    if large_cancellation:
        large = Constant(2.0**60)
        divisor = BinaryOp("+", BinaryOp("-", BinaryOp("+", large, z), large), 1 - z)
    else:
        divisor = BinaryOp("+", Constant(1), BinaryOp("-", z, z))
    row = model._constraints[0]
    row.body = BinaryOp("/", row.body, divisor)
    assert _bound(model) is None


@pytest.mark.unit
def test_literal_divisor_is_recognized(monkeypatch):
    from discopt._relax.nuclear_certificate import Certificate

    # The optional LP may tighten the certificate within a wall-clock budget.
    # Compare equivalent stored scalings on the deterministic certificate path.
    monkeypatch.setattr(Certificate, "_proposal_lp", lambda self, incumbent: incumbent)
    reference, _ = _reload_model()
    reference_row = reference._constraints[0]
    reference_row.body = 2.0 * reference_row.body
    expected = _bound(reference)
    assert expected is not None

    model, _ = _reload_model()
    row = model._constraints[0]
    row.body = BinaryOp("/", row.body, Constant(0.5))
    assert _bound(model) == expected


@pytest.mark.unit
def test_each_burn_row_may_have_its_own_rate():
    model, _ = _reload_model(rates=(0.1, 0.3))
    assert _bound(model) is not None


@pytest.mark.unit
@pytest.mark.parametrize(
    "change",
    [
        "objective",
        "free flux",
        "wide selector",
        "negative matrix",
        "no node row",
        "cycle",
        "shared flux",
        "negative fuel",
        "negative eigenvalue",
        "two fresh values",
        "average weight",
        "swapped average",
    ],
)
def test_a_model_outside_the_proof_is_refused(change):
    model, _ = _reload_model(change)
    assert _bound(model) is None


@pytest.mark.unit
def test_an_unsupported_row_is_refused():
    model, _ = _reload_model()
    x = model.continuous("x", lb=1, ub=2)
    model.subject_to(dm.exp(x) <= 5)
    assert _bound(model) is None


@pytest.mark.unit
def test_a_bound_too_large_for_binary64_is_refused():
    model, _ = _reload_model(matrix=((1e308, 1e308), (1e308, 1e308)))
    assert _bound(model) is None


@pytest.mark.unit
def test_a_wide_sum_is_refused_within_the_budget():
    model, _ = _reload_model()
    zero = Constant(0.0)
    # Once ``zero`` is cached, the wide sum's children cost nothing to expand.
    model.subject_to(SumOverExpression([zero]) == 0)
    model.subject_to(SumOverExpression([zero] * 100_000) == 0)
    assert _bound(model) is None


@pytest.mark.unit
def test_epigraph_refuses_before_rational_row_capture(monkeypatch):
    import discopt._relax.nuclear_root_bounds as feature

    model = dm.Model()
    carrier = model.continuous("objective_carrier")
    x = [model.binary(f"x{i}") for i in range(12)]
    model.minimize(-carrier)
    model.subject_to(sum(x) == 1)
    model.subject_to(sum(x[i] * x[j] for i in range(12) for j in range(12)) <= carrier)

    def never(*args, **kwargs):
        raise AssertionError("epigraph rows reached rational capture")

    monkeypatch.setattr(feature, "_capture", never)
    assert _bound(model) is None


@pytest.mark.unit
def test_carrier_screen_has_an_independent_work_budget(monkeypatch):
    import discopt._relax.nuclear_root_bounds as feature

    model, _ = _reload_model()
    work = feature._Work(time.perf_counter() + 30)
    work.used = 123
    feature._screen_bilinear_equality(model._constraints, work)
    assert (work.used, work.visits, work.expansion_work) == (123, 0, 0)


@pytest.mark.unit
def test_default_screen_budget_preserves_repeated_child_padding(monkeypatch):
    import discopt._relax.nuclear_root_bounds as feature

    model, _ = _reload_model()
    base = list(model._constraints)
    z = model.continuous("unrelated", lb=0)
    for _ in range(100):
        model.subject_to(SumOverExpression([z] * 1024) == 0)
    model._constraints[:] = model._constraints[len(base) :] + base
    with monkeypatch.context() as full_only:
        full_only.setattr(feature, "_screen_bilinear_equality", lambda *args: None)
        reference = _bound(model)
    assert reference is not None
    assert _bound(model) == reference


@pytest.mark.unit
def test_affine_padding_with_expensive_epigraph_never_reaches_expansion(monkeypatch):
    import discopt._relax.nuclear_root_bounds as feature

    model = dm.Model()
    z = model.continuous("unrelated", lb=0)
    carrier = model.continuous("carrier")
    model.minimize(-carrier)
    for _ in range(100):
        model.subject_to(SumOverExpression([z] * 1024) == 0)
    x = [model.binary(f"x{i}") for i in range(100)]
    model.subject_to(sum(x[i] * x[j] for i in range(100) for j in range(100)) <= carrier)

    def never(*args, **kwargs):
        raise AssertionError("affine padding and epigraph reached rational capture")

    monkeypatch.setattr(feature, "_capture", never)
    assert _bound(model) is None


@pytest.mark.unit
def test_expansion_budget_charges_copies_and_generated_terms(monkeypatch):
    import discopt._relax.nuclear_root_bounds as feature

    work = feature._Work(time.perf_counter() + 30)
    monkeypatch.setattr(feature, "_MAX_EXPANSION_WORK", 3)
    p = {(0,): Fraction(1), (1,): Fraction(1)}
    with pytest.raises(feature.Refuse):
        feature._merge(p, p, Fraction(1), work)
    assert work.expansion_work == 4  # two copied entries, then two generated entries


@pytest.mark.unit
def test_an_expired_deadline_is_refused():
    model, _ = _reload_model()
    assert eigenvalue_bound(model, deadline=time.perf_counter() - 1) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "scale",
    [0.0, 2.0**-501, -(2.0**-501), 2.0**-500, -(2.0**-500), math.nextafter(2.0**-500, math.inf)],
)
def test_capture_coefficient_floor_includes_the_exact_endpoint(scale):
    import discopt._relax.nuclear_root_bounds as feature

    model = dm.Model()
    x = model.continuous("x")
    work = feature._Work(time.perf_counter() + 10)
    if scale and abs(scale) < 2.0**-500:
        with pytest.raises(feature.Refuse):
            feature._capture(scale * x, {id(x): 0}, {}, work)
    else:
        terms, majorant, _, _ = feature._capture(scale * x, {id(x): 0}, {}, work)
        assert terms == ({(0,): Fraction(scale)} if scale else {})
        assert majorant == ({(0,): Fraction(abs(scale))} if scale else {})


@pytest.mark.integration
def test_the_switch_bounds_the_solve_and_leaves_the_model_alone(monkeypatch, capfd):
    from discopt.solvers import _publication

    model, lam = _reload_model()
    upper = _bound(model)[1]
    declared = float(lam.ub)
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    adopted = []
    before_search = []
    apply_lift = _publication.apply_lift

    def watch_lift(source, proposed):
        answer = apply_lift(source, proposed)
        if source is model and proposed is not source:
            adopted.append(float(proposed._variables[lam._index].ub))
            before_search.extend(_nuclear_markers(capfd.readouterr().out))
        return answer

    monkeypatch.setattr(_publication, "apply_lift", watch_lift)
    result = model.solve(time_limit=30, max_nodes=1, threads=1, deterministic=True)
    assert adopted == [upper]
    assert len(before_search) == 1 and "applicable=1 acted=0 " in before_search[0]
    after_search = _nuclear_markers(capfd.readouterr().out)
    assert after_search and set(after_search) == {
        "[feature] name=nuclear-root-bounds applicable=1 acted=1 seconds=0.000000"
    }
    assert (result.status, result.node_count) == ("feasible", 3)
    assert result.objective == pytest.approx(-1.2121014285628793)
    assert result.bound == -upper
    assert float(lam.ub) == declared > upper


def _nuclear_markers(output):
    return [
        line for line in output.splitlines()
        if line.startswith("[feature] name=nuclear-root-bounds ")
    ]


@pytest.mark.integration
@pytest.mark.parametrize("route", ["scip", "integer carrier", "lifted"])
def test_nuclear_bound_is_retained_without_capping_uncovered_search(monkeypatch, route):
    import discopt.solver as solver
    from discopt._relax.nuclear_certificate import Certificate
    from discopt.modeling.core import SolveResult
    from discopt.solvers import _publication

    model, lam = _reload_model(change=route)
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    monkeypatch.setattr(Certificate, "_proposal_lp", lambda self, incumbent: incumbent)
    upper = _bound(model)[1]
    declared = float(lam.ub)
    assert declared > upper
    seen = []
    options = {}

    def search(candidate, *args, **kwargs):
        seen.append(float(candidate._variables[lam._index].ub))
        if route == "scip":
            assert kwargs["options"] == options["scip_options"]
        return SolveResult(status="time_limit")

    if route == "scip":
        options.update(solver="scip", scip_options={"presolving/maxrounds": 0})
        monkeypatch.setattr(solver, "_solve_scip", search)
    else:
        options["nlp_bb"] = True
        monkeypatch.setattr(solver, "_solve_nlp_bb", search)

    scope = _publication.open_solve_route()
    try:
        if route == "lifted":
            _publication.apply_lift(object(), model)
            assert _publication.is_lifted()
        result = solver.solve_model(
            model, time_limit=30, max_nodes=1, threads=1, deterministic=True, **options
        )
    finally:
        _publication.close_solve_route(scope)

    assert seen == [declared]
    assert result.bound_valid and result.bound == -upper


@pytest.mark.integration
def test_rewrite_discards_the_cap_but_keeps_the_return_bound(monkeypatch, capfd):
    import discopt._relax.soc_rewrite as soc
    from discopt.solvers import _publication

    model, lam = _reload_model()
    upper = _bound(model)[1]
    declared = float(lam.ub)
    proposed_caps, adopted_caps = [], []
    proposals = []
    apply_lift = _publication.apply_lift

    def rewrite(source, **kwargs):
        # Force a tracked replacement of this fixture while preserving its rows.
        proposed_caps.append(float(source._variables[lam._index].ub))
        proposed = source.clone()
        proposals.append(proposed)
        return proposed, []

    def watch_lift(source, proposed):
        restored = _publication.is_lifted()
        result = apply_lift(source, proposed)
        if proposed is not source and any(proposed is p for p in proposals):
            assert not restored
            adopted_caps.append(float(source._variables[lam._index].ub))
        return result

    monkeypatch.setattr(soc, "rewrite_squared_soc_rows", rewrite)
    monkeypatch.setattr(_publication, "apply_lift", watch_lift)
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    result = model.solve(time_limit=30, max_nodes=1, threads=1, deterministic=True)
    markers = _nuclear_markers(capfd.readouterr().out)
    assert [line.split(" seconds=")[0] for line in markers] == [
        "[feature] name=nuclear-root-bounds applicable=1 acted=0",
        "[feature] name=nuclear-root-bounds applicable=1 acted=0",
        "[feature] name=nuclear-root-bounds applicable=1 acted=1",
    ]
    assert markers[-1].endswith("seconds=0.000000")
    assert proposed_caps == [upper, declared]
    assert adopted_caps == [declared]
    assert result.bound_valid and result.bound == -upper
    assert float(lam.ub) == declared


@pytest.mark.integration
def test_enclosing_row_guard_still_refuses_nuclear_copy(monkeypatch):
    from discopt.solver import solve_model
    from discopt.solvers import _publication

    model, lam = _reload_model()
    declared = float(lam.ub)
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")

    with pytest.raises(_publication.LiftedRowsRefused) as refusal:
        with _publication.require_unlifted_rows() as guard:
            solve_model(model, time_limit=30, max_nodes=1, threads=1, deterministic=True)

    assert refusal.value.guard is guard
    assert float(lam.ub) == declared and not _publication.is_lifted()


@pytest.mark.integration
def test_with_the_switch_off_nothing_is_reported(monkeypatch, capfd):
    import discopt._relax.nuclear_root_bounds as feature

    def never(*args, **kwargs):
        raise AssertionError("the recognizer ran with the switch off")

    monkeypatch.setattr(feature, "eigenvalue_bound", never)
    model, _ = _reload_model()
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "0")
    model.solve(time_limit=1, max_nodes=1)
    assert "nuclear-root-bounds" not in capfd.readouterr().out


@pytest.mark.integration
def test_the_replacement_is_on_by_default(monkeypatch, capfd):
    model, _ = _reload_model()
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.delenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", raising=False)
    model.solve(time_limit=5, max_nodes=1)
    assert "[feature] name=nuclear-root-bounds applicable=1 acted=1 " in capfd.readouterr().out


def _donor_model(kind=2, duplicate=False, scale=1.0, late_loss=False, rate=0.1):
    m = dm.Model()
    n, nt = 2, 3
    k = [[m.continuous(f"fuel{i}_{t}", lb=0.12) for t in range(nt)] for i in range(n)]
    phi = [
        [
            m.continuous(f"flux{i}_{t}", lb=(0.01 if not late_loss or (i == 0 and t == 1) else 0.0))
            for t in range(nt)
        ]
        for i in range(n)
    ]
    lam = [m.continuous(f"eigen{t}", lb=0) for t in range(nt)]
    m.minimize(-lam[-1])
    for i in range(n):
        for t in range(nt - 1):
            m.subject_to(k[i][t + 1] == k[i][t] - rate * k[i][t] * phi[i][t])
    for t in range(nt):
        for i in range(n):
            m.subject_to(lam[t] * phi[i][t] == sum(0.5 * k[j][t] * phi[j][t] for j in range(n)))
            m.subject_to(k[i][t] * phi[i][t] <= 0.6)
        m.subject_to(sum(k[i][t] * phi[i][t] for i in range(n)) == 1)
    for i in range(n):
        f = m.binary(f"fresh{i}")
        # Only node zero can donate in the late-loss fixture.
        donor = range(1) if late_loss else range(n)
        ys = [m.binary(f"donor{i}_{j}") for j in donor]
        if kind == 2:
            amount = sum(y * k[j][-1] for j, y in zip(donor, ys))
        else:
            zs = [m.continuous(f"amount{i}_{j}", lb=0) for j in donor]
            for j, z in zip(donor, zs):
                y = ys[0] if duplicate else ys[j]
                m.subject_to(z <= 1.2 * y)
                m.subject_to(z <= k[j][-1])
            amount = sum(zs)
        m.subject_to(scale * (k[i][0] - 1.2 * f - amount) == 0)
        m.subject_to(f + sum(ys) == 1)
    return m


@pytest.mark.unit
@pytest.mark.parametrize("kind", [2, 3])
def test_both_donor_formulations_publish_containing_bounds(kind):
    model = _donor_model(kind)
    match = _bound(model)
    assert match is not None and 1.2 <= match[1] < 1.3


@pytest.mark.unit
def test_reused_amount_selector_is_refused_before_indexing():
    assert _bound(_donor_model(3, duplicate=True)) is None


@pytest.mark.unit
def test_copy_contraction_uses_the_late_loss_of_potential_donors():
    assert _bound(_donor_model(2, late_loss=True)) is not None


@pytest.mark.unit
def test_scaled_amount_reload_pays_its_original_residual_allowance():
    # The exact fuel cap is 1.2; this tiny row scale admits much larger
    # original-space fuel and must never preserve the unprotected cap.
    value = _bound(_donor_model(3, scale=2.0**-22))
    assert value is None or value[1] > 2.0


@pytest.mark.unit
def test_continuous_selector_copies_are_recognized_and_paid():
    from discopt.modeling.core import BinaryOp, UnaryOp, Variable

    model = _donor_model(2)
    # Replace the selectors in each reload expression by explicit free copies.
    index = {id(v): v for v in model._variables if v.var_type.name in ("INTEGER", "BINARY")}
    copies = {
        key: model.continuous("copy_" + v.name, lb=-1e20, ub=1e20) for key, v in index.items()
    }
    for key, v in index.items():
        model.subject_to(copies[key] == v)

    def replace(node):
        if type(node) is Variable:
            return copies.get(id(node), node)
        if type(node) is BinaryOp:
            return BinaryOp(node.op, replace(node.left), replace(node.right))
        if type(node) is UnaryOp:
            return UnaryOp(node.op, replace(node.operand))
        if type(node) is SumOverExpression:
            return SumOverExpression([replace(x) for x in node.terms])
        return node

    # Copy only rows involving initial fuel and a selector product, not aliases.
    for con in model._constraints[:]:
        body = con.body
        if type(body) is BinaryOp and "fuel" in str(body) and "donor" in str(body):
            con.body = replace(body)
    assert _bound(model) is not None


@pytest.mark.unit
def test_fixed_vector_solve_has_no_arbitrary_start_dependence():
    from discopt._relax.nuclear_certificate import Certificate, Refuse, spacing
    from discopt._relax.nuclear_root_bounds import _Work

    cert = Certificate(
        [Fraction(1)] * 2,
        [{0: Fraction(2)}, {1: Fraction(1)}],
        [Fraction(0)] * 2,
        [Fraction(1)] * 2,
        Fraction(1),
        Fraction(1),
        Fraction(1),
        [Fraction(0)] * 2,
        [Fraction(0)] * 2,
        Fraction(0),
        Fraction(0),
        _Work(time.perf_counter() + 5),
    )
    assert cert.vector_bound([1.0, 1.0]) == 2
    with pytest.raises(Refuse):
        cert.vector_bound([0.0, 0.0])
    assert spacing([Fraction(3, 5), Fraction(9, 20), Fraction(1)]) == Fraction(1, 20)


@pytest.mark.unit
@pytest.mark.parametrize("deterministic, expected", [(False, 1.0), (True, 40.0)])
def test_proposal_lp_respects_deterministic_mode_and_the_caller_wall(
    monkeypatch, deterministic, expected
):
    import dataclasses
    from types import SimpleNamespace

    import scipy.optimize
    from discopt import solver
    from discopt._relax.nuclear_certificate import Certificate
    from discopt._relax.nuclear_root_bounds import _Work

    original = solver._tuning
    monkeypatch.setattr(
        solver, "_tuning", lambda: dataclasses.replace(original(), deterministic=deterministic)
    )
    monkeypatch.setattr(time, "perf_counter", lambda: 100.0)
    seen = []

    def proposal(*args, **kwargs):
        seen.append(kwargs["options"]["time_limit"])
        return SimpleNamespace(success=False)

    monkeypatch.setattr(scipy.optimize, "linprog", proposal)
    cert = Certificate(
        [Fraction(1)] * 2,
        [{0: Fraction(2)}, {1: Fraction(1)}],
        [Fraction(0)] * 2,
        [Fraction(1)] * 2,
        Fraction(1),
        Fraction(1),
        Fraction(1),
        [Fraction(0)] * 2,
        [Fraction(0)] * 2,
        Fraction(0),
        Fraction(0),
        _Work(150.0),
    )
    token = solver._ROLE1_DEADLINE.set(140.0)
    try:
        assert cert._proposal_lp(Fraction(2)) == 2
    finally:
        solver._ROLE1_DEADLINE.reset(token)
    assert seen == [expected] * 32


@pytest.mark.integration
@pytest.mark.parametrize("unbounded", [False, True])
def test_switch_on_preserves_non_nuclear_results_including_missing_bounds(monkeypatch, unbounded):
    """The feature neither enables another pass nor assumes a finite answer."""
    answers = []
    for enabled in ("0", "1", "0"):
        monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", enabled)
        model = dm.Model()
        x = model.continuous("x", lb=0, ub=math.inf if unbounded else 1)
        model.minimize(-x)
        result = model.solve(time_limit=10, threads=1, deterministic=True, max_nodes=3)
        answers.append(
            (
                result.status,
                result.objective,
                result.bound,
                getattr(result, "node_count", None),
                result.gap_certified,
            )
        )
    assert answers[0] == answers[1] == answers[2]
    if unbounded:
        assert answers[1][1] is None and answers[1][2] is None


@pytest.mark.unit
def test_native_accepted_reload_error_is_inside_the_published_bound():
    import numpy as np
    from discopt.validation.feasibility import verify_point

    rate = 2.0**-30
    model = _donor_model(3, rate=rate)
    fuel = [1.2 + 5e-7 - t * rate * 0.5 for t in range(3)]
    point = []
    for variable in model._variables:
        name = variable.name
        if name.startswith("fuel"):
            value = fuel[int(name.rsplit("_", 1)[1])]
        elif name.startswith("flux"):
            value = 0.5 / fuel[int(name.rsplit("_", 1)[1])]
        elif name.startswith("eigen"):
            value = fuel[int(name[-1])]
        else:
            value = 1.0 if name.startswith("fresh") else 0.0
        point.append(value)
    verdict = verify_point(model, np.asarray(point))
    assert verdict.ok, verdict.reason
    assert fuel[-1] > 1.2
    assert _bound(model)[1] >= fuel[-1]


@pytest.mark.unit
@pytest.mark.parametrize("old,valid", [(None, False), (100.0, False), (-3.0, True)])
def test_independent_bound_survives_none_or_invalid_solver_bound(old, valid):
    from discopt._relax.nuclear_root_bounds import retain_bound
    from discopt.modeling.core import SolveResult

    result = SolveResult(
        status="time_limit", objective=None, bound=old, bound_valid=valid, gap_certified=False
    )
    assert retain_bound(result, -1.25)
    assert result.bound == result.root_bound == -1.25
    assert result.bound_valid and result.bound_source == "root_relaxation"
    assert result.objective is None and result.gap is None and not result.gap_certified


@pytest.mark.unit
def test_independent_bound_preserves_a_stronger_valid_bound_and_infeasibility():
    from discopt._relax.nuclear_root_bounds import retain_bound
    from discopt.modeling.core import SolveResult

    result = SolveResult(
        status="time_limit",
        objective=None,
        bound=-1.0,
        bound_valid=True,
        bound_source="bnb_tree",
        gap_certified=False,
    )
    assert not retain_bound(result, -1.25)
    assert result.bound == -1.0 and result.bound_source == "bnb_tree"
    result = SolveResult(status="infeasible", objective=None, bound=None)
    assert not retain_bound(result, -1.25) and result.bound is None


@pytest.mark.unit
def test_nested_certificate_scopes_do_not_share_bounds(monkeypatch):
    import discopt.solver as solver
    from discopt.modeling.core import SolveResult

    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")

    with solver._nuclear_bound_scope():
        solver._publish_nuclear_bound(-7.0)
        with solver._nuclear_bound_scope():
            solver._publish_nuclear_bound(-3.0)
            result = SolveResult(status="time_limit", gap_certified=False)
            solver._retain_nuclear_result(result)
            assert result.bound == -3.0
        assert solver._NUCLEAR_BOUND.get().objective_lower == -7.0
        result = SolveResult(status="time_limit", gap_certified=False)
        solver._retain_nuclear_result(result)
        assert result.bound == -7.0
    assert solver._NUCLEAR_BOUND.get() is None


@pytest.mark.unit
@pytest.mark.parametrize("failure", [MemoryError, ValueError])
def test_proposal_failure_keeps_a_certified_bound_and_the_model(monkeypatch, failure):
    import scipy.optimize

    model, variable = _reload_model()
    before = float(variable.ub)

    def refuse(*args, **kwargs):
        raise failure("simulated LP workspace refusal")

    monkeypatch.setattr(scipy.optimize, "linprog", refuse)
    assert _bound(model) is not None
    assert float(variable.ub) == before


@pytest.mark.unit
def test_unsupported_numeric_row_side_refuses():
    model, _ = _reload_model()
    model._constraints[0].rhs = None
    assert _bound(model) is None


@pytest.mark.integration
def test_clone_allocation_refusal_keeps_only_the_independent_certificate(monkeypatch):
    model = _donor_model(3)
    original_clone = model.clone
    calls = []

    def fail_once():
        if not calls:
            calls.append(True)
            raise MemoryError("simulated clone refusal")
        return original_clone()

    monkeypatch.setattr(model, "clone", fail_once)
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    result = model.solve(time_limit=1, max_nodes=0, threads=1, deterministic=True)
    assert calls
    assert result.bound is not None and result.bound_valid
    assert result.bound <= -1.2
    assert all(float(v.ub) > 10 for v in model._variables if v.name.startswith("eigen"))


@pytest.mark.unit
def test_objective_cancellation_cannot_authorize_an_eigenvalue_floor():
    import numpy as np
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    model, eigenvalue = _reload_model()
    model.minimize((1e20 * eigenvalue + eigenvalue) - 1e20 * eigenvalue - 2 * eigenvalue)
    point = np.zeros(len(model._variables))
    point[next(i for i, v in enumerate(model._variables) if v is eigenvalue)] = 1.0
    assert TapeNLPEvaluator(model).evaluate_objective(point) == -2.0
    assert _bound(model) is None


@pytest.mark.unit
@pytest.mark.parametrize("form", ["unit", "zero", "sum"])
def test_exact_unit_objective_programs_are_recognized(form):
    model, eigenvalue = _reload_model()
    expression = (
        -1.0 * eigenvalue
        if form == "unit"
        else 0.0 - eigenvalue
        if form == "zero"
        else SumOverExpression([Constant(0.0), -eigenvalue])
    )
    model.minimize(expression)
    assert _bound(model) is not None


def _accepted(model, values):
    import numpy as np
    from discopt.validation.feasibility import verify_point

    point = np.asarray([values[v.name] for v in model._variables])
    assert verify_point(model, point).ok


@pytest.mark.unit
@pytest.mark.parametrize("role", ["flux", "fuel", "shared", "average"])
def test_accepted_physical_alias_cannot_change_a_role_or_its_domain(role):
    model = dm.Model()
    fuel = [[1.2, 1.205, 1.205], [1.205, 1.190, 1.180]]
    power = [[-0.5, 0.0, 1.0], [1.5, 1.0, 0.0]]
    if role == "fuel":
        fuel = [[1.2, 1.195, 1.190], [1.190, 1.185, 1.180]]
        power = [[0.5, 0.5, 1.0], [0.5, 0.5, 0.0]]
    values = {}
    k = {}
    phi = {}
    selectors = {}
    for i in range(2):
        for t in range(3):
            k[i, t] = model.continuous(
                f"k{i}{t}", lb=-100 if role == "fuel" and (i, t) == (0, 0) else 0
            )
            phi[i, t] = model.continuous(f"p{i}{t}", lb=-100 if role != "fuel" and t < 2 else 0)
            values[f"k{i}{t}"] = fuel[i][t]
            values[f"p{i}{t}"] = power[i][t] / fuel[i][t]
        for name in ["f", "h"]:
            selectors[i, name] = model.binary(f"{name}{i}")
            values[f"{name}{i}"] = float((i == 0) == (name == "f"))
    average = model.continuous("average", lb=-10, ub=10)
    lam = model.continuous("lambda", lb=0)
    model.minimize(-lam)
    values.update(average=fuel[0][-1], **{"lambda": fuel[0][-1]})
    for i in range(2):
        for t in range(2):
            model.subject_to(k[i, t + 1] == k[i, t] - 0.01 * phi[i, t] * k[i, t])
        model.subject_to(lam * phi[i, 2] == phi[i, 2] * k[i, 2])
        model.subject_to(k[i, 0] == 1.2 * selectors[i, "f"] + selectors[i, "h"] * average)
        model.subject_to(selectors[i, "f"] + selectors[i, "h"] == 1)
    for t in range(3):
        for i in range(2):
            model.subject_to(phi[i, t] * k[i, t] <= 2)
        model.subject_to(sum(phi[i, t] * k[i, t] for i in range(2)) == 1)
    for name in ["f", "h"]:
        model.subject_to(sum(selectors[i, name] for i in range(2)) == 1)
    model.subject_to(average == sum(selectors[i, "f"] * k[i, 2] for i in range(2)))
    targets = (
        [phi[i, t] for i in range(2) for t in range(2)]
        if role == "flux"
        else [k[0, 0]]
        if role == "fuel"
        else [average]
        if role == "average"
        else [phi[0, 0], phi[0, 1]]
    )
    root = model.binary("alias_root")
    values[root.name] = 0.0
    for j, target in enumerate(targets):
        binary = root if role == "shared" or j == 0 else model.binary(f"alias_root{j}")
        values[binary.name] = 0.0
        model.subject_to(2.0**-50 * (target - binary) == 0)
    _accepted(model, values)
    assert _bound(model) is None


@pytest.mark.unit
@pytest.mark.parametrize("mixed", [False, True])
def test_f3_fresh_only_node_must_have_one_fresh_selector(mixed):
    model = dm.Model()
    values = {}
    rate = 2.0**-30
    k = [[model.continuous(f"k{i}{t}", lb=0.12) for t in range(3)] for i in range(2)]
    p = [[model.continuous(f"p{i}{t}", lb=0) for t in range(3)] for i in range(2)]
    lam = model.continuous("lambda", lb=0)
    model.minimize(-lam)
    for i in range(2):
        count = 1 if mixed and i == 1 else 1000
        roots = [model.binary(f"f{i}_{j}") for j in range(count)]
        copies = [model.continuous(f"c{i}_{j}", lb=-10, ub=10) for j in range(count)]
        for j, (root, copy) in enumerate(zip(roots, copies)):
            model.subject_to(copy == root)
            values[root.name] = float(j == 0)
            values[copy.name] = float(j == 0) + 9e-7
        rhs = SumOverExpression([1.2 * c for c in copies])
        if mixed and i == 1:
            y = model.binary("donor")
            z = model.continuous("amount", lb=0)
            model.subject_to(z <= 1.2 * y)
            model.subject_to(z <= k[0][-1])
            model.subject_to(roots[0] + y == 1)
            rhs = rhs + z
            values.update(donor=0.0, amount=0.0)
        else:
            model.subject_to(SumOverExpression(roots) == 1)
        model.subject_to(k[i][0] == rhs)
        for t in range(3):
            power = (1.0 if i == 0 else 0.0) if mixed else 0.5
            fuel = 1.2 * (1 + count * 9e-7) - t * rate * power
            values[k[i][t].name] = fuel
            values[p[i][t].name] = power / fuel
            model.subject_to(k[i][t] * p[i][t] <= (2.0 if mixed else 0.6))
            if t < 2:
                model.subject_to(k[i][t + 1] == k[i][t] - rate * k[i][t] * p[i][t])
        rhs = k[i][-1] * p[i][-1] if mixed else sum(0.5 * k[j][-1] * p[j][-1] for j in range(2))
        model.subject_to(lam * p[i][-1] == rhs)
    for t in range(3):
        model.subject_to(sum(k[i][t] * p[i][t] for i in range(2)) == 1)
    values["lambda"] = values["k02"]
    _accepted(model, values)
    assert values["lambda"] > 1.201
    assert _bound(model) is None


def _boundary_toy(kind, scale, error):
    model = dm.Model()
    values = {}
    variables = {}
    rate = 2.0**-20 if kind == 3 else 0.1

    def var(name, lb=0, ub=100, binary=False):
        v = model.binary(name) if binary else model.continuous(name, lb=lb, ub=ub)
        variables[name] = v
        return v

    lam = var("lambda")
    model.minimize(-lam)
    for i in range(2):
        for t in range(2):
            var(f"k{i}{t}", 0.1, 10)
            var(f"p{i}{t}", 0.5 if kind == 2 and t == 0 else 0)
        f = var(f"f{i}", binary=True)
        y = var(f"y{i}", binary=True)
        model.subject_to(f + y == 1)
        values[f.name] = 1.0
        values[y.name] = 0.0
        if kind == 3:
            z = var(f"z{i}", ub=10)
            model.subject_to(z <= 1.2 * y)
            values[z.name] = 0.0
        else:
            x = var(f"x{i}", -1, 2)
            model.subject_to(scale * (x - y) == 0)
            values[x.name] = error / scale
    for i in range(2):
        k0 = variables[f"k{i}0"]
        k1 = variables[f"k{i}1"]
        p0 = variables[f"p{i}0"]
        p1 = variables[f"p{i}1"]
        amount = variables[f"z{i}"] if kind == 3 else variables[f"x{i}"] * variables[f"k{1 - i}1"]
        model.subject_to(k0 == 1.2 * variables[f"f{i}"] + amount)
        model.subject_to(k1 == k0 - rate * k0 * p0)
        for t in range(2):
            model.subject_to(variables[f"k{i}{t}"] * variables[f"p{i}{t}"] <= 1.5)
        es = scale if kind == 3 else 1.0
        model.subject_to(es * (lam * p1 - k1 * p1) == 0)
        terminal = (1.2 + error - rate * (1 + error) + error) / (
            1 - (error / scale if kind == 2 else 0)
        )
        initial = terminal + rate * (1 + error) - error
        values.update(
            {
                k0.name: initial,
                k1.name: terminal,
                p0.name: (1 + error) / initial,
                p1.name: (1 + error) / terminal,
            }
        )
    for t in range(2):
        model.subject_to(
            0.5 * sum(variables[f"k{i}{t}"] * variables[f"p{i}{t}"] for i in range(2)) == 1
        )
    values["lambda"] = terminal + error / (scale if kind == 3 else 1.0) / values["p01"]
    return model, values


@pytest.mark.unit
@pytest.mark.parametrize("kind,scale", [(3, 1e-4), (2, 1e-2)])
def test_accepted_eigen_normalization_and_copy_errors_are_contained(kind, scale):
    model, values = _boundary_toy(kind, scale, 5e-7)
    if kind == 3:
        # The original verifier's distance cap is stricter than its absolute
        # row allowance on a scaled eigen equation.
        values["lambda"] = values["k01"] + 5e-9 / scale / values["p01"]
        assert values["lambda"] > 1.20004
    _accepted(model, values)
    match = _bound(model)
    assert match is not None and match[1] >= values["lambda"]
    if kind == 2:
        from discopt._relax.nuclear_root_bounds import _recognize, _Work

        _, (_, detail) = _recognize(model, _Work(time.perf_counter() + 60))
        assert detail["fuel_upper"] >= max(values["k00"], values["k10"])


@pytest.mark.integration
def test_nuclear_clone_records_soc_rows_on_the_callers_model(monkeypatch):
    import discopt._relax.nuclear_root_bounds as feature
    import discopt._relax.soc_rewrite as soc

    model = dm.Model()
    carrier = model.continuous("carrier", lb=0, ub=10)
    model.minimize(-carrier)
    model.subject_to(carrier <= 9)
    records = []
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    monkeypatch.setattr(soc, "rewrite_squared_soc_rows", lambda m, **kwargs: (m, ["test row"]))

    def record(owner, rows):
        records.append(owner)
        raise RuntimeError("stop after SOC ownership observation")

    monkeypatch.setattr(soc, "record_squared_soc_rows", record)
    # Use the actual carrier index so that the hook makes its ordinary clone.
    index = 0
    monkeypatch.setattr(feature, "eigenvalue_bound", lambda m, **kwargs: (index, 1.3))
    with pytest.raises(RuntimeError, match="SOC ownership observation"):
        model.solve(time_limit=5, threads=1)
    assert records == [model]


@pytest.mark.unit
@pytest.mark.parametrize(
    "route", ["logspace", "binary_aliases", "integer_quadratic", "pounce", "deadline"]
)
def test_independent_bound_survives_main_early_routes(monkeypatch, route):
    import discopt._relax.nuclear_root_bounds as feature
    import discopt.solver as solver
    from discopt.modeling.core import SolveResult

    model = dm.Model()
    x = model.continuous("carrier", lb=0, ub=10)
    model.minimize(-x)
    model.subject_to(x <= 9)
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    monkeypatch.setenv("DISCOPT_FRACTIONAL_HOMOGENIZATION", "0")
    monkeypatch.setenv("DISCOPT_COMPOSITE_ENVELOPES", "0")
    monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", "0")
    monkeypatch.setattr(feature, "eigenvalue_bound", lambda *a, **k: (0, 1.3))
    result = SolveResult(status="time_limit", objective=None, bound=None, bound_valid=False)
    options = {}
    if route == "logspace":
        import discopt.gp.logspace as logspace

        monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", "1")
        monkeypatch.setattr(logspace, "solve_augmented", lambda *a, **k: result)
    elif route == "binary_aliases":
        monkeypatch.setattr(solver, "_binary_aliases_requested", lambda: True)
        monkeypatch.setattr(solver, "_solve_with_binary_aliases", lambda *a, **k: result)
    elif route == "integer_quadratic":
        import discopt._relax.integer_quadratic as iq

        monkeypatch.setattr(iq, "default_route", lambda *a, **k: True)
        monkeypatch.setattr(iq, "try_solve", lambda *a, **k: result)
    elif route == "pounce":
        options["solver"] = "pounce"
        monkeypatch.setattr(solver, "_solve_pounce_route", lambda *a, **k: result)
    else:
        monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "0")
        monkeypatch.setenv("DISCOPT_GRID_COUNTS", "0")
        monkeypatch.setenv("DISCOPT_REFLECTION_RESCUE", "0")
        monkeypatch.setenv("DISCOPT_DIAGONAL_ATTAINMENT", "0")
        monkeypatch.setenv("DISCOPT_FINITE_FIBERS", "0")
        monkeypatch.setattr(solver, "_declared_box_tightening", lambda *a, **k: None)
        monkeypatch.setattr(solver, "_check_finite_bounds", lambda *a, **k: None)
        # Exhaust the role-1 budget after the certificate, at a mandatory phase.
        monkeypatch.setattr(solver, "_check_model_scaling", lambda *a, **k: time.sleep(0.03))
        options["time_limit"] = 0.02
    answer = solver.solve_model(model, threads=1, **options)
    from discopt import _solve_features
    if _solve_features.AVAILABLE[_solve_features.NUCLEAR]:
        assert answer.bound_valid and answer.bound >= -1.3
    else:
        assert not answer.bound_valid and answer.bound is None
    assert answer.objective is None and not answer.gap_certified
    assert float(x.ub) == 10
    assert solver._NUCLEAR_BOUND.get() is None


@pytest.mark.unit
def test_exception_restores_the_solve_certificate_scope(monkeypatch):
    import discopt._relax.nuclear_root_bounds as feature
    import discopt.solver as solver

    model, _ = _reload_model()
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")

    def fail(*a, **k):
        solver._publish_nuclear_bound(-5.0)
        raise RuntimeError("capture failed")

    monkeypatch.setattr(feature, "eigenvalue_bound", fail)
    with pytest.raises(RuntimeError, match="capture failed"):
        solver.solve_model(model)
    assert solver._NUCLEAR_BOUND.get() is None


@pytest.mark.unit
def test_solve_entry_frames_match_baseline_and_approved_owner_layout():
    import inspect

    import discopt.solver as solver
    from discopt.modeling.core import Model

    # CPython callback performance depends on these frame sizes. Compare the
    # baseline-sized entry bodies and accepted ownership wrapper, including stack slots.
    def layout(fn):
        c = fn.__code__
        return c.co_nlocals, c.co_stacksize, len(c.co_cellvars), len(c.co_freevars)

    assert layout(inspect.unwrap(solver.solve_model)) == (995, 22, 58, 0)
    assert layout(inspect.unwrap(Model.solve)) == (144, 12, 20, 0)
    fn = solver.solve_model
    # Enabled chordal delivery adds an outer caller; locate the native owner
    # whose frame this feature promises to preserve.
    while fn.__code__.co_qualname != "_solve_leaves_model_unchanged.<locals>.wrapper":
        fn = fn.__wrapped__
    assert layout(fn) == (13, 8, 0, 1)


@pytest.mark.unit
def test_deep_recursion_worker_returns_its_independent_certificate(monkeypatch):
    import sys

    import discopt.solver as solver
    from discopt._relax.convexity.rules import _run_with_deep_recursion
    from discopt.modeling.core import _PREWORK, SolveResult, last_solve_prework_seconds

    monkeypatch.setattr(_PREWORK, "seconds", 1.0)

    def prepare():
        solver._publish_nuclear_bound(-2.0)
        solver._charge_nuclear_prework(2.0)

    with solver._nuclear_bound_scope():
        _run_with_deep_recursion(prepare, depth_need=sys.getrecursionlimit() + 100)
        result = SolveResult(status="time_limit", bound=None, bound_valid=False)
        solver._retain_nuclear_result(result)
        assert result.bound == -2.0 and result.bound_valid
        assert last_solve_prework_seconds() == 3.0
        solver._retain_nuclear_result(result)
        assert last_solve_prework_seconds() == 3.0
    assert solver._NUCLEAR_BOUND.get() is None


@pytest.mark.unit
@pytest.mark.parametrize("accepted", [False, True])
def test_gate_budget_and_prework_are_charged_only_on_acceptance(monkeypatch, accepted):
    import discopt._relax.nuclear_root_bounds as feature
    import discopt.solver as solver

    # This test measures nuclear preparation alone.
    monkeypatch.setattr(solver, "_mixfix_prepare", None)
    from discopt.modeling.core import _PREWORK, SolveResult, last_solve_prework_seconds

    clock = [100.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    monkeypatch.setenv("DISCOPT_FRACTIONAL_HOMOGENIZATION", "0")
    monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", "0")
    monkeypatch.setenv("DISCOPT_SHARED_SERVICE_PERSPECTIVE", "0")
    monkeypatch.setattr(_PREWORK, "seconds", 0.0)
    seen = []

    def gate(model, **kwargs):
        clock[0] += 2.0
        return (0, 1.3) if accepted else None

    def route(model, *args, **kwargs):
        seen.append(kwargs["time_limit"])
        return SolveResult(status="unknown")

    monkeypatch.setattr(feature, "eigenvalue_bound", gate)
    monkeypatch.setattr(solver, "_solve_pounce_route", route)
    from discopt import _solve_features
    admitted = accepted and _solve_features.AVAILABLE[_solve_features.NUCLEAR]
    for switch in ("0", "1"):
        monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", switch)
        m = dm.Model()
        x = m.continuous("carrier", lb=0, ub=10)
        m.minimize(-x)
        m.solve(solver="pounce", time_limit=20, threads=1)
        assert last_solve_prework_seconds() == (2.0 if admitted and switch == "1" else 0.0)
    assert seen == [20.0, 18.0 if admitted else 20.0]


@pytest.mark.unit
@pytest.mark.parametrize("raises", [False, True])
def test_nuclear_clone_restores_partition_request_for_the_next_solve(monkeypatch, raises):
    import discopt._relax.nuclear_root_bounds as nuclear
    import discopt._relax.soc_rewrite as soc
    import discopt.solver as solver
    import discopt.solvers.partition_patterns as partition

    if not solver._PARTITION_PATTERNS:
        pytest.skip("requires the import-time partition switch")
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    monkeypatch.setenv("DISCOPT_FRACTIONAL_HOMOGENIZATION", "0")
    monkeypatch.setenv("DISCOPT_LOG_SPACE_MONOMIALS", "0")
    monkeypatch.setenv("DISCOPT_SHARED_SERVICE_PERSPECTIVE", "0")
    attempts = []
    routed = []

    def bound(model, **kwargs):
        return (0, 1.3) if model.name == "nuclear-clone" else None

    def attempt(model, seconds, **kwargs):
        attempts.append(model.name)
        raise partition.Refusal("controlled structural refusal")

    def rewrite(model, **kwargs):
        routed.append(model)
        if raises and model.name == "nuclear-clone":
            raise RuntimeError("failure after nuclear cloning")
        return model, []

    monkeypatch.setattr(nuclear, "eigenvalue_bound", bound)
    monkeypatch.setattr(partition, "attempt", attempt)
    monkeypatch.setattr(soc, "rewrite_squared_soc_rows", rewrite)
    m = dm.Model("nuclear-clone")
    x = m.continuous("carrier", lb=0, ub=10)
    m.minimize(-x)
    try:
        if raises:
            with pytest.raises(RuntimeError, match="after nuclear cloning"):
                solver.solve_model(m, time_limit=20)
        else:
            solver.solve_model(m, time_limit=20)
        from discopt import _solve_features
        assert routed
        available = _solve_features.AVAILABLE[_solve_features.NUCLEAR]
        assert (routed[0] is not m) == available
        assert attempts == ([] if available else ["nuclear-clone"])
        assert partition._ACTIVE_REQUEST.get() is None
        later = dm.Model("later-solve")
        y = later.continuous("y", lb=0, ub=1)
        later.minimize(y)
        attempts.clear()
        solver.solve_model(later, time_limit=20)
        assert attempts == ["later-solve"]
        assert partition._ACTIVE_REQUEST.get() is None
    finally:
        partition._ACTIVE_REQUEST.set(None)


def test_unpublishable_proposal_preserves_time_limit(monkeypatch):
    from fractions import Fraction as Q
    import discopt.solver as solver
    from discopt._relax import nuclear_root_bounds as feature
    from discopt.modeling.core import SolveResult

    model = _donor_model(3)
    model._variables[0].lb, model._variables[0].ub = 2.0, 4.0
    original = 30.0
    clock = [100.0]
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    monkeypatch.setattr(solver.time, "perf_counter", lambda: clock[0])

    def unusable(*args, **kwargs):
        clock[0] += 3.0
        return 0, (Q(1), {})

    def native(model, **kwargs):
        assert kwargs["time_limit"] == original
        return SolveResult(status="time_limit")

    monkeypatch.setattr(feature, "_recognize", unusable)
    monkeypatch.setattr(solver, "_solve_pounce_route", native)
    solver.solve_model(model, solver="pounce", time_limit=original)


@pytest.mark.integration
def test_a_start_point_beyond_the_bound_refuses_before_tightening(monkeypatch, capfd):
    model, lam = _reload_model()
    upper = _bound(model)[1]
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    result = model.solve(time_limit=5, max_nodes=1, initial_solution={lam: upper + 1.0})
    assert "[feature] name=nuclear-root-bounds applicable=1 acted=0 " in capfd.readouterr().out
    assert result.bound is None or result.bound < -upper
