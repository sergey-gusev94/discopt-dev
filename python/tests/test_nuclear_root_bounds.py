"""The nuclear eigenvalue bound: recognition, refusal, the exact value and the switch."""

import math
import time
from fractions import Fraction

import discopt.modeling as dm
import pytest
from discopt._relax.nuclear_root_bounds import BETA, eigenvalue_bound
from discopt.modeling.core import Constant, SumOverExpression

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
    lam = {t: m.continuous(f"lam{t}", lb=lam_lb) for t in times}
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


def _expected_bound():
    a = [sum(Fraction(V[i]) * Fraction(K) * Fraction(G[i][j]) for i in range(2)) for j in range(2)]
    exact = BETA + sum(
        Fraction(PEAK) * max(Fraction(0), a[i] - BETA * Fraction(V[i])) for i in range(2)
    )
    return exact


def _bound(model):
    return eigenvalue_bound(model, deadline=time.perf_counter() + 60)


@pytest.mark.unit
def test_the_bound_is_the_exact_knapsack_value_rounded_up():
    model, lam = _reload_model()
    index, upper = _bound(model)
    exact = _expected_bound()
    assert model._variables[index] is lam
    assert Fraction(upper) >= exact
    assert Fraction(math.nextafter(upper, -math.inf)) < exact


@pytest.mark.unit
def test_rows_written_in_another_order_or_scale_are_recognized():
    model, _ = _reload_model()
    reference = _bound(model)
    model._constraints.reverse()
    for row in model._constraints:
        row.body = (-3 if row.sense == "==" else 2) * row.body
    assert _bound(model) == reference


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
def test_an_expired_deadline_is_refused():
    model, _ = _reload_model()
    assert eigenvalue_bound(model, deadline=time.perf_counter() - 1) is None


@pytest.mark.integration
def test_the_switch_bounds_the_solve_and_leaves_the_model_alone(monkeypatch, capfd):
    model, lam = _reload_model()
    upper = _bound(model)[1]
    declared = float(lam.ub)
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    result = model.solve(time_limit=5, max_nodes=1)
    assert "[feature] name=nuclear-root-bounds applicable=1 acted=1 " in capfd.readouterr().out
    # Without the bound this model has no finite dual bound at all.
    assert result.bound is not None and -upper - 1e-6 <= result.bound <= -upper + 1e-6
    assert float(lam.ub) == declared > upper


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
def test_the_bound_is_on_by_default(monkeypatch, capfd):
    model, _ = _reload_model()
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.delenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", raising=False)
    model.solve(time_limit=5, max_nodes=1)
    assert "[feature] name=nuclear-root-bounds applicable=1 acted=1 " in capfd.readouterr().out
