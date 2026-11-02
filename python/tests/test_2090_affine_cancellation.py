"""#2090: like terms that cancel in floats must not change the row being solved."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.exact_rows import rewrite_cancelled_affine_rows
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.smoke

M = 2.0**53


def _linear():
    """Exactly x + y == 3; the float sum reads it as y == 3 (13, not 10)."""
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    t = M * x
    m.subject_to(((t + x) - t) - x + x + y == 3)
    m.minimize(x + 2 * y + 7)
    return m, 10.0


def _coefficient():
    """Exactly 1.5 * z <= 3; the float sum reads it as z <= 3."""
    m = dm.Model()
    z = m.continuous("z", lb=0, ub=10)
    t = M * z
    m.subject_to(t + 0.5 * z - t + z <= 3)
    m.maximize(z)
    return m, 2.0


def _constant():
    """Exactly x + 1 <= 3; the float sum reads it as x <= 3."""
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    m.subject_to(x + M + 1.0 - M <= 3)
    m.maximize(x)
    return m, 2.0


def _objective():
    """The objective is exactly x; the float sum reads it as 0 (any x is optimal)."""
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    t = M * x
    m.minimize((t + x) - t)
    return m, 1.0


def _indexed():
    """The same cancellation on one element of a matrix variable."""
    m = dm.Model()
    x = m.continuous("x", shape=(2, 2), lb=0, ub=10)
    t = M * x[1, 0]
    m.subject_to(((t + x[1, 0]) - t) - x[1, 0] + x[1, 0] + x[0, 1] == 3)
    m.minimize(x[1, 0] + 2 * x[0, 1] + x[0, 0] + x[1, 1] + 7)
    return m, 10.0


def _minlp():
    """The last row is exactly 0 == 0. Floats read it as a0 == 0 (5000, not 4000)."""
    m = dm.Model()
    xs, selectors = [], []
    for i in range(2):
        x = m.continuous(f"x{i}", lb=3, ub=6)
        a, b = m.binary(f"a{i}"), m.binary(f"b{i}")
        m.subject_to(a + b == 1)
        m.subject_to(x == 3 * a + 6 * b)
        xs.append(x)
        selectors.append(a)
    m.subject_to(xs[0] + xs[1] <= 9)
    m.minimize(6000 / xs[0] + 12000 / xs[1])
    a = selectors[0]
    t = M * a
    m.subject_to(((t + a) - t) - a == 0)
    return m, 4000.0


@pytest.mark.parametrize("build", [_linear, _coefficient, _constant, _objective, _indexed, _minlp])
def test_solve_certifies_the_exact_optimum(build):
    m, optimum = build()
    r = m.solve(time_limit=60, threads=1)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(optimum, abs=1e-6)
    assert r.bound == pytest.approx(optimum, abs=1e-6)


def test_cancelled_row_that_is_exactly_infeasible_stays_infeasible():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    t = M * x
    m.subject_to(((t + x) - t) - x == 1)  # exactly 0 == 1
    m.minimize(x)
    assert m.solve(time_limit=20, threads=1).status == "infeasible"


def test_rows_read_from_nl_are_covered(tmp_path):
    """(((M*x + x) - M*x) - x) + x + y == 3, minimize x + 2*y + 7, as a .nl file."""
    path = tmp_path / "cancel.nl"
    path.write_text(
        """g3 1 1 0
 2 1 1 0 1
 1 0
 0 0
 1 0 0
 0 0 0 1
 0 0
 2 2
 0 0
 0 0 0 0 0
C0
o0
o1
o1
o0
o2
n9007199254740992
v0
v0
o2
n9007199254740992
v0
v0
v0
O0 0
n7
r
4 3
b
0 0 10
0 0 10
k1
1
J0 2
0 0
1 1
G0 2
0 1
1 2
"""
    )
    m = dm.from_nl(str(path))
    r = m.solve(time_limit=60, threads=1)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(10.0, abs=1e-6)
    assert getattr(m, "_source_nl_path", None) is None  # the file holds the row as written


def _sum_broadcasts_variable():
    """sum(t + x - t + y) <= 6 is sum(x) + 3 * y <= 6, so y <= 2."""
    m = dm.Model()
    x = m.continuous("x", shape=(3,), lb=0, ub=1)
    y = m.continuous("y", lb=0, ub=10)
    t = M * x
    m.subject_to(dm.sum(t + x - t + y) <= 6)
    m.maximize(y)
    return m, 2.0


def _sum_broadcasts_constant():
    """sum(t + x - t + 1) <= 6 is sum(x) + 3 <= 6, so sum(x) <= 3."""
    m = dm.Model()
    x = m.continuous("x", shape=(3,), lb=0, ub=10)
    t = M * x
    m.subject_to(dm.sum(t + x - t + 1) <= 6)
    m.maximize(dm.sum(x))
    return m, 3.0


def _cancellation_beside_a_broadcasting_sum():
    """sum(x + 1) + 0 <= 4 is sum(x) + 2 <= 4, so sum(x) <= 2."""
    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=0, ub=10)
    z = m.continuous("z", lb=0, ub=0)
    t = M * z
    m.subject_to(dm.sum(x + 1) + ((t + z) - t) - z <= 4)
    m.maximize(dm.sum(x))
    return m, 2.0


@pytest.mark.parametrize(
    "build",
    [_sum_broadcasts_variable, _sum_broadcasts_constant, _cancellation_beside_a_broadcasting_sum],
)
def test_broadcasting_sum_is_declined(build):
    m, _ = build()
    body = m._constraints[0].body
    assert rewrite_cancelled_affine_rows(m) == 0
    assert m._constraints[0].body is body


@pytest.mark.parametrize(
    "build", [_sum_broadcasts_variable, _cancellation_beside_a_broadcasting_sum]
)
def test_declined_broadcasting_sum_solves_correctly(build):
    m, optimum = build()
    r = m.solve(time_limit=60, threads=1)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(optimum, abs=1e-6)


@pytest.mark.xfail(strict=True, reason="a declined row keeps the float cancellation (30, not 3)")
def test_declined_cancelling_sum_is_still_wrong():
    m, optimum = _sum_broadcasts_constant()
    assert m.solve(time_limit=60, threads=1).objective == pytest.approx(optimum, abs=1e-6)


def test_sum_over_equal_shapes_is_still_rewritten():
    m = dm.Model()
    x = m.continuous("x", shape=(3,), lb=0, ub=10)
    y = m.continuous("y", shape=(3,), lb=0, ub=10)
    t = M * x
    m.subject_to(dm.sum(t + x - t + y) <= 6)  # exactly sum(x) + sum(y) <= 6
    m.maximize(dm.sum(x))
    assert rewrite_cancelled_affine_rows(m) == 1
    assert m.solve(time_limit=60, threads=1).objective == pytest.approx(6.0, abs=1e-6)


def test_evaluators_built_before_the_solve_do_not_keep_the_old_objective():
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    m.subject_to(x * x <= 4)
    m.minimize((M * x + x) - M * x)  # exactly x; the float sum reads it as 0
    assert verify_point(m, np.array([1.0]), with_objective=True).ok  # warms the tape cache
    r = m.solve(time_limit=30, threads=1)
    assert r.status == "optimal"
    assert r.gap_certified
    assert r.objective == pytest.approx(1.0, abs=1e-6)


def test_a_large_constant_does_not_hide_a_wrong_coefficient():
    """Exactly y == 1e13, so x is free; the float sum reads -x + y == 1e13, so x == 0."""
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=1e13)
    t = M * x
    m.subject_to(((t + x) - t) - x + y == 1e13)
    m.maximize(x)
    assert rewrite_cancelled_affine_rows(m) == 1
    assert m.solve(time_limit=30, threads=1).objective == pytest.approx(10.0, abs=1e-6)


def test_sos_rows_are_left_alone():
    """SOS rows have no body to read; a plain row beside them is still rewritten."""
    m = dm.Model()
    x = m.continuous("x", shape=(3,), lb=0, ub=1)
    m.sos1(x)
    sos = m._constraints[-1]
    t = M * x[0]
    m.subject_to(((t + x[0]) - t) - x[0] == 0)
    m.maximize(dm.sum(x))
    assert rewrite_cancelled_affine_rows(m) == 1
    assert m._constraints[0] is sos
    r = m.solve(time_limit=30, threads=1)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(1.0, abs=1e-6)


def _noise_row(body):
    """A row whose x coefficient is exactly 5.55e-17 and sums to 0 in floats."""
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    m.subject_to(body(x, x / 3 + x / 3 + x / 3 - x))
    m.maximize(x)
    return m, x


@pytest.mark.parametrize(
    "body",
    [lambda x, noise: noise >= 0, lambda x, noise: noise == 0, lambda x, noise: noise <= 0],
    ids=[">=", "==", "<="],
)
def test_rounding_noise_is_not_a_row(body):
    m, _ = _noise_row(body)
    r = m.solve(time_limit=30, threads=1)
    assert r.status == "optimal"
    assert r.gap_certified
    assert r.objective == pytest.approx(2.0, abs=1e-6)


def test_rounding_noise_does_not_reach_a_nonlinear_row():
    m, x = _noise_row(lambda x, noise: noise >= 0)
    y = m.continuous("y", lb=0, ub=2)
    m.subject_to(y * y <= x)
    m.maximize(y)
    r = m.solve(time_limit=30, threads=1)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(2**0.5, abs=1e-6)


def test_rounding_noise_beside_a_real_cancellation_keeps_its_running_value():
    """y's sum takes its exact value 0. x keeps 0.0, not the exact 5.55e-17."""
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=2)
    y = m.continuous("y", lb=1, ub=2)
    t = M * y
    m.subject_to(x / 3 + x / 3 + x / 3 - x + ((t + y) - t) - y >= 0)
    m.maximize(x)
    assert rewrite_cancelled_affine_rows(m) == 1
    r = m.solve(time_limit=30, threads=1)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(2.0, abs=1e-6)


def test_an_error_below_the_row_scale_stays_as_written():
    """Accepted: exactly 1e13 * y == 1e13, read as -x + 1e13 * y == 1e13 (see the module)."""
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=1)
    t = M * x
    m.subject_to(1e13 * y + ((t + x) - t) - x == 1e13)
    m.maximize(x)
    body = m._constraints[0].body
    assert rewrite_cancelled_affine_rows(m) == 0
    assert m._constraints[0].body is body


def test_second_pass_finds_nothing():
    m, _ = _minlp()
    assert rewrite_cancelled_affine_rows(m) == 1
    assert rewrite_cancelled_affine_rows(m) == 0


def test_ordinary_rows_keep_their_expression():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", shape=(2,), lb=0, ub=10)
    p = m.parameter("p", value=1.0)
    rows = [
        x + y[0] <= 1,  # no like terms
        0.1 * x + 0.2 * x + y[1] <= 1,  # rounds, but does not cancel
        x + x - 0.5 * x <= 4,
        1024.0 * x + x - 1024.0 * x <= 5,  # cancels with no rounding
        dm.exp(x) + M * y[0] + y[0] - M * y[0] <= 9,  # nonlinear: out of scope
        M * x + p * x - M * x <= 9,  # parameter: must stay symbolic
        dm.sum(y) + y[0] <= 3,
        x / 3 + x / 3 + x / 3 - x + y[0] <= 1,  # x's exact coefficient is only noise
    ]
    for row in rows:
        m.subject_to(row)
    objective = x + x
    m.minimize(objective)
    bodies = [row.body for row in m._constraints]
    assert rewrite_cancelled_affine_rows(m) == 0
    assert all(row.body is body for row, body in zip(m._constraints, bodies))
    assert m._objective.expression is objective


def test_scalar_shaped_variable_keeps_working():
    m = dm.Model()
    x = m.continuous("x", shape=(1,), lb=0, ub=10)
    t = M * x
    m.subject_to(t + 0.5 * x - t + x <= 3)
    m.maximize(dm.sum(x))
    r = m.solve(time_limit=30, threads=1)
    assert r.objective == pytest.approx(2.0, abs=1e-6)


def test_a_row_too_deep_to_walk_stays_as_written():
    m = dm.Model()
    x = m.continuous("x", shape=(3000,), lb=1, ub=2)
    row = x[0]
    for i in range(1, 3000):
        row = row * x[i]
    m.subject_to(row <= 1e9)
    m.minimize(x[0])
    assert rewrite_cancelled_affine_rows(m) == 0


def test_a_shared_dag_is_declined_rather_than_walked_as_a_tree():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    row = x
    for _ in range(64):
        row = row + row
    m.subject_to(row <= 1)
    m.minimize(x)
    assert rewrite_cancelled_affine_rows(m) == 0
