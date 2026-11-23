"""Check nonlinear violations and sparse matrix rows with non-finite scales."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solver import (
    _infer_constraint_bounds,
    _make_evaluator,
    _matrix_solution_feasible,
    _nonlinear_point_excess,
)

pytestmark = pytest.mark.smoke

INF = float("inf")


class _Stub:
    def __init__(self, values, jacobian):
        self._values, self._jacobian = values, jacobian
        self.n_constraints = len(values)

    def evaluate_constraints(self, x):
        return self._values

    def evaluate_jacobian(self, x):
        return self._jacobian


def _stub_excess(values, jacobian, x, upper, box=None):
    lower = [-INF] * len(values)
    return _nonlinear_point_excess(_Stub(values, jacobian), np.array(x), lower, upper, box=box)


@pytest.mark.parametrize(
    "jacobian, x",
    [
        pytest.param([[INF]], [1.0], id="infinite-scale"),
        pytest.param([[1e300]], [1e10], id="overflowed-product"),
        pytest.param([[float("nan")]], [1.0], id="nan-derivative"),
        pytest.param([[INF]], [0.0], id="infinite-derivative-at-zero"),
    ],
)
def test_undefined_scale_on_the_violated_row_keeps_its_violation(jacobian, x):
    assert _stub_excess([2.0], jacobian, x, [0.0]) == (2.0, "constraint row 0", 2)


def test_undefined_scale_does_not_hide_a_bound_violation():
    got = _stub_excess(
        [0.0, 0.5],
        [[INF, 0.0], [0.0, 1.0]],
        [0.0, 5.0],
        [0.0, 1.0],
        box=[[0.0, 1.0], [0.0, 1.0]],
    )
    assert got == (4.0, "bound on x[1]", 8)


def _model_excess(model, point):
    evaluator = _make_evaluator(model)
    lower, upper = _infer_constraint_bounds(model, evaluator)
    return _nonlinear_point_excess(evaluator, np.array(point), lower, upper)


def test_sqrt_at_zero_does_not_hide_another_row():
    m = dm.Model("nan_scale")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.subject_to(dm.sqrt(x) + y <= 3)  # satisfied; d/dx is infinite at x = 0
    m.subject_to(y <= 1)  # violated by 5e-5
    m.minimize(-y)
    excess, where, compared = _model_excess(m, [0.0, 1.00005])
    assert (where, compared) == ("constraint row 1", 4)
    # The finite row still gets its own Jacobian-scaled allowance.
    assert excess == pytest.approx(1.00005 - 1.0 - 1e-9 * 1.00005, abs=1e-12)


def test_sqrt_at_zero_does_not_forgive_its_own_row():
    m = dm.Model("inf_scale")
    x = m.continuous("x", lb=1, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.subject_to(dm.sqrt(x - 1) + y >= 2)  # violated by 2; d/dx is infinite at x = 1
    m.minimize(x + y)
    assert _model_excess(m, [1.0, 0.0]) == (2.0, "constraint row 0", 2)


def test_sparse_matrix_gate_retests_rows_with_cancelling_infinite_products():
    from scipy.sparse import csr_matrix

    # 1e308*10 - 1e308*2 is 8e308 exactly; in floats it is inf - inf.
    A = csr_matrix([[1e308, -1e308]])
    rhs = np.array([0.0])
    assert _matrix_solution_feasible(np.array([10.0, 2.0]), A, rhs, None, None, None) is False
    # The same row at (10, 10) cancels exactly and is satisfied.
    assert _matrix_solution_feasible(np.array([10.0, 10.0]), A, rhs, None, None, None) is True
