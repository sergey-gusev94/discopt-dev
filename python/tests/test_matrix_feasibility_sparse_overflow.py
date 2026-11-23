"""Check the matrix feasibility recheck for sparse rows."""

import numpy as np
import pytest
from discopt.solver import _matrix_solution_feasible
from scipy.sparse import csr_matrix

pytestmark = pytest.mark.smoke


def test_sparse_matrix_gate_retests_rows_with_cancelling_infinite_products():
    # 1e308*10 - 1e308*2 is 8e308 exactly; in floats it is inf - inf.
    A = csr_matrix([[1e308, -1e308]])
    rhs = np.array([0.0])
    assert _matrix_solution_feasible(np.array([10.0, 2.0]), A, rhs, None, None, None) is False
    # The same row at (10, 10) cancels exactly and is satisfied.
    assert _matrix_solution_feasible(np.array([10.0, 10.0]), A, rhs, None, None, None) is True
