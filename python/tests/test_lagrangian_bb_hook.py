"""The Model factory refuses; explicit matrix subproblems keep numerical behavior."""

from types import SimpleNamespace

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._certified_views import SourceRefusal
from discopt._source_capture import operation
from discopt.decomposition.lagrangian.node_bounder import LagrangianNodeBounder
from discopt.solvers import SolveStatus


def test_model_node_bounder_refuses_and_latches():
    model = dm.Model()
    x = model.continuous("x", lb=1, ub=1)
    model.minimize(x)
    row = x - x == 0
    model.subject_to(row)
    model.mark_coupling(row)
    with pytest.raises(SourceRefusal):
        LagrangianNodeBounder.try_build(model)
    with pytest.raises(SourceRefusal):
        with operation(model):
            with pytest.raises(SourceRefusal):
                LagrangianNodeBounder.try_build(model)
    assert float(x.lb) == 1.0 and float(x.ub) == 1.0


def test_explicit_matrix_node_subproblem_keeps_offset_and_dual_residual():
    deliveries = []

    def numerical(c, **kwargs):
        deliveries.append((c.copy(), kwargs))
        return SimpleNamespace(
            x=np.asarray([1.0]), bound=5.0, objective=6.0, status=SolveStatus.TIME_LIMIT
        )

    bounder = LagrangianNodeBounder(
        np.asarray([2.0]),
        7.0,
        np.asarray([[3.0]]),
        np.asarray([4.0]),
        np.zeros((0, 1)),
        np.zeros(0),
        np.asarray([0]),
        numerical,
    )
    value, residual = bounder._subproblem(
        np.asarray([2.0]), np.asarray([1.0]), np.asarray([1.0]), 0.5
    )
    assert value == 4.0 and residual.tolist() == [-1.0]
    assert deliveries[0][0].tolist() == [8.0]
    assert deliveries[0][1]["bounds"] == [(1.0, 1.0)]
