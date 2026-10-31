"""Array Models refuse before unqualified differentiable export."""

import discopt.modeling as dm
import pytest


def test_vector_gradient_owners_refuse():
    pytest.importorskip("jax")
    from discopt._certified_views import SourceRefusal
    from discopt._relax.differentiable import differentiable_solve, differentiable_solve_l3

    model = dm.Model()
    p = model.parameter("p", value=1.0)
    x = model.continuous("x", shape=(2,), lb=0, ub=1)
    model.subject_to(x >= p)
    model.minimize(x.sum())
    for solve in (differentiable_solve, differentiable_solve_l3):
        with pytest.raises(SourceRefusal):
            solve(model)
