"""Integer Model differentiation refuses before a solve or zero gradient export."""

import discopt.modeling as dm
import pytest


def test_integer_gradient_owner_refuses_before_solve(monkeypatch):
    pytest.importorskip("jax")
    import discopt.solver as solver
    from discopt._certified_views import SourceRefusal
    from discopt._relax.differentiable import differentiable_solve

    def unexpected(*args, **kwargs):
        pytest.fail("a suspended gradient owner delivered a solve")

    monkeypatch.setattr(solver, "solve_model", unexpected)
    model = dm.Model()
    p = model.parameter("p", value=1.0)
    x = model.integer("x", lb=0, ub=1)
    model.minimize(p * x)
    with pytest.raises(SourceRefusal):
        differentiable_solve(model)
    assert float(x.lb) == 0.0 and float(x.ub) == 1.0
