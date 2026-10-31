"""Parametric numerical compiler and active-set tests. Model solve/gradient owners refuse."""

import discopt.modeling as dm
import pytest

pytest.importorskip("jax", reason="JAX is the optional discopt[jax] extra (#1873)")

import jax
import jax.numpy as jnp
import numpy as np
from discopt._relax.differentiable import (
    _compile_parametric_constraint,
    _compile_parametric_objective,
    _flatten_params,
    _param_total_size,
    find_active_set,
)
from discopt.modeling.core import Constant, Constraint

# ──────────────────────────────────────────────────────────
# TestParametricCompiler
# ──────────────────────────────────────────────────────────


class TestParametricCompiler:
    """Test that the parametric DAG compiler correctly handles parameters."""

    def test_constant_independent_of_params(self):
        m = dm.Model("test")
        m.parameter("p", value=2.0)
        x = m.continuous("x", lb=0, ub=10)
        m.minimize(x)
        fn = _compile_parametric_objective(m)
        x_flat = jnp.array([3.0])
        p_flat = jnp.array([2.0])
        assert float(fn(x_flat, p_flat)) == pytest.approx(3.0)

    def test_parameter_appears_in_objective(self):
        m = dm.Model("test")
        p = m.parameter("p", value=5.0)
        x = m.continuous("x", lb=0, ub=10)
        m.minimize(p * x)
        fn = _compile_parametric_objective(m)
        x_flat = jnp.array([3.0])
        p_flat = jnp.array([5.0])
        assert float(fn(x_flat, p_flat)) == pytest.approx(15.0)

    def test_parameter_value_changes(self):
        m = dm.Model("test")
        p = m.parameter("p", value=5.0)
        x = m.continuous("x", lb=0, ub=10)
        m.minimize(p * x)
        fn = _compile_parametric_objective(m)
        x_flat = jnp.array([3.0])
        # Different p value
        p_flat = jnp.array([10.0])
        assert float(fn(x_flat, p_flat)) == pytest.approx(30.0)

    def test_multiple_parameters(self):
        m = dm.Model("test")
        a = m.parameter("a", value=2.0)
        b = m.parameter("b", value=3.0)
        x = m.continuous("x", lb=0, ub=10)
        m.minimize(a * x + b)
        fn = _compile_parametric_objective(m)
        x_flat = jnp.array([4.0])
        p_flat = jnp.array([2.0, 3.0])
        assert float(fn(x_flat, p_flat)) == pytest.approx(11.0)

    def test_flatten_params(self):
        m = dm.Model("test")
        m.parameter("a", value=2.0)
        m.parameter("b", value=np.array([3.0, 4.0]))
        m.continuous("x", lb=0, ub=10)
        m.minimize(Constant(0.0))
        p_flat = _flatten_params(m)
        np.testing.assert_array_equal(p_flat, [2.0, 3.0, 4.0])

    def test_param_total_size(self):
        m = dm.Model("test")
        m.parameter("a", value=2.0)
        m.parameter("b", value=np.array([3.0, 4.0]))
        assert _param_total_size(m) == 3

    def test_parametric_grad_wrt_p(self):
        """jax.grad w.r.t. p_flat produces correct derivatives."""
        m = dm.Model("test")
        m.parameter("p", value=5.0)
        x = m.continuous("x", lb=0, ub=10)
        m.minimize(m._parameters[0] * x)
        fn = _compile_parametric_objective(m)
        # df/dp = x = 3.0
        grad_fn = jax.grad(fn, argnums=1)
        x_flat = jnp.array([3.0])
        p_flat = jnp.array([5.0])
        g = grad_fn(x_flat, p_flat)
        assert float(g[0]) == pytest.approx(3.0)


class TestActiveSetFinder:
    """Test active set identification at the solution point."""

    def test_active_inequality_at_boundary(self):
        """x >= b where x* = b should have an active constraint."""
        m = dm.Model("active_ineq")
        b = m.parameter("b", value=2.0)
        x = m.continuous("x", lb=0, ub=10)
        m.minimize(x)
        m.subject_to(x >= b)

        constraint_fns = [
            _compile_parametric_constraint(c, m)
            for c in m._constraints
            if isinstance(c, Constraint)
        ]
        p_flat = _flatten_params(m)
        # x* = 2.0 (the active constraint boundary)
        x_star = jnp.array([2.0])

        active_cons, active_bounds = find_active_set(x_star, m, constraint_fns, p_flat)
        assert len(active_cons) > 0

    def test_active_equality_constraint(self):
        """Equality constraint should always be active at feasible point."""
        m = dm.Model("active_eq")
        p = m.parameter("p", value=3.0)
        x = m.continuous("x", lb=0, ub=10)
        m.minimize(x**2)
        m.subject_to(x == p)

        constraint_fns = [
            _compile_parametric_constraint(c, m)
            for c in m._constraints
            if isinstance(c, Constraint)
        ]
        p_flat = _flatten_params(m)
        x_star = jnp.array([3.0])

        active_cons, _ = find_active_set(x_star, m, constraint_fns, p_flat)
        assert 0 in active_cons

    def test_no_active_constraints_interior(self):
        """Interior point has no active inequality constraints."""
        m = dm.Model("interior")
        m.parameter("p", value=1.0)
        x = m.continuous("x", lb=0, ub=10)
        m.minimize((x - 5.0) ** 2)
        m.subject_to(x <= 8.0)

        constraint_fns = [
            _compile_parametric_constraint(c, m)
            for c in m._constraints
            if isinstance(c, Constraint)
        ]
        p_flat = _flatten_params(m)
        x_star = jnp.array([5.0])  # interior point

        active_cons, active_bounds = find_active_set(x_star, m, constraint_fns, p_flat)
        assert len(active_cons) == 0
        assert len(active_bounds) == 0

    def test_active_variable_bounds(self):
        """Variable at its lower bound should be detected."""
        m = dm.Model("active_bound")
        m.parameter("p", value=1.0)
        x = m.continuous("x", lb=0, ub=10)
        m.minimize(x)

        constraint_fns = []
        p_flat = _flatten_params(m)
        x_star = jnp.array([0.0])  # at lower bound

        _, active_bounds = find_active_set(x_star, m, constraint_fns, p_flat)
        assert 0 in active_bounds

    def test_tolerance_parameter(self):
        """Tight tolerance should not flag slightly inactive constraints."""
        m = dm.Model("tol_test")
        m.parameter("p", value=1.0)
        x = m.continuous("x", lb=0, ub=10)
        m.minimize(x**2)
        m.subject_to(x <= 5.0)

        constraint_fns = [
            _compile_parametric_constraint(c, m)
            for c in m._constraints
            if isinstance(c, Constraint)
        ]
        p_flat = _flatten_params(m)
        # x = 4.99 => constraint body = 4.99 - 5 = -0.01, inactive with tight tol
        x_star = jnp.array([4.99])

        active_tight, _ = find_active_set(x_star, m, constraint_fns, p_flat, tol=1e-3)
        assert len(active_tight) == 0

        # With loose tolerance, it should be active
        active_loose, _ = find_active_set(x_star, m, constraint_fns, p_flat, tol=0.02)
        assert len(active_loose) > 0
