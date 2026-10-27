"""The optional node-LP engine proposes points and duals, not certificates.

These small native calls have known optima. They exercise the original-array
primal/bound checks, the existing infeasibility fallback, and honest budget exits
without depending on a model classifier or on timing comparisons.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt import _rust

pytestmark = pytest.mark.smoke


def _spec(c, bounds, rows=(), *, bilinear=False):
    """A native spatial spec; each row is (dense coefficients, <= rhs)."""
    n = len(c)
    ptr = [0]
    cols = []
    vals = []
    rhs = []
    for coefficients, upper in rows:
        for j, coefficient in enumerate(coefficients):
            if coefficient:
                cols.append(j)
                vals.append(coefficient)
        ptr.append(len(cols))
        rhs.append(upper)
    out = {
        "n_cols": n,
        "n_orig": n - int(bilinear),
        "c": np.asarray(c, dtype=np.float64),
        "integrality": np.zeros(n, dtype=np.int64),
        "global_lo": np.asarray([b[0] for b in bounds], dtype=np.float64),
        "global_hi": np.asarray([b[1] for b in bounds], dtype=np.float64),
        "fixed_row_ptr": np.asarray(ptr, dtype=np.int64),
        "fixed_cols": np.asarray(cols, dtype=np.int64),
        "fixed_coeffs": np.asarray(vals, dtype=np.float64),
        "fixed_rhs": np.asarray(rhs, dtype=np.float64),
        "obbt_candidates": np.empty(0, dtype=np.int64),
    }
    terms = {
        "term_kind": [0],
        "term_i": [0],
        "term_j": [1],
        "term_out": [2],
        "term_p": [0],
        "term_coeff": [0.0],
        "term_cst": [0.0],
    }
    for name, value in terms.items():
        dtype = np.float64 if name in ("term_coeff", "term_cst") else np.int64
        out[name] = np.asarray(value if bilinear else [], dtype=dtype)
    for name in ("blf_w", "blf_a_cols", "blf_b_cols"):
        out[name] = np.empty(0, dtype=np.int64)
    for name in ("blf_a_ptr", "blf_b_ptr"):
        out[name] = np.asarray([0], dtype=np.int64)
    for name in ("blf_a_coeffs", "blf_a_const", "blf_b_coeffs", "blf_b_const"):
        out[name] = np.empty(0, dtype=np.float64)
    return out


def _solve(spec, **options):
    return _rust.solve_spatial_tree_py(
        **spec,
        run_propagation=False,
        native_lp="highs",
        **options,
    )


def _assert_optimum(result, expected):
    assert result["status"] == "optimal", result
    assert result["incumbent"] == pytest.approx(expected, abs=2e-6), result
    # A primal point can be slightly infeasible within the numerical contract;
    # the independently certified lower bound must remain on the safe side.
    assert result["bound"] <= expected + 1e-9 * (1 + abs(expected)), result
    assert result["bound"] == pytest.approx(expected, abs=2e-6), result


def test_engine_option_is_explicit(monkeypatch):
    from discopt.solver import _native_lp_backend

    monkeypatch.delenv("DISCOPT_NATIVE_LP", raising=False)
    assert _native_lp_backend() == "simplex"
    for raw, expected in (
        ("", "simplex"),
        ("simplex", "simplex"),
        ("highs", "highs"),
        (" HiGHS ", "highs"),
    ):
        monkeypatch.setenv("DISCOPT_NATIVE_LP", raw)
        assert _native_lp_backend() == expected
    for bad in ("high", "auto", "1"):
        monkeypatch.setenv("DISCOPT_NATIVE_LP", bad)
        with pytest.raises(ValueError, match="DISCOPT_NATIVE_LP"):
            _native_lp_backend()

    with pytest.raises(ValueError, match="native_lp"):
        _rust.solve_spatial_tree_py(**_spec([1], [(0, 1)]), native_lp="high")


def test_default_engine_reproduces_explicit_simplex():
    spec = _spec(
        [0.0, 0.0, -1.0],
        [(0.0, 2.0), (0.0, 2.0), (0.0, 4.0)],
        [([1.0, 1.0, 0.0], 3.0)],
        bilinear=True,
    )
    default = _rust.solve_spatial_tree_py(**spec, max_nodes=5, run_propagation=False)
    explicit = _rust.solve_spatial_tree_py(
        **spec, max_nodes=5, run_propagation=False, native_lp="simplex"
    )
    for key in ("status", "incumbent", "bound", "node_count", "n_node_pivots"):
        assert default[key] == explicit[key], key
    np.testing.assert_array_equal(default["incumbent_x"], explicit["incumbent_x"])
    assert default["n_highs_lp_solves"] == explicit["n_highs_lp_solves"] == 0


def test_bilinear_optimum_and_original_point():
    # x+y >= 3 and x,y <= 2 imply xy >= 2. Equality holds at (1,2).
    result = _solve(
        _spec(
            [0.0, 0.0, 1.0],
            [(0.0, 2.0), (0.0, 2.0), (0.0, 4.0)],
            [([-1.0, -1.0, 0.0], -3.0)],
            bilinear=True,
        )
    )
    _assert_optimum(result, 2.0)
    assert result["n_highs_lp_solves"] > 0
    x, y, w = result["incumbent_x"]
    assert x + y >= 3.0 - 1e-7
    assert w == pytest.approx(x * y, abs=1e-6)


def test_redundant_equalities_preserve_optimum():
    # Three equivalent rows leave a degenerate LP. Equality x+y=1 and the
    # nonnegative box give objective 1 regardless of the chosen optimal vertex.
    result = _solve(
        _spec(
            [1.0, 1.0],
            [(0.0, 1.0), (0.0, 1.0)],
            [([1.0, 1.0], 1.0), ([-1.0, -1.0], -1.0), ([2.0, 2.0], 2.0)],
        ),
        warm_start_children=True,
    )
    _assert_optimum(result, 1.0)
    assert result["n_highs_lp_solves"] > 0
    assert sum(result["incumbent_x"]) == pytest.approx(1.0, abs=1e-7)


def test_parent_basis_is_usable_in_a_branching_tree():
    # The root relaxation overestimates xy. Child LPs inherit a genuine basis,
    # then certify the original nonlinear optimum -2.25 at x=y=1.5.
    result = _solve(
        _spec(
            [0.0, 0.0, -1.0],
            [(0.0, 2.0), (0.0, 2.0), (0.0, 4.0)],
            [([1.0, 1.0, 0.0], 3.0)],
            bilinear=True,
        ),
        warm_start_children=True,
        max_nodes=10000,
    )
    _assert_optimum(result, -2.25)
    assert result["node_count"] > 1
    assert result["n_warm_starts"] > 0
    assert result["n_highs_lp_solves"] > 1
    x, y, w = result["incumbent_x"]
    assert x + y <= 3.0 + 1e-7
    assert w == pytest.approx(x * y, abs=1e-6)


def test_infeasible_report_requires_existing_simplex_fallback():
    result = _solve(_spec([1.0], [(0.0, 1.0)], [([-1.0], -2.0)]))
    assert result["status"] == "infeasible", result
    assert result["incumbent"] is None
    assert result["bound"] == np.inf
    assert result["n_highs_fallbacks"] > 0


def test_tiny_original_coefficient_is_not_silently_dropped():
    # The 1e-10 coefficient carries a 0.01 contribution over this wide box.
    # Dropping it would change the optimum from 0.99 to 1.
    result = _solve(
        _spec(
            [0.0, 1.0],
            [(0.0, 1e8), (0.0, 1.0)],
            [([-1e-10, -1.0], -1.0)],
        )
    )
    _assert_optimum(result, 0.99)
    x, y = result["incumbent_x"]
    assert 1e-10 * x + y >= 1.0 - 1e-7


def test_node_limit_retains_unfinished_region():
    # At the root McCormick allows w=3, while max xy under x+y<=3 is 2.25.
    # One node must retain the region instead of certifying the LP objective.
    result = _solve(
        _spec(
            [0.0, 0.0, -1.0],
            [(0.0, 2.0), (0.0, 2.0), (0.0, 4.0)],
            [([1.0, 1.0, 0.0], 3.0)],
            bilinear=True,
        ),
        max_nodes=1,
    )
    assert result["status"] == "node_limit", result
    assert result["node_count"] == 1
    assert result["bound"] <= -2.25
    assert result["n_highs_lp_solves"] > 0


def test_expired_budget_does_not_run_highs():
    result = _solve(_spec([1.0], [(0.0, 1.0)], [([-1.0], -0.5)]), time_limit_s=0.0)
    assert result["status"] == "time_limit", result
    assert result["node_count"] == 0
    assert result["incumbent"] is None
    assert result["bound"] == -np.inf
    assert result["n_highs_lp_solves"] == 0


def test_highs_basis_survives_convex_cut_separation():
    # max x+y under x^2+y^2 <= 2.25 has optimum sqrt(4.5).
    # This two-variable convex form is admitted by the existing separator.
    spec = _spec(
        [-1.0, -1.0, 0.0, 0.0],
        [(0.0, 2.0), (0.0, 2.0), (0.0, 4.0), (0.0, 4.0)],
        [([0.0, 0.0, 1.0, 1.0], 2.25)],
    )
    spec["n_orig"] = 2
    for key, values in {
        "term_kind": [1, 1],
        "term_i": [0, 1],
        "term_j": [-1, -1],
        "term_out": [2, 3],
        "term_p": [2, 2],
        "term_coeff": [0.0, 0.0],
        "term_cst": [0.0, 0.0],
    }.items():
        spec[key] = np.asarray(values, dtype=spec[key].dtype)
    result = _solve(spec, cut_rounds_root=5, cut_rounds_node=2, warm_start_children=True)
    _assert_optimum(result, -np.sqrt(4.5))
    assert result["n_cut_forms"] > 0
    assert result["n_cuts_added"] > 0
    assert result["n_highs_lp_solves"] > 1
