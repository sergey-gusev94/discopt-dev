"""Synthetic evidence at the actual new route/native-tree boundary."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import solver as S
from discopt._diagonal_solve import _point, _reserve, solve_diagonal
from discopt._source_capture import operation


def model(offset=0):
    m = dm.Model()
    x = m.integer("x", lb=0, ub=3)
    y = m.integer("y", lb=0, ub=1e15)
    m.subject_to(-4 * x + y <= 0)
    m.minimize(6 * x * x - 3 * y + offset)
    return m


@pytest.mark.parametrize("dual", [-36.0, -np.inf, -5.0, -6.0])
def test_actual_new_route_preserves_evidence_roles(monkeypatch, dual):
    monkeypatch.setattr(
        S,
        "_structured_node_recovery",
        lambda *a, **kw: S._NodeRecovery(dual, np.array([1.0, 4.0]), -999.0),
    )
    with operation(model(), 10) as op:
        result = solve_diagonal(op, op.repr.exact_diagonal(), {})
        assert result.objective == -6.0
        assert result.status == ("optimal" if dual == -6 else "feasible")
        assert result.bound == (dual if dual in (-36.0, -6.0) else None)
        assert result.gap_certified == (dual == -6.0)


def test_original_rows_child_boxes_and_integer_pins(monkeypatch):
    with operation(model(7), 10) as op:
        for point, lo, hi in [
            ([1.0, 5.0], [0.0, 0.0], [3.0, 12.0]),
            ([1.0, 4.0], [2.0, 0.0], [3.0, 12.0]),
            ([1.5, 4.0], [0.0, 0.0], [3.0, 12.0]),
        ]:
            assert (
                _point(
                    op,
                    point,
                    np.array(lo),
                    np.array(hi),
                    np.array([0.0, -3.0]),
                    np.diag([12.0, 0.0]),
                    0.0,
                    [0, 1],
                )
                is None
            )
        checked = _point(
            op,
            [1.0 + 1e-9, 4.0 + 1e-9],
            np.array([0.0, 0.0]),
            np.array([3.0, 12.0]),
            np.array([0.0, -3.0]),
            np.diag([12.0, 0.0]),
            7.0,
            [0, 1],
        )
        assert checked[1] == 1.0
        np.testing.assert_array_equal(checked[0], [1.0, 4.0])


def test_backend_payload_is_reserved_before_dense_conversion():
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model(), 10) as op:
            _reserve(op.repr, 1000, 1000, backend=True)


def test_supplied_matrix_rows_are_checked_after_integer_pins():
    # Source-feasible alone is insufficient when a supplied frame disagrees.
    # This deliberately mismatched frame must decline instead of granting a
    # primal to any native incumbent funnel.
    with operation(model(), 10) as op:
        args = (
            op,
            [1.0, 4.0],
            np.array([0.0, 0.0]),
            np.array([3.0, 12.0]),
            np.array([0.0, -3.0]),
            np.diag([12.0, 0.0]),
            0.0,
            [0, 1],
        )
        assert (
            _point(*args, rows=(np.array([[-4.0, 1.0]]), np.array([0.0]), None, None)) is not None
        )
        assert _point(*args, rows=(np.array([[1.0, 0.0]]), np.array([0.0]), None, None)) is None


def test_row_staging_admission_precedes_export_even_without_nodes(monkeypatch):
    import discopt._diagonal_solve as route

    original = route._reserve
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model(), 10) as op:

            def full_payload(rep, n, m, *, backend=False):
                assert backend  # the very first reserve covers row nnz/copies
                original(rep, 1000, 1000, backend=backend)

            monkeypatch.setattr(route, "_reserve", full_payload)
            solve_diagonal(op, op.repr.exact_diagonal(), {"max_nodes": 0})


def test_expiry_after_new_point_objective_work_cannot_escape(monkeypatch):
    import discopt._diagonal_solve as route

    original = S._checked_recovery_point
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model(), 10) as op:

            def expire(*a, **kw):
                result = original(*a, **kw)
                try:
                    op.repr.begin_exact(0.0)
                except RuntimeError:
                    pass
                return result

            monkeypatch.setattr(S, "_checked_recovery_point", expire)
            route._point(
                op,
                [1.0, 4.0],
                np.array([0.0, 0.0]),
                np.array([3.0, 12.0]),
                np.array([0.0, -3.0]),
                np.diag([12.0, 0.0]),
                0.0,
                [0, 1],
            )


def test_final_source_publication_revokes_changed_source(monkeypatch):
    from discopt._certified_views import SourceRefusal

    m = model()

    def mutate(*a, **kw):
        m.minimize(m._variables[0] ** 2)
        return S._NodeRecovery(-6.0, np.array([1.0, 4.0]), -6.0)

    monkeypatch.setattr(S, "_structured_node_recovery", mutate)
    with pytest.raises(SourceRefusal, match="source changed"):
        with operation(m, 10) as op:
            solve_diagonal(op, op.repr.exact_diagonal(), {})


def test_late_backend_answer_cannot_reach_tree(monkeypatch):
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model(), 10) as op:

            def late(*a, **kw):
                try:
                    op.repr.begin_exact(0.0)
                except RuntimeError:
                    pass
                return S._NodeRecovery(-6.0, np.array([1.0, 4.0]), -6.0)

            monkeypatch.setattr(S, "_structured_node_recovery", late)
            solve_diagonal(op, op.repr.exact_diagonal(), {})


def test_normalized_sentinel_guard_revokes_raw_tree_closure(monkeypatch):
    from types import SimpleNamespace

    import pounce

    m = dm.Model()
    x = m.continuous("x", lb=0.0, ub=9e14)
    m.minimize(2**-39 * x * x - 9e14 * x)
    monkeypatch.setattr(
        pounce,
        "solve_qp",
        lambda **kw: SimpleNamespace(
            status="optimal",
            x=np.array([9e14]),
            obj=-8.1e29,
            y=None,
            z=None,
        ),
    )
    # Actual bound producer, native tree and public normalization are exercised.
    with operation(m, 10) as op:
        result = solve_diagonal(op, op.repr.exact_diagonal(), {})
        assert result.x is not None and result.objective < -1e29
        assert result.status == "feasible" and result.termination == "unresolved"
        assert result.bound is None and result.gap is None
        assert not result.bound_valid and not result.gap_certified
        assert result.bound_source is None
        assert not result.solver_stats["global_bound_qualified"]
