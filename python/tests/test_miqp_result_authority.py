"""Result authority through the production recovery and PyTreeManager boundary.

These are module/binding tests. The Model MIQP route remains suspended.
"""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from discopt import _rust, solver as S
from discopt.solvers import SolveStatus
from discopt.solver_tuning import SolverTuning, reset_current, set_current


def _tree(prior=False):
    tree = _rust.PyTreeManager(2, [0., 0.], [3., 12.], [0], [2], "best_first")
    tree.initialize()
    if prior:
        tree.inject_incumbent(np.array([1., 4.]), -6.)
    batch = tree.export_batch(1)
    return tree, batch[2]


def _import(tree, ids, dual, primal=None, point=(1., 4.), infeasible=False):
    kwargs = {} if primal is None else {"primal_values": np.array([primal])}
    tree.import_results(ids, np.array([dual]), np.array([point]), np.array([True]),
                        np.array([infeasible]), **kwargs)
    tree.process_evaluated()
    return tree.stats()


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("primal", [-6., None, np.nan])
def test_weak_dual_never_becomes_incumbent_or_closes_region(prior, primal):
    tree, ids = _tree(prior)
    stats = _import(tree, ids, -36., primal)
    assert stats["incumbent_value"] == (-6. if prior or primal == -6. else np.inf)
    assert stats["global_lower_bound"] == -36.
    assert stats["unresolved_floor"] == -36.
    assert stats["gap"] > 0
    assert tree.is_finished()  # search exhausted; this is not an optimality claim


def test_feasible_only_nonclean_point_has_no_dual_authority():
    tree, ids = _tree()
    stats = _import(tree, ids, -np.inf, -6.)
    assert stats["incumbent_value"] == -6.
    assert stats["global_lower_bound"] == -np.inf
    assert stats["bound_unresolved"]
    assert stats["gap"] == np.inf


def test_checked_closed_gap_and_verified_infeasibility_controls():
    tree, ids = _tree()
    stats = _import(tree, ids, -6., -6.)
    assert stats["global_lower_bound"] == stats["incumbent_value"] == -6.
    assert stats["unresolved_floor"] == np.inf
    tree, ids = _tree()
    stats = _import(tree, ids, 1e30, infeasible=True)
    assert stats["incumbent_value"] == np.inf
    assert stats["unresolved_floor"] == np.inf
    assert tree.is_finished()


def test_inherited_floor_survives_primal_only_children():
    tree, ids = _tree()
    _import(tree, ids, -36., point=(1.5, 6.))
    batch = tree.export_batch(2)
    assert len(batch[2]) == 2
    tree.import_results(batch[2], np.full(2, -np.inf),
                        np.array([[1., 4.], [2., 8.]]), np.ones(2, dtype=bool),
                        primal_values=np.array([-6., 0.]))
    tree.process_evaluated()
    stats = tree.stats()
    assert stats["incumbent_value"] == -6.
    assert stats["unresolved_floor"] == stats["global_lower_bound"] == -36.


@pytest.mark.parametrize("point", [(4., 4.), (1., np.nan), (1.5, 4.)])
def test_native_box_finiteness_and_integrality_check(point):
    tree, ids = _tree()
    stats = _import(tree, ids, -36., -6., point)
    assert stats["incumbent_value"] == np.inf


def test_primal_array_dimension_is_checked():
    tree, ids = _tree()
    with pytest.raises(ValueError, match="primal_values"):
        tree.import_results(ids, np.array([-36.]), np.array([[1., 4.]]),
                            np.array([True]), primal_values=np.array([]))


def _args(point):
    return (np.array(point), [0], [2], np.array([0., 0.]), np.array([3., 12.]),
            np.array([0., -3.]), 0., np.array([[-4., 1.]]), np.array([0.]),
            None, None, time.perf_counter(), 30.)


@pytest.mark.parametrize("consumer,point", [(S._pounce_snap_incumbent, [1., 4.]),
                                           (S._pounce_round_incumbent, [1.2, 4.2])])
def test_both_consumers_recompute_point_value_instead_of_weak_bound(monkeypatch, consumer, point):
    calls = []
    def recovered(*a, **kw):
        calls.append(a[0].copy())
        return S._NodeRecovery(-36., np.array([1., 4.]), -999.)
    monkeypatch.setattr(S, "_pounce_recover_node_bound", recovered)
    value, x = consumer(*_args(point), Q=np.diag([12., 0.]))
    assert value == -6.
    np.testing.assert_array_equal(x, [1., 4.])
    assert len(calls) == 1


@pytest.mark.parametrize("consumer", [S._pounce_snap_incumbent, S._pounce_round_incumbent])
def test_recovery_consumers_recheck_rows_after_exact_pins(monkeypatch, consumer):
    # A tiny erroneous integer coordinate masks a large big-M row violation.
    monkeypatch.setattr(S, "_pounce_recover_node_bound", lambda *a, **kw:
                        S._NodeRecovery(-36., np.array([1e-11, 10.]), -10.))
    args = (np.array([0., 10.]), [0], [1], np.array([0., 0.]), np.array([1., 10.]),
            np.array([3., -1.]), 0., np.array([[-1e12, 1.]]), np.array([0.]),
            None, None, time.perf_counter(), 30.)
    assert consumer(*args) is None


def test_structural_augmented_child_and_original_frames():
    Q, c = np.diag([12., 0.]), np.array([0., -3.])
    x = np.array([1., 4., 0.])
    def check(lo, hi, point=x):
        return S._checked_recovery_point(point, c, 0., Q, lo, hi,
                np.array([[-4., 1.]]), np.array([0.]),
                np.array([[-4., 1., 1.]]), np.array([0.]))
    for hi in ([3., 1e15, 12.], [3., 12., 12.], [1., 4., 0.]):
        assert check([0., 0., 0.], hi)[0] == -6.
    assert check([2., 0., 0.], [3., 12., 12.]) is None
    assert check([0., 0., 0.], [3., 12., 12.], np.array([1., 5., -1.])) is None


@pytest.mark.parametrize("structured", [True, False])
def test_recovery_producers_carry_checked_primal_distinct_from_dual(monkeypatch, structured):
    import pounce
    import discopt.solvers.qp_pounce as qp
    # Backend status and objective are deliberately insufficient: evaluate x.
    monkeypatch.setattr(pounce, "solve_qp", lambda **kw:
                        SimpleNamespace(status="optimal", x=np.array([1., 4.]), obj=-999.))
    monkeypatch.setattr(qp, "solve_qp", lambda **kw:
                        SimpleNamespace(status=SolveStatus.OPTIMAL, x=np.array([1., 4.]), objective=-999.))
    token = set_current(SolverTuning(structured_node_recovery=structured))
    try:
        rec = S._pounce_recover_node_bound(*_args([1., 4.])[3:], Q=np.diag([12., 0.]))
    finally:
        reset_current(token)
    assert rec.primal_value == -6.
    assert rec.lower_bound <= -6.
    assert not rec.certified_infeasible


def test_model_miqp_suspension_remains():
    with pytest.raises(Exception, match="_solve_miqp_bb"):
        S._solve_miqp_bb(None, 1., 1e-6, 1, "best_first", 1, time.perf_counter())
