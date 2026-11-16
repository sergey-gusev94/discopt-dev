"""Observable deep certificate, tolerance, final-check and lifecycle contracts."""

import inspect
import json
import os
import pickle
import subprocess
import sys
import time
import tracemalloc
from fractions import Fraction as Q
from itertools import product

import numpy as np
import pytest
from discopt import Model, _pedigree_features
from discopt._relax import pedigree_deep as feature
from discopt._relax.pedigree_lifting import Refuse, final_check

PARENTS = [(), (), (0, 1), (0, 2), (1, 2), (3, 4), (2, 5)]


def matrix():
    n = len(PARENTS)
    a = [[Q(0) for _ in range(n)] for _ in range(n)]
    for i, ps in enumerate(PARENTS):
        for j in range(i):
            a[i][j] = a[j][i] = sum((a[p][j] / 2 for p in ps), Q(0))
        a[i][i] = 1 + (a[ps[0]][ps[1]] / 2 if ps else 0)
    return a


def model(side=3.0, fixed_objective=False):
    a = matrix()
    m = Model()
    selected = [False, False, True, False, False, True, True]
    x = [
        m.binary(f"original_{i}") if s else m.continuous(f"original_{i}", lb=0, ub=0)
        for i, s in enumerate(selected)
    ]
    q = sum(float(a[i][i]) * x[i] ** 2 for i in range(len(x)))
    q += sum(
        float(2 * a[i][j]) * x[i] * x[j]
        for i in range(len(x))
        for j in range(i + 1, len(x))
        if a[i][j]
    )
    m.subject_to(q <= side)
    m.subject_to(sum(v for v, s in zip(x, selected) if s) == 1)
    m.minimize(
        -sum((i + 1) * v for i, (v, s) in enumerate(zip(x, selected)) if s)
        + (x[0] if fixed_objective else 0)
    )
    return m, selected


def test_missing_incidence_and_duplicate_columns_refuse():
    m, _ = model()
    foreign = Model().binary("foreign")
    m.subject_to(foreign <= 1)
    with pytest.raises(Refuse, match="missing variable incidence"):
        feature.plan(m, time.perf_counter() + 10)
    m, _ = model()
    m._variables.append(m._variables[0])
    with pytest.raises(Refuse, match="duplicate variable coordinate"):
        feature.plan(m, time.perf_counter() + 10)


def test_domain_refusal_precedes_backend_allocation(monkeypatch):
    import highspy

    m = Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)

    def forbidden():
        pytest.fail("backend allocated before domain admission")

    monkeypatch.setattr(highspy, "Highs", forbidden)
    with pytest.raises(Refuse, match="deep domains"):
        feature.plan(m, time.perf_counter() + 10)


def test_repeated_constants_and_objective_terms_refuse():
    m, _ = model()
    x = m._variables[2]
    m.subject_to(x + (2.0**40 + m._variables[5] - 2.0**40) <= 1)
    with pytest.raises(Refuse, match="repeated affine or constant"):
        feature.plan(m, time.perf_counter() + 10)
    m, _ = model()
    m._objective.expression = m._objective.expression + m._variables[2]
    with pytest.raises(Refuse, match="repeated objective"):
        feature.plan(m, time.perf_counter() + 10)


def test_enclosing_quadratic_sign_is_part_of_the_gate():
    m, _ = model()
    m._constraints[0].body = -m._constraints[0].body
    with pytest.raises(Refuse, match="positive unique quadratic"):
        feature.plan(m, time.perf_counter() + 10)


@pytest.mark.parametrize("scale", [Q(1, 8), Q(1), Q(7)])
def test_exact_factor_lattice_and_signed_rounding(scale):
    exact_a = matrix()
    a = np.array([[float(scale * v) for v in row] for row in exact_a])
    a[2, 5] += 1e-7
    a[5, 2] = a[2, 5]
    a[5, 6] -= 1e-7
    a[6, 5] = a[5, 6]
    selected = [False, False, True, False, False, True, True]
    f = feature.recognize(a, selected, feature.Budget(time.perf_counter() + 10))
    for i in range(len(a)):
        for j in range(len(a)):
            reconstructed = sum(
                f.diagonal[k]
                * Q(int(f.weights[i, k]), feature.DEN)
                * Q(int(f.weights[j, k]), feature.DEN)
                for k in range(len(a))
            )
            assert reconstructed == scale * exact_a[i][j]
    for bits in product([0, 1], repeat=3):
        r = np.zeros(len(a), dtype=int)
        r[np.flatnonzero(selected)] = bits
        qe = sum(
            f.diagonal[k]
            * Q(sum(int(f.weights[i, k]) * int(r[i]) for i in range(len(a))), feature.DEN) ** 2
            for k in range(len(a))
        )
        qs = sum(
            Q(float(a[i, j])) * int(r[i]) * int(r[j]) for i in range(len(a)) for j in range(len(a))
        )
        assert qe <= qs + f.epsilon_minus


def test_declared_near_tolerance_point_has_paid_extension():
    from discopt.validation.feasibility import verify_point

    m, selected = model(1.0 - 0.5e-6)
    x = np.zeros(7)
    x[2] = 1 - 0.8e-5  # verifier snaps BEFORE evaluating the quadratic/cardinality
    x[0] = -0.75e-6  # continuous fixed zero is not snapped
    checked = verify_point(m, x, with_objective=True)
    assert checked.ok and checked.objective == -3.0
    p = feature.plan(m, time.perf_counter() + 10)
    rounded = [0, 0, 1, 0, 0, 0, 0]
    assert not p.packed_quadratic.feasible(rounded)
    assert p.deep_gamma >= Q(0.5e-6)
    # A fresh process isolates this LP proof from other tests' HiGHS thread
    # schedulers. The feature itself never resets another user's scheduler.
    code = """
import pickle,sys,numpy as np,highspy
p,rounded=pickle.load(sys.stdin.buffer)
h=highspy.Highs()
h.setOptionValue("output_flag",False)
h.setOptionValue("threads",1)
h.setOptionValue("time_limit",5.)
for i,(lo,hi) in enumerate(zip(p.lower,p.upper)):
 h.addVar(rounded[i] if i<p.n else lo,rounded[i] if i<p.n else hi)
for row,side,sense in p.rows:
 h.addRow(-highspy.kHighsInf if sense=="<=" else float(side),
          highspy.kHighsInf if sense==">=" else float(side),len(row),
          np.array(list(row),np.int32),np.array([float(v) for v in row.values()]))
h.run()
assert h.getModelStatus()==highspy.HighsModelStatus.kOptimal,h.getModelStatus()
"""
    subprocess.run(
        [sys.executable, "-c", code],
        input=pickle.dumps((p, rounded)),
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
        timeout=20,
        check=True,
    )
    with pytest.raises(Refuse, match="quadratic"):
        final_check(p, rounded + [0.0] * (len(p.lower) - p.n) + [-3.0], -3.0, -3.0, 1e-6)


def test_permuted_certificate_and_rejecting_fingerprint_collision():
    original = np.array([[float(v) for v in row] for row in matrix()])
    permutation = [6, 1, 4, 0, 5, 2, 3]
    selected = np.array([False, False, True, False, False, True, True])
    a = original[np.ix_(permutation, permutation)]
    f = feature.recognize(a, selected[permutation], feature.Budget(time.perf_counter() + 10))
    for i in range(7):
        for j in range(7):
            assert sum(
                f.diagonal[k] * Q(int(f.weights[i, k]) * int(f.weights[j, k]), feature.DEN**2)
                for k in range(7)
            ) == Q(float(a[i, j]))
    # Fingerprint weights start 1,37. These two changes cancel in leaf 6's
    # fingerprint, but not in the full row identity required for authorization.
    bad = original.copy()
    bad[6, 0] = bad[0, 6] = bad[6, 0] + 37 / feature.GRID
    bad[6, 1] = bad[1, 6] = bad[6, 1] - 1 / feature.GRID
    with pytest.raises(Refuse, match="parent|factor"):
        feature.recognize(bad, selected, feature.Budget(time.perf_counter() + 10))


def test_fixed_objective_and_affine_slack_refuse_without_budget_changes(monkeypatch):
    monkeypatch.setattr(_pedigree_features, "LEGACY", False)
    monkeypatch.setattr(_pedigree_features, "DEEP", True)
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP", "1")
    m, _ = model(fixed_objective=True)
    with pytest.raises(Refuse, match="objective on a fixed"):
        feature.plan(m, time.perf_counter() + 10)

    def ordinary(model, time_limit=17):
        pass

    args, kwargs = (m,), {"time_limit": 17}
    result, aa, kk = feature.prepare(inspect.signature(ordinary), args, kwargs)
    assert result is None and aa is args and kk is kwargs and kk == {"time_limit": 17}
    m, _ = model()
    m.subject_to(1e6 * m._variables[0] <= 0)  # one-unit fixed excursion: no integer margin
    with pytest.raises(Refuse, match="affine acceptance margin"):
        feature.plan(m, time.perf_counter() + 10)


def test_mandatory_row_ceiling_is_atomic(monkeypatch):
    m, _ = model()
    monkeypatch.setattr(feature, "MAX_NEW_ROWS", 2)
    before = (len(m._variables), len(m._constraints))
    with pytest.raises(Refuse, match="mandatory"):
        feature.plan(m, time.perf_counter() + 10)
    assert before == (len(m._variables), len(m._constraints))


def test_source_rows_and_combined_staging_refuse_before_backend(monkeypatch):
    m, _ = model()
    before = (len(m._variables), len(m._constraints))
    monkeypatch.setattr(feature, "MAX_ROWS", 1)
    with pytest.raises(Refuse, match="source row ceiling"):
        feature.plan(m, time.perf_counter() + 10)
    monkeypatch.setattr(feature, "MAX_ROWS", 8192)
    monkeypatch.setattr(feature, "MAX_BYTES", 4 * 1024**2)
    with pytest.raises(Refuse, match="staged row/nonzero storage"):
        feature.plan(m, time.perf_counter() + 10)
    assert before == (len(m._variables), len(m._constraints))


def test_nested_sum_refuses_with_bounded_storage_and_untouched_arguments(monkeypatch):
    from discopt._relax.binary_multilinear_reform import _model_carries_unsupported_state

    m = Model()
    x = m.binary("x")
    m.minimize(x)
    root = x
    leaf = feature.Constant(1.0)
    for _ in range(2 * feature.MAX_PENDING_TERMS):
        root = feature.BinaryOp("-", leaf, root)
    m.subject_to(root <= 0)
    body = m._constraints[0].body
    _model_carries_unsupported_state(m)  # exclude one-time imports from storage
    tracemalloc.start()
    try:
        with pytest.raises(Refuse, match="pending expression stack"):
            feature.plan(m, time.perf_counter() + 10)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < feature.TRAVERSAL_RESERVE

    def ordinary(model, time_limit=17):
        pass

    monkeypatch.setattr(_pedigree_features, "LEGACY", False)
    monkeypatch.setattr(_pedigree_features, "DEEP", True)
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP", "1")
    args, kwargs = (m,), {"time_limit": 17}
    result, next_args, next_kwargs = feature.prepare(inspect.signature(ordinary), args, kwargs)
    assert result is None and next_args is args and next_kwargs is kwargs
    assert kwargs == {"time_limit": 17}
    assert len(m._variables) == len(m._constraints) == 1
    assert m._variables[0] is x and m._constraints[0].body is body


def test_failed_private_lp_consumes_a_shared_round(monkeypatch):
    import highspy

    m, _ = model()
    monkeypatch.setattr(highspy.Highs, "run", lambda self: highspy.HighsStatus.kError)
    p = feature.plan(m, time.perf_counter() + 10)
    assert p.deep_history == []
    assert p.deep_rounds_left == 31  # one failed LP plus at most 31 cold MILPs


def test_original_final_point_and_returned_interval():
    m, _ = model()
    p = feature.plan(m, time.perf_counter() + 10)
    r = [0, 0, 0, 0, 0, 0, 1]
    raw = r + [0.0] * (len(p.lower) - p.n) + [-7.0]
    point, objective, lower, error = final_check(p, raw, -7.0, -7.0, 1e-6)
    assert list(point) == r and objective == -7 and lower < objective
    assert objective - lower < Q(2, 10**6)


def test_integer_point_pricing_adds_valid_cells_and_stops_at_ceiling(monkeypatch):
    m, selected = model()
    p = feature.plan(m, time.perf_counter() + 10)
    pricing = p.deep_pricing
    # Remove private chords, keeping the definitions and paid side. Pricing
    # must recover exact valid chords for the candidate's missing cells.
    chord_columns = {pricing.w[k] for k in pricing.w}
    p.rows = [r for r in p.rows if not (len(r[0]) == 2 and chord_columns.intersection(r[0]))]
    for cells in pricing.retained.values():
        cells.clear()
    point = [int(s) for s in selected]
    before = list(p.rows)
    monkeypatch.setattr(feature, "MAX_NEW_ROWS", len(p.rows) + 1 - p.deep_copied_rows)
    assert not feature.price_point(p, point, time.perf_counter() + 10)
    assert p.rows == before
    monkeypatch.setattr(feature, "MAX_NEW_ROWS", 6000)
    assert feature.price_point(p, point, time.perf_counter() + 10)
    y = [Q(v) for v in point]
    f = pricing.factor
    for child in reversed(f.order):
        for parent in f.parents[child]:
            y[parent] += y[child] / 2
    extension = dict(enumerate(point))
    extension.update({pricing.y[k]: y[k] for k in pricing.y})
    extension.update({pricing.w[k]: f.diagonal[k] * y[k] ** 2 for k in pricing.w})
    for row, side, sense in p.rows[len(before) :]:
        assert sense == "<=" and sum(v * extension[i] for i, v in row.items()) <= side
    assert not feature.price_point(p, point, time.perf_counter() + 10)


def test_checked_gap_stop_requires_current_checked_best():
    from types import SimpleNamespace

    m, _ = model()
    p = feature.plan(m, time.perf_counter() + 10)

    class Channel:
        def subscribe(self, fn):
            self.fn = fn

    h = SimpleNamespace(cbMipImprovingSolution=Channel(), cbMipInterrupt=Channel())
    feature.install_checked_gap_stop(h, p, {"gap_tolerance": 1e-4}, 1e-6)
    raw = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * (len(p.lower) - p.n) + [-7.0]
    stopped = []
    event = SimpleNamespace(
        data_out=SimpleNamespace(mip_solution=raw, mip_primal_bound=-7.0, mip_dual_bound=-7.00005),
        interrupt=lambda: stopped.append(True),
    )
    h.cbMipImprovingSolution.fn(event)
    assert stopped
    stopped.clear()
    event.data_out.mip_primal_bound = -8.0
    h.cbMipInterrupt.fn(event)
    assert not stopped  # cached witness is no longer the current best
    event.data_out.mip_primal_bound = -7.0
    event.data_out.mip_solution = [1.0] * len(raw)
    h.cbMipImprovingSolution.fn(event)
    assert not stopped  # a failed improving point clears the cache


def test_startup_availability_and_ordinary_frame_fingerprint():
    code = """
import os,json,inspect,discopt
os.environ["DISCOPT_PEDIGREE_DEEP"] = "1"
from discopt import solver
from discopt.modeling.core import Model
out=[]
for fn in [Model.solve, solver.solve_model, solver._stamp_layer_timing(lambda: None)]:
 while fn is not None:
  c=fn.__code__;out.append([c.co_nlocals,c.co_stacksize,list(c.co_varnames),list(c.co_cellvars),list(c.co_freevars)])
  fn=getattr(fn,"__wrapped__",None)
print(json.dumps({"step":solver._pedigree_step is not None,"frames":out}))
"""
    env = dict(os.environ, DISCOPT_PEDIGREE_LIFTING="0", DISCOPT_PEDIGREE_DEEP="0")
    off = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env, text=True))
    assert not off["step"]  # late lazy solver import cannot enable a startup-off feature
    env["DISCOPT_PEDIGREE_DEEP"] = "1"
    on = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env, text=True))
    assert on["step"] and on["frames"] == off["frames"]
    # Baseline CPython 3.12 footprint, including every wrapper and the worker.
    # Comparing on/off alone would miss cumulative frame growth across merges.
    assert [(r[0], r[1], len(r[3]), len(r[4])) for r in on["frames"]] == [
        (4, 5, 0, 1),
        (6, 7, 0, 1),
        (144, 12, 20, 0),
        (6, 7, 0, 1),
        (7, 6, 0, 2),
        (2, 5, 0, 1),
        (33, 7, 0, 1),
        (8, 8, 5, 1),
        (5, 5, 0, 1),
        (3, 6, 0, 1),
        (3, 5, 0, 1),
        (8, 5, 0, 1),
        (10, 9, 0, 2),
        (3, 5, 0, 1),
        (995, 22, 58, 0),
        (33, 7, 0, 1),
        (0, 0, 0, 0),
    ]
