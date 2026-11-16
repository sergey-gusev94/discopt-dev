"""Private allocation root certificates and baseline entry-frame contract."""

import os
import subprocess
import sys
import time
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import allocation_projection as ap
from discopt.solver import (
    SolveResult,
    _check_constraint_feasibility,
    _infer_constraint_bounds,
    _make_evaluator,
)


def family(cone=False, demand=1.0, fee=1.0):
    m = dm.Model()
    x = m.continuous("x", lb=0)
    y = m.binary("y")
    m.subject_to(x == demand)
    m.subject_to(x - y <= 0)
    if cone:
        t = m.continuous("t", lb=0)
        m.subject_to(x * x - t * y <= 0)
        m.minimize(2 * t + fee * y)
    else:
        t = None
        m.minimize(2 * x * x + fee * y)
    return m, x, y, t


def paid(m):
    return ap.pay(ap.recognize(m, time.perf_counter() + 5), ap.Budget(time.perf_counter() + 5))


@pytest.mark.parametrize("cone", [False, True])
def test_paid_bound_contains_native_accepted_point(cone):
    m, x, y, t = family(cone)
    p = paid(m)
    L, _ = ap.certify(p, [4.0], ap.Budget(time.perf_counter() + 5))
    values = np.array([1 - 5e-5, 1.0] + ([max(0, (1 - 5e-5) ** 2 - 5e-5)] if cone else []))
    ev = _make_evaluator(m)
    cl, cu = _infer_constraint_bounds(m, ev)
    assert _check_constraint_feasibility(ev, values, cl, cu)
    native = ev.evaluate_objective(values)
    assert L <= native < 3
    assert L > 2.99  # finite useful bound, not a vacuous -inf certificate


def test_negative_carrier_constant_and_lower_demand_are_retained():
    m, *_ = family(True, demand=1e-5, fee=0)
    p = paid(m)
    assert p.blocks[0].demand < 0
    L, _ = ap.certify(p, [0], ap.Budget(time.perf_counter() + 5))
    assert L < -1e-6


def test_band_fee_constant_and_exact_scalar_enclosure():
    m, *_ = family(True)
    p = paid(m)
    a = p.blocks[0].arcs[0]
    assert a.selector_upper == (ap.Q(1e-5), 1 + ap.Q(1e-5))
    assert p.constant < 0 and p.fees[0] < 1
    for price in [0, 0.01, 4, 1e4]:
        H = ap.conjugate(a, 1, ap.Q(price), ap.Budget(time.perf_counter() + 5))
        for x in [ap.Q(0), ap.Q(1, 1000), ap.Q(1, 10), a.upper[1]]:
            g = (
                a.coefficient * max(ap.Q(0), (x * x - a.threshold[1]) / a.selector_upper[1])
                - a.carrier_loss
            )
            assert H >= ap.Q(price) * x - g


@pytest.mark.parametrize(
    "bad", ["capacity", "carrier_bound", "extra_cost", "wrong_selector", "duplicate_demand"]
)
def test_privacy_and_cost_refusals(bad):
    m, x, y, t = family(True)
    if bad == "capacity":
        m.subject_to(2 * x <= 1)
    elif bad == "carrier_bound":
        t.ub = 10
    elif bad == "extra_cost":
        m.minimize(2 * t + x + y)
    elif bad == "wrong_selector":
        z = m.binary("z")
        m._constraints[2].body = x * x - t * z
    else:
        m.subject_to(x == 1)
    with pytest.raises((ap.Refuse, ap._Decline)):
        ap.recognize(m, time.perf_counter() + 5)


def test_deadline_retains_best_completed_round(monkeypatch):
    m, *_ = family()
    plan = ap.recognize(m, time.perf_counter() + 5)
    original = ap.certify
    calls = []

    def interrupt(*a, **k):
        if calls:
            raise ap.Refuse("deadline")
        value = original(*a, **k)
        calls.append(value[0])
        return value

    monkeypatch.setattr(ap, "certify", interrupt)
    monkeypatch.setattr(ap, "_lp_point", lambda *a: np.ones(1))
    c = ap.root_bound(plan, 60)
    assert c.bound == calls[0] and c.rounds == 1


def test_false_lp_status_is_only_a_price_proposal(monkeypatch):
    m, *_ = family()
    plan = ap.recognize(m, time.perf_counter() + 5)
    monkeypatch.setattr(ap, "_lp_point", lambda *args: None)
    c = ap.root_bound(plan, 60)
    assert c.rounds == 1 and 2.99 < c.bound <= 3


def test_refusal_preserves_arguments_and_budget(monkeypatch):
    import inspect

    from discopt.solver import solve_model

    m = dm.Model()
    x = m.continuous("x", lb=-1)
    m.minimize(x * x)
    args = (m,)
    kwargs = {"time_limit": 60.0, "max_nodes": 2}
    with ap.solve_scope(m):
        a, k = ap.pre_step(inspect.signature(solve_model), args, kwargs)
        assert a is args and k is kwargs and kwargs["time_limit"] == 60
    r = SolveResult(status="unknown")
    ap.retain_result(m, r)
    assert not hasattr(m, ap._PENDING) and not hasattr(m, "_allocation_projection_floor")


@pytest.mark.parametrize(
    "bound,valid,U,expected",
    [(None, False, None, 2.0), (1.0, True, 3, 2.0), (2.5, True, 3, 2.5), (100, False, 3, 2.0)],
)
def test_objective_floor_is_independent_and_status_neutral(bound, valid, U, expected):
    m, *_ = family()
    cert = ap.Certificate(2.0, ap.signature(m), 0.01, 1)
    state = ap.SolveState(m, True, cert, 0.01, True)
    setattr(m, ap._PENDING, state)
    r = SolveResult(
        status="feasible" if U is not None else "unknown",
        objective=U,
        bound=bound,
        bound_valid=valid,
        gap_certified=False,
    )
    status = r.status
    rows = list(m._constraints)
    ap.retain_result(m, r)
    assert r.bound == expected and r.bound_valid and not r.gap_certified and r.status == status
    assert rows == m._constraints


def test_incumbent_conflict_drops_floor():
    m, *_ = family()
    setattr(m, ap._PENDING, ap.SolveState(m, True, ap.Certificate(2, ap.signature(m), 0, 1)))
    r = SolveResult(status="feasible", objective=1.0, bound=0.0, bound_valid=True)
    ap.retain_result(m, r)
    assert r.bound == 0


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_entry_frames_equal_frozen_baseline(enabled):
    if sys.version_info[:2] != (3, 12):
        pytest.skip("CPython 3.12 pinned frames")
    script = """
import discopt,discopt.solver as s,json,hashlib
base=json.load(open(__import__('sys').argv[1]))
for name,fn in [('Model.solve',discopt.Model.solve),('solve_model',s.solve_model)]:
 actual=[]
 while True:
  c=fn.__code__;actual.append(dict(qualname=c.co_qualname,nlocals=c.co_nlocals,stacksize=c.co_stacksize,varnames=list(c.co_varnames),cellvars=list(c.co_cellvars),freevars=list(c.co_freevars),bytecode=hashlib.sha256(c.co_code).hexdigest()))
  if not hasattr(fn,'__wrapped__'):break
  fn=fn.__wrapped__
 for a,b in zip(actual,base[name],strict=True):
  if a['qualname']=='_stamp_layer_timing.<locals>.wrapper':a.pop('bytecode');b.pop('bytecode')
  assert a==b,(name,a['qualname'])
print('baseline frame contract passed')
"""
    env = {
        **os.environ,
        "DISCOPT_ALLOCATION_PROJECTION_MASTER": enabled,
        "DISCOPT_ROTATED_CONE_ORACLE": enabled,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(__file__).with_name("allocation_projection_baseline_frames.json")),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_availability_is_import_time_snapshot():
    script = """
import sys
sys.modules['highspy']=None
from discopt._relax import allocation_projection as p
assert p.HIGHSPY_AVAILABLE is False
sys.modules.pop('highspy')
assert p.HIGHSPY_AVAILABLE is False
"""
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr


def test_restored_source_identity_is_required_for_floor():
    m, x, *_ = family()
    cert = ap.Certificate(2.0, ap.signature(m), 0, 1)
    setattr(m, ap._PENDING, ap.SolveState(m, True, cert))
    m.subject_to(x <= 0.5)
    r = SolveResult(status="unknown", bound=None, bound_valid=False)
    ap.retain_result(m, r)
    assert r.bound is None and not r.bound_valid


@pytest.mark.parametrize("bad", ["scaled_link", "nan_upper", "infinite_rhs"])
def test_uncertified_source_representation_refuses(bad):
    m, x, y, _ = family()
    if bad == "scaled_link":
        m._constraints[1].body = 2 * x - 2 * y
    elif bad == "nan_upper":
        x._ub = np.array(float("nan"))  # malformed stored input bypassing the public setter
    else:
        m._constraints[0].rhs = float("inf")
    with pytest.raises((ap.Refuse, ap._Decline)):
        ap.recognize(m, time.perf_counter() + 5)


def test_model_solve_delivers_floor_after_source_restore():
    script = """
import discopt
m=discopt.Model()
x=m.continuous("x",lb=0)
y=m.binary("y")
m.subject_to(x==1)
m.subject_to(x-y<=0)
m.minimize(2*x*x+y)
rows=list(m._constraints)
r=m.solve(time_limit=2,threads=1,max_nodes=1)
assert r.bound_valid and 2.99 <= r.bound <= 3.001, r
assert r.solver_stats["allocation_projection/root_rounds"] >= 1, r
assert 2.99 <= r.solver_stats["allocation_projection/root_bound"] <= 3, r
assert rows == m._constraints
assert not hasattr(m,"_allocation_projection_pending")
"""
    env = {
        **os.environ,
        "DISCOPT_ALLOCATION_PROJECTION_MASTER": "1",
        "DISCOPT_ROTATED_CONE_ORACLE": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    }
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=30
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_indicator_rows_refuse_before_scalar_row_access():
    m, x, _, _ = family()
    a, b = m.make_disjunct("a"), m.make_disjunct("b")
    a.subject_to(x <= 1)
    b.subject_to(x >= 0)
    m.add_disjunction([a, b])
    with pytest.raises((ap.Refuse, ap._Decline)):
        ap.recognize(m, time.perf_counter() + 5)


def test_weighted_private_block_with_signed_opening_fees():
    m = dm.Model()
    x, u = m.continuous("x", lb=0), m.continuous("u", lb=0)
    y, z = m.binary("y"), m.binary("z")
    m.subject_to(2 * x + u == 1)
    m.subject_to(x - y <= 0)
    m.subject_to(u - z <= 0)
    m.minimize(3 * x * x + 5 * u * u + y - 0.5 * z)
    p = paid(m)
    L, _ = ap.certify(p, [2.0], ap.Budget(time.perf_counter() + 5))
    # Independently solve all three nonempty exact labels. The unconstrained
    # quadratic minimizers fit their caps in every case.
    values = []
    for b, c in [(1, 0), (0, 1), (1, 1)]:
        reciprocal = ap.Q(4 * b, 3) + ap.Q(c, 5)
        values.append(1 / reciprocal + b - ap.Q(c, 2))
    assert 0 < L <= float(min(values))
    # A negative fee uses the upper end of the open band, rather than 1-eta.
    assert p.fees[1] < -0.5 + 1e-5


def test_lp_peak_storage_is_checked_before_proposal_allocation(monkeypatch):
    m = dm.Model()
    y = m.binary("y")
    flows = [m.continuous(f"x{i}", lb=0) for i in range(50)]
    for x in flows:
        m.subject_to(x == 1)
        m.subject_to(x - y <= 0)
    m.minimize(sum(x * x for x in flows) + y)
    plan = ap.recognize(m, time.perf_counter() + 5)
    monkeypatch.setattr(ap, "MAX_BYTES", 1_200_000)

    def forbidden(*args):
        pytest.fail("LP construction ran beyond its private storage budget")

    monkeypatch.setattr(ap, "_lp_point", forbidden)
    cert = ap.root_bound(plan, 60)
    assert cert.rounds == 1 and 50.9 < cert.bound <= 51


@pytest.mark.parametrize("row", ["demand", "link", "cone"])
def test_nonzero_rhs_cannot_reinterpret_native_zero_sided_rows(row):
    m, x, y, t = family(row != "link")
    if row == "demand":
        # Native evaluation checks the stored body against zero. Reinterpreting
        # this metadata as x == 1 would exclude an accepted all-zero point.
        m._constraints[0].body = x
        m._constraints[0].rhs = 1.0
        values = np.array([0, 0, 0])
    elif row == "link":
        m._constraints[1].rhs = 1.0
        values = np.array([1, 1])
    else:
        m._constraints[2].rhs = 1.0
        values = np.array([1, 1, 1])
    ev = _make_evaluator(m)
    cl, cu = _infer_constraint_bounds(m, ev)
    assert _check_constraint_feasibility(ev, values, cl, cu)
    if row == "demand":
        assert ev.evaluate_objective(values) == 0
    with pytest.raises(ap.Refuse, match="zero-sided"):
        ap.recognize(m, time.perf_counter() + 5)


def test_certificate_storage_refuses_before_allocating_a_round(monkeypatch):
    m, *_ = family()
    plan = ap.recognize(m, time.perf_counter() + 5)
    monkeypatch.setattr(ap, "MAX_BYTES", 1024)
    monkeypatch.setattr(ap, "pay", lambda *args: pytest.fail("paid data allocated beyond cap"))
    with pytest.raises(ap.Refuse, match="certificate storage"):
        ap.root_bound(plan, 60)


def test_root_envelope_covers_wider_box_before_route_ownership():
    from discopt.validation.feasibility import check_variable_bounds

    m, x, y, t = family(True)
    m._constraints[2].body = 1e8 * x * x - t * y
    m.minimize(t + y)
    p = paid(m)
    L, _ = ap.certify(p, [2e8], ap.Budget(time.perf_counter() + 5))
    values = np.array([1, 1 + 5e-6, 1e8 / (1 + 5e-6)])
    # These are the ordinary box/integrality and raw source-row checks. A later
    # owner may impose stricter checks; the floor cannot assume its admission.
    assert check_variable_bounds(m, values).ok
    ev = _make_evaluator(m)
    cl, cu = _infer_constraint_bounds(m, ev)
    assert _check_constraint_feasibility(ev, values, cl, cu)
    assert 9.9e7 < L <= ev.evaluate_objective(values)
