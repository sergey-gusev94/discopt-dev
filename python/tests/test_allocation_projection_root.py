"""Private allocation root certificates and pinned ordinary-frame contract.

The integration pins current main's entry chain and all ordinary callback
frame layouts, including the default-on cone route.
"""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import allocation_dispatch
from discopt._relax import allocation_projection as ap
from discopt.solver import (
    SolveResult,
    _check_constraint_feasibility,
    _infer_constraint_bounds,
    _make_evaluator,
)


@pytest.fixture(autouse=True)
def exact_search_off(monkeypatch):
    # The master floor is tested on models the exact allocation search would solve first.
    monkeypatch.setenv("DISCOPT_ALLOCATION_EXACT_SEARCH", "0")
    monkeypatch.setattr(allocation_dispatch, "EXACT_ENABLED", False)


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
    # The cone denominator also pays native evaluation and scale error.
    assert all(v > y for v, y in zip(a.selector_upper, (ap.Q(1e-5), 1 + ap.Q(1e-5))))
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
    if expected == cert.bound:
        assert r.bound_source == "root_relaxation"


def test_incumbent_conflict_drops_floor():
    m, *_ = family()
    setattr(m, ap._PENDING, ap.SolveState(m, True, ap.Certificate(2, ap.signature(m), 0, 1)))
    r = SolveResult(status="feasible", objective=1.0, bound=0.0, bound_valid=True)
    ap.retain_result(m, r)
    assert r.bound == 0


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_entry_frames_equal_integration_reference(enabled):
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
  a.pop('bytecode');b.pop('bytecode')
  assert a==b,(name,a['qualname'])
print('baseline frame contract passed')
"""
    env = {
        **os.environ,
        "DISCOPT_ALLOCATION_PROJECTION_MASTER": enabled,
        "DISCOPT_ROTATED_CONE_ORACLE": enabled,
        # The integration reference includes the composite wrapper.
        "DISCOPT_COMPOSITE_ENVELOPES": "1",
        # Polar-pair refuses these models and must keep the pinned chain.
        "DISCOPT_POLAR_PAIR_CONES": "1",
        "DISCOPT_POLAR_SHARING": "1",
        "DISCOPT_POLAR_PAIR_PERSPECTIVE": "1",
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


def test_model_solve_retains_strongest_bound_after_source_restore():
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
assert rows == m._constraints
assert not hasattr(m,"_allocation_projection_pending")
"""
    env = {
        **os.environ,
        "DISCOPT_ALLOCATION_PROJECTION_MASTER": "1",
        "DISCOPT_FEATURE_MARKERS": "1",
        "DISCOPT_ROTATED_CONE_ORACLE": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    }
    out = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=30
    )
    assert out.returncode == 0, out.stdout + out.stderr


    proof = re.search(r"\[allocationprojection-root\] rounds=([1-9]\d*) bound=([^\s]+)", out.stderr)
    assert proof and 2.99 <= float(proof[2]) <= 3.0, out.stderr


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


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_full_callback_frame_layout_matches_integration_reference(enabled):
    if sys.version_info[:2] != (3, 12):
        pytest.skip("CPython 3.12 pinned frames")
    script = """
import json,types,hashlib,sys
from pathlib import Path
import discopt
base=json.load(open(sys.argv[1]))
def walk(c):
 yield c
 for v in c.co_consts:
  if isinstance(v,types.CodeType):yield from walk(v)
for file,expected in base.items():
 path=Path(discopt.__file__).parent/file
 for c in {v.co_qualname:v for v in walk(compile(path.read_text(),file,'exec'))}.values():
  if c.co_qualname not in expected:continue
  actual=[c.co_nlocals,c.co_stacksize,hashlib.sha256(json.dumps(list(c.co_varnames)).encode()).hexdigest(),list(c.co_cellvars),list(c.co_freevars)]
  assert actual==expected[c.co_qualname],(file,c.co_qualname,actual,expected[c.co_qualname])
"""
    env = {
        **os.environ,
        "DISCOPT_ALLOCATION_PROJECTION_MASTER": enabled,
        "DISCOPT_ROTATED_CONE_ORACLE": enabled,
    }
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(__file__).with_name("allocation_projection_callback_frames.json")),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("encoding", ["large_demand", "weighted_pair", "scaled_cone"])
def test_paid_rows_cover_verify_point_acceptance(encoding):
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    if encoding == "weighted_pair":
        x, u = m.continuous("x", lb=0), m.continuous("u", lb=0)
        y, z = m.binary("y"), m.binary("z")
        m.subject_to(1000 * x + 1000 * u == 1000)
        m.subject_to(x - y <= 0)
        m.subject_to(u - z <= 0)
        m.minimize(1000 * x * x + 1000 * u * u + y + z)
        values = np.array([(1 - 4.9e-7) / 2] * 2 + [1, 1])
        prices = [1.0]
    else:
        x = m.continuous("x", lb=0)
        y = m.binary("y")
        if encoding == "large_demand":
            m.subject_to(10 * x == 1000)
            m.subject_to(x - 200 * y <= 0)
            m.minimize(x * x)
            values = np.array([(1000 - 9e-4) / 10, 1])
            prices = [20.0]
        else:
            t = m.continuous("t", lb=0)
            m.subject_to(x == 1)
            m.subject_to(x - y <= 0)
            m.subject_to(1e4 * x * x - t * y <= 0)
            m.minimize(t + y)
            values = np.array([1, 1, 1e4 - 0.009])
            prices = [2e4]
    ev = _make_evaluator(m)
    assert verify_point(m, values, evaluator=ev).ok
    P = paid(m)
    L, _ = ap.certify(P, prices, ap.Budget(time.perf_counter() + 5))
    assert L <= ev.evaluate_objective(values)


@pytest.mark.parametrize("status", ["infeasible", "unbounded", "error"])
def test_no_floor_on_nonbounding_status(status):
    m, *_ = family()
    setattr(m, ap._PENDING, ap.SolveState(m, True, ap.Certificate(2, ap.signature(m), 0, 1)))
    r = SolveResult(status=status, bound=None, bound_valid=False)
    ap.retain_result(m, r)
    assert r.bound is None and not r.bound_valid


def test_backend_exception_keeps_completed_certificate(monkeypatch):
    m, *_ = family()
    plan = ap.recognize(m, time.perf_counter() + 5)

    def broken(*args):
        raise RuntimeError("HiGHS backend failure")

    monkeypatch.setattr(ap, "_lp_point", broken)
    c = ap.root_bound(plan, 60)
    assert c.rounds == 1 and c.bound > 2.9


def test_stall_stops_counted_rounds(monkeypatch):
    m, *_ = family()
    plan = ap.recognize(m, time.perf_counter() + 5)
    monkeypatch.setattr(ap, "_lp_point", lambda *args: np.ones(1))
    c = ap.root_bound(plan, 60, deterministic=True)
    assert c.rounds == 4


def test_admission_preserves_limit_and_backdates_ordinary_clock(monkeypatch):
    import inspect

    from discopt._relax import allocation_dispatch as dispatch
    from discopt.solver import solve_model

    monkeypatch.setattr(dispatch, "ROOT_ENABLED", True)
    monkeypatch.setattr(dispatch, "root", ap, raising=False)
    m, *_ = family()
    args = (m,)
    kwargs = {"time_limit": 60.0}
    with ap.solve_scope(m):
        a, k = ap.pre_step(inspect.signature(solve_model), args, kwargs)
        assert a is args and k is kwargs
        state = ap._ACTIVE.get()
        assert state.certificate is not None
        now = time.perf_counter()
        assert dispatch.anchor(now, m) == now - state.gate_seconds
        assert dispatch.anchor(now, m) == now
    ap.retain_result(m, SolveResult(status="unknown"))


def test_refused_gate_polls_inside_polynomial_work(monkeypatch):
    m = dm.Model()
    y = m.binary("y")
    x = [m.continuous(f"x{i}", lb=0) for i in range(30)]
    m.minimize(sum(v * v for v in x) + y)
    ticks = []

    def clock():
        ticks.append(1)
        return len(ticks)

    monkeypatch.setattr(ap.time, "perf_counter", clock)
    with pytest.raises(ap.Refuse, match="deadline"):
        ap.recognize(m, 100)
    assert len(ticks) <= 101


def test_dominated_floor_reports_no_root_action(monkeypatch, capsys):
    m, *_ = family()
    setattr(
        m,
        ap._PENDING,
        ap.SolveState(m, True, ap.Certificate(2, ap.signature(m), 0, 1), 0, True, True),
    )
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    ap.retain_result(m, SolveResult(status="feasible", objective=4, bound=3, bound_valid=True))
    assert "acted=0" in capsys.readouterr().err


def test_admitted_allocation_timing_buckets_partition_wall():
    # A subprocess owns the import-time switch selection.
    script = """
from discopt import Model
m=Model();x=m.continuous('x',lb=0);y=m.binary('y')
m.subject_to(x==1);m.subject_to(x-y<=0);m.minimize(2*x*x+y)
r=m.solve(time_limit=2,threads=1,max_nodes=1)
assert abs(r.wall_time-r.rust_time-r.python_time)<1e-8,(r.wall_time,r.rust_time,r.python_time)
"""
    env = {
        **os.environ,
        "DISCOPT_ALLOCATION_PROJECTION_MASTER": "1",
        "DISCOPT_ROTATED_CONE_ORACLE": "0",
    }
    r = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=30
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_box_cap_encloses_native_binary64_rounding():
    from discopt.validation.feasibility import check_variable_bounds

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=0.1)
    u = m.continuous("u", lb=0, ub=0.2)
    y = m.binary("y")
    z = m.binary("z")
    m.subject_to(x + u == 0.2)
    m.subject_to(x - y <= 0)
    m.subject_to(u - z <= 0)
    m.minimize(x * x + u * u + y + z)
    cap = float(np.float64(0.1) + (np.float64(1e-6) + np.float64(1e-4) * np.float64(0.1)))
    assert check_variable_bounds(m, np.array([cap, 0.2 - cap, 1, 1])).ok
    assert paid(m).blocks[0].arcs[0].upper[1] >= ap.Q(cap)


def test_deterministic_round_count_ignores_component_clock(monkeypatch):
    m, *_ = family()
    plan = ap.recognize(m, time.perf_counter() + 5)
    monkeypatch.setattr(ap, "_lp_point", lambda *args: np.ones(1))
    tick = [0]

    def clock():
        tick[0] += 0.03
        return 1_000_000 + tick[0]

    monkeypatch.setattr(ap.time, "perf_counter", clock)
    d = ap.root_bound(plan, 60, deterministic=True, clock=clock)
    tick[0] = 0
    w = ap.root_bound(plan, 60, deterministic=False, clock=clock)
    assert d.rounds == 4 and w.rounds < d.rounds


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_live_pounce_callback_chain_is_baseline(enabled):
    script = """
import inspect,json,sys,hashlib
import numpy as np
from discopt import Model
from discopt.solver import _make_evaluator
import discopt.solvers.nlp_pounce as n
base=json.load(open(sys.argv[1]))['solvers/nlp_pounce.py']
m=Model();x=m.continuous('x',lb=-2,ub=2);m.minimize(x*x)
class Stop(BaseException):pass
def capture(*a,**k):
 f=inspect.currentframe().f_back;names=[]
 while f:
  c=f.f_code
  if c.co_filename.endswith('/nlp_pounce.py'):
   v=[c.co_nlocals,c.co_stacksize,hashlib.sha256(json.dumps(list(c.co_varnames)).encode()).hexdigest(),list(c.co_cellvars),list(c.co_freevars)]
   assert v==base[c.co_qualname],c.co_qualname
   names.append(c.co_qualname)
  f=f.f_back
 assert names==['solve_nlp.<locals>._solve_with','solve_nlp'],names
 raise Stop
n._run_solve=capture
try:n.solve_nlp(_make_evaluator(m),np.array([1.]))
except Stop:pass
else:raise AssertionError('native call boundary was never reached')
"""
    env = {
        **os.environ,
        "DISCOPT_ALLOCATION_PROJECTION_MASTER": enabled,
        "DISCOPT_ROTATED_CONE_ORACLE": enabled,
    }
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(__file__).with_name("allocation_projection_callback_frames.json")),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("failure", [RuntimeError, np.linalg.LinAlgError])
def test_unexpected_failure_before_first_proof_refuses(monkeypatch, failure):
    import inspect

    from discopt.solver import solve_model

    m, *_ = family()
    args, kwargs = (m,), {"time_limit": 60.0}

    def broken(*args):
        raise failure("untrusted numerical backend")

    monkeypatch.setattr(ap, "pay", broken)
    with ap.solve_scope(m):
        a, k = ap.pre_step(inspect.signature(solve_model), args, kwargs)
        assert a is args and k is kwargs
        assert ap._ACTIVE.get().certificate is None
    result = SolveResult(status="unknown", bound=None, bound_valid=False)
    ap.retain_result(m, result)
    assert result.bound is None and not result.bound_valid


def test_expired_refusal_does_not_start_fresh_ordinary_budget(monkeypatch):
    import inspect

    from discopt._relax import allocation_dispatch as dispatch
    from discopt.solver import solve_model

    m, *_ = family()
    ticks = [0.0]

    def slow_refusal(*args):
        ticks[0] = 2.0
        raise ap.Refuse("expired gate")

    monkeypatch.setattr(dispatch, "ROOT_ENABLED", True)
    monkeypatch.setattr(dispatch, "root", ap, raising=False)
    monkeypatch.setattr(ap.time, "perf_counter", lambda: ticks[0])
    monkeypatch.setattr(ap, "recognize", slow_refusal)
    args, kwargs = (m,), {"time_limit": 1.0}
    with ap.solve_scope(m):
        result, a, k = dispatch.prepare(inspect.signature(solve_model), args, kwargs)
        assert a is args and k is kwargs
        assert result.status == "time_limit"
        assert result.bound is None and not result.bound_valid


@pytest.mark.parametrize(
    "exploration", [[1.0, -100.0, -10.0, -1.0], [1.0, -1.0, -10.0, -100.0]]
)
def test_stall_allows_price_exploration_below_previous_best(monkeypatch, exploration):
    m, *_ = family()
    plan = ap.recognize(m, time.perf_counter() + 5)
    original = ap.certify
    values = iter(exploration + [2.9, 2.9, 2.9, 2.9])

    def improving(*args):
        value, rows = original(*args)
        return min(value, next(values)), rows

    monkeypatch.setattr(ap, "certify", improving)
    monkeypatch.setattr(ap, "_lp_point", lambda *args: np.ones(1))
    result = ap.root_bound(plan, 60, deterministic=True)
    assert result.bound == 2.9 and result.rounds == 8


def test_admitted_root_attempt_preserves_earlier_convex_kernel_timing():
    script = """
import time
from discopt import Model
from discopt.solvers import _convex_kernel as ck
def decline(*args,**kwargs):
 time.sleep(.02)
 return None
ck.try_convex_solve=decline
ck.last_attempt_seconds=lambda:.02
ck.last_attempt_rust_seconds=lambda:.01
m=Model();x=m.continuous('x',lb=0);y=m.binary('y')
m.subject_to(x==1);m.subject_to(x-y<=0);m.minimize(2*x*x+y)
r=m.solve(time_limit=2,threads=1,max_nodes=1)
assert r.wall_time>=.02 and r.rust_time>=.01,(r.wall_time,r.rust_time)
assert abs(r.wall_time-r.rust_time-r.python_time)<1e-8
"""
    env = {
        **os.environ,
        "DISCOPT_ALLOCATION_PROJECTION_MASTER": "1",
        "DISCOPT_FEATURE_MARKERS": "1",
        "DISCOPT_ROTATED_CONE_ORACLE": "0",
        "DISCOPT_CONVEX_KERNEL": "1",
        "DISCOPT_CONVEX_KERNEL_DEFER_TO_ROUTE": "0",
    }
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr


    proof = re.search(r"\[allocationprojection-root\] rounds=([1-9]\d*) bound=([^\s]+)", result.stderr)
    assert proof and 2.99 <= float(proof[2]) <= 3.0, result.stderr


def test_cone_polish_uses_outer_deadline_after_first_attempt(monkeypatch):
    from types import SimpleNamespace

    import discopt.solver as solver
    import discopt.solvers.nlp_pounce as pounce
    from discopt.solvers import NLPResult, SolveStatus

    now, grants = [0.0], []
    monkeypatch.setattr(solver.time, "perf_counter", lambda: now[0])

    def solve(evaluator, start, **kwargs):
        grants.append(kwargs["options"]["max_wall_time"])
        if len(grants) == 1:
            now[0] = 0.2
            return NLPResult(status=SolveStatus.ITERATION_LIMIT, x=start, objective=1.0)
        return NLPResult(status=SolveStatus.OPTIMAL, x=start, objective=1.0)

    monkeypatch.setattr(pounce, "solve_nlp", solve)
    result = solver._solve_node_nlp_pounce(
        SimpleNamespace(_rotated_cone_deadline=100.0),
        np.array([0.0]), np.array([-1.0]), np.array([1.0]), None,
        {"max_wall_time": 1.0}, convex=True,
    )
    assert grants == [1.0, 1.0]
    assert result.status == SolveStatus.OPTIMAL


@pytest.mark.parametrize("ordinary_clock,expected", [(17.0, 15.0), (11.0, 10.0), (8.0, 8.0)])
def test_anchor_charges_only_allocation_work_missing_from_main_clock(
    monkeypatch, ordinary_clock, expected
):
    from discopt._relax import allocation_dispatch as dispatch

    m, *_ = family()
    monkeypatch.setattr(dispatch, "ROOT_ENABLED", True)
    monkeypatch.setattr(dispatch, "root", ap, raising=False)
    with ap.solve_scope(m):
        state = ap._ACTIVE.get()
        state.started, state.gate_seconds, state.anchor_pending = 10.0, 2.0, True
        assert dispatch.anchor(ordinary_clock, m) == expected
        assert dispatch.anchor(ordinary_clock, m) == ordinary_clock


def test_zero_cost_refusal_preserves_another_prestep_time_deduction(monkeypatch):
    from discopt._relax import allocation_dispatch as dispatch

    m, *_ = family()
    monkeypatch.setattr(dispatch, "ROOT_ENABLED", True)
    monkeypatch.setattr(dispatch, "root", ap, raising=False)
    with ap.solve_scope(m):
        state = ap._ACTIVE.get()
        state.started, state.gate_seconds, state.anchor_pending = 0.0, 0.0, True
        # Another pre-step spent three seconds and returned time_limit=7.
        start = dispatch.anchor(3.0, m)
        assert 7.0 - (3.0 - start) == 7.0


@pytest.mark.parametrize("master", [False, True])
def test_cone_bound_keeps_main_highs_threads_when_master_off(monkeypatch, master):
    pytest.importorskip("highspy")
    import discopt.solvers.convex_node_bound as bounds
    import discopt.solvers.lp_milp_highs as lp
    from discopt._relax.integer_quadratic import _libm_premise
    from discopt._relax.rotated_cone import prepare

    if not _libm_premise():
        pytest.skip("requires the rotated-cone libm premise")

    m, *_ = family(True)
    cone = prepare(m)
    evaluator = _make_evaluator(cone)._rotated_cone_bound_evaluator
    evaluator._rotated_cone_deadline = time.perf_counter() + 10
    monkeypatch.setattr(bounds, "_ALLOCATION_MASTER", master)
    observed = []

    class Captured(BaseException):
        pass

    def capture(highspy, options):
        observed.extend(options)
        raise Captured

    monkeypatch.setattr(lp, "_new_highs", capture)
    with pytest.raises(Captured):
        bounds.convex_node_safe_bound(
            evaluator, np.array([1.0, 1.0, 1.0]),
            np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 10.0]),
            *_infer_constraint_bounds(cone, evaluator),
        )
    options = dict(observed)
    assert options["presolve"] == "off"
    if master:
        assert options["threads"] == 1 and options["parallel"] == "off"
    else:
        assert "threads" not in options and "parallel" not in options


def _guard_model():
    m = dm.Model()
    x, u = m.continuous('x', lb=0), m.continuous('u', lb=0)
    y, z = m.binary('y'), m.binary('z')
    m.subject_to(x + u == 1)
    m.subject_to(x - y <= 0)
    m.subject_to(u - z <= 0)
    m.minimize(x*x + 10*u*u + y + z)
    return m


def test_earlier_incumbent_is_kept_when_model_solve_overwrites_it():
    from discopt._evaluator_cache import solution_state_fingerprint

    m = _guard_model()
    previous = SolveResult(status='feasible', objective=2., x={'x': 1., 'u': 0., 'y': 1., 'z': 0.})
    previous._problem_fingerprint = solution_state_fingerprint(m)
    m._last_solve_result = previous
    with ap.solve_scope(m):
        state = ap._ACTIVE.get()
        state.certificate = ap.Certificate(3., ap.signature(m), 0, 1)
        result = SolveResult(status='feasible', objective=11., bound=None, bound_valid=False,
                             x={'x': 0., 'u': 1., 'y': 0., 'z': 1.})
        m._last_solve_result = result
    ap.retain_result(m, result)
    assert result.bound is None and not result.bound_valid
    assert result.objective == 11.


@pytest.mark.parametrize('point', [[1., 0., 1., 0.], None])
def test_supplied_or_unpriceable_point_refuses_the_paid_floor(point):
    from discopt.solvers._publication import start_points

    m = _guard_model()
    state = ap.SolveState(m, certificate=ap.Certificate(3., ap.signature(m), 0, 1),
                          known=start_points(warm_start={'x': point}) if point is not None else [None])
    setattr(m, ap._PENDING, state)
    result = SolveResult(status='feasible', objective=11., bound=1., bound_valid=True,
                         x={'x': 0., 'u': 1., 'y': 0., 'z': 1.})
    ap.retain_result(m, result)
    assert result.bound == 1. and result.bound_valid


def test_returned_point_is_priced_even_when_reported_objective_is_larger():
    m = _guard_model()
    setattr(m, ap._PENDING, ap.SolveState(m, certificate=ap.Certificate(3., ap.signature(m), 0, 1)))
    result = SolveResult(status='feasible', objective=11., bound=None, bound_valid=False,
                         x={'x': 1., 'u': 0., 'y': 1., 'z': 0.})
    ap.retain_result(m, result)
    assert result.bound is None and not result.bound_valid


def test_guard_checks_integer_rounding_and_refuses_one_ulp_crossing():
    m, *_ = family()
    for bound, point in [(3.000002, [1., 1.000005]), (np.nextafter(3., np.inf), [1., 1.])]:
        setattr(m, ap._PENDING, ap.SolveState(m, certificate=ap.Certificate(bound, ap.signature(m), 0, 1),
                                            known=[point]))
        result = SolveResult(status='feasible', objective=4., bound=None, bound_valid=False)
        ap.retain_result(m, result)
        assert result.bound is None and not result.bound_valid


def test_shared_guard_runs_again_immediately_before_installation(monkeypatch):
    from discopt.solvers import _publication as publication

    m, *_ = family()
    setattr(m, ap._PENDING, ap.SolveState(m, certificate=ap.Certificate(2., ap.signature(m), 0, 1)))
    calls = []
    def crossing(*args, **kwargs):
        calls.append(1)
        return len(calls) == 2
    monkeypatch.setattr(publication, 'starts_beat', crossing)
    result = SolveResult(status='unknown', bound=None, bound_valid=False)
    ap.retain_result(m, result)
    assert len(calls) == 2 and result.bound is None and not result.bound_valid


def test_replacing_objective_expression_on_same_holder_refuses_certificate():
    m, x, *_ = family()
    old = ap.signature(m)
    setattr(m, ap._PENDING, ap.SolveState(m, certificate=ap.Certificate(2., old, 0, 1)))
    m._objective.expression = 100*x*x
    assert ap.signature(m) != old
    result = SolveResult(status='feasible', objective=100., bound=None, bound_valid=False)
    ap.retain_result(m, result)
    assert result.bound is None and not result.bound_valid


def test_allocation_and_boolean_clocks_charge_only_their_separate_work(monkeypatch):
    from discopt import _boolean_levels_entry as levels
    from discopt._relax import allocation_dispatch as dispatch

    m, *_ = family()
    monkeypatch.setattr(dispatch, 'ROOT_ENABLED', True)
    monkeypatch.setattr(dispatch, 'root', ap, raising=False)
    with ap.solve_scope(m):
        state = ap._ACTIVE.get()
        state.started, state.gate_seconds, state.anchor_pending = 10., 2., True
        token = levels._elapsed.set((id(m), 12., 3.))
        try:
            assert dispatch.clock_start(m, 19.) == 14.
            assert dispatch.clock_start(m, 19.) == 19.
        finally:
            levels._elapsed.reset(token)


def test_native_environment_refusal(monkeypatch):
    from discopt._relax import integer_quadratic

    m, *_ = family()
    monkeypatch.setattr(integer_quadratic, '_libm_premise', lambda: False)
    with pytest.raises(ap.Refuse, match='native binary64 environment'):
        paid(m)


def test_publication_refuses_when_native_environment_changes(monkeypatch):
    m, *_ = family()
    state = ap.SolveState(m)
    state.certificate = ap.Certificate(2.5, ap.signature(m), 0.01, 1)
    setattr(m, ap._PENDING, state)
    result = SolveResult(status="time_limit", objective=3.0, bound=1.0, bound_valid=True)
    monkeypatch.setattr(ap, "_native_environment", lambda: False)
    ap.retain_result(m, result)
    assert result.bound == 1.0


def test_payment_refuses_non_tape_precision(monkeypatch):
    monkeypatch.setenv("DISCOPT_NLP_EVAL", "jax")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    m, *_ = family()
    with pytest.raises(ap.Refuse, match="binary64 environment"):
        paid(m)


def test_payment_refuses_when_tape_falls_back_to_jax(monkeypatch):
    import discopt._tape_nlp_evaluator as tape

    monkeypatch.setenv("DISCOPT_NLP_EVAL", "tape")
    monkeypatch.setattr(tape, "pounce_usable", lambda: False)
    m, *_ = family()
    with pytest.raises(ap.Refuse, match="binary64 environment"):
        paid(m)


def test_objective_payment_carries_underflow_through_later_coefficient():
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x, y = m.continuous("x", lb=0), m.binary("y")
    m.subject_to(x == 1e-160)
    m.subject_to(x - y <= 0)
    m.minimize((x * x) * 1e300)
    point = np.array([1e-160, 1.0])
    native = make_evaluator(m).evaluate_objective(point)
    assert verify_point(m, point, with_objective=True).ok
    p = paid(m)
    a = p.blocks[0].arcs[0]
    # A native compiler may regroup this product. Pay either order, including
    # subnormal x*x followed by multiplication by the large coefficient.
    source_order = float((np.float64(point[0]) * np.float64(point[0])) * np.float64(1e300))
    cost = a.coefficient * ap.Q(point[0]) ** 2
    assert cost > ap.Q(source_order)
    assert p.constant + cost <= min(ap.Q(native), ap.Q(source_order))


@pytest.mark.parametrize("change", ["sense", "rhs", "domain"])
def test_publication_refuses_changed_row_or_variable_domain(change):
    m, x, y, _ = family()
    source = ap.signature(m)
    setattr(m, ap._PENDING, ap.SolveState(
        m, certificate=ap.Certificate(2.5, source, 0, 1)))
    if change == "sense":
        m._constraints[0].sense = "<="
    elif change == "rhs":
        m._constraints[0].rhs = -1.0
    else:
        y.var_type = dm.VarType.CONTINUOUS
    assert ap.signature(m) != source
    result = SolveResult(status="time_limit", objective=3.0, bound=1.0, bound_valid=True)
    ap.retain_result(m, result)
    assert result.bound == 1.0


@pytest.mark.parametrize("tree_bound", [2.0, 2.5])
def test_non_improving_floor_preserves_main_result(tree_bound):
    m, *_ = family()
    setattr(m, ap._PENDING, ap.SolveState(
        m, certificate=ap.Certificate(2.0, ap.signature(m), 0, 1)))
    result = SolveResult(status="feasible", objective=3.0, bound=tree_bound,
                         bound_valid=True, bound_source="bnb_tree", gap=0.25,
                         solver_stats={"ordinary": 1})
    before = vars(result).copy()
    ap.retain_result(m, result)
    assert vars(result) == before
