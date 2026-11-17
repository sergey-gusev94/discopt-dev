"""Publication arithmetic and resource refusals at the public Boolean entry."""

import math
import os
import subprocess
import sys
import time
import tracemalloc
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from discopt.solvers import boolean_exact as exact
from discopt.solvers import boolean_levels as levels
from test_boolean_levels import layered


class Rows:
    """A huge declaration that records visits without allocating its contents."""

    def __init__(self, count, row):
        self.count, self.row, self.visits = count, row, 0

    def __len__(self):
        return self.count

    def __iter__(self):
        for _ in range(self.count):
            self.visits += 1
            yield self.row


def test_structural_row_refusal_visits_and_allocates_nothing():
    m = layered()
    rows = m._constraints = Rows(8_000_000, m._constraints[0])
    deadline = time.perf_counter() + 60
    activity = {}
    tracemalloc.start()
    try:
        assert levels.try_solve_levels(m, deadline=deadline, activity=activity) is None
        assert exact.try_solve_boolean(m, deadline=deadline, emit_marker=False) is None
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert rows.visits == 0 and peak < 2**20
    assert m._constraints is rows and activity == {}
    assert m._constraints is rows  # refusal retains the caller-owned declarations


def test_legacy_row_validation_reserves_work_before_visiting(monkeypatch):
    m = layered()
    rows = m._constraints = Rows(100, m._constraints[0])
    monkeypatch.setattr(exact, "_MAX_WORK", 199)
    assert exact.try_solve_boolean(m, emit_marker=False) is None
    assert rows.visits == 0


def test_variable_declarations_reserve_work_before_capture(monkeypatch):
    m = layered()
    budget = exact._Budget(work=exact._MAX_WORK)
    with pytest.raises(exact._Decline, match="work limit"):
        exact._Source(m, budget)


def test_snapshot_storage_is_reserved_before_bound_copy():
    class Bounds(np.ndarray):
        def tobytes(self, *a, **k):
            pytest.fail("snapshot copied a bound before reserving its storage")

    a = np.zeros(1000).view(Bounds)
    variable = SimpleNamespace(lb=a, ub=a, shape=(1000,), var_type="unused")
    m = SimpleNamespace(_variables=[variable], _constraints=[])
    with pytest.raises(exact._Decline, match="snapshot storage"):
        levels._declaration_snapshot(m, exact._Budget(), limit=1000)


def test_component_minimum_scan_is_precharged(monkeypatch):
    # The first slot has k independent components: repeated min(vertices) is
    # quadratic. Bound actual visited set entries rather than elapsed time.
    k = 1500
    graph = [set() for _ in range(3 * k)]
    for i in range(k):
        for u, v in ((i, k + i), (k + i, 2 * k + i), (k + i, 2 * k + (i + 1) % k)):
            graph[u].add(v)
            graph[v].add(u)
    budget = exact._Budget()
    with pytest.raises(exact._Decline, match="work limit"):
        levels._orders(graph, budget)
    assert budget.work <= exact._MAX_WORK + 2 * k


def test_component_loop_polls_deadline(monkeypatch):
    calls = 0

    class Budget(exact._Budget):
        def charge(self, amount=1):
            nonlocal calls
            if amount == 0:
                calls += 1
                raise exact._Decline("component deadline")
            super().charge(amount)

    graph = [{1}, {0, 2}, {1, 3}, {2}]
    with pytest.raises(exact._Decline, match="component deadline"):
        levels._orders(graph, Budget())
    assert calls == 1


@pytest.mark.parametrize("sign", [-1, 1])
def test_absolute_objective_epsilon_boundary(sign):
    inside = math.nextafter(1e-9, 0)
    value, gap = exact._native_objective(sign * inside, Fraction(0), sign)
    assert value == sign * inside and gap == inside
    # Binary64 1e-9 lies just ABOVE the exact decimal cap, so rounding the
    # threshold to float would incorrectly accept this point.
    for outside in (1e-9, math.nextafter(1e-9, math.inf)):
        with pytest.raises(exact._Decline):
            exact._native_objective(sign * outside, Fraction(0), sign)
    with pytest.raises(exact._Decline):
        exact._native_objective(float(2**40 + 1), Fraction(2**40), sign=1)


@pytest.mark.parametrize("route", ["window", "levels"])
def test_native_witness_value_is_reported_consistently(monkeypatch, route):
    import discopt.validation.feasibility as f

    original = f.verify_point

    def verify(*args, **kwargs):
        checked = original(*args, **kwargs)
        return f.VerifyResult(checked.ok, checked.objective - 2**-30, "checked test value")

    monkeypatch.setattr(f, "verify_point", verify)
    m = layered()
    result = (
        exact.try_solve_boolean(m, emit_marker=False)
        if route == "window"
        else levels.try_solve_levels(m, deadline=time.perf_counter() + 60)
    )
    assert result is not None
    assert result.objective == 42 - 2**-30 and result.bound == 42
    assert result.gap > 0 and result.gap_certified


@pytest.mark.parametrize(
    "sense,row,offset,expected",
    [
        ("min", ">=", 0, -42),
        ("min", "==", 0, -42),
        ("max", "==", 0, 42),
        ("min", "<=", 0, None),
        ("max", ">=", 0, None),
        ("max", "==", 2**53, 2**53 + 42),
        ("max", "==", 10**17, None),
        ("max", "==", 2**60, None),
    ],
)
def test_carrier_orientations_and_constants(sense, row, offset, expected):
    m = layered()
    constraint = m._constraints[0]
    if sense == "min":
        # z <= F becomes z >= -F after negating the carrier coordinate.
        constraint.body = 2 * m._variables[1] - constraint.body
        m.minimize(m._variables[1] + offset)
    else:
        m.maximize(m._variables[1] + offset)
    constraint.sense = row
    result = levels.try_solve_levels(m, deadline=time.perf_counter() + 60)
    assert (None if result is None else result.objective) == expected


@pytest.mark.parametrize("route", ["window", "levels"])
def test_public_cube_null_cancellation_refuses_false_certificate(route):
    # Exercise the public entry with switches set BEFORE importing discopt.
    # The null square is zero over the exact cube; native evaluation loses
    # low bits at the witness. Stop at the ordinary route after the refusal.
    code = r"""
import discopt.modeling as dm
import discopt.solver as solver
import discopt._boolean_levels_entry as entry
import discopt.solvers.boolean_exact as exact
import discopt.solvers.boolean_levels as levels
m = dm.Model()
x = m.binary("x", shape=(24,))
labels = [(7*i)%24 for i in range(24)]
F = sum(x[labels[3*t+i]] + x[labels[3*(t+1)+j]]
        - 2*x[labels[3*t+i]]*x[labels[3*(t+1)+j]]
        for t in range(7) for i in range(3) for j in (i, (i+1)%3)) + x[0]/8
M = 2**30
m.maximize(2**40 + F - (M+x[0])**2 + 2**60 + 2**31*x[0] + x[0])
# The direct probes must refuse too, independent of entry precedence.
import time
assert exact.try_solve_boolean(m, emit_marker=False) is None
activity = {}
assert levels.try_solve_levels(m, deadline=time.perf_counter()+60, activity=activity) is None
assert activity.get("applicable"), "cancellation probe must reach the level kernel"
if ROUTE == "levels":
    exact.try_solve_boolean = lambda *a, **k: None
original = entry.attempt if ROUTE == "levels" else solver._try_boolean_entry
class Refused(Exception): pass
def checked(args):
    assert not original(args)
    raise Refused
if ROUTE == "levels":
    entry.attempt = checked
else:
    solver._try_boolean_entry = checked
try:
    m.solve(time_limit=60, threads=1)
except Refused:
    pass
else:
    raise AssertionError("public entry did not run")
""".replace("ROUTE", repr(route))
    env = dict(os.environ, DISCOPT_BOOLEAN_EXACT="1", DISCOPT_BOOLEAN_EXACT_LEVELS=str(int(route == "levels")))
    # Isolate the inherited public entry from main's other default-on proofs.
    for name in ("INTEGER_QUADRATIC", "GRID_COUNTS", "REFLECTION_RESCUE", "DIAGONAL_ATTAINMENT",
                 "FINITE_FIBERS", "NUCLEAR_ROOT_BOUNDS", "BINARY_ALIASES", "COMPOSITE_ENVELOPES",
                 "TERM_CONVEXITY", "LOG_SPACE_MONOMIALS", "TRIM_LOSS_CELLS"):
        env["DISCOPT_" + name] = "0"
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=90)


def test_level_gate_uses_work_caps_and_a_margin_backstop(monkeypatch):
    # Advance the Python detector by a second: the previous 0.6 s gate would
    # refuse. Static admission still reaches native work, with the remainder
    # of the 90%-of-half allowance, rather than a throughput prediction.
    now = [100.0]
    monkeypatch.setattr(levels.time, "perf_counter", lambda: now[0])
    real_orders = levels._orders

    def slow_orders(*args):
        now[0] += 1.0
        return real_orders(*args)

    monkeypatch.setattr(levels, "_orders", slow_orders)
    import discopt._rust as native

    calls = []
    monkeypatch.setattr(native, "boolean_levels_solve", lambda *a: calls.append(a[-1]))
    activity = {}
    assert levels.try_solve_levels(layered(), deadline=160.0, activity=activity) is None
    assert activity["applicable"] and calls == [26.0]
