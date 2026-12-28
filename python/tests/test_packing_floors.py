"""Observable recognition, geometric bounds, refusal and tolerance contracts."""

import itertools
import math
import pathlib
import subprocess
import sys
import weakref
from fractions import Fraction
import pytest
import discopt.modeling as dm
from discopt._relax.packing_floors import (
    Budget,
    Geometry,
    Interval,
    Reader,
    Refuse,
    add_poly,
    certificate,
    class_orders,
    composition,
    prepare,
    recognize,
    window,
)


def packing(n=4, square=False):
    m = dm.Model()
    x = [m.continuous(f"x{i}", lb=0.5, ub=6) for i in range(n)]
    y = [m.continuous(f"y{i}", lb=0.5, ub=6) for i in range(n)]
    W = m.continuous("W", lb=1, ub=6)
    H = W if square else m.continuous("H", lb=1, ub=6)
    A = m.continuous("area", lb=0, ub=36)
    z = m.continuous("objective", lb=-10, ub=36)
    for i in range(n):
        m.subject_to(x[i] - W <= -0.5)
        m.subject_to(y[i] - H <= -0.5)
        for j in range(i):
            m.subject_to((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 >= 1)
    m.subject_to(A - W * H == 0)
    m.subject_to(z - A == -math.pi)
    m.minimize(z)
    return m


@pytest.mark.parametrize("D", [0, math.sqrt(3) / 2, 1, 2, 2.1])
def test_three_point_breakpoints(D):
    expected = 2 if D == 0 else 0.5 if D == math.sqrt(3) / 2 else math.sqrt(0.75) if D == 1 else 0
    if D == math.sqrt(3) / 2:
        expected = 1
    assert window(1, D, 2) <= expected + 2e-15
    assert window(1, D, 2) >= expected - 2e-7
    assert window(0, D, 2) == 0


def test_composition_covers_all_tiny_compositions():
    def partitions(n):
        if not n:
            yield []
        for first in range(1, n + 1):
            for tail in partitions(n - first):
                yield [first] + tail

    for n in range(2, 7):
        expected = max(sum(window(1, 0.7, t) for t in p) for p in partitions(n - 1))
        actual = composition(n, 1, 0.7, Budget(10000))
        assert actual <= expected + 1e-14
        assert actual >= expected - 1e-12


def test_exact_coefficients_and_incomplete_graph_refuse():
    with pytest.raises(Refuse):
        add_poly({(0,): Fraction(2**60)}, {(0,): Fraction(1)}, Budget(100))
    m = packing()
    assert len(recognize(m)) == 1
    del m._constraints[4]
    assert recognize(m) == []


def test_published_c41_floor_and_original_model_preserved():
    m = packing(square=True)
    (b,) = recognize(m)
    i, floor, _ = certificate(m, b)
    assert 0.7 < floor < 4 - math.pi - 1e-4
    old = [(v.lb, v.ub) for v in m._variables]
    from _solve_entry import owned

    with owned(m):
        assert prepare(m) is m
        assert m._variables[i].lb == floor
    assert old == [(v.lb, v.ub) for v in m._variables]


def test_pair_chains_preserve_a_grid_configuration():
    r = [0.5] * 4
    s = [[0 if i == j else 1 for j in range(4)] for i in range(4)]
    boxes = [Interval(0.5, 1.5)] * 4
    g = Geometry(r, s, boxes, boxes, 0, 0, Budget(1000000))
    assert 1.9 < g.requirement(2) <= 2
    assert len(class_orders(r, s)) == 1
    assert class_orders([0.1, 0.2, 0.3, 0.4], s) == []


def test_near_tolerance_point_survives_published_floor():
    m = packing(square=True)
    _, floor, _ = certificate(m, recognize(m)[0])
    # Four centers in a square at a separation and wall violation accepted by
    # the source verifier. The nominal exact floor is 4-pi.
    import numpy as np
    from discopt.validation.feasibility import verify_point

    def point_at(tau):
        side = 2 - 2 * tau
        near, far = 0.5 - tau / 2, side - 0.5 + tau / 2
        values = dict(zip([f"x{i}" for i in range(4)], [near, near, far, far]))
        values.update(zip([f"y{i}" for i in range(4)], [near, far, near, far]))
        values.update(W=side, area=side * side - tau / 2,
                      objective=side * side - math.pi - tau)
        return np.array([values[v.name] for v in m._variables])

    accepted, rejected = 0.0, 0.001
    assert not verify_point(m, point_at(rejected)).ok
    for _ in range(50):
        mid = (accepted + rejected) / 2
        if verify_point(m, point_at(mid)).ok:
            accepted = mid
        else:
            rejected = mid
    point = point_at(accepted)
    assert accepted > 2e-7
    assert verify_point(m, point).ok
    assert not verify_point(m, point_at(rejected)).ok
    objective = point[-1]
    assert floor < objective < 4 - math.pi


@pytest.mark.parametrize("enabled", ["0", "1", "report"])
def test_search_function_has_no_wrapper_in_fresh_interpreter(enabled):
    code = """import discopt.solver as s
f=s.solve_model
frames=[]
while True:
    frames.append(f.__code__.co_filename)
    if not hasattr(f,'__wrapped__'):
        break
    f=f.__wrapped__
assert not any('packing_floors' in p for p in frames)
print('baseline frames')
"""
    import os

    env = os.environ.copy()
    env["DISCOPT_PACKING_FLOORS"] = enabled
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "baseline frames"


@pytest.mark.parametrize("value, expected", [(None, "True True"), ("0", "False False")])
def test_report_mode_is_the_default(value, expected):
    code = """import discopt.solver as s
print(s._PACKING_FLOORS_REPORT, hasattr(s._declared_box_tightening, '__wrapped__'))
"""
    import os

    env = os.environ.copy()
    env.pop("DISCOPT_PACKING_FLOORS", None)
    if value is not None:
        env["DISCOPT_PACKING_FLOORS"] = value
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == expected


def test_permutation_subsets_and_budget_refusal():
    m = packing()
    (b,) = recognize(m)
    first = certificate(m, b)
    m._constraints.reverse()
    assert certificate(m, recognize(m)[0]) == first
    assert certificate(m, recognize(m)[0], limit=0)[1] <= first[1]
    square = packing(square=True)
    with pytest.raises(Refuse):
        certificate(square, recognize(square)[0], limit=0)
    # Dropping one incomplete containment object still leaves a valid triple.
    m = packing()
    del m._constraints[0]
    (block,) = recognize(m)
    assert len(block.xs) == 3


def test_root_extra_terms_and_nonunit_distance_refuse():
    m = dm.Model()
    x = [m.continuous(f"x{i}", lb=0, ub=1) for i in range(3)]
    y = [m.continuous(f"y{i}", lb=0, ub=1) for i in range(3)]
    t = m.continuous("t", lb=0, ub=3)
    for i in range(3):
        for j in range(i):
            norm = dm.sqrt((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2)
            m.subject_to(t - norm - 100 * (x[i] - x[j]) ** 2 <= 0)
    m.maximize(t)
    assert recognize(m) == []
    m = packing()
    # All distance rows scaled by two must refuse this unit-row grammar.
    for c in m._constraints:
        r = Reader(m)
        try:
            row = r.row(c)
            if sum(len(k) == 2 for k in row.poly) == 6:
                c.body = 2 * c.body
                c.rhs = 2 * float(c.rhs)
        except Refuse:
            pass
    assert recognize(m) == []


def test_subset_path_minima_against_exhaustive_orders():
    from discopt._relax.packing_floors import pair_chains

    q = [[0, 0.2, 0.6, 0.1], [0.2, 0, 0.7, 0.3], [0.6, 0.7, 0, 0.8], [0.1, 0.3, 0.8, 0]]
    lower = [0.2, 0.3, 0.4, 0.5]
    margins = [0.2, 0.3, 0.4, 0.5]
    exact_bound = -math.inf
    for size in range(1, 5):
        for subset in itertools.combinations(range(4), size):
            exact_bound = max(
                exact_bound,
                min(
                    lower[p[0]] + sum(q[i][j] for i, j in zip(p, p[1:])) + margins[p[-1]]
                    for p in itertools.permutations(subset)
                ),
            )
    actual = pair_chains(q, lower, margins, Budget(10000))
    assert actual <= exact_bound + 1e-15
    assert actual >= exact_bound - 1e-13
    with pytest.raises(Refuse):
        pair_chains(q, lower, margins, Budget(1))


def test_impossible_square_and_empty_side_domains_refuse():
    m = packing(square=True)
    next(v for v in m._variables if v.name == "W").ub = 1.1
    with pytest.raises(Refuse):
        certificate(m, recognize(m)[0])
    next(v for v in m._variables if v.name == "W").ub = 0.4
    with pytest.raises(Refuse):
        certificate(m, recognize(m)[0])


def test_objective_grammar_and_signed_dispersion_carriers():
    m = packing()
    z = next(v for v in m._variables if v.name == "objective")
    m.minimize(2 * z)
    assert recognize(m) == []
    m.maximize(z)
    assert recognize(m) == []
    caps = []
    for sign in (1, -1):
        m = dm.Model()
        x = [m.continuous(f"x{i}", lb=0, ub=1) for i in range(3)]
        y = [m.continuous(f"y{i}", lb=0, ub=1) for i in range(3)]
        t = m.continuous("t", lb=-math.inf, ub=math.inf)
        for i in range(3):
            for j in range(i):
                m.subject_to(sign * t - ((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2) <= 0)
        m.maximize(sign * t)
        (block,) = recognize(m)
        _, lo, hi = certificate(m, block)
        cap = hi if sign == 1 else -lo
        assert 1 <= cap < math.sqrt(2) + 0.01
        caps.append(cap)
    assert caps[0] == pytest.approx(caps[1], abs=1e-12)


def test_sos_and_array_rows_refuse_without_hiding_an_independent_block():
    m = dm.Model()
    a = m.continuous("a", lb=0, ub=1)
    b = m.continuous("b", lb=0, ub=1)
    m.sos1([a, b])
    m.minimize(a + b)
    assert recognize(m) == []
    assert prepare(m) is m
    m = packing()
    m.sos1(m._variables[:2])
    assert len(recognize(m)) == 1
    import numpy as np

    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=0, ub=1)
    m.subject_to(x <= np.ones(2))
    m.minimize(dm.sum(x))
    assert recognize(m) == []


def test_independent_array_variables_do_not_enter_the_certificate():
    import numpy as np

    m = packing(square=True)
    other = m.continuous("other", shape=(2,), lb=0, ub=1)
    m.subject_to(other <= np.ones(2))
    (block,) = recognize(m)
    _, floor, _ = certificate(m, block)
    assert 0.7 < floor < 4 - math.pi


def test_stored_norm_jacobian_cancellation_point_is_preserved():
    import numpy as np
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = [m.continuous(f"x{i}", lb=1e8 - 1, ub=1e8 + 1) for i in range(3)]
    y = [m.continuous(f"y{i}", lb=1e8 - 1, ub=1e8 + 1) for i in range(3)]
    u, v = [m.continuous(name, lb=0, ub=2) for name in ("u", "v")]
    t = m.continuous("t", lb=0, ub=math.inf)
    for i in range(3):
        for j in range(i):
            q = x[i] ** 2 + x[j] ** 2 - 2*x[i]*x[j] + y[i] ** 2 + y[j] ** 2 - 2*y[i]*y[j]
            rad = q - ((1e16*u + 1e-100*v) - 1e16*u) + 1e-100*v
            m.subject_to(t - dm.sqrt(rad) <= 0)
    m.maximize(t)
    point = np.array([1e8, 1e8 + .25, 1e8 + .5] + [1e8]*3 + [1, 1, 1e10])
    assert verify_point(m, point).ok
    block, = recognize(m)
    with pytest.raises(Refuse, match="norm Jacobian"):
        certificate(m, block)
    assert prepare(m) is m
    assert t.ub == math.inf and verify_point(m, point).ok


def test_one_numeric_budget_for_multiple_blocks_and_links(monkeypatch):
    import discopt._relax.packing_floors as pf

    m = packing(n=8)
    # A second independent coordinate block shares the objective carrier.
    z = m._variables[-1]
    x = [m.continuous(f"other_x{i}", lb=.5, ub=6) for i in range(8)]
    y = [m.continuous(f"other_y{i}", lb=.5, ub=6) for i in range(8)]
    W, H = [m.continuous(name, lb=1, ub=6) for name in ("other_W", "other_H")]
    A = m.continuous("other_A", lb=0, ub=36)
    for i in range(8):
        m.subject_to(x[i] - W <= -.5)
        m.subject_to(y[i] - H <= -.5)
        for j in range(i):
            m.subject_to((x[i] - x[j])**2 + (y[i] - y[j])**2 >= 1)
    m.subject_to(A - W*H == 0)
    m.subject_to(z - A == -math.pi)
    m.subject_to(z - A == -math.pi)
    assert len(recognize(m)) >= 2
    budgets = []
    original = pf.Budget.__init__

    def record(self, limit):
        original(self, limit)
        budgets.append((limit, self))

    monkeypatch.setattr(pf.Budget, "__init__", record)
    prepare(m)
    numeric = [b for limit, b in budgets if limit == 2_000_000]
    assert len(numeric) == 1 and numeric[0].left <= 0
    assert sum(limit == 100_000 for limit, _ in budgets) == 1


def test_presolve_step_returns_before_search_and_restores_bounds(monkeypatch):
    import discopt._relax.packing_floors as pf
    from _solve_entry import owned

    m = packing(square=True)
    old = [(v.lb, v.ub) for v in m._variables]
    calls = []
    original_prepare = pf.prepare

    def observed(model):
        calls.append(model)
        return original_prepare(model)

    monkeypatch.setattr(pf, "prepare", observed)
    step = pf.before_declared_tightening(lambda model, **kwargs: kwargs)
    for _ in range(2):
        with owned(m):
            assert step(m, deadline=123) == {"deadline": 123}
            assert m._variables[-1].lb > old[-1][0]
            step(m)
        assert [(v.lb, v.ub) for v in m._variables] == old
    assert calls == [m, m]


def test_optional_failures_do_not_mutate_or_abort(monkeypatch, capsys):
    import discopt._relax.packing_floors as pf

    m = packing(square=True)
    old = [(v.lb, v.ub) for v in m._variables]
    def fail(*args, **kwargs):
        raise TypeError("unexpected optional failure")
    monkeypatch.setattr(pf, "certificate", fail)
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    assert prepare(m) is m
    assert [(v.lb, v.ub) for v in m._variables] == old
    assert "applicable=1 acted=0" in capsys.readouterr().out
    monkeypatch.setattr(pf, "recognize", fail)
    assert prepare(m) is m


def test_certificates_run_at_a_stack_depth_independent_of_the_caller(monkeypatch):
    # CPython 3.12 maps and unmaps a frame-stack chunk on every call of a loop
    # whose frames cross a chunk boundary, so the certificate's speed depended
    # on how deep in the solve it ran. Its frames must start at a fixed depth.
    import contextvars
    import sys
    import threading
    import discopt._relax.packing_floors as pf

    probe = contextvars.ContextVar("probe", default=None)
    seen = []
    original = pf.certificate

    def observed(*args, **kwargs):
        frame, depth = sys._getframe(), 0
        while frame is not None:
            frame, depth = frame.f_back, depth + 1
        seen.append((depth, threading.current_thread() is threading.main_thread(), probe.get()))
        return original(*args, **kwargs)

    def at(depth, fn):
        return at(depth - 1, fn) if depth else fn()

    monkeypatch.setattr(pf, "certificate", observed)
    probe.set("caller")
    m = packing(n=3)
    results = [at(depth, lambda: prepare(m, report=True)) for depth in (0, 37, 150)]
    assert results[0] is not None and results.count(results[0]) == 3
    assert len(seen) == 3 and len(set(seen)) == 1
    assert seen[0][1:] == (False, "caller")


def test_certificate_errors_and_refusals_cross_the_worker_thread(monkeypatch):
    import discopt._relax.packing_floors as pf

    import discopt.solvers._float_environment as fe

    m = packing(square=True)
    monkeypatch.setattr(fe, "standard_float_environment", lambda: False)
    assert prepare(m, report=True) is None
    with pytest.raises(pf.Refuse):
        pf._on_fresh_stack(pf._certified_updates, m)


def test_preparation_is_inside_the_whole_solve_clock():
    code = '''
import time
import discopt._relax.packing_floors as pf
from discopt.modeling import Model
m=Model()
x=m.continuous("x",lb=-1,ub=1)
m.subject_to(x*x >= .1)
m.minimize(x)
def slow(model):
    time.sleep(.1)
    return model
pf.prepare=slow
r=m.solve(time_limit=.02, threads=1)
assert r.wall_time >= .1, r.wall_time
assert r.node_count == 0, r.node_count
'''
    import os
    env = os.environ.copy()
    env["DISCOPT_PACKING_FLOORS"] = "1"
    subprocess.run([sys.executable, "-c", code], env=env, check=True,
                   capture_output=True, text=True)


def dispersion(n=3, sign=1, side=1.0):
    d = dm.Model()
    x = [d.continuous(f"x{i}", lb=0, ub=side) for i in range(n)]
    y = [d.continuous(f"y{i}", lb=0, ub=side) for i in range(n)]
    t = d.continuous("t", lb=-math.inf, ub=math.inf)
    for i in range(n):
        for j in range(i):
            d.subject_to(sign * t - ((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2) <= 0)
    return d, x, y, t


def test_report_mode_keeps_bounds_and_maps_floors_to_objective_units():
    m = packing()
    old = [(v.lb, v.ub) for v in m._variables]
    (block,) = recognize(m)
    _, floor, _ = certificate(m, block)
    assert prepare(m, report=True) == floor
    assert [(v.lb, v.ub) for v in m._variables] == old
    # Dispersion: tree units minimize the negated maximized carrier.
    for sign in (1, -1):
        d, _, _, t = dispersion(sign=sign)
        d.maximize(t if sign == 1 else -t)
        (block,) = recognize(d)
        _, lo, hi = certificate(d, block)
        cap = hi if sign == 1 else -lo
        assert prepare(d, report=True) == -cap
        # A cap does not bound an objective of another scale or direction.
        d.maximize(2 * sign * t)
        assert prepare(d, report=True) is None
        d.minimize(t if sign == 1 else -t)
        assert prepare(d, report=True) is None


C = 2.0**54


def test_report_mode_requires_the_stored_objective_to_be_the_bare_carrier(capsys, monkeypatch):
    """An objective that only normalizes to the carrier prices differently in binary64."""
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    d, x, _, t = dispersion(n=4)
    for objective in (t + (((C + t) - C) - t) * (x[3] - 2), 1 * t):
        d.maximize(objective)
        assert len(recognize(d)) == 1
        assert prepare(d, report=True) is None
    m = packing(square=True)
    z = m._variables[-1]
    m.minimize(z + (((C + z) - C) - z) * (m._variables[0] + 1))
    assert len(recognize(m)) == 1
    assert prepare(m, report=True) is None
    out = capsys.readouterr().out
    assert "acted=1" not in out
    assert out.count("[packingfloors] refused: objective is not the bare signed carrier") == 3


def test_report_mode_publishes_nothing_for_a_cancelling_objective():
    import os

    code = """
import discopt.modeling as dm
m = dm.Model()
x = [m.continuous(f"x{i}", lb=0, ub=1.1) for i in range(4)]
y = [m.continuous(f"y{i}", lb=0, ub=1.1) for i in range(4)]
t = m.continuous("t", lb=0, ub=10)
for i in range(4):
    for j in range(i):
        m.subject_to(t - ((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2) <= 0)
p = 2.0**53 * x[3] * y[3]
m.maximize((t + p**1) - p)
r = m.solve(time_limit=1.5, threads=1)
print("bound", repr(r.bound), r.bound_valid)
"""
    env = os.environ.copy()
    env.update(DISCOPT_PACKING_FLOORS="report", DISCOPT_FEATURE_MARKERS="1")
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    ).stdout
    assert "name=packingfloors applicable=1 acted=0" in out
    assert "acted=1" not in out
    assert "[packingfloors] refused: objective is not the bare signed carrier" in out


REPORT_SOLVE = """
import discopt.modeling as dm
from discopt._relax.packing_floors import prepare
m = dm.Model()
x = [m.continuous(f"x{{i}}", lb=0, ub=1) for i in range(4)]
y = [m.continuous(f"y{{i}}", lb=0, ub=1) for i in range(4)]
t = m.continuous("t", lb=0, ub=10)
for i in range(4):
    for j in range(i):
        if {expanded}:
            m.subject_to(2 * x[i] * x[j] - x[i] * x[i] - x[j] * x[j]
                         + 2 * y[i] * y[j] - y[i] * y[i] - y[j] * y[j] + t <= 0)
        else:
            m.subject_to(t - ((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2) <= 0)
m.maximize(t)
cap = -prepare(m, report=True)
old = [(v.lb, v.ub) for v in m._variables]
start = None
if {above}:
    # A start point whose objective prices above the cap blocks publication.
    start = {{v: 0.5 for v in x + y}}
    start[t] = 2.0
# One node exercises publication. Allow time for presolve on a busy worker.
r = m.solve(max_nodes=1, time_limit=30, threads=1, initial_solution=start)
expected = "native-spatial" if {expanded} and start is None else "spatial-bb"
assert r.node_count > 0, r
assert r.algorithm_route.startswith(expected), r.algorithm_route
assert [(v.lb, v.ub) for v in m._variables] == old
print("cap", repr(cap), "bound", repr(r.bound), "valid", r.bound_valid)
"""

PUBLISHED = "[feature] name=packingfloors applicable=1 acted=1 seconds=0.000000000"


@pytest.mark.parametrize("above", [False, True])
@pytest.mark.parametrize("route", ["tree", "result"])
def test_report_mode_publishes_only_through_guarded_routes(route, above):
    """The Python tree takes the floor as a seed, the native kernel at its exit.

    Preparing a floor is not an action: acted=1 marks only a raised bound.
    """
    import os

    env = os.environ.copy()
    env.update(DISCOPT_PACKING_FLOORS="report", DISCOPT_FEATURE_MARKERS="1")
    code = REPORT_SOLVE.format(above=above, expanded=route == "result")
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    ).stdout
    # The explicit prepare() call and the solve's own preparation.
    assert out.count("name=packingfloors applicable=1 acted=0") == 2
    assert "packingfloors publication:" not in out
    line = next(s for s in out.splitlines() if s.startswith("cap "))
    _, cap, _, bound, _, valid = line.split()
    assert 1 <= float(cap) < 1.01
    if above:
        # The native kernel declines a solve with a start point, so the
        # start-point refusal is always observed on the tree route.
        assert "[packingfloors] refused: publication refused, route=tree" in out
        assert "acted=1" not in out
    elif route == "tree":
        assert out.count(PUBLISHED) == 1 and "[packingfloors] refused:" not in out
        # The published cap is the reported bound unless the search beats it.
        assert valid == "True" and 1 <= float(bound) <= float(cap)
    elif "[packingfloors] refused: existing bound is at least the floor" in out:
        # The kernel closed the model below the cap: its own bound wins.
        assert "acted=1" not in out
        assert valid == "True" and 1 <= float(bound) < float(cap)
    else:
        # The kernel stopped above the cap, so the cap is the bound.
        assert out.count(PUBLISHED) == 1 and "[packingfloors] refused:" not in out
        assert valid == "True" and float(bound) == float(cap)


def test_result_publication_floors_the_bound_and_refuses_a_crossing(monkeypatch, capsys):
    import discopt._relax.packing_floors as pf
    from discopt.modeling.core import ObjectiveSense, SolveResult
    from discopt.solvers import _publication

    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = dm.Model()
    t = m.continuous("t", lb=0, ub=10)
    m.maximize(t)
    report = pf._Report(None, -1.0, weakref.ref(m._objective.expression), ObjectiveSense.MAXIMIZE)
    monkeypatch.setattr(pf, "_held", lambda model: report)

    def publish(objective, bound, gap):
        return pf.publish_result(
            SolveResult(status="time_limit", objective=objective, bound=bound, gap=gap), m
        )

    refused = "[packingfloors] refused: publication refused, route=result\n"
    # Outside a solve route and its exit record nothing is published.
    r = publish(0.5, 2.0, 0.75)
    assert (r.bound, r.gap) == (2.0, 0.75)
    assert capsys.readouterr().out == refused
    route = _publication.open_solve_route()
    _publication.open_feature_bounds(m)
    try:
        r = publish(0.5, 2.0, 0.75)
        assert (r.bound, r.bound_valid, r.gap) == (1.0, True, 0.5)
        assert capsys.readouterr().out == PUBLISHED + "\n"
        r = publish(0.5, 0.8, 0.375)
        assert r.bound == 0.8
        assert capsys.readouterr().out == (
            "[packingfloors] refused: existing bound is at least the floor\n"
        )
        # An incumbent above the cap shows an error; the result stays unchanged.
        r = publish(1.5, 2.0, 0.25)
        assert (r.bound, r.gap) == (2.0, 0.25)
        assert capsys.readouterr().out == refused
        # Only the one raised bound was recorded for the exit check.
        items = _publication._feature_bounds().get().items
        assert [item[:2] for item in items if item[2] is m] == [("packing-floors", 1.0)]
    finally:
        _publication.close_feature_bounds(m)
        _publication.close_solve_route(route)

