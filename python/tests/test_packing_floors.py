"""Observable recognition, geometric bounds, refusal and tolerance contracts."""

import itertools
import math
import pathlib
import subprocess
import sys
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
    clone = prepare(m)
    assert clone is not m
    assert clone._variables[i].lb == floor
    assert old == [(v.lb, v.ub) for v in m._variables]
    assert len(clone._constraints) == len(m._constraints)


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

    tau = 2e-7
    side = 2 - 2 * tau
    near = 0.5 - tau / 2
    far = side - 0.5 + tau / 2
    values = {
        "x0": near,
        "x1": near,
        "x2": far,
        "x3": far,
        "y0": near,
        "y1": far,
        "y2": near,
        "y3": far,
        "W": side,
        "area": side * side - tau / 2,
        "objective": side * side - math.pi - tau,
    }
    point = np.array([values[v.name] for v in m._variables])
    assert verify_point(m, point).ok
    assert values["objective"] < 4 - math.pi
    assert values["objective"] > floor


def test_off_function_has_no_wrapper_in_fresh_interpreter():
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
    env["DISCOPT_PACKING_FLOORS"] = "0"
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "baseline frames"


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
                m.subject_to(sign * t - dm.sqrt((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2) <= 0)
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


def test_refusal_forwards_the_original_call_and_missing_bound():
    from discopt._relax.packing_floors import enabled_solve

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    calls = []
    missing = object()

    def original(model, *args, **kwargs):
        calls.append((model, args, kwargs))
        return missing

    assert enabled_solve(original)(m, time_limit=60) is missing
    assert calls == [(m, (), {"time_limit": 60})]


def test_independent_array_variables_do_not_enter_the_certificate():
    import numpy as np

    m = packing(square=True)
    other = m.continuous("other", shape=(2,), lb=0, ub=1)
    m.subject_to(other <= np.ones(2))
    (block,) = recognize(m)
    _, floor, _ = certificate(m, block)
    assert 0.7 < floor < 4 - math.pi
