"""Observable certificates and refusal/ownership contracts for the optional floor."""
import inspect
import itertools
import math
import random
import time
from fractions import Fraction as Q

import numpy as np
import pytest

from discopt._relax import conditioned_assignment as ca
from discopt.modeling import Model


def work():
    return ca.Work(time.perf_counter()+30)


def source(n, rows, linear=None, pair=None):
    return ca.Source([None]*n, rows, 0, linear or [0]*n,
                     pair or [[0]*n for _ in range(n)])


def test_assignment_certifies_signed_fractional_costs():
    for seed in range(15):
        rng = random.Random(seed)
        a = [[Q(rng.randrange(-10, 11), rng.randrange(1, 5)) for _ in range(4)] for _ in range(4)]
        optimum = min(sum(a[i][j] for i, j in enumerate(p)) for p in itertools.permutations(range(4)))
        assert ca.assignment(a, work()) == optimum


def test_signed_grid_floor_with_overweight_cells():
    # Item 0 cannot select bin 0, but its cell must remain in other
    # conditionings' fractional transports. Exhaustive signed families check
    # the complete certificate, not an implementation-specific fill ordering.
    rows = [({0: 1, 1: 1}, 1, 1), ({2: 1, 3: 1}, 1, 1),
            ({4: 1, 5: 1}, 1, 1), ({0: 2, 2: 1, 4: 1}, None, 1),
            ({1: 2, 3: 1, 5: 1}, None, 4)]
    for seed in range(30):
        rng = random.Random(seed)
        factors = [[0 if i == j else rng.randrange(-3, 4) for j in range(3)] for i in range(3)]
        # Symmetry of full pair costs; two labels permit arbitrary cross-block
        # costs and a rank-one-with-row-offset conditional matrix.
        pair = [[0]*6 for _ in range(6)]
        for i in range(3):
            for j in range(i+1, 3):
                for a in range(2):
                    for b in range(2):
                        pair[2*i+a][2*j+b] = pair[2*j+b][2*i+a] = rng.randrange(-5, 6)
        s = source(6, rows, [rng.randrange(-3, 4) for _ in range(6)], pair)
        g = ca.grid(s, work())
        result = ca.grid_certificate(s, g, work())
        objectives = []
        for labels in itertools.product(range(2), repeat=3):
            x = [int(labels[i] == a) for i in range(3) for a in range(2)]
            if any(hi is not None and sum(a*x[v] for v, a in row.items()) > hi for row, lo, hi in rows):
                continue
            objectives.append(sum(a*b for a, b in zip(s.linear, x))
                              + sum(pair[i][j]*x[i]*x[j] for i in range(6) for j in range(i+1, 6)))
        assert result.omitted == 1
        assert math.ceil(result.lower) <= min(objectives)


def test_outside_options_and_fixed_domains_refuse():
    s = source(4, [({0: 1, 1: 1}, 1, 1), ({2: 1, 3: 1}, 1, 1),
                   ({0: 1, 2: 1}, None, 1)])
    assert ca.grid(s, work()) is None
    m = Model()
    x = m.integer("x", lb=0, ub=0)
    y = m.binary("y")
    m.subject_to(x+y == 1)
    m.minimize(x*y)
    kwargs = {"time_limit": 17.0}
    result, args, revised = ca.step(m, inspect.unwrap(Model.solve), (), kwargs)
    assert result is None and args == () and revised is kwargs
    assert kwargs == {"time_limit": 17.0}
    assert m not in ca._sessions


def test_remaining_item_rank_test_ignores_same_item_products():
    s = source(4, [({0: 1, 1: 1}, 1, 1), ({2: 1, 3: 1}, 1, 1),
                   ({0: 1, 2: 1}, None, 1), ({1: 1, 3: 1}, None, 2)])
    s.pair[0][1] = s.pair[1][0] = 10**8
    s.pair[2][3] = s.pair[3][2] = -10**8
    result = ca.grid_certificate(s, ca.grid(s, work()), work())
    assert result.lower == 0


def test_signed_dag_search_against_exhaustive_paths():
    edges = [(0, 1), (0, 1), (0, 2), (1, 2), (1, 4), (2, 4), (3, 4)]
    rows = [({}, int(a == 0)-int(a == 4), int(a == 0)-int(a == 4)) for a in range(5)]
    for h, (a, b) in enumerate(edges):
        rows[a][0][h], rows[b][0][h] = 1, -1
    n = len(edges)
    for seed in range(50):
        rng = random.Random(seed)
        pair = [[0]*n for _ in range(n)]
        for i in range(n):
            for j in range(i+1, n):
                pair[i][j] = pair[j][i] = rng.randrange(-5, 6)
        s = source(n, rows, [rng.randrange(-5, 6) for _ in range(n)], pair)
        d = ca.dag(s, work())
        values = []
        def enumerate_paths(a, path):
            if a == d.sink:
                values.append(ca.path_value(s, d, path))
            for h in d.outgoing[a]:
                enumerate_paths(d.head[h], path+[h])
        enumerate_paths(d.source, [])
        result = ca.path_certificate(s, d, work())
        assert result.completed and result.lower == result.optimum == min(values)
        assert ca.path_value(s, d, result.path) == result.optimum
    s.linear[0] = 2**62
    with pytest.raises(ca.Refuse, match="range"):
        ca.path_certificate(s, d, work())


def test_empty_master_and_source_precision_refuse():
    s = source(4, [({0: 1, 1: 1}, 1, 1), ({2: 1, 3: 1}, 1, 1),
                   ({0: 2, 2: 2}, None, 1), ({1: 2, 3: 2}, None, 1)])
    with pytest.raises(ca.Refuse, match="empty"):
        ca.grid_certificate(s, ca.grid(s, work()), work())
    m = Model()
    x = m.binary("x")
    with pytest.raises(ca.Refuse, match="noninteger"):
        ca.polynomial(0.1*x, {id(x): 0}, work())
    with pytest.raises(ca.Refuse, match="square"):
        ca.polynomial(x*x, {id(x): 0}, work())
    p = ca.polynomial((2*x+3*x)-4*x, {id(x): 0}, work())
    assert p.terms[(0,)] == 1 and p.magnitude == 9


def test_premise_pays_matrix_row_tolerance():
    # Discopt's matrix-form row check accepts 1e-6 + 1e-9*sum|a_j x_j|, which
    # exceeds the tree's absolute 1e-4 once the row activity is above about 1e5.
    # Put the source evaluation error eta where only the larger tolerance
    # leaves no room below the integer gap of one: the row must refuse.
    m = Model()
    x, y = m.binary("x"), m.binary("y")
    m.subject_to(99988*x+y <= 99988)
    m.minimize(x*y)
    delta = ca.INTEGRALITY
    allowance = ca.premise_allowance({0: 99988, 1: 1}, 0, delta)
    assert allowance-delta*99989 > Q(1e-4)
    walk = work()
    p = ca.polynomial(m._constraints[0].body, {id(x): 0, id(y): 1}, walk, linear=True)

    def eta(visits):
        return ca.gamma(p.operations+visits+4)*p.magnitude*(1+delta)

    # Smallest visit count whose eta uses up the margin left by the allowance.
    lo, hi = 0, 1
    while eta(hi)+allowance < 1:
        hi *= 2
    while lo < hi:
        mid = (lo+hi)//2
        lo, hi = (mid+1, hi) if eta(mid)+allowance < 1 else (lo, mid)
    # The tree's absolute tolerance alone would admit the row there.
    assert Q(1, 10000)+eta(lo)+Q(1, 100000)*99989 < 1
    w = work()
    w.visits = lo-walk.visits
    with pytest.raises(ca.Refuse, match="premise rounding guard"):
        ca.capture_rows(m, w)
    w = work()
    w.visits = lo-walk.visits-10**4
    assert len(ca.capture_rows(m, w).rows) == 1


def test_premise_pays_verifier_row_tolerance():
    # The verifier checks the snapped point against 1e-6*max(1, |rhs|, ...), so a
    # stored right-hand side of 1e6 lets it accept an integer violation of one.
    delta = ca.INTEGRALITY
    assert ca.premise_allowance({0: 1, 1: 1}, 10**6, delta) >= 1
    assert ca.premise_allowance({0: 1, 1: 1}, 0, delta) < Q(1, 1000)


def test_premise_tolerances_match_discopt():
    from discopt import solver
    from discopt._relax import primal_heuristics
    from discopt.validation import feasibility

    assert ca._TREE_ROW_TOL == Q(solver._SOURCE_ROW_TOL)
    assert ca.INTEGRALITY == Q(solver._TREE_INTEGRALITY_TOL) == Q(feasibility.INT_TOL)
    assert ca._VERIFIER_ROW_TOL == Q(feasibility.ABS_TOL)
    for check in (solver._matrix_solution_feasible, primal_heuristics._check_constraint_feasibility):
        parameters = inspect.signature(check).parameters
        assert Q(parameters["tol"].default) == ca._MATRIX_ROW_TOL
        assert Q(parameters["rtol"].default) == ca._MATRIX_ROW_RTOL


def test_near_binary_allowance_and_directed_rounding():
    s = source(2, [], [7, -4], [[0, 13], [13, 0]])
    s.objective = ca.Polynomial({(0,): 7, (1,): -4, (0, 1): 13}, 24, 10)
    lower = ca.weakened(s, ca.Certificate(Q(16)))
    delta = 1e-5
    near = 7*(1-delta)-4*(1+delta)+13*(1-delta)*(1+delta)
    assert lower <= near
    large = Q(2**60+1)
    assert Q(ca.down(large)) <= large


def test_objective_allowance_uses_binary64_integrality(monkeypatch):
    # The routes accept an integrality distance up to the double 1e-5, which is
    # 8.2e-22 above 1/100000; the objective allowance must use the double.
    # Compare the exact value before rounding to binary64, which would hide it.
    assert ca.INTEGRALITY == Q(1e-5) > Q(1, 100000)
    monkeypatch.setattr(ca, "down", lambda x: x)
    s = source(2, [], [7, -4], [[0, 13], [13, 0]])
    s.objective = ca.Polynomial({(0,): 7, (1,): -4, (0, 1): 13}, 24, 10)

    def exact(delta):
        error = ca.gamma(10+8)*24*(1+delta)**2
        return Q(16)-delta*11-(2*delta+delta*delta)*13-error

    lower = ca.weakened(s, ca.Certificate(Q(16)))
    assert lower == exact(Q(1e-5)) != exact(Q(1, 100000))


def test_bound_survives_none_native_and_contradiction_is_not_a_gain():
    from discopt.modeling.core import SolveResult
    m = Model()
    x = m.binary("x")
    m.minimize(x)
    c = ca.Certificate(Q(3))
    ca._sessions[m] = (2.0, 0.01, c)
    r = SolveResult(status="time_limit", objective=None, bound=None, gap=1, bound_valid=False,
                    gap_certified=False, wall_time=1.0, _model=m)
    ca.finish(m, r)
    assert r.bound == 2.0 and r.bound_valid and r.wall_time == 1.01
    assert m not in ca._sessions
    ca._sessions[m] = (2.0, 0.01, c)
    r = SolveResult(status="feasible", objective=0, bound=None, gap=1, bound_valid=False,
                    gap_certified=False, x={"x": np.asarray(0.0)}, _model=m)
    ca.finish(m, r)
    assert r.bound is None
    assert r.solver_stats["onehotfloor"]["below_bound_incumbents"] == 1


@pytest.mark.parametrize("bound", [1.0, 1073741827.0, 1000000000003.0])
def test_one_ulp_lower_incumbent_withdraws_scalar(bound):
    from discopt.modeling.core import SolveResult
    m = Model()
    x = m.binary("x")
    m.minimize(x)
    upper = math.nextafter(bound, -math.inf)
    ca._sessions[m] = (bound, 0, ca.Certificate(Q(3)))
    r = SolveResult(status="feasible", objective=upper, bound=None, gap=1, bound_valid=False,
                    gap_certified=False, x={"x": np.asarray(1.0)}, _model=m)
    ca.finish(m, r)
    assert r.bound is None and not r.bound_valid
    assert r.solver_stats["onehotfloor"]["below_bound_incumbents"] == 1
    assert m not in ca._sessions


@pytest.mark.parametrize("entry", ["model", "direct"])
def test_native_complete_search_and_owner_cleanup(monkeypatch, entry):
    from discopt.modeling import core
    monkeypatch.setattr(core, "_ONEHOT_TRANSPORT_ENABLED", True)
    m = Model()
    a, b, c, d = [m.binary(name) for name in ("a", "b", "c", "d")]
    for row in (a+b == 1, -a+c == 0, -b+d == 0, -c-d == -1):
        m.subject_to(row)
    m.minimize(2*a+5*b+3*c+d+2*a*c-3*b*d)
    if entry == "direct":
        from discopt.solver import solve_model
        result = solve_model(m, time_limit=5, threads=1)
    else:
        result = m.solve(time_limit=5, threads=1)
    assert result.status == "optimal" and result.objective == result.bound == 3
    assert result.algorithm_route == "onehot-transport-floor"
    assert m not in ca._sessions


def test_shift_to_binary_box_does_not_admit_twin_certificate():
    from discopt.modeling._recentre import recentre
    from discopt.solvers._publication import recentred_inner

    m = Model()
    shifted_a = m.integer("a", lb=1000, ub=1001)
    a = shifted_a - 1000
    b, c, d = [m.binary(name) for name in ("b", "c", "d")]
    for row in (a+b == 1, -a+c == 0, -b+d == 0, -c-d == -1):
        m.subject_to(row)
    m.minimize(2*a+5*b+3*c+d+2*a*c-3*b*d)
    rc = recentre(m, ratio=100)
    assert rc is not None
    twin = rc.model
    solve = inspect.unwrap(Model.solve)
    options = {"time_limit": 5}
    result, _, _ = ca.step(twin, solve, (), options)
    assert result is not None and result.algorithm_route == "onehot-transport-floor"
    with recentred_inner():
        result, args, kwargs = ca.step(twin, solve, (), options)
    assert result is None and args == () and kwargs is options
    assert twin not in ca._sessions


def test_retained_span_can_exceed_conditioned_floor():
    n, labels = 16, 4
    rows = [({4*k+a: 1 for a in range(labels)}, 1, 1) for k in range(4)]
    rows += [({4*k+a: 1 for k in range(4)}, None, 3) for a in range(labels)]
    s = source(n, rows)
    for k in range(3):
        for a in range(labels):
            for b in range(labels):
                i, j = 4*k+a, 4*(k+1)+b
                s.pair[i][j] = s.pair[j][i] = abs(a-b)
    g = ca.grid(s, work())
    assert ca.grid_certificate(s, g, work()).lower == 0
    assert ca.span_floor(s, g, work()) == 1


@pytest.mark.parametrize("kwargs", [{"unknown_option": 1}, {"gap_tolerance": -1},
    {"gap_tolerance": float("nan")}, {"max_nodes": 0}, {"solver": "pounce"}])
def test_refusal_preserves_unvalidated_arguments(kwargs):
    m = Model()
    x, y = m.binary("x"), m.binary("y")
    m.subject_to(x+y == 1)
    m.minimize(x*y)
    kwargs = dict(kwargs, time_limit=60)
    original = dict(kwargs)
    result, args, returned = ca.step(m, inspect.unwrap(Model.solve), (), kwargs)
    assert result is None and returned is kwargs and args == ()
    assert kwargs.keys() == original.keys()
    assert all(kwargs[k] is original[k] for k in kwargs)
    assert m not in ca._sessions


@pytest.mark.parametrize("error", [AttributeError, IndexError, ImportError])
def test_unexpected_preparation_error_refuses_without_mutation(monkeypatch, error):
    m = Model()
    a, b = m.binary("a"), m.binary("b")
    m.subject_to(a+b == 1)
    m.minimize(a*b)
    def fail(*args):
        raise error("preparation failed")
    monkeypatch.setattr(ca, "capture_rows", fail)
    args, kwargs = (), {"time_limit": 19.0}
    result, forwarded, revised = ca.step(m, inspect.unwrap(Model.solve), args, kwargs)
    assert result is None and forwarded is args and revised is kwargs
    assert kwargs == {"time_limit": 19.0} and m not in ca._sessions
