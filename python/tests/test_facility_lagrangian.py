"""Independent small-instance checks of the facility certificate contract."""

import itertools
import math
import random
import time
from fractions import Fraction as Q

import pytest
from discopt._relax.facility_lagrangian import (
    Block,
    Input,
    Option,
    PaidProfile,
    Refuse,
    Structure,
    Work,
    capture,
    down,
    master,
    retain_bound,
    root_box,
    row,
)


def core(weights=((1, 2), (2, 1)), *, fixed=None, cap=math.inf):
    J, K = len(weights), len(weights[0])
    y = list(range(J))
    z = [[J + j * K + k for k in range(K)] for j in range(J)]
    s = [J + J * K + j for j in range(J)]
    n = J + J * K + J
    lower = [Q(0)] * n
    upper = [Q(1)] * (J + J * K) + [cap] * J
    if fixed is not None:
        j, k, value = fixed
        lower[z[j][k]] = upper[z[j][k]] = Q(value)
    rows = [row({z[j][k]: 1 for j in range(J)}, "==", 1) for k in range(K)]
    for j in range(J):
        rows.extend(row({z[j][k]: 1, y[j]: -1}, "<=", 0) for k in range(K))
        rows.append(row({s[j]: 1, **{z[j][k]: -w for k, w in enumerate(weights[j])}}, "==", 0))
    data = Input(
        lower,
        upper,
        set(y + sum(z, [])),
        rows,
        {j: Q(1) for j in y},
        {ss: (Q(1), Q(0)) for ss in s},
    )
    return Structure(data, Work(time.perf_counter() + 30))


def test_pricing_matches_exhaustive_with_forced_items_and_extreme_ratios():
    rng = random.Random(731)
    for _ in range(100):
        n = 5
        weights = {k: Q(rng.randrange(5)) for k in range(n)}
        alpha = {k: Q(rng.randrange(-8, 7)) for k in range(n)}
        alpha[0] = Q(-1, 2**1074)
        weights[0] = Q(1, 2**1074)
        o = Option(None, Q(0), Q(1), Q(-2), {k: (v, v) for k, v in alpha.items()}, weights)
        s = object.__new__(Structure)
        s.data = Input(
            [Q(1)] + [Q(0)] * (n - 1), [Q(1)] * n, set(range(n)), [], {}, {n: (Q(3), Q(0))}
        )
        s.work = Work()
        b = Block(-1, {k: k for k in range(n)}, n, None, None, [o], [], [], [], None)
        best, _ = s.price(b, o, [Q(0)] * n)
        exhaustive = min(
            o.fixed
            + sum((alpha[k] for k in S), Q(0))
            + 3 * root_box(sum((weights[k] for k in S), Q(0)))[0]
            for mask in range(1 << n)
            if mask & 1
            for S in [[k for k in range(n) if mask >> k & 1]]
        )
        assert best == exhaustive


def test_core_master_bound_vs_enumerated_assignments():
    s = core()
    bound, prices, patterns, stats = master(s, s.work)
    exhaustive = min(
        sum(
            1
            + math.sqrt(
                sum(s.blocks[j].options[0].weights[k] for k in range(s.K) if assignment[k] == j)
            )
            for j in range(2)
            if j in assignment
        )
        for assignment in itertools.product(range(2), repeat=s.K)
    )
    assert down(bound) <= exhaustive
    assert exhaustive - float(bound) < 1e-12
    assert patterns is not None
    assert float(s.witness(patterns)[1][1] - bound) < 1e-12
    assert stats["stop"] == "converged"
    assert s.certify(prices) == bound


def test_input_fixing_and_host_cutoff_fixing_are_distinct():
    original = core()
    prices = [4.0, -2.0]
    before = original.certify(prices)
    # A host fixing made after capture cannot alter this independent snapshot.
    host_upper = [float(v) for v in original.data.upper]
    host_upper[2] = 0.0
    assert original.certify(prices) == before
    declared = core(fixed=(0, 0, 0))
    assert all(0 not in o.alpha for o in declared.blocks[0].options)


def test_empty_open_pattern_negative_fixed_cost():
    s = core()
    b = s.blocks[0]
    o = b.options[0]
    o.fixed = Q(-7)
    o.alpha = {k: (Q(100), Q(100)) for k in o.alpha}
    value, selected = s.price(b, o, [Q(0)] * s.K)
    assert selected == () and value == -7


def test_one_ulp_capacity_failure_discards_witness_but_preserves_bound():
    s = core(weights=((1, 1), (1, 1)), cap=Q(math.nextafter(2.0, 0.0)))
    bound = s.certify([2.0, 2.0])
    with pytest.raises(Refuse):
        s.witness([(0, (0, 1)), (-1, ())])
    assert s.certify([2.0, 2.0]) == bound


def test_duplicate_and_unrecognized_rows_refuse():
    s = core()
    d = s.data
    d.rows.append(d.rows[0])
    with pytest.raises(Refuse):
        Structure(d, Work())
    d.rows.pop()
    d.rows.append(row({0: 1}, "<=", 0))
    with pytest.raises(Refuse):
        Structure(d, Work())


def test_square_root_enclosure_and_cancellation():
    for x in (Q(0), Q(4), Q(2), Q(1, 2**1074), Q(2**2000)):
        low, high = root_box(x)
        assert low * low <= x <= high * high
    assert down(Q(2**60) - 1 - Q(2**60)) == -1


def test_refusal_on_arithmetic_or_deadline():
    with pytest.raises(Refuse):
        Work().exact(Q(1, 2**5000))
    with pytest.raises(Refuse):
        Work(time.perf_counter() - 1).charge()


@pytest.mark.parametrize("previous,valid", [(None, False), (999.0, False), (1.0, True)])
def test_no_incumbent_invalid_bound_retention(previous, valid):
    from discopt.modeling.core import SolveResult

    result = SolveResult(status="time_limit", bound=previous, bound_valid=valid)
    assert retain_bound(result, 2.0)
    assert result.bound == result.root_bound == 2.0
    assert result.bound_valid and result.bound_source == "root_relaxation"
    assert result.objective is None and not result.gap_certified


def test_conflicting_native_incumbent_is_preserved():
    from discopt.modeling.core import SolveResult

    result = SolveResult(status="feasible", objective=1.0, bound=0.0, bound_valid=True)
    assert not retain_bound(result, 2.0)
    assert result.objective == 1.0 and result.bound == 0.0


def service(
    *,
    ell_lower=0,
    ell_upper=10,
    net_lower=0,
    net_upper=10,
    attribute_lower=0,
    attribute_upper=20,
    lead=6,
):
    # One facility, supplier and item. Every product has its full triplet.
    lo = list(map(Q, [0, 0, 0, ell_lower, net_lower, attribute_lower, 0, 0, 0, 0, 0, 0]))
    hi = list(map(Q, [1, 1, 1, ell_upper, net_upper, attribute_upper, 1000, 10, 10, 10, 10, 1]))
    rows = [
        row({2: 1}, "==", 1),
        row({2: 1, 0: -1}, "<=", 0),
        row({1: 1, 0: -1}, "==", 0),
        row({5: -1, 7: 1, 2: 1}, "<=", 0),
        row({6: 1, 9: -1}, "==", 0),
        row({3: -1, 4: -1, 1: lead}, "<=", 0),
        row({11: 1, 1: -1}, "<=", 0),
        row({11: 1, 2: -1}, "<=", 0),
        row({1: 1, 2: 1, 11: -1}, "<=", 1),
    ]
    for parent, w, complement in [(3, 7, 8), (4, 9, 10)]:
        rows += [
            row({w: 1, complement: 1, parent: -1}, "==", 0),
            row({w: 1, 2: -10}, "<=", 0),
            row({complement: 1, 2: 10}, "<=", 10),
        ]
    return Structure(
        Input(lo, hi, {0, 1, 2}, rows, {0: Q(1)}, {5: (Q(1), Q(0)), 6: (Q(1), Q(0))}), Work()
    )


@pytest.mark.parametrize(
    "args,expected",
    [
        ({}, [(0, 6), (6, 0)]),
        ({"ell_lower": 8}, [(8, 0)]),
        ({"net_lower": 2}, [(0, 6), (4, 2)]),
        ({"net_upper": 3}, [(3, 3), (6, 0)]),
        ({"ell_upper": 2}, [(0, 6), (2, 4)]),
    ],
)
def test_endpoint_clamps_and_net_lower_bound(args, expected):
    s = service(**args)
    b = s.blocks[0]
    assert [(o.ell, o.nu) for o in b.options] == expected
    endpoint = min(
        float(o.fixed + o.alpha[0][0]) + math.sqrt(float(o.weights[0])) for o in b.options
    )
    for i in range(1001):
        ell = (
            float(s.data.lower[b.ell])
            + (float(s.data.upper[b.ell]) - float(s.data.lower[b.ell])) * i / 1000
        )
        net = max(float(s.data.lower[b.net]), 6 - ell)
        if net > float(s.data.upper[b.net]):
            continue
        assert endpoint <= 1 + math.sqrt(ell + 1) + math.sqrt(net) + 1e-12


def test_endpoint_cap_equality_and_one_ulp_failure():
    service(attribute_upper=7)
    with pytest.raises(Refuse):
        service(attribute_upper=math.nextafter(7.0, 0.0))
    with pytest.raises(Refuse):
        service(attribute_lower=2)


def test_declared_expression_capture_refuses_repeated_columns_and_nonconcave_cost():
    import discopt.modeling as dm
    from discopt._relax.facility_lagrangian import capture

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    m.minimize(dm.sqrt(x))
    m.subject_to(x + x <= 5)
    with pytest.raises(Refuse):
        capture(m, Work())
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    m.minimize(x**2)
    with pytest.raises(Refuse):
        capture(m, Work())


def test_bound_only_exit_with_none_solver_stats(monkeypatch):
    import discopt._relax.facility_lagrangian as facility
    import discopt.modeling as dm
    from discopt.modeling.core import SolveResult

    m = dm.Model()
    y = [m.binary(f"y{j}") for j in range(2)]
    z = [m.binary(f"z{j}") for j in range(2)]
    s = [m.continuous(f"s{j}", lb=0, ub=10) for j in range(2)]
    m.subject_to(z[0] + z[1] == 1)
    for j in range(2):
        m.subject_to(z[j] <= y[j])
        m.subject_to(s[j] == z[j])
    m.minimize(sum(y) + dm.sqrt(s[0]) + dm.sqrt(s[1]))
    monkeypatch.setattr(
        facility, "master", lambda st, work: (st.certify([2.0]), [2.0], None, {"stop": "test"})
    )

    def host(self, time_limit=60, gap_tolerance=1e-4, **kwargs):
        return SolveResult(status="time_limit", solver_stats=None)

    from discopt.modeling.core import _counts_solve_depth

    result = facility.enabled_solve(_counts_solve_depth(host)).__get__(m, type(m))()
    assert result.objective is None and result.bound_valid
    stats = result.solver_stats
    assert stats["facility-lagrangian/exact_lower"] == 2.0
    # Only the bound that pays the acceptance allowances is published.
    assert result.bound == stats["facility-lagrangian/lower"]
    assert 2.0 - 1e-3 < result.bound < 2.0


def scaled_core_model():
    """Two facilities and items, aggregate weights (1, 2) and (2, 1), cost 1e8*sqrt."""
    import discopt.modeling as dm

    m = dm.Model()
    y = [m.binary(f"y{j}") for j in range(2)]
    z = [[m.binary(f"z{j}_{k}") for k in range(2)] for j in range(2)]
    s = [m.continuous(f"s{j}", lb=0, ub=10) for j in range(2)]
    weights = ((1, 2), (2, 1))
    for k in range(2):
        m.subject_to(z[0][k] + z[1][k] == 1)
    for j in range(2):
        for k in range(2):
            m.subject_to(z[j][k] <= y[j])
        m.subject_to(s[j] == weights[j][0] * z[j][0] + weights[j][1] * z[j][1])
    m.minimize(1e8 * dm.sqrt(s[0]) + 1e8 * dm.sqrt(s[1]))
    return m


def test_paid_bound_covers_points_the_host_accepts_below_the_exact_floor():
    import numpy as np
    from discopt.validation.feasibility import verify_point

    m = scaled_core_model()
    structure = Structure(capture(m, Work()), Work())
    best, prices, _, _ = master(structure, Work(time.perf_counter() + 30))
    assert abs(float(best) - 1e8 * math.sqrt(3)) < 1e-6
    # The verifier accepts the active aggregate 3 - 1e-6 (row allowance 3e-6).
    point = np.array([1, 0, 1, 1, 0, 0, 3 - 1e-6, 0], dtype=float)
    verdict = verify_point(m, point, with_objective=True)
    assert verdict.ok and verdict.objective < float(best) - 28
    paid = PaidProfile(structure).certify(prices)
    assert paid < Q(verdict.objective)
    # Integrality (z = 1 - 1e-5) plus the tree's absolute 1e-4 row check.
    assert paid <= Q(1e8 * math.sqrt(3 - 2e-5 - 1e-4))
    assert float(best) - float(paid) < 2e4


def test_public_solve_publishes_no_bound_above_an_accepted_point():
    import os
    import subprocess
    import sys

    code = f"""import runpy, math
ns=runpy.run_path({__file__!r})
r=ns['scaled_core_model']().solve(time_limit=20, threads=1)
accepted=1e8*math.sqrt(3-1e-6)
# At this scale no witness is within 1e-9 of the certificate, so the feature
# publishes no exact optimum, and its retained bound is the paid one.
assert r.algorithm_route != 'facility-lagrangian certificate', r
assert r.solver_stats['facility-lagrangian/paid_lower'] <= accepted, r
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DISCOPT_FACILITY_LAGRANGIAN": "1"},
        check=True,
        timeout=120,
    )


def test_paid_profile_refuses_fractional_binary_bounds():
    data = core(cap=Q(10)).data
    PaidProfile(Structure(data, Work()))
    # The host accepts z = 1 within the bound allowance of 0.99999 and rounds
    # the search bound up to 1, while pricing forbids it.
    data.upper[2] = Q(0.99999)
    with pytest.raises(Refuse):
        PaidProfile(Structure(data, Work()))
    data.upper[2] = Q(1)
    data.lower[2] = Q(1e-5)
    with pytest.raises(Refuse):
        PaidProfile(Structure(data, Work()))


def test_paid_profile_refuses_unbounded_variables():
    with pytest.raises(Refuse):
        PaidProfile(core())


def test_paid_service_time_pricing_covers_shifted_aggregate_and_items():
    s = service()
    exact = s.certify([100.0])
    assert abs(float(exact) - (1 + math.sqrt(7))) < 1e-12
    paid = PaidProfile(s).certify([100.0])
    assert exact - Q(1, 10**3) < paid < exact
    # Accepted points along the service interval, each attribute and aggregate
    # lowered by the tree's absolute row check and the product slack.
    for i in range(601):
        ell = i / 100
        value = 1 + math.sqrt(max(0.0, ell + 1 - 3e-4)) + math.sqrt(max(0.0, 6 - ell - 3e-4))
        assert paid <= Q(value)


def test_incumbent_below_the_paid_bound_is_refused_and_reported(monkeypatch, capsys):
    import discopt._relax.facility_lagrangian as facility
    import discopt.modeling as dm
    from discopt.modeling.core import SolveResult, _counts_solve_depth

    m = dm.Model()
    y = [m.binary(f"y{j}") for j in range(2)]
    z = [m.binary(f"z{j}") for j in range(2)]
    s = [m.continuous(f"s{j}", lb=0, ub=10) for j in range(2)]
    m.subject_to(z[0] + z[1] == 1)
    for j in range(2):
        m.subject_to(z[j] <= y[j])
        m.subject_to(s[j] == z[j])
    m.minimize(sum(y) + dm.sqrt(s[0]) + dm.sqrt(s[1]))
    monkeypatch.setattr(
        facility, "master", lambda st, work: (st.certify([2.0]), [2.0], None, {"stop": "test"})
    )
    x = {v.name: 0.0 for v in m._variables}

    def host(self, time_limit=60, gap_tolerance=1e-4, **kwargs):
        return SolveResult(status="feasible", objective=1.0, bound=0.0, bound_valid=True, x=x)

    result = facility.enabled_solve(_counts_solve_depth(host)).__get__(m, type(m))()
    assert result.objective == 1.0 and result.bound == 0.0
    assert "[facility-lagrangian] refused=" in capsys.readouterr().err


def test_sparse_phase_one_columns_never_become_witnesses():
    # All-item/empty seeds cover the shared item twice, so Phase I is necessary.
    data = Input(
        [Q(0)] * 8,
        [Q(1)] * 6 + [Q(10)] * 2,
        set(range(6)),
        [
            row({2: 1}, "==", 1),
            row({3: 1, 4: 1}, "==", 1),
            row({5: 1}, "==", 1),
            row({2: 1, 0: -1}, "<=", 0),
            row({3: 1, 0: -1}, "<=", 0),
            row({4: 1, 1: -1}, "<=", 0),
            row({5: 1, 1: -1}, "<=", 0),
            row({6: 1, 2: -1, 3: -1}, "==", 0),
            row({7: 1, 4: -1, 5: -1}, "==", 0),
        ],
        {0: Q(1), 1: Q(1)},
        {6: (Q(1), Q(0)), 7: (Q(1), Q(0))},
    )
    st = Structure(data, Work())
    bound, prices, patterns, stats = master(st, st.work)
    assert stats["phase_one"] and stats["stop"] == "converged"
    assert float(bound) == pytest.approx(3 + math.sqrt(2), abs=1e-12)
    assert patterns is not None
    assert float(st.witness(patterns)[1][1] - bound) < 1e-12


def test_enabled_inapplicable_models_keep_the_original_depth_wrapper_footprint():
    import discopt.modeling as dm
    from discopt._relax.facility_lagrangian import enabled_solve
    from discopt.modeling.core import _SOLVE_DEPTH, _counts_solve_depth

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x * x)

    def host(self, time_limit=60, gap_tolerance=1e-4, **kwargs):
        assert _SOLVE_DEPTH.get() == 1
        assert time_limit == 60
        return 37

    original = _counts_solve_depth(host)
    enabled = enabled_solve(original)

    def footprint(f):
        c = f.__code__
        return (c.co_nlocals, c.co_stacksize, len(c.co_freevars), len(c.co_cellvars))

    assert footprint(enabled) == footprint(original)
    assert enabled(m) == 37 and _SOLVE_DEPTH.get() == 0
    y = m.binary("y")
    m.minimize(y + dm.sqrt(x))  # passes the pointer screen, fails full recognition
    assert enabled(m) == 37 and _SOLVE_DEPTH.get() == 0
    m.minimize(dm.exp(x) + y)
    assert enabled(m) == 37 and _SOLVE_DEPTH.get() == 0


def test_recognition_charges_the_shared_work_budget():
    st = core()
    work = Work()
    work.visits = 20_000_000
    with pytest.raises(Refuse, match="work-visits"):
        Structure(st.data, work)


def test_capture_refuses_a_host_infinite_equality_side():
    import discopt.modeling as dm
    from discopt._relax.facility_lagrangian import capture
    from discopt.constants import SENTINEL_THRESHOLD

    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10 * SENTINEL_THRESHOLD)
    z = m.binary("z")
    m.minimize(dm.sqrt(x) + z)
    m.subject_to(x == SENTINEL_THRESHOLD)
    with pytest.raises(Refuse):
        capture(m, Work())


def test_private_master_borrows_an_existing_scheduler_without_resetting_it():
    import subprocess
    import sys

    code = f"""import highspy,runpy,math
h=highspy.Highs();h.setOptionValue('output_flag',False);h.setOptionValue('threads',2)
h.addVar(0,1);h.run()
ns=runpy.run_path({__file__!r})
s=ns['core']();bound,prices,patterns,stats=ns['master'](s,s.work)
assert abs(float(bound)-(1+math.sqrt(3)))<1e-12,stats
assert patterns is not None
assert h.run()==highspy.HighsStatus.kOk
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


def flow_data():
    lower, upper, binary, rows, costs, roots = [], [], set(), [], {}, {}

    def var(hi=100, discrete=False):
        v = len(lower)
        lower.append(Q(0))
        upper.append(Q(hi))
        if discrete:
            binary.add(v)
        return v

    y = var(1, True)
    xs = [var(1, True), var(1, True)]
    zs = [var(1, True), var(1, True)]
    ell = var(10)
    items = [var(), var()]
    aggregate = var()
    costs[y] = Q(1)
    roots[aggregate] = (Q(1), Q(0))
    rows.append(row({xs[0]: 1, xs[1]: 1, y: -1}, "==", 0))
    ag = {aggregate: 1}
    for k, z in enumerate(zs):
        rows += [row({z: 1}, "==", 1), row({z: 1, y: -1}, "<=", 0)]
        w, wp = var(), var()
        rows += [
            row({w: 1, wp: 1, ell: -1}, "==", 0),
            row({w: 1, z: -10}, "<=", 0),
            row({wp: 1, z: 10}, "<=", 10),
            row({items[k]: -1, w: 1, z: k + 1}, "<=", 0),
        ]
        roots[items[k]] = (Q(1), Q(0))
        ag[w] = k + 1
    slacks = []
    for system in range(2):
        balance = {zs[0]: -(system + 1), zs[1]: -(system + 2)}
        M = 2 * system + 3
        for i, x in enumerate(xs):
            f = var()
            balance[f] = 1
            rows.append(row({f: 1, x: -M}, "<=", 0))
            if system == 0:
                ag[f] = -(6 + 2 * i)
            else:
                costs[f] = Q(1)
        slack = var()
        slacks.append(slack)
        balance[slack] = 1
        rows += [row(balance, "==", 0), row({slack: 1, y: M}, "<=", M)]
    rows.append(row(ag, "==", 0))
    return Input(lower, upper, binary, rows, costs, roots), slacks


def test_flow_recognition_endpoint_pricing_and_exact_witness():
    data, _ = flow_data()
    s = Structure(data, Work())
    assert len(s.blocks[0].options) == 4
    for o in s.blocks[0].options:
        value, _ = s.price(s.blocks[0], o, [Q(2), Q(3)])
        brute = min(
            o.fixed
            + sum((o.alpha[k][0] - [2, 3][k] for k in S), Q(0))
            + root_box(sum((o.weights[k] for k in S), Q(0)))[0]
            for S in [(), (0,), (1,), (0, 1)]
        )
        assert value == brute
    bound, prices, patterns, _ = master(s, s.work)
    point, interval, submitted = s.witness(patterns)
    assert interval[1] - bound < Q(1, 10**9)
    for r in data.rows:
        value = sum(c * point[v] for v, c in r.terms)
        assert value == r.rhs if r.sense == "==" else value <= r.rhs
    assert s.certify(prices) == bound


@pytest.mark.parametrize("kind", ["costed-slack", "missing-cap", "sigma"])
def test_flow_refuses_incomplete_or_inconsistent_rows(kind):
    data, slacks = flow_data()
    if kind == "costed-slack":
        data.linear[slacks[0]] = Q(1)
    elif kind == "missing-cap":
        data.rows = [r for r in data.rows if not (r.sense == "<=" and slacks[0] in r.a)]
    else:
        r = data.rows[-1]
        a = r.a
        w = next(v for v, c in r.terms if c == 2)
        a[w] = 3
        data.rows[-1] = row(a, r.sense, r.rhs)
    with pytest.raises(Refuse):
        Structure(data, Work())


def public_exact_model():
    import discopt.modeling as dm

    m = dm.Model()
    y = [m.binary(f"y{j}") for j in range(2)]
    z = [[m.binary(f"z{j}_{k}") for k in range(2)] for j in range(2)]
    s = [m.continuous(f"s{j}", lb=0, ub=10) for j in range(2)]
    for k in range(2):
        m.subject_to(z[0][k] + z[1][k] == 1)
    for j in range(2):
        for k in range(2):
            m.subject_to(z[j][k] <= y[j])
        m.subject_to(s[j] == z[j][0] + z[j][1])
    m.minimize(y[0] + y[1] + dm.sqrt(s[0]) + dm.sqrt(s[1]))
    return m


def public_gap_model():
    import discopt.modeling as dm

    m = dm.Model()
    y = [m.binary(f"y{j}") for j in range(2)]
    z = [[m.binary(f"z{j}_{k}") for k in range(2)] for j in range(2)]
    s = [m.continuous(f"s{j}", lb=0, ub=10) for j in range(2)]
    for k in range(2):
        m.subject_to(z[0][k] + z[1][k] == 1)
    for j in range(2):
        for k in range(2):
            m.subject_to(z[j][k] <= y[j])
        m.subject_to(s[j] == z[j][0] + z[j][1])
    m.minimize(5e-8 * z[0][1] + 5e-8 * z[1][0] + 1e-9 * dm.sqrt(s[0]) + 1e-9 * dm.sqrt(s[1]))
    return m


def test_public_named_gap_tolerance_and_off_callable():
    import os
    import subprocess
    import sys

    code = f"""import runpy, math
ns=runpy.run_path({__file__!r})
make=ns['public_gap_model']
# The master's witness 5.14e-8 lies within the 1e-6 gap tolerance of the
# certificate but not within 1e-9: it is not an exact optimum (the optimum is 2e-9).
for tol in [0,None,1e-6]:
    r=make().solve(time_limit=10, max_nodes=0, threads=1, gap_tolerance=0, abs_gap_tolerance=tol)
    assert 'facility-lagrangian/certified_gap' not in (r.solver_stats or {{}}), r
    assert r.objective is None or r.objective < 5e-8, r
r=ns['public_exact_model']().solve(time_limit=10, max_nodes=0, threads=1)
assert r.status=='optimal' and r.algorithm_route=='facility-lagrangian certificate', r
assert 0 <= r.solver_stats['facility-lagrangian/certified_gap'] <= 1e-9, r
assert r.bound <= r.objective
for tol in [-1,math.inf,math.nan]:
    try: make().solve(time_limit=10, threads=1, abs_gap_tolerance=tol)
    except ValueError: pass
    else: raise AssertionError(tol)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DISCOPT_FACILITY_LAGRANGIAN": "1"},
        check=True,
        timeout=60,
    )
    code = """import sys
from discopt.modeling.core import Model
assert 'discopt._relax.facility_lagrangian' not in sys.modules
assert Model.solve.__name__=='solve'
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DISCOPT_FACILITY_LAGRANGIAN": "0"},
        check=True,
        timeout=30,
    )


def test_public_full_refusal_depth_and_saved_method_freshness():
    import json
    import os
    import subprocess
    import sys

    code = f"""import json,sys,runpy
import discopt.modeling as dm
ns=runpy.run_path({__file__!r})
from discopt.modeling.core import _SOLVE_DEPTH
m=dm.Model(); y=m.binary('y'); x=m.continuous('x',lb=1,ub=2)
m.minimize(y+dm.sqrt(x))
seen=[]
def profile(frame,event,arg):
    if (event=='call' and frame.f_code.co_name=='solve'
            and frame.f_code.co_filename.endswith('/modeling/core.py')):
        chain=[]
        while frame is not None:
            c=frame.f_code
            chain.append((c.co_name,c.co_nlocals,c.co_stacksize,len(c.co_freevars),len(c.co_cellvars)))
            frame=frame.f_back
        seen.append(chain)
sys.setprofile(profile)
m.solve(time_limit=10,threads=1,deterministic=True,max_nodes=0)
sys.setprofile(None)
assert seen and _SOLVE_DEPTH.get()==0
# A saved callable cannot retain recognition from before an edit.
m=ns['public_gap_model'](); saved=m.solve
m.subject_to(m._variables[0] <= 0)
sys.setprofile(profile)
saved(time_limit=10,threads=1,deterministic=True,max_nodes=0)
sys.setprofile(None)
assert len(seen)==2 and _SOLVE_DEPTH.get()==0
# Caller-control refusal also returns before the original solve starts.
m=ns['public_gap_model']()
sys.setprofile(profile)
m.solve(time_limit=10,threads=2,deterministic=True,max_nodes=0)
sys.setprofile(None)
assert len(seen)==3 and _SOLVE_DEPTH.get()==0
print('FRAMES '+json.dumps(seen))
"""
    frames = []
    for flag in ["0", "1"]:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "DISCOPT_FACILITY_LAGRANGIAN": flag},
            text=True,
            capture_output=True,
            check=True,
            timeout=90,
        )
        frames.append(
            json.loads(
                next(line[7:] for line in proc.stdout.splitlines() if line.startswith("FRAMES "))
            )
        )
    assert frames[0] == frames[1]


def test_certificate_result_has_fresh_reference_fingerprint():
    import os
    import subprocess
    import sys

    code = f"""import runpy
ns=runpy.run_path({__file__!r})
from discopt.sensitivity import _reference_point
from discopt.modeling.core import last_solve_prework_seconds
m=ns['public_exact_model']()
r=m.solve(time_limit=10,threads=1,max_nodes=0)
assert r.algorithm_route=='facility-lagrangian certificate'
assert r.python_time==r.wall_time==last_solve_prework_seconds() and r.rust_time==0
x,obj,stale=_reference_point(m,None)
assert x is not None and obj==r.objective and not stale
m.subject_to(m._variables[0]<=0)
assert _reference_point(m,None)[2]
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DISCOPT_FACILITY_LAGRANGIAN": "1"},
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize("recognized", [False, True])
def test_no_plan_keeps_budget_and_reported_prework(monkeypatch, recognized):
    import discopt.modeling as dm
    from discopt._relax import facility_lagrangian as feature
    from discopt.modeling.core import (
        SolveResult,
        _PREWORK,
        _counts_solve_depth,
        last_solve_prework_seconds,
    )

    clock = [100.0]
    monkeypatch.setattr(feature.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(feature, "_potential", lambda model: True)

    def no_plan(state):
        state.applicable = recognized
        clock[0] += 3.0

    monkeypatch.setattr(feature, "_prepare", no_plan)
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model.minimize(x * x)
    options = {"time_limit": 60, "route_object": object()}

    def host(self, time_limit=60, **kwargs):
        assert time_limit == 60 and kwargs == {"route_object": options["route_object"]}
        _PREWORK.seconds = 2.0  # the ordinary body's actual deduction
        return SolveResult(status="time_limit", wall_time=5.0, python_time=5.0)

    result = feature.enabled_solve(_counts_solve_depth(host))(model, **options)
    assert last_solve_prework_seconds() == 2.0
    assert result.wall_time == result.python_time == 8.0  # real gate time is still reported


def _stubbed(m, status="time_limit", **fields):
    """Run the feature around a host that returns ``status`` with no search."""
    import discopt._relax.facility_lagrangian as facility
    from discopt.modeling.core import SolveResult, _counts_solve_depth

    def host(self, time_limit=60, gap_tolerance=1e-4, **kwargs):
        return SolveResult(status=status, **fields)

    return facility.enabled_solve(_counts_solve_depth(host)).__get__(m, type(m))()


def _one_item_core(objective, aggregate=None):
    import discopt.modeling as dm

    m = dm.Model()
    y, z = m.binary("y"), m.binary("z")
    s = m.continuous("s", lb=0, ub=10)
    m.subject_to(z == 1)
    m.subject_to(z <= y)
    m.subject_to((s - 3 * z) == 0 if aggregate is None else aggregate(s, z) == 0)
    m.minimize(objective(dm, s))
    return m


@pytest.mark.parametrize("witness", [True, False])
def test_only_exact_box_counterparts_get_facility_bounds(monkeypatch, witness):
    import discopt._relax.facility_lagrangian as facility
    from discopt.ro import BoxUncertaintySet, RobustCounterpart

    def counterpart(conservative):
        m = _one_item_core(lambda dm, s: dm.sqrt(s))
        p = m.parameter("p", value=1.0)
        # Both counterparts add 4. On [0, 2], p*p reaches 4 but p*p - p reaches only 2.
        term = p * p - p if conservative else p * p
        m.minimize(m._objective.expression + term)
        RobustCounterpart(m, BoxUncertaintySet(p, delta=1.0)).formulate()
        return m

    def proposal(st, work):
        patterns = [(0, (0,))] if witness else None
        return st.certify([2.0]), [2.0], patterns, {"stop": "test"}

    monkeypatch.setattr(facility, "master", proposal)
    exact = _stubbed(counterpart(False), gap_certified=False)
    assert exact.status == ("optimal" if witness else "time_limit")
    assert exact.bound_valid and exact.bound == pytest.approx(4 + math.sqrt(3), abs=1e-3)

    restricted = _stubbed(counterpart(True), gap_certified=False)
    assert restricted.status == "time_limit" and not restricted.gap_certified
    assert restricted.bound is None and restricted.root_bound is None
    assert "facility-lagrangian/exact_lower" not in (restricted.solver_stats or {})


def test_cancelling_objective_constants_are_paid():
    import numpy as np
    from discopt.validation.feasibility import verify_point

    # The host rounds 1e8*sqrt(3) + 2**84 before subtracting 2**84: value 0.
    m = _one_item_core(lambda dm, s: (1e8 * dm.sqrt(s) + 2**84) - 2**84)
    verdict = verify_point(m, np.array([1.0, 1.0, 3.0]), with_objective=True)
    assert verdict.ok and verdict.objective == 0.0
    result = _stubbed(m)
    assert result.bound is None or result.bound <= verdict.objective


def test_cancelling_row_constants_are_paid():
    # Evaluated literally, ((s - 3z) + 2**56) - 2**56 == 0 accepts s = 0 at z = 1.
    m = _one_item_core(lambda dm, s: 1e8 * dm.sqrt(s), lambda s, z: ((s - 3 * z) + 2**56) - 2**56)
    result = _stubbed(m)
    assert result.bound is None or result.bound <= 0.0


def test_root_argument_with_cancelling_constants_refuses():
    m = _one_item_core(lambda dm, s: 1e8 * dm.sqrt((s + 2**55) - 2**55))
    with pytest.raises(Refuse):
        capture(m, Work())


def test_overflowing_allowance_refuses():
    m = _one_item_core(lambda dm, s: dm.sqrt(s), lambda s, z: 1e308 * s - 1e308 * z)
    with pytest.raises(Refuse):
        PaidProfile(Structure(capture(m, Work()), Work()))


def test_verified_incumbent_below_the_paid_bound_is_reported(monkeypatch, capsys):
    import discopt._relax.facility_lagrangian as facility

    m = _one_item_core(lambda dm, s: dm.sqrt(s))
    monkeypatch.setattr(facility.PaidProfile, "certify", lambda self, prices: Q(5))
    monkeypatch.setattr(
        facility, "master", lambda st, work: (st.certify([0.0]), [0.0], None, {"stop": "test"})
    )
    x = {"y": 1.0, "z": 1.0, "s": 3.0}  # feasible, value sqrt(3) < 5
    result = _stubbed(
        m, status="feasible", objective=math.sqrt(3), x=x, bound=0.0, bound_valid=True
    )
    assert result.bound == 0.0
    assert "refused=contract-failure" in capsys.readouterr().err


def test_underflow_in_a_scaled_root_is_paid():
    # Evaluated natively, 1e-200*(1e-200*sqrt(3)) underflows to 0 before the
    # outer 1e200*1e200 restores the scale: the host's value is 0.
    m = _one_item_core(lambda dm, s: 1e200 * (1e200 * (1e-200 * (1e-200 * dm.sqrt(s)))))
    result = _stubbed(m)
    assert result.bound is None or result.bound <= 0.0


def test_subnormal_constants_refuse():
    with pytest.raises(Refuse):
        capture(_one_item_core(lambda dm, s: 1e-310 * dm.sqrt(s)), Work())


@pytest.mark.parametrize("steps", [1, 2])
def test_allowance_beyond_binary64_refuses(steps):
    # The underflow payment of A*(B*(C*(C*sqrt(s)))) exceeds the largest
    # binary64; outward rounding must refuse, never raise or publish -inf.
    big, tiny = 2.0**1023, 2.0**-1022
    scale = 2.0**1022
    for _ in range(steps):
        scale = math.nextafter(scale, 0)
    m = _one_item_core(lambda dm, s: big * (scale * (tiny * (tiny * dm.sqrt(s)))) - 10)
    result = _stubbed(m)
    assert result.bound is None or (math.isfinite(result.bound) and result.bound <= -10)


@pytest.mark.parametrize("switch", ["DISCOPT_POLAR_PAIR_CONES", "DISCOPT_POLAR_SHARING"])
def test_polar_switches_at_import_keep_solve_working(switch):
    import os
    import subprocess
    import sys

    # Polar-pair's switches add no wrapper: its entry hooks run inside this
    # feature's replacement of the depth wrapper.
    code = f"""import runpy
import discopt.modeling as dm
from discopt.modeling.core import Model
from discopt._relax import polar_pair
assert polar_pair.AVAILABLE
assert Model.solve.__code__.co_qualname == 'enabled_solve.<locals>.wrapper'
m = dm.Model(); x = m.continuous('x', lb=0, ub=1); m.minimize(x)
assert m.solve(time_limit=5).status == 'optimal'
ns = runpy.run_path({__file__!r})
r = ns['public_exact_model']().solve(time_limit=10, threads=1)
assert r.algorithm_route == 'facility-lagrangian certificate', r
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DISCOPT_FACILITY_LAGRANGIAN": "1", switch: "1"},
        check=True,
        timeout=120,
    )


@pytest.mark.parametrize("value", ["0", "false", None])
def test_float32_evaluation_publishes_nothing(monkeypatch, value):
    import sys

    # Every allowance assumes binary64; JAX reads these values, and a removed
    # setting, as float32.
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    if value is None:
        monkeypatch.delenv("JAX_ENABLE_X64", raising=False)
    else:
        monkeypatch.setenv("JAX_ENABLE_X64", value)
    result = _stubbed(public_exact_model())
    assert result.bound is None
    assert result.algorithm_route != "facility-lagrangian certificate"


def test_jax_in_float32_or_a_cached_evaluator_publishes_nothing(monkeypatch):
    import sys
    from collections import OrderedDict
    from types import SimpleNamespace

    jax = SimpleNamespace(config=SimpleNamespace(jax_enable_x64=False))
    monkeypatch.setitem(sys.modules, "jax", jax)
    assert _stubbed(public_exact_model()).bound is None
    jax.config.jax_enable_x64 = True
    # A JAX evaluator cached earlier may hold float32 constants.
    m = public_exact_model()
    m._nlp_evaluator_cache = OrderedDict(previous=object())
    assert _stubbed(m).bound is None


def test_float32_at_retention_refuses_the_paid_bound(monkeypatch, capsys):
    import sys
    from types import SimpleNamespace

    import discopt._relax.facility_lagrangian as facility
    from discopt.modeling.core import SolveResult, _counts_solve_depth

    m = _one_item_core(lambda dm, s: dm.sqrt(s))
    monkeypatch.setattr(
        facility, "master", lambda st, work: (st.certify([0.0]), [0.0], None, {"stop": "test"})
    )
    jax = SimpleNamespace(config=SimpleNamespace(jax_enable_x64=True))
    monkeypatch.setitem(sys.modules, "jax", jax)

    def host(self, time_limit=60, gap_tolerance=1e-4, **kwargs):
        jax.config.jax_enable_x64 = False  # the ordinary solve ran in float32
        return SolveResult(status="time_limit")

    result = facility.enabled_solve(_counts_solve_depth(host)).__get__(m, type(m))()
    assert result.bound is None
    assert "refused=evaluator is not binary64" in capsys.readouterr().err


def _loads_float32_jax(monkeypatch):
    import sys
    from types import SimpleNamespace

    jax = SimpleNamespace(config=SimpleNamespace(jax_enable_x64=False))
    monkeypatch.setitem(sys.modules, "jax", jax)


def test_jax_loaded_in_float32_by_the_incumbent_recheck_refuses(monkeypatch, capsys):
    import sys

    import discopt._relax.facility_lagrangian as facility
    from discopt.modeling.core import SolveResult, _counts_solve_depth

    monkeypatch.delitem(sys.modules, "jax", raising=False)
    # The recheck is what loads JAX, in float32.
    monkeypatch.setattr(facility, "_incumbent_refusal", lambda *a: _loads_float32_jax(monkeypatch))
    monkeypatch.setattr(
        facility, "master", lambda st, work: (st.certify([0.0]), [0.0], None, {"stop": "test"})
    )
    m = _one_item_core(lambda dm, s: dm.sqrt(s))

    def host(self, time_limit=60, gap_tolerance=1e-4, **kwargs):
        return SolveResult(status="time_limit")

    result = facility.enabled_solve(_counts_solve_depth(host)).__get__(m, type(m))()
    assert result.bound is None
    assert "refused=evaluator is not binary64" in capsys.readouterr().err


def test_jax_loaded_in_float32_by_the_witness_check_refuses(monkeypatch):
    import sys

    from discopt.validation import feasibility

    verify = feasibility.verify_point

    def verify_loading_jax(*args, **kwargs):
        verdict = verify(*args, **kwargs)
        _loads_float32_jax(monkeypatch)
        return verdict

    assert _stubbed(public_exact_model()).algorithm_route == "facility-lagrangian certificate"
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    monkeypatch.setattr(feasibility, "verify_point", verify_loading_jax)
    assert _stubbed(public_exact_model()).algorithm_route != "facility-lagrangian certificate"


def test_jax_evaluator_cached_during_the_solve_refuses(monkeypatch, capsys):
    from collections import OrderedDict

    import discopt._relax.facility_lagrangian as facility
    from discopt.modeling.core import SolveResult, _counts_solve_depth
    from discopt.validation import feasibility

    # Its build precision cannot be read back (it may have been built in a
    # temporary float32 context), so publication refuses with one cached.
    verify = feasibility.verify_point

    def verify_caching(model, *args, **kwargs):
        verdict = verify(model, *args, **kwargs)
        model._nlp_evaluator_cache = OrderedDict(built=object())
        return verdict

    monkeypatch.setattr(feasibility, "verify_point", verify_caching)
    assert _stubbed(public_exact_model()).algorithm_route != "facility-lagrangian certificate"

    def recheck(model, result, bound):
        model._nlp_evaluator_cache = OrderedDict(built=object())

    monkeypatch.setattr(facility, "_incumbent_refusal", recheck)
    monkeypatch.setattr(
        facility, "master", lambda st, work: (st.certify([0.0]), [0.0], None, {"stop": "test"})
    )
    m = _one_item_core(lambda dm, s: dm.sqrt(s))

    def host(self, time_limit=60, gap_tolerance=1e-4, **kwargs):
        return SolveResult(status="time_limit")

    result = facility.enabled_solve(_counts_solve_depth(host)).__get__(m, type(m))()
    assert result.bound is None
    assert "refused=cached evaluator of unverified precision" in capsys.readouterr().err


def test_partially_imported_jax_refuses_instead_of_raising(monkeypatch):
    import sys
    from types import SimpleNamespace

    from discopt._relax import binary64

    # A JAX import in progress elsewhere may not expose jax.config yet.
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace())
    assert binary64.problem() == "evaluator precision unknown"
    result = _stubbed(public_exact_model())
    assert result.bound is None


def _saved_solve(m, x):
    """Make ``x`` (values by name) the point of ``m``'s last solve."""
    from discopt._evaluator_cache import solution_state_fingerprint
    from discopt.modeling.core import SolveResult

    saved = SolveResult(status="feasible", objective=0.0, x=x)
    saved._problem_fingerprint = solution_state_fingerprint(m)
    m._last_solve_result = saved


def test_last_solve_below_the_certificate_refuses_the_exact_optimum():
    import numpy as np

    m = public_exact_model()
    first = _stubbed(m)
    assert first.algorithm_route == "facility-lagrangian certificate"
    assert first.objective == pytest.approx(1 + math.sqrt(2))
    # The certified point itself, saved by the first solve, does not refuse.
    assert _stubbed(m).algorithm_route == "facility-lagrangian certificate"
    # A saved point priced 0, below the optimum, is a possible incumbent.
    _saved_solve(m, {v.name: np.asarray(0.0) for v in m._variables})
    assert _stubbed(m).algorithm_route != "facility-lagrangian certificate"


def test_last_solve_below_the_paid_bound_refuses_it(monkeypatch, capsys):
    import discopt._relax.facility_lagrangian as facility

    m = _one_item_core(lambda dm, s: dm.sqrt(s))
    monkeypatch.setattr(facility.PaidProfile, "certify", lambda self, prices: Q(1))
    monkeypatch.setattr(
        facility, "master", lambda st, work: (st.certify([0.0]), [0.0], None, {"stop": "test"})
    )
    assert _stubbed(m).bound == 1.0
    # Infeasible, priced 0: below the paid bound.
    _saved_solve(m, {"y": 0.0, "z": 0.0, "s": 0.0})
    capsys.readouterr()
    assert _stubbed(m).bound is None
    assert "refused=known point below paid bound" in capsys.readouterr().err
