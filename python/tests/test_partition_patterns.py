"""Exhaustive contracts of the private exact pool and cover proof."""

import random
from fractions import Fraction as Q
from itertools import combinations

import pytest
from discopt._rust import PartitionPool
from discopt.solvers.partition_patterns import Refusal, pair_representation


def group(pool, n, *, objective=None, rows=(), fixed=0):
    objective = objective or (0, [0] * n, [[0] * n for _ in range(n)])
    pool.group([1 << i for i in range(n)], fixed, 0, objective, list(rows), True)


def test_conditioned_fixed_one_keeps_both_row_sides():
    # x=1 conditions 10y-9xy to y. In particular y=1 is feasible.
    pool = PartitionPool(2, 5)
    q = [[0, -9], [-9, 0]]
    group(
        pool, 2, fixed=1, rows=[(0, -5, [0, 10], q, 0, 0), (0, 0, [0, -10], [[0, 9], [9, 0]], 0, 0)]
    )
    assert {m for _, m, _ in pool.winners(list(range(pool.summary()[0])))} == {1, 3}


def test_ambiguous_final_row_refuses_entire_proof():
    pool = PartitionPool(1, 5)
    group(pool, 1, rows=[(0, 0, [1], [[0]], 1, 3)])
    assert not pool.summary()[3]
    with pytest.raises(ValueError, match="ambiguous final"):
        pool.prove([])


def test_publication_only_ambiguity_does_not_remove_exact_finish():
    pool = PartitionPool(1, 5)
    # Add a feasible zero-cost singleton, and exclude a separate pattern group.
    group(pool, 1)
    group(pool, 1, rows=[(0, 0, [2], [[0]], 1, 3)])
    assert pool.summary()[3:5] == (True, False)
    complete, bound, winner, _ = pool.prove([])
    assert complete and bound == 0 and len(winner) == 1


def test_another_row_certifies_exclusion():
    pool = PartitionPool(1, 5)
    group(pool, 1, rows=[(0, 0, [1], [[0]], 2, 2), (0, 0, [4], [[0]], 1, 1)])
    assert pool.summary()[3:5] == (True, True)


def test_random_pools_equal_exhaustive_subsets():
    rng = random.Random(21041)
    for _ in range(35):
        n = 5
        a = [rng.randrange(-7, 8) for _ in range(n)]
        q = [[0] * n for _ in range(n)]
        for i, j in combinations(range(n), 2):
            q[i][j] = q[j][i] = rng.randrange(-4, 5)
        constant = rng.randrange(-5, 2)
        pool = PartitionPool(n, 5)
        group(pool, n, rows=[(0, constant, a, q, 0, 0)])
        expected = {
            mask
            for mask in range(1, 1 << n)
            if constant
            + sum(a[i] for i in range(n) if mask >> i & 1)
            + sum(q[i][j] for i, j in combinations(range(n), 2) if mask >> i & 1 and mask >> j & 1)
            <= 0
        }
        actual = {mask for _, mask, _ in pool.winners(list(range(pool.summary()[0])))}
        assert actual == expected


def test_proof_and_arbitrary_multiplier_correction_equal_exhaustive_covers():
    pool = PartitionPool(4, 5)
    objective = (0, [-4, 2, -3, 1], [[0, 1, 2, -1], [1, 0, -3, 2], [2, -3, 0, 4], [-1, 2, 4, 0]])
    group(pool, 4, objective=objective)
    columns = pool.winners(list(range(pool.summary()[0])))

    def optimum(mask):
        if not mask:
            return 0
        e = (mask & -mask).bit_length() - 1
        return min(
            c + optimum(mask ^ cover)
            for cover, _, c in columns
            if cover >> e & 1 and cover & mask == cover
        )

    oracle = optimum(15)
    for pi in ([0] * 4, [11, -6, 3, -9], [-1, -1, -1, -1]):
        complete, bound, winner, _ = pool.prove([pi])
        assert complete and bound == oracle * 65536
        assert sum(columns[i][2] for i in winner) == oracle


def test_triangle_certificate_and_missing_orientation():
    n = 5
    edges = list(combinations(range(n), 2))
    index = {e: i for i, e in enumerate(edges)}
    rows = []
    for a, b, c in combinations(range(n), 3):
        triple = [index[a, b], index[a, c], index[b, c]]
        for positive in triple:
            rows.append({(v,): Q(1 if v == positive else -1) for v in triple})
    recognized = pair_representation(len(edges), rows)
    assert recognized[0] == 5
    assert len(recognized[3]) == len(rows)
    with pytest.raises(Refusal):
        pair_representation(len(edges), rows[:-1])
    with pytest.raises(Refusal):
        pair_representation(len(edges), [{m: 2 * c for m, c in p.items()} for p in rows])


def triangle_model(*, carrier_coefficient=4, row_coefficient=1):
    import discopt.modeling as dm

    m = dm.Model()
    x = [m.binary("x" + str(i)) for i in range(3)]
    t = m.continuous("t", lb=-float("inf"), ub=float("inf"))
    for i in range(3):
        m.subject_to(x[i] <= sum(x[j] for j in range(3) if j != i))
    m.subject_to(row_coefficient * t >= 1 + x[0])
    m.minimize(carrier_coefficient * t + 3 * x[0])
    return m


def test_nonunit_epigraph_coefficient_and_full_objective():
    from discopt.solvers.partition_patterns import attempt

    r = attempt(triangle_model(carrier_coefficient=4, row_coefficient=2), 10)
    assert r.status == "optimal" and r.objective == r.bound == 2
    assert r.x["t"] == 0.5


def test_nonrepresentable_carrier_lift_refuses_before_result():
    from discopt.solvers.partition_patterns import attempt

    with pytest.raises(Refusal, match="nonrepresentable carrier"):
        attempt(triangle_model(carrier_coefficient=3, row_coefficient=3), 10)


def test_checked_native_arithmetic_refuses_overflow():
    pool = PartitionPool(1, 5)
    with pytest.raises(ValueError, match="overflow"):
        group(pool, 1, objective=(2**127 - 1, [1], [[0]]))
    pool = PartitionPool(1, 5)
    group(pool, 1)
    with pytest.raises(ValueError, match="overflow"):
        pool.prove([[-(2**127)]])


def test_relabelled_pair_certificates_including_small_line_graph_ambiguity():
    rng = random.Random(712)
    for n in (3, 4, 5, 6):
        edges = list(combinations(range(n), 2))
        labels = list(range(len(edges)))
        rng.shuffle(labels)
        index = dict(zip(edges, labels))
        rows = []
        for a, b, c in combinations(range(n), 3):
            triple = [index[a, b], index[a, c], index[b, c]]
            for positive in triple:
                rows.append({(v,): Q(1 if v == positive else -1) for v in triple})
        rng.shuffle(rows)
        assert pair_representation(len(edges), rows)[0] == n
        # Complementing the separation encoding changes the triangle constant.
        complemented = [{**{m: -c for m, c in p.items()}, (): Q(-1)} for p in rows]
        with pytest.raises(Refusal):
            pair_representation(len(edges), complemented)


def test_strict_margin_on_coarse_row_grid_keeps_a_clear_unit_exclusion():
    from discopt.solvers.partition_patterns import attempt

    m = triangle_model()
    m.subject_to(m._variables[0] >= 1)
    r = attempt(m, 10)
    assert r.status == "optimal" and r.objective == r.bound == 11
    assert r.x["x0"] == 1


def test_cubic_part_cost_is_included_in_certificate():
    pool = PartitionPool(3, 5)
    group(pool, 3)
    pool.add_cubic_costs(0, [(7, -10)])
    complete, bound, winner, _ = pool.prove([])
    assert complete and bound == -10 * 65536
    assert pool.winners(winner) == [(7, 7, -10)]


def test_unfinished_proof_exports_only_a_bound():
    pool = PartitionPool(4, 5)
    group(pool, 4, objective=(0, [1, 2, 3, 4], [[0] * 4 for _ in range(4)]))
    complete, bound, winner, _ = pool.prove([[7, -3, 9, 0]], 0)
    assert not complete and not winner and bound <= 10 * 65536


def test_duplicate_triangle_rows_preserve_recognition():
    n = 5
    edges = list(combinations(range(n), 2))
    index = {e: i for i, e in enumerate(edges)}
    rows = []
    for a, b, c in combinations(range(n), 3):
        triple = [index[a, b], index[a, c], index[b, c]]
        for positive in triple:
            rows.append({(v,): Q(1 if v == positive else -1) for v in triple})
    rows.extend([dict(p) for p in rows[:4]])
    assert len(pair_representation(len(edges), rows)[3]) == len(rows)


def test_bound_transport_checks_alias_objective_and_preserves_offset():
    import discopt.modeling as dm
    from discopt.solvers.partition_patterns import BoundCertificate, attempt, transported_bound

    m = dm.Model()
    x = [m.binary("x" + str(i)) for i in range(3)]
    for i in range(3):
        m.subject_to(x[i] <= sum(x[j] for j in range(3) if j != i))
    m.subject_to(x[1] == x[2])
    m.minimize(7 + 2 * x[1] + 3 * x[2])
    cert = attempt(m, 20, search_limit=0)
    assert isinstance(cert, BoundCertificate) and cert.exact <= 7
    clone = m.clone()
    clone.minimize(7 + 5 * clone._variables[1])
    safe = transported_bound(clone, cert)
    assert safe <= 7
    clone.minimize(7 + 4 * clone._variables[1])
    with pytest.raises(Refusal, match="objective mapping"):
        transported_bound(clone, cert)


def test_rejected_gate_preserves_entry_frames_in_both_switch_modes():
    import json
    import os
    import subprocess
    import sys

    script = r"""
import json
from discopt.modeling import Model
from discopt.solver import solve_model
m=Model();x=m.continuous('x',lb=0,ub=3);m.minimize((x-2)**2)
def chain(fn):
    out=[]
    while True:
        out.append((fn.__code__.co_qualname,fn.__code__.co_nlocals,fn.__code__.co_stacksize))
        if not hasattr(fn,'__wrapped__'):return out
        fn=fn.__wrapped__
r=m.solve(time_limit=20,threads=1)
print(json.dumps({'frames':chain(solve_model),'status':r.status,'objective':r.objective,'nodes':r.node_count}))
"""
    records = []
    for switch in ("0", "1"):
        env = {
            **os.environ,
            "DISCOPT_PARTITION_PATTERNS": switch,
            "DISCOPT_FEATURE_MARKERS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
        }
        run = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=40,
        )
        records.append(json.loads(run.stdout.splitlines()[-1]))
        if switch == "1":
            assert "applicable=0 acted=0 seconds=" in run.stdout
    assert records[0] == records[1]
    assert all("partition" not in name for name, _, _ in records[1]["frames"])


def test_bound_reaches_inner_root_and_leaves_no_certificate_on_model(monkeypatch):
    import discopt.modeling as dm
    import discopt.solver as solver
    import discopt.solvers.partition_patterns as feature

    if not solver._PARTITION_PATTERNS:
        pytest.skip("requires the import-time feature switch")
    monkeypatch.setattr(feature, "_SEARCH_LIMIT", 0)
    m = dm.Model()
    x = [m.binary("x" + str(i)) for i in range(3)]
    m.subject_to(sum(x) == 1)
    m.minimize(x[0] + 2 * x[1] + 3 * x[2])
    r = m.solve(time_limit=20, threads=1, milp_backend="native", max_nodes=10)
    assert r.status == "optimal" and r.objective == 1
    assert r.solver_stats["partitionpatterns/root_seeds"] >= 1
    assert "_partition_pattern_certificate" not in m.__dict__
    assert feature._ACTIVE_REQUEST.get() is None


def test_completed_failed_targets_survive_interruption_without_a_point():
    pool = PartitionPool(3, 5)
    q = [[0, -20, -20], [-20, 0, -20], [-20, -20, 0]]
    group(
        pool,
        3,
        objective=(0, [10, 10, 10], q),
        rows=[(0, -2, [1, 1, 1], [[0] * 3 for _ in range(3)], 0, 0)],
    )
    complete, bound, winner, _ = pool.prove([], 12)
    assert not complete and 0 < bound <= 10 * 65536 and not winner
    assert pool.bound_from_target()


def test_maximizing_carrier_uses_a_virtual_sign_change():
    import discopt.modeling as dm
    from discopt.solvers.partition_patterns import attempt

    m = dm.Model()
    x = [m.binary("s" + str(i)) for i in range(3)]
    t = m.continuous("t", lb=-float("inf"), ub=float("inf"))
    for i in range(3):
        m.subject_to(x[i] <= sum(x[j] for j in range(3) if j != i))
    m.subject_to(2 * t <= 1 + x[0])
    m.maximize(4 * t + 3 * x[0] + 7)
    r = attempt(m, 10)
    assert r.status == "optimal" and r.objective == r.bound == 14
    assert r.x["t"] == 1 and r.x["s0"] == 1


@pytest.mark.parametrize("name,optimum", [("sonet25v5", 7025720), ("sonet25v6", -30820)])
def test_original_complete_proofs(name, optimum):
    import os
    from pathlib import Path

    from discopt.modeling import from_nl
    from discopt.solvers.partition_patterns import attempt

    nlroot = os.environ.get("MINLPLIB_NL_DIR", str(Path.home() / ".cache/minlplib/minlplib/nl"))
    if not (Path(nlroot) / (name + ".nl")).exists():
        nlroot = str(Path.home() / "work/reset-20261102/discopt/bench-home/minlplib/nl")
    if not nlroot or not (Path(nlroot) / (name + ".nl")).exists():
        __import__("warnings").warn(
            "REQUIRED original-model regression skipped: set MINLPLIB_NL_DIR", stacklevel=1
        )
        pytest.skip("REQUIRED original model unavailable")
    result = attempt(from_nl(str(Path(nlroot) / (name + ".nl"))), 60)
    assert result.status == "optimal" and result.objective == result.bound == optimum
    assert result.bound_valid and result.gap_certified


def test_main_alias_recursion_preserves_consumed_root_bound(monkeypatch):
    import discopt.modeling as dm
    import discopt.solver as solver
    import discopt.solvers.partition_patterns as feature

    if not solver._PARTITION_PATTERNS or not hasattr(solver, "_binary_aliases_requested"):
        pytest.skip("requires the feature and main binary-alias integration")
    monkeypatch.setattr(feature, "_SEARCH_LIMIT", 0)
    # The explicit backend keyword disables aliases. Select the actual native
    # backend through its default resolver to exercise alias recursion and a real tree.
    monkeypatch.setattr(solver, "_lp_milp_backend", lambda: "native")
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "1")
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "0")
    monkeypatch.setenv("DISCOPT_BOOLEAN_EXACT", "0")
    m = dm.Model()
    x = [m.binary("x" + str(i)) for i in range(3)]
    for i in range(3):
        m.subject_to(x[i] <= sum(x[j] for j in range(3) if j != i))
    m.subject_to(x[1] == x[2])
    m.minimize(7 + 2 * x[1] + 3 * x[2])
    result = m.solve(time_limit=20, threads=1, max_nodes=10)
    assert result.status == "optimal" and result.objective == 7 and result.bound <= 7
    assert result.solver_stats["binary_aliases/activated"] == 1
    assert result.solver_stats["partitionpatterns/root_seeds"] >= 1
    assert feature._ACTIVE_REQUEST.get() is None
    assert "_partition_pattern_certificate" not in m.__dict__


def pair_model():
    import discopt.modeling as dm

    m = dm.Model()
    x = [m.binary("s" + str(i)) for i in range(3)]
    for i in range(3):
        m.subject_to(x[i] <= sum(x[j] for j in range(3) if j != i))
    m.minimize(sum(x))
    return m, x


def test_raw_carrier_cancellation_cannot_hide_an_unbounded_operand():
    import numpy as np
    from discopt.solvers.partition_patterns import attempt
    from discopt.validation.feasibility import verify_point

    m, x = pair_model()
    t = m.continuous("t", lb=-float("inf"), ub=float("inf"))
    m.subject_to(t >= 2**60)
    m.subject_to((t + x[0]) * x[1] - t * x[1] <= 0)
    m.minimize(t - 2**59 * (x[0] + x[1]))
    assert verify_point(m, np.array([1.0, 1.0, 0.0, float(2**60)]), with_objective=True).ok
    with pytest.raises(Refusal, match="raw carrier"):
        attempt(m, 60)


@pytest.mark.parametrize("sense", ["upper", "lower"])
def test_wrong_direction_carrier_refuses(sense):
    from discopt.solvers.partition_patterns import attempt

    m, x = pair_model()
    t = m.continuous("t", lb=-float("inf"), ub=float("inf"))
    if sense == "upper":
        m.subject_to(t <= 1 + x[0])
        m.minimize(t)
    else:
        m.subject_to(t >= 1 + x[0])
        m.maximize(t)
    with pytest.raises(Refusal, match="carrier direction"):
        attempt(m, 10)
    with pytest.warns(UserWarning, match="very large or infinite"):
        assert m.solve(time_limit=10, threads=1).status != "optimal"


def test_allowance_and_native_accepted_ambiguous_row():
    import numpy as np
    from discopt.solvers.partition_patterns import allowance, attempt
    from discopt.validation.feasibility import verify_point

    raw = (Q(13), Q(17), 11)
    eta = Q(1e-5) + Q(1, 2**53)
    u = Q(1, 2**53)
    gamma = 60 * u / (1 - 60 * u)
    expected = 2 * (
        max(Q(1e-4), Q(1, 10**6) * max(1, 17 * (1 + eta) ** 2) / (1 - Q(1, 10**6)))
        + gamma * 13 * (1 + eta) ** 2
        + eta * 17 * (1 + eta)
    )
    assert allowance(raw, eta) == expected
    m, x = pair_model()
    m.subject_to(100000 * x[0] - 99999 * x[1] <= 1 - 5e-7)
    assert verify_point(m, np.array([1.0, 1.0, 0.0])).ok
    with pytest.raises(Refusal, match="ambiguous final"):
        attempt(m, 10)


@pytest.mark.parametrize("side, h", [(0, 0), (3, 5), (2**45, 2**45 - 1)])
def test_publication_allowance_covers_milp_node_row_test(side, h):
    from discopt.solvers.partition_patterns import _PUBLICATION_DISPLACEMENT, allowance

    eps = Q(1e-5)
    raw = (Q(side + h), Q(h), 8)
    assert allowance(raw, _PUBLICATION_DISPLACEMENT) / 2 >= eps * (1 + h) / (1 - eps)


def test_publication_only_ambiguity_refuses_bound_not_finish():
    from discopt.solvers.partition_patterns import attempt

    m, x = pair_model()
    m.subject_to(100000 * x[0] - 99999 * x[1] <= 0)
    assert attempt(m, 10).status == "optimal"
    with pytest.raises(Refusal, match="partial publication"):
        attempt(m, 10, search_limit=0)


def test_vector_source_refuses_before_partial_publication():
    import discopt.modeling as dm
    from discopt.solvers.partition_patterns import attempt

    m = dm.Model()
    x = m.binary("x", 3)
    m.subject_to(x.sum() == 1)
    m.minimize(x.sum())
    with pytest.raises(Refusal, match="vector"):
        attempt(m, 10, search_limit=0)


def test_transport_preserves_rows_fixings_and_objective_allowance():
    from discopt.solvers.partition_patterns import Budget, attempt, polynomial, transported_bound

    m, x = pair_model()
    m.subject_to(x[1] == x[2])
    m.minimize(7 + 2 * x[1] + 3 * x[2])
    cert = attempt(m, 10, search_limit=0)
    clone = m.clone()
    clone._constraints.pop()
    with pytest.raises(Refusal, match="premises"):
        transported_bound(clone, cert)
    eta = Q(1e-5) + Q(1, 2**53)
    _, (mag, _, visits) = polynomial(
        m._objective.expression, {id(v): i for i, v in enumerate(m._variables)}, Budget(10)
    )
    ku = Q(4 * visits + 16, 2**53)
    expected = cert.exact - eta * 5 * (1 + eta) - ku / (1 - ku) * mag * (1 + eta) ** 2
    safe = transported_bound(m, cert)
    assert Q(safe) <= expected and expected - Q(safe) < Q(1, 10**12)
    m._variables[0].lb = 1
    m._variables[0].ub = 1
    fixed = attempt(m, 10, search_limit=0)
    clone = m.clone()
    clone._variables[0].lb = 0
    with pytest.raises(Refusal, match="fixing"):
        transported_bound(clone, fixed)


def test_transport_refuses_more_sensitive_premise_with_same_rounded_polynomial():
    from discopt.solvers.partition_patterns import attempt, transported_bound

    model, x = pair_model()
    model.subject_to(x[0] <= 0)
    cert = attempt(model, 10, search_limit=0)
    clone = model.clone()
    clone._constraints.pop()
    y = clone._variables[0]
    clone.subject_to(y + 2**18 * (y**2 - y) <= 0)
    with pytest.raises(Refusal, match="bound premises changed"):
        transported_bound(clone, cert)


@pytest.mark.parametrize("cancel", [False, True], ids=["square", "cancelled-square"])
def test_transport_pays_for_raw_squares_after_aliasing(cancel):
    from discopt.solvers.partition_patterns import BoundCertificate, attempt, transported_bound

    model, x = pair_model()
    model.subject_to(x[0] == x[1])
    m = 2**20
    # Both rounded bits can be one. The source charges the representative,
    # and the alias model uses the other coordinate in the unreduced square.
    model.minimize(7 if cancel else 7 - m * x[0])
    cert = attempt(model, 10, search_limit=0)
    assert isinstance(cert, BoundCertificate)
    assert cert.exact == (7 if cancel else 7 - m)
    alias = model.clone()
    y = alias._variables[1]
    alias.minimize(7 + m * (y**2 - y) if cancel else 7 - m * y**2)
    tol = Q(1e-5)
    value = Q(7) + m * (tol**2 - tol) if cancel else Q(7) - m * (1 + tol) ** 2
    floor = Q(transported_bound(alias, cert))
    raw_sensitivity = (3 if cancel else 2) * m
    eta = tol + Q(1, 2**53)
    charged = cert.exact - eta * (1 + eta) * raw_sensitivity
    assert floor <= value
    assert 0 <= charged - floor < Q(1, 10**6)


def test_kernel_intermediate_point_needs_its_own_margin():
    pool = PartitionPool(2, 10)
    group(pool, 2, rows=[(0, 0, [1, 0], [[0, -2], [-2, 0]], 1, 1)])
    assert not pool.summary()[3]
    with pytest.raises(ValueError, match="ambiguous final"):
        pool.prove([])


def test_oversized_cover_refuses_before_switch_support_loop():
    import discopt.modeling as dm
    from discopt.solvers.partition_patterns import attempt

    m = dm.Model()
    x = [m.binary("b" + str(i)) for i in range(260)]
    for i in range(130):
        m.subject_to(x[2 * i] + x[2 * i + 1] == 1)
    m.minimize(sum(x))
    with pytest.raises(Refusal, match="cover storage"):
        attempt(m, 10)


def test_structural_refusal_does_not_claim_applicability():
    from itertools import combinations

    import discopt.modeling as dm
    from discopt.solvers.partition_patterns import attempt

    m = dm.Model()
    x = {e: m.binary("e" + str(i)) for i, e in enumerate(combinations(range(4), 2))}
    for a, b, c in combinations(range(4), 3):
        edges = [x[a, b], x[a, c], x[b, c]]
        for i in range(3):
            m.subject_to(edges[i] <= edges[(i + 1) % 3] + edges[(i + 2) % 3])
    m.minimize(x[0, 1] * x[2, 3])
    stats = {}
    with pytest.raises(Refusal):
        attempt(m, 10, stats=stats)
    assert not stats.get("applicable", False)


@pytest.mark.parametrize("admitted", [False, True])
def test_recognition_without_plan_keeps_time_and_does_not_leak_an_option(monkeypatch, admitted):
    import discopt.solvers.partition_patterns as feature
    from discopt import debug

    m, _ = pair_model()
    entry = dict(model=m, time_limit=10.0, incumbent_time_extension=5.0)

    def refuse(model, seconds, stats, **kwargs):
        stats["domain_passed"] = True
        stats["applicable"] = admitted
        raise Refusal("test")

    monkeypatch.setattr(feature, "attempt", refuse)
    monkeypatch.setattr(debug._TLS, "depth", 1, raising=False)
    times = iter([100.0, 103.0, 104.0])
    monkeypatch.setattr(feature.time, "perf_counter", lambda: next(times))
    try:
        assert feature.enter(entry) is None
        assert entry["time_limit"] == 10
        assert entry["incumbent_time_extension"] == 5
        assert "_partition_remaining_time" not in entry
        assert feature.clock_start(m) == 104.0
    finally:
        feature._ACTIVE_REQUEST.set(None)


def test_recentred_twin_refuses_partition_entry(monkeypatch):
    from discopt import debug
    from discopt.solvers import partition_patterns as feature
    from discopt.solvers._publication import recentred_inner

    m = triangle_model(carrier_coefficient=4, row_coefficient=2)
    monkeypatch.setattr(debug._TLS, "depth", 1, raising=False)

    def enter():
        try:
            return feature.enter({"model": m, "time_limit": 10.0})
        finally:
            feature._ACTIVE_REQUEST.set(None)

    assert enter() is not None
    with recentred_inner():
        assert enter() is None
        assert "_partition_pattern_certificate" not in m.__dict__
    m._recentre_inner = True
    assert enter() is None
    assert "_partition_pattern_certificate" not in m.__dict__


def test_exhaustive_owned_rows_and_interrupted_cover_fuzz():
    rng = random.Random(194712)
    for _ in range(1000):
        n = rng.randrange(2, 7)
        allmask = (1 << n) - 1
        rows = []
        for _ in range(3):
            q = [[0] * n for _ in range(n)]
            for i, j in combinations(range(n), 2):
                q[i][j] = q[j][i] = rng.randrange(-4, 5)
            af = rng.randrange(4)
            rows.append(
                (
                    1 << rng.randrange(n) if rng.randrange(2) else 0,
                    rng.randrange(-4, 5),
                    [rng.randrange(-5, 6) for _ in range(n)],
                    q,
                    af,
                    af + rng.randrange(4),
                )
            )
        fixed = 1 << rng.randrange(n) if rng.randrange(4) == 0 else 0
        expected = set()
        finalok = pubok = True
        for mask in range(allmask + 1):
            if mask & fixed != fixed:
                continue
            residuals = [
                (
                    c
                    + sum(a[i] for i in range(n) if mask >> i & 1)
                    + sum(
                        q[i][j]
                        for i, j in combinations(range(n), 2)
                        if mask >> i & 1 and mask >> j & 1
                    ),
                    af,
                    ap,
                )
                for owner, c, a, q, af, ap in rows
                if mask & owner == owner
            ]
            if any(v > 0 for v, _, _ in residuals):
                finalok &= any(v > af for v, af, _ in residuals)
                pubok &= any(v > ap for v, _, ap in residuals)
            elif mask:
                expected.add(mask)
        pool = PartitionPool(n, 10)
        group(pool, n, rows=rows, fixed=fixed)
        assert {m for _, m, _ in pool.winners(list(range(pool.summary()[0])))} == expected
        assert not pool.summary()[3] or finalok
        assert not pool.summary()[4] or pubok
        if not pool.summary()[3]:
            with pytest.raises(ValueError, match="ambiguous final"):
                pool.prove([])
        q = [[0] * n for _ in range(n)]
        for i, j in combinations(range(n), 2):
            q[i][j] = q[j][i] = rng.randrange(-4, 5)
        c = rng.randrange(-4, 5)
        a = [rng.randrange(-5, 6) for _ in range(n)]
        pool = PartitionPool(n, 10)
        group(pool, n, objective=(c, a, q))
        cubic = rng.randrange(-5, 6)
        pool.add_cubic_costs(0, [(7, cubic)] if n >= 3 else [])
        columns = pool.winners(list(range(pool.summary()[0])))
        for _, mask, cost in columns:
            exact = (
                c
                + sum(a[i] for i in range(n) if mask >> i & 1)
                + sum(
                    q[i][j] for i, j in combinations(range(n), 2) if mask >> i & 1 and mask >> j & 1
                )
            )
            if n >= 3 and mask & 7 == 7:
                exact += cubic
            assert cost == exact
        dp = [10**9] * (allmask + 1)
        dp[0] = 0
        for mask in range(1, allmask + 1):
            dp[mask] = min(
                dp[mask ^ cover] + cost for cover, _, cost in columns if cover & mask == cover
            )
        proposal = [[rng.randrange(-20, 21) for _ in range(n)]]
        complete, bound, winner, _ = pool.prove(proposal, rng.randrange(300))
        assert bound <= dp[allmask] * 65536
        assert (complete and bound == dp[allmask] * 65536) or (not complete and not winner)
        complete, bound, _, _ = pool.prove(proposal)
        assert complete and bound == dp[allmask] * 65536


@pytest.mark.parametrize("kind", ["sos", "indicator", "unknown"])
def test_non_algebraic_rows_refuse_before_carrier_scan_and_fingerprint(kind):
    from discopt.modeling import Model
    from discopt.solvers.partition_patterns import _fingerprint, attempt

    m = Model()
    x = [m.binary("x" + str(i)) for i in range(3)]
    t = m.continuous("t", lb=-float("inf"), ub=float("inf"))
    for i in range(3):
        m.subject_to(x[i] <= sum(x[j] for j in range(3) if j != i))
    m.subject_to(t >= 1)
    if kind == "sos":
        m.sos1(x[:2])
    elif kind == "indicator":
        m.if_then(x[0], [x[1] <= 0])
    else:
        m._constraints.append(object())
    m.minimize(t)
    with pytest.raises(Refusal, match="row side"):
        attempt(m, 10)
    with pytest.raises(Refusal, match="row side"):
        _fingerprint(m)


def test_sos_refusal_preserves_ordinary_solve_with_either_switch():
    import json
    import os
    import subprocess
    import sys

    script = r"""
import json
from discopt.modeling import Model
m = Model()
x = [m.binary('x' + str(i)) for i in range(3)]
t = m.continuous('t', lb=-float('inf'), ub=float('inf'))
for i in range(3):
    m.subject_to(x[i] <= sum(x[j] for j in range(3) if j != i))
m.subject_to(t >= 1)
m.sos1(x[:2])
m.minimize(t)
r = m.solve(time_limit=20, threads=1)
print(json.dumps(dict(status=r.status, objective=r.objective, bound=r.bound)))
"""
    records = []
    for switch in ("0", "1"):
        env = {
            **os.environ,
            "DISCOPT_PARTITION_PATTERNS": switch,
            "DISCOPT_FEATURE_MARKERS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
        }
        run = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=40,
        )
        records.append(json.loads(run.stdout.splitlines()[-1]))
        if switch == "1":
            assert "applicable=0 acted=0 seconds=" in run.stdout
            assert "reason=row side" in run.stdout
    assert records == [dict(status="optimal", objective=1.0, bound=1.0)] * 2


@pytest.mark.parametrize(
    "incumbent, seeded", [(None, True), (6.0, True), (5.0, True), (4.0, False)]
)
def test_seeding_compares_the_bound_with_the_trees_incumbent(monkeypatch, incumbent, seeded):
    import types

    import discopt.solvers.partition_patterns as feature
    from discopt.solvers import _publication as publication

    monkeypatch.setattr(feature, "_mapped_bound", lambda model, state: 5.0)
    model, _ = pair_model()
    use = feature._PartialBoundUse([])
    model.__dict__[feature._BINDING] = {"use": use}
    seeds = []
    tree = types.SimpleNamespace(
        incumbent=lambda: None if incumbent is None else (None, incumbent),
        seed_root_bound=seeds.append,
    )
    publication.open_feature_bounds(model)
    route = publication.open_solve_route()
    try:
        feature.seed_tree(tree, model)
    finally:
        publication.close_solve_route(route)
        publication.close_feature_bounds(model)
    assert seeds == ([5.0] if seeded else [])
    assert bool(use.seeds) == seeded


@pytest.fixture
def partial_partition(monkeypatch):
    from discopt.solvers import _publication as publication
    from discopt.solvers import partition_patterns as feature

    model, x = pair_model()
    monkeypatch.setattr(feature, "_SEARCH_LIMIT", 0)
    monkeypatch.setattr("discopt.debug._TLS.depth", 1, raising=False)
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    publication.open_feature_bounds(model)
    route = publication.open_solve_route()
    try:
        yield model, x
    finally:
        monkeypatch.setattr("discopt.debug._TLS.depth", 0)
        feature.abort((model,), {})
        publication.close_solve_route(route)
        publication.close_feature_bounds(model)


@pytest.mark.parametrize("problem", ["rounding", "precision"])
def test_partial_bound_refuses_unsupported_arithmetic(
    monkeypatch, capsys, partial_partition, problem
):
    from discopt.solvers import partition_patterns as feature

    model, _ = partial_partition
    if problem == "rounding":
        monkeypatch.setattr(
            "discopt.solvers._float_environment.standard_float_environment", lambda: False
        )
        reason = "floating-point environment"
    else:
        monkeypatch.setenv("JAX_ENABLE_X64", "0")
        reason = "evaluator is not binary64"
    assert feature.enter({"model": model, "time_limit": 20}) is None
    assert feature._BINDING not in model.__dict__
    output = capsys.readouterr().out
    assert "applicable=1 acted=0" in output
    assert f"reason={reason}" in output


@pytest.mark.parametrize("when", ["seed", "finish"])
def test_partition_rechecks_arithmetic_before_publication(monkeypatch, partial_partition, when):
    from types import SimpleNamespace

    from discopt.modeling.core import SolveResult
    from discopt.solvers import partition_patterns as feature

    model, _ = partial_partition
    assert feature.enter({"model": model, "time_limit": 20}) is None
    assert feature._BINDING in model.__dict__
    seeds = []
    tree = SimpleNamespace(incumbent=lambda: None, seed_root_bound=seeds.append)
    if when == "seed":
        monkeypatch.setenv("JAX_ENABLE_X64", "0")
    feature.seed_tree(tree, model)
    assert len(seeds) == int(when == "finish")
    monkeypatch.setenv("JAX_ENABLE_X64", "0")
    monkeypatch.setattr("discopt.debug._TLS.depth", 0)
    result = feature.finish(SolveResult(status="unknown"), (model,), {})
    assert not result.bound_valid


@pytest.mark.parametrize("nested_exit", ["finish", "abort"])
def test_nested_exit_keeps_the_outer_partial_bound(
    monkeypatch, capsys, partial_partition, nested_exit
):
    from discopt.modeling.core import SolveResult
    from discopt.solvers import partition_patterns as feature

    model, _ = partial_partition
    assert feature.enter({"model": model, "time_limit": 20}) is None
    assert feature._BINDING in model.__dict__
    if nested_exit == "finish":
        feature.finish(SolveResult(status="unknown"), (model,), {})
    else:
        feature.abort((model,), {})
    assert feature._BINDING in model.__dict__
    monkeypatch.setattr("discopt.debug._TLS.depth", 0)
    feature.finish(SolveResult(status="unknown"), (model,), {})
    assert feature._BINDING not in model.__dict__
    markers = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("[feature]")
    ]
    assert len(markers) == 1
    assert "name=partitionpatterns applicable=1 acted=0" in markers[0]


@pytest.mark.parametrize("refusal", ["rewrite", "incumbent"])
def test_a_later_unseeded_tree_prevents_partition_attachment(
    monkeypatch, capsys, partial_partition, refusal
):
    from types import SimpleNamespace

    from discopt.modeling.core import SolveResult
    from discopt.solvers import _publication as publication
    from discopt.solvers import partition_patterns as feature
    from discopt.transformations import get

    model, x = partial_partition
    model.minimize(7 - (x[0] + x[1]) ** 2)
    monkeypatch.setenv("DISCOPT_BINARY_QUADRATIC_MILP", "1")
    assert feature.enter({"model": model, "time_limit": 20}) is None
    assert feature._BINDING in model.__dict__
    seeds = []
    feature.seed_tree(SimpleNamespace(incumbent=lambda: None, seed_root_bound=seeds.append), model)
    assert len(seeds) == 1
    incumbent = None
    if refusal == "rewrite":
        lifted = get("binary.multilinear").apply(model)
        assert len(lifted._variables) > len(model._variables)
        publication.apply_lift(model, lifted)
    else:
        incumbent = (None, seeds[0] - 1)
    tree = SimpleNamespace(incumbent=lambda: incumbent, seed_root_bound=seeds.append)
    feature.seed_tree(tree, model)
    assert len(seeds) == 1
    monkeypatch.setattr("discopt.debug._TLS.depth", 0)
    result = feature.finish(SolveResult(status="unknown"), (model,), {})
    assert not result.bound_valid
    assert result.solver_stats["partitionpatterns/root_seeds"] == 1
    output = capsys.readouterr().out
    assert "applicable=1 acted=1" in output
    assert "reason=a tree was not seeded" in output


def test_binary_multilinear_dispatch_refuses_partition_seed(monkeypatch, capsys):
    from discopt import solver
    from discopt.solvers import partition_patterns as feature

    if not solver._PARTITION_PATTERNS:
        pytest.skip("requires the import-time feature switch")
    monkeypatch.setattr(feature, "_SEARCH_LIMIT", 0)
    monkeypatch.setattr(solver, "_lp_milp_backend", lambda: "native")
    monkeypatch.setenv("DISCOPT_BINARY_QUADRATIC_MILP", "1")
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    for enabled in (True, False):
        monkeypatch.setattr(solver, "_PARTITION_PATTERNS", enabled)
        model, x = pair_model()
        model.minimize(7 - (x[0] + x[1]) ** 2)
        result = model.solve(time_limit=20, max_nodes=10, threads=1)
        assert result.objective == 3
        assert not (result.solver_stats or {}).get("partitionpatterns/root_seeds")
        output = capsys.readouterr().out
        if enabled:
            assert "name=partitionpatterns applicable=1 acted=0" in output


def test_a_crossed_partition_seed_cannot_certify_the_polished_result(monkeypatch):
    import types

    import discopt.solvers.partition_patterns as feature
    from discopt.modeling.core import SolveResult
    from discopt.solvers import _publication as publication

    model, x = pair_model()
    model.minimize(7 + sum(x))
    monkeypatch.setattr(feature, "_SEARCH_LIMIT", 0)
    monkeypatch.setattr("discopt.debug._TLS.depth", 1, raising=False)
    publication.open_feature_bounds(model)
    try:
        route = publication.open_solve_route()
        try:
            assert feature.enter({"model": model, "time_limit": 20}) is None
            incumbent = None
            seeds = []
            tree = types.SimpleNamespace(incumbent=lambda: incumbent, seed_root_bound=seeds.append)
            feature.seed_tree(tree, model)
            assert len(seeds) == 1
            incumbent = (None, seeds[0] - 1)
        finally:
            publication.close_solve_route(route)
        monkeypatch.setattr("discopt.debug._TLS.depth", 0)
        result = feature.finish(
            SolveResult(status="feasible", objective=7, root_bound=seeds[0]), (model,), {}
        )
        # Only the old tree incumbent crossed. The feature must not attach its
        # floor, and the shared final check withdraws the dependent root bound.
        assert not result.bound_valid
        assert publication.check_feature_bounds(model, result) == ["partition-patterns"]
        assert result.root_bound is None
    finally:
        feature.abort((model,), {})
        publication.close_feature_bounds(model)


def test_a_saved_point_below_the_partial_bound_refuses_before_binding(monkeypatch):
    import discopt.modeling as dm
    import discopt.solver as solver
    import discopt.solvers.partition_patterns as feature

    if not solver._PARTITION_PATTERNS:
        pytest.skip("requires the import-time feature switch")
    m = dm.Model()
    x = [m.binary("x" + str(i)) for i in range(3)]
    m.subject_to(sum(x) == 1)
    m.minimize(x[0] + 2 * x[1] + 3 * x[2])
    first = m.solve(time_limit=20, threads=1, milp_backend="native", max_nodes=10)
    assert first.objective == 1
    monkeypatch.setattr(feature, "_SEARCH_LIMIT", 0)
    monkeypatch.setattr(feature, "transported_bound", lambda model, certificate: 1.5)
    again = m.solve(time_limit=20, threads=1, milp_backend="native", max_nodes=10)
    assert not (again.solver_stats or {}).get("partitionpatterns/root_seeds")
    assert again.bound is None or again.bound <= 1
