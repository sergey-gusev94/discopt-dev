"""Exact bound and matching proofs, checked against independent finite oracles."""

import math
import random
import subprocess
import sys
import time
from itertools import combinations, permutations

import discopt.modeling as dm
import pytest
from discopt.solvers.matching_certificate import _Budget, _matching, _parity, prove


def certificate(model):
    return prove(model, deadline=time.perf_counter() + 10)


def _determinant(a):
    """Fraction-free elimination, separate from matching expansion."""
    a = [row[:] for row in a]
    previous, sign = 1, 1
    for k in range(len(a) - 1):
        if a[k][k] == 0:
            pivot = next((i for i in range(k + 1, len(a)) if a[i][k]), None)
            if pivot is None:
                return 0
            a[k], a[pivot] = a[pivot], a[k]
            sign *= -1
        pivot = a[k][k]
        for i in range(k + 1, len(a)):
            for j in range(k + 1, len(a)):
                numerator = a[i][j] * pivot - a[i][k] * a[k][j]
                assert numerator % previous == 0
                a[i][j] = numerator // previous
        previous = pivot
    return sign * a[-1][-1]


def _permanent(a):
    dp = {0: 1}
    for row in a:
        following = {}
        for mask, count in dp.items():
            for j, x in enumerate(row):
                if x and not mask >> j & 1:
                    following[mask | 1 << j] = following.get(mask | 1 << j, 0) + count
        dp = following
    return dp.get((1 << len(a)) - 1, 0)


def test_sparse_cycle_kernel_exhaustively_proves_both_bound_tables():
    positions = [(i, j) for i in range(5) for j in range(5) if i != j]
    determinants, permanents = [], []
    total = 0
    for e in range(6):
        detmax = permmax = 0
        for edges in combinations(positions, e):
            a = [[int(i == j) for j in range(5)] for i in range(5)]
            for i, j in edges:
                a[i][j] = 1
            detmax = max(detmax, abs(_determinant(a)))
            permmax = max(permmax, _permanent(a))
            total += 1
        determinants.append(max([detmax, *determinants]))
        permanents.append(max([permmax, *permanents]))
    assert total == 21700
    assert determinants == [1, 1, 1, 2, 2, 3]
    assert permanents == [1, 1, 2, 2, 4, 4]


def test_resource_parity_matching_matches_exhaustive_column_assignments():
    rng = random.Random(2710)
    for r in range(2, 6):
        grid = [[1 << (i * r + j) for j in range(r)] for i in range(r)]
        for _ in range(60):
            a = [[rng.randrange(2) for _ in range(r)] for _ in range(r)]
            order = rng.sample(range(r), r)
            parity = rng.choice([None, 0, 1])
            unary = {
                grid[i][j]: {rng.randrange(2)}
                for i in range(r)
                for j in range(r)
                if rng.random() < 0.08
            }
            resources = []
            for _ in range(2):
                mask = sum(cell for row in grid for cell in row if rng.random() < 0.3)
                h = sum(cell for row in grid for cell in row if mask & cell and rng.randrange(2))
                lo = rng.randrange(r + 1)
                resources.append((mask, h, lo, lo + rng.randrange(r + 1)))

            def valid(p):
                values = {grid[i][j]: a[order[i]][p[j]] for i in range(r) for j in range(r)}
                return (
                    (parity is None or _parity(p) == parity)
                    and all(values[c] in allowed for c, allowed in unary.items())
                    and all(
                        lo <= sum(v ^ bool(h & c) for c, v in values.items() if mask & c) <= hi
                        for mask, h, lo, hi in resources
                    )
                )

            result = _matching(a, grid, order, parity, unary, resources, _Budget(math.inf))
            expected = any(valid(p) for p in permutations(range(r)))
            assert (result is not None) == expected
            assert result is None or valid(result)


def model(
    r=4,
    extra=3,
    *,
    complement=False,
    carrier=False,
    weighted=False,
    maximize=False,
    exact_count=False,
):
    m = dm.Model()
    rng = random.Random(112)
    variables = [m.binary(f"cell{j}") for j in rng.sample(range(r * r), r * r)]
    y = [
        [
            1 - variables[i * r + j]
            if complement and (i + 2 * j) % 3 == 0
            else variables[i * r + j]
            for j in range(r)
        ]
        for i in range(r)
    ]
    objective = 3
    for p in permutations(range(r)):
        term = 1
        for i in range(r):
            term *= y[i][p[i]]
        objective += (-1 if weighted else (-1 if _parity(p) else 1)) * term
    count = sum(v for row in y for v in row)
    m.subject_to(count == r + extra if exact_count else count <= r + extra)
    if carrier:
        z = m.continuous("carrier", lb=-100, ub=100)
        # Both senses exercise the oriented global bound and finite carrier box.
        m.subject_to(z >= objective)
        (m.maximize if maximize else m.minimize)(-z if maximize else z)
    else:
        (m.maximize if maximize else m.minimize)(-objective if maximize else objective)
    return m, y


@pytest.mark.parametrize(
    "r,extra", [(4, 0), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (5, 5), (6, 3)]
)
def test_determinant_attainment_all_small_kernel_cases(r, extra):
    m, _ = model(r, extra)
    answer = certificate(m)
    assert answer is not None
    assert answer[1] == 3 - (1, 1, 1, 2, 2, 3)[extra]
    assert answer[3] == "determinant"


@pytest.mark.parametrize(
    "complement,carrier,maximize",
    [(True, False, False), (True, True, False), (False, False, True), (True, True, True)],
)
def test_original_literal_identity_carrier_and_objective_orientation(complement, carrier, maximize):
    m, _ = model(complement=complement, carrier=carrier, maximize=maximize)
    answer = certificate(m)
    assert answer is not None
    assert answer[1] == 1


@pytest.mark.parametrize("extra", range(6))
def test_permanent_active_count_bound(extra):
    m, _ = model(extra=extra, weighted=True)
    answer = certificate(m)
    assert answer is not None
    assert answer[1] == 3 - (1, 1, 2, 2, 4, 4)[extra]
    assert answer[3] == "permanent"


def test_arbitrary_whole_permutation_coefficients_and_low_count():
    m, y = model(extra=2, weighted=True)
    # These two matchings differ by one two-cycle and can be active together.
    identity = math.prod(y[i][i] for i in range(4))
    swap = y[0][1] * y[1][0] * y[2][2] * y[3][3]
    m.minimize(m._objective.expression - 5 * identity - 3 * swap)
    answer = certificate(m)
    assert answer is not None and answer[1] == -7 and answer[3] == "permanent"
    m, _ = model(extra=-1, weighted=True, exact_count=True)
    answer = certificate(m)
    assert answer is not None and answer[1] == 3


def test_exact_count_padding_and_two_original_resources():
    m, y = model(r=5, extra=4, exact_count=True, complement=True, carrier=True)
    m.subject_to(y[0][0] == 0)
    m.subject_to(sum(y[1][j] for j in range(5)) == 2)
    m.subject_to(sum(y[2][j] for j in range(5)) >= 1)
    answer = certificate(m)
    assert answer is not None and answer[1] == 1
    point = answer[2]
    assert (
        sum(point[:-1][i] if (i // 5 + 2 * (i % 5)) % 3 else 1 - point[i] for i in range(25)) == 9
    )


def test_small_original_grid_oracle_with_resources():
    m, y = model(extra=3, carrier=True)
    m.subject_to(y[0][0] == 0)
    m.subject_to(y[1][0] + y[1][1] + y[1][2] + y[1][3] >= 1)
    answer = certificate(m)
    assert answer is not None
    expected = math.inf
    for k in range(8):
        for positions in combinations(range(16), k):
            if 0 in positions or not any(i in positions for i in range(4, 8)):
                continue
            a = [[int(i * 4 + j in positions) for j in range(4)] for i in range(4)]
            expected = min(expected, 3 + _determinant(a))
    assert answer[1] == expected


@pytest.mark.parametrize(
    "alter",
    [
        "lower_degree",
        "missing_term",
        "no_count",
        "wrong_count",
        "extra_row",
        "denominator",
        "foreign",
        "carrier_domain",
        "mixed_carrier_row",
    ],
)
def test_unsupported_or_unattained_source_declines(alter):
    m, y = model(carrier=alter in ("carrier_domain", "mixed_carrier_row"))
    if alter == "lower_degree":
        m.minimize(m._objective.expression + y[0][0])
    elif alter == "missing_term":
        m.minimize(m._objective.expression - y[0][0] * y[1][1] * y[2][2] * y[3][3])
    elif alter == "no_count":
        m._constraints.clear()
    elif alter == "wrong_count":
        m._constraints.clear()
        m.subject_to(sum(v for row in y for v in row) >= 7)
    elif alter == "extra_row":
        m.subject_to(sum(v for row in y for v in row) == 0)
    elif alter == "denominator":
        m.minimize(m._objective.expression + 0 / y[0][0])
    elif alter == "foreign":
        other = dm.Model().binary("foreign")
        m.minimize(m._objective.expression + other)
    elif alter == "carrier_domain":
        m._variables[-1].lb = 10
    elif alter == "mixed_carrier_row":
        m.subject_to(m._variables[-1] * y[0][0] <= 20)
    assert certificate(m) is None


def test_budget_and_shared_dag_decline_without_expansion():
    m, y = model()
    assert prove(m, deadline=time.perf_counter() - 1) is None
    expression = y[0][0] + y[0][1]
    for _ in range(40):
        expression = expression * expression
    m.minimize(expression)
    started = time.perf_counter()
    assert certificate(m) is None
    assert time.perf_counter() - started < 1


def test_public_route_and_off_lazy_import(monkeypatch):
    monkeypatch.setenv("DISCOPT_MATCHING_CERTIFICATE", "1")
    m, _ = model(r=5, carrier=True)
    result = m.solve(time_limit=60, threads=1)
    assert result.status == "optimal" and result.objective == result.bound == 1
    assert result.bound_source == "exact_search" and result.gap_certified and result.bound_valid
    assert result.solver_stats["matching_certificate/activated"] == 1
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os,sys; os.environ.pop('DISCOPT_MATCHING_CERTIFICATE',None); "
            "import discopt.modeling as dm; m=dm.Model(); x=m.binary('x');m.minimize(x);"
            "m.solve(deterministic=True,threads=1);"
            "assert 'discopt.solvers.matching_certificate' not in sys.modules",
        ],
        check=True,
    )


def test_explicit_route_and_callback_authority(monkeypatch):
    monkeypatch.setenv("DISCOPT_MATCHING_CERTIFICATE", "1")
    import discopt.solvers.matching_certificate as module

    def forbidden(*args, **kwargs):
        raise AssertionError("explicit route called exact feature")

    monkeypatch.setattr(module, "solve", forbidden)
    m, _ = model()
    with pytest.raises(ValueError):
        m.solve(branching_rule="invalid")
    m.solve(deterministic=True, max_nodes=0, nlp_bb=True, threads=1)


@pytest.mark.parametrize(
    "options",
    [
        {"nlp_solver": "ipopt"},
        {"subnlp_backend": "pounce"},
        {"presolve": False},
        {"ipopt_options": {}},
        {"pounce_options": {}},
        {"subnlp_options": {}},
        {"initial_solution": True},
        {"warm_start": True},
    ],
)
def test_custom_backend_options_retain_ordinary_route(monkeypatch, options):
    monkeypatch.setenv("DISCOPT_MATCHING_CERTIFICATE", "1")
    import discopt.solvers.matching_certificate as module

    def forbidden(*args, **kwargs):
        raise AssertionError("custom backend/options called exact feature")

    monkeypatch.setattr(module, "solve", forbidden)
    m = dm.Model()
    x = m.binary("x")
    m.minimize(x)
    if "initial_solution" in options:
        options = {"initial_solution": {x: 0.0}}
    if "warm_start" in options:
        with monkeypatch.context() as disabled:
            disabled.setenv("DISCOPT_MATCHING_CERTIFICATE", "0")
            previous = m.solve(deterministic=True, threads=1)
        options = {"warm_start": previous}
    result = m.solve(deterministic=True, threads=1, **options)
    assert result.status == "optimal" and result.objective == 0
