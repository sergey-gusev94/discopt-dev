"""Observable deep certificate, tolerance, final-check and lifecycle contracts."""

import inspect
import json
import math
import os
import pickle
import re
import subprocess
import sys
import time
import tracemalloc
from types import SimpleNamespace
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


@pytest.mark.parametrize(
    "value,reason",
    [
        (np.array([1.0]), "non-scalar literal"),
        (object(), "numeric literal"),
        (float("inf"), "nonfinite literal"),
        (2.0**-300, "numeric literal bit ceiling"),
    ],
)
def test_literal_refusal_guards(value, reason):
    with pytest.raises(Refuse, match=re.escape(reason)):
        feature._scalar_float(value)


def test_term_refusal_guards():
    m = Model()
    x = m.binary("x")
    vector = m.binary("v", shape=(2,))
    index = vector[0]
    index.index = 99
    refs = {(id(x), 0): 0, (id(vector), 0): 1, (id(vector), 1): 2}
    for expression, reason in [
        (vector, "non-scalar expression"),
        (index, "index range"),
        (feature.UnaryOp("sin", x), "unsupported scalar term"),
        (x * x * x, "term degree"),
        (2.0**-100 * x, "coefficient arithmetic range"),
    ]:
        with pytest.raises(Refuse, match=re.escape(reason)):
            list(feature.terms(expression, refs, feature.Budget(time.perf_counter() + 10)))
    with pytest.raises(Refuse, match="nonrepresentable combined coefficient"):
        feature._multiply(0.1, 0.1)
    b = feature.Budget(time.perf_counter() + 10)
    b.terms = 1_000_000
    with pytest.raises(Refuse, match="deep term ceiling"):
        list(feature.terms(x * x, refs, b))
    b.visits = 8_000_000
    with pytest.raises(Refuse, match="deep expression visits"):
        b.visit()
    b.work = 128_000_000
    with pytest.raises(Refuse, match="deep work or construction deadline"):
        b.charge()


@pytest.mark.parametrize(
    "change,reason",
    [
        (
            lambda a: a.__setitem__((0, 0), 0),
            "nonnegative quadratic with explicit diagonals required",
        ),
        (
            lambda a: a.__setitem__((0, 1), -0.25),
            "nonnegative quadratic with explicit diagonals required",
        ),
        (
            lambda a: a.__setitem__((0, 1), 0.25),
            "nonnegative quadratic with explicit diagonals required",
        ),
        (lambda a: a.__setitem__(([0, 1], [1, 0]), 2.0**100), "dyadic proposal range"),
        (lambda a: a.__setitem__(([0, 1], [1, 0]), 1e9 / feature.GRID), "integer arithmetic range"),
    ],
)
def test_matrix_header_guards(change, reason):
    a = np.array(matrix(), dtype=float)
    change(a)
    with pytest.raises(Refuse, match=re.escape(reason)):
        feature.recognize(a, [True] * len(a), feature.Budget(time.perf_counter() + 10))


def test_exact_factor_verification_is_independent_of_parent_search():
    k = np.rint(np.array(matrix(), dtype=float) * feature.GRID).astype(np.int32)
    with pytest.raises(Refuse, match="exact pedigree factor certificate"):
        feature._verify_factor(k, [()] * len(k), Q(1), feature.Budget(time.perf_counter() + 10))
    semidefinite = np.array([[4096, 0, 2048], [0, 4096, 2048], [2048, 2048, 2048]])
    with pytest.raises(Refuse, match="exact pedigree factor certificate"):
        feature._verify_factor(
            semidefinite, [(), (), (0, 1)], Q(1), feature.Budget(time.perf_counter() + 10)
        )


def test_lattice_and_perturbation_guards():
    a = np.array(matrix(), dtype=float)
    b = feature.Budget(time.perf_counter() + 10)
    b.pairs = 2_000_000
    with pytest.raises(Refuse, match="parent-pair ceiling"):
        feature.recognize(a, [True] * len(a), b)
    bad = a.copy()
    bad[0, 1] = bad[1, 0] = 0.125
    with pytest.raises(Refuse, match="no complete acyclic parent proposal"):
        feature.recognize(bad, [True] * len(bad), feature.Budget(time.perf_counter() + 10))
    parents = [(), ()] + [(0, i - 1) for i in range(2, 14)]
    with pytest.raises(Refuse, match="aggregate denominator ceiling"):
        feature._aggregate_weights(
            parents, list(range(14)), feature.Budget(time.perf_counter() + 10)
        )
    with pytest.raises(Refuse, match="perturbation arithmetic range"):
        feature.recognize(a * 2.0**-150, [True] * len(a), feature.Budget(time.perf_counter() + 10))
    a[0, 1] = a[1, 0] = 2.0**-200
    with pytest.raises(Refuse, match="perturbation denominator range"):
        feature.recognize(a, [True] * len(a), feature.Budget(time.perf_counter() + 10))


def test_acceptance_profile_and_arithmetic_guards(monkeypatch):
    from discopt.validation import feasibility

    a = np.array(matrix(), dtype=float)
    with pytest.raises(Refuse, match="evaluation arithmetic range"):
        feature._positive_sum_upper([float("inf")])
    with pytest.raises(Refuse, match="evaluator operation count"):
        feature.acceptance_charge(a, [True] * len(a), 2**48, Q(3))
    with pytest.raises(Refuse, match="deep affine integer grid"):
        feature._affine_guard({(0,): Q(1, 2)}, Q(1), "<=", [True], 1)
    monkeypatch.setattr(feasibility, "INT_TOL", 1e-4)
    with pytest.raises(Refuse, match="unsupported declared acceptance profile"):
        feature.acceptance_charge(a, [True] * len(a), 10, Q(3))


@pytest.mark.parametrize(
    "case,reason",
    [
        ("type", "deep model type"),
        ("variable", "deep variable type"),
        ("state", "deep unsupported model state"),
        ("objective", "deep objective required"),
        ("nonlinear_objective", "deep linear objective required"),
        ("row", "deep scalar algebraic rows required"),
        ("second_quadratic", "one quadratic upper row required"),
        ("mixed_quadratic", "pure quadratic row required"),
        ("no_quadratic", "deep quadratic row required"),
    ],
)
def test_model_refusal_guards(case, reason):
    m, _ = model()
    if case == "type":
        m = object()
    elif case == "variable":
        m._variables[0] = object()
    elif case == "state":
        m._complementarities = [object()]
    elif case == "objective":
        m._objective = None
    elif case == "nonlinear_objective":
        m.minimize(m._variables[2] ** 2)
    elif case == "row":
        m._constraints[0].rhs = np.array([3.0])
    elif case == "second_quadratic":
        m._constraints.append(m._constraints[0])
    elif case == "mixed_quadratic":
        m._constraints[0].body += m._variables[2]
    elif case == "no_quadratic":
        m._constraints.pop(0)
    with pytest.raises(Refuse, match=re.escape(reason)):
        feature.plan(m, time.perf_counter() + 10)


def test_variable_and_factor_storage_guards(monkeypatch):
    m, _ = model()
    monkeypatch.setattr(feature, "MAX_BYTES", feature.TRAVERSAL_RESERVE + 23)
    with pytest.raises(Refuse, match="deep variable/storage ceiling"):
        feature.plan(m, time.perf_counter() + 10)
    with pytest.raises(Refuse, match="deep staged storage"):
        feature.recognize(
            np.array(matrix(), dtype=float), [True] * 7, feature.Budget(time.perf_counter() + 10)
        )


@pytest.mark.parametrize(
    "case,reason",
    [
        ("version", "uncertified HiGHS cutoff adapter version"),
        ("options", "deep LP options"),
        ("nonzeros", "deep row/nonzero ceiling"),
        ("coefficient", "deep LP row export"),
        ("row", "deep LP row"),
    ],
)
def test_private_backend_refusal_guards(monkeypatch, case, reason):
    import highspy

    selected = [False, False, True, False, False, True, True]
    f = feature.recognize(
        np.array(matrix(), dtype=float), selected, feature.Budget(time.perf_counter() + 10)
    )
    if case == "version":
        monkeypatch.setattr(highspy.Highs, "version", lambda self: "0")
    elif case == "options":
        monkeypatch.setattr(
            highspy.Highs, "setOptionValue", lambda *args: highspy.HighsStatus.kError
        )
    elif case == "nonzeros":
        monkeypatch.setattr(feature, "MAX_NONZEROS", 0)
    elif case == "coefficient":
        f.diagonal = [Q(1, 3)] * len(f.diagonal)
    elif case == "row":
        monkeypatch.setattr(highspy.Highs, "addRow", lambda *args: highspy.HighsStatus.kError)
    with pytest.raises(Refuse, match=re.escape(reason)):
        feature.separate(f, selected, {}, [], Q(3), feature.Budget(time.perf_counter() + 10))


def test_integer_pricing_lattice_and_clock_backstop():
    m, selected = model()
    started = time.perf_counter()
    p = feature.plan(m, started + 600)
    assert 100 < p.deep_budget.deadline - time.perf_counter() <= feature.CLOCK_BACKSTOP
    for k in p.deep_pricing.y:
        p.deep_pricing.factor.denominators[k] = 3
    with pytest.raises(Refuse, match="integer pricing lattice"):
        feature.price_point(p, [int(s) for s in selected], time.perf_counter() + 10)


def test_legacy_incidence_fixes_are_gated_by_deep(monkeypatch):
    foreign = Model().binary("foreign")
    monkeypatch.setattr(_pedigree_features, "DEEP", False)
    with pytest.raises(KeyError):
        feature.legacy.coordinate({}, foreign, 0)
    monkeypatch.setattr(_pedigree_features, "DEEP", True)
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP", "1")
    with pytest.raises(Refuse, match="missing variable incidence"):
        feature.legacy.coordinate({}, foreign, 0)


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
    with pytest.raises(Refuse, match="affine acceptance margin|evaluation weight range"):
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


@pytest.mark.parametrize("publish", [False, True])
def test_acted_marker_requires_a_published_result(monkeypatch, publish):
    monkeypatch.setattr(_pedigree_features, "LEGACY", False)
    monkeypatch.setattr(_pedigree_features, "DEEP", True)
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP", "1")
    m, _ = model()
    result = SimpleNamespace(solver_stats={})

    def attempt(*args):
        if publish:
            return result
        raise Refuse("admitted final-check refusal")

    def ordinary(model, time_limit=17):
        pass

    markers = []
    monkeypatch.setattr(feature.legacy, "attempt", attempt)
    monkeypatch.setattr(feature, "_marker", lambda a, b, t: markers.append((a, b)))
    args, kwargs = (m,), {"time_limit": 17}
    returned, next_args, next_kwargs = feature.prepare(inspect.signature(ordinary), args, kwargs)
    assert markers == [(True, publish)]
    assert next_args is args
    if publish:
        assert returned is result and next_kwargs is kwargs
    else:
        assert returned is None and 0 < next_kwargs["time_limit"] < 17
        assert kwargs == {"time_limit": 17}


@pytest.mark.parametrize("deep", [False, True])
def test_recentred_twin_refuses_pedigree_entry(monkeypatch, deep):
    from discopt.solvers._publication import recentred_inner
    from test_pedigree_lifting import family

    monkeypatch.setattr(_pedigree_features, "LEGACY", not deep)
    monkeypatch.setattr(_pedigree_features, "DEEP", deep)
    monkeypatch.setenv("DISCOPT_PEDIGREE_LIFTING", "1")
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP", "1")
    m = model()[0] if deep else family()

    def ordinary(model, time_limit=17):
        pass

    result = SimpleNamespace(solver_stats={})
    monkeypatch.setattr(feature.legacy, "attempt", lambda *args: result)
    signature = inspect.signature(ordinary)
    args, kwargs = (m,), {"time_limit": 17}
    assert feature.prepare(signature, args, kwargs)[0] is result

    def check_refusal():
        returned, next_args, next_kwargs = feature.prepare(signature, args, kwargs)
        assert returned is None
        assert next_args is args and next_kwargs is kwargs

    with recentred_inner():
        check_refusal()
    m._recentre_inner = True
    check_refusal()


def test_domain_refusal_does_not_charge_shared_setup(monkeypatch):
    import builtins

    monkeypatch.setattr(_pedigree_features, "LEGACY", True)
    monkeypatch.setattr(_pedigree_features, "DEEP", True)
    monkeypatch.setenv("DISCOPT_PEDIGREE_LIFTING", "1")
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP", "1")
    m = Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    original_import = builtins.__import__

    def checked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "binary_multilinear_reform" and globals.get("__name__") == feature.__name__:
            pytest.fail("domain refusal imported shared ordinary-solve setup")
        return original_import(name, globals, locals, fromlist, level)

    def ordinary(model, time_limit=17):
        pass

    markers = []
    monkeypatch.setattr(builtins, "__import__", checked_import)
    monkeypatch.setattr(feature, "_marker", lambda a, b, t: markers.append((a, b)))
    args, kwargs = (m,), {"time_limit": 17}
    result, next_args, next_kwargs = feature.prepare(inspect.signature(ordinary), args, kwargs)
    assert result is None and next_args is args and next_kwargs is kwargs
    assert kwargs == {"time_limit": 17} and markers == [(False, False)]


def test_original_final_point_and_returned_interval():
    m, _ = model()
    p = feature.plan(m, time.perf_counter() + 10)
    r = [0, 0, 0, 0, 0, 0, 1]
    raw = r + [0.0] * (len(p.lower) - p.n) + [-7.0]
    point, objective, lower, error, allowance = final_check(p, raw, -7.0, -7.0, 1e-6)
    assert list(point) == r and objective == -7 and lower < objective
    # The cutoff allowance, plus the accepted-point payment (pedigree_lifting.paid).
    assert objective - lower - allowance < Q(2, 10**6)
    assert 0 < allowance < Q(1, 10**3)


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


@pytest.mark.parametrize("best_checked", [False, True])
def test_checked_gap_stop_with_best_checked_matches_the_return_test(best_checked):
    from discopt._relax.pedigree_lifting import paid_gap_closed

    m, _ = model()
    p = feature.plan(m, time.perf_counter() + 10)
    if best_checked:
        p.deep_carry = feature.BestChecked()

    # The payment here is about 1.6e-4, 2.3e-5 of the objective. Both duals
    # close the unpaid gap at 4e-5; only the second closes the paid gap.
    options = {"gap_tolerance": 4e-5, "abs_gap_tolerance": 0.0}
    raw = unit(p, 6, -7.0)
    for dual in (-7.0002, -7.00005):
        h = SimpleNamespace(cbMipImprovingSolution=Channel(), cbMipInterrupt=Channel())
        feature.install_checked_gap_stop(h, p, options, 1e-6)
        stopped = []
        h.cbMipImprovingSolution.fn(event(raw, -7.0, dual, stopped))
        _, z, lower, _, _ = final_check(p, raw, -7.0, dual, 1e-6)
        closed = paid_gap_closed(z, lower, options)
        assert closed == (dual == -7.00005)
        assert bool(stopped) == (closed if best_checked else True)


class Channel:
    def subscribe(self, fn):
        self.fn = fn


def unit(p, i, value):
    """A backend incumbent: original binary i at 1, reporting value."""
    return [float(j == i) for j in range(p.n)] + [0.0] * (len(p.lower) - p.n) + [value]


def event(raw, primal, dual, stopped):
    return SimpleNamespace(
        data_out=SimpleNamespace(mip_solution=raw, mip_primal_bound=primal, mip_dual_bound=dual),
        interrupt=lambda: stopped.append(True),
    )


# With side 1.3 the original binary 5 (objective -6) passes the quadratic row
# and binary 6 (objective -7) fails it: a checked point and a better failing
# one, as on pedigree_sim2000.
CHECKED, FAILING = 5, 6
REAL_STOP = feature.install_checked_gap_stop


def scripted(monkeypatch, p, rounds):
    """Run attempt() on scripted HiGHS rounds, without solving.

    Each round fires its improving incumbents through the real stop callback
    and then ends with its final values. Returns the stop events per round.
    """
    import highspy

    script, current, stops = iter(rounds), {}, []

    def install(h, p, options, g):
        current.clear()
        current.update(next(script))
        stops.append([])
        fake = SimpleNamespace(cbMipImprovingSolution=Channel(), cbMipInterrupt=Channel())
        REAL_STOP(fake, p, options, g)
        for raw, primal, dual in current.get("events", ()):
            fake.cbMipImprovingSolution.fn(event(raw, primal, dual, stops[-1]))

    def info(self):
        status = highspy.SolutionStatus.kSolutionStatusFeasible
        if current.get("raw") is None:
            status = highspy.SolutionStatus.kSolutionStatusNone
        return SimpleNamespace(
            primal_solution_status=status,
            objective_function_value=current.get("reported", math.inf),
            mip_dual_bound=current.get("dual", -math.inf),
            mip_node_count=7,
        )

    monkeypatch.setattr(feature, "install_checked_gap_stop", install)
    monkeypatch.setattr(highspy.Highs, "run", lambda self: highspy.HighsStatus.kOk)
    monkeypatch.setattr(
        highspy.Highs, "getModelStatus", lambda self: highspy.HighsModelStatus.kOptimal
    )
    monkeypatch.setattr(highspy.Highs, "getInfo", info)
    monkeypatch.setattr(
        highspy.Highs, "getSolution", lambda self: SimpleNamespace(col_value=current.get("raw"))
    )
    return stops


def backend_value(p, raw, reported, dual):
    from discopt._relax.pedigree_lifting import backend_incumbent, incumbent_objective

    return incumbent_objective(p, backend_incumbent(p, raw, reported, dual), reported)


def expected_bound(p, raw, reported, dual, g):
    from discopt._relax.pedigree_lifting import backend_bound, up

    z, error = backend_value(p, raw, reported, dual)
    return -up(-backend_bound(p, z, error, dual, g)[0])


def test_best_checked_stop_tests_the_paid_gap_of_the_carried_point():
    from discopt._relax.pedigree_lifting import backend_bound, paid_gap_closed

    m, _ = model(side=1.3)
    p = feature.plan(m, time.perf_counter() + 10)
    options = {"gap_tolerance": 0.15, "abs_gap_tolerance": 1e-6}
    checked, failing = unit(p, CHECKED, -6.0), unit(p, FAILING, -7.0)
    for dual, closes in ((-7.0, True), (-7.5, False)):
        z, error = backend_value(p, failing, -7.0, dual)
        assert paid_gap_closed(-6, backend_bound(p, z, error, dual, 1e-6)[0], options) == closes
        for best_checked in (False, True):
            p.deep_carry = feature.BestChecked() if best_checked else None
            h = SimpleNamespace(cbMipImprovingSolution=Channel(), cbMipInterrupt=Channel())
            feature.install_checked_gap_stop(h, p, options, 1e-6)
            stopped = []
            h.cbMipImprovingSolution.fn(event(checked, -6.0, -math.inf, stopped))
            assert not stopped  # no backend dual yet
            h.cbMipImprovingSolution.fn(event(failing, -7.0, dual, stopped))
            h.cbMipInterrupt.fn(event(failing, -7.0, dual, stopped))
            # Off, the failing incumbent clears the cached point.
            assert bool(stopped) == (best_checked and closes)


def test_best_checked_publishes_the_carried_point_with_the_failing_rounds_bound(monkeypatch):
    m, _ = model(side=1.3)
    p = feature.plan(m, time.perf_counter() + 10)
    p.deep_carry = feature.BestChecked()
    failing = unit(p, FAILING, -7.0)
    stops = scripted(
        monkeypatch,
        p,
        [
            {
                "events": [(unit(p, CHECKED, -6.0), -6.0, -math.inf)],
                "raw": failing,
                "reported": -7.0,
                "dual": -7.0,
            }
        ],
    )
    options = {"gap_tolerance": 0.15, "abs_gap_tolerance": 1e-6}
    result = feature.legacy.attempt(m, p, options, time.perf_counter() + 10)
    g = result.solver_stats["pedigree/g"]
    assert result.status == "optimal" and result.termination == "gap"
    assert result.objective == -6 and result.x["original_5"] == 1
    assert result.bound == expected_bound(p, failing, -7.0, -7.0, g)
    assert stops == [[]]  # the improving point had no backend dual yet


def deep_prepare(monkeypatch, p, m, gap, priced=False, limit=17):
    """prepare() on the plan p, pricing every failing point as priced.

    priced may also be a function of the plan that prices or raises."""
    monkeypatch.setattr(_pedigree_features, "LEGACY", False)
    monkeypatch.setattr(_pedigree_features, "DEEP", True)
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP", "1")
    monkeypatch.setattr(feature, "plan", lambda model, deadline: p)
    points = []

    def price(p, point, deadline):
        points.append(list(point))
        return priced(p) if callable(priced) else priced

    monkeypatch.setattr(feature, "price_point", price)

    def ordinary(model, time_limit=limit, gap_tolerance=gap, abs_gap_tolerance=None):
        pass

    result = feature.prepare(inspect.signature(ordinary), (m,), {})[0]
    return result, points


@pytest.mark.parametrize("second", [None, "no incumbent"])
def test_best_checked_carries_the_pair_when_a_later_round_is_unfinished(monkeypatch, second):
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP_BEST_CHECKED", "1")
    m, _ = model(side=1.3)
    p = feature.plan(m, time.perf_counter() + 10)
    failing = unit(p, FAILING, -7.0)
    first = {
        "events": [(unit(p, CHECKED, -6.0), -6.0, -math.inf)],
        "raw": failing,
        "reported": -7.0,
        "dual": -7.0,
    }
    # None: pricing fails after the first round; otherwise a second round
    # ends without a backend incumbent.
    scripted(monkeypatch, p, [first] if second is None else [first, {}])
    result, points = deep_prepare(monkeypatch, p, m, 0.1, priced=second is not None)
    assert points == [[0, 0, 0, 0, 0, 0, 1]]
    g = result.solver_stats["pedigree/g"]
    assert result.status == "feasible" and result.termination == "unresolved"
    assert result.objective == -6 and result.x["original_5"] == 1
    assert result.bound == expected_bound(p, failing, -7.0, -7.0, g)
    assert result.solver_stats["pedigree-deep/mip_rounds"] == (1 if second is None else 2)


@pytest.mark.parametrize("best_checked", ["0", "1"])
def test_best_checked_without_a_checked_point_prices_and_refuses_as_main(monkeypatch, best_checked):
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP_BEST_CHECKED", best_checked)
    m, _ = model(side=1.3)
    p, q = (feature.plan(m, time.perf_counter() + 10) for _ in range(2))
    failing = {"raw": unit(p, FAILING, -7.0), "reported": -7.0, "dual": -7.0}
    scripted(monkeypatch, p, [failing])
    result, points = deep_prepare(monkeypatch, p, m, 0.15)
    assert result is None and points == [[0, 0, 0, 0, 0, 0, 1]]
    passing = {"raw": unit(q, CHECKED, -6.0), "reported": -6.0, "dual": -7.0}
    scripted(monkeypatch, q, [failing, passing])
    result, points = deep_prepare(monkeypatch, q, m, 0.15, priced=True)
    assert points == [[0, 0, 0, 0, 0, 0, 1]]
    assert result.status == "optimal" and result.objective == -6


def test_best_checked_refuses_a_bad_final_readback(monkeypatch):
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP_BEST_CHECKED", "1")
    m, _ = model(side=1.3)
    p = feature.plan(m, time.perf_counter() + 10)
    rounds = [
        {
            "events": [(unit(p, CHECKED, -6.0), -6.0, -math.inf)],
            "raw": unit(p, FAILING, -7.0),
            "reported": -7.5,
            "dual": -8.0,
        }
    ]
    scripted(monkeypatch, p, rounds)
    result, points = deep_prepare(monkeypatch, p, m, 0.15, priced=True)
    assert result is None and points == []
    assert p.deep_carry.point[0] == -6  # refused although a checked pair exists


def test_best_checked_carries_the_pair_past_the_deadline(monkeypatch):
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP_BEST_CHECKED", "1")
    m, _ = model(side=1.3)
    p = feature.plan(m, time.perf_counter() + 10)
    failing = unit(p, FAILING, -7.0)
    first = {
        "events": [(unit(p, CHECKED, -6.0), -6.0, -math.inf)],
        "raw": failing,
        "reported": -7.0,
        "dual": -7.0,
    }
    scripted(monkeypatch, p, [first])

    def late(p):
        # Pricing reaches the deep deadline, as the real budget charge does.
        while time.perf_counter() <= p.deep_budget.deadline:
            time.sleep(0.01)
        p.deep_budget.charge()

    result, points = deep_prepare(monkeypatch, p, m, 0.1, priced=late, limit=0.2)
    g = result.solver_stats["pedigree/g"]
    assert result.status == "feasible" and result.termination == "time_limit"
    assert result.objective == -6 and result.x["original_5"] == 1
    assert result.bound == expected_bound(p, failing, -7.0, -7.0, g)


def test_best_checked_publishes_a_point_offered_in_a_later_round(monkeypatch):
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP_BEST_CHECKED", "1")
    m, _ = model(side=1.3)
    p = feature.plan(m, time.perf_counter() + 10)
    failing = unit(p, FAILING, -7.0)
    # Round 1 has no checked point and is priced. In round 2 the callback
    # offers the checked point; round 1's larger bound closes the gap.
    rounds = [
        {"raw": failing, "reported": -7.0, "dual": -7.0},
        {
            "events": [(unit(p, CHECKED, -6.0), -6.0, -math.inf)],
            "raw": failing,
            "reported": -7.0,
            "dual": -7.5,
        },
    ]
    scripted(monkeypatch, p, rounds)
    result, points = deep_prepare(monkeypatch, p, m, 0.15, priced=True)
    g = result.solver_stats["pedigree/g"]
    assert points == [[0, 0, 0, 0, 0, 0, 1]]
    assert result.status == "optimal" and result.termination == "gap"
    assert result.objective == -6 and result.x["original_5"] == 1
    assert result.bound == expected_bound(p, failing, -7.0, -7.0, g)
    assert result.solver_stats["pedigree-deep/mip_rounds"] == 2


@pytest.mark.parametrize("checked", [False, True])
def test_best_checked_final_point_failing_an_affine_row(monkeypatch, checked):
    # The switch is on by default: with it unset the kept pair is published.
    monkeypatch.delenv("DISCOPT_PEDIGREE_DEEP_BEST_CHECKED", raising=False)
    m, _ = model(side=1.3)
    p = feature.plan(m, time.perf_counter() + 10)
    # Binaries 5 and 6 both at 1 fail the assignment row sum == 1.
    both = [float(j in (CHECKED, FAILING)) for j in range(p.n)]
    both += [0.0] * (len(p.lower) - p.n) + [-13.0]
    rounds = [{"raw": both, "reported": -13.0, "dual": -14.0}]
    if checked:
        rounds[0]["events"] = [(unit(p, CHECKED, -6.0), -6.0, -math.inf)]
    scripted(monkeypatch, p, rounds)
    result, points = deep_prepare(monkeypatch, p, m, 0.15, priced=True)
    assert points == []  # nothing to price
    if not checked:
        assert result is None  # refused, as on main
        return
    g = result.solver_stats["pedigree/g"]
    assert result.status == "feasible" and result.termination == "unresolved"
    assert result.objective == -6 and result.x["original_5"] == 1
    assert result.bound == expected_bound(p, both, -13.0, -14.0, g)


def test_failing_quadratic_row_prices_before_the_readback_size_guard(monkeypatch):
    # Switch off: main's order, the row check before the exact discrepancy.
    monkeypatch.setenv("DISCOPT_PEDIGREE_DEEP_BEST_CHECKED", "0")
    m, _ = model(side=1.3)
    p = feature.plan(m, time.perf_counter() + 10)
    tiny = 2.0**-300  # passes the readback guards; its exact value is too large
    failing = unit(p, FAILING, tiny)
    with pytest.raises(feature.PointRefusal):
        final_check(p, failing, tiny, 0.0, 1e-6)
    scripted(monkeypatch, p, [{"raw": failing, "reported": tiny, "dual": 0.0}])
    result, points = deep_prepare(monkeypatch, p, m, 0.15)
    assert result is None and points == [[0, 0, 0, 0, 0, 0, 1]]  # priced


def test_best_checked_bound_above_the_carried_point_is_a_contract_failure(monkeypatch):
    m, _ = model(side=1.3)
    p = feature.plan(m, time.perf_counter() + 10)
    p.deep_carry = feature.BestChecked()
    # The final point (objective -3) passes; its round's bound -5 lies above
    # the carried point -6.
    rounds = [
        {
            "events": [(unit(p, CHECKED, -6.0), -6.0, -math.inf)],
            "raw": unit(p, 2, -3.0),
            "reported": -3.0,
            "dual": -5.0,
        }
    ]
    scripted(monkeypatch, p, rounds)
    options = {"gap_tolerance": 0.15, "abs_gap_tolerance": 1e-6}
    with pytest.raises(Refuse, match="contract failure: paid bound above the checked incumbent"):
        feature.legacy.attempt(m, p, options, time.perf_counter() + 10)


def test_startup_availability_and_ordinary_frame_fingerprint():
    from discopt.solver import _stack_chunks_thrash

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
    # Polar-pair's switches add no wrapper, so the pinned fingerprint holds with them on.
    env = dict(os.environ, DISCOPT_PEDIGREE_LIFTING="0", DISCOPT_PEDIGREE_DEEP="0",
               DISCOPT_POLAR_PAIR_CONES="1", DISCOPT_POLAR_SHARING="1",
               DISCOPT_POLAR_PAIR_PERSPECTIVE="1")
    env.pop("DISCOPT_COMPOSITE_ENVELOPES", None)
    off = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env, text=True))
    assert not off["step"]  # late lazy solver import cannot enable a startup-off feature
    env["DISCOPT_PEDIGREE_DEEP"] = "1"
    on = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env, text=True))
    assert on["step"] and on["frames"] == off["frames"]
    # Current-main CPython 3.12 footprint, including its default-on wrappers.
    # The extension may not change ordinary frames in either switch mode.
    assert [(r[0], r[1], len(r[3]), len(r[4])) for r in on["frames"]] == [
        (4, 5, 0, 1),
        (4, 6, 0, 3),
        (13, 8, 0, 1),
        (144, 12, 20, 0),
        (4, 6, 0, 3),
        (13, 8, 0, 1),
        (4, 6, 0, 1),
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
        *([(2, 5, 0, 1)] if _stack_chunks_thrash() else []),
        (995, 22, 58, 0),
        (33, 7, 0, 1),
        (0, 0, 0, 0),
    ]


def test_main_legacy_and_deep_defaults():
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("DISCOPT_PEDIGREE_LIFTING", "DISCOPT_PEDIGREE_DEEP")
    }
    code = """
import json,os,discopt
from discopt import _pedigree_features as flags
os.environ["DISCOPT_PEDIGREE_DEEP"]="1"
from discopt import solver
print(json.dumps([flags.LEGACY,flags.DEEP,solver._pedigree_step is not None]))
"""
    assert json.loads(
        subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    ) == [True, True, True]


def test_deep_entry_leaves_an_invalid_gap_tolerance_to_the_host():
    m, _ = model()
    with pytest.raises(ValueError):
        m.solve(time_limit=10, gap_tolerance=float("inf"), abs_gap_tolerance=0)


def test_underflow_scaled_by_later_constants_is_paid():
    from discopt._relax.pedigree_lifting import paid

    # The deep fixture with x2 = x6 and x2 + x5 = 1. Evaluated inner first,
    # x6*2^-1020*2^-3 is subnormal (flushed to zero by the JAX evaluator) and
    # the later 2^1023 restores the scale, so (x2, x6) = (1, 1) evaluates to
    # -1.5 although its value is -0.5; the optimum is -1.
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
    m.subject_to(q <= 5.0)
    m.subject_to(x[2] - x[6] == 0)
    m.subject_to(x[2] + x[5] == 1)
    t = x[6]
    for e in [-170] * 6 + [-3] + [170] * 6 + [3]:
        t = t * 2.0**e
    m.minimize(-1.5 * x[2] - x[5] + t)
    # Refusing (the scaling bound overflows binary64) or paying both satisfy
    # the contract.
    try:
        p = feature.plan(m, time.perf_counter() + 10)
    except Refuse:
        return
    value, _ = paid(p, Q(-1))
    assert value <= Q(-3, 2)


def test_affine_row_underflow_refuses():
    # T + x5 == 0 with T = x2 scaled down past 2^-1022 and back: evaluated
    # inner first, a flush-to-zero evaluator loses x2 and accepts x2 = 1.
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
    m.subject_to(q <= 5.0)
    t = x[2]
    for e in [-170] * 6 + [-3] + [170] * 6 + [3]:
        t = t * 2.0**e
    m.subject_to(t + x[5] == 0)
    m.minimize(-1 - x[2])
    with pytest.raises(Refuse, match="affine acceptance margin|evaluation weight range"):
        feature.plan(m, time.perf_counter() + 10)


def test_quadratic_row_underflow_is_paid():
    # The unit diagonal x2**2 scaled down past 2^-1022 and back: a
    # flush-to-zero evaluator accepts x2 = 1 in q <= 0.5 at objective -2.
    a = matrix()
    m = Model()
    selected = [False, False, True, False, False, True, True]
    x = [
        m.binary(f"original_{i}") if s else m.continuous(f"original_{i}", lb=0, ub=0)
        for i, s in enumerate(selected)
    ]
    square = x[2] ** 2
    for e in [-170] * 6 + [-3] + [170] * 6 + [3]:
        square = square * 2.0**e
    # Scaled by 2^-5 so that the scaling bound stays finite.
    s = 2.0**-5
    q = square * float(a[2][2]) * s
    q += sum(float(a[i][i]) * s * x[i] ** 2 for i in range(len(x)) if i != 2)
    q += sum(
        float(2 * a[i][j]) * s * x[i] * x[j]
        for i in range(len(x))
        for j in range(i + 1, len(x))
        if a[i][j]
    )
    m.subject_to(q <= 0.5 * s)
    m.minimize(-1 - x[2])
    p = feature.plan(m, time.perf_counter() + 10)
    # The 2^-1022 loss is scaled back by 2^1023 (times 2^-5): the charge is
    # at least 2^-2 in the scaled row's units.
    assert p.deep_gamma >= Q(1, 4)
