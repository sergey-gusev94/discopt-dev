"""Integer-valid floor, exact native carrier, and unchanged refusal contracts."""

import itertools
import math
import time
from fractions import Fraction as F

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.onehot_floor import _Budget, _Refuse, add_floor
from discopt._relax.spatial_producer import build_spatial_kernel_spec

FLAG = "DISCOPT_ONEHOT_TRANSPORT_FLOOR"


def model(capacity=True, permutation=False):
    m = dm.Model("arbitrary-name")
    keys = list(itertools.product(range(3), range(3)))
    if permutation:
        keys = keys[::-1]
    x = {key: m.integer("renamed" + str(i), lb=0, ub=1) for i, key in enumerate(keys)}
    for g in range(3):
        m.subject_to(sum(x[g, k] for k in range(3)) == 1)
    if capacity:
        for k in range(3):
            m.subject_to(sum(x[g, k] for g in range(3)) <= 1)
    m.minimize(
        sum(
            (1 + abs(i - j)) * x[g, i] * x[h, j]
            for g in range(3)
            for h in range(g + 1, 3)
            for i in range(3)
            for j in range(3)
        )
    )
    return m


def spec(m, monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    s = build_spatial_kernel_spec(m)
    assert s is not None
    return s


def test_integer_floor_is_valid_for_all_original_labelings_and_permutations(monkeypatch):
    for permutation in (False, True):
        m = model(permutation=permutation)
        s = spec(m, monkeypatch)
        out = add_floor(m, s)
        assert out["meta_onehot_block_floor"] == "3"
        assert out["meta_onehot_floor"] == 5
        assert all(
            3 + sum(abs(a - b) for a, b in itertools.combinations(labels, 2)) >= 5
            for labels in itertools.permutations(range(3))
        )
        assert len(out["fixed_rhs"]) == len(s["fixed_rhs"]) + 1
        assert out["fixed_rhs"][-1] == -5
        assert "meta_onehot_floor" not in s
        out["fixed_rhs"][0] = 12345
        assert s["fixed_rhs"][0] != 12345


def test_capacity_removal_and_change_are_recomputed_without_cache(monkeypatch):
    m = model()
    s = spec(m, monkeypatch)
    assert add_floor(m, s)["meta_onehot_floor"] == 5
    m._constraints = m._constraints[:3]
    assert add_floor(m, s)["meta_onehot_floor"] == 3
    m = model()
    s = spec(m, monkeypatch)
    for r in m._constraints[3:]:
        r.rhs = 1
    assert add_floor(m, s)["meta_onehot_floor"] == 4


@pytest.mark.parametrize(
    "mutation",
    ["constant", "unary", "coefficient", "continuous", "overlap", "unknown", "foreign", "builder"],
)
def test_unsupported_or_mutated_source_refuses_without_publishing(mutation, monkeypatch):
    m = model()
    s = spec(m, monkeypatch)
    v = m._variables[0]
    if mutation == "constant":
        m.minimize(m._objective.expression + 1)
    elif mutation == "unary":
        m.minimize(m._objective.expression + v)
    elif mutation == "coefficient":
        m.minimize(m._objective.expression + v * m._variables[3])
    elif mutation == "continuous":
        v.var_type = dm.VarType.CONTINUOUS
    elif mutation == "overlap":
        m.subject_to(v + m._variables[3] == 1)
    elif mutation == "unknown":
        m.minimize(dm.exp(v))
    elif mutation == "foreign":
        m.minimize(m._objective.expression + dm.Model().binary("z") * v)
    elif mutation == "builder":
        m._builder_linear_objective = {0: 1}
    assert add_floor(m, s) is s


def test_complete_native_carrier_and_lifetime_are_checked(monkeypatch):
    m = model()
    s = spec(m, monkeypatch)
    for key, value in [("meta_obj_offset", 1), ("meta_obj_sense_sign", -1)]:
        bad = dict(s)
        bad[key] = value
        assert add_floor(m, bad) is bad
    bad = dict(s)
    bad["c"] = s["c"].copy()
    bad["c"][-1] += 1
    assert add_floor(m, bad) is bad
    assert add_floor(m, s, time.perf_counter() - 1) is s
    m._variables[0].model = dm.Model()
    assert add_floor(m, s) is s


def test_exact_aggregate_and_downward_rounding(monkeypatch):
    # Individually representable binary64 terms can sum to a nonrepresentable
    # objective coefficient. The actual native aggregation must match exactly.
    m = model()
    m.minimize(m._objective.expression + (2**53) * m._variables[0] * m._variables[3])
    s = spec(m, monkeypatch)
    assert add_floor(m, s) is s
    # Every table cell is exactly stored; the sum of the three minima is
    # 1 + 3*2^-54, which rounds UP under binary64 nearest rounding.
    m = model(capacity=False)
    x = m._variables
    q = math.ldexp(1.0, -54)
    m.minimize(
        sum(
            (base + weight * abs(i - j)) * x[3 * g + i] * x[3 * h + j]
            for (g, h), base, weight in zip(
                [(0, 1), (0, 2), (1, 2)], [1.0, q, 2 * q], [4 * q, q, q]
            )
            for i in range(3)
            for j in range(3)
        )
    )
    s = spec(m, monkeypatch)
    out = add_floor(m, s)
    assert out is not s
    assert F(float(1 + 3 * F(q))) > 1 + 3 * F(q)
    assert out["meta_onehot_floor"] == 1.0
    assert F(out["meta_onehot_floor"]) < 1 + 3 * F(q)
    with pytest.raises(_Refuse):
        _Budget(None).check(F(1, 2**300))


def test_off_and_enabled_nonmatch_preserve_actual_specs(monkeypatch):
    m = model()
    spec(m, monkeypatch)
    monkeypatch.setenv(FLAG, "1")
    on = build_spatial_kernel_spec(m)
    assert on["meta_onehot_floor"] == 5
    m.continuous("uncovered", lb=0, ub=1)
    off = spec(m, monkeypatch)
    monkeypatch.setenv(FLAG, "1")
    on = build_spatial_kernel_spec(m)
    assert off.keys() == on.keys()
    assert all(np.array_equal(off[k], on[k]) for k in off)
