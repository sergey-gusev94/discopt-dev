"""Integer-valid floor, exact native carrier, and unchanged refusal contracts."""

import itertools
import math
import time
from fractions import Fraction as F

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.onehot_floor import _Budget, _floor, _Refuse, _source, add_floor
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


@pytest.mark.parametrize("slack, published", [(2**-13, False), (2**-10, True)])
def test_capacity_count_inside_the_solver_tolerance_refuses(monkeypatch, slack, published):
    # Capacity 3 - slack needs two labels for three unit items. On one label the
    # load is 3, which misses the capacity by exactly the slack. The margin is
    # 2.74e-4: 2**-13 is inside it, 2**-10 is not.
    m = model()
    s = spec(m, monkeypatch)
    for r in m._constraints[3:]:
        r.rhs = 2 - slack
    out = add_floor(m, s)
    if published:
        assert out["meta_onehot_floor"] == 4
    else:
        assert out is s


def test_a_large_capacity_row_uses_its_relative_tolerance(monkeypatch):
    # Two items of weight 1e8 and capacity 2e8 - 0.05 per label: on one label the
    # load misses by 0.05, which the solver accepts at 1e-6 of the row's scale.
    from discopt.validation.feasibility import verify_point

    m = dm.Model()
    x = {(g, k): m.integer(f"x{g}{k}", lb=0, ub=1) for g in range(2) for k in range(2)}
    for g in range(2):
        m.subject_to(x[g, 0] + x[g, 1] == 1)
    for k in range(2):
        m.subject_to(1e8 * x[0, k] + 1e8 * x[1, k] <= 2e8 - 0.05)
    m.minimize(sum((1 + abs(i - j)) * x[0, i] * x[1, j] for i in range(2) for j in range(2)))
    assert verify_point(m, np.array([1.0, 0.0, 1.0, 0.0])).ok
    s = spec(m, monkeypatch)
    assert add_floor(m, s) is s


def test_marker_line_reports_each_attempt(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    m = model()
    s = spec(m, monkeypatch)
    add_floor(m, s)
    for r in m._constraints[3:]:
        r.rhs = 2 - 2**-13
    add_floor(m, s)
    m.continuous("uncovered", lb=0, ub=1)
    add_floor(m, s)
    lines = [ln for ln in capfd.readouterr().out.splitlines() if "onehot-transport-floor" in ln]
    assert [ln.split(" seconds=")[0] for ln in lines] == [
        "[feature] name=onehot-transport-floor applicable=1 acted=1",
        "[feature] name=onehot-transport-floor applicable=1 acted=0",
        "[feature] name=onehot-transport-floor applicable=0 acted=0",
    ]


def test_no_marker_line_with_the_switch_off(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    spec(model(), monkeypatch)
    assert "onehot-transport-floor" not in capfd.readouterr().out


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
    x = m._variables
    m.minimize(
        sum(
            (2**53) * x[3 * g + i] * x[3 * h + j] + (1 + abs(i - j)) * x[3 * g + i] * x[3 * h + j]
            for g, h in [(0, 1), (0, 2), (1, 2)]
            for i in range(3)
            for j in range(3)
        )
    )
    source = _source(m, _Budget(None))
    assert _floor(*source, _Budget(None))[0] == 3 * F(2**53 + 1)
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


def _is_unit_constant(node):
    from discopt.modeling import core

    return type(node) is core.Constant and float(node.value) == 1


def test_extended_precision_stored_constants_are_refused(monkeypatch):
    if np.dtype(np.longdouble).itemsize <= 8:
        pytest.skip("platform longdouble has no wider precision")
    from discopt.modeling import core

    m = model(capacity=False)
    s = spec(m, monkeypatch)
    # Scalar constants are interned and shared by every model, so give this one
    # node its own Constant rather than editing the shared one.
    wide = core.Constant(1.0)
    wide.value = np.asarray(np.longdouble("0.9999999999999999999"))
    stack = [m._objective.expression]
    while stack:
        node = stack.pop()
        if type(node) is core.BinaryOp:
            sides = [s for s in ("left", "right") if _is_unit_constant(getattr(node, s))]
            if sides:
                setattr(node, sides[0], wide)
                break
            stack.extend((node.left, node.right))
        elif type(node) is core.SumOverExpression:
            stack.extend(node.terms)
    else:
        pytest.fail("fixture has no unit coefficient")
    assert float(core._wrap(1.0).value) == 1.0 and core._wrap(1.0).value.dtype == np.float64
    assert add_floor(m, s) is s
    with pytest.raises(_Refuse):
        _Budget(None).scalar(np.longdouble("0.9999999999999999999"))


def test_large_native_publication_refuses_before_copying(monkeypatch):
    m = model()
    s = spec(m, monkeypatch)
    large = dict(s)
    large["fixed_cols"] = np.zeros(262144, dtype=np.int64)
    assert add_floor(m, large) is large
