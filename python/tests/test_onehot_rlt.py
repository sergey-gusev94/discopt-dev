"""Set-row RLT contracts: partial products, global boxes, zero witness, acceptance."""

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import onehot_rlt as oh
from discopt._relax.uniform_relax import build_uniform_relaxation
from discopt.validation.feasibility import INT_TOL, verify_point
from scipy.optimize import linprog

pytestmark = [pytest.mark.relaxation, pytest.mark.correctness]


def build(m, monkeypatch, on=True, **kwargs):
    monkeypatch.setenv("DISCOPT_ONEHOT_RLT", "1" if on else "0")
    return build_uniform_relaxation(m, **kwargs)


def fixed(rel):
    return [(tuple(rel.model._A_ub.toarray()[i]), rel.model._b_ub[i]) for i in rel.nonenvelope_rows]


def point(rel, x):
    z = np.zeros(len(rel.model._bounds))
    z[: len(x)] = x
    for (a, b), col in rel.bilinear_map.items():
        z[col] = x[a] * x[b]
    for (i, p), col in rel.monomial_map.items():
        z[col] = x[i] ** p
    return z


@pytest.mark.parametrize("sense", ["packing", "partition"])
def test_partial_products_integer_valid_and_no_columns(monkeypatch, sense):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    m.subject_to(sum(x[:3]) == 1 if sense == "partition" else sum(x[:3]) <= 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    off = build(m, monkeypatch, False)
    on = build(m, monkeypatch)
    assert off.bilinear_map == on.bilinear_map
    assert len(on.model._bounds) == len(off.model._bounds)
    assert len(on.nonenvelope_rows) == 2
    for x0 in itertools.product([0.0, 1.0], repeat=4):
        if sum(x0[:3]) > 1 or (sense == "partition" and sum(x0[:3]) != 1):
            continue
        z = point(on, x0)
        assert max(on.model._A_ub @ z - on.model._b_ub) < 1e-7


def test_shared_rows_zero_existing_column_and_equality(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    m.subject_to(x[0] + x[1] == 1)
    m.subject_to(x[0] + x[2] <= 1)
    m.minimize(x[0] * x[2] - 2 * x[1] * x[2])
    rel = build(m, monkeypatch)
    col = rel.bilinear_map[0, 2]
    rows = fixed(rel)
    assert any(sum(a != 0 for a in row) == 1 and row[col] == 1 for row, rhs in rows)
    for values in itertools.product([0.0, 1.0], repeat=4):
        if values[0] + values[1] != 1 or values[0] + values[2] > 1:
            continue
        z = point(rel, values)
        assert max(rel.model._A_ub @ z - rel.model._b_ub) < 1e-7


def test_packing_legacy_ownership_and_feature_identity(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    m.subject_to(x[0] + x[1] <= 1)
    m.minimize(x[0] * x[2] + x[1] * x[2] - x[2])
    off = build(m, monkeypatch, False, rlt_ineq=True)
    on = build(m, monkeypatch, rlt_ineq=True)
    assert np.array_equal(on.model._A_ub.toarray(), off.model._A_ub.toarray())
    assert np.array_equal(on.model._b_ub, off.model._b_ub)
    assert len(on.root_box_rows) == len(off.root_box_rows)


def test_fixed_rows_agree_in_artificial_probe_box(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    m.subject_to(sum(x[:3]) == 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    real = build(m, monkeypatch, box=(np.zeros(4), np.ones(4)))
    probe = build(m, monkeypatch, box=(-np.ones(4), 2 * np.ones(4)))
    assert fixed(real) == fixed(probe)
    assert not real.root_box_rows and not probe.root_box_rows


def test_near_accepted_original_coordinates_keep_lifted_point(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    m.subject_to(sum(x[:3]) == 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    rel = build(m, monkeypatch)
    vals = np.array([1 - 0.9 * INT_TOL, 0.9 * INT_TOL, 0.9 * INT_TOL, 1 - 0.9 * INT_TOL])
    assert verify_point(m, vals).ok
    z = point(rel, vals)
    for row, rhs in fixed(rel):
        assert np.dot(row, z) <= rhs


def test_tiny_scaled_set_row_refused(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    m.subject_to(1e-12 * sum(x[:3]) <= 1e-12)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    rel = build(m, monkeypatch)
    assert not rel.nonenvelope_rows


def test_zero_matching_and_negative_cost_not_excluded(monkeypatch):
    def model(weight):
        m = dm.Model()
        x = [m.binary(f"x{i}") for i in range(6)]
        m.subject_to(sum(x[:3]) == 1)
        m.subject_to(sum(x[3:]) == 1)
        m.minimize(
            sum(
                (weight if (a, b) == (0, 1) else 1) * x[a] * x[3 + b]
                for a in range(3)
                for b in range(3)
                if a != b
            )
        )
        return m

    assert not build(model(1), monkeypatch).nonenvelope_rows
    assert build(model(-1), monkeypatch).nonenvelope_rows


def test_budget_refusal_is_transactional(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    m.subject_to(sum(x[:3]) == 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    monkeypatch.setattr(oh, "MAX_VISITS", 1)
    rel = build(m, monkeypatch)
    assert not rel.nonenvelope_rows


def test_assignment_root_strength_and_exact_integer_optimum(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(9)]
    for r in range(3):
        m.subject_to(sum(x[3 * r + c] for c in range(3)) == 1)
    for c in range(3):
        m.subject_to(sum(x[3 * r + c] for r in range(3)) == 1)
    pairs = [
        (3 * r + c, 3 * s + d)
        for r in range(3)
        for s in range(r + 1, 3)
        for c in range(3)
        for d in range(3)
        if c != d
    ]
    m.minimize(sum(x[i] * x[j] for i, j in pairs))

    def bound(rel):
        lp = rel.model
        result = linprog(lp._c, A_ub=lp._A_ub, b_ub=lp._b_ub, bounds=lp._bounds, method="highs")
        assert result.success
        return result.fun

    off = build(m, monkeypatch, False, rlt_lineq=True, rlt_ineq=True)
    on = build(m, monkeypatch, rlt_lineq=True, rlt_ineq=True)
    assert bound(off) < 1e-7
    assert 2.99 < bound(on) <= 3.0
    for permutation in itertools.permutations(range(3)):
        values = np.zeros(9)
        for r, c in enumerate(permutation):
            values[3 * r + c] = 1
        z = point(on, values)
        assert max(on.model._A_ub @ z - on.model._b_ub) <= 1e-7


def test_zero_transport_unequal_groups_and_fixed_label_refusal(monkeypatch):
    def model(fixed_label):
        m = dm.Model()
        x = [m.binary(f"x{i}") for i in range(6)]
        m.subject_to(x[0] + x[1] == 1)
        m.subject_to(sum(x[2:]) == 1)
        if fixed_label:
            x[0].lb = np.array(1.0)
        m.minimize(x[0] * x[4] + x[0] * x[5] + x[1] * x[2] + x[1] * x[3])
        return m

    assert not build(model(False), monkeypatch).nonenvelope_rows
    assert build(model(True), monkeypatch).nonenvelope_rows


def test_cache_refuses_changed_source_side(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    m.subject_to(sum(x[:3]) == 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    assert build(m, monkeypatch).nonenvelope_rows
    m._constraints[0].rhs += 1.0
    assert not build(m, monkeypatch).nonenvelope_rows


def test_output_budget_does_not_disable_legacy_packing(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    m.subject_to(x[0] + x[1] <= 1)
    m.subject_to(sum(x[:3]) == 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    monkeypatch.setattr(oh, "MAX_ROWS", 0)
    off = build(m, monkeypatch, False, rlt_ineq=True)
    on = build(m, monkeypatch, rlt_ineq=True)
    assert np.array_equal(on.model._A_ub.toarray(), off.model._A_ub.toarray())
    assert np.array_equal(on.model._b_ub, off.model._b_ub)


def test_runtime_plan_does_not_travel_through_serialization(monkeypatch):
    from discopt import serialize

    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    m.subject_to(sum(x[:3]) == 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    assert build(m, monkeypatch).nonenvelope_rows
    restored = serialize.loads(serialize.dumps(m))
    assert not hasattr(restored, "_onehot_rlt_plan")
    assert not hasattr(restored, "_onehot_rlt_stats")


@pytest.mark.parametrize("unsafe", ["repeated", "constant_cancellation", "underflow_scaling"])
def test_original_evaluation_cannot_be_hidden_by_canonicalization(monkeypatch, unsafe):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    rhs = 1
    if unsafe == "repeated":
        body = (2**60 * x[0] + x[0] - 2**60 * x[0]) + x[1] + x[2]
        # Keep the prefilter open so the exact gate sees the repeated coordinate.
        fresh = [m.binary(f"fresh{i}") for i in range(2)]
        m.subject_to(fresh[0] + fresh[1] <= 1)
    elif unsafe == "underflow_scaling":
        body = 2.0**1023 * (2.0**-1042 * (x[0] + x[1]))
        rhs = 2.0**-19
    else:
        # These separated constants can disappear during canonicalization while
        # the original evaluation loses the unit-scale variable sum.
        body = (2**60 + x[0] + x[1] + x[2]) - 2**60
    m.subject_to(body <= rhs)
    m.minimize(sum(x[k] * x[3] for k in range(3)) - x[3])
    off = build(m, monkeypatch, False)
    assert oh._snapshot(m).rows
    on = build(m, monkeypatch)
    assert fixed(on) == fixed(off)
    assert m._onehot_rlt_plan[1] is None


def test_nonlinear_carrier_refuses_zero_certificate_without_refusing_rows(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    carrier = m.continuous("carrier", lb=0, ub=10)
    m.subject_to(x[0] + x[1] == 1)
    m.subject_to(x[2] + x[3] == 1)
    cost = sum(x[i] * x[j] for i in range(2) for j in range(2, 4))
    m.subject_to(carrier >= cost + carrier * x[0])
    m.minimize(carrier)
    rel = build(m, monkeypatch, rlt_lineq=False, rlt_ineq=False)
    assert m._onehot_rlt_plan[1] is not None
    assert fixed(rel)
    z = point(rel, [0, 1, 1, 0, 1])
    assert max(rel.model._A_ub @ z - rel.model._b_ub) < 1e-7


@pytest.mark.parametrize("refusal", ["products", "empty", "variables", "constraints"])
def test_context_refusal_precedes_metadata_and_cached_plan(monkeypatch, refusal):
    from types import SimpleNamespace

    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    m.subject_to(sum(x[:3]) == 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    build(m, monkeypatch)
    assert m._onehot_rlt_plan[1] is not None

    class MetadataMustNotBeRead:
        def __iter__(self):
            raise AssertionError("read metadata after a header refusal")

    class CountOnly:
        def __init__(self, count):
            self.count = count

        def __len__(self):
            return self.count

        def items(self):
            raise AssertionError("iterated an oversized product map")

    ctx = SimpleNamespace(n_orig=4, bilinear_map={(0, 3): 4}, _analysis=m._onehot_rlt_plan[0])
    if refusal == "products":
        ctx.bilinear_map = CountOnly(oh.MAX_PRODUCTS + 1)
    elif refusal == "empty":
        ctx.bilinear_map = {}
    elif refusal == "variables":
        ctx.n_orig = oh.MAX_WORK + 1
    else:
        m._constraints = CountOnly(oh.MAX_WORK + 1)
    m._variables = MetadataMustNotBeRead()
    assert oh._emit(ctx, m) == frozenset()


@pytest.mark.parametrize("unsafe", ["repeated", "constant_cancellation", "underflow_scaling"])
def test_preparation_preserves_declared_acceptance_contract(monkeypatch, unsafe):
    from discopt._relax.factorable_reform import factorable_reformulate

    monkeypatch.setenv("DISCOPT_ONEHOT_RLT", "1")
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    c = m.continuous("c", lb=0, ub=1)
    rhs = 1
    if unsafe == "repeated":
        body = (2**60 * x[0] + x[0] - 2**60 * x[0]) + x[1] + x[2]
    elif unsafe == "constant_cancellation":
        body = (2**60 + x[0] + x[1] + x[2]) - 2**60
    else:
        body = 2.0**1023 * (2.0**-1042 * (x[0] + x[1]))
        rhs = 2.0**-19
    m.subject_to(body <= rhs)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3] + c * c * x[3])
    accepted = np.array([1.0, 1.0, 0.0, 1.0, 0.0])
    if unsafe == "repeated":
        assert verify_point(m, accepted, with_objective=True).ok
    prepared = factorable_reformulate(m)
    assert prepared is not m
    rel = build(prepared, monkeypatch, rlt_lineq=False, rlt_ineq=False)
    assert prepared._onehot_rlt_plan[1] is None
    assert not rel.nonenvelope_rows


def test_actual_solve_refuses_rewritten_unsafe_premise(monkeypatch):
    monkeypatch.setenv("DISCOPT_ONEHOT_RLT", "1")
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    c = m.continuous("c", lb=0, ub=1)
    m.subject_to((2**60 * x[0] + x[0] - 2**60 * x[0]) + x[1] + x[2] <= 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3] + c * c * x[3])
    accepted = np.array([1.0, 1.0, 0.0, 1.0, 0.0])
    assert verify_point(m, accepted, with_objective=True).ok

    class Observed(BaseException):
        pass

    def inspect(ctx, prepared, **kwargs):
        before = len(ctx.rows)
        kwargs.pop("started", None)
        oh._emit(ctx, prepared, **kwargs)
        assert len(ctx.rows) == before
        assert prepared._onehot_rlt_plan[1] is None
        raise Observed()

    monkeypatch.setattr(oh, "emit", inspect)
    with pytest.raises(Observed):
        m.solve(time_limit=15, threads=1, max_nodes=1)


def test_duplicate_groups_and_cached_templates_have_bounded_incidence(monkeypatch):
    visits = [0]

    class CountedSet(set):
        def __iter__(self):
            for item in super().__iter__():
                visits[0] += 1
                yield item

    original_defaultdict = oh.defaultdict
    monkeypatch.setattr(
        oh,
        "defaultdict",
        lambda factory: original_defaultdict(CountedSet if factory is set else factory),
    )
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    for _ in range(12000):
        m.subject_to(x[0] + x[1] <= 1)
        m.subject_to(x[0] + x[2] <= 1)
    m.minimize(-x[1] * x[2])
    rel = build(m, monkeypatch, rlt_lineq=False, rlt_ineq=False)
    plan = m._onehot_rlt_plan[1]
    assert len(plan.groups) == 2
    assert len(plan.owned) == 24000
    assert 0 < visits[0] < 32
    visits[0] = 0
    assert 0 <= plan.remaining <= oh.MAX_WORK
    assert len(rel.nonenvelope_rows) == 3
    from types import SimpleNamespace

    class NoMembershipWork(dict):
        def __getitem__(self, key):
            raise AssertionError("cached emitter repeated incidence work")

        def get(self, *args):
            raise AssertionError("cached emitter repeated incidence work")

    object.__setattr__(plan, "members", NoMembershipWork())
    ctx = SimpleNamespace(
        n_orig=3,
        bilinear_map=dict(rel.bilinear_map),
        _analysis=m._onehot_rlt_plan[0],
        rows=[],
        nonenvelope_rows=[],
    )
    ctx.add_row = lambda row, rhs: ctx.rows.append((row, rhs))
    oh._emit(ctx, m)
    assert len(ctx.rows) == 3
    assert visits[0] == 0


def test_plan_cache_dropped_by_clone_and_prepared_json_refuses_without_provenance(monkeypatch):
    from discopt import serialize
    from discopt._relax.factorable_reform import factorable_reformulate

    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    c = m.continuous("c", lb=0, ub=1)
    m.subject_to(sum(x[:3]) <= 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3] + c * c * x[3])
    assert build(m, monkeypatch).nonenvelope_rows
    assert not hasattr(m.clone(), "_onehot_rlt_plan")
    prepared = factorable_reformulate(m)
    restored = serialize.loads(serialize.dumps(prepared))
    assert restored._onehot_rlt_uncertified
    assert not build(restored, monkeypatch).nonenvelope_rows


def test_no_binary_product_precedes_fraction_row_scan(monkeypatch):
    m = dm.Model()
    x = m.binary("x")
    y = m.continuous("y", lb=0, ub=1)
    m.minimize(x * y)

    def forbidden(*args):
        raise AssertionError("scanned source rows without a binary pair")

    monkeypatch.setattr(oh, "_source_affine", forbidden)
    assert not build(m, monkeypatch).nonenvelope_rows


def test_declared_capture_refuses_oversized_metadata_before_iteration():
    from types import SimpleNamespace

    class CountOnly:
        def __len__(self):
            return oh.MAX_WORK + 1

        def __iter__(self):
            raise AssertionError("traversed oversized declared metadata")

    source = oh._snapshot(SimpleNamespace(_variables=CountOnly(), _constraints=[]))
    assert not source.rows and not source.binary


def test_prepared_multiplier_requires_declared_binary_domain(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    j = m.integer("j", lb=0, ub=2)
    m.subject_to(sum(x) <= 1)
    m.minimize(x[0] * j + x[1] * j - j)
    declared = oh._snapshot(m)
    j.ub = np.asarray(1.0)
    m._onehot_rlt_uncertified = True
    m._onehot_rlt_source = declared
    assert not build(m, monkeypatch).nonenvelope_rows


@pytest.mark.parametrize("form", ["sum", "negated", "dyadic", "constants", "indexed"])
def test_prefilter_keeps_every_supported_set_row_form(monkeypatch, form):
    m = dm.Model()
    x = m.integer("x", shape=(4,), lb=0, ub=1)
    body, sense, rhs = x[0] + x[1] + x[2], "<=", 1
    if form == "sum":
        body = dm.sum([x[0], x[1], x[2]])
    elif form == "negated":
        body, sense, rhs = -body, ">=", -1
    elif form == "dyadic":
        body, rhs = 4 * (0.5 * body), 2
    elif form == "constants":
        body, rhs = body + 3 - 2, 2
    m.subject_to(body <= rhs if sense == "<=" else body >= rhs)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    assert oh._snapshot(m).rows
    assert build(m, monkeypatch).nonenvelope_rows


@pytest.mark.parametrize("reason", ["continuous", "mixed_signs", "wrong_side", "no_products"])
def test_structure_absent_is_identical_with_switch_on(monkeypatch, reason):
    m = dm.Model()
    make = m.continuous if reason == "continuous" else m.integer
    x = [make(f"x{i}", lb=0, ub=1) for i in range(4)]
    if reason == "mixed_signs":
        m.subject_to(x[0] + x[1] - x[2] <= 1)
    elif reason == "wrong_side":
        m.subject_to(x[0] + x[1] + x[2] >= 2)
    else:
        m.subject_to(x[0] + x[1] + x[2] <= 1)
    m.minimize(x[0] + x[1] if reason == "no_products" else x[0] * x[3] + x[1] * x[3])
    off, on = build(m, monkeypatch, False), build(m, monkeypatch)
    assert off.bilinear_map == on.bilinear_map
    assert np.array_equal(off.model._A_ub.toarray(), on.model._A_ub.toarray())
    assert np.array_equal(off.model._b_ub, on.model._b_ub)
    assert np.array_equal(off.model._c, on.model._c)
    assert off.model._bounds == on.model._bounds
    if reason != "no_products":
        assert not oh._snapshot(m).rows


def test_structure_refusal_precedes_prepared_metadata(monkeypatch):
    from types import SimpleNamespace

    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    m.subject_to(x[0] - x[1] + x[2] <= 1)
    source = oh._snapshot(m)
    assert not source.rows
    m._onehot_rlt_source = source

    class Unreadable:
        def __iter__(self):
            raise AssertionError("read prepared domains after declared structure refusal")

    m._variables = Unreadable()
    ctx = SimpleNamespace(n_orig=3, bilinear_map={(0, 1): 3}, _analysis=object())
    assert not oh._emit(ctx, m)


def test_cold_structure_refusal_imports_no_validation_or_relaxation_builder():
    import subprocess
    import sys

    # A fresh interpreter exposes eager imports hidden by this test module.
    script = """
from discopt.modeling import Model
from discopt._relax.onehot_rlt import _snapshot
import sys
m = Model()
x = m.binary('x')
y = m.binary('y')
m.subject_to(x - y <= 1)
assert not _snapshot(m).rows
assert 'discopt.validation.feasibility' not in sys.modules
assert 'scipy.optimize' not in sys.modules
assert 'discopt._relax.milp_relaxation' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_prefilter_leaves_foreign_variable_error_to_model_validation(monkeypatch):
    m, other = dm.Model(), dm.Model()
    x, y = m.binary("x"), m.binary("y")
    foreign = other.binary("foreign")
    m.subject_to(x + y + foreign <= 1)
    m.minimize(x * y)
    errors = []
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_ONEHOT_RLT", flag)
        with pytest.raises(ValueError) as error:
            m.solve(time_limit=1, threads=1)
        errors.append(str(error.value))
    assert errors[0] == errors[1]


def test_prefilter_budget_matches_exact_underflow_refusal(monkeypatch):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    # The exact scan refuses at the scale, before reading this oversized sum.
    m.subject_to(2.0**-1023 * dm.sum([x[0]] * 128) <= 1)
    m.subject_to(x[0] + x[1] + x[2] <= 1)
    m.minimize(x[0] * x[3] + x[1] * x[3] - x[3])
    monkeypatch.setattr(oh, "MAX_WORK", 64)
    source = oh._snapshot(m)
    assert len(source.rows) == 2
    budget = [oh.MAX_WORK]
    assert oh._source_affine(source.rows[0][0], source, budget) is None
    certified = oh._source_affine(source.rows[1][0], source, budget)
    assert (
        oh._certified_group(certified, source.rows[1][1], source.rows[1][2], source.binary)
        is not None
    )


@pytest.mark.parametrize("early_refusal", [False, True])
def test_nested_wide_sums_retrieve_only_visited_children(monkeypatch, early_refusal):
    from discopt.modeling.core import Constant, SumOverExpression

    retrieved = []

    class CountedTerms(list):
        def __iter__(self):
            for child in super().__iter__():
                retrieved.append(child)
                yield child

        def __reversed__(self):
            for child in super().__reversed__():
                retrieved.append(child)
                yield child

    m = dm.Model()
    x = m.binary("x", shape=(2,))
    zero = Constant(0.0)
    # The last child is reached before any zero siblings. A nonlinear leaf
    # refuses this row immediately, leaving the later valid row affordable.
    body = x[0] * x[1] if early_refusal else zero
    depth, width, limit = 32, 64, 128
    for _ in range(depth):
        body = SumOverExpression(CountedTerms([zero] * (width - 1) + [body]))
    rows = [(body, "<=", 1.0), (x[0] + x[1], "<=", 1.0)]
    source = oh.DeclaredSource((x,), tuple(rows), frozenset({0, 1}), {x: 0})
    monkeypatch.setattr(oh, "MAX_WORK", limit)

    assert oh._may_have_group(rows, source) is early_refusal
    assert len(retrieved) == (depth if early_refusal else limit)
    retrieved.clear()
    budget = [limit]
    if early_refusal:
        assert oh._source_affine(body, source, budget) is None
        assert budget[0] == limit - depth - 1
        certified = oh._source_affine(rows[1][0], source, budget)
        assert oh._certified_group(certified, "<=", 1.0, source.binary) is not None
    else:
        with pytest.raises(ValueError, match="work budget"):
            oh._source_affine(body, source, budget)
        assert budget[0] == -1
    assert len(retrieved) == (depth if early_refusal else limit)


def test_preparation_forwarding_marker_and_source(monkeypatch, capsys):
    from discopt.modeling.core import carry_validation_guards

    src, dst = dm.Model(), dm.Model()
    x = src.binary("x", shape=(2,))
    src.subject_to(x[0] + x[1] <= 1)
    ticks = iter((10.0, 10.25))
    monkeypatch.setenv("DISCOPT_ONEHOT_RLT", "1")
    monkeypatch.setattr(oh.time, "perf_counter", lambda: next(ticks))
    carry_validation_guards(src, dst)
    assert dst._onehot_rlt_uncertified
    assert len(dst._onehot_rlt_source.rows) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "[feature] name=onehot-rlt applicable=0 acted=0 seconds=0.250000000\n"
    )
