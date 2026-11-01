"""Native binding contracts; no ordinary dispatch or public-result acceptance."""
import gc
import itertools
import weakref

import pytest
import discopt.modeling as dm
from discopt import _rust as native
from discopt._source_capture import operation
from discopt._certified_views import SourceRefusal


def model(edges=((0, 1, -2), (1, 2, 3)), kind="integer"):
    m = dm.Model()
    x = [getattr(m, kind)(f"x{j}", **({} if kind == "binary" else {"lb": 0, "ub": 1})) for j in range(9)]
    for i in range(3):
        m.subject_to(x[3*i] + x[3*i+1] + x[3*i+2] == 1)
    expr = 0 * x[0]
    for a, b, w in edges:
        for k in range(3):
            expr = expr + w * x[3*a+k] * x[3*b+k]
    m.minimize(expr)
    return m, x


@pytest.mark.parametrize("kind", ["integer", "binary"])
@pytest.mark.parametrize("edges", [(), ((0,1,-2),(1,2,3)), ((0,1,2),(1,2,2),(0,2,2))])
def test_opaque_native_proof_matches_independent_exhaustion(kind, edges):
    m, _ = model(edges, kind)
    best = min(sum(w for a,b,w in edges if labels[a] == labels[b])
               for labels in itertools.product(range(3), repeat=3))
    with operation(m, 20) as op:
        p = op.repr.exact_label_root()
        assert type(p) is native.PyLabelRootProof
        value, point = p.export(op.repr)
        assert type(value) is float and value == best
        assert type(point) is list and len(point) == 9
        assert all(type(v) is float and v in (0.0, 1.0) for v in point)
        assert all(sum(point[i:i+3]) == 1 for i in range(0,9,3))
        assert p.validate(op.repr, point, value) is True
        assert op.repr.exact_status()["refusal"] is None
    assert getattr(m, "_last_solve_result", None) is None
    with pytest.raises(TypeError):
        native.PyLabelRootProof()
    with pytest.raises(AttributeError):
        p.proof = True


@pytest.mark.parametrize("change", ["point", "width", "scalar", "scalar_type", "vector_type", "foreign", "expired"])
def test_changed_proposal_and_identity_are_strong_refusals(change):
    m, _ = model()
    rep = native.model_to_repr(m, None, 20)
    p = rep.exact_label_root()
    value, point = p.export(rep)
    supplied_rep = rep
    if change == "point":
        point[0] = 1.0 - point[0]
    elif change == "width":
        point.pop()
    elif change == "scalar":
        value += 1.0
    elif change == "scalar_type":
        value = int(value)
    elif change == "vector_type":
        class Hook:
            def __iter__(self):
                raise AssertionError("conversion hook ran")
        point = Hook()
    elif change == "foreign":
        supplied_rep = native.model_to_repr(m, None, 20)
    elif change == "expired":
        with pytest.raises(RuntimeError, match="Budget"):
            rep.begin_exact(0)
    with pytest.raises(RuntimeError, match="Source|Budget"):
        p.validate(supplied_rep, point, value)
    assert rep.exact_status()["refusal"] in ("Source", "Budget")
    with pytest.raises(RuntimeError, match="Source|Budget"):
        p.export(rep)


def test_strict_scalar_original_expression_sum_never_rounds():
    m, _ = model(((0,1,-float(2**53)),(1,2,-1)))
    rep = native.model_to_repr(m, None, 20)
    with pytest.raises(RuntimeError, match="Export"):
        rep.exact_label_root()
    assert rep.exact_status()["refusal"] == "Export"


def test_source_mutation_invalidates_same_owner_at_publication():
    m, x = model()
    with pytest.raises(SourceRefusal, match="source changed"):
        with operation(m, 20) as op:
            p = op.repr.exact_label_root()
            value, point = p.export(op.repr)
            assert p.validate(op.repr, point, value)
            x[0].ub = 0
    with pytest.raises(RuntimeError, match="Source"):
        p.export(op.repr)


def test_proof_strongly_pins_original_model_and_repr():
    m, x = model()
    model_ref = weakref.ref(m)
    rep = native.model_to_repr(m, None, 20)
    p = rep.exact_label_root()
    del m, x
    gc.collect()
    assert model_ref() is not None
    value, point = p.export(rep)
    assert p.validate(rep, point, value)
    del rep
    gc.collect()
    assert model_ref() is not None
    del p
    gc.collect()
    assert model_ref() is None


def test_preflight_inventory_is_not_numeric_authority():
    m, _ = model()
    with operation(m, 20) as op:
        p = op.repr._label_preflight()
        assert p["fits_native_with_local_margin"] is True
        assert p["remaining_native_operations"] > 0
        assert p["remaining_native_entries"] > 0
        assert p["remaining_native_explicit_bytes"] > 0
        assert p["numeric_table_allocated"] is False
        assert p["integrated_publication_qualified"] is False
        capacities = op.repr._source_capture_capacities()
        assert len(capacities) == 21 and capacities[18] > 0 and capacities[19] > 0
