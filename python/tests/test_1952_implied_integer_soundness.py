"""Nonzero row sides cannot imply integrality; pure flat-index checks remain."""

import discopt.modeling as dm
import pytest
from discopt._certified_views import SourceRefusal
from discopt._relax.implied_integer import detect_implied_integers, mark_implied_integers
from discopt._source_capture import operation
from discopt.modeling.core import Constraint, VarType

pytestmark = [pytest.mark.smoke]


def _neg_index_model(k):
    model = dm.Model()
    b = model.continuous("b", lb=0, ub=2.5)
    a = model.continuous("a", shape=(3,), lb=0, ub=3)
    y = model.integer("y", lb=0, ub=3)
    model.subject_to(a[k] - y == 0)
    model.minimize(b)
    return model, b, a


def test_nonzero_side_refuses_integrality_and_preserves_its_feasible_point():
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=1)
    model._constraints.append(Constraint(x, "==", 0.5))
    model.minimize(x)
    for fn in (detect_implied_integers, mark_implied_integers):
        with pytest.raises(SourceRefusal):
            with operation(model) as op:
                assert op.repr.exact_row(0, [0.5]) is True
                with pytest.raises(SourceRefusal):
                    fn(model)
                assert x.var_type is VarType.CONTINUOUS
                op.publish()
    assert model._constraints[0].rhs == 0.5


def test_export_resolves_negative_index_and_refuses_partial():
    from discopt.export._extract import _var_index, _VarOffsets, flatten_variables

    m, b, a = _neg_index_model(-1)
    flat = flatten_variables(m)
    off = _VarOffsets(m._variables)
    assert _var_index(a[-1], flat, off) == off.get(a) + 2
    A = m.continuous("A", shape=(2, 3), lb=0, ub=1)
    flat = flatten_variables(m)
    off = _VarOffsets(m._variables)
    with pytest.raises(ValueError):
        _var_index(A[1], flat, off)  # a whole row, not the single column of A[0, 1]


def test_diagnostic_affine_index_helper_resolves_the_negative_flat_slot():
    from discopt._relax.convexity.linear_context import _affine_terms

    model, _, a = _neg_index_model(-1)
    slot = model._flat_var_offset(a) + 2
    assert _affine_terms(a[-1], model, sum(v.size for v in model._variables)) == ({slot: 1.0}, 0.0)
