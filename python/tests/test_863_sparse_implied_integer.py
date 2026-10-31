"""The retired detector cannot restrict even an unchanged integer-data row."""

import discopt.modeling as dm
import pytest
from discopt._certified_views import SourceRefusal
from discopt._relax.implied_integer import detect_implied_integers, mark_implied_integers
from discopt.modeling.core import VarType

pytestmark = [pytest.mark.smoke]


def test_implied_integer_entries_refuse_without_changing_types():
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=2)
    y = model.integer("y", lb=0, ub=2)
    model.subject_to(x == y)
    model.minimize(x)
    for fn in (detect_implied_integers, mark_implied_integers):
        with pytest.raises(SourceRefusal):
            fn(model)
        assert x.var_type is VarType.CONTINUOUS
        assert y.var_type is VarType.INTEGER
