"""Actual native owner/API contracts, without ordinary Model solves."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._source_capture import operation


def model_with(build):
    model = dm.Model()
    x = model.continuous("x", lb=0, ub=3)
    y = model.continuous("y", lb=0, ub=10)
    model.minimize(build(x, y))
    return model


@pytest.mark.parametrize(
    "build,expected",
    [
        (lambda x, y: (6 * x) * x - 3 * y + 7, (7.0, [(1, -3.0)], [(0, 12.0)])),
        (lambda x, y: (3 * x) ** 2, (0.0, [], [(0, 18.0)])),
        (lambda x, y: (-x * x) + 2 * x * x, (0.0, [], [(0, 2.0)])),
        (lambda x, y: (2**53 * x * x + x * x) - 2**53 * x * x, (0.0, [], [(0, 2.0)])),
        (lambda x, y: x * x / 3 + 2 * x * x / 3, (0.0, [], [(0, 2.0)])),
        (lambda x, y: x * x + 2**-54 * y, (0.0, [(1, 2**-54)], [(0, 2.0)])),
        (lambda x, y: (x - x) * y, (0.0, [], [])),
    ],
)
def test_native_exact_form(build, expected):
    with operation(model_with(build)) as op:
        assert op.repr.exact_diagonal() == expected
        before = op.repr.exact_status()
        assert op.repr.exact_diagonal() == expected
        after = op.repr.exact_status()
        assert before != after  # repeated views spend the same allowance


@pytest.mark.parametrize(
    "build",
    [
        lambda x, y: x * y,
        lambda x, y: 0 * (x * y),
        lambda x, y: x * y - x * y,
        lambda x, y: (x + 1) ** 2,
        lambda x, y: x**3,
        lambda x, y: x / y,
        lambda x, y: -x * x,
        lambda x, y: (x + y) * x,
        lambda x, y: 0 * dm.log(-x - 1),
    ],
)
def test_unsupported_children_are_never_erased(build):
    with operation(model_with(build)) as op:
        assert op.repr.exact_diagonal() is None


def test_strict_export_failure_is_sticky():
    with pytest.raises(RuntimeError, match="Export"):
        with operation(model_with(lambda x, y: x * x / 3)) as op:
            with pytest.raises(RuntimeError, match="Export"):
                op.repr.exact_diagonal()
            op.repr.exact_diagonal()


def test_numerical_value_delivery_is_selected_before_rational_export():
    with operation(model_with(lambda x, y: x * x + 2**-53)) as op:
        assert op.repr.diagonal_value([1.0, 0.0]) == 1.0  # RN-even midpoint
        assert op.repr.diagonal_value([0.5, 0.0]) == 0.25 + 2**-53


def test_affine_row_grammar_and_shifted_side_stay_strict():
    model = model_with(lambda x, y: x * x)
    x = model._variables[0]
    model.subject_to(x * x <= 2)
    with operation(model) as op:
        assert op.repr.exact_row_view(0) is None
    model = model_with(lambda x, y: x * x)
    x = model._variables[0]
    model.subject_to(x - 1 <= 2**53)
    with pytest.raises(RuntimeError, match="Export"):
        with operation(model) as op:
            op.repr.exact_row_view(0)


def test_payload_refusal_and_expiry_stay_sticky():
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model_with(lambda x, y: x * x)) as op:
            with pytest.raises(RuntimeError, match="Budget"):
                op.repr.reserve_exact_work(1, 32 * 1024 * 1024)
            op.repr.exact_diagonal()
    with pytest.raises(RuntimeError, match="Budget"):
        with operation(model_with(lambda x, y: x * x)) as op:
            op.repr.begin_exact(0.0)


def test_final_source_revalidation_refuses_mutation():
    model = model_with(lambda x, y: x * x)
    with pytest.raises(Exception, match="source changed"):
        with operation(model) as op:
            assert op.repr.exact_diagonal() is not None
            model.minimize(model._variables[1] ** 2)


def test_shape_nonfinite_point_and_nonconvex_max_refuse():
    model = model_with(lambda x, y: x * x)
    model.maximize(model._variables[0] ** 2)
    with operation(model) as op:
        assert op.repr.exact_diagonal() is None
    for point in ([1.0], [np.nan, 0.0]):
        with pytest.raises(RuntimeError):
            with operation(model_with(lambda x, y: x * x)) as op:
                op.repr.diagonal_value(point)
