"""Observable structural and certificate contracts of frustrated cycles."""
from fractions import Fraction as F
import itertools
import math

import pytest
import discopt.modeling as dm
from discopt._relax.frustrated_cycles import Refusal, capture, certify


def triangle(*, continuous=False, maximize=False):
    m = dm.Model()
    x = [m.continuous(f'x{i}', lb=0, ub=1) if continuous else m.binary(f'x{i}') for i in range(3)]
    objective = sum(x) - x[0]*x[1] - x[1]*x[2] - x[0]*x[2]
    # Max-cut triangle: max sum x - sum products, upper bound one.
    if maximize:
        m.maximize(objective)
    else:
        m.minimize(-objective)
    return m


@pytest.mark.parametrize('continuous,maximize', list(itertools.product([False, True], repeat=2)))
def test_full_box_bound_and_lattice(continuous, maximize):
    data = capture(triangle(continuous=continuous, maximize=maximize))
    # Three product atoms have odd sign parity; no anchor field remains.
    assert len(data.atoms) == 3
    assert data.constant == F(-3, 2)
    bound, support = certify(data, [([0, 1, 2], .5)])
    assert bound == -1
    assert support == [(0, 1, 2)]
    for x in itertools.product([F(0), F(1, 3), F(1, 2), F(1)], repeat=3):
        value = -sum(x) + x[0]*x[1] + x[1]*x[2] + x[0]*x[2]
        assert value >= bound


def test_interrupted_overloaded_proposal_is_scaled_not_trusted():
    data = capture(triangle())
    bound, _ = certify(data, [([0, 1, 2], 8.), ([0, 1, 2], 16.)])
    assert bound == -1
    empty, support = certify(data, [])
    assert empty == -1  # full-box lattice rounds the termwise -1.5
    assert support == []


@pytest.mark.parametrize('support', [
    [([0, 1], .5)], [([0, 1, 5], .5)], [([0, 1, 2], -.5)],
    [([0, 1, 2], math.inf)], [([False, 1, 2], .5)],
])
def test_corrupted_support_refuses(support):
    with pytest.raises(Refusal):
        certify(capture(triangle()), support)


def test_side_rows_only_gate_the_predictor_not_cycle_validity():
    m = triangle(continuous=True)
    m.subject_to(m._variables[0] + m._variables[1] <= 1)
    assert capture(m).constant == F(-3, 2)
    m.subject_to(m._variables[0] + m._variables[1] <= .9)
    with pytest.raises(Refusal, match='half-point'):
        capture(m)


def test_continuous_square_refuses_and_fixed_values_are_substituted():
    m = triangle(continuous=True)
    m.minimize(m._objective.expression + m._variables[0]**2)
    with pytest.raises(Refusal, match='non-multiaffine'):
        capture(m)
    m = triangle()
    fixed = m.continuous('fixed', lb=2, ub=2)
    m.minimize(m._objective.expression + 3*fixed)
    data = capture(m)
    assert data.constant == F(9, 2)
    assert certify(data, [([0,1,2], .5)])[0] == 5


@pytest.mark.parametrize('a,c,sense', [(2.,3.,'>='),(-2.,3.,'<='),(2.,-3.,'<='),(-2.,-3.,'>=')])
def test_carrier_orientation_scaling_and_offset(a,c,sense):
    m = triangle()
    expression = m._objective.expression
    z = m.continuous('z', lb=-math.inf, ub=math.inf)
    # c*z >= expression for minimization, all four coefficient orientations.
    body = a*z-a/c*expression
    m.subject_to(body >= 0 if sense == '>=' else body <= 0)
    m.minimize(c*z + 7)
    data = capture(m)
    assert data.carrier is not None
    # 2/3 is stored in binary64; do not silently round its normalization to one.
    expected = F(7) - F(abs(c))/F(abs(a))*F(abs(a/c))
    assert certify(data, [([0,1,2], .5)])[0] == expected


def test_negated_carrier_keeps_the_same_exact_normalization():
    m = triangle()
    expression = m._objective.expression
    z = m.continuous('z', lb=-math.inf, ub=math.inf)
    m.subject_to(-2*z+2*expression <= 0)
    m.minimize(z)
    data = capture(m)
    assert data.multiplier == F(-1,2)
    assert certify(data, [([0,1,2], .5)])[0] == -1
