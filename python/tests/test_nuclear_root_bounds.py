"""The nuclear eigenvalue bound: recognition, refusal, the exact value and the switch."""

import math
import time
from fractions import Fraction

import discopt.modeling as dm
import pytest
from discopt._relax.nuclear_root_bounds import eigenvalue_bound
from discopt.modeling.core import Constant, SumOverExpression

#: Two nodes, two burn times, one fresh type ``f`` and one reloaded type ``h``
#: whose predecessor is ``f``.
K, RATE, PEAK = 1.2, 0.15288, 0.6
V = (1.0, 1.0)
G = ((1.1, 0.3), (0.2, 0.9))


def _reload_model(change=None, matrix=G, rates=(RATE, RATE)):
    """A complete reload model; ``change`` names one defect to build instead."""
    m = dm.Model()
    nodes, times = range(2), range(3)
    phi_lb = -1.0 if change == "free flux" else 0.0
    k_lb = -1.0 if change == "negative fuel" else 0.0
    k = {(i, t): m.continuous(f"k{i}{t}", lb=k_lb) for i in nodes for t in times}
    phi = {(i, t): m.continuous(f"phi{i}{t}", lb=phi_lb) for i in nodes for t in times}
    if change == "shared flux":
        phi[1, times[-1]] = phi[0, times[-1]]
    lam_lb = -1.0 if change == "negative eigenvalue" else 0.0
    lam = {t: m.continuous(f"lam{t}", lb=lam_lb) for t in times}
    selector_ub = 2 if change == "wide selector" else 1
    y = {(i, s): m.integer(f"y{i}{s}", lb=0, ub=selector_ub) for i in nodes for s in ("f", "h")}
    kappa = m.continuous("kappa", lb=-10, ub=10)
    last = times[-1]
    m.minimize(-lam[1] if change == "objective" else -lam[last])
    for i in nodes:
        for t in times[:-1]:
            m.subject_to(k[i, t + 1] == k[i, t] - rates[i] * phi[i, t] * k[i, t])
    for t in times:
        for i in nodes:
            g = matrix[i] if change != "negative matrix" else (matrix[i][0], -matrix[i][1])
            m.subject_to(lam[t] * phi[i, t] == sum(g[j] * phi[j, t] * k[j, t] for j in nodes))
            m.subject_to(phi[i, t] * k[i, t] <= PEAK)
        m.subject_to(sum(V[i] * phi[i, t] * k[i, t] for i in nodes) == 1)
    for i in nodes:
        fresh = 1.1 if change == "two fresh values" and i == 1 else K
        m.subject_to(k[i, 0] == fresh * y[i, "f"] + y[i, "h"] * kappa)
        if change != "no node row":
            m.subject_to(y[i, "f"] + y[i, "h"] == 1)
    for s in ("f", "h"):
        m.subject_to(sum(V[i] * y[i, s] for i in nodes) == 1)
    source = "h" if change == "cycle" else "f"
    weight = 2.0 if change == "average weight" else 1.0
    other = (lambda i: 1 - i) if change == "swapped average" else (lambda i: i)
    m.subject_to(kappa == sum(weight * V[i] * y[i, source] * k[other(i), last] for i in nodes))
    return m, lam[last]


def _bound(model):
    return eigenvalue_bound(model, deadline=time.perf_counter() + 60)


@pytest.mark.unit
def test_bound_is_finite_and_containing():
    model, lam = _reload_model()
    index, upper = _bound(model)
    assert model._variables[index] is lam
    assert 0 <= upper < 2
    assert float(lam.ub) > upper


@pytest.mark.unit
def test_rows_written_in_another_order_or_scale_are_recognized():
    model, _ = _reload_model()
    reference = _bound(model)
    model._constraints.reverse()
    for row in model._constraints:
        row.body = (-3 if row.sense == "==" else 2) * row.body
    assert _bound(model) is not None
    # Stored row scaling changes the native tolerance allowance.
    assert abs(_bound(model)[1]-reference[1]) < 0.01


@pytest.mark.unit
def test_each_burn_row_may_have_its_own_rate():
    model, _ = _reload_model(rates=(0.1, 0.3))
    assert _bound(model) is not None


@pytest.mark.unit
@pytest.mark.parametrize(
    "change",
    [
        "objective",
        "free flux",
        "wide selector",
        "negative matrix",
        "no node row",
        "cycle",
        "shared flux",
        "negative fuel",
        "negative eigenvalue",
        "two fresh values",
        "average weight",
        "swapped average",
    ],
)
def test_a_model_outside_the_proof_is_refused(change):
    model, _ = _reload_model(change)
    assert _bound(model) is None


@pytest.mark.unit
def test_an_unsupported_row_is_refused():
    model, _ = _reload_model()
    x = model.continuous("x", lb=1, ub=2)
    model.subject_to(dm.exp(x) <= 5)
    assert _bound(model) is None


@pytest.mark.unit
def test_a_bound_too_large_for_binary64_is_refused():
    model, _ = _reload_model(matrix=((1e308, 1e308), (1e308, 1e308)))
    assert _bound(model) is None


@pytest.mark.unit
def test_a_wide_sum_is_refused_within_the_budget():
    model, _ = _reload_model()
    zero = Constant(0.0)
    # Once ``zero`` is cached, the wide sum's children cost nothing to expand.
    model.subject_to(SumOverExpression([zero]) == 0)
    model.subject_to(SumOverExpression([zero] * 100_000) == 0)
    assert _bound(model) is None


@pytest.mark.unit
def test_an_expired_deadline_is_refused():
    model, _ = _reload_model()
    assert eigenvalue_bound(model, deadline=time.perf_counter() - 1) is None


@pytest.mark.integration
def test_the_switch_bounds_the_solve_and_leaves_the_model_alone(monkeypatch, capfd):
    model, lam = _reload_model()
    upper = _bound(model)[1]
    declared = float(lam.ub)
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "1")
    result = model.solve(time_limit=5, max_nodes=1)
    assert "[feature] name=nuclear-root-bounds applicable=1 acted=1 " in capfd.readouterr().out
    # Without the bound this model has no finite dual bound at all.
    assert result.bound is not None and result.bound >= -upper - 1e-6
    assert float(lam.ub) == declared > upper


@pytest.mark.integration
def test_with_the_switch_off_nothing_is_reported(monkeypatch, capfd):
    import discopt._relax.nuclear_root_bounds as feature

    def never(*args, **kwargs):
        raise AssertionError("the recognizer ran with the switch off")

    monkeypatch.setattr(feature, "eigenvalue_bound", never)
    model, _ = _reload_model()
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.setenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", "0")
    model.solve(time_limit=1, max_nodes=1)
    assert "nuclear-root-bounds" not in capfd.readouterr().out


@pytest.mark.integration
def test_the_bound_is_off_by_default(monkeypatch, capfd):
    model, _ = _reload_model()
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    monkeypatch.delenv("DISCOPT_NUCLEAR_ROOT_BOUNDS", raising=False)
    model.solve(time_limit=5, max_nodes=1)
    assert "nuclear-root-bounds" not in capfd.readouterr().out


def _donor_model(kind=2, duplicate=False, scale=1., late_loss=False, rate=.1):
    m=dm.Model()
    n,nt=2,3
    k=[[m.continuous(f'fuel{i}_{t}',lb=.12) for t in range(nt)] for i in range(n)]
    phi=[[m.continuous(f'flux{i}_{t}',lb=(.01 if not late_loss or (i==0 and t==1) else 0.)) for t in range(nt)] for i in range(n)]
    lam=[m.continuous(f'eigen{t}',lb=0) for t in range(nt)]
    m.minimize(-lam[-1])
    for i in range(n):
        for t in range(nt-1): m.subject_to(k[i][t+1]==k[i][t]-rate*k[i][t]*phi[i][t])
    for t in range(nt):
        for i in range(n):
            m.subject_to(lam[t]*phi[i][t]==sum(.5*k[j][t]*phi[j][t] for j in range(n)))
            m.subject_to(k[i][t]*phi[i][t]<=.6)
        m.subject_to(sum(k[i][t]*phi[i][t] for i in range(n))==1)
    for i in range(n):
        f=m.binary(f'fresh{i}')
        # Only node zero can donate in the late-loss fixture.
        donor=range(1) if late_loss else range(n)
        ys=[m.binary(f'donor{i}_{j}') for j in donor]
        if kind==2:
            amount=sum(y*k[j][-1] for j,y in zip(donor,ys))
        else:
            zs=[m.continuous(f'amount{i}_{j}',lb=0) for j in donor]
            for j,z in zip(donor,zs):
                y=ys[0] if duplicate else ys[j]
                m.subject_to(z<=1.2*y)
                m.subject_to(z<=k[j][-1])
            amount=sum(zs)
        m.subject_to(scale*(k[i][0]-1.2*f-amount)==0)
        m.subject_to(f+sum(ys)==1)
    return m


@pytest.mark.unit
@pytest.mark.parametrize('kind',[2,3])
def test_both_donor_formulations_publish_containing_bounds(kind):
    model=_donor_model(kind)
    match=_bound(model)
    assert match is not None and 1.2 <= match[1] < 1.3


@pytest.mark.unit
def test_reused_amount_selector_is_refused_before_indexing():
    assert _bound(_donor_model(3,duplicate=True)) is None


@pytest.mark.unit
def test_copy_contraction_uses_the_late_loss_of_potential_donors():
    assert _bound(_donor_model(2,late_loss=True)) is not None


@pytest.mark.unit
def test_scaled_amount_reload_pays_its_original_residual_allowance():
    # The exact fuel cap is 1.2; this tiny row scale admits much larger
    # original-space fuel and must never preserve the unprotected cap.
    value=_bound(_donor_model(3,scale=2.**-22))
    assert value is None or value[1]>2.


@pytest.mark.unit
def test_continuous_selector_copies_are_recognized_and_paid():
    from discopt.modeling.core import BinaryOp,UnaryOp,Variable
    model=_donor_model(2)
    # Replace the selectors in each reload expression by explicit free copies.
    index={id(v):v for v in model._variables if v.var_type.name in ('INTEGER','BINARY')}
    copies={key:model.continuous('copy_'+v.name,lb=-1e20,ub=1e20) for key,v in index.items()}
    for key,v in index.items(): model.subject_to(copies[key]==v)
    def replace(node):
        if type(node) is Variable: return copies.get(id(node),node)
        if type(node) is BinaryOp: return BinaryOp(node.op,replace(node.left),replace(node.right))
        if type(node) is UnaryOp: return UnaryOp(node.op,replace(node.operand))
        if type(node) is SumOverExpression: return SumOverExpression([replace(x) for x in node.terms])
        return node
    # Copy only rows involving initial fuel and a selector product, not aliases.
    for con in model._constraints[:]:
        body=con.body
        if type(body) is BinaryOp and 'fuel' in str(body) and 'donor' in str(body): con.body=replace(body)
    assert _bound(model) is not None


@pytest.mark.unit
def test_fixed_vector_solve_has_no_arbitrary_start_dependence():
    from discopt._relax.nuclear_certificate import Certificate,Refuse,spacing
    from discopt._relax.nuclear_root_bounds import _Work
    cert=Certificate([Fraction(1)]*2,[{0:Fraction(2)},{1:Fraction(1)}],
                     [Fraction(0)]*2,[Fraction(1)]*2,Fraction(1),Fraction(1),Fraction(1),
                     [Fraction(0)]*2,[Fraction(0)]*2,Fraction(0),Fraction(0),_Work(time.perf_counter()+5))
    assert cert.vector_bound([1.,1.])==2
    with pytest.raises(Refuse): cert.vector_bound([0.,0.])
    assert spacing([Fraction(3,5),Fraction(9,20),Fraction(1)])==Fraction(1,20)


@pytest.mark.unit
@pytest.mark.parametrize('deterministic, expected', [(False, 1.), (True, 40.)])
def test_proposal_lp_respects_deterministic_mode_and_the_caller_wall(monkeypatch, deterministic, expected):
    import dataclasses
    from types import SimpleNamespace
    import scipy.optimize
    from discopt import solver
    from discopt._relax.nuclear_certificate import Certificate
    from discopt._relax.nuclear_root_bounds import _Work

    original = solver._tuning
    monkeypatch.setattr(solver, '_tuning', lambda: dataclasses.replace(original(), deterministic=deterministic))
    monkeypatch.setattr(time, 'perf_counter', lambda: 100.)
    seen = []
    def proposal(*args, **kwargs):
        seen.append(kwargs['options']['time_limit'])
        return SimpleNamespace(success=False)
    monkeypatch.setattr(scipy.optimize, 'linprog', proposal)
    cert = Certificate([Fraction(1)]*2, [{0:Fraction(2)}, {1:Fraction(1)}],
                       [Fraction(0)]*2, [Fraction(1)]*2, Fraction(1), Fraction(1), Fraction(1),
                       [Fraction(0)]*2, [Fraction(0)]*2, Fraction(0), Fraction(0), _Work(150.))
    token = solver._ROLE1_DEADLINE.set(140.)
    try:
        assert cert._proposal_lp(Fraction(2)) == 2
    finally:
        solver._ROLE1_DEADLINE.reset(token)
    assert seen == [expected]*32


@pytest.mark.integration
@pytest.mark.parametrize('unbounded', [False, True])
def test_switch_on_preserves_non_nuclear_results_including_missing_bounds(monkeypatch, unbounded):
    """The feature neither enables another pass nor assumes a finite answer."""
    answers = []
    for enabled in ('0', '1', '0'):
        monkeypatch.setenv('DISCOPT_NUCLEAR_ROOT_BOUNDS', enabled)
        model = dm.Model()
        x = model.continuous('x', lb=0, ub=math.inf if unbounded else 1)
        model.minimize(-x)
        result = model.solve(time_limit=10, threads=1, deterministic=True, max_nodes=3)
        answers.append((result.status, result.objective, result.bound,
                        getattr(result, 'node_count', None), result.gap_certified))
    assert answers[0] == answers[1] == answers[2]
    if unbounded:
        assert answers[1][1] is None and answers[1][2] is None


@pytest.mark.unit
def test_native_accepted_reload_error_is_inside_the_published_bound():
    import numpy as np
    from discopt.validation.feasibility import verify_point
    rate = 2.**-30
    model = _donor_model(3, rate=rate)
    fuel = [1.2+5e-7-t*rate*.5 for t in range(3)]
    point = []
    for variable in model._variables:
        name = variable.name
        if name.startswith('fuel'):
            value = fuel[int(name.rsplit('_', 1)[1])]
        elif name.startswith('flux'):
            value = .5/fuel[int(name.rsplit('_', 1)[1])]
        elif name.startswith('eigen'):
            value = fuel[int(name[-1])]
        else:
            value = 1. if name.startswith('fresh') else 0.
        point.append(value)
    verdict = verify_point(model, np.asarray(point))
    assert verdict.ok, verdict.reason
    assert fuel[-1] > 1.2
    assert _bound(model)[1] >= fuel[-1]


@pytest.mark.unit
@pytest.mark.parametrize('old,valid', [(None, False), (100., False), (-3., True)])
def test_independent_bound_survives_none_or_invalid_solver_bound(old, valid):
    from discopt.modeling.core import SolveResult
    from discopt._relax.nuclear_root_bounds import retain_bound
    result = SolveResult(status='time_limit', objective=None, bound=old,
                         bound_valid=valid, gap_certified=False)
    assert retain_bound(result, -1.25)
    assert result.bound == result.root_bound == -1.25
    assert result.bound_valid and result.bound_source == 'root_relaxation'
    assert result.objective is None and result.gap is None and not result.gap_certified


@pytest.mark.unit
def test_independent_bound_preserves_a_stronger_valid_bound_and_infeasibility():
    from discopt.modeling.core import SolveResult
    from discopt._relax.nuclear_root_bounds import retain_bound
    result = SolveResult(status='time_limit', objective=None, bound=-1.,
                         bound_valid=True, bound_source='bnb_tree', gap_certified=False)
    assert not retain_bound(result, -1.25)
    assert result.bound == -1. and result.bound_source == 'bnb_tree'
    result = SolveResult(status='infeasible', objective=None, bound=None)
    assert not retain_bound(result, -1.25) and result.bound is None


@pytest.mark.unit
def test_nested_certificate_scopes_do_not_share_bounds(monkeypatch):
    import discopt.solver as solver
    from discopt.modeling.core import SolveResult
    monkeypatch.setenv('DISCOPT_NUCLEAR_ROOT_BOUNDS', '1')
    @solver._scoped_nuclear_bound
    def inner():
        solver._NUCLEAR_BOUND.set(-3.)
        return SolveResult(status='time_limit', gap_certified=False)
    @solver._scoped_nuclear_bound
    def outer():
        solver._NUCLEAR_BOUND.set(-7.)
        assert inner().bound == -3.
        assert solver._NUCLEAR_BOUND.get() == -7.
        return SolveResult(status='time_limit', gap_certified=False)
    assert outer().bound == -7.
    assert solver._NUCLEAR_BOUND.get() is None


@pytest.mark.unit
def test_proposal_allocation_failure_refuses_without_changing_the_model(monkeypatch):
    import scipy.optimize
    model, variable = _reload_model()
    before = float(variable.ub)
    def refuse(*args, **kwargs):
        raise MemoryError('simulated LP workspace refusal')
    monkeypatch.setattr(scipy.optimize, 'linprog', refuse)
    assert _bound(model) is None
    assert float(variable.ub) == before


@pytest.mark.unit
def test_unsupported_numeric_row_side_refuses():
    model, _ = _reload_model()
    model._constraints[0].rhs = None
    assert _bound(model) is None


@pytest.mark.integration
def test_clone_allocation_refusal_keeps_only_the_independent_certificate(monkeypatch):
    model = _donor_model(3)
    original_clone = model.clone
    calls = []
    def fail_once():
        if not calls:
            calls.append(True)
            raise MemoryError('simulated clone refusal')
        return original_clone()
    monkeypatch.setattr(model, 'clone', fail_once)
    monkeypatch.setenv('DISCOPT_NUCLEAR_ROOT_BOUNDS', '1')
    result = model.solve(time_limit=1, max_nodes=0, threads=1, deterministic=True)
    assert calls
    assert result.bound is not None and result.bound_valid
    assert result.bound <= -1.2
    assert all(float(v.ub) > 10 for v in model._variables if v.name.startswith('eigen'))


@pytest.mark.unit
def test_objective_cancellation_cannot_authorize_an_eigenvalue_floor():
    import numpy as np
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator
    model, eigenvalue = _reload_model()
    model.minimize((1e20*eigenvalue+eigenvalue)-1e20*eigenvalue-2*eigenvalue)
    point = np.zeros(len(model._variables))
    point[next(i for i,v in enumerate(model._variables) if v is eigenvalue)] = 1.
    assert TapeNLPEvaluator(model).evaluate_objective(point) == -2.
    assert _bound(model) is None


@pytest.mark.unit
@pytest.mark.parametrize('form', ['unit', 'zero', 'sum'])
def test_exact_unit_objective_programs_are_recognized(form):
    model, eigenvalue = _reload_model()
    expression = -1.*eigenvalue if form=='unit' else 0.-eigenvalue if form=='zero' else SumOverExpression([Constant(0.),-eigenvalue])
    model.minimize(expression)
    assert _bound(model) is not None
