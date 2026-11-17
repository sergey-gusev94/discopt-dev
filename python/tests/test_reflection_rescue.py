"""Original-assignment oracles and public/source contracts for reflection rescue."""

import math
import os
import random
import re
import subprocess
import sys
import time

import discopt.modeling as dm
import pytest
from discopt.solvers import reflection_rescue as rr


def _spin_term(polynomial, support, coefficient):
    mask = sum(1 << i for i in support)
    subset = mask
    while True:
        polynomial[subset] = polynomial.get(subset, 0) + coefficient * (-2) ** subset.bit_count()
        if not subset:
            break
        subset = (subset - 1) & mask


def _oracle(polynomial, n):
    return min(
        sum(c for mask, c in polynomial.items() if mask & assignment == mask)
        for assignment in range(1 << n)
    )


def _chain(*, carrier=False, maximize=False):
    model = dm.Model("reflection source class")
    x = [model.binary(f"x{i}") for i in range(25)]
    energy = sum((2 * x[i] - 1) * (2 * x[i + 1] - 1) for i in range(24))
    energy -= (2 * x[0] - 1) * (2 * x[24] - 1)
    if carrier:
        z = model.continuous("z", lb=-math.inf, ub=math.inf)
        model.subject_to(energy <= z)
        model.minimize(z)
    elif maximize:
        model.maximize(-energy)
    else:
        model.minimize(energy)
    return model, x


def _attempt(model):
    started = time.perf_counter()
    return rr.try_reflection_rescue(model, started=started, deadline=started + 30)


def test_small_reflection_kernels_match_all_original_assignments():
    rng = random.Random(7901)
    comparisons = 0
    for n in range(3, 11):
        for _ in range(8):
            polynomial = {0: rng.randrange(-7, 8)}
            for i in range(n - 1):
                _spin_term(polynomial, (i, i + 1), rng.choice((-3, -1, 1, 4)))
            for _ in range(3):
                degree = rng.choice((2, 4)) if n >= 4 else 2
                _spin_term(polynomial, rng.sample(range(n), degree), rng.choice((-2, 1, 3)))
            polynomial = {m: c for m, c in polynomial.items() if c}
            value, point, stats = rr.minimize(polynomial, n, production=False)
            assignment = sum(bit << i for i, bit in enumerate(point))
            assert value == _oracle(polynomial, n)
            assert value == sum(c for m, c in polynomial.items() if m & assignment == m)
            assert all(point[pivot] == 0 for pivot in stats["pivots"])
            assert stats["bytes"] <= 160 << 20
            comparisons += 1
    assert comparisons == 64


def test_two_independent_reflections_and_signed_long_stage_traceback():
    polynomial = {0: -13}
    for i in range(8):
        _spin_term(polynomial, (i, i + 2), (-1) ** i * (i + 1))
    _spin_term(polynomial, (0, 2, 6, 8), -4)
    _spin_term(polynomial, (1, 3, 7, 9), 7)
    value, point, stats = rr.minimize(polynomial, 10, production=False)
    assert stats["reflections"] == 2
    assert len(stats["pivots"]) == 2
    assert value == _oracle(polynomial, 10)
    assert any(point)


@pytest.mark.parametrize(
    "carrier,maximize,expected", [(False, False, -25), (True, False, -25), (False, True, 25)]
)
def test_original_source_attainment_and_objective_sense(carrier, maximize, expected):
    model, x = _chain(carrier=carrier, maximize=maximize)
    original = (tuple(model._variables), tuple(model._constraints), model._objective)
    answer = _attempt(model)
    assert answer is not None
    assert answer.status == "optimal"
    assert answer.objective == answer.bound == expected
    assert answer.node_count == 0 and answer.bound_source == "exact_search"
    assert answer.bound_valid and answer.gap_certified
    assert original == (tuple(model._variables), tuple(model._constraints), model._objective)
    assert all(float(answer.x[v.name]) in (0, 1) for v in x)


def test_extra_row_is_not_removed_by_objective_symmetry():
    model, x = _chain()
    model.subject_to(sum(x) == 12)
    assert _attempt(model) is None


@pytest.mark.parametrize("hidden", ["log_zero", "division_zero", "zero_power", "continuous_square"])
def test_domain_operands_and_continuous_carrier_are_not_boolean_erased(hidden):
    model, x = _chain(carrier=hidden == "continuous_square")
    if hidden == "continuous_square":
        z = model._variables[-1]
        model._constraints[0].body = model._constraints[0].body + z * z - z * z
    else:
        expression = {
            "log_zero": 0 * dm.log(x[0]),
            "division_zero": 0 * (1 / x[0]),
            "zero_power": dm.log(x[0]) ** 0,
        }[hidden]
        model.minimize(model._objective.expression + expression)
    assert _attempt(model) is None


@pytest.mark.parametrize("mutation", ["objective", "domain", "row", "column"])
def test_changed_original_source_cannot_reuse_old_search(monkeypatch, mutation):
    model, x = _chain(carrier=mutation == "row")
    original = rr.minimize

    def changed(*args, **kwargs):
        answer = original(*args, **kwargs)
        if mutation == "objective":
            model.minimize(model._objective.expression - 1)
        elif mutation == "domain":
            x[0].ub = 0
        elif mutation == "row":
            model._constraints[0].body = model._constraints[0].body - 1
        else:
            model.binary("new_owner")
        return answer

    monkeypatch.setattr(rr, "minimize", changed)
    assert _attempt(model) is None


def test_unsupported_shape_and_noninteger_source_refuse():
    model = dm.Model()
    x = model.binary("vector", shape=(25,))
    model.minimize(sum((2 * x[i] - 1) * (2 * x[i + 1] - 1) for i in range(24)))
    assert _attempt(model) is None
    model, _ = _chain()
    model.minimize(0.25 * model._objective.expression)
    assert _attempt(model) is None


def test_missing_symmetry_and_unfinished_search_supply_no_result():
    model, x = _chain()
    model.minimize(model._objective.expression + x[0])
    assert _attempt(model) is None
    polynomial = {}
    for i in range(24):
        _spin_term(polynomial, (i, i + 1), 1)
    with pytest.raises(rr.Refusal, match="search allowance"):
        rr.minimize(polynomial, 25, rr.Budget(search=2_000_000_000), production=False)
    with pytest.raises(rr.Refusal, match="deadline"):
        rr.minimize(polynomial, 25, rr.Budget(deadline=0))
    with pytest.raises(rr.Refusal, match="source mass|integer degree-four"):
        rr.minimize({0: 1 << 30, 3: 1}, 25)


def test_wide_source_fanout_is_rejected_before_iteration():
    model, _ = _chain()
    expression = dm.sum([model._objective.expression])

    # SumOverExpression owns a mutable child list. A hostile changed source
    # must fail its length check before visiting or allocating child signatures.
    class Oversized:
        def __len__(self):
            return 4097

        def __iter__(self):
            raise AssertionError("oversized source iterated")

    if type(expression) is not rr.SumOverExpression:
        expression = rr.SumOverExpression([model._objective.expression])
    expression.terms = Oversized()
    model.minimize(expression)
    assert _attempt(model) is None


@pytest.mark.parametrize("erasure", ["direct", "zero", "power"])
def test_unsupported_unary_opcode_never_becomes_a_proof(erasure):
    model, _ = _chain()
    unsupported = rr.UnaryOp("-", rr.Constant(0))
    extra = {"direct": unsupported, "zero": 0 * unsupported, "power": unsupported**0}[erasure]
    model.minimize(model._objective.expression + extra)
    assert _attempt(model) is None


def test_scalar_explicit_sum_is_checked_through_its_children():
    model, _ = _chain()
    model.minimize(rr.SumOverExpression([model._objective.expression, rr.Constant(0)]))
    assert getattr(model._objective.expression, "shape", None) is None
    answer = _attempt(model)
    assert answer is not None and answer.objective == -25


def test_unsupported_objective_sense_is_refused():
    model, _ = _chain()
    model._objective.sense = "minimize"
    assert _attempt(model) is None


@pytest.mark.parametrize("api", ["model", "direct"])
@pytest.mark.parametrize(
    "options",
    [
        {"nlp_bb": False},
        {"initial_point": {"x0": 0}},
        {"warm_start": {"x": [0] * 25}},
        {"subnlp_backend": "ipopt"},
        {"subnlp_options": {}},
        {"pounce_scaling": {}},
        {"batch_size": 8},
        {"cutting_planes": True},
        {"partitions": 1},
    ],
)
def test_consumed_named_controls_keep_their_ordinary_contract(monkeypatch, api, options):
    import discopt.solver as solver

    class Continued(Exception):
        pass

    def ordinary(*args, **kwargs):
        raise Continued("ordinary dispatch reached")

    def forbidden(*args, **kwargs):
        raise AssertionError("explicit option bypassed by reflection proof")

    monkeypatch.setattr(solver, "_declared_box_tightening", ordinary)
    monkeypatch.setattr(rr, "try_reflection_rescue", forbidden)
    outcomes = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("DISCOPT_REFLECTION_RESCUE", enabled)
        model, _ = _chain()
        call = model.solve if api == "model" else lambda **kw: solver.solve_model(model, **kw)
        try:
            call(time_limit=60, **options)
        except (Continued, ValueError, TypeError) as error:
            outcomes.append((type(error), str(error)))
        else:
            pytest.fail("ordinary-dispatch marker was not reached")
    assert len(outcomes) == 2 and outcomes[0] == outcomes[1]


def test_explicit_tuning_keeps_the_ordinary_route(monkeypatch):
    import discopt.solver as solver
    from discopt.solver_tuning import SolverTuning

    class Continued(Exception):
        pass

    def ordinary(*args, **kwargs):
        raise Continued

    monkeypatch.setenv("DISCOPT_REFLECTION_RESCUE", "1")
    monkeypatch.setattr(solver, "_declared_box_tightening", ordinary)
    monkeypatch.setattr(rr, "try_reflection_rescue", lambda *a, **k: pytest.fail("tuning bypass"))
    model, _ = _chain()
    with pytest.raises(Continued):
        model.solve(time_limit=60, tuning=SolverTuning())


def test_public_exact_option_and_validation_order(monkeypatch):
    monkeypatch.setenv("DISCOPT_REFLECTION_RESCUE", "1")
    model, _ = _chain()
    answer = model.solve(time_limit=60, deterministic=True)
    assert answer.objective == answer.bound == -25
    assert answer.algorithm_route == "reflection-rescue: exact Boolean section"
    assert answer.node_count == 0
    with pytest.raises(ValueError):
        model.solve(time_limit=60, branching_rule="invalid-reflection-selector")


def test_public_nl_roundtrip_uses_the_exact_option(monkeypatch, tmp_path):
    monkeypatch.setenv("DISCOPT_REFLECTION_RESCUE", "1")
    model, _ = _chain()
    path = tmp_path / "reflection.nl"
    model.to_nl(str(path))
    loaded = dm.from_nl(str(path))
    answer = loaded.solve(time_limit=60, deterministic=True)
    assert answer.objective == answer.bound == -25
    assert answer.solver_stats["reflection_rescue/solved"] == 1


def test_disabled_switch_does_not_import_optional_feature():
    code = """
import sys
import discopt.modeling as dm
m=dm.Model(); x=m.continuous('x',lb=0,ub=1); m.minimize(x)
r=m.solve(time_limit=60)
assert r.objective==0
assert 'discopt.solvers.reflection_rescue' not in sys.modules
print('one disabled-route assertion executed')
"""
    environment = dict(os.environ, DISCOPT_REFLECTION_RESCUE="0", DISCOPT_MILP_CONCURRENT_CROSS="0")
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=environment,
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    assert "one disabled-route assertion executed" in result.stdout


def test_marker_line_reports_the_gate_once_per_solve(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    # These hooks run first and would print their own refusal lines.
    monkeypatch.setenv("DISCOPT_INTEGER_QUADRATIC", "0")
    monkeypatch.setenv("DISCOPT_GRID_COUNTS", "0")
    monkeypatch.setenv("DISCOPT_BINARY_ALIASES", "0")
    monkeypatch.setenv("DISCOPT_REFLECTION_RESCUE", "1")
    model, _ = _chain()
    assert model.solve(time_limit=60).bound_source == "exact_search"
    lines = [
        ln for ln in capfd.readouterr().out.splitlines()
        if ln.startswith("[feature] name=reflection-rescue ")
    ]
    assert len(lines) == 1
    assert re.fullmatch(
        r"\[feature\] name=reflection-rescue applicable=1 acted=1 seconds=\d+\.\d+", lines[0]
    )


def test_marker_line_says_a_refused_model_is_not_applicable(monkeypatch, capfd):
    monkeypatch.setenv("DISCOPT_FEATURE_MARKERS", "1")
    model = dm.Model()
    model.minimize(model.continuous("x", lb=0, ub=1))
    start = time.perf_counter()
    assert rr.try_reflection_rescue(model, started=start, deadline=start + 1) is None
    assert "name=reflection-rescue applicable=0 acted=0 " in capfd.readouterr().out
