"""Certificate, numerical boundary, result provenance and import-time off contract."""

import functools
import inspect
import json
import os
import re
import subprocess
import sys
import time
import tracemalloc
from fractions import Fraction as Q

import numpy as np
import pytest
from discopt import Model
from discopt._relax.pedigree_lifting import (
    Refuse,
    facets,
    final_check,
    install,
    plan,
)


def family():
    m = Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    m.minimize(-x[0] + x[1])
    m.subject_to(x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[0] * x[2] + x[1] * x[2] <= 1)
    m.subject_to(x[0] + x[1] + x[2] == 1)
    return m


def test_joint_hull_at_all_integer_states():
    for n in range(1, 9):
        for selected in (False, True):
            fs = facets(selected, n)
            for x in range(2 if selected else 1):
                for k in range(n + 1):
                    assert max(a * x + b * k - c for a, b, c in fs) == (2 * x + k) ** 2


def test_near_tolerance_extension_and_exact_projection():
    p = plan(family(), time.perf_counter() + 10)
    assert float(p.delta) == pytest.approx(28e-6)
    y = [Q(1) + Q(1, 10**6), -Q(1, 10**6), Q(0)]
    # Choose epigraph minima for both founders; all exported rows hold exactly.
    ext = y + [max(a * y[f] + b * y[2] - c for a, b, c in facets(True, 1)) for f in range(2)]
    for row, side, _ in p.rows[:5]:
        assert sum(v * ext[i] for i, v in row.items()) <= side
    assert sum(v * ext[i] for i, v in p.rows[4][0].items()) <= p.rows[4][1]


def test_refusals():
    m = family()
    # A side arbitrarily below the next lattice level cannot be certified.
    m._constraints[0].body = m._constraints[0].body + 1e-11
    with pytest.raises(Refuse, match="parity margin"):
        plan(m, time.perf_counter() + 10)
    m = family()
    m._constraints[0].body = m._constraints[0].body + 0.01 * m._variables[0] * m._variables[1]
    with pytest.raises(Refuse, match="quarter grid"):
        plan(m, time.perf_counter() + 10)
    with pytest.raises(Refuse, match="budget"):
        plan(family(), time.perf_counter() - 1)


@pytest.mark.parametrize("drift", [-2e-7, 2e-7])
@pytest.mark.parametrize("maximize", [False, True])
def test_final_bound_uses_actual_drift_both_senses(drift, maximize):
    p = plan(family(), time.perf_counter() + 10)
    p.maximize = maximize
    z = 1.0 if maximize else -1.0
    raw = np.array([1.0, 0.0, 0.0, 4.0, 0.0, z + drift])
    r, obj, lower, error = final_check(p, raw, z + drift, z - 0.1, 1e-6)
    assert obj == Q(z)
    assert lower <= obj - error - Q(1e-6)
    assert list(r) == [1, 0, 0]
    # Earlier invalid incumbents are irrelevant to this pure final-state check.
    bad = raw.copy()
    bad[:3] = [1, 1, 1]
    with pytest.raises(Refuse, match="original row"):
        final_check(p, bad, z + drift, z - 0.1, 1e-6)
    assert final_check(p, raw, z + drift, z - 0.1, 1e-6)[1] == obj


def test_missing_bound_wrong_incumbent_and_uncertain_original_refuse():
    p = plan(family(), time.perf_counter() + 10)
    raw = np.array([1.0, 0.0, 0.0, 4.0, 0.0, -1.0])
    with pytest.raises(Refuse):
        final_check(p, raw, -1, None, 1e-6)
    with pytest.raises(Refuse, match="cutoff incumbent"):
        final_check(p, raw, -2, -3, 1e-6)
    with pytest.raises(Refuse, match="sentinel"):
        final_check(p, raw, -1, 1e20, 1e-6)
    with pytest.raises(Refuse, match="above incumbent"):
        final_check(p, raw, -1, 0, 1e-6)
    p.original_rows.append(({(0,): Q(1)}, Q(1) - Q(1, 10**12), "<="))
    with pytest.raises(Refuse, match="exactly"):
        final_check(p, raw, -1, -2, 1e-6)


def test_remaining_time_fallback_and_no_mutation(monkeypatch):
    import discopt._relax.pedigree_lifting as feature

    m = family()
    constraints, variables = list(m._constraints), list(m._variables)
    received = []

    def original(model, time_limit=10.0):
        received.append(time_limit)
        return "fallback"

    def fail(*args):
        time.sleep(0.01)
        raise Refuse("invalid final rounding")

    monkeypatch.setattr(feature, "attempt", fail)
    assert install(original)(m, time_limit=10) == "fallback"
    assert 0 < received[0] < 9.995
    assert all(a is b for a, b in zip(m._constraints, constraints))
    assert all(a is b for a, b in zip(m._variables, variables))


def test_off_entry_point_code_and_frames_equal_baseline():
    # No hot solve source is edited: a disabled import returns every baseline
    # decorator and the innermost solve bytecode untouched.
    import discopt.solver as solver
    from discopt.modeling.core import Model

    assert inspect.unwrap(Model.solve).__code__.co_name == "solve"
    if os.environ.get("DISCOPT_PEDIGREE_LIFTING") != "1":
        assert "pedigree_lifting" not in solver.solve_model.__code__.co_filename


def _fresh_attempt(options, conflict=False):
    # HiGHS owns one process-wide thread scheduler. The adapter requests one
    # thread and refuses an incompatible existing scheduler, without resetting
    # other users' state. Test the fresh solve in its promised fresh context.
    script = (
        "import json,time,highspy\n"
        "from discopt import Model\n"
        "from discopt._relax.pedigree_lifting import plan,attempt,Refuse\n"
        + inspect.getsource(family)
        + "\nm=family();t=time.perf_counter();p=plan(m,t+10)\n"
    )
    if conflict:
        script += (
            "h=highspy.Highs();h.setOptionValue('output_flag',False);"
            "h.setOptionValue('threads',2);h.addVar(0,1);h.run()\n"
        )
    script += (
        "try:\n"
        f" r=attempt(m,p,{options!r},t+10)\n"
        " print(json.dumps(dict(status=r.status,objective=r.objective,bound=r.bound,"
        "gap=r.gap,certified=r.gap_certified)))\n"
        "except Refuse as exc:\n"
        " print(json.dumps(dict(refused=str(exc))))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], text=True, capture_output=True, check=True, timeout=30
    )
    return json.loads(out.stdout.splitlines()[-1])


def test_live_fresh_backend_checked_result():
    import highspy

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    r = _fresh_attempt({})
    assert r["objective"] == -1
    assert r["bound"] <= -1
    assert r["status"] in ("optimal", "feasible")


def test_zero_requested_gap_is_not_replaced_by_default():
    import highspy

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    r = _fresh_attempt({"gap_tolerance": 0.0, "abs_gap_tolerance": 0.0})
    assert r["status"] == "feasible"
    assert r["gap"] > 0
    assert not r["certified"]


def test_incompatible_backend_scheduler_refuses_without_resetting_it():
    import highspy

    if highspy.Highs().version() != "1.15.1":
        pytest.skip("version-specific cutoff adapter")
    assert _fresh_attempt({}, conflict=True) == {"refused": "backend error"}


def test_remaining_affine_rows_have_an_independent_rounding_contract():
    m = family()
    m.subject_to(0.1 * m._variables[0] <= 1)
    with pytest.raises(Refuse, match="affine row grid"):
        plan(m, time.perf_counter() + 10)
    m = family()
    x = m._variables[0]
    m.subject_to(2**60 * x + x - 2**60 * x <= 0)
    with pytest.raises(Refuse, match="repeated linear column"):
        plan(m, time.perf_counter() + 10)


def test_variable_budget_refuses_before_building_capture_tables():
    m = Model()
    m.binary("many", shape=(1_000_001,))
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    initial, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    try:
        with pytest.raises(Refuse, match="variable budget"):
            plan(m, time.perf_counter() + 10)
        _, peak = tracemalloc.get_traced_memory()
        assert peak - initial < 1_000_000
    finally:
        if not tracing:
            tracemalloc.stop()


def test_attempt_fallback_preserves_keyword_scopes(monkeypatch):
    import discopt._relax.pedigree_lifting as feature

    seen = []

    def body(model, time_limit=10.0, deterministic=False):
        return "ordinary"

    @functools.wraps(body)
    def original(*args, **kwargs):
        seen.append((args, kwargs))
        return body(*args, **kwargs)

    def fail(*args):
        raise Refuse("final incumbent refused")

    monkeypatch.setattr(feature, "attempt", fail)
    m = family()
    assert install(original)(m, time_limit=10.0, deterministic=True) == "ordinary"
    args, kw = seen[0]
    assert len(args) == 1 and args[0] is m
    assert kw["deterministic"] is True
    assert 0 < kw["time_limit"] < 10


def test_fast_refusal_keeps_budget_and_json_stdout_clean(capsys):
    seen = []

    def original(model, time_limit=20.0, deterministic=False):
        seen.append((time_limit, deterministic))
        return "ordinary"

    m = Model()
    m.continuous("x", lb=0, ub=1)
    assert install(original)(m, time_limit=20.0, deterministic=True) == "ordinary"
    assert seen == [(20.0, True)]
    output = capsys.readouterr()
    assert output.out == ""
    assert re.fullmatch(
        r"\[feature\] name=pedigree-lifting applicable=0 acted=0 seconds=[0-9.]+\n", output.err
    )
