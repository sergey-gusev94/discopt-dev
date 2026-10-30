"""Run the actual root multistart stage and consumer with controlled clocks.

The solve driver is large and always publishes a role-1 clock. Isolate its
complete guarded stage from the source AST to exercise absent/stale context
and exact clipping boundaries without reproducing the deadline expression.
The multistart loop, model, evaluator and candidate checks remain real; only
the surrounding tree state, entry decision and NLP backend are controlled.
This tests the stage boundary, not an end-to-end solve or a real-time bound.
"""

import ast
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from discopt import Model
from discopt import solver as S
from discopt.solvers import SolveStatus

_SOLVER_SOURCE = Path(S.__file__).read_text()


@pytest.fixture(scope="module")
def root_stage():
    tree = ast.parse(_SOLVER_SOURCE)
    # Select the whole guarded root stage, including its exception handler and
    # incumbent handoff. Do not copy or rebuild the production call expression.
    stages = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(term, ast.Attribute) and term.attr == "continuous_multistart"
            for term in ast.walk(node.test)
        )
    ]
    assert len(stages) == 1
    return compile(ast.Module(body=stages, type_ignores=[]), S.__file__, "exec")


@pytest.fixture(params=[1000.0, 283106.0], ids=["offset-1000", "offset-283106"])
def stage(request, monkeypatch, root_stage):
    now = [request.param]
    monkeypatch.setattr(S.time, "perf_counter", lambda: now[0])
    original = S._tuning()
    token = S._ROLE1_DEADLINE.set(None)
    model = Model()
    x = model.continuous("x", lb=0.0, ub=1.0)
    model.minimize(-(x * x))
    evaluator = S._make_evaluator(model)
    seen, injected, observed = [], [], []

    def run(deterministic, role1_delta, outer_delta, time_limit=60.0, entry_ok=True):
        start = now[0]
        monkeypatch.setattr(
            S, "_tuning", lambda: dataclasses.replace(original, deterministic=deterministic)
        )
        S._ROLE1_DEADLINE.set(None if role1_delta is None else start + role1_delta)

        def backend(ev, x0, *, options):
            seen.append(options.get("max_wall_time"))
            # Consume the full finite allowance so the real loop must stop at
            # expiry. Infinite/no-clock cases finish all deterministic starts.
            if options.get("max_wall_time") is not None:
                now[0] += options["max_wall_time"]
            point = np.array([0.5])
            return SimpleNamespace(x=point, objective=-0.25, status=SolveStatus.OPTIMAL)

        namespace = dict(vars(S))
        namespace.update(
            model=model,
            lb=np.array([0.0]),
            tree=SimpleNamespace(incumbent=lambda: None),
            evaluator=evaluator,
            _mc_lp_relaxer=object(),
            _model_is_convex=False,
            _lns_has_integers=False,
            _root_optimum_proven=lambda: False,
            _root_heur_nlp_entry_ok=lambda ev: entry_ok,
            _deadline=float("inf") if outer_delta is None else start + outer_delta,
            time_limit=time_limit,
            nlp_solver=None,
            _resolve_heuristic_backend=lambda name: backend,
            _observe_heur_nlp=observed.append,
            _inject_incumbent=lambda point, value: injected.append((point, value)),
            cl_list=[],
        )
        exec(root_stage, namespace)
        return seen, injected, observed

    yield run
    S._ROLE1_DEADLINE.reset(token)


@pytest.mark.parametrize(
    "deterministic,role1_delta,outer_delta,time_limit,expected_budget,expected_calls",
    [
        (True, 45.0, 45.0, 60.0, 3.0, 15),  # role 1 outlives normal 12 s stage
        (True, 0.125, 45.0, 60.0, 0.125, 1),  # role 1 clips before outer
        (True, 45.0, 0.25, 60.0, 0.25, 1),  # outer clips before role 1
        (True, None, 0.25, 60.0, 0.25, 1),  # None must not break numeric min
        (True, None, None, 60.0, None, 32),
        (
            True,
            45.0,
            None,
            60.0,
            3.0,
            15,
        ),  # role 1 still bounds an absent outer clock  # no clock: all starts
        (False, None, 45.0, 5.0, 2.0, 1),  # normal stage minimum
        (False, None, 45.0, 60.0, 3.0, 4),  # 12 s stage, 3 s backend cap
        (False, None, 45.0, 100.0, 3.0, 5),  # 15 s stage ceiling
        (False, 0.0, 0.25, 60.0, 0.25, 1),
        (
            False,
            None,
            None,
            60.0,
            3.0,
            4,
        ),  # normal cap applies without outer clock  # normal mode ignores role-1 context
    ],
)
def test_root_stage_runs_real_multistart(
    stage, deterministic, role1_delta, outer_delta, time_limit, expected_budget, expected_calls
):
    seen, injected, observed = stage(deterministic, role1_delta, outer_delta, time_limit)
    assert seen == [expected_budget] * expected_calls
    assert len(injected) == 1
    np.testing.assert_array_equal(injected[0][0], [0.5])
    assert injected[0][1] == -0.25
    assert observed == [sum(b or 0.0 for b in seen)]  # exceptions cannot pass silently


@pytest.mark.parametrize(
    "role1_delta,outer_delta", [(-1.0, 45.0), (0.0, 45.0), (0.03125, 45.0), (45.0, 0.0)]
)
def test_expired_stage_does_not_start_backend(stage, role1_delta, outer_delta):
    seen, injected, observed = stage(True, role1_delta, outer_delta)
    assert seen == []
    assert injected == []
    assert len(observed) == 1


def test_refused_root_entry_does_not_run_multistart(stage):
    seen, injected, observed = stage(True, 45.0, 45.0, entry_ok=False)
    assert (seen, injected, observed) == ([], [], [])
