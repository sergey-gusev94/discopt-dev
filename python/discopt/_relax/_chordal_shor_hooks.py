"""Import-selected delivery; ordinary solve entry frames are never extended.

A refused step returns before the existing solve begins. Certificates and their
uncapped crossing guards live outside the tree and survive invalid native bounds.
"""

from __future__ import annotations

import contextvars
import functools
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .chordal_shor import Budget, Refusal, check, local_proposal, recognize

_solve_owns_model: Callable = None  # assigned when the existing wrapper is replaced
_attach_block_duals: Callable = None

_STATES = contextvars.ContextVar("discopt_chordal_shor_states", default={})


@dataclass
class State:
    model: object
    problem: object
    certificate: object
    seconds: float
    crossed: bool = False
    acted: bool = False
    abs_gap_tolerance: float = 1e-6

    def observe(self, value):
        if self.certificate is None or value is None or not math.isfinite(float(value)):
            return
        from discopt.solvers._gap import bound_inversion_tolerance

        b = self.certificate.bound
        if b > float(value) + bound_inversion_tolerance(b, float(value), self.abs_gap_tolerance):
            if not self.crossed:
                logging.getLogger(__name__).warning(
                    "uncapped chordal Shor certificate crosses tolerance-accepted incumbent"
                )
            self.crossed = True


def _marker(applicable, acted, seconds):
    if os.environ.get("DISCOPT_FEATURE_MARKERS") != "1":
        return
    print(
        f"[feature] name=chordal-shor applicable={int(applicable)} "
        f"acted={int(acted)} seconds={max(0.0, seconds):.9f}"
    )


def _point(model, point):
    if point is None:
        return None
    if isinstance(point, dict):
        try:
            by_id = {id(k): value for k, value in point.items() if not isinstance(k, str)}
            return np.array(
                [float(by_id[id(v)] if id(v) in by_id else point[v.name]) for v in model._variables]
            )
        except (KeyError, ValueError, TypeError):
            return None
    try:
        a = np.asarray(point, dtype=float).ravel()
        return a if len(a) == len(model._variables) else None
    except (ValueError, TypeError):
        return None


def witness(model, point):
    x = _point(model, point)
    if x is None or not np.isfinite(x).all():
        return False
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.validation.feasibility import verify_point

    return bool(verify_point(model, x, evaluator=make_evaluator(model)).ok)


def prepare(model, args, kwargs):
    from discopt.modeling.core import _SOLVE_DEPTH, _SOLVE_OWNED_MODELS

    if (
        (_SOLVE_OWNED_MODELS.get() and _SOLVE_OWNED_MODELS.get() != {id(model)})
        or _SOLVE_DEPTH.get() > 1
        or len(args) > 1
        or kwargs.get("stream")
        or kwargs.get("solver") not in (None, "auto")
        or kwargs.get("tuning") is not None
        or kwargs.get("verify_incumbent") is False
        or any(
            kwargs.get(k) is not None
            for k in ("lazy_constraints", "incumbent_callback", "node_callback", "cut_callback")
        )
    ):
        return args, kwargs, None
    try:
        limit = float(args[0] if args else kwargs.get("time_limit", 3600.0))
    except (TypeError, ValueError):
        return args, kwargs, None
    if not math.isfinite(limit) or limit < 0:
        return args, kwargs, None
    # Early infeasibility is restricted to the benchmark's ordinary public
    # option profile. Other arguments still reach native validation; in
    # particular a proof must not swallow an invalid gap/option or warm start.
    can_infeasible = not (set(kwargs) - {"time_limit", "threads", "solver"}) and (
        kwargs.get("threads", 1) == 1
    )
    started = time.monotonic()
    budget = Budget(min(5.0, max(0.0, limit) * 0.1))
    try:
        problem = recognize(model, budget)
    except (Refusal, ValueError, TypeError, OverflowError, KeyError, AttributeError):
        spent = time.monotonic() - started
        _marker(False, False, spent)
        # A refused model keeps the native entry's budget contract bit-for-bit.
        # Recognition overhead is reported separately by the activity marker.
        return args, kwargs, None
    budget.work = 2_000_000
    certificate = None
    point = None
    infeasible = None
    from ._chordal_shor_ipm import available, propose

    supplied = kwargs.get(
        "initial_solution", kwargs.get("initial_point", getattr(model, "_initial_point", None))
    )
    witnesses = [
        supplied,
        getattr(kwargs.get("warm_start"), "x", None),
        getattr(getattr(model, "_last_solve_result", None), "x", None),
    ]
    has_witness = any(witness(model, value) for value in witnesses)
    try:
        proposal = propose(problem, budget)
        if proposal is not None:
            certificate = check(problem, *proposal, budget)
    except (Refusal, ValueError, ArithmeticError, RuntimeError):
        pass
    domain = None
    if not has_witness and can_infeasible and available():
        try:
            from ._chordal_shor_accept import accepted_domain

            domain = accepted_domain(model, problem, budget)
            ray = propose(
                problem,
                budget,
                elastic=True,
                bounds=domain[0],
                norms=domain[1],
                allowances=domain[2],
            )
            if ray is not None:
                infeasible = _contradiction(model, problem, ray, domain, budget, witnesses, point)
        except (Refusal, ValueError, ArithmeticError, RuntimeError):
            pass
    if certificate is None and infeasible is None:
        try:
            local = local_proposal(model, problem, budget)
            if local is not None:
                ll, dd, point = local
                certificate = check(problem, ll, dd, budget)
                has_witness = has_witness or witness(model, point)
                if not has_witness and can_infeasible:
                    from ._chordal_shor_accept import accepted_domain

                    if domain is None:
                        domain = accepted_domain(model, problem, budget)
                    infeasible = _contradiction(
                        model, problem, (ll, dd), domain, budget, witnesses, point
                    )
        except (Refusal, ValueError, ArithmeticError, RuntimeError):
            pass
    spent = time.monotonic() - started
    args, kwargs = _remaining(args, kwargs, limit, spent)
    if time.monotonic() >= budget.end:
        # A completed certificate may survive a later refused attempt, provided
        # its own check completed before the deadline. No late result is installed.
        pass
    if infeasible is not None:
        from discopt.modeling.core import SolveResult
        from discopt.solver import _presolve_infeasible_fields

        _marker(True, True, spent)
        result = SolveResult(
            status="infeasible",
            objective=None,
            bound=None,
            gap=None,
            x=None,
            node_count=0,
            wall_time=spent,
            gap_certified=True,
            **_presolve_infeasible_fields("chordal Shor certificate"),
        )
        result._chordal_shor_certificate = infeasible
        result._chordal_shor_signature = problem.signature
        model._last_solve_result = result
        return args, kwargs, result
    if certificate is not None and abs(certificate.bound) >= 1e19:
        certificate = None
    state = State(
        model,
        problem,
        certificate,
        spent,
        abs_gap_tolerance=float(kwargs.get("abs_gap_tolerance") or 1e-6),
    )
    _STATES.set({**_STATES.get(), id(model): state})
    return args, kwargs, None


def _contradiction(model, problem, ray, domain, budget, witnesses, point):
    candidate = check(
        problem,
        *ray,
        budget,
        objective_free=True,
        bounds=domain[0],
        norms=domain[1],
        allowances=domain[2],
    )
    if not candidate.infeasible:
        return None
    if any(witness(model, x) for x in witnesses) or witness(model, point):
        logging.getLogger(__name__).warning(
            "chordal Shor infeasibility proposal conflicts with a feasible witness; vetoed"
        )
        return None
    budget.charge()
    return candidate


def _remaining(args, kwargs, limit, spent):
    if args:
        return (max(0.0, limit - spent),) + args[1:], kwargs
    kwargs = dict(kwargs)
    kwargs["time_limit"] = max(0.0, limit - spent)
    return args, kwargs


def abandon(model):
    states = dict(_STATES.get())
    states.pop(id(model), None)
    _STATES.set(states)


def _objective_witness(model, point, objective):
    if not witness(model, point):
        return False
    from discopt._tape_nlp_evaluator import make_evaluator

    actual = float(make_evaluator(model).evaluate_objective(_point(model, point)))
    reported = float(objective)
    return (
        math.isfinite(actual)
        and math.isfinite(reported)
        and abs(actual - reported) <= (8 * max(math.ulp(actual), math.ulp(reported)))
    )


def complete(model, result):
    from discopt.modeling.core import SolveResult, objective_sense_sign

    state = _STATES.get().get(id(model))
    if state is None or not isinstance(result, SolveResult):
        return result
    certificate = state.certificate
    if certificate is not None:
        from discopt.solvers._gap import reported_gap

        sign = objective_sense_sign(model)
        internal = None if result.objective is None else sign * float(result.objective)
        state.observe(internal)
        native = (
            None if result.bound is None or not result.bound_valid else sign * float(result.bound)
        )
        installed = result.status != "infeasible" and (
            native is None or not math.isfinite(native) or certificate.bound > native
        )
        if installed:
            value = certificate.bound
            if internal is not None and math.isfinite(internal):
                value = min(value, internal)
            result.bound = sign * value
            result.bound_valid = True
            result.bound_source = "root_relaxation"
            state.acted = True
            if result.objective is not None:
                result.gap = reported_gap(float(result.objective), float(result.bound))
        if state.crossed:
            result.gap_certified = False
            if result.status in ("optimal", "infeasible"):
                result.status = "feasible" if result.objective is not None else "unknown"
        elif (
            installed
            and result.objective is not None
            and result.bound is not None
            and result.status
            in ("optimal", "feasible", "time_limit", "node_limit", "iteration_limit", "unknown")
            and _objective_witness(model, result.x, result.objective)
        ):
            gap_tol, abs_tol = getattr(result, "_judged_gap_tolerances", (1e-4, 1e-6)) or (
                1e-4,
                1e-6,
            )
            if (
                abs(float(result.objective) - float(result.bound)) <= abs_tol
                or reported_gap(float(result.objective), float(result.bound)) <= gap_tol
            ):
                result.gap_certified = True
                result.status = "optimal"
    result.wall_time = (result.wall_time or 0.0) + state.seconds
    _marker(True, state.acted, state.seconds)
    return result


class _Tree:
    def __init__(self, native, state):
        self._native = native
        self._state = state

    def __getattr__(self, name):
        value = getattr(self._native, name)
        if not callable(value):
            return value

        def call(*args, **kwargs):
            answer = value(*args, **kwargs)
            incumbent = self._native.incumbent()
            if incumbent is not None:
                self._state.observe(incumbent[1])
            if name == "initialize" and not self._state.crossed:
                self._native.seed_root_bound(self._state.certificate.bound)
                self._state.acted = True
            return answer

        return call


def tree_factory(native):
    def create(*args, **kwargs):
        tree = native(*args, **kwargs)
        from discopt.modeling.core import _SOLVE_DEPTH, _SOLVE_OWNED_MODELS

        state = next(reversed(_STATES.get().values()), None)
        if (
            state is None or state.certificate is None
            or _SOLVE_DEPTH.get() != 1
            or _SOLVE_OWNED_MODELS.get() != {id(state.model)}
            or not args or args[0] != len(state.problem.bounds)
        ):
            return tree
        # No map through a factorable objective rewrite is guessed. Native
        # spatial bounds include the original minimization offset.
        if id(state.model._objective) != state.problem.signature[2] or len(
            state.model._variables
        ) != len(state.problem.bounds):
            return tree
        if tuple(id(v) for v in state.model._variables) != tuple(
            x[0] for x in state.problem.signature[0]
        ):
            return tree
        return _Tree(tree, state)

    # A function would become a bound method if a native client stores this
    # factory on a class. partial preserves the original class-call contract.
    return functools.partial(create)


def owner_wrapper(fn):
    # This replaces an EXISTING ownership wrapper, rather than adding a solve
    # frame. Locals/free variables and stack are tested against the frozen baseline.
    from discopt.modeling import core

    globals()["_attach_block_duals"] = core._attach_block_duals
    globals()["_solve_owns_model"] = core._solve_owns_model

    @functools.wraps(fn)
    def wrapper(model, *args, **kwargs):
        with _solve_owns_model(model) as owner:
            if owner:
                args, kwargs, result = prepare(model, args, kwargs)
            else:
                result = None
            try:
                if result is None:
                    result = fn(model, *args, **kwargs)
            except BaseException:
                if owner:
                    abandon(model)
                raise
        if owner:
            try:
                result = complete(model, result)
            finally:
                abandon(model)
        if owner and getattr(result, "_problem_fingerprint", None) is not None:
            from discopt._evaluator_cache import solution_state_fingerprint

            setattr(result, "_problem_fingerprint", solution_state_fingerprint(model))
        if owner:
            _attach_block_duals(model, result)
        return result

    return wrapper
