"""Bounded exact source certificate for disjoint reciprocal one-hot groups.

The price is an untrusted proposal. Only complete dual inequalities AND a
complete original feasible point attaining the bound authorize a result.
No source, point or admission state survives the call. Model.solve owns the
switch, entry clock and option gating; this module is not imported when OFF.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction
from functools import wraps

import numpy as np

from discopt._feature_markers import feature_marker
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    ObjectiveSense,
    SolveResult,
    UnaryOp,
    Variable,
    VarType,
)

# Fixed private refusal caps, checked before traversal/allocation/arithmetic.
_MAX_COLUMNS = 2048
_MAX_ROWS = 2048
_MAX_WORK = 300_000
_MAX_DEPTH = 128
_MAX_BITS = 256
_PRICE = 455


class _CertificateResult(SolveResult):
    """Private provenance for a result produced by this checked proof path.

    Ordinary fallback returns SolveResult. Keep provenance independent of its
    public route/status metadata, including when a nested solve returns early.
    """


class _Refuse(Exception):
    pass


class _SourceChanged(ValueError):
    """Abort this solve rather than solving a temporary source on fallback."""

    def __init__(self, message="Model source changed during native certificate validation"):
        super().__init__(message)


def _stamp_timing(result, before, started, keep_reported=False):
    """Use the solver's existing FFI buckets, including the final owner work.

    With ``keep_reported``, for an ordinary result after a refused attempt, no
    figure falls below what the ordinary solve reported: it may credit work the
    buckets do not see, such as an attempt billed to its wall time.
    """
    from discopt import _timing

    def reported(name):
        value = getattr(result, name, None) if keep_reported else None
        return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else 0.0

    spent = _timing.since(before)
    result.wall_time = max(time.perf_counter() - started, reported("wall_time"))
    result.rust_time = min(
        max(spent["rust"] + spent["pounce"], reported("rust_time")), result.wall_time
    )
    result.pounce_time = min(max(spent["pounce"], reported("pounce_time")), result.rust_time)
    result.python_time = max(0.0, result.wall_time - result.rust_time)
    result.jax_time = min(max(spent["jax"], reported("jax_time")), result.python_time)


def _timed_native(method):
    """Charge actual tape callbacks using their declared native bucket."""
    from discopt import _timing

    @wraps(method)
    def call(*args, **kwargs):
        with _timing.charge("rust"):
            return method(*args, **kwargs)

    return call


def _unsupported(model):
    from discopt.validation.feasibility import has_declared_logic

    return (
        model._objective is None
        or model._objective.sense is not ObjectiveSense.MINIMIZE
        or getattr(model._objective, "_is_placeholder", False)
        or model._builder is not None
        or model._parameters
        or model._num_builder_constraint_rows()
        or model._builder_linear_objective is not None
        or model._builder_quadratic_objective is not None
        or model._complementarities
        or model._simplex_lowerings
        or model._implied_integer_auxes
        or model._free_by_construction
        or model._atan2_preconditions
        or model._piecewise_domains
        or model._gdp_factory_disjunctions
        or model._gdp_factory_disjuncts
        or has_declared_logic(model)
    )


def inside_solve_model():
    """Whether this thread is inside a ``solve_model`` call.

    ``debug.outermost_solve`` keeps that depth for every ``solve_model``. Owning
    a model is not the same: other entry points, such as ``nonlinear_to_pwl``'s
    solve, own a model without starting a solve.
    """
    from discopt import debug

    return getattr(debug._TLS, "depth", 0) > 0


def outer_deadline_passed(enclosed):
    """Whether an enclosing solve's deadline has passed.

    The role-1 deadline and the process-global deadline belong to an enclosing
    ``solve_model``, which scopes them. Outside any solve they can only be values
    another caller left behind, so they are ignored there.
    """
    if not enclosed:
        return False
    from discopt._relax.deadline import deadline_exceeded
    from discopt.solver import _role1_remaining

    left = _role1_remaining()
    return deadline_exceeded() or (left is not None and left <= 0)


class _Budget:
    def __init__(self, deadline, enclosed=True):
        self.deadline = deadline
        self.enclosed = enclosed
        self.work = 0

    def expired(self):
        return time.perf_counter() >= self.deadline or outer_deadline_passed(self.enclosed)

    def charge(self, n=1):
        self.work += n
        if self.work > _MAX_WORK or self.expired():
            raise _Refuse

    def number(self, value):
        self.charge()
        if np.ndim(value) != 0:
            raise _Refuse
        value = float(value)
        if not math.isfinite(value) or abs(value) >= 1e19:
            raise _Refuse
        n, d = value.as_integer_ratio()
        if max(abs(n).bit_length(), d.bit_length()) > _MAX_BITS:
            raise _Refuse
        return Fraction(n, d)

    def op(self, a, b, op):
        self.charge()
        # Bound unreduced temporaries as well as results, BEFORE Fraction work.
        an, ad = abs(a.numerator).bit_length(), a.denominator.bit_length()
        bn, bd = abs(b.numerator).bit_length(), b.denominator.bit_length()
        if op in ("+", "-"):
            size = max(an + bd, bn + ad) + 1
        else:
            size = max(an + (bd if op == "/" else bn), ad + (bn if op == "/" else bd))
        if max(size, ad + bd if op in ("+", "-") else 0) > _MAX_BITS:
            raise _Refuse
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if not b:
            raise _Refuse
        return a / b


def _affine(node, columns, budget, depth=0):
    """Exact scalar affine grammar; every dictionary entry copied is charged."""
    budget.charge()
    if depth > _MAX_DEPTH:
        raise _Refuse
    if type(node) is Variable:
        if id(node) not in columns:
            raise _Refuse
        return {columns[id(node)]: Fraction(1)}, Fraction(0)
    if type(node) is Constant:
        return {}, budget.number(node.value)
    if type(node) is UnaryOp and node.op == "neg":
        a, c = _affine(node.operand, columns, budget, depth + 1)
        budget.charge(len(a))
        return {i: -v for i, v in a.items()}, -c
    if type(node) is not BinaryOp or node.op not in ("+", "-", "*", "/"):
        raise _Refuse
    a, c = _affine(node.left, columns, budget, depth + 1)
    b, d = _affine(node.right, columns, budget, depth + 1)
    if node.op in ("+", "-"):
        c = budget.op(c, d, node.op)
        for i, v in b.items():
            a[i] = budget.op(a.get(i, Fraction(0)), v, node.op)
            if not a[i]:
                del a[i]
        return a, c
    if node.op == "*":
        if a and b:
            raise _Refuse
        if not a:
            a, c, d = b, d, c
        return {i: budget.op(v, d, "*") for i, v in a.items()}, budget.op(c, d, "*")
    if b or not d:
        raise _Refuse
    return {i: budget.op(v, d, "/") for i, v in a.items()}, budget.op(c, d, "/")


def _objective(node, columns, budget, costs, depth=0, sign=1):
    budget.charge()
    if depth > _MAX_DEPTH:
        raise _Refuse
    if type(node) is BinaryOp and node.op in ("+", "-"):
        _objective(node.left, columns, budget, costs, depth + 1, sign)
        _objective(node.right, columns, budget, costs, depth + 1, -sign if node.op == "-" else sign)
    elif type(node) is UnaryOp and node.op == "neg":
        _objective(node.operand, columns, budget, costs, depth + 1, -sign)
    elif (
        type(node) is BinaryOp
        and node.op == "/"
        and type(node.left) is Constant
        and type(node.right) is Variable
        and id(node.right) in columns
    ):
        i = columns[id(node.right)]
        value = budget.number(node.left.value) * sign
        costs[i] = budget.op(costs.get(i, Fraction(0)), value, "+")
    else:
        # No implicit carrier, linear objective, offset, power or unknown scale.
        raise _Refuse


def _value(node, columns, point, budget, depth=0):
    """Separate full original expression evaluation, without the affine forms."""
    budget.charge()
    if depth > _MAX_DEPTH:
        raise _Refuse
    if type(node) is Variable and id(node) in columns:
        return point[columns[id(node)]]
    if type(node) is Constant:
        return budget.number(node.value)
    if type(node) is UnaryOp and node.op == "neg":
        return -_value(node.operand, columns, point, budget, depth + 1)
    if type(node) is BinaryOp and node.op in ("+", "-", "*", "/"):
        a = _value(node.left, columns, point, budget, depth + 1)
        b = _value(node.right, columns, point, budget, depth + 1)
        return budget.op(a, b, node.op)
    raise _Refuse


def _endpoint(value, upper):
    """Final exact comparison owns direction, including signed underflow."""
    f = float(value)
    if not math.isfinite(f) or abs(f) >= 1e19:
        raise _Refuse
    if Fraction(f) < value if upper else Fraction(f) > value:
        f = math.nextafter(f, math.inf if upper else -math.inf)
    if not math.isfinite(f) or abs(f) >= 1e19:
        raise _Refuse
    if Fraction(f) < value if upper else Fraction(f) > value:
        raise _Refuse
    return f


def _source_state(model, columns, budget):
    """Bounded identity of the floating program, before and after native work.

    Exact normal forms alone erase changes to cancellation/evaluation order.
    This call-local state is for invalidation, never model admission or reuse.
    """
    roots = [model._objective.expression, *(row.body for row in model._constraints)]
    stack = [(node, 0) for node in roots]
    state = []
    while stack:
        budget.charge()
        node, depth = stack.pop()
        if depth > _MAX_DEPTH:
            raise _Refuse
        if type(node) is Variable and id(node) in columns:
            token = (id(node), "variable")
        elif type(node) is Constant:
            budget.number(node.value)
            token = (id(node), "constant", float(node.value).hex())
        elif type(node) is UnaryOp and node.op == "neg":
            token = (id(node), node.op)
            stack.append((node.operand, depth + 1))
        elif type(node) is BinaryOp and node.op in ("+", "-", "*", "/"):
            token = (id(node), node.op)
            stack.extend(((node.right, depth + 1), (node.left, depth + 1)))
        else:
            raise _Refuse
        state.append(token)
    return state


def try_solve(model, *, started, deadline, gap_tolerance, abs_gap_tolerance, enclosed=None):
    """Return a complete checked result or None; refusal publishes nothing.

    Reports the feature's marker line: applicable means the reciprocal one-hot
    and resource structure was recognized, acted means a checked result is
    returned. Model.solve may still discard that result if its deadline passes.
    ``enclosed`` says whether an enclosing solve's deadlines apply (see
    :func:`outer_deadline_passed`); by default, whether a ``solve_model`` is running.
    """
    from discopt import _timing
    from discopt.solver import _role1_deadline

    attempt_started = time.perf_counter()
    if enclosed is None:
        enclosed = inside_solve_model()
    admitted = []
    result = None
    inherited = _role1_deadline() if enclosed else None
    budget = _Budget(
        min(deadline, inherited) if inherited is not None else deadline, enclosed=enclosed
    )
    before = _timing.snapshot()
    try:
        result = _solve(model, budget, started, gap_tolerance, abs_gap_tolerance, admitted)
        _stamp_timing(result, before, started)
        budget.charge()
        return result
    except _SourceChanged:
        result = None
        model._last_solve_result = None
        raise
    except (_Refuse, ArithmeticError, ValueError, TypeError, RecursionError, ImportError):
        result = None
        return None
    finally:
        feature_marker(
            "reciprocal-resource-certificate",
            applicable=admitted,
            acted=result is not None,
            seconds=time.perf_counter() - attempt_started,
        )


def _solve(model, budget, started, gap_tolerance, abs_gap_tolerance, admitted):
    """The attempt itself. Appends to ``admitted`` once the structure is recognized."""
    from discopt import debug

    budget.charge()
    if debug.is_attached():
        raise _Refuse
    n = len(model._variables)
    if not 0 < n <= _MAX_COLUMNS or not 0 < len(model._constraints) <= _MAX_ROWS:
        raise _Refuse
    # Bound downstream native tape/Jacobian temporary storage before building it.
    if max(n * n, n * len(model._constraints)) > 1_000_000:
        raise _Refuse
    if _unsupported(model):
        raise _Refuse
    columns = {}
    boxes = []
    variables = tuple(model._variables)
    names = tuple(v.name for v in variables)
    if len(set(names)) != n:
        raise _Refuse
    constraints = tuple(model._constraints)
    objective_node = model._objective.expression
    for i, v in enumerate(model._variables):
        budget.charge()
        if (
            type(v) is not Variable
            or v.shape != ()
            or v.size != 1
            or getattr(v, "_is_placeholder", False)
            or v.model is not model
            or v._index != i
        ):
            raise _Refuse
        columns[id(v)] = i
        boxes.append((budget.number(v.lb), budget.number(v.ub)))
    if len(columns) != n:
        raise _Refuse
    costs = {}
    _objective(model._objective.expression, columns, budget, costs)
    if not costs:
        raise _Refuse
    lengths = set(costs)
    selectors = set(range(n)) - lengths
    for i, v in enumerate(model._variables):
        budget.charge()
        lo, hi = boxes[i]
        if lo > hi:
            raise _Refuse
        if i in lengths:
            if v.var_type is not VarType.CONTINUOUS or lo <= 0:
                raise _Refuse
        elif v.var_type not in (VarType.BINARY, VarType.INTEGER) or (lo, hi) != (0, 1):
            raise _Refuse
    rows = []
    for row in model._constraints:
        budget.charge()
        if row.sense not in ("==", "<=", ">=") or row.rhs != 0:
            raise _Refuse
        a, c = _affine(row.body, columns, budget)
        rows.append((a, -c, row.sense))
    links = {}
    onehots = set()
    resources = []
    for a, rhs, sense in rows:
        budget.charge(len(a))
        ls = lengths.intersection(a)
        ss = selectors.intersection(a)
        if sense == "==" and len(ls) == 1 and ss and rhs == 0:
            i = next(iter(ls))
            if i in links or a[i] == 0:
                raise _Refuse
            ds = {j: budget.op(-v, a[i], "/") for j, v in a.items() if j != i}
            if any(d <= 0 for d in ds.values()):
                raise _Refuse
            links[i] = ds
        elif sense == "==" and not ls and ss and all(v == rhs and v != 0 for v in a.values()):
            onehots.add(frozenset(ss))
        elif not ss and ls == lengths and sense in ("<=", ">="):
            direction = 1 if sense == "<=" else -1
            # The budget is sum of original lengths, in exactly these units.
            if all(v == direction for v in a.values()):
                resources.append(rhs * direction)
    if set(links) != lengths or len(resources) != 1:
        raise _Refuse
    owned = set()
    for ds in links.values():
        budget.charge(len(ds))
        if frozenset(ds) not in onehots or owned.intersection(ds):
            raise _Refuse
        owned.update(ds)
    if owned != selectors:
        raise _Refuse
    admitted.append(True)
    bound = Fraction(0)
    point = [Fraction(0) for _ in range(n)]
    duals = []
    if type(_PRICE) is not int or _PRICE < 0 or _PRICE.bit_length() > _MAX_BITS:
        raise _Refuse
    price = Fraction(_PRICE)
    for i, ds in links.items():
        candidates = []
        for j, d in ds.items():
            q = budget.op(costs[i], d, "/")
            r = budget.op(q, budget.op(price, d, "*"), "+")
            candidates.append((r, j, d))
        h, j, d = min(candidates)
        point[i], point[j] = d, Fraction(1)
        duals.append((i, h))
        bound = budget.op(bound, h, "+")
    bound = budget.op(bound, budget.op(price, resources[0], "*"), "-")
    # Recompute every dual inequality, independently of the producer's min.
    for i, h in duals:
        for d in links[i].values():
            r = budget.op(budget.op(costs[i], d, "/"), budget.op(price, d, "*"), "+")
            budget.charge()
            if h > r:
                raise _Refuse
    # Full ORIGINAL point, including all additional supported affine rows.
    for i, value in enumerate(point):
        budget.charge()
        lo, hi = boxes[i]
        if not lo <= value <= hi or (i in selectors and value not in (0, 1)):
            raise _Refuse
        if Fraction(float(value)) != value:
            raise _Refuse  # no silently rounded primal coordinates
    for row in model._constraints:
        value = _value(row.body, columns, point, budget)
        if (
            (row.sense == "==" and value != 0)
            or (row.sense == "<=" and value > 0)
            or (row.sense == ">=" and value < 0)
        ):
            raise _Refuse
    objective = _value(model._objective.expression, columns, point, budget)
    if objective != bound:
        raise _Refuse
    lower, upper = _endpoint(bound, False), _endpoint(objective, True)
    from discopt.solver import _gap_criterion, _gap_values_converged, _resolve_abs_gap_tolerance
    from discopt.solvers._gap import reported_gap

    atol = _resolve_abs_gap_tolerance(abs_gap_tolerance)
    if not _gap_values_converged(upper, lower, gap_tolerance, atol):
        raise _Refuse
    # The existing native feasibility gate must also accept the complete point.
    # Its build and all evaluations are charged to the SAME inherited deadline.
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator
    from discopt.validation.feasibility import verify_point

    native_state = _source_state(model, columns, budget)

    def authenticate_source():
        # Always run at native exit, including rejection or an exception. A
        # changed source must not reach fallback: the owner restores its entry
        # objective/rows after fallback, which could invalidate that answer.
        budget.charge()
        if len(model._variables) != n or len(model._constraints) != len(constraints):
            raise _SourceChanged()
        if (
            _unsupported(model)
            or tuple(map(id, model._variables)) != tuple(map(id, variables))
            or tuple(v.name for v in model._variables) != names
            or tuple(map(id, model._constraints)) != tuple(map(id, constraints))
            or model._objective.expression is not objective_node
            or _source_state(model, columns, budget) != native_state
        ):
            raise _SourceChanged()
        current_costs = {}
        _objective(objective_node, columns, budget, current_costs)
        if current_costs != costs:
            raise _SourceChanged()
        for i, v in enumerate(variables):
            budget.charge()
            expected_type = VarType.CONTINUOUS if i in lengths else None
            if (
                (expected_type is not None and v.var_type is not expected_type)
                or (i in selectors and v.var_type not in (VarType.INTEGER, VarType.BINARY))
                or v.shape != ()
                or v.size != 1
                or getattr(v, "_is_placeholder", False)
                or v.model is not model
                or v._index != i
                or (budget.number(v.lb), budget.number(v.ub)) != boxes[i]
            ):
                raise _SourceChanged()
        for row, old in zip(constraints, rows):
            a, c = _affine(row.body, columns, budget)
            if row.rhs != 0 or (a, -c, row.sense) != old:
                raise _SourceChanged()
        # Only after bounded checks establish the same accepted source may the
        # general validator traverse it. No larger substituted DAG is admitted.
        model.validate()
        budget.charge()

    flat = np.array([float(x) for x in point])
    budget.charge(n)
    # The ordinary arena memo keys expressions by identity and assumes they are
    # immutable. This feature accepts in-place edits, so invalidate that memo
    # before building its current native primal gate. No shared cache rule changes.
    model.__dict__.pop("_readonly_repr_cache", None)
    wrapped_methods = []
    try:
        evaluator = TapeNLPEvaluator(model)
        # As at the ordinary NLP callback boundary, charge native callbacks,
        # rather than the mixed Python/native validation phase.
        for method in (
            "evaluate_objective",
            "evaluate_constraints",
            "evaluate_jacobian",
            "evaluate_sparse_jacobian",
        ):
            setattr(evaluator, method, _timed_native(getattr(evaluator, method)))
            wrapped_methods.append(method)
        budget.charge()
        verdict = verify_point(model, flat, evaluator=evaluator, with_objective=True)
    finally:
        # Instance wrappers capture bound methods. Remove them at this boundary
        # so evaluator/native objects do not survive in a reference cycle.
        for method in wrapped_methods:
            delattr(evaluator, method)
        # An edit during native validation must not leave its prior-source memo
        # available to the ordinary fallback after this certificate refuses.
        model.__dict__.pop("_readonly_repr_cache", None)
        try:
            authenticate_source()
        except _SourceChanged:
            raise
        except (
            _Refuse,
            ArithmeticError,
            ValueError,
            TypeError,
            RecursionError,
            ImportError,
        ) as exc:
            if budget.expired():
                # Model.solve returns time_limit without entering fallback.
                raise _Refuse from None
            raise _SourceChanged(
                "Model source could not be reauthenticated after native certificate validation"
            ) from exc
    budget.charge()
    if not verdict.ok:
        raise _Refuse
    if verdict.objective is None or abs(verdict.objective) >= 1e19:
        raise _Refuse
    # The solver evaluates the objective in floating point. Its value at the point
    # must meet the certified interval within the gap tolerance, or the solver's
    # own evaluation could contradict the bound (for example after cancellation).
    native = float(verdict.objective)
    if not _gap_values_converged(max(upper, native), min(lower, native), gap_tolerance, atol):
        raise _Refuse
    if debug.is_attached():
        raise _Refuse
    from discopt._evaluator_cache import solution_state_fingerprint

    result = _CertificateResult(
        status="optimal",
        objective=upper,
        bound=lower,
        gap=reported_gap(upper, lower, abs_tol=atol),
        x={name: np.asarray(flat[i]) for i, name in enumerate(names)},
        wall_time=time.perf_counter() - started,
        node_count=0,
        gap_certified=True,
        bound_valid=True,
        bound_source="root_relaxation",
        algorithm_route="reciprocal-resource-source-certificate",
        termination="gap",
        solver_stats={
            "reciprocal_resource/vertices": len(selectors),
            "reciprocal_resource/work": budget.work,
            "reciprocal_resource/exact_value": str(objective),
            "reciprocal_resource/price": _PRICE,
            "gap_criterion": _gap_criterion(upper, lower, gap_tolerance, atol),
        },
    )
    result._model = model
    result._judged_gap_tolerances = (float(gap_tolerance), float(atol))
    result._problem_fingerprint = solution_state_fingerprint(model)
    budget.charge()
    return result
