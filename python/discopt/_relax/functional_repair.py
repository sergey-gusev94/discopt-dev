"""Primal completion of acyclic, lifter-owned auxiliary definitions.

This module proposes points only. An unsuccessful completion says nothing
about feasibility and leaves the caller's ordinary NLP repair in place.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    FunctionCall,
    IndexExpression,
    MatMulExpression,
    ObjectiveSense,
    Parameter,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

logger = logging.getLogger(__name__)

_MAX_VARIABLES = 512
_MAX_DEFINITIONS = 512
_MAX_CONSTRAINT_GROUPS = 1024
_MAX_NODES = 10000
_FUNCTIONS = frozenset(
    (
        "exp",
        "log",
        "log2",
        "log10",
        "sqrt",
        "sin",
        "cos",
        "tan",
        "atan",
        "asin",
        "acos",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "log1p",
        "abs",
    )
)


def can_record(model) -> bool:
    """Cheap admission before retaining any optional lift metadata.

    Independent continuous coordinates must already be singletons. Free
    integer coordinates will be fixed by ``subnlp``. Mixed continuous repairs
    therefore pay no definition-recording cost beyond this admission scan.
    """
    if sum(v.size for v in model._variables) > _MAX_VARIABLES:
        return False
    if len(model._constraints) > _MAX_CONSTRAINT_GROUPS:
        return False
    return all(
        v.var_type in (VarType.INTEGER, VarType.BINARY)
        or (np.all(np.isfinite(v.lb)) and np.array_equal(v.lb, v.ub))
        for v in model._variables
    )


def _index_key(index):
    if index is None or index is Ellipsis:
        return (str(index),)
    if isinstance(index, (bool, np.bool_)):
        return ("bool", bool(index))
    if isinstance(index, (int, np.integer)):
        return ("int", int(index))
    if isinstance(index, slice):
        values = (index.start, index.stop, index.step)
        if all(part is None or isinstance(part, (int, np.integer)) for part in values):
            return ("slice",) + tuple(None if part is None else int(part) for part in values)
    if isinstance(index, tuple) and len(index) <= _MAX_VARIABLES:
        if not any(isinstance(part, tuple) for part in index):
            return ("tuple",) + tuple(_index_key(part) for part in index)
    raise ValueError("unsupported definition index")


def _inspect(expr):
    """Flat, bounded DAG fingerprint and whole-variable dependencies.

    Fingerprints use child indices rather than nested keys. Comparing two
    snapshots therefore visits each DAG node once even when a child is shared
    many times. Unknown/custom nodes and cycles are refused. Parameter values
    stay live; their identity and shape remain part of the fingerprint.
    """
    stack = [(expr, False)]
    slots = {}
    visiting = set()
    records = []
    parts = {}
    variables = set()
    scalar_values = 0
    while stack:
        node, expanded = stack.pop()
        key = id(node)
        if expanded:
            label, children = parts.pop(key)
            records.append((label, tuple(slots[id(child)] for child in children)))
            slots[key] = len(records) - 1
            visiting.remove(key)
            continue
        if key in slots:
            continue
        if key in visiting:
            raise ValueError("cyclic definition expression")
        if len(slots) + len(visiting) >= _MAX_NODES:
            raise ValueError("definition expression is too large")
        children = ()
        if type(node) is Variable:
            variables.add(key)
            label = ("variable", key)
        elif type(node) in (Constant, Parameter):
            value = np.asarray(node.value)
            scalar_values += value.size
            if scalar_values > _MAX_NODES:
                raise ValueError("definition data is too large")
            label = (
                ("constant", value.dtype.str, value.shape, value.tobytes())
                if type(node) is Constant
                else ("parameter", key, value.shape)
            )
        elif type(node) is IndexExpression:
            label, children = ("index", _index_key(node.index)), (node.base,)
        elif type(node) in (BinaryOp, MatMulExpression):
            label = ("binary", node.op) if type(node) is BinaryOp else ("matmul",)
            children = (node.left, node.right)
        elif type(node) in (UnaryOp, SumExpression):
            label = ("unary", node.op) if type(node) is UnaryOp else ("sum", node.axis)
            children = (node.operand,)
        elif type(node) is SumOverExpression:
            label, children = ("sumover",), node.terms
        elif type(node) is FunctionCall and node.func_name in _FUNCTIONS:
            label, children = ("function", node.func_name), node.args
        else:
            raise ValueError("unsupported definition expression")
        if len(children) > _MAX_NODES:
            raise ValueError("definition fanout is too large")
        parts[key] = label, children
        visiting.add(key)
        stack.append((node, True))
        stack.extend((child, False) for child in reversed(children))
    return tuple(records), frozenset(variables)


def _layout(model):
    return tuple((id(v), tuple(v.shape), v.size, v.var_type) for v in model._variables)


@dataclass(frozen=True)
class _Definition:
    variable: Variable
    expression: object
    row: object
    expression_key: tuple
    row_key: tuple
    dependencies: frozenset


@dataclass(frozen=True)
class _Plan:
    source: object
    source_layout: tuple
    layout: tuple
    definitions: tuple


def attach_plan(source, lifted, definitions) -> None:
    """Retain a bounded plan only for a successfully returned fresh lift."""
    if (
        len(definitions) > _MAX_DEFINITIONS
        or len(lifted._constraints) > _MAX_CONSTRAINT_GROUPS
        or sum(v.size for v in lifted._variables) > _MAX_VARIABLES
    ):
        return
    entries = []
    try:
        for variable, expression, row in definitions:
            key, dependencies = _inspect(expression)
            row_key, _ = _inspect(row.body)
            entries.append(_Definition(variable, expression, row, key, row_key, dependencies))
    except (ValueError, TypeError, RecursionError):
        return
    lifted._functional_repair_plan = _Plan(source, _layout(source), _layout(lifted), tuple(entries))


def _builtin_backend(backend) -> bool:
    for name in ("discopt.solvers.nlp_ipopt", "discopt.solvers.nlp_pounce"):
        module = sys.modules.get(name)
        if module is not None and backend is getattr(module, "_BUILTIN_SOLVE_NLP", None):
            return True
    return False


def _complete(model, x0, plan):
    """Evaluate each definition once its entire variable support is known."""
    from discopt._point_eval import PointEvaluator

    if _layout(model) != plan.layout or _layout(plan.source) != plan.source_layout:
        return None
    if len(model._constraints) > _MAX_CONSTRAINT_GROUPS:
        return None
    offsets = {}
    known = set()
    x = np.asarray(x0, dtype=float).copy()
    if x.ndim != 1 or x.size != sum(v.size for v in model._variables):
        return None
    offset = 0
    for variable in model._variables:
        stop = offset + variable.size
        offsets[id(variable)] = (offset, stop)
        if np.all(np.isfinite(variable.lb)) and np.array_equal(variable.lb, variable.ub):
            fixed = np.asarray(variable.lb).reshape(-1)
            if variable.var_type in (VarType.INTEGER, VarType.BINARY):
                if not np.array_equal(fixed, np.round(fixed)):
                    return None
            x[offset:stop] = fixed
            known.add(id(variable))
        offset = stop

    row_ids = {id(row) for row in model._constraints}
    pending = []
    for definition in plan.definitions:
        row = definition.row
        if (
            id(row) not in row_ids
            or row.sense != "=="
            or row.rhs != 0.0
            or definition.variable.size != 1
        ):
            return None
        key, deps = _inspect(definition.expression)
        row_key, _ = _inspect(row.body)
        if key != definition.expression_key or deps != definition.dependencies:
            return None
        if row_key != definition.row_key or not deps <= offsets.keys():
            return None
        pending.append(definition)

    # A new evaluator on each call reads current parameters and expression
    # structure. It never reuses a lowering from an earlier repair.
    evaluate = PointEvaluator(model)
    while pending:
        next_pending = []
        for definition in pending:
            if not definition.dependencies <= known:
                next_pending.append(definition)
                continue
            value = np.asarray(evaluate(definition.expression, x), dtype=float)
            if value.size != 1 or not np.all(np.isfinite(value)):
                return None
            start, stop = offsets[id(definition.variable)]
            value = float(value.reshape(-1)[0])
            if id(definition.variable) in known and x[start] != value:
                return None
            x[start:stop] = value
            known.add(id(definition.variable))
        if len(next_pending) == len(pending):
            return None  # cyclic definitions or an independent free coordinate
        pending = next_pending
    return x if len(known) == len(model._variables) and np.all(np.isfinite(x)) else None


def try_repair(model, x0, backend, evaluator, int_mask, integer_tol, feas_tol):
    """A verified primal point, or ``None`` to preserve the original NLP call."""
    if not _builtin_backend(backend):
        return None
    plan = getattr(model, "_functional_repair_plan", None)
    if plan is None:
        # The empty-definition case is the same uniqueness argument: the
        # repair box itself fixes every coordinate. No lifter metadata is
        # needed, and a failed point check still leaves the NLP call intact.
        if (
            sum(v.size for v in model._variables) > _MAX_VARIABLES
            or len(model._constraints) > _MAX_CONSTRAINT_GROUPS
            or not all(
                np.all(np.isfinite(v.lb)) and np.array_equal(v.lb, v.ub) for v in model._variables
            )
        ):
            return None
        layout = _layout(model)
        plan = _Plan(model, layout, layout, ())

    from discopt.validation.feasibility import verify_point

    from .primal_heuristics import _check_constraint_feasibility, _is_integer_feasible

    try:
        x = _complete(model, x0, plan)
        if x is None or not _is_integer_feasible(x, int_mask, tol=integer_tol):
            return None
        if not _check_constraint_feasibility(evaluator, x, tol=feas_tol):
            return None
        lifted = verify_point(model, x, evaluator=evaluator, with_objective=True)
        n_source = sum(v.size for v in plan.source._variables)
        original = (
            lifted
            if plan.source is model
            else verify_point(plan.source, x[:n_source], with_objective=True)
        )
        if not lifted.ok or not original.ok:
            return None
        obj = float(evaluator.evaluate_objective(x))
        source_obj = float(original.objective)
        if plan.source._objective.sense == ObjectiveSense.MAXIMIZE:
            source_obj = -source_obj
        if not np.isfinite(obj) or not np.isfinite(source_obj):
            return None
        if abs(obj - source_obj) > 1e-9 * max(1.0, abs(obj), abs(source_obj)):
            return None
    except (ArithmeticError, ValueError, TypeError, RecursionError, ImportError):
        return None
    logger.debug("functional repair: verified %d auxiliary definitions", len(plan.definitions))
    return x, obj
