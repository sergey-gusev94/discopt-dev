"""Recognize scalar rotated cones and retain source authority in convex NLP-BB.

The polynomial a*x**2-h*t*z is indefinite. Its feasible set is convex for
nonnegative factors, with norm oracle ||(2*sqrt(a)*x,h*t-z)|| <= h*t+z.
Recognition uses exact fractions of stored floats and a bounded sparse walk.
The caller's model and objective are never changed. Every tree entry point
checks the original rows before an incumbent or an incumbent cutoff can change.
"""

from __future__ import annotations

import copy
import math
import os
import time
from fractions import Fraction

import numpy as np

from discopt.constants import SENTINEL_THRESHOLD
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    FunctionCall,
    ObjectiveSense,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
)

_MAX_WORK = 2_000_000
_MAX_BITS = 4096


def enabled() -> bool:
    return os.environ.get("DISCOPT_ROTATED_CONE_ORACLE", "").lower() in {"1", "true", "yes", "on"}


class _Decline(Exception):
    pass


class _Work:
    def __init__(self):
        self.left = _MAX_WORK

    def spend(self, count=1):
        self.left -= count
        if self.left < 0:
            raise _Decline


def _number(node):
    if not isinstance(node, Constant):
        return None
    a = np.asarray(node.value)
    if a.ndim != 0 or not np.isfinite(a):
        raise _Decline
    return Fraction(float(a))


def _poly(expr, positions, work):
    """Sparse stored-dyadic polynomial. No parameter evaluation or distribution."""
    terms = {}
    stack = [(expr, Fraction(1))]
    while stack:
        node, scale = stack.pop()
        work.spend(1 + (scale.numerator.bit_length() + scale.denominator.bit_length()) // 64)
        if max(scale.numerator.bit_length(), scale.denominator.bit_length()) > _MAX_BITS:
            raise _Decline
        if isinstance(node, Variable) and id(node) in positions:
            key = (positions[id(node)],)
        elif isinstance(node, Constant):
            key = ()
            scale *= _number(node)
        elif isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((node.operand, -scale))
            continue
        elif isinstance(node, SumOverExpression):
            work.spend(len(node.terms))
            stack.extend((v, scale) for v in node.terms)
            continue
        elif isinstance(node, BinaryOp):
            if node.op in {"+", "-"}:
                stack.extend(
                    [(node.left, scale), (node.right, scale if node.op == "+" else -scale)]
                )
                continue
            left = _number(node.left)
            right = _number(node.right)
            if node.op == "*" and (left is not None or right is not None):
                stack.append(
                    (node.right, scale * left) if left is not None else (node.left, scale * right)
                )
                continue
            if node.op == "/" and right is not None and right != 0:
                stack.append((node.left, scale / right))
                continue
            if node.op == "**" and right == 2 and id(node.left) in positions:
                key = (positions[id(node.left)],) * 2
            elif node.op == "*":
                factors = [node.left, node.right]
                variables = []
                while factors:
                    factor = factors.pop()
                    work.spend()
                    number = _number(factor)
                    if number is not None:
                        scale *= number
                        bits = max(scale.numerator.bit_length(), scale.denominator.bit_length())
                        work.spend(1 + bits // 64)
                        if bits > _MAX_BITS:
                            raise _Decline
                    elif id(factor) in positions:
                        variables.append(positions[id(factor)])
                    elif isinstance(factor, BinaryOp) and factor.op == "*":
                        factors.extend([factor.left, factor.right])
                    else:
                        raise _Decline
                    if len(variables) > 2:
                        raise _Decline
                key = tuple(sorted(variables))
            else:
                raise _Decline
        else:
            raise _Decline
        terms[key] = terms.get(key, Fraction(0)) + scale
        bits = max(terms[key].numerator.bit_length(), terms[key].denominator.bit_length())
        work.spend(1 + bits // 64)
        if bits > _MAX_BITS:
            raise _Decline
    return {k: v for k, v in terms.items() if v}


def prepare(model, *, deadline=None):
    """Return a convex-oracle copy or the identical input on a documented refusal.

    Initial grammar: scalar variables, a minimizing affine objective, affine
    rows and zero-sided scalar rotated cones, and at least one discrete variable.
    Original bounds, constraint objects, objective and variable order are saved.
    """
    start = time.perf_counter()
    changed = 0
    try:
        if deadline is not None and deadline():
            raise _Decline
        work = _Work()
        work.spend(len(model._variables) + len(model._constraints))
        if model._objective is None or model._objective.sense != ObjectiveSense.MINIMIZE:
            raise _Decline
        if not any(v.var_type != VarType.CONTINUOUS for v in model._variables):
            raise _Decline
        if any(v.size != 1 for v in model._variables):
            raise _Decline
        positions = {id(v): i for i, v in enumerate(model._variables)}
        if any(len(k) > 1 for k in _poly(model._objective_expression(), positions, work)):
            raise _Decline
        rows = list(model._constraints)
        for row_index, c in enumerate(rows):
            if deadline is not None and deadline():
                raise _Decline
            if (
                not isinstance(c, Constraint)
                or not isinstance(c.rhs, (int, float, np.number))
                or c.rhs != 0
            ):
                raise _Decline
            if c.sense not in {"<=", ">=", "=="}:
                raise _Decline
            poly = _poly(c.body, positions, work)
            if all(len(k) < 2 for k in poly):
                continue
            if c.sense not in {"<=", ">="}:
                raise _Decline
            sign = 1 if c.sense == "<=" else -1
            poly = {k: sign * v for k, v in poly.items()}
            diagonal = [
                (k[0], v) for k, v in poly.items() if len(k) == 2 and k[0] == k[1] and v > 0
            ]
            products = [(k, -v) for k, v in poly.items() if len(k) == 2 and k[0] != k[1] and v < 0]
            if len(poly) != 2 or len(diagonal) != 1 or len(products) != 1:
                raise _Decline
            ix, aa = diagonal[0]
            (it, iz), hh = products[0]
            try:
                a = float(aa)
                h = float(hh)
            except OverflowError:
                raise _Decline from None
            # Rounding an exact accumulated coefficient would change the set.
            if (
                not math.isfinite(a + h + 4 * a)
                or Fraction(a) != aa
                or Fraction(h) != hh
                or a <= 0
                or h <= 0
            ):
                raise _Decline
            x, t, z = [model._variables[k] for k in [ix, it, iz]]
            if not (float(np.asarray(t.lb)) >= 0 and float(np.asarray(z.lb)) >= 0):
                raise _Decline
            # The tape recognizes a nonnegative weighted sum of squares, using
            # the valid zero norm subgradient at every closed-arc apex.
            norm = FunctionCall("sqrt", 4 * a * x**2 + (h * t - z) ** 2)
            rows[row_index] = Constraint(norm - (h * t + z), "<=", 0.0, c.name)
            work.spend(64)
            changed += 1
        if not changed:
            raise _Decline
        new = copy.copy(model)
        new._constraints = rows
        new._convexity_classification_cache = None
        from discopt._tape_nlp_evaluator import cached_tape_evaluator

        if cached_tape_evaluator(new) is None:
            raise _Decline
        source = copy.copy(model)
        source._constraints = list(model._constraints)
        new._rotated_cone_source = SourceGuard(source)
    except _Decline:
        new = model
        changed = 0
    print(
        f"[feature] name=allocationprojection applicable={int(changed > 0)} acted={int(changed > 0)} seconds={time.perf_counter() - start:.9f}",
        flush=True,
    )
    return new


class SourceGuard:
    """Original constraint/bound/objective authority, before tree mutation."""

    def __init__(self, model):
        from discopt.solver import _infer_constraint_bounds, _make_evaluator

        self.evaluator = _make_evaluator(model)
        self.cl, self.cu = _infer_constraint_bounds(model, self.evaluator)
        self.layout = tuple((v.name, v.size) for v in model._variables)
        self.integer = [
            i for i, v in enumerate(model._variables) if v.var_type != VarType.CONTINUOUS
        ]
        self.checked = 0
        self.refused = 0

    def check(self, x, *, integer=False):
        from discopt.solver import _check_constraint_feasibility, _point_within_variable_box

        x = np.asarray(x, dtype=float)
        self.checked += 1
        ok = (
            x.ndim == 1
            and len(x) == len(self.layout)
            and np.all(np.isfinite(x))
            and np.all(np.isfinite(self.evaluator.evaluate_constraints(x)))
            and _point_within_variable_box(self.evaluator, x)
            and (not integer or all(abs(x[i] - round(x[i])) <= 1e-5 for i in self.integer))
            and _check_constraint_feasibility(self.evaluator, x, self.cl, self.cu)
        )
        if not ok:
            self.refused += 1
        return ok

    def wrap(self, tree, model):
        if self.layout != tuple((v.name, v.size) for v in model._variables):
            raise ValueError("rotated-cone source column mapping changed before tree creation")
        return _CheckedTree(tree, self)


class _CheckedTree:
    """Guard both explicit heuristics and implicit integral-node incumbents.

    A source-invalid node point abstains (raw -inf), keeping the parent's bound
    and its unsearched region. It is never an infeasibility or exclusion proof.
    """

    def __init__(self, tree, source):
        self._tree = tree
        self._source = source

    def __getattr__(self, key):
        return getattr(self._tree, key)

    def inject_incumbent(self, x, objective):
        if not self._source.check(x, integer=True):
            return False
        objective = float(self._source.evaluator.evaluate_objective(np.asarray(x, dtype=float)))
        if not math.isfinite(objective) or objective >= SENTINEL_THRESHOLD:
            return False
        return self._tree.inject_incumbent(x, objective)

    def import_results(
        self,
        ids,
        bounds,
        solutions,
        feasible,
        certified_infeasible=None,
        sentinel_is_exclusion=None,
        point_values=None,
    ):
        bounds = np.asarray(bounds, dtype=float).copy()
        feasible = np.asarray(feasible, dtype=bool).copy()
        points = np.full(len(bounds), np.nan)
        for i, x in enumerate(solutions):
            # Failed/empty nodes cannot supply an incumbent in the native tree.
            if not math.isfinite(bounds[i]) or bounds[i] >= SENTINEL_THRESHOLD:
                continue
            if not self._source.check(x):
                bounds[i] = -np.inf
                feasible[i] = False
            else:
                points[i] = self._source.evaluator.evaluate_objective(np.asarray(x, dtype=float))
                if not math.isfinite(points[i]) or points[i] >= SENTINEL_THRESHOLD:
                    bounds[i] = -np.inf
                    feasible[i] = False
                    points[i] = np.nan
        return self._tree.import_results(
            ids,
            bounds,
            solutions,
            feasible,
            certified_infeasible,
            sentinel_is_exclusion,
            point_values=points,
        )
