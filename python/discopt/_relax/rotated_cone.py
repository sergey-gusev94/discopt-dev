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

from discopt.constants import DEFAULT_VARIABLE_BOUND, SENTINEL_THRESHOLD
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
    return os.environ.get("DISCOPT_ROTATED_CONE_ORACLE", "1").lower() in {"1", "true", "yes", "on"}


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


def _poly(expr, positions, work, *, counts=None, strict=False):
    """Sparse stored-dyadic polynomial. No parameter evaluation or distribution."""
    terms = {}
    stack = [(expr, Fraction(1), 0)]
    while stack:
        node, scale, coefficients = stack.pop()
        if strict and coefficients > 1:
            raise _Decline
        work.spend(1 + (scale.numerator.bit_length() + scale.denominator.bit_length()) // 64)
        if max(scale.numerator.bit_length(), scale.denominator.bit_length()) > _MAX_BITS:
            raise _Decline
        if isinstance(node, Variable) and id(node) in positions:
            key = (positions[id(node)],)
        elif isinstance(node, Constant):
            key = ()
            scale *= _number(node)
        elif isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((node.operand, -scale, coefficients))
            continue
        elif isinstance(node, SumOverExpression):
            work.spend(len(node.terms))
            stack.extend((v, scale, coefficients) for v in node.terms)
            continue
        elif isinstance(node, BinaryOp):
            if node.op in {"+", "-"}:
                stack.extend(
                    [
                        (node.left, scale, coefficients),
                        (node.right, scale if node.op == "+" else -scale, coefficients),
                    ]
                )
                continue
            left = _number(node.left)
            right = _number(node.right)
            if node.op == "*" and (left is not None or right is not None):
                stack.append(
                    (node.right, scale * left, coefficients + int(left not in [-1, 0, 1]))
                    if left is not None
                    else (node.left, scale * right, coefficients + int(right not in [-1, 0, 1]))
                )
                continue
            if node.op == "/" and right is not None and right != 0:
                stack.append((node.left, scale / right, coefficients + int(right not in [-1, 1])))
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
                        coefficients += int(number not in [-1, 0, 1])
                        if strict and coefficients > 1:
                            raise _Decline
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
        if counts is not None and scale:
            counts[key] = counts.get(key, 0) + 1
        terms[key] = terms.get(key, Fraction(0)) + scale
        bits = max(terms[key].numerator.bit_length(), terms[key].denominator.bit_length())
        work.spend(1 + bits // 64)
        if bits > _MAX_BITS:
            raise _Decline
    return {k: v for k, v in terms.items() if v}


def prepare(model, *, deadline=None, report=True):
    """Build search and accepted-point bound oracles for on/off cost cones.

    Initial grammar is scalar affine minimization, affine rows and canonical
    a*x^2<=h*t*z costs: x,t continuous, z binary, t>=0 and positively priced,
    and t has no affine row uses. Unsupported source tolerances or bounds refuse.
    """
    from discopt.modeling.core import Model
    from discopt.solver import _SOURCE_BOX_TOL, _SOURCE_ROW_TOL, _TREE_INTEGRALITY_TOL
    from discopt.solvers._publication import recentred

    from .rotated_cone_bound import BoundOracle, Cone, down, source_margin, up

    start = time.perf_counter()
    changed = 0
    new = model
    try:
        if recentred(model):
            raise _Decline
        work = _Work()
        work.spend(len(model._variables) + len(model._constraints))
        if deadline is not None and deadline():
            raise _Decline
        if model._objective is None or model._objective.sense != ObjectiveSense.MINIMIZE:
            raise _Decline
        if model._has_builder_only_rows() or any(v.shape != () for v in model._variables):
            raise _Decline
        binary = set()
        for i, v in enumerate(model._variables):
            if v.var_type != VarType.CONTINUOUS:
                if float(np.asarray(v.lb)) not in {0.0, 1.0} or float(np.asarray(v.ub)) not in {
                    0.0,
                    1.0,
                }:
                    raise _Decline
                binary.add(i)
        if not binary:
            raise _Decline
        positions = {id(v): i for i, v in enumerate(model._variables)}
        counts = {}
        obj_before = work.left
        obj = _poly(model._objective_expression(), positions, work, counts=counts, strict=True)
        obj_operations = obj_before - work.left
        if (
            any(len(k) > 1 for k in obj)
            or set(obj) != set(counts)
            or any(n != 1 for n in counts.values())
        ):
            raise _Decline

        def stored(value):
            try:
                v = float(value)
            except OverflowError:
                raise _Decline from None
            if not math.isfinite(v) or Fraction(v) != value:
                raise _Decline
            return v

        for value in obj.values():
            stored(value)
        rowtol = _SOURCE_ROW_TOL
        boxtol = _SOURCE_BOX_TOL
        inttol = _TREE_INTEGRALITY_TOL
        if not all(
            isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in [rowtol, boxtol]
        ):
            raise _Decline
        lower = []
        upper = []
        for v in model._variables:
            lo = float(np.asarray(v.lb))
            hi = float(np.asarray(v.ub))
            if lo <= -DEFAULT_VARIABLE_BOUND:
                lo = -math.inf
            if hi >= DEFAULT_VARIABLE_BOUND:
                hi = math.inf
            lower.append(down(Fraction(lo) - Fraction(boxtol)) if math.isfinite(lo) else lo)
            upper.append(up(Fraction(hi) + Fraction(boxtol)) if math.isfinite(hi) else hi)
        parsed = []
        for c in model._constraints:
            if deadline is not None and deadline():
                raise _Decline
            if (
                not isinstance(c, Constraint)
                or not isinstance(c.rhs, (int, float, np.number))
                or c.rhs != 0
                or c.sense not in {"<=", ">=", "=="}
            ):
                raise _Decline
            counts = {}
            before = work.left
            p = _poly(c.body, positions, work, counts=counts, strict=True)
            if set(p) != set(counts) or any(n != 1 for n in counts.values()):
                raise _Decline
            for value in p.values():
                stored(value)
            parsed.append((p, before - work.left))
        source_links = {}
        # Certified finite flow bounds from source two-term links. The row test
        # is absolute; arithmetic is bounded relative to the two term magnitudes.
        for c, (p, ops) in zip(model._constraints, parsed):
            if c.sense not in {"<=", ">="} or len(p) != 2 or any(len(k) != 1 for k in p):
                continue
            sign = 1 if c.sense == "<=" else -1
            pos = [(k[0], sign * v) for k, v in p.items() if sign * v > 0]
            neg = [(k[0], -sign * v) for k, v in p.items() if sign * v < 0]
            if len(pos) != 1 or len(neg) != 1:
                continue
            ix, alpha = pos[0]
            iz, beta = neg[0]
            if not math.isfinite(lower[iz]) or not math.isfinite(upper[iz]):
                continue
            gamma = 16 * (ops + 1) * Fraction(float(np.finfo(float).eps))
            if gamma >= Fraction(1, 2):
                raise _Decline
            Z = Fraction(max(abs(lower[iz]), abs(upper[iz])))
            bound = up((beta * Z * (1 + gamma) + Fraction(rowtol) + gamma) / (alpha * (1 - gamma)))
            if bound is not None:
                upper[ix] = min(upper[ix], bound)
                if iz in binary:
                    # Actual selector may be inttol from its closed label.
                    off = up(
                        (beta * Fraction(inttol) * (1 + gamma) + Fraction(rowtol) + gamma)
                        / (alpha * (1 - gamma))
                    )
                    if off is not None:
                        source_links[(ix, iz)] = max(off, abs(min(0.0, lower[ix])))
        definitions = {}
        carriers = set()
        for i, (c, (p, ops)) in enumerate(zip(model._constraints, parsed)):
            if all(len(k) < 2 for k in p):
                continue
            if c.sense not in {"<=", ">="}:
                raise _Decline
            sign = 1 if c.sense == "<=" else -1
            p = {k: sign * v for k, v in p.items()}
            sq = [(k[0], v) for k, v in p.items() if len(k) == 2 and k[0] == k[1] and v > 0]
            cross = [(k, -v) for k, v in p.items() if len(k) == 2 and k[0] != k[1] and v < 0]
            if len(p) != 2 or len(sq) != 1 or len(cross) != 1:
                raise _Decline
            ix, aa = sq[0]
            pair, hh = cross[0]
            selectors = [j for j in pair if j in binary]
            if len(selectors) != 1:
                raise _Decline
            iz = selectors[0]
            it = pair[0] if pair[1] == iz else pair[1]
            if len({ix, it, iz}) != 3 or ix in binary or it in binary:
                raise _Decline
            a = stored(aa)
            h = stored(hh)
            if (
                not math.isfinite(4 * a + h)
                or float(model._variables[it].lb) < 0
                or obj.get((it,), 0) <= 0
            ):
                raise _Decline
            if not math.isfinite(lower[ix]) or not math.isfinite(upper[ix]):
                raise _Decline
            margin = source_margin(
                a,
                h,
                max(abs(lower[ix]), abs(upper[ix])),
                float(model._variables[it].lb),
                float(model._variables[iz].lb),
                rowtol,
                boxtol,
                ops,
            )
            if margin is None:
                raise _Decline
            nt, nz, delta, g = margin
            direction_scale = up(Fraction(h) * (1 + Fraction(inttol)))
            if direction_scale is None:
                raise _Decline
            nz = up(Fraction(nz) + Fraction(inttol))  # proof variable is the binary label
            definitions[i] = (ix, it, iz, a, h, nt, nz, delta, g, direction_scale)
            carriers.add(it)
        if not definitions:
            raise _Decline
        # No unbounded affine-row coefficients: a finite error budget is required.
        affine_margin = {}
        for i, (p, ops) in enumerate(parsed):
            if i in definitions:
                continue
            M = abs(p.get((), 0))
            loss = Fraction(0)
            for k, value in p.items():
                if not k:
                    continue
                j = k[0]
                if j in carriers or not math.isfinite(lower[j]) or not math.isfinite(upper[j]):
                    raise _Decline
                M += abs(value) * Fraction(max(abs(lower[j]), abs(upper[j])))
                if j in binary:
                    loss += abs(value) * Fraction(inttol)
            gamma = 16 * (ops + 1) * Fraction(float(np.finfo(float).eps))
            margin = up(Fraction(rowtol) + 4 * gamma * (1 + M) + loss)
            if margin is None:
                raise _Decline
            affine_margin[i] = margin
        # Lower the source floating objective too. Positive unbounded carrier
        # costs pay evaluation error by a smaller slope, never by an upper cap.
        gamma_obj = 16 * (obj_operations + len(obj) + 1) * Fraction(float(np.finfo(float).eps))
        if gamma_obj >= Fraction(1, 2):
            raise _Decline
        bound_obj = dict(obj)
        loss = gamma_obj * (1 + abs(obj.get((), 0)))
        loss += sum((abs(obj.get((j,), 0)) * Fraction(inttol) for j in binary), Fraction(0))
        for k, coef in obj.items():
            if not k:
                continue
            j = k[0]
            if j in carriers:
                exact = (1 - gamma_obj) * coef
                reduced = down(exact)
                if not math.isfinite(reduced):
                    raise _Decline
                nt = max(Fraction(0), -Fraction(lower[j]))
                loss += (2 * gamma_obj * coef + abs(Fraction(reduced) - exact)) * nt
                bound_obj[k] = Fraction(reduced)
            else:
                if not math.isfinite(lower[j]) or not math.isfinite(upper[j]):
                    raise _Decline
                loss += gamma_obj * abs(coef) * Fraction(max(abs(lower[j]), abs(upper[j])))
        objective_loss = up(loss)
        if objective_loss is None:
            raise _Decline
        exact = Model(model.name + "_cone_search")
        new = Model(model.name + "_cone_bound")
        exactvars = []
        boundvars = []
        for i, v in enumerate(model._variables):
            for owner, output, widen in [(exact, exactvars, False), (new, boundvars, True)]:
                if i in binary:
                    fresh = owner.binary(v.name)
                    fresh.lb = float(v.lb)
                    fresh.ub = float(v.ub)
                else:
                    lo = lower[i] if widen else float(v.lb)
                    hi = upper[i] if widen else float(v.ub)
                    fresh = owner.continuous(v.name, lb=lo, ub=hi)
                output.append(fresh)

        def affine(poly, variables, sign=1):
            value = stored(sign * poly.get((), Fraction(0)))
            for k, coef in poly.items():
                if k:
                    value = value + stored(sign * coef) * variables[k[0]]
            return value

        exact.minimize(affine(obj, exactvars))
        new.minimize(affine(bound_obj, boundvars) - objective_loss)
        cones = []
        margins = []
        for i, c in enumerate(model._constraints):
            if i in definitions:
                ix, it, iz, a, h, nt, nz, delta, g, direction_scale = definitions[i]
                row = len(exact._constraints)
                x, t, z = [exactvars[j] for j in [ix, it, iz]]
                exact._constraints.append(
                    Constraint(
                        FunctionCall("sqrt", 4 * a * x**2 + (h * t - z) ** 2) - (h * t + z),
                        "<=",
                        0.0,
                        c.name,
                    )
                )
                x, t, z = [boundvars[j] for j in [ix, it, iz]]
                T = t + nt
                Z = z + nz
                new._constraints.append(
                    Constraint(
                        FunctionCall("sqrt", 4 * a * x**2 + (h * T - Z) ** 2) - (h * T + Z) - delta,
                        "<=",
                        0.0,
                        c.name,
                    )
                )
                cones.append(
                    Cone(
                        row,
                        ix,
                        it,
                        iz,
                        a,
                        h,
                        nt,
                        nz,
                        delta,
                        source_links.get((ix, iz)),
                        max(abs(lower[ix]), abs(upper[ix])),
                        g,
                        direction_scale,
                    )
                )
                margins.append(0.0)
            else:
                signs = [1, -1] if c.sense == "==" else [1 if c.sense == "<=" else -1]
                for sign in signs:
                    exact._constraints.append(
                        Constraint(affine(parsed[i][0], exactvars, sign), "<=", 0.0, c.name)
                    )
                    new._constraints.append(
                        Constraint(
                            affine(parsed[i][0], boundvars, sign) - affine_margin[i],
                            "<=",
                            0.0,
                            c.name,
                        )
                    )
                    margins.append(affine_margin[i])
            work.spend(64)
        from discopt._tape_nlp_evaluator import cached_tape_evaluator

        exact_eval = cached_tape_evaluator(exact)
        if exact_eval is None:
            raise _Decline
        source = copy.copy(model)
        source._constraints = list(model._constraints)
        guard = SourceGuard(source)
        new._rotated_cone_source = guard
        exact._rotated_cone_source = guard
        new._rotated_cone_nlp_model = exact
        new._rotated_cone_bound_evaluator = BoundOracle(
            exact_eval,
            cones,
            margins,
            objective_loss,
            {k: stored(v) for k, v in bound_obj.items()},
        )
        changed = len(cones)
    except _Decline:
        new = model
        changed = 0
    if report and os.environ.get("DISCOPT_FEATURE_MARKERS", "").lower() in {"1", "true", "yes", "on"}:
        print(
            f"[feature] name=allocationprojection applicable={int(changed > 0)} "
            f"acted={int(changed > 0)} seconds={time.perf_counter() - start:.9f}",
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
        self.best_x = None
        self.best_objective = math.inf

    def check(self, x, *, integer=False):
        from discopt.solver import (
            _TREE_INTEGRALITY_TOL,
            _check_constraint_feasibility,
            _point_within_variable_box,
        )

        x = np.asarray(x, dtype=float)
        self.checked += 1
        ok = (
            x.ndim == 1
            and len(x) == len(self.layout)
            and np.all(np.isfinite(x))
            and np.all(np.isfinite(self.evaluator.evaluate_constraints(x)))
            and _point_within_variable_box(self.evaluator, x)
            and (
                not integer
                or all(abs(x[i] - round(x[i])) <= _TREE_INTEGRALITY_TOL for i in self.integer)
            )
            and _check_constraint_feasibility(self.evaluator, x, self.cl, self.cu)
        )
        if not ok:
            self.refused += 1
        return ok

    def remember(self, x, objective):
        from discopt.solver import _TREE_INTEGRALITY_TOL

        if (
            math.isfinite(objective)
            and objective < SENTINEL_THRESHOLD
            and all(abs(x[i] - round(x[i])) <= _TREE_INTEGRALITY_TOL for i in self.integer)
            and objective < self.best_objective
        ):
            self.best_x = np.asarray(x, dtype=float).copy()
            self.best_objective = float(objective)

    def finalize(self, result, relative, absolute, model=None, known=()):
        """Publish the checked incumbent and the paid bound, or withdraw the bound.

        ``known`` are points of ``model`` known before the solve (its last
        solve), which the bound must not exceed either.
        """
        from discopt.solvers._publication import starts_beat

        # Postsolve polishing is not a cutoff, but it still cannot replace a
        # verified incumbent by a source-invalid point or a shadow objective.
        if result.x:
            try:
                point = np.array([float(np.asarray(result.x[name])) for name, size in self.layout])
            except (KeyError, TypeError, ValueError):
                point = None
            if point is not None and self.check(point, integer=True):
                value = float(self.evaluator.evaluate_objective(point))
                self.remember(point, value)
        if self.best_x is not None:
            result.x = {name: float(value) for (name, size), value in zip(self.layout, self.best_x)}
            result.objective = self.best_objective
            bound = result.bound
            if bound is None or not math.isfinite(bound):
                result.bound = None
                result.bound_valid = False
                result.gap = None
                if result.status == "optimal":
                    result.status = "feasible"
                result.gap_certified = False
            else:
                allowance = max(absolute, relative * max(1.0, abs(self.best_objective)))
                # A paid bound above a source-checked incumbent contradicts its
                # allowances: drop and report it, never keep it within a gap.
                if bound > self.best_objective or (
                    model is not None
                    and starts_beat(model, known, bound, evaluator=self.evaluator)
                ):
                    result._set_bound(None, valid=False)
                    result.gap = None
                    result.status = "feasible"
                    result.gap_certified = False
                    result.termination = "source_bound_conflict"
                else:
                    if model is not None:
                        from discopt.solvers._publication import record_feature_bound

                        record_feature_bound("allocation-projection", bound, model)
                    result.gap = max(
                        0.0, (self.best_objective - bound) / max(1.0, abs(self.best_objective))
                    )
                    if self.best_objective - bound > allowance and result.status == "optimal":
                        result.status = "feasible"
                        result.gap_certified = False
                        result.termination = "relaxation_gap"
        elif result.x or result.objective is not None or result.status == "optimal":
            result.x = None
            result.objective = None
            result.gap = None
            result.gap_certified = False
            result.status = "unknown"
        if self.best_x is None and model is not None and result.bound_valid:
            from discopt.solvers._publication import record_feature_bound

            record_feature_bound("allocation-projection", result.bound, model)
        result.constraint_duals = None  # oracle/split-row multipliers are not source multipliers
        return result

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
        self._source.remember(x, objective)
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
            # A search failure never proves the outer accepted-point region empty.
            if not math.isfinite(bounds[i]) or bounds[i] >= SENTINEL_THRESHOLD:
                proven = certified_infeasible is not None and bool(certified_infeasible[i])
                if not proven:
                    bounds[i] = -np.inf
                    feasible[i] = False
                continue
            if not self._source.check(x):
                bounds[i] = -np.inf
                feasible[i] = False
            else:
                points[i] = self._source.evaluator.evaluate_objective(np.asarray(x, dtype=float))
                self._source.remember(x, points[i])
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
