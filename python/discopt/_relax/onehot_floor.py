"""Exact, bounded integer floor for complete one-of line-distance objectives.

Only the native spatial producer calls this, behind its default-OFF switch.
There is no model cache: each call authenticates the current model and the actual
native objective. A refusal leaves the producer's spec unchanged.

Capacity rows are read exactly from stored binary64 values, while the solver
accepts points within a tolerance. A capacity count is used only if every point
it removes misses a capacity row by more than a margin covering the solver's
tolerances; otherwise the whole attempt refuses.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction as F

import numpy as np

from discopt._feature_markers import feature_marker
from discopt.modeling import core as c

#: The solver accepts a row violated by at most the larger of an absolute 1e-4
#: (``_check_constraint_feasibility``) and 1e-6 of the row's scale at the snapped
#: integer point (``verify_point``); the margin bounds it by their sum.
_ABSOLUTE_TOLERANCE = F(1, 10_000)
_RELATIVE_TOLERANCE = F(1, 1_000_000)
#: Distance from an integer at which the solver counts a coordinate as integral.
_INTEGRALITY_TOLERANCE = F(1, 100_000)
#: Doubling covers floating-point rounding in the solver's own evaluation.
_MARGIN_FACTOR = 2


class _Refuse(Exception):
    pass


class _Budget:
    def __init__(self, deadline):
        self.deadline = (
            min(time.perf_counter() + 0.5, deadline)
            if deadline is not None
            else time.perf_counter() + 0.5
        )
        self.work = 0

    def check(self, q=None):
        self.work += 1
        if self.work > 200000 or time.perf_counter() >= self.deadline:
            raise _Refuse("work/deadline")
        if q is not None and max(q.numerator.bit_length(), q.denominator.bit_length()) > 256:
            raise _Refuse("rational bit cap")
        return q

    def scalar(self, v):
        a = np.asarray(v)
        if (
            a.shape != ()
            or a.dtype.kind not in "fiu"
            or (a.dtype.kind == "f" and a.dtype.itemsize > 8)
            or not math.isfinite(float(a))
        ):
            raise _Refuse("scalar")
        return self.check(F(int(a)) if a.dtype.kind in "iu" else F(float(a)))


def _poly(expr, variables, budget):
    out = {}
    stack = [(expr, F(1))]
    while stack:
        budget.check()
        x, scale = stack.pop()
        if type(x) is c.SumOverExpression:
            if len(x.terms) > 10000:
                raise _Refuse("sum cap")
            if len(stack) + len(x.terms) > 20000:
                raise _Refuse("allocation cap")
            stack.extend((z, scale) for z in x.terms)
            continue
        if type(x) is c.UnaryOp and x.op in ("neg", "-"):
            stack.append((x.operand, -scale))
            continue
        if type(x) is c.BinaryOp and x.op in ("+", "-"):
            stack.extend(((x.left, scale), (x.right, scale if x.op == "+" else -scale)))
            continue
        factors, mon = [x], []
        while factors:
            budget.check()
            z = factors.pop()
            if type(z) is c.BinaryOp and z.op == "*":
                factors.extend((z.left, z.right))
            elif type(z) is c.Constant:
                scale = budget.check(scale * budget.scalar(z.value))
            elif type(z) is c.Variable and id(z) in variables:
                mon.append(variables[id(z)])
                if len(mon) > 2:
                    raise _Refuse("degree")
            else:
                raise _Refuse("operator/foreign variable")
        key = tuple(sorted(mon))
        out[key] = budget.check(out.get(key, F(0)) + scale)
        if len(out) > 10000 or len(stack) > 20000:
            raise _Refuse("term/allocation cap")
    return {k: v for k, v in out.items() if v}


def _source(model, budget):
    if (
        type(model) is not c.Model
        or not 2 <= len(model._variables) <= 512
        or len(model._constraints) > 256
    ):
        raise _Refuse("source size/type")
    for attr in (
        "_parameters",
        "_complementarities",
        "_gdp_factory_disjunctions",
        "_gdp_factory_disjuncts",
        "_builder_linear_blocks",
        "_recentre_inner",
    ) + c.VALIDATION_GUARD_ATTRS:
        if getattr(model, attr, None):
            raise _Refuse("extra semantics")
    if model._num_builder_constraint_rows() or any(
        getattr(model, a, None) is not None
        for a in ("_builder", "_builder_linear_objective", "_builder_quadratic_objective")
    ):
        raise _Refuse("builder semantics")
    variables = {}
    for i, v in enumerate(model._variables):
        budget.check()
        if (
            type(v) is not c.Variable
            or v.model is not model
            or v._index != i
            or v.shape != ()
            or v.var_type not in (c.VarType.INTEGER, c.VarType.BINARY)
            or budget.scalar(v.lb) != 0
            or budget.scalar(v.ub) != 1
            or id(v) in variables
        ):
            raise _Refuse("domain/ownership")
        variables[id(v)] = i
    if model._objective is None or model._objective.sense != c.ObjectiveSense.MINIMIZE:
        raise _Refuse("sense")
    obj = _poly(model._objective.expression, variables, budget)
    if not obj or any(len(k) != 2 or k[0] == k[1] for k in obj):
        raise _Refuse("complete pair-only objective")
    rows, groups = [], []
    covered = set()
    for row in model._constraints:
        budget.check()
        p = _poly(row.body, variables, budget)
        rhs = budget.check(budget.scalar(row.rhs) - p.pop((), F(0)))
        if row.sense not in ("==", "<=", ">=") or any(len(k) != 1 for k in p):
            raise _Refuse("non-affine row")
        a = {k[0]: v for k, v in p.items()}
        if row.sense == ">=":
            a, rhs = {k: -v for k, v in a.items()}, -rhs
        rows.append((row.sense, a, rhs))
        if row.sense == "==" and rhs == 1 and 2 <= len(a) <= 16 and all(v == 1 for v in a.values()):
            if covered.intersection(a):
                raise _Refuse("overlapping groups")
            groups.append(tuple(sorted(a)))
            covered.update(a)
    if covered != set(range(len(variables))) or len(groups) < 2:
        raise _Refuse("group coverage")
    return obj, rows, groups


def _floor(obj, rows, groups, budget):
    owner = {v: g for g, group in enumerate(groups) for v in group}
    blocks = {}
    for (i, j), q in obj.items():
        budget.check(q)
        g, h = sorted((owner[i], owner[j]))
        if g == h:
            raise _Refuse("within-group objective")
        blocks.setdefault((g, h), {})[(i, j) if owner[i] == g else (j, i)] = q
    # Infer each group's label order from distance between row profiles of one
    # incident complete table. Endpoints are the farthest profiles. This is
    # invariant under source column permutations, up to a harmless reflection.
    orders = {}
    tables = {}
    base = F(0)
    for (g, h), values in blocks.items():
        G, H = groups[g], groups[h]
        if len(G) != len(H) or len(values) != len(G) * len(H):
            raise _Refuse("incomplete/non-square block")
        B = [[values[i, j] for j in H] for i in G]
        minimum = min(values.values())
        base = budget.check(base + minimum)
        for group_id, group, profiles in ((g, G, B), (h, H, list(zip(*B)))):
            if group_id in orders:
                continue
            dist = {
                (i, j): max(abs(x - y) for x, y in zip(profiles[i], profiles[j]))
                for i in range(len(group))
                for j in range(len(group))
            }
            budget.check()
            endpoint, _ = max(dist, key=dist.get)
            orders[group_id] = tuple(
                group[i] for i in sorted(range(len(group)), key=lambda i: dist[endpoint, i])
            )
        tables[g, h] = (values, minimum)
    if len(orders) != len(groups):
        raise _Refuse("isolated group")
    # Each table must be m+w*|a-b|, possibly after reflecting one local order.
    edges, orientation = [], {}
    for (g, h), (values, minimum) in tables.items():
        G, H = orders[g], orders[h]
        accepted = None
        for reverse in (False, True):
            J = H[::-1] if reverse else H
            weight = values[G[0], J[1]] - minimum
            if weight > 0 and all(
                values[i, j] == minimum + weight * abs(a - b)
                for a, i in enumerate(G)
                for b, j in enumerate(J)
            ):
                accepted = reverse, weight
                break
        budget.check()
        if accepted is None:
            raise _Refuse("not a line metric")
        reverse, weight = accepted
        edges.append((weight, g, h))
        orientation[g, h] = reverse
    flips, todo = {0: False}, [0]
    while todo:
        g = todo.pop()
        for a, b in orientation:
            budget.check()
            if g not in (a, b):
                continue
            h = b if g == a else a
            flip = flips[g] ^ orientation[a, b]
            if h in flips and flips[h] != flip:
                raise _Refuse("inconsistent label orders")
            if h not in flips:
                flips[h] = flip
                todo.append(h)
    if len(flips) != len(groups):
        raise _Refuse("disconnected graph")
    labels = {
        v: k for g in orders for k, v in enumerate(orders[g][::-1] if flips[g] else orders[g])
    }
    # A full per-label capacity family with identical positive item weights
    # implies occupied_labels >= ceil(total_weight / max_label_capacity).
    families = {}
    for sense, a, rhs in rows:
        budget.check()
        if sense == "==" or not a or rhs <= 0 or any(v <= 0 for v in a.values()):
            continue
        label_set = {labels[i] for i in a}
        weights = {owner[i]: q for i, q in a.items()}
        if len(label_set) != 1 or len(weights) != len(a):
            continue
        key = tuple(sorted(weights.items()))
        families.setdefault(key, {}).setdefault(next(iter(label_set)), []).append(rhs)
    span = 0
    nlabels = len(groups[0])
    if any(len(group) != nlabels for group in groups):
        raise _Refuse("inconsistent labels")
    for weights, capacities in families.items():
        budget.check()
        if set(capacities) != set(range(nlabels)):
            continue
        total = budget.check(sum((q for _, q in weights), F(0)))
        cap = max(min(v) for v in capacities.values())
        occupied = math.ceil(total / cap)
        # Even infeasible capacities cannot confer an infeasibility claim here.
        if occupied > nlabels:
            raise _Refuse("infeasible capacity family")
        # A point on fewer labels loads one of them to at least total/(occupied-1).
        # The solver must reject that, so it has to miss the capacity by more than
        # the row's tolerance at a [0, 1] point plus its integrality movement.
        if occupied > 1:
            tolerance = _ABSOLUTE_TOLERANCE + _RELATIVE_TOLERANCE * (1 + cap + total)
            margin = _MARGIN_FACTOR * (tolerance + _INTEGRALITY_TOLERANCE * total)
            if budget.check(total / (occupied - 1) - cap) <= margin:
                raise _Refuse("capacity inside the solver tolerance")
        span = max(span, occupied - 1)
    # Maximum-bottleneck spanning tree; validity needs only connectivity and
    # the minimum authenticated edge, not Kruskal's optimality.
    parent = list(range(len(groups)))

    def root(g):
        while parent[g] != g:
            g = parent[g]
        return g

    tree = []
    for weight, g, h in sorted(edges, reverse=True):
        budget.check()
        a, b = root(g), root(h)
        if a != b:
            parent[a] = b
            tree.append(weight)
    if len(tree) != len(groups) - 1:
        raise _Refuse("tree")
    return base, budget.check(base + min(tree) * span)


def _native_objective(spec, obj, budget):
    # Authenticate the actual native carrier exactly, including aggregation.
    # This first port accepts only direct original-variable products, no
    # affine intermediates, objective offsets, linear residual or sign change.
    if spec["meta_obj_sense_sign"] != 1 or spec["meta_obj_offset"] != 0 or len(spec["term_kind"]):
        raise _Refuse("native mapping")
    actual, outputs = {}, set()
    for k, w in enumerate(spec["blf_w"]):
        budget.check()
        mon = []
        for side in ("a", "b"):
            ptr, cols, coeffs, const = (
                spec["blf_" + side + "_" + s] for s in ("ptr", "cols", "coeffs", "const")
            )
            start, end = int(ptr[k]), int(ptr[k + 1])
            if (
                end - start != 1
                or budget.scalar(coeffs[start]) != 1
                or budget.scalar(const[k]) != 0
                or int(cols[start]) >= spec["n_orig"]
            ):
                raise _Refuse("native product")
            mon.append(int(cols[start]))
        w = int(w)
        if w in outputs or w < spec["n_orig"]:
            raise _Refuse("native ownership")
        outputs.add(w)
        key = tuple(sorted(mon))
        actual[key] = budget.check(actual.get(key, F(0)) + budget.scalar(spec["c"][w]))
    if (
        any(q and i not in outputs for i, q in enumerate(spec["c"]))
        or {k: v for k, v in actual.items() if v} != obj
        or not all(spec["integrality"][: spec["n_orig"]])
    ):
        raise _Refuse("native complete objective/integrality")


def add_floor(model, spec, deadline=None):
    """Publish one global integer-valid fixed row, or return unchanged on refusal.

    A fresh returned dict owns fresh fixed-row arrays; the original spec/model
    remain untouched. The native kernel consumes these fixed rows at every node.
    Reports the feature's marker line: applicable means the one-of source was
    captured, acted means the row is published.
    """
    started = time.perf_counter()
    admitted = []
    result = spec
    try:
        result = _add_floor(model, spec, deadline, admitted)
        return result
    finally:
        feature_marker(
            "onehot-transport-floor",
            applicable=admitted,
            acted=result is not spec,
            seconds=time.perf_counter() - started,
        )


def _add_floor(model, spec, deadline, admitted):
    """The attempt itself. Appends to ``admitted`` once the source is captured."""
    budget = _Budget(deadline)
    try:
        # Bound extra copies of an already large ordinary relaxation before
        # source traversal or publication-array allocation.
        if (
            spec["n_cols"] > 16384
            or len(spec["fixed_rhs"]) >= 32768
            or len(spec["fixed_cols"]) + spec["n_cols"] > 262144
        ):
            raise _Refuse("native publication allocation cap")
        obj, rows, groups = _source(model, budget)
        admitted.append(True)
        base, floor = _floor(obj, rows, groups, budget)
        _native_objective(spec, obj, budget)
        value = float(floor)
        if not math.isfinite(value):
            raise _Refuse("export")
        if F(value) > floor:
            value = math.nextafter(value, -math.inf)
        budget.check()
        cols = np.flatnonzero(spec["c"])
        out = dict(spec)
        out["fixed_row_ptr"] = np.append(spec["fixed_row_ptr"], len(spec["fixed_cols"]) + len(cols))
        out["fixed_cols"] = np.concatenate((spec["fixed_cols"], cols))
        out["fixed_coeffs"] = np.concatenate((spec["fixed_coeffs"], -spec["c"][cols]))
        out["fixed_rhs"] = np.append(spec["fixed_rhs"], -value)
        # Read back the stored row, rather than inferring it from intended input.
        if F(float(out["fixed_rhs"][-1])) < -floor or not np.array_equal(
            -out["fixed_coeffs"][-len(cols) :], spec["c"][cols]
        ):
            raise _Refuse("stored row")
        budget.check()
        out["meta_onehot_floor"] = value
        out["meta_onehot_block_floor"] = str(base)
        return out
    except _Refuse:
        return spec
