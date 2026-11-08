"""Bounded set-row RLT over existing binary products, with fixed global rows.

The legacy passes own complete product rows; this pass owns their partial
and known-zero extensions. It never lifts a missing pair or reads a node/probe box for recognition.
"""

from __future__ import annotations

import math
import os
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from discopt.modeling.core import ObjectiveSense, VarType

MAX_PRODUCTS = 32768
MAX_CANDIDATES = 32768
MAX_VISITS = 1_000_000
MAX_WORK = 2_000_000
MAX_ROWS = 4096
MAX_NNZ = 65536


@dataclass(frozen=True)
class Plan:
    groups: tuple[tuple[tuple[int, ...], bool], ...]
    candidates: tuple[tuple[int, int], ...]
    members: dict[int, frozenset[int]]
    owned: frozenset[int]
    products: frozenset[tuple[int, int]]
    zeros: frozenset[tuple[int, int]]
    remaining: int


@dataclass
class DeclaredSource:
    variables: tuple
    rows: tuple
    binary: frozenset
    offsets: dict

    def _flat_var_offset(self, var):
        return self.offsets[var]


_DECLARED = ContextVar("onehot_rlt_declared", default=None)
_ENTRY = ContextVar("onehot_rlt_entry", default=None)


def _may_have_group(rows, source):
    """Cheap necessary conditions of _source_affine and _certified_group.

    Track only signs and integer powers of two, without Fraction arithmetic or
    evaluation-error certification. Nonzero constants keep the side test open.
    Every visited expression also costs at least one unit in the existing gate;
    exhausting its budget before finding a possible group therefore refuses.
    """
    from discopt._flat_index import resolve_scalar_slot
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        IndexExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    remaining = MAX_WORK
    for body, sense, rhs in rows:
        if sense not in ("<=", ">=", "=="):
            continue
        stack = [(iter((body,)), 1, 0)]
        terms, common, constant = set(), None, False
        while stack:
            children, sign, exponent = stack[-1]
            try:
                node = next(children)
            except StopIteration:
                stack.pop()
                continue
            remaining -= 1
            if remaining < 0:
                return False
            if exponent < -1022 or exponent > 1023:
                break  # _source_affine refuses this scale before visiting children.
            if isinstance(node, (Variable, IndexExpression)):
                try:
                    slot = resolve_scalar_slot(node, source)
                except KeyError:
                    break  # Let ordinary model validation report a foreign variable.
                if slot not in source.binary or slot in terms:
                    break
                terms.add(slot)
                scale = sign, exponent
                if len(terms) > 512 or (common is not None and scale != common):
                    break
                common = scale
            elif isinstance(node, Constant):
                if node.value.size != 1:
                    break
                value = float(node.value.reshape(()))
                if not math.isfinite(value):
                    break
                constant |= value != 0
            elif isinstance(node, UnaryOp) and node.op == "neg":
                stack.append((iter((node.operand,)), -sign, exponent))
            elif isinstance(node, SumOverExpression):
                if len(node.terms) > remaining:
                    return False
                # Visit the last child first, without materializing pending siblings.
                stack.append((reversed(node.terms), sign, exponent))
            elif isinstance(node, BinaryOp) and node.op in ("+", "-"):
                stack.append((iter((node.left,)), sign, exponent))
                stack.append((iter((node.right,)), sign if node.op == "+" else -sign, exponent))
            elif isinstance(node, BinaryOp) and node.op == "*":
                scalar, child = node.left, node.right
                if not isinstance(scalar, Constant):
                    scalar, child = child, scalar
                if not isinstance(scalar, Constant) or scalar.value.size != 1:
                    break
                value = float(scalar.value.reshape(()))
                mantissa, power = math.frexp(abs(value))
                if not math.isfinite(value) or mantissa != 0.5:
                    break
                stack.append((iter((child,)), sign if value > 0 else -sign, exponent + power - 1))
            else:
                break
        else:
            if len(terms) < 2 or not math.isfinite(rhs):
                continue
            sign, exponent = common
            if sense != "==" and (sign > 0) != (sense == "<="):
                continue
            # The exact gate requires rhs - constant == the common coefficient.
            # Avoid accumulating constants here: cancellation needs its proof.
            if constant:
                return True
            try:
                if rhs == math.ldexp(float(sign), exponent):
                    return True
            except OverflowError:
                pass
    return False


def _snapshot(model):
    if (
        getattr(model, "_onehot_rlt_uncertified", False)
        or len(model._constraints) > MAX_WORK
        or len(model._variables) > MAX_WORK
    ):
        return DeclaredSource((), (), frozenset(), {})
    continuous = VarType.CONTINUOUS
    if all(v.var_type is continuous for v in model._variables):
        return DeclaredSource((), (), frozenset(), {})
    if sum(v.size for v in model._variables) > MAX_WORK:
        return DeclaredSource((), (), frozenset(), {})
    # Do not import a relaxation builder or flatten continuous domains just to
    # discover that the declared model cannot supply a binary set row.
    offsets, binary, off = {}, set(), 0
    for v in model._variables:
        offsets[v] = off
        if v.var_type in (VarType.BINARY, VarType.INTEGER):
            lb, ub = np.asarray(v.lb).ravel(), np.asarray(v.ub).ravel()
            binary.update(
                off + k for k, (lower, upper) in enumerate(zip(lb, ub)) if 0 <= lower <= upper <= 1
            )
        off += v.size
    if len(binary) < 2:
        return DeclaredSource((), (), frozenset(), {})
    rows = []
    for c in model._constraints:
        if not hasattr(c, "body") or not hasattr(c, "rhs"):
            continue
        try:
            rhs = float(c.rhs)
        except (TypeError, ValueError):
            continue  # array and symbolic sides are outside the scalar subclass
        rows.append((c.body, c.sense, rhs))
    source = DeclaredSource(tuple(model._variables), tuple(rows), frozenset(binary), offsets)
    if not _may_have_group(rows, source):
        return DeclaredSource((), (), frozenset(), {})
    return source


@contextmanager
def declared_source(model, started=None):
    # Retain the outer declared evaluation across nested solves and all preparation.
    started = time.perf_counter() if started is None else started
    source = _DECLARED.get()
    if source is None:
        source = (
            getattr(model, "_onehot_rlt_source", None)
            if getattr(model, "_onehot_rlt_uncertified", False)
            else None
        ) or _snapshot(model)
    model._onehot_rlt_source = source
    entry = _ENTRY.set(started)
    token = _DECLARED.set(source)
    try:
        yield
    finally:
        _DECLARED.reset(token)
        _ENTRY.reset(entry)


def carry_source(src, dst, started=None):
    # Also covers direct preparation followed by a builder call, and worker threads.
    started = time.perf_counter() if started is None else started
    dst._onehot_rlt_uncertified = True
    dst._onehot_rlt_source = (
        _DECLARED.get()
        or (
            getattr(src, "_onehot_rlt_source", None)
            if getattr(src, "_onehot_rlt_uncertified", False)
            else None
        )
        or _snapshot(src)
    )
    print(
        f"[feature] name=onehot-rlt applicable=0 acted=0 "
        f"seconds={time.perf_counter() - started:.9f}",
        file=sys.stderr,
        flush=True,
    )


def enabled():
    return os.environ.get("DISCOPT_ONEHOT_RLT", "0") == "1"


def _polynomial(node, budget):
    """Small degree-two recognizer on the already-built canonical DAG.

    Unknown atoms refuse the whole zero-witness proof, not the set-row pass.
    """
    budget[0] -= 1
    if budget[0] < 0:
        raise ValueError("work budget")
    if node.kind == "var":
        return {(int(node.payload),): Fraction(1)}
    if node.kind == "const":
        return {(): Fraction(float(node.payload))}
    if node.kind == "sum":
        coefs, const = node.payload
        out = {(): Fraction(float(const))}
        for a, child in zip(coefs, node.children):
            for key, value in _polynomial(child, budget).items():
                out[key] = out.get(key, 0) + Fraction(float(a)) * value
        return {k: v for k, v in out.items() if v}
    if node.kind == "prod":
        exponents = node.payload[0]
        out = {(): Fraction(1)}
        for child, exponent in zip(node.children, exponents):
            if exponent not in (1, 2):
                raise ValueError("nonquadratic")
            part = _polynomial(child, budget)
            for _ in range(int(exponent)):
                new = defaultdict(Fraction)
                for ka, a in out.items():
                    for kb, b in part.items():
                        budget[0] -= 1
                        if budget[0] < 0 or len(ka) + len(kb) > 2:
                            raise ValueError("distribution budget")
                        new[tuple(sorted(ka + kb))] += a * b
                out = new
        return dict(out)
    if node.kind == "pow" and node.payload == 2:
        part = _polynomial(node.children[0], budget)
        if len(part) == 1:
            key, a = next(iter(part.items()))
            if len(key) == 1:
                return {key + key: a * a}
    raise ValueError("unsupported polynomial")


def _zero_witness(ctx, model, groups, owned, binary, budget):
    """Whole-model uniform zero-cost transport certificate (including unequal sets)."""
    if not all(eq for g, eq in groups):
        return False
    if model._objective is None or model._objective.sense != ObjectiveSense.MINIMIZE:
        return False
    from discopt._relax.model_utils import flat_variable_bounds

    lb, ub = flat_variable_bounds(model)
    if any(lb[i] != 0 or ub[i] != 1 for i in binary):
        return False
    location = {}
    for gi, (group, _) in enumerate(groups):
        for v in group:
            if v in location:
                return False
            location[v] = gi
    if set(location) != binary:
        return False
    try:
        poly = _polynomial(ctx._analysis.dag.objective, budget)
        other = set(range(ctx.n_orig)) - binary
        if other:
            if len(other) != 1 or len(owned) + 1 != len(ctx._analysis.dag.constraints):
                return False
            carrier = next(iter(other))
            if (
                set(poly) != {(carrier,)}
                or poly[carrier,] <= 0
                or not lb[carrier] <= 0 <= ub[carrier]
            ):
                return False
            remaining = set(range(len(ctx._analysis.dag.constraints))) - owned
            row_id = next(iter(remaining))
            ci = ctx._analysis.dag.constraint_index[row_id]
            con = model._constraints[ci]
            nodes = [
                n
                for i, n in zip(ctx._analysis.dag.constraint_index, ctx._analysis.dag.constraints)
                if i == ci
            ]
            if len(nodes) != 1 or con.sense not in ("<=", ">=", "=="):
                return False
            poly = _polynomial(nodes[0], budget)
            poly[()] = poly.get((), 0) - Fraction(float(con.rhs))
            cc = poly.pop((carrier,), 0)
            if not cc or (cc > 0 and con.sense == "<=") or (cc < 0 and con.sense == ">="):
                return False
            poly = {key: -a / cc for key, a in poly.items() if a}
        elif len(owned) != len(ctx._analysis.dag.constraints):
            return False
    except (ValueError, OverflowError, RecursionError):
        return False
    blocks = defaultdict(set)
    for key, a in poly.items():
        if not a:
            continue
        if len(key) != 2 or a < 0 or key[0] == key[1]:
            return False
        x, y = key
        if x not in location or y not in location:
            return False  # a nonlinear carrier is outside the pure-label model
        gx, gy = location[x], location[y]
        if gx == gy:
            continue
        if gx > gy:
            x, y, gx, gy = y, x, gy, gx
        blocks[gx, gy].add((x, y))
    # A max-flow over zero entries; capacities give uniform marginals after
    # dividing by |left|*|right|. No global integer labeling is asserted.
    for (ga, gb), positive in blocks.items():
        left, right = groups[ga][0], groups[gb][0]
        nl, nr = len(left), len(right)
        source, sink = nl + nr, nl + nr + 1
        graph = [[] for _ in range(sink + 1)]

        def edge(a, b, c):
            graph[a].append([b, c, len(graph[b])])
            graph[b].append([a, 0, len(graph[a]) - 1])

        for i in range(nl):
            edge(source, i, nr)
        for j in range(nr):
            edge(nl + j, sink, nl)
        for i, x in enumerate(left):
            for j, y in enumerate(right):
                budget[0] -= 1
                if budget[0] < 0:
                    return False
                if (x, y) not in positive:
                    edge(i, nl + j, nl * nr)
        total = 0
        while total < nl * nr:
            parent = {source: None}
            queue = [source]
            for a in queue:
                for ei, (b, cap, _) in enumerate(graph[a]):
                    budget[0] -= 1
                    if budget[0] < 0:
                        return False
                    if cap and b not in parent:
                        parent[b] = a, ei
                        queue.append(b)
                if sink in parent:
                    break
            if sink not in parent:
                return False
            v, amount = sink, nl * nr
            while v != source:
                a, ei = parent[v]
                amount = min(amount, graph[a][ei][1])
                v = a
            v = sink
            while v != source:
                a, ei = parent[v]
                b, _, reverse = graph[a][ei]
                graph[a][ei][1] -= amount
                graph[b][reverse][1] += amount
                v = a
            total += amount
    return True


def _affine(node, budget):
    budget[0] -= 1
    if budget[0] < 0:
        raise ValueError("work budget")
    if node.kind == "var":
        return {int(node.payload): Fraction(1)}, Fraction(0)
    if node.kind == "const":
        return {}, Fraction(float(node.payload))
    if node.kind != "sum":
        return None
    coefs, constant = node.payload
    terms, constant = {}, Fraction(float(constant))
    for a, child in zip(coefs, node.children):
        form = _affine(child, budget)
        if form is None:
            return None
        subterms, subconst = form
        a = Fraction(float(a))
        constant += a * subconst
        for i, value in subterms.items():
            budget[0] -= 1
            if budget[0] < 0:
                raise ValueError("work budget")
            terms[i] = terms.get(i, 0) + a * value
    return {i: a for i, a in terms.items() if a}, constant


def _source_affine(body, model, budget):
    """Certify the original evaluation, before canonical coefficient rounding.

    Refuse repeated slots and unsupported array/nonlinear forms. Power-of-two
    scalar products are exact except for negligible underflow; a gamma bound
    encloses the original additions, including cancellation of constants.
    _may_have_group must accept a superset of the forms recognized here.
    """
    from discopt._flat_index import resolve_scalar_slot
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        IndexExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )
    from discopt.validation.feasibility import INT_TOL

    terms, constant, magnitude = {}, Fraction(0), Fraction(0)
    scale_sum = Fraction(0)
    stack = [(iter((body,)), Fraction(1))]
    steps = 0
    while stack:
        children, scale = stack[-1]
        try:
            node = next(children)
        except StopIteration:
            stack.pop()
            continue
        budget[0] -= 1
        steps += 1
        if budget[0] < 0:
            raise ValueError("work budget")
        if not math.isfinite(float(scale)) or abs(scale) < sys.float_info.min:
            return None
        scale_sum += abs(scale)
        if isinstance(node, Constant):
            if node.value.size != 1:
                return None
            value = float(node.value.reshape(()))
            if not math.isfinite(value):
                return None
            value = scale * Fraction(value)
            constant += value
            magnitude += abs(value)
        elif isinstance(node, (Variable, IndexExpression)):
            slot = resolve_scalar_slot(node, model)
            if slot is None or slot in terms:
                return None
            terms[slot] = scale
            magnitude += abs(scale) * Fraction(1 + INT_TOL)
        elif isinstance(node, UnaryOp) and node.op == "neg":
            stack.append((iter((node.operand,)), -scale))
        elif isinstance(node, SumOverExpression):
            if len(node.terms) > budget[0]:
                raise ValueError("work budget")
            stack.append((reversed(node.terms), scale))
        elif isinstance(node, BinaryOp) and node.op in ("+", "-"):
            stack.append((iter((node.left,)), scale))
            stack.append((iter((node.right,)), scale if node.op == "+" else -scale))
        elif isinstance(node, BinaryOp) and node.op == "*":
            scalar, child = node.left, node.right
            if not isinstance(scalar, Constant):
                scalar, child = child, scalar
            if not isinstance(scalar, Constant) or scalar.value.size != 1:
                return None
            value = float(scalar.value.reshape(()))
            if not math.isfinite(value) or value == 0 or math.frexp(abs(value))[0] != 0.5:
                return None
            stack.append((iter((child,)), scale * Fraction(value)))
        else:
            return None
    gamma = (2 * steps + 8) * sys.float_info.epsilon
    gamma /= 1 - gamma
    # Each operation's underflow can be amplified by its remaining outer
    # scale; multiplying only by the visit count would miss that amplification.
    underflow = float(scale_sum * Fraction(sys.float_info.min))
    error = math.nextafter(2 * gamma * float(magnitude) + 2 * underflow, math.inf)
    if not math.isfinite(error):
        return None
    return (terms, constant), error


def _context_fits(ctx, model):
    return (
        ctx.n_orig <= MAX_WORK
        and len(model._constraints) <= MAX_WORK
        and 0 < len(ctx.bilinear_map) <= MAX_PRODUCTS
    )


def _plan(ctx, model):
    from discopt._relax.milp_relaxation import _flat_variable_types
    from discopt._relax.model_utils import flat_variable_bounds

    if not _context_fits(ctx, model):
        return None
    budget = [MAX_WORK]
    lb, ub = flat_variable_bounds(model)
    types = _flat_variable_types(model)
    binary = {
        i
        for i, typ in enumerate(types)
        if typ in (VarType.BINARY, VarType.INTEGER) and 0 <= lb[i] <= ub[i] <= 1
    }
    if not binary:
        return None
    products = frozenset(
        (min(a, b), max(a, b))
        for a, b in ctx.bilinear_map
        if a != b and a in binary and b in binary
    )
    if not products:
        return None
    declared = _DECLARED.get() or getattr(model, "_onehot_rlt_source", None)
    # A direct builder on a declared model needs no preparation provenance.
    if declared is None:
        declared = _snapshot(model)
    # Remap only identical variable objects with identical scalar layouts.
    mapping, offset = {}, 0
    for v in model._variables:
        if v in declared.offsets:
            base = declared.offsets[v]
            mapping.update((base + k, offset + k) for k in range(v.size))
        offset += v.size
    # The multiplier needs the declared [0,1] integer-domain guarantee too;
    # preparation tightening a wider integer is not a declared acceptance proof.
    declared_binary = {mapping[k] for k in declared.binary if k in mapping}
    products = frozenset(
        (a, b) for a, b in products if a in declared_binary and b in declared_binary
    )
    if not products:
        return None
    certified = set()
    for body, sense, rhs in declared.rows:
        if sense not in ("<=", ">=", "=="):
            continue
        try:
            source = _source_affine(body, declared, budget)
        except (ValueError, OverflowError, RecursionError):
            return None
        group = _certified_group(source, sense, rhs, declared.binary)
        if group is not None and all(k in mapping for k in group[0]):
            certified.add((tuple(sorted(mapping[k] for k in group[0])), group[1]))
    groups, owned, group_ids = [], set(), {}
    for row_id, (ci, node) in enumerate(
        zip(ctx._analysis.dag.constraint_index, ctx._analysis.dag.constraints)
    ):
        con = model._constraints[ci]
        budget[0] -= 1
        if budget[0] < 0:
            return None
        if con.sense not in ("<=", ">=", "=="):
            continue
        try:
            form = _affine(node, budget)
            if form is None:
                continue
            source = _source_affine(con.body, model, budget)
        except (ValueError, OverflowError, RecursionError):
            return None
        if source is None or source[0] != form:
            continue
        group = _certified_group(source, con.sense, float(con.rhs), binary)
        if group is None or group not in certified:
            continue
        if group not in group_ids:
            group_ids[group] = len(groups)
            groups.append(group)
        owned.add(row_id)
    members = defaultdict(set)
    for gi, (group, _) in enumerate(groups):
        for i in group:
            members[i].add(gi)
    zeros, nonzeros = set(), set()

    def incompatible(a, b):
        key = (min(a, b), max(a, b))
        if key not in zeros and key not in nonzeros:
            left, right = members[a], members[b]
            if len(left) > len(right):
                left, right = right, left
            found = False
            for gi in left:
                budget[0] -= 1
                if budget[0] < 0:
                    raise ValueError("incidence budget")
                if gi in right:
                    found = True
                    break
            (zeros if found else nonzeros).add(key)
        return key in zeros

    candidates, complete = set(), {}
    try:
        for a, b in sorted(products):
            for i, j in ((a, b), (b, a)):
                for gi in members[i]:
                    budget[0] -= 1
                    if budget[0] < 0:
                        return None
                    if gi not in members[j]:
                        candidates.add((gi, j))
                        if len(candidates) > MAX_CANDIDATES:
                            return None
        if sum(len(groups[gi][0]) for gi, j in candidates) > MAX_VISITS:
            return None
        useful = set()
        for gi, j in sorted(candidates):
            known = zero = 0
            for k in groups[gi][0]:
                budget[0] -= 4
                if budget[0] < 0:
                    return None
                if incompatible(k, j):
                    zero += 1
                elif (min(k, j), max(k, j)) in products:
                    known += 1
            if known and known + zero > 1:
                useful.add((gi, j))
                complete[gi, j] = groups[gi][1] and known + zero == len(groups[gi][0])
        # Zero rows for existing products use the same charged incidence proof.
        for a, b in products:
            incompatible(a, b)
    except ValueError:
        return None
    candidates = useful
    if not candidates:
        return None
    if _zero_witness(ctx, model, groups, owned, binary, budget):
        return None
    if budget[0] < 0:
        return None

    return Plan(
        tuple(groups),
        tuple(sorted(candidates, key=lambda p: (not complete[p], p))),
        {i: frozenset(g) for i, g in members.items()},
        frozenset(owned),
        products,
        frozenset(zeros),
        budget[0],
    )


def _certified_group(source, sense, rhs, binary):
    from discopt.validation.feasibility import ABS_TOL, INT_TOL

    if source is None:
        return None
    (terms, const), evaluation_error = source
    terms = {i: a for i, a in terms.items() if a}
    if not 2 <= len(terms) <= 512 or not terms.keys() <= binary:
        return None
    values = set(terms.values())
    if len(values) != 1:
        return None
    a = values.pop()
    if not math.isfinite(rhs) or not a or Fraction(rhs) - const != a:
        return None
    if sense != "==" and (a > 0) != (sense == "<="):
        return None
    allowed = ABS_TOL * max(1.0, abs(rhs), float(abs(a)) * (1 + INT_TOL))
    if abs(a) * (1 - len(terms) * INT_TOL) <= allowed + evaluation_error:
        return None
    return tuple(sorted(terms)), sense == "=="


def _emit(ctx, model, *, rlt_lineq=False, rlt_ineq=False):
    """Add global fixed rows; legacy passes retain all of their own candidates."""
    # Recheck every context, including cache hits, before copying domain metadata
    # or iterating a product map that may exceed the admission budget.
    if not _context_fits(ctx, model):
        return frozenset()
    declared = _DECLARED.get() or getattr(model, "_onehot_rlt_source", None)
    if declared is not None and not declared.rows:
        model._onehot_rlt_plan = (ctx._analysis, None, None, ())
        return frozenset()
    # Analysis is pinned to the source DAG. A new analysis cannot reuse a plan.
    domain_key = (
        tuple(
            (v.var_type, np.asarray(v.lb).tobytes(), np.asarray(v.ub).tobytes())
            for v in model._variables
        ),
        tuple((id(c.body), c.sense, float(c.rhs)) for c in model._constraints),
    )
    domain_key += (
        rlt_lineq,
        rlt_ineq,
        id(_DECLARED.get() or getattr(model, "_onehot_rlt_source", None)),
    )
    cache = getattr(model, "_onehot_rlt_plan", None)
    if cache is None or cache[0] is not ctx._analysis or cache[2] != domain_key:
        plan = _plan(ctx, model)
        templates = () if plan is None else _templates(plan, rlt_lineq, rlt_ineq)
        model._onehot_rlt_plan = (ctx._analysis, plan, domain_key, templates)
    else:
        plan, templates = cache[1], cache[3]
    if plan is None:
        return frozenset()
    prod = {(min(a, b), max(a, b)): col for (a, b), col in ctx.bilinear_map.items()}
    if not plan.products <= prod.keys():
        return frozenset()
    for terms, rhs in templates:
        row = {prod[key] if isinstance(key, tuple) else key: a for key, a in terms}
        before = len(ctx.rows)
        ctx.add_row(row, rhs)
        if len(ctx.rows) > before:
            ctx.nonenvelope_rows.append(before)
    return plan.owned if templates else frozenset()


def _templates(plan, rlt_lineq, rlt_ineq):
    """Select semantic rows once; cache hits do no incidence or candidate work."""
    from discopt.validation.feasibility import INT_TOL

    rows = []
    budget = plan.remaining
    seen = set()
    nnz = 0
    eta = INT_TOL
    error = 2 * eta + eta * eta  # true products of accepted original coordinates

    def add(row, rhs):
        nonlocal nnz, budget
        budget -= len(row) + 1
        if budget < 0:
            return False
        row = {i: a for i, a in row.items() if a}
        sig = (tuple(sorted(row.items(), key=lambda p: (isinstance(p[0], tuple), p[0]))), rhs)
        if not row or sig in seen:
            return True
        if len(rows) == MAX_ROWS or nnz + len(row) > MAX_NNZ:
            return False
        seen.add(sig)
        rows.append((row, math.nextafter(rhs, math.inf)))
        nnz += len(row)
        return True

    # Existing incompatible product columns retain their original graph/uses.
    for pair in sorted(plan.products):
        budget -= 1
        if budget < 0:
            return ()
        if pair in plan.zeros:
            if not add({pair: 1.0}, error):
                break
    for gi, j in plan.candidates:
        group, eq = plan.groups[gi]
        known, zero, missing = [], [], []
        for k in group:
            budget -= 1
            if budget < 0:
                return ()
            if (min(k, j), max(k, j)) in plan.zeros:
                zero.append(k)
            elif (min(k, j), max(k, j)) in plan.products:
                known.append(k)
            else:
                missing.append(k)
        if not known or len(known) + len(zero) <= 1:
            continue
        # The existing equality/inequality passes own complete product rows.
        # This pass owns the missing/known-zero extension. Do not disable any
        # legacy candidates when the new static budget is exhausted.
        if not zero and not missing and (rlt_lineq if eq else rlt_ineq):
            continue
        upper = {j: -1.0}
        for k in known:
            col = (min(k, j), max(k, j))
            upper[col] = upper.get(col, 0.0) + 1.0
        margin = eta + len(known) * error
        if not add(upper, margin):
            break
        lower = {i: -a for i, a in upper.items()}
        if eq and not missing:
            rhs = margin
        else:
            for k in known + zero:
                lower[k] = lower.get(k, 0.0) + 1.0
            rhs = 1.0 + margin + (len(known) + len(zero)) * eta
        if not add(lower, rhs):
            break
    return tuple((tuple(row.items()), rhs) for row, rhs in rows)


def begin(model, initial_seconds):
    """One solve's activity, including solves that never build a relaxation."""
    started = _ENTRY.get()
    if started is None:
        started = time.perf_counter() - initial_seconds
    initial_seconds = time.perf_counter() - started
    model._onehot_rlt_plan = None
    model._onehot_rlt_stats = [0.0, False, False]
    print(
        f"[feature] name=onehot-rlt applicable=0 acted=0 seconds={initial_seconds:.9f}",
        file=sys.stderr,
        flush=True,
    )

    return started


def emit(ctx, model, *, rlt_lineq=False, rlt_ineq=False, started=None):
    started = time.perf_counter() if started is None else started
    before = len(ctx.rows)
    stats = getattr(model, "_onehot_rlt_stats", None)
    if stats is None:
        stats = model._onehot_rlt_stats = [0.0, False, False]
    try:
        return _emit(ctx, model, rlt_lineq=rlt_lineq, rlt_ineq=rlt_ineq)
    finally:
        elapsed = time.perf_counter() - started
        stats[0] += elapsed
        cache = getattr(model, "_onehot_rlt_plan", None)
        stats[1] |= cache is not None and cache[1] is not None
        stats[2] |= len(ctx.rows) > before
        print(
            f"[feature] name=onehot-rlt applicable={int(stats[1])} "
            f"acted={int(stats[2])} seconds={elapsed:.9f}",
            file=sys.stderr,
            flush=True,
        )
