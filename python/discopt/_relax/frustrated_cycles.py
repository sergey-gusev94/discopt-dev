"""Certified bounds and cycle rows for quadratic objectives on the unit box.

Graph search is untrusted. Exact dyadic normalization, support checking and
native acceptance adapters own every published row and objective endpoint.
The solve entry points call a completed preparation step; they are never wrapped.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import os
import time

import numpy as np

from discopt.modeling.core import (
    BinaryOp, Constant, IndexExpression, Model, ObjectiveSense, Parameter,
    SumExpression, SumOverExpression, UnaryOp, Variable, VarType,
)

ENABLED = os.environ.get("DISCOPT_FRUSTRATED_CYCLES", "0").strip().lower() in {"1", "true", "yes", "on"}
F = Fraction
ZERO = F(0)
HALF = F(1, 2)


class Refusal(Exception):
    """Unsupported structure, arithmetic, acceptance path, or exhausted budget."""


@dataclass
class Budget:
    deadline: float = math.inf
    operations: int = 0
    visits: int = 0

    def charge(self, amount=1):
        self.operations += amount
        if self.operations > 2_000_000 or self.visits > 1_000_000:
            raise Refusal("normalization work budget")
        if self.operations % 1024 < amount and time.perf_counter() >= self.deadline:
            raise Refusal("normalization deadline")


def _number(value):
    v = float(value)
    if not math.isfinite(v):
        raise Refusal("nonfinite coefficient")
    return F(v)


def _checked(value):
    if value.numerator.bit_length() > 4096 or value.denominator.bit_length() > 4096:
        raise Refusal("coefficient bit budget")
    return value


@dataclass
class Quadratic:
    polynomial: dict
    boxes: list
    binary: list
    references: list
    atoms: list
    constant: F
    half: F
    carrier: tuple | None
    multiplier: F
    source: object
    support: list = field(default_factory=list)
    bound: F | None = None
    acceptance_bound: float | None = None
    seconds: float = 0.
    scans: int = 0
    wedges: int = 0
    rows: int = 0


class _Reader:
    def __init__(self, model, budget):
        self.budget = budget
        self.boxes = []
        self.binary = []
        self.references = []
        self.offsets = {}
        for var in model._variables:
            self.offsets[id(var)] = len(self.boxes)
            lb = np.broadcast_to(np.asarray(var.lb), var.shape or ()).reshape(-1)
            ub = np.broadcast_to(np.asarray(var.ub), var.shape or ()).reshape(-1)
            for elem in range(var.size):
                lo, hi = float(lb[elem]), float(ub[elem])
                if math.isnan(lo) or math.isnan(hi) or lo > hi:
                    raise Refusal("invalid variable box")
                self.boxes.append((lo, hi))
                self.binary.append(var.var_type in (VarType.INTEGER, VarType.BINARY) and lo >= 0 and hi <= 1)
                index = np.unravel_index(elem, var.shape) if var.shape else None
                self.references.append(var if index is None else var[index[0] if len(index) == 1 else index])

    def leaf(self, node):
        if isinstance(node, Variable):
            if node.size != 1:
                raise Refusal("array leaf outside a scalar contraction")
            return self.offsets[id(node)]
        if isinstance(node, IndexExpression) and isinstance(node.base, Variable):
            var = node.base
            index = node.index
            if isinstance(index, (int, np.integer)) and len(var.shape) == 1:
                elem = int(index)
            elif isinstance(index, tuple) and all(isinstance(i, (int, np.integer)) for i in index):
                elem = int(np.ravel_multi_index(index, var.shape))
            else:
                raise Refusal("unsupported variable index")
            if elem < 0 or elem >= var.size:
                raise Refusal("invalid variable index")
            return self.offsets[id(var)] + elem
        return None

    def additive_terms(self, root):
        """Flatten sums before expansion, avoiding quadratic work on NL sum chains."""
        todo = [(root, F(1))]
        terms = []
        while todo:
            node, scale = todo.pop()
            self.budget.visits += 1
            self.budget.charge()
            if isinstance(node, BinaryOp) and node.op in ("+", "-"):
                todo.append((node.right, scale if node.op == "+" else -scale))
                todo.append((node.left, scale))
            elif isinstance(node, UnaryOp) and node.op == "neg":
                todo.append((node.operand, -scale))
            elif isinstance(node, SumOverExpression):
                todo.extend((term, scale) for term in reversed(node.terms))
            elif isinstance(node, SumExpression) and getattr(node.operand, "shape", None) == ():
                todo.append((node.operand, scale))
            else:
                terms.append((node, scale))
        return terms

    def add(self, target, mono, value):
        self.budget.charge()
        value = _checked(target.get(mono, ZERO) + value)
        if value:
            target[mono] = value
        else:
            target.pop(mono, None)
        if len(target) > 200_000:
            raise Refusal("polynomial term budget")

    def multiply(self, left, right):
        result = {}
        for lm, lc in left.items():
            for rm, rc in right.items():
                mono = tuple(sorted(lm + rm))
                # Fold binary powers, but never a continuous square.
                mono = tuple(i for k, i in enumerate(mono) if k == 0 or i != mono[k-1] or not self.binary[i])
                if len(mono) > 2 or len(mono) == 2 and mono[0] == mono[1]:
                    raise Refusal("non-multiaffine polynomial")
                self.add(result, mono, _checked(lc*rc))
        return result

    def expand(self, root):
        cache = {}
        plans = {}
        stack = [(root, False)]
        while stack:
            node, ready = stack.pop()
            key = id(node)
            if key in cache:
                continue
            if not ready:
                self.budget.visits += 1
                self.budget.charge()
                leaf = self.leaf(node)
                if leaf is not None:
                    lo, hi = self.boxes[leaf]
                    cache[key] = {(): _number(lo)} if lo == hi else {(leaf,): F(1)}
                    continue
                if isinstance(node, (Constant, Parameter)):
                    value = np.asarray(node.value)
                    if value.size != 1:
                        raise Refusal("nonscalar constant")
                    cache[key] = {(): _number(value.reshape(()))}
                    continue
                if isinstance(node, (SumOverExpression, SumExpression, UnaryOp)) or isinstance(node, BinaryOp) and node.op in ("+", "-"):
                    terms = self.additive_terms(node)
                    if len(terms) == 1 and terms[0][0] is node:
                        raise Refusal("unsupported unary or array reduction")
                    plans[key] = ("sum", terms)
                    children = [term for term, _ in terms]
                elif isinstance(node, BinaryOp) and node.op in ("*", "/", "**"):
                    plans[key] = (node.op, [node.left, node.right])
                    children = [node.left, node.right]
                else:
                    raise Refusal("unsupported expression")
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(children))
                continue
            operation, args = plans.pop(key)
            if operation == "sum":
                poly = {}
                for child, scale in args:
                    for mono, coef in cache[id(child)].items():
                        self.add(poly, mono, _checked(scale*coef))
            else:
                left, right = (cache[id(a)] for a in args)
                if operation == "*":
                    poly = self.multiply(left, right)
                elif operation == "/":
                    if set(right) != {()} or not right[()]:
                        raise Refusal("nonconstant denominator")
                    poly = {m: _checked(c/right[()]) for m, c in left.items()}
                else:
                    if set(right) != {()} or right[()] not in (0, 1, 2):
                        raise Refusal("unsupported power")
                    poly = {(): F(1)} if right[()] == 0 else left if right[()] == 1 else self.multiply(left, left)
            cache[key] = poly
        return cache[id(root)]


def _evaluate(poly, point, products=None):
    result = ZERO
    for mono, coef in poly.items():
        if products is not None and len(mono) == 2:
            value = products[mono]
        else:
            value = F(1)
            for i in mono:
                value *= point[i]
        result += coef*value
    return result


def capture(model, *, deadline=math.inf):
    """Production structural gate, independent of model names and graph degree."""
    if model._objective is None:
        raise Refusal("missing objective")
    # Opaque feasibility declarations are not affine side rows.
    if any(getattr(model, attr, None) for attr in ("_complementarities", "_disjunctions", "_logical_constraints")):
        raise Refusal("nonalgebraic feasibility")
    reader = _Reader(model, Budget(deadline))
    objective = reader.expand(model._objective.expression)
    sign = -1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1
    objective = {m: sign*c for m, c in objective.items()}
    rows = []
    for row in model._constraints:
        if float(row.rhs) != 0 or row.sense not in ("<=", ">=", "=="):
            raise Refusal("unsupported row semantics")
        rows.append((reader.expand(row.body), row.sense))
    nonlinear = [i for i, (p, _) in enumerate(rows) if any(len(m) == 2 for m in p)]
    carrier = None
    multiplier = F(1)
    if any(len(m) == 2 for m in objective):
        if nonlinear:
            raise Refusal("quadratic side row")
        polynomial = objective
    else:
        if len(nonlinear) != 1:
            raise Refusal("no unique quadratic carrier")
        row_index = nonlinear[0]
        poly, sense = rows[row_index]
        carriers = []
        for mono, coef in objective.items():
            if len(mono) != 1 or not coef:
                continue
            i = mono[0]
            a = poly.get((i,), ZERO)
            if not a or any(i in m for m in poly if len(m) == 2):
                continue
            if any(i in m for j, (p, _) in enumerate(rows) if j != row_index for m in p):
                continue
            m = coef/a
            if sense != "==" and not (m > 0 and sense == ">=" or m < 0 and sense == "<="):
                continue
            carriers.append((i, a, m))
        if len(carriers) != 1:
            raise Refusal("unsupported carrier")
        i, a, multiplier = carriers[0]
        polynomial = dict(objective)
        for mono, coef in poly.items():
            reader.add(polynomial, mono, -multiplier*coef)
        carrier = (row_index, i, a, dict(poly))
    products = {m: c for m, c in polynomial.items() if len(m) == 2 and c}
    if not products:
        raise Refusal("no product edges")
    product_vertices = {i for m in products for i in m}
    if any(reader.boxes[i] != (0., 1.) for i in product_vertices):
        raise Refusal("product domain is not the unit box")
    point = []
    constant = polynomial.get((), ZERO)
    for i, (lo, hi) in enumerate(reader.boxes):
        linear = polynomial.get((i,), ZERO)
        if i in product_vertices:
            value = HALF
        elif linear:
            value = _number(lo if linear > 0 else hi)
            constant += linear*value
        else:
            value = _number(min(hi, max(lo, .5)))
        point.append(value)
    # The gate checks only exact satisfaction, never excludes a model point.
    for j, (row, sense) in enumerate(rows):
        if carrier is not None and j == carrier[0]:
            continue
        value = _evaluate(row, point)
        if sense == "==" and value != 0 or sense == "<=" and value > 0 or sense == ">=" and value < 0:
            raise Refusal("half-point predictor")
    fields = {i: polynomial.get((i,), ZERO) for i in product_vertices}
    atoms = []
    for (i, j), q in sorted(products.items()):
        sigma = -q/2
        atoms.append((i, j, abs(sigma), sigma < 0))
        if sigma < 0:
            constant += sigma
        fields[i] += q/2
        fields[j] += q/2
    anchor = len(reader.boxes)
    for i, sigma in sorted(fields.items()):
        if sigma:
            atoms.append((i, anchor, abs(sigma), sigma < 0))
            if sigma < 0:
                constant += sigma
    half = constant + sum((abs(v)/2 for v in fields.values()), ZERO)
    if carrier is not None:
        _, i, a, row = carrier
        # Preferred lifted products make all non-anchor atoms zero.
        lifted = {m: HALF if -q/2 >= 0 else ZERO for m, q in products.items()}
        point[i] = ZERO
        z = -_evaluate(row, point, lifted)/a
        lo, hi = reader.boxes[i]
        if math.isfinite(lo) and z < F(lo) or math.isfinite(hi) and z > F(hi):
            raise Refusal("carrier half-point bound")
    if len(atoms) > 200_000:
        raise Refusal("atom edge budget")
    adjacency = [[] for _ in range(anchor+1)]
    for u, v, _, parity in atoms:
        adjacency[u].append((v, parity)); adjacency[v].append((u, parity))
    colours = {}
    frustrated = False
    for root in range(anchor+1):
        if root in colours:
            continue
        colours[root] = False
        todo = [root]
        while todo:
            u = todo.pop()
            for v, parity in adjacency[u]:
                wanted = colours[u] ^ parity
                if v in colours:
                    frustrated |= colours[v] != wanted
                else:
                    colours[v] = wanted; todo.append(v)
    if not frustrated:
        raise Refusal("balanced graph")
    return Quadratic(polynomial, reader.boxes, reader.binary, reader.references,
                     atoms, constant, half, carrier, multiplier, model)


def certify(data, proposed):
    """Check parity, even incidence, dyadic weights, and aggregate edge loads."""
    loads = [ZERO for _ in data.atoms]
    total = ZERO
    incidence = 0
    supports = []
    for edges, weight in proposed:
        weight = _number(weight)
        if weight < 0:
            raise Refusal("negative packing weight")
        if not weight:
            continue
        incidence += len(edges)
        if incidence > 1_000_000 or not edges:
            raise Refusal("support storage budget")
        degree = {}
        parity = False
        for edge in edges:
            if isinstance(edge, bool) or not isinstance(edge, int) or not 0 <= edge < len(data.atoms):
                raise Refusal("foreign support edge")
            u, v, capacity, odd = data.atoms[edge]
            degree[u] = degree.get(u, 0) + 1
            degree[v] = degree.get(v, 0) + 1
            parity ^= odd
            loads[edge] += weight
        if not parity or any(d % 2 for d in degree.values()):
            raise Refusal("invalid frustrated support")
        total += weight
        supports.append(tuple(edges))
    congestion = max([F(1)] + [load/data.atoms[e][2] for e, load in enumerate(loads) if load])
    bound = data.constant + total/congestion
    # The minimum of a multi-affine polynomial over a box is at a corner.
    # Only the documented exact integer power-of-two lattice is rounded.
    product_vertices = {i for mono in data.polynomial if len(mono) == 2 for i in mono}
    coefficients = [c for m,c in data.polynomial.items() if m and (len(m) == 2 or m[0] in product_vertices)]
    if coefficients:
        denominator = max(c.denominator for c in coefficients)
        if denominator & (denominator-1) == 0:
            integers = [c*denominator for c in coefficients]
            if all(c.denominator == 1 and abs(c) < 2**53 for c in integers):
                lattice = math.gcd(*(int(c) for c in integers))
                if lattice:
                    k = data.polynomial.get((), ZERO)
                    for i in range(len(data.boxes)):
                        if i not in product_vertices:
                            c = data.polynomial.get((i,),ZERO)
                            if c:
                                k += min(c*F(data.boxes[i][0]), c*F(data.boxes[i][1]))
                    step = F(lattice, denominator)
                    bound = k + step*math.ceil((bound-k)/step)
    return bound, supports


def pack(data):
    """Search both routes and retain only independently certified proposals."""
    from discopt._rust import frustrated_cycle_pack
    vertices = sorted({i for u,v,_,_ in data.atoms for i in (u,v)})
    compact = {i: j for j,i in enumerate(vertices)}
    capacities = []
    for u, v, capacity, odd in data.atoms:
        rounded = float(capacity)
        if not math.isfinite(rounded) or rounded <= 0:
            raise Refusal("unrepresentable capacity")
        if F(rounded) > capacity:
            rounded = math.nextafter(rounded, -math.inf)
        if rounded <= 0:
            raise Refusal("capacity underflow")
        capacities.append((compact[u],compact[v],rounded,odd))
    short, long, data.wedges, data.scans, _ = frustrated_cycle_pack(
        len(vertices), capacities, 100_000_000, 50_000_000, 1_000_000)
    candidates = [certify(data, short), certify(data, long)]
    data.bound, data.support = max(candidates, key=lambda item: item[0])
    return data.bound
