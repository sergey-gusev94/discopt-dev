"""Certified bounds and cycle rows for quadratic objectives on the unit box.

Graph search is untrusted. Exact dyadic normalization, support checking and
native acceptance adapters own every published row and objective endpoint.
The solve entry points call a completed preparation step; they are never wrapped.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import logging
import os
import struct
import sys
import time

import numpy as np

from discopt.modeling.core import (
    BinaryOp, Constant, Constraint, IndexExpression, Model, ObjectiveSense, Parameter,
    SumExpression, SumOverExpression, UnaryOp, Variable, VarType,
)

from discopt._relax.frustrated_cycles_entry import (
    ENABLED, ORIGINAL_PERF_COUNTER, precheck, register_owner, report_refusal,
)
F = Fraction
ZERO = F(0)
HALF = F(1, 2)
logger = logging.getLogger(__name__)


class Refusal(Exception):
    """Unsupported structure, arithmetic, acceptance path, or exhausted budget."""


class _Deadline(Refusal):
    """Optional exact source repricing exhausted its remaining time."""


class _Closed(Exception):
    """A closed exit with no certificate built: publish nothing, report the marker."""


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
            raise _Deadline("normalization deadline")


def _platform():
    """Check the primitive-arithmetic premise on the actual worker platform.

    No libm error bound is assumed. Fraction owns certification; native affine
    evaluation uses binary64 primitive operations, including gradual underflow.
    """
    f=sys.float_info
    if (f.radix,f.mant_dig,f.max_exp)!=(2,53,1024) or struct.pack(">d",1.)!=bytes.fromhex("3ff0000000000000"):
        raise Refusal("unsupported binary64 arithmetic")
    tiny=f.min*.5
    if tiny==0 or tiny+tiny!=f.min or math.ulp(0.)!=float.fromhex("0x0.0000000000001p-1022"):
        raise Refusal("gradual underflow is unavailable")


def _down(value):
    """Convert exactly, then verify outwardness rather than trusting libm."""
    try:
        rounded=float(value)
    except OverflowError:
        raise Refusal("outward conversion overflow") from None
    if not math.isfinite(rounded):
        raise Refusal("nonfinite outward conversion")
    if F(rounded)>value:
        rounded=math.nextafter(rounded,-math.inf)
    if not math.isfinite(rounded) or F(rounded)>value:
        raise Refusal("outward conversion failed")
    return rounded


def _number(value):
    try:
        v = float(value)
    except (TypeError,ValueError,OverflowError):
        raise Refusal("nonscalar numeric data") from None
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
    original_polynomial: dict = field(default_factory=dict)
    objective_polynomial: dict = field(default_factory=dict)
    support: list = field(default_factory=list)
    short_support: list = field(default_factory=list)
    variables: tuple = ()
    layout: tuple = ()
    objective_expression: object = None
    carrier_expression: object = None
    carrier_sense: str | None = None
    sense: object = None
    prepare_seconds: float = 0.
    gap_tolerance: float = 1e-4
    abs_gap_tolerance: float | None = None
    finalized: bool = False
    bound: F | None = None
    seconds: float = 0.
    scans: int = 0
    wedges: int = 0
    rows: int = 0
    raw_allowance: object = None
    raw_eta: list = field(default_factory=list)
    raw_floor: float | None = None
    deadline: float = math.inf
    reserve: float = 0.
    long_pending: bool = False
    failure: str | None = None
    note: str | None = None


class _Reader:
    def __init__(self, model, budget, snapshot=None):
        self.budget = budget
        self.boxes = []
        self.binary = []
        self.references = []
        self.offsets = {}
        self.unbounded_products = set()
        for var in model._variables:
            if var.size>1_000_000-self.budget.visits:
                raise Refusal("coordinate visit budget")
            self.offsets[id(var)] = len(self.boxes)
            if snapshot is None:
                try:
                    lb = np.broadcast_to(np.asarray(var.lb,dtype=float), var.shape or ()).reshape(-1)
                    ub = np.broadcast_to(np.asarray(var.ub,dtype=float), var.shape or ()).reshape(-1)
                except (TypeError,ValueError,OverflowError):
                    raise Refusal("unsupported variable bounds before lowering") from None
            for elem in range(var.size):
                self.budget.visits+=1
                self.budget.charge()
                i=len(self.boxes)
                lo,hi = (float(lb[elem]),float(ub[elem])) if snapshot is None else snapshot.boxes[i]
                if math.isnan(lo) or math.isnan(hi) or lo > hi:
                    raise Refusal("invalid variable box")
                self.boxes.append((lo, hi))
                self.binary.append(var.var_type in (VarType.INTEGER, VarType.BINARY) and lo >= 0 and hi <= 1 if snapshot is None else snapshot.binary[i])
                index = np.unravel_index(elem, var.shape) if var.shape else None
                self.references.append(var if index is None else var[index[0] if len(index) == 1 else index])

    def leaf(self, node):
        if isinstance(node, Variable):
            if node.size != 1:
                raise Refusal("array leaf outside a scalar contraction")
            if id(node) not in self.offsets:
                raise Refusal("foreign variable before lowering")
            return self.offsets[id(node)]
        if isinstance(node, IndexExpression) and isinstance(node.base, Variable):
            var = node.base
            index = node.index
            if isinstance(index, (int, np.integer)) and len(var.shape) == 1:
                elem = int(index)
                if elem<0: elem+=var.size
            elif isinstance(index, tuple) and all(isinstance(i, (int, np.integer)) for i in index):
                if len(index)!=len(var.shape):
                    raise Refusal("nonscalar variable slice")
                index=tuple(int(i)+dim if int(i)<0 else int(i) for i,dim in zip(index,var.shape))
                if any(i<0 or i>=dim for i,dim in zip(index,var.shape)):
                    raise Refusal("variable index before lowering")
                elem = int(np.ravel_multi_index(index, var.shape))
            else:
                raise Refusal("unsupported variable index")
            if elem < 0 or elem >= var.size:
                raise Refusal("invalid variable index")
            if id(var) not in self.offsets:
                raise Refusal("foreign variable before lowering")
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
            elif isinstance(node, SumExpression):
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
                # Retain binary squares until capture has saved the original
                # polynomial for its raw-pricing acceptance adapter.
                if len(mono) > 2 or len(mono) == 2 and mono[0] == mono[1] and not self.binary[mono[0]]:
                    raise Refusal("non-multiaffine polynomial")
                if len(mono) == 2:
                    self.unbounded_products.update(i for i in mono if not all(math.isfinite(b) for b in self.boxes[i]))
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


def _evaluate(poly, point, products=None, *, deadline=math.inf):
    result = ZERO
    for index, (mono, coef) in enumerate(poly.items()):
        if index % 32 == 0 and time.perf_counter() >= deadline:
            raise _Deadline("source pricing deadline")
        if products is not None and len(mono) == 2:
            value = products[mono]
        else:
            value = F(1)
            for i in mono:
                value *= point[i]
        result = _checked(result+coef*value)
    return result


def _screen(model, *, deadline=math.inf):
    """Refuse failed canonical half points before polynomial expansion.

    Only syntactically affine scalar rows on unit or fixed variables are
    tested. Other rows are unknown, not satisfied. This extra predictor may
    refuse a model whose nonproduct linear coordinates would use endpoints
    in capture; it never supplies a premise to a row or bound certificate.
    Retain the 100,000 unique-node ceiling. A separate one-million work
    ceiling (the full reader's visit ceiling) counts traversal references,
    cache hits, completion frames and sum terms. Pending references are
    checked before allocating traversal storage.
    """
    cache = {}
    work = 0
    visits = 0

    def charge(amount=1):
        nonlocal work
        before = work
        work += amount
        if work > 1_000_000:
            raise Refusal("canonical screen work budget")
        if before == 0 or work // 1024 != before // 1024:
            if time.perf_counter() >= deadline:
                raise _Deadline("canonical screen deadline")

    def reserve(amount):
        if amount > 1_000_000 - work:
            raise Refusal("canonical screen work budget")
        if time.perf_counter() >= deadline:
            raise _Deadline("canonical screen deadline")

    for row in model._constraints:
        charge()
        if not isinstance(row, Constraint) or row.rhs != 0:
            continue
        stack = [(row.body, False)]
        while stack:
            charge()
            node, ready = stack.pop()
            key = id(node)
            if key in cache:
                continue
            if not ready:
                visits += 1
                if visits > 100_000:
                    raise Refusal("canonical screen visit budget")
                if isinstance(node, Variable) and node.size == 1:
                    lo, hi = np.asarray(node.lb), np.asarray(node.ub)
                    if lo.size == hi.size == 1:
                        lo, hi = float(lo.reshape(())), float(hi.reshape(()))
                        cache[key] = ((0, _number(lo)) if lo == hi else
                                      (1, HALF) if (lo, hi) == (0., 1.) else None)
                    else:
                        cache[key] = None
                    continue
                if isinstance(node, (Constant, Parameter)):
                    v = np.asarray(node.value)
                    cache[key] = (0, _number(v.reshape(()))) if v.size == 1 else None
                    continue
                if isinstance(node, BinaryOp) and node.op in ("+", "-", "*", "/"):
                    children = [node.left, node.right]
                elif isinstance(node, UnaryOp) and node.op == "neg":
                    children = [node.operand]
                elif isinstance(node, SumOverExpression):
                    children = node.terms
                elif isinstance(node, SumExpression):
                    # Array reductions are left to the full reader.
                    cache[key] = None
                    continue
                else:
                    cache[key] = None
                    continue
                # Each pending reference will be charged when popped. A sum
                # also needs one unit per term during exact accumulation.
                reserve(len(stack) + 1 + len(children) * (2 if isinstance(node, SumOverExpression) else 1))
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(children))
                continue
            if isinstance(node, BinaryOp):
                a, b = cache[id(node.left)], cache[id(node.right)]
                value = None
                if a is not None and b is not None:
                    da, va = a; db, vb = b
                    if node.op in ("+", "-"):
                        value = max(da, db), _checked(va + vb if node.op == "+" else va - vb)
                    elif node.op == "*" and da + db <= 1:
                        value = da + db, _checked(va * vb)
                    elif node.op == "/" and db == 0 and vb:
                        value = da, _checked(va / vb)
            elif isinstance(node, UnaryOp):
                a = cache[id(node.operand)]
                value = (a[0], -a[1]) if a is not None else None
            else:
                reserve(len(node.terms))
                degree, total = 0, ZERO
                value = (degree, total)
                for child in node.terms:
                    charge()
                    term = cache[id(child)]
                    if term is None:
                        value = None
                        break
                    degree = max(degree, term[0])
                    total = _checked(total + term[1])
                    value = degree, total
            cache[key] = value
        value = cache[id(row.body)]
        if value is not None:
            v = value[1]
            if row.sense == "==" and v != 0 or row.sense == "<=" and v > 0 or row.sense == ">=" and v < 0:
                raise Refusal("canonical half-point screen")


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
    quadratic = any(len(m) == 2 for m in objective)
    rows = []
    nonlinear = []
    for row in model._constraints:
        if not isinstance(row,Constraint):
            raise Refusal("nonalgebraic constraint before lowering")
        if _number(row.rhs) != 0 or row.sense not in ("<=", ">=", "=="):
            raise Refusal("unsupported row semantics")
        poly = reader.expand(row.body)
        if any(len(m) == 2 for m in poly):
            nonlinear.append(len(rows))
            # The rows left cannot undo this refusal; stop expanding them.
            if quadratic:
                raise Refusal("quadratic side row")
            if len(nonlinear) > 1:
                raise Refusal("no unique quadratic carrier")
        rows.append((poly, row.sense))
    carrier = None
    multiplier = F(1)
    if quadratic:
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
        if i in reader.unbounded_products:
            raise Refusal("carrier in a cancelled nonlinear intermediate")
        polynomial = dict(objective)
        for mono, coef in poly.items():
            reader.add(polynomial, mono, -multiplier*coef)
        carrier = (row_index, i, a, dict(poly))
    original_polynomial = dict(polynomial)
    for mono, coefficient in original_polynomial.items():
        if len(mono) == 2 and mono[0] == mono[1]:
            polynomial.pop(mono)
            reader.add(polynomial, (mono[0],), coefficient)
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
        lifted.update({m: point[m[0]] for m in row if len(m) == 2 and m[0] == m[1]})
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
    data = Quadratic(polynomial, reader.boxes, reader.binary, reader.references,
                     atoms, constant, half, carrier, multiplier, model,
                     original_polynomial=original_polynomial,
                     objective_polynomial=objective)
    data.sense=model._objective.sense
    data.variables=tuple(model._variables)
    data.layout=tuple((id(v),v.shape,v.size) for v in data.variables)
    data.objective_expression=model._objective.expression
    if carrier:
        data.carrier_expression=model._constraints[carrier[0]].body
        data.carrier_sense=model._constraints[carrier[0]].sense
    return data


def certify(data, proposed):
    """Check parity, even incidence, dyadic weights, and aggregate edge loads."""
    bound, supports, _ = _check(data, proposed)
    return bound, supports


def _check(data, proposed, deadline=math.inf):
    """certify, also returning whether every proposal was checked.

    The deadline is polled every 4096 edges, also inside a support. At the
    deadline the check stops; the support being read is dropped and the best
    completely checked prefix is kept.
    """
    loads = [ZERO for _ in data.atoms]
    total = ZERO
    incidence = 0
    supports = []
    congestion = F(1)
    best = data.constant
    best_length = 0
    complete = True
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
        for position, edge in enumerate(edges):
            if (incidence - len(edges) + position) % 4096 == 0 and time.perf_counter() >= deadline:
                complete = False
                break
            if isinstance(edge, bool) or not isinstance(edge, int) or not 0 <= edge < len(data.atoms):
                raise Refusal("foreign support edge")
            u, v, capacity, odd = data.atoms[edge]
            degree[u] = degree.get(u, 0) + 1
            degree[v] = degree.get(v, 0) + 1
            parity ^= odd
            loads[edge] += weight
            congestion = max(congestion, loads[edge]/capacity)
        if not complete:
            break
        if not parity or any(d % 2 for d in degree.values()):
            raise Refusal("invalid frustrated support")
        total += weight
        supports.append(tuple(edges))
        value = data.constant + total/congestion
        if value > best:
            best = value
            best_length = len(supports)
    bound = best
    supports = supports[:best_length]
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
    return bound, supports, complete


def _capacities(data):
    vertices = sorted({i for u,v,_,_ in data.atoms for i in (u,v)})
    compact = {i: j for j,i in enumerate(vertices)}
    capacities = []
    for u, v, capacity, odd in data.atoms:
        rounded = _down(capacity)
        if rounded <= 0:
            raise Refusal("capacity underflow")
        capacities.append((compact[u],compact[v],rounded,odd))
    return len(vertices), capacities


# Seconds, at most, kept from the ordinary solve for preparation and the exit
# stage together (also at most limit/12); see prepare.
EXIT_RESERVE = 5.
LONG_ARCS = 100_000_000


def pack(data):
    """Short packing; the long search waits for an open exit.

    Short supports feed the relaxation rows. The long search costs most of
    the certificate and only raises the reported bound, so pack_long runs it
    when the solve ends without closing.
    """
    from discopt._rust import frustrated_cycle_pack
    short, _, data.wedges, _, _ = frustrated_cycle_pack(
        *_capacities(data), 0, 50_000_000, 1_000_000)
    data.bound, data.short_support = certify(data, short)
    data.support = data.short_support
    data.long_pending = True
    return data.bound


def _short_certificate(data, deadline):
    """Complete the short certificate on first need: packing, allowance, floor.

    Stages already completed are kept. A refusal other than the deadline is
    final for this certificate. Unexpected errors refuse; they never reach the
    solve, as before, when these stages ran in preparation.
    """
    if data.raw_floor is not None:
        return
    if data.failure is not None:
        raise Refusal(data.failure)
    try:
        if time.perf_counter() >= deadline:
            raise _Deadline("certificate deadline")
        if data.bound is None:
            pack(data)
        if data.raw_allowance is None:
            data.raw_allowance, data.raw_eta = native_allowance(data, deadline=deadline)
        data.raw_floor = acceptance_endpoint(data, data.bound, data.raw_allowance)
    except _Deadline:
        raise
    except Refusal as error:
        data.failure = str(error)
        raise
    except Exception as error:
        data.failure = f"{type(error).__name__}: {error}"
        raise Refusal(data.failure) from error


def pack_long(data, deadline):
    """Run the long search and its check until the deadline.

    Return a better checked packing, or None. A search or check stopped by
    the deadline still yields a valid, weaker packing; data.note says so.
    """
    from discopt._rust import frustrated_cycle_pack
    data.long_pending = False
    graph = _capacities(data)
    started = time.perf_counter()
    left = deadline - started
    if not left > 0:
        data.note = "long search skipped: no time left"
        return None
    # The last tenth is for the independent check and the endpoint.
    budget = .9*left
    _, long, _, data.scans, finished = frustrated_cycle_pack(*graph, LONG_ARCS, 0, 1_000_000, budget)
    # This only labels the report line; the search's wall budget is above.
    if not finished and data.scans < LONG_ARCS and time.perf_counter() >= started+budget:
        data.note = f"long search cut at {data.scans} arcs"
    bound, support, complete = _check(data, long, deadline)
    if not complete:
        data.note = f"long check cut with {len(support)} of {len(long)} supports kept"
    return (bound, support) if bound > data.bound else None


@dataclass
class Acceptance:
    """Certified allowances for one actual incumbent acceptance/pricing path.

    Carrier residual <= carrier_absolute + carrier_relative*|a*z|.
    Objective evaluation error <= objective_absolute + objective_relative*|b*z|.
    The path adapter, not graph search, must establish these inequalities.
    """
    coordinate: list
    product: dict = field(default_factory=dict)
    carrier_absolute: F = ZERO
    carrier_relative: F = ZERO
    objective_absolute: F = ZERO
    objective_relative: F = ZERO
    original_pricing: bool = False


def acceptance_endpoint(data, bound, allowance):
    """Invert the carrier and objective acceptance rules, in exact arithmetic."""
    if len(allowance.coordinate) != len(data.boxes):
        raise Refusal("incomplete coordinate allowance")
    eta = [F(v) for v in allowance.coordinate]
    values = [allowance.carrier_absolute,allowance.carrier_relative,
              allowance.objective_absolute,allowance.objective_relative]
    if any(v < 0 for v in eta + values):
        raise Refusal("negative native allowance")
    poly = data.original_polynomial if allowance.original_pricing else data.polynomial
    movement = ZERO
    for mono, coef in poly.items():
        if len(mono) == 1:
            movement += abs(coef)*eta[mono[0]]
        elif len(mono) == 2:
            i,j = mono
            # Original product variables have unit boxes. Fixed variables were
            # substituted exactly before normalization.
            movement += abs(coef)*(eta[i]+eta[j]+eta[i]*eta[j])
    for mono, deviation in allowance.product.items():
        if mono not in data.polynomial or len(mono) != 2 or deviation < 0:
            raise Refusal("foreign product allowance")
        movement += abs(data.polynomial[mono])*deviation
    residual = allowance.carrier_relative
    eval_absolute = allowance.objective_absolute
    eval_relative = allowance.objective_relative
    if eval_relative >= 1:
        raise Refusal("objective evaluation inversion")
    other = ZERO
    if data.carrier is not None:
        carrier_index = data.carrier[1]
        for mono, coef in data.objective_polynomial.items():
            if not mono:
                other += abs(coef)
            elif mono != (carrier_index,):
                if len(mono) != 1:
                    raise Refusal("nonaffine carrier objective")
                i = mono[0]
                lo,hi = data.boxes[i]
                if not math.isfinite(lo) or not math.isfinite(hi):
                    raise Refusal("unbounded linear objective remainder")
                other += abs(coef)*(max(abs(F(lo)),abs(F(hi)))+eta[i])
    beta = (residual+eval_relative)/(1-eval_relative)
    if beta >= 1:
        raise Refusal("carrier acceptance inversion")
    alpha = movement + abs(data.multiplier)*allowance.carrier_absolute + eval_absolute
    alpha += beta*(other+eval_absolute)
    endpoint = bound-alpha
    endpoint /= 1+beta if endpoint >= 0 else 1-beta
    rounded = _down(endpoint)
    if abs(rounded) >= 1e19:
        raise Refusal("native objective infinity")
    return rounded


@dataclass
class _Session:
    # The stack belongs to the model, so worker-thread and heuristic entries
    # see the same ownership. A borrowed entry never finalizes its owner.
    calls: list = field(default_factory=list)
    prework: float = 0.


def prework_seconds(model,seconds):
    session=getattr(model,"_frustrated_cycles_session",None)
    if session is None:
        return seconds
    extra=session.prework
    session.prework=0.
    return seconds+extra


def prepare(model,time_limit,outer=False,gap_tolerance=1e-4,abs_gap_tolerance=None,*,_started=None,_prechecked=False):
    """Run the gate and capture once per solve, before ordinary solve frames start.

    The certificate itself is built on first need: by the relaxation rows, or
    at an exit that did not close. A closed solve pays only for this gate.
    """
    session=getattr(model,"_frustrated_cycles_session",None)
    existing=getattr(model,"_frustrated_cycles",None)
    if session is not None or existing is not None and not existing.finalized:
        if session is None:
            session=model._frustrated_cycles_session=_Session()
        session.calls.append((outer,False))
        return time_limit
    if time.perf_counter is not ORIGINAL_PERF_COUNTER:
        return time_limit
    try:
        limit=float(time_limit)
    except (TypeError,ValueError,OverflowError):
        return time_limit
    if math.isnan(limit) or limit<=0:
        return time_limit
    session=model._frustrated_cycles_session=_Session([(outer,True)])
    started=time.perf_counter() if _started is None else _started
    if hasattr(model,"_frustrated_cycles"):
        del model._frustrated_cycles
    reason=None
    try:
        if not _prechecked:
            reason=precheck(model,started+limit)
            if reason is not None:
                raise Refusal(reason)
        _platform()
        if model._objective is None or len(model._constraints)>1_000_000 or any(not isinstance(row,Constraint) for row in model._constraints):
            raise Refusal("unsupported constraint layout")
        _screen(model, deadline=started+limit)
        data=capture(model,deadline=started+limit)
        data.deadline=started+limit
        if time.perf_counter()>=data.deadline:
            raise Refusal("preparation deadline")
        data.long_pending=True
        data.seconds=time.perf_counter()-started
        data.outer=outer
        data.gap_tolerance=gap_tolerance
        data.abs_gap_tolerance=abs_gap_tolerance
        model._frustrated_cycles=data
        register_owner(model,data)
    except Exception as error:
        # Preparation is optional; malformed/unsupported backend data refuses.
        # finish's contradiction assertion remains deliberately fail-loud.
        logger.debug("Frustrated-cycle preparation refused: %s: %s", type(error).__name__, error)
        reason=str(error) if isinstance(error,Refusal) else f"{type(error).__name__}: {error}"
    current=getattr(model,"_frustrated_cycles",None)
    if current is None:
        report_refusal(started,reason)
        return time_limit
    spent=time.perf_counter()-started
    session.prework=spent if outer else 0.
    current.prepare_seconds=spent
    # Preparation and the exit stage together keep min(EXIT_RESERVE, limit/12)
    # from the ordinary solve; the exit stage gets what preparation left.
    current.reserve=max(0.,min(EXIT_RESERVE,limit/12)-spent)
    return max(math.ulp(0.),limit-spent-current.reserve)


def _gamma(operations):
    nu = F(operations, 2**53)
    if nu >= 1:
        raise Refusal("floating evaluation budget")
    return nu/(1-nu)


def _magnitudes(reader, expression, eta, carrier=None):
    """Stored-AST absolute term envelope A+B*|z|, before cancellation.

    A polynomial norm after collecting terms would miss intermediate rounding.
    Scalar divisions have a nonzero constant denominator. Dependence on the
    free carrier must remain affine even in intermediate nodes.
    """
    cache = {}
    underflow = {}
    delta=F(math.ulp(0.))
    stack = [(expression, False)]
    operations = 0
    while stack:
        node, ready = stack.pop()
        key = id(node)
        if key in cache:
            continue
        operations += 1
        reader.budget.charge()
        leaf = reader.leaf(node)
        if leaf is not None:
            underflow[key]=(ZERO,ZERO)
            if leaf == carrier:
                cache[key] = (ZERO, F(1))
            else:
                lo, hi = reader.boxes[leaf]
                if lo == hi:
                    raise Refusal("fixed expression needs a substitution acceptance witness")
                if not math.isfinite(lo) or not math.isfinite(hi):
                    raise Refusal("unbounded evaluation intermediate")
                cache[key] = (max(abs(F(lo)), abs(F(hi)))+eta[leaf], ZERO)
            continue
        if isinstance(node, (Constant, Parameter)):
            underflow[key]=(ZERO,ZERO)
            cache[key] = (abs(_number(np.asarray(node.value).reshape(()))), ZERO)
            continue
        if isinstance(node, UnaryOp) and node.op == "neg":
            children = [node.operand]
            op = "sum"
        elif isinstance(node, SumOverExpression):
            children = list(node.terms)
            op = "sum"
        elif isinstance(node, SumExpression):
            children = [node.operand]
            op = "sum"
        elif isinstance(node, BinaryOp) and node.op in ("+", "-", "*", "/", "**"):
            children = [node.left, node.right]
            op = "sum" if node.op in ("+", "-") else node.op
        else:
            raise Refusal("unsupported evaluation intermediate")
        if not ready:
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(children))
            continue
        values = [cache[id(child)] for child in children]
        augmented=[tuple(a+b for a,b in zip(cache[id(child)],underflow[id(child)])) for child in children]
        operations += len(children)
        if op == "sum":
            value = (sum((v[0] for v in values), ZERO), sum((v[1] for v in values), ZERO))
            aug=(sum((v[0] for v in augmented),ZERO)+delta*max(1,len(children)),sum((v[1] for v in augmented),ZERO))
        elif op == "*":
            (a,b),(c,d) = values
            if b*d:
                raise Refusal("nonlinear carrier intermediate")
            value = (a*c,a*d+b*c)
            (aa,bb),(cc,dd)=augmented
            aug=(aa*cc+delta,aa*dd+bb*cc)
        elif op == "/":
            if not isinstance(children[1],(Constant,Parameter)):
                raise Refusal("computed denominator lacks an evaluation witness")
            denominator = reader.expand(children[1])
            if set(denominator) != {()} or not denominator[()]:
                raise Refusal("nonconstant evaluation denominator")
            value = tuple(v/abs(denominator[()]) for v in values[0])
            aug=tuple(v/abs(denominator[()]) for v in augmented[0])
            aug=(aug[0]+delta,aug[1])
        else:
            # Python/Rust power evaluation may use platform libm. The native
            # affine route has no power nodes; source publication refuses them
            # until an explicit primitive-evaluation witness is available.
            raise Refusal("power evaluation lacks a primitive arithmetic witness")
        cache[key] = tuple(_checked(v) for v in value)
        underflow[key]=tuple(_checked(a-b) for a,b in zip(aug,value))
    a,b=cache[id(expression)]
    da,db=underflow[id(expression)]
    error=_gamma(2*operations+8)
    return a,b,operations,(1+error)*da,(1+error)*db



def native_allowance(data, *, deadline=math.inf):
    """Cover the original-pricing acceptance tolerances of the declared model.

    The allowance prices the stored source snapshot, not the current model.
    The distance cap is bounded by T*sum(abs(gradient)); the cancellation,
    representability and evaluation allowances are added separately. Using the
    Rust route's larger 1e-6 relative allowance also covers HiGHS's 1e-9.
    Integer snapping only tightens these bounds. No backend value is a premise.
    """
    from discopt.validation import feasibility as f
    from types import SimpleNamespace
    _platform()
    if tuple((id(v),v.shape,v.size) for v in data.variables)!=data.layout:
        raise Refusal("changed declared variable layout")
    reader=_Reader(SimpleNamespace(_variables=data.variables),Budget(deadline),data)
    relative = max(_number(f.BOUND_REL_TOL), F(1,10**6))
    absolute = max(_number(f.ABS_TOL), F(1,10**6))
    eta = []
    for lo,hi in reader.boxes:
        reader.budget.charge()
        finite = [abs(F(v)) for v in (lo,hi) if math.isfinite(v)]
        magnitude = max(finite, default=ZERO)
        eta.append((absolute+relative*magnitude)/(1-relative)+_number(f.INT_TOL))
    carrier = data.carrier[1] if data.carrier else None
    original_eta = eta[:len(data.boxes)]
    allowance = Acceptance(original_eta, original_pricing=True)
    # Price the stored objective AST, including large cancelling constants.
    a,b,n,da,db = _magnitudes(reader,data.objective_expression,eta,carrier)
    allowance.objective_absolute = _gamma(2*n+4)*a+da
    if carrier is not None:
        objective_coefficient = abs(data.objective_polynomial[(carrier,)])
        allowance.objective_relative = (_gamma(2*n+4)*b+db)/objective_coefficient
        expression=data.carrier_expression
        a,b,n,da,db = _magnitudes(reader,expression,eta,carrier)
        poly = reader.expand(expression)
        # Every supported row is degree <=2, and z occurs only linearly.
        gradient = ZERO
        for mono,coefficient in poly.items():
            if len(mono)==1:
                gradient += abs(coefficient)
            elif len(mono)==2:
                i,j=mono
                if carrier in mono:
                    raise Refusal("nonlinear native carrier")
                gradient += abs(coefficient)*(2+eta[i]+eta[j])
        noise = F(1,10**6)+_gamma(2*n+8)
        allowance.carrier_absolute = 3*absolute/(1-relative)+_number(f.FEASIBLE_DISTANCE_TOL)*gradient+noise*a+da
        allowance.carrier_relative = (noise*b+db)/abs(poly[(carrier,)])
    else:
        allowance.objective_absolute = _gamma(2*n+4)*a+da
    return allowance, eta


def _row(data, mask, product, row_deviation, eta):
    """Rebuild an odd Eulerian support; never trust proposed row coefficients."""
    degree={}; parity=False; coefficients={}; rhs=F(1); allowance=ZERO
    for edge,odd in mask:
        if not isinstance(edge,int) or not 0<=edge<len(data.atoms):
            raise Refusal("foreign cut edge")
        u,v,_,_=data.atoms[edge]
        degree[u]=degree.get(u,0)+1; degree[v]=degree.get(v,0)+1
        parity ^= bool(odd)
        factor=-1 if odd else 1
        if odd: rhs-=1
        if v==len(data.boxes) or u==len(data.boxes):
            i=u if v==len(data.boxes) else v
            coefficients[i]=coefficients.get(i,0)+factor
            allowance+=eta[i]
        else:
            mono=tuple(sorted((u,v)))
            if mono not in product:
                raise Refusal("missing cycle product")
            coefficients[u]=coefficients.get(u,0)+factor
            coefficients[v]=coefficients.get(v,0)+factor
            k=product[mono]
            coefficients[k]=coefficients.get(k,0)-2*factor
            allowance+=row_deviation[mono]
    if not parity or any(d%2 for d in degree.values()):
        raise Refusal("invalid cut parity or incidence")
    coefficients={i:c for i,c in coefficients.items() if c}
    if not coefficients:
        raise Refusal("empty cycle row")
    # An exact power-of-two scale and downward-rounded side retain the proof.
    scale=F(2)**max(0,max(abs(c) for c in coefficients.values()).bit_length()-1)
    side=(rhs-allowance)/scale
    return {i:float(F(c)/scale) for i,c in coefficients.items()},_down(side)


def _source_point(data,result,allowance):
    if result.x is None or result.objective is None:
        return None
    point=[]
    for variable in data.variables:
        if time.perf_counter()>=data.deadline:
            raise _Deadline("source pricing deadline")
        if variable.name not in result.x:
            raise Refusal("result does not carry the declared source point")
        values=np.asarray(result.x[variable.name],dtype=float).reshape(-1)
        if values.size!=variable.size or not np.isfinite(values).all():
            raise Refusal("invalid declared source point")
        for index,v in enumerate(values):
            if index % 32 == 0 and time.perf_counter()>=data.deadline:
                raise _Deadline("source pricing deadline")
            point.append(_number(v))
    for i,(lo,hi) in enumerate(data.boxes):
        if i % 32 == 0 and time.perf_counter()>=data.deadline:
            raise _Deadline("source pricing deadline")
        rho=allowance.coordinate[i]
        if math.isfinite(lo) and point[i]<F(lo)-rho or math.isfinite(hi) and point[i]>F(hi)+rho:
            raise Refusal("returned point exceeds source coordinate allowance")
        if data.binary[i] and abs(point[i]-round(point[i]))>rho:
            raise Refusal("returned point exceeds source integrality allowance")
    if data.carrier:
        activity=_evaluate(data.carrier[3],point,deadline=data.deadline)
        error=allowance.carrier_absolute+allowance.carrier_relative*abs(data.carrier[2]*point[data.carrier[1]])
        if data.multiplier>0 and activity<-error or data.multiplier<0 and activity>error:
            raise Refusal("returned point exceeds source carrier allowance")
    try:
        value=float(_evaluate(data.objective_polynomial,point,deadline=data.deadline))
    except OverflowError:
        raise Refusal("nonfinite source price") from None
    if not math.isfinite(value):
        raise Refusal("nonfinite source price")
    return value


def _exit_certificate(data,deadline):
    """Short certificate, then the long search, check and floor, until the deadline."""
    _short_certificate(data,deadline)
    if not data.long_pending:
        return
    try:
        better=pack_long(data,deadline)
        if better is not None:
            floor=acceptance_endpoint(data,better[0],data.raw_allowance)
            data.bound,data.support=better
            data.raw_floor=floor
    except Exception as error:
        # The short certificate and its floor remain valid.
        logger.debug("Frustrated-cycle long search refused: %s: %s", type(error).__name__, error)
        data.note=f"long search refused: {error}"


def finish(model,result,raw=False):
    session=getattr(model,"_frustrated_cycles_session",None)
    if session is not None:
        if not session.calls or session.calls[-1][0]!=raw:
            return result
        _,owner=session.calls.pop()
        if not session.calls:
            del model._frustrated_cycles_session
        if not owner:
            return result
    data=getattr(model,"_frustrated_cycles",None)
    if data is None or data.finalized:
        return result
    started=time.perf_counter()
    # The exit stage owns the reserve the ordinary solve left it, also after
    # a late ordinary exit, so the solve ends at most that overrun past limit.
    data.deadline=max(data.deadline,started+data.reserve)
    reason=None
    try:
        closed=result.status in ('optimal','infeasible')
        if closed and data.raw_floor is None:
            # Nothing was built and a closed solve needs no certificate.
            raise _Closed()
        if result.status=='infeasible':
            raise Refusal("the result already carries an infeasibility certificate")
        if not closed:
            _exit_certificate(data,data.deadline)
        allowance=data.raw_allowance
        floor=data.raw_floor
        if allowance is None or floor is None:
            raise Refusal("missing prepared source allowance")
        if F(floor)-data.half<F(1,200)*max(F(1),abs(data.half)):
            raise Refusal("acceptance allowance erases the publication margin")
        source_price=None
        if time.perf_counter()<data.deadline:
            try:
                source_price=_source_point(data,result,allowance)
            except _Deadline:
                pass
        # The cached floor already pays native original-pricing error. After
        # the deadline preserve the solver's checked incumbent and status.
        if source_price is None and result.objective is not None and floor>(-1 if data.sense==ObjectiveSense.MAXIMIZE else 1)*result.objective:
            raise Refusal("prepared bound crosses reported incumbent")
        sign=-1 if data.sense==ObjectiveSense.MAXIMIZE else 1
        if source_price is not None:
            if source_price<floor:
                raise AssertionError("frustrated-cycle certificate exceeds its source-priced incumbent")
            new_objective=sign*source_price
            if new_objective!=result.objective:
                from discopt.solver import _withhold_stale_certificate
                result.objective=new_objective
                status,gap,certified,bound=_withhold_stale_certificate(
                    result.status,result.objective,result.bound,result.gap,bool(result.gap_certified),sign<0,
                    data.gap_tolerance,1e-6 if data.abs_gap_tolerance is None else data.abs_gap_tolerance,
                    "frustrated-cycle source pricing")
                result.status,result.gap,result.gap_certified=status,gap,certified
                result._set_bound(bound,valid=bound is not None,source=result.bound_source if bound is not None else None)
        current=sign*result.bound if result.bound is not None and result.bound_valid else -math.inf
        acted=data.rows>0
        if floor>current:
            result._set_bound(sign*floor,valid=True,source="root_relaxation")
            from discopt.solvers._publication import record_feature_bound
            record_feature_bound("frustrated-cycles",sign*floor,model)
            acted=True
            if result.objective is not None:
                from discopt.solvers._gap import reported_gap
                result.gap=reported_gap(result.objective,result.bound)
        counters=f"frustratedcycles counters: atoms={len(data.atoms)} bound={floor:.17g} rows={data.rows} arcs={data.scans} wedges={data.wedges}"
        reason=data.note
    except _Closed:
        acted=data.rows>0
        counters=None
    except Refusal as error:
        acted=data.rows>0
        counters=None
        reason=str(error)
    data.seconds+=time.perf_counter()-started
    result.wall_time+=data.prepare_seconds+time.perf_counter()-started
    data.finalized=True
    report_refusal(started,reason,1,int(acted),data.seconds)
    if counters is not None and os.environ.get("DISCOPT_FEATURE_MARKERS")=="1":
        print(counters)
    return result


def uniform_rows(ctx,model):
    """Fallback: short rows on verified relaxation-only product columns.

    No long support rows, long separation loop or tree seed is installed on
    this route. The independent original-pricing bound remains reportable.
    """
    data=getattr(model,"_frustrated_cycles",None)
    if data is None or ctx.n_orig != len(data.boxes): return
    if tuple((id(v),v.shape,v.size) for v in model._variables)!=data.layout: return
    product={tuple(sorted(m)):int(k) for m,k in ctx.bilinear_map.items() if int(k)>=ctx.n_orig}
    # Every odd cycle uses a product edge, so without product columns no row exists.
    if not product or time.perf_counter()>=data.deadline:
        return
    started=time.perf_counter()
    try:
        # First need of the certificate on this route; it is kept for the exit.
        _short_certificate(data,data.deadline)
        supports=[edges for edges in data.short_support[:1000] if len(edges)<=4 and all(
            data.atoms[e][0]==len(data.boxes) or data.atoms[e][1]==len(data.boxes) or
            tuple(sorted(data.atoms[e][:2])) in product for e in edges)]
        if not supports or not data.raw_eta:
            return
        eta=data.raw_eta
        # Auxiliaries here are relaxation-only: they can be completed with the
        # true product at an accepted original point. Pay only clipping motion.
        deviations={m:eta[m[0]]+eta[m[1]]+2*(eta[m[0]]+eta[m[1]]+eta[m[0]]*eta[m[1]]) for m in product}
        for edges in supports:
            if time.perf_counter()>=data.deadline: break
            try:
                coefficients,side=_row(data,[(e,data.atoms[e][3]) for e in edges],product,deviations,eta)
            except Refusal:
                continue
            before=len(ctx.rows)
            ctx.add_row({i:-v for i,v in coefficients.items()},-side)
            if len(ctx.rows)>before:
                ctx.nonenvelope_rows.append(before)
                data.rows+=1
    except Exception as error:
        logger.debug("Frustrated-cycle fallback rows refused: %s: %s", type(error).__name__, error)
    finally:
        data.seconds+=time.perf_counter()-started
