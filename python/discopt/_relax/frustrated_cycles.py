"""Certified bounds and cycle rows for quadratic objectives on the unit box.

Graph search is untrusted. Exact dyadic normalization, support checking and
native acceptance adapters own every published row and objective endpoint.
The solve entry points call a completed preparation step; they are never wrapped.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import contextvars
import math
import time
import weakref

import numpy as np

from discopt.modeling.core import (
    BinaryOp, Constant, IndexExpression, Model, ObjectiveSense, Parameter,
    SumExpression, SumOverExpression, UnaryOp, Variable, VarType,
)

from discopt._relax.frustrated_cycles_entry import ENABLED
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
    original_polynomial: dict = field(default_factory=dict)
    objective_polynomial: dict = field(default_factory=dict)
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
        self.unbounded_products = set()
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
    return Quadratic(polynomial, reader.boxes, reader.binary, reader.references,
                     atoms, constant, half, carrier, multiplier, model,
                     original_polynomial=original_polynomial,
                     objective_polynomial=objective)


def certify(data, proposed):
    """Check parity, even incidence, dyadic weights, and aggregate edge loads."""
    loads = [ZERO for _ in data.atoms]
    total = ZERO
    incidence = 0
    supports = []
    congestion = F(1)
    best = data.constant
    best_length = 0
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
            congestion = max(congestion, loads[edge]/capacity)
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
    rounded = float(endpoint)
    if not math.isfinite(rounded) or abs(rounded) >= 1e19:
        raise Refusal("native objective infinity")
    if F(rounded) > endpoint:
        rounded = math.nextafter(rounded,-math.inf)
    return rounded


# A weak pending owner avoids retaining a solved Model. An outer Model.solve
# refusal is consumed at solve_model's boundary, without adding attributes to
# models outside the gate. The frame check distinguishes a later direct call.
_PENDING_OWNER = contextvars.ContextVar("frustrated_cycles_pending_owner", default=None)


def prepare(model, time_limit, outer=False):
    """Complete bounded preparation, then return the ordinary solve's budget.

    Both solve entry points retain their original local-variable table. No
    preparation frame remains active during classification, B&B or NLP callbacks.
    """
    import sys
    pending = _PENDING_OWNER.get()
    if not outer and pending is not None and pending() is model:
        _PENDING_OWNER.set(None)
        frame = sys._getframe(1)
        try:
            while frame is not None:
                if frame.f_code is Model.solve.__code__ and frame.f_locals.get("self") is model:
                    return time_limit
                frame = frame.f_back
        finally:
            del frame
    started = time.perf_counter()
    if outer:
        _PENDING_OWNER.set(weakref.ref(model))
    # A repeated solve must never inherit a certificate from an earlier model.
    if hasattr(model, "_frustrated_cycles"):
        del model._frustrated_cycles
    try:
        data = capture(model, deadline=started + min(1.0, max(0.0, float(time_limit))*.02))
        pack(data)
        data.seconds = time.perf_counter()-started
        data.outer = outer
        model._frustrated_cycles = data
    except Refusal:
        pass
    return max(0.0, float(time_limit)-(time.perf_counter()-started))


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
            cache[key] = (abs(_number(np.asarray(node.value).reshape(()))), ZERO)
            continue
        if isinstance(node, UnaryOp) and node.op == "neg":
            children = [node.operand]
            op = "sum"
        elif isinstance(node, SumOverExpression):
            children = list(node.terms)
            op = "sum"
        elif isinstance(node, SumExpression) and getattr(node.operand, "shape", None) == ():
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
        operations += len(children)
        if op == "sum":
            value = (sum((v[0] for v in values), ZERO), sum((v[1] for v in values), ZERO))
        elif op == "*":
            (a,b),(c,d) = values
            if b*d:
                raise Refusal("nonlinear carrier intermediate")
            value = (a*c,a*d+b*c)
        elif op == "/":
            denominator = reader.expand(children[1])
            if set(denominator) != {()} or not denominator[()]:
                raise Refusal("nonconstant evaluation denominator")
            value = tuple(v/abs(denominator[()]) for v in values[0])
        else:
            exponent = reader.expand(children[1])
            if set(exponent) != {()} or exponent[()] not in (0,1,2):
                raise Refusal("unsupported evaluation exponent")
            a,b = values[0]
            if exponent[()] == 2 and b:
                raise Refusal("squared carrier intermediate")
            value = (F(1),ZERO) if exponent[()] == 0 else values[0] if exponent[()] == 1 else (a*a,ZERO)
        cache[key] = tuple(_checked(v) for v in value)
    return (*cache[id(expression)], operations)


def native_allowance(data, model, *, product=None, raw=False):
    """Cover original, matrix, Rust MILP and HiGHS row/pricing tolerances.

    The distance cap is bounded by T*sum(abs(gradient)); the cancellation,
    representability and evaluation allowances are added separately. Using the
    Rust route's larger 1e-6 relative allowance also covers HiGHS's 1e-9.
    Integer snapping only tightens these bounds. No backend value is a premise.
    """
    from discopt.validation import feasibility as f
    reader = _Reader(model, Budget())
    relative = max(_number(f.BOUND_REL_TOL), F(1,10**6))
    absolute = max(_number(f.ABS_TOL), F(1,10**6))
    eta = []
    for lo,hi in reader.boxes:
        finite = [abs(F(v)) for v in (lo,hi) if math.isfinite(v)]
        magnitude = max(finite, default=ZERO)
        eta.append((absolute+relative*magnitude)/(1-relative)+_number(f.INT_TOL))
    carrier = data.carrier[1] if data.carrier else None
    original_eta = eta[:len(data.boxes)]
    allowance = Acceptance(original_eta, product=product or {}, original_pricing=raw)
    # Price the stored objective AST, including large cancelling constants.
    a,b,n = _magnitudes(reader,model._objective.expression,eta,carrier)
    allowance.objective_absolute = _gamma(2*n+4)*a
    if carrier is not None:
        objective_coefficient = abs(data.objective_polynomial[(carrier,)])
        allowance.objective_relative = _gamma(2*n+4)*b/objective_coefficient
        row = model._constraints[data.carrier[0]]
        a,b,n = _magnitudes(reader,row.body,eta,carrier)
        poly = reader.expand(row.body)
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
        allowance.carrier_absolute = absolute+_number(f.FEASIBLE_DISTANCE_TOL)*gradient+noise*a
        allowance.carrier_relative = noise*b/abs(data.carrier[2])
    else:
        allowance.objective_absolute = _gamma(2*n+4)*a
    return allowance, eta


def _fortet(data, model):
    """Verify the actual affine Fortet rows and the transformed price identity."""
    spec = getattr(model,"_bml_aux_spec",None)
    n0 = getattr(model,"_bml_n_orig_flat",None)
    if n0 != len(data.boxes) or spec is None or any(s[0]!="z" or len(s[1])!=2 for s in spec):
        raise Refusal("unsupported Fortet provenance")
    reader = _Reader(model,Budget())
    if any(reader.references[i] is not data.references[i] for i in range(n0) if not isinstance(data.references[i],IndexExpression)):
        raise Refusal("changed original variable layout")
    product = {tuple(sorted(s[1])): n0+i for i,s in enumerate(spec)}
    if len(product)!=len(spec):
        raise Refusal("duplicate product provenance")
    rows=[]
    upper=set()
    for row in model._constraints:
        p=reader.expand(row.body)
        if float(row.rhs)!=0 or any(len(m)>1 for m in p):
            raise Refusal("nonaffine Fortet row")
        rows.append(p)
        for sign in ([1,-1] if row.sense=="==" else [1] if row.sense=="<=" else [-1]):
            upper.add(tuple(sorted((m,sign*c) for m,c in p.items() if c)))
    deviations={}
    _,eta=native_allowance(data,model)
    from discopt.validation.feasibility import FEASIBLE_DISTANCE_TOL, ABS_TOL
    # Each Fortet row has at most three unit terms. This covers its gradient
    # distance cap, both native relative tests, and stored floating evaluation.
    e = _number(ABS_TOL)+3*_number(FEASIBLE_DISTANCE_TOL)+(F(1,10**6)+_gamma(16))*3*(1+max((eta[i] for mono,k in product.items() for i in (*mono,k)),default=ZERO))
    row_deviation={}
    for mono,k in product.items():
        i,j=mono
        expected=[{(k,):F(1),(i,):F(-1)}, {(k,):F(1),(j,):F(-1)},
                  {(k,):F(-1),(i,):F(1),(j,):F(1),():F(-1)}]
        if any(tuple(sorted(p.items())) not in upper for p in expected):
            raise Refusal("missing stored Fortet premise")
        if not data.binary[i] or not data.binary[j]:
            raise Refusal("nonbinary Fortet factor")
        boolean_error=max(eta[k],eta[i]+eta[j]+e)
        deviations[mono]=boolean_error+eta[i]+eta[j]+eta[i]*eta[j]
        row_deviation[mono]=eta[i]+eta[j]+2*boolean_error
    def substitute(poly):
        result={}
        reverse={k:mono for mono,k in product.items()}
        for mono,c in poly.items():
            out=reverse[mono[0]] if len(mono)==1 and mono[0] in reverse else mono
            reader.add(result,out,c)
        return result
    sign=-1 if model._objective.sense==ObjectiveSense.MAXIMIZE else 1
    objective={m:sign*c for m,c in reader.expand(model._objective.expression).items()}
    semantic=substitute(objective)
    if data.carrier:
        row=substitute(rows[data.carrier[0]])
        for mono,c in row.items():
            reader.add(semantic,mono,-data.multiplier*c)
    if semantic != data.polynomial:
        raise Refusal("native objective does not match captured polynomial")
    return product,row_deviation,deviations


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
    rounded=float(side)
    if F(rounded)>side: rounded=math.nextafter(rounded,-math.inf)
    return {i:float(F(c)/scale) for i,c in coefficients.items()},rounded


def adopt(source, model, remaining):
    """Complete verified root preparation on an adopted pure Fortet MILP."""
    data=getattr(source,"_frustrated_cycles",None)
    if data is None or data.bound is None:
        return
    started=time.perf_counter()
    try:
        product,row_deviation,deviations=_fortet(data,model)
        native,eta=native_allowance(data,model,product=deviations)
        raw,_=native_allowance(data,source,raw=True)
        floor=min(acceptance_endpoint(data,data.bound,native),acceptance_endpoint(data,data.bound,raw))
        if floor<=float(data.half)+1e-6:
            raise Refusal("acceptance allowance erases predicted improvement")
        # All premises are now verified. This global row is safe for the actual
        # adopted price, and feeds opaque MILP backends without new callbacks.
        sign=-1 if model._objective.sense==ObjectiveSense.MAXIMIZE else 1
        model.subject_to(sign*model._objective.expression >= floor)
        data.acceptance_bound=floor
        data.native_certified=True
        model._frustrated_cycles=data
        _root_rows(data,model,product,row_deviation,eta,float(remaining)*.1)
    except Refusal as error:
        data.refusal=str(error)
    finally:
        data.seconds+=time.perf_counter()-started


def _root_rows(data,model,product,row_deviation,eta,budget):
    from discopt._rust import frustrated_cycle_separate
    from discopt.solver import _highs_std_form
    from discopt.solvers.lp_milp_highs import solve_lp_std
    from discopt.modeling.core import Constraint
    refs=_Reader(model,Budget()).references
    seen=set(); total=0; scans=0; deadline=time.perf_counter()+budget
    def add(mask):
        nonlocal total
        signature=tuple(sorted(mask))
        if signature in seen: return False
        coefficients,side=_row(data,mask,product,row_deviation,eta)
        expression=sum(c*refs[i] for i,c in coefficients.items())
        model._constraints.append(Constraint(expression,">=",side))
        seen.add(signature); total+=1
        return True
    for edges in data.support[:1000]:
        if len(edges)<=4:
            add([(edge,data.atoms[edge][3]) for edge in edges])
    vertices=sorted({i for u,v,_,_ in data.atoms for i in (u,v)})
    compact={i:j for j,i in enumerate(vertices)}
    edges=[(compact[u],compact[v],float(c),odd) for u,v,c,odd in data.atoms]
    for _ in range(100):
        left=deadline-time.perf_counter()
        if left<=.01 or total>=10000 or scans>=200_000_000: break
        _,_,sf=_highs_std_form(model)
        out=solve_lp_std(sf.relaxed(),time_limit=left)
        if out.x is None: break
        values=[]
        for u,v,_,_ in data.atoms:
            if v==len(data.boxes): t=out.x[u]
            elif u==len(data.boxes): t=out.x[v]
            else: t=out.x[u]+out.x[v]-2*out.x[product[tuple(sorted((u,v)))]]
            values.append(float(t))
        rows,used=frustrated_cycle_separate(len(vertices),edges,values,
            min(200_000_000-scans,100_000_000),min(2*len(vertices),10000-total),32)
        scans+=used
        added=0
        for mask in rows:
            coefficients,side=_row(data,mask,product,row_deviation,eta)
            if sum(c*out.x[i] for i,c in coefficients.items())<side-1e-6:
                added+=add(mask)
        if not added: break
    data.rows+=total
    data.scans+=scans


def seed(tree,model):
    data=getattr(model,"_frustrated_cycles",None)
    if data is not None and getattr(data,"native_certified",False):
        # The exception is limited to the checked full-box certificate, with
        # allowances for native Fortet and raw original pricing. General LP
        # cut-pool reuse and other engines' root bounds remain unchanged.
        tree.seed_root_bound(data.acceptance_bound)


def finish(model,result,raw=False):
    data=getattr(model,"_frustrated_cycles",None)
    if data is None: return result
    try:
        floor=data.acceptance_bound
        if raw:
            allowance,_=native_allowance(data,model,raw=True)
            original=acceptance_endpoint(data,data.bound,allowance)
            floor=original if floor is None else min(floor,original)
        if floor is None: return result
        sign=-1 if model._objective.sense==ObjectiveSense.MAXIMIZE else 1
        if result.objective is not None and sign*result.objective<floor:
            raise AssertionError("frustrated-cycle certificate exceeds accepted incumbent")
        current=sign*result.bound if result.bound is not None and result.bound_valid else -math.inf
        if floor>current:
            result._set_bound(sign*floor,valid=True,source="frustrated_cycles")
            if result.objective is not None:
                from discopt.solvers._gap import reported_gap
                result.gap=reported_gap(result.objective,result.bound)
        if raw or not getattr(data,"outer",False):
            print(f"[feature] name=frustrated-cycles applicable=1 acted=1 seconds={data.seconds:.9f}")
            print(f"frustratedcycles counters: atoms={len(data.atoms)} bound={floor:.17g} rows={data.rows} arcs={data.scans} wedges={data.wedges}")
    except Refusal:
        pass
    return result


def uniform_rows(ctx,model):
    """Fallback: short rows on verified relaxation-only product columns.

    No long support rows, long separation loop or tree seed is installed on
    this route. The independent original-pricing bound remains reportable.
    """
    data=getattr(model,"_frustrated_cycles",None)
    if data is None or ctx.n_orig != len(data.boxes): return
    started=time.perf_counter()
    try:
        _,eta=native_allowance(data,model,raw=True)
        product={tuple(sorted(m)):int(k) for m,k in ctx.bilinear_map.items()}
        # Auxiliaries here are relaxation-only: they can be completed with the
        # true product at an accepted original point. Pay only clipping motion.
        deviations={m:eta[m[0]]+eta[m[1]]+2*(eta[m[0]]+eta[m[1]]+eta[m[0]]*eta[m[1]]) for m in product}
        for edges in data.support[:1000]:
            if len(edges)>4: continue
            try:
                coefficients,side=_row(data,[(e,data.atoms[e][3]) for e in edges],product,deviations,eta)
            except Refusal:
                continue
            before=len(ctx.rows)
            ctx.add_row({i:-v for i,v in coefficients.items()},-side)
            if len(ctx.rows)>before:
                ctx.nonenvelope_rows.append(before)
                data.rows+=1
    except Refusal:
        pass
    finally:
        data.seconds+=time.perf_counter()-started
