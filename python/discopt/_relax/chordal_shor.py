"""Root certificates for bounded, continuous phasor QCQPs.

The numerical producer is untrusted. All accepted values use exact binary64
coefficients, exact network minima and exact factor residuals. No native model
or evaluator is changed by recognition or checking.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np


class Refusal(Exception):
    """An unsupported model, unavailable proof, or exhausted grant."""


class Budget:
    def __init__(self, seconds=5.0, work=2_000_000):
        self.end = time.monotonic() + max(0.0, seconds)
        self.work = work

    def charge(self, n=1):
        self.work -= n
        if self.work < 0 or time.monotonic() >= self.end:
            raise Refusal("work or time grant")

    def rational(self, x):
        self.charge()
        if max(x.numerator.bit_length(), x.denominator.bit_length()) > 16384:
            raise Refusal("rational size")
        return x


def rational(x):
    x = float(x)
    if not math.isfinite(x):
        raise Refusal("nonfinite number")
    return Q(x)


def downward(x):
    """Largest finite binary64 <= x, refusing negative overflow."""
    try:
        y = float(x)
    except OverflowError:
        if x < 0:
            raise Refusal("negative overflow") from None
        y = np.finfo(float).max
    if y == -math.inf:
        raise Refusal("negative overflow")
    if y == math.inf:
        y = np.finfo(float).max
    if Q(y) > x:
        y = float(np.nextafter(y, -math.inf))
    if not math.isfinite(y):
        raise Refusal("negative overflow")
    return y


def _add(a, b, budget, sign=1):
    budget.charge(len(a) + len(b))
    out = dict(a)
    for k, v in b.items():
        out[k] = budget.rational(out.get(k, Q(0)) + sign * v)
    return {k: v for k, v in out.items() if v}


def _mul(a, b, budget):
    budget.charge(len(a) * len(b))
    out = {}
    for k, v in a.items():
        for multiplier, w in b.items():
            key = tuple(sorted(k + multiplier, key=repr))
            if len(key) > 3:
                raise Refusal("degree")
            out[key] = budget.rational(out.get(key, Q(0)) + v * w)
    if len(out) > 32768:
        raise Refusal("row expansion")
    return {k: v for k, v in out.items() if v}


def _expression(expr, index, budget, memo):
    """Bounded, children-first expansion of scalar native expressions."""
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        FunctionCall,
        IndexExpression,
        UnaryOp,
        Variable,
    )

    todo = [(expr, False)]
    while todo:
        node, ready = todo.pop()
        if id(node) in memo:
            continue
        budget.charge()
        if isinstance(node, Variable):
            if node.size != 1 or id(node) not in index:
                raise Refusal("array variable")
            memo[id(node)] = {(index[id(node)],): Q(1)}
        elif isinstance(node, Constant):
            if np.size(node.value) != 1:
                raise Refusal("array constant")
            v = rational(np.asarray(node.value).reshape(()))
            memo[id(node)] = {(): v} if v else {}
        elif isinstance(node, IndexExpression):
            if (
                not isinstance(node.base, Variable)
                or id(node.base) not in index
                or node.base.size != 1
                or node.index not in (0, (0,))
            ):
                raise Refusal("array index")
            memo[id(node)] = {(index[id(node.base)],): Q(1)}
        else:
            if isinstance(node, BinaryOp):
                if node.op not in ("+", "-", "*", "/", "**"):
                    raise Refusal("operator")
                children = (node.left, node.right)
            elif isinstance(node, UnaryOp) and node.op == "neg":
                children = (node.operand,)
            elif isinstance(node, FunctionCall) and node.func_name in ("sin", "cos", "square"):
                children = node.args
                if len(children) != 1:
                    raise Refusal("function arity")
            else:
                raise Refusal("expression kind")
            if not ready:
                todo.append((node, True))
                todo.extend((c, False) for c in children)
                continue
            a = memo[id(children[0])]
            if isinstance(node, UnaryOp):
                value = {k: -v for k, v in a.items()}
            elif isinstance(node, FunctionCall):
                if node.func_name == "square":
                    value = _mul(a, a, budget)
                else:
                    if any(len(k) != 1 or not isinstance(k[0], int) for k in a):
                        raise Refusal("trig argument")
                    arg = tuple(sorted((k[0], v) for k, v in a.items()))
                    if sorted(a.values()) != [-1, 1]:
                        raise Refusal("phase or trig coefficient")
                    value = {((node.func_name, arg),): Q(1)}
            else:
                b = memo[id(children[1])]
                if node.op in ("+", "-"):
                    value = _add(a, b, budget, 1 if node.op == "+" else -1)
                elif node.op == "*":
                    value = _mul(a, b, budget)
                elif node.op == "/":
                    if set(b) != {()} or not b[()]:
                        raise Refusal("nonconstant divisor")
                    value = {k: budget.rational(v / b[()]) for k, v in a.items()}
                else:
                    if b != {(): Q(2)}:
                        raise Refusal("power")
                    value = _mul(a, a, budget)
            if len(value) > 32768:
                raise Refusal("row expansion")
            memo[id(node)] = value
    return memo[id(expr)]


@dataclass
class Row:
    network: dict
    matrix: dict  # upper triangular REAL symmetric matrix entries
    side: Q
    equality: bool
    source: int
    sign: int


@dataclass
class Network:
    rows: list
    objective: dict
    bounds: list
    norms: list
    buses: list
    beta: dict
    polar: bool
    voltage: set
    angles: set
    cliques: list
    order: list
    supports: list
    signature: tuple
    source_rows: list
    norm_sources: list


def signature(model):
    """Identity and declared data; no solver/evaluator cache is populated."""
    return (
        tuple(
            (id(v), tuple(np.asarray(v.lb).ravel()), tuple(np.asarray(v.ub).ravel()))
            for v in model._variables
        ),
        tuple(
            (id(c), id(getattr(c, "body", None)), getattr(c, "sense", None))
            for c in model._constraints
        ),
        id(model._objective),
        id(getattr(model._objective, "expression", None)),
    )


def _screen(model):
    """Bounded syntactic seed search; no full polynomial expansion or evaluator.

    Only retain at most three monomials per node, enough for a literal norm
    plus its constant side. Unknown forms fail closed. The full recognizer
    still establishes every algebraic premise. Resource refusals stay in A.
    """
    from discopt.modeling.core import BinaryOp, Constant, FunctionCall, UnaryOp, Variable

    memo = {}
    left = 20_000
    if len(model._constraints) > 32768:
        raise Refusal("screen row budget")
    for row in model._constraints:
        todo = [(row.body, False)]
        while todo:
            node, ready = todo.pop()
            if id(node) in memo:
                continue
            left -= 1
            if left < 0:
                raise Refusal("screen reference budget")
            if isinstance(node, FunctionCall) and node.func_name in ("sin", "cos"):
                return
            if isinstance(node, Variable):
                value = {(id(node),): 1.0} if node.size == 1 else None
            elif isinstance(node, Constant):
                value = {(): float(node.value)} if np.size(node.value) == 1 else None
            else:
                if isinstance(node, BinaryOp):
                    children = (node.left, node.right)
                elif isinstance(node, UnaryOp) and node.op == "neg":
                    children = (node.operand,)
                elif (isinstance(node, FunctionCall) and node.func_name == "square"
                      and len(node.args) == 1):
                    children = node.args
                else:
                    memo[id(node)] = None
                    continue
                if not ready:
                    todo.append((node, True))
                    todo.extend((c, False) for c in children)
                    continue
                a = memo[id(children[0])]
                value = None
                if a is not None:
                    if isinstance(node, UnaryOp) and node.op == "neg":
                        value = {k: -v for k, v in a.items()}
                    elif isinstance(node, FunctionCall):
                        value = {tuple(sorted(k + j)): v * w for k, v in a.items()
                                 for j, w in a.items()} if len(a) == 1 else None
                    else:
                        b = memo[id(children[1])]
                        if b is not None:
                            if node.op in ("+", "-"):
                                value = dict(a)
                                for k, v in b.items():
                                    value[k] = value.get(k, 0.0) + (v if node.op == "+" else -v)
                            elif node.op == "*" and len(a) * len(b) <= 3:
                                value = {}
                                for k, v in a.items():
                                    for j, w in b.items():
                                        ij = tuple(sorted(k + j))
                                        value[ij] = value.get(ij, 0.0) + v * w
                            elif node.op == "**" and b == {(): 2.0} and len(a) == 1:
                                value = {tuple(sorted(k + k)): v * v for k, v in a.items()}
                            elif node.op == "/" and set(b) == {()} and b[()]:
                                value = {k: v / b[()] for k, v in a.items()}
            if value is not None:
                value = {k: v for k, v in value.items() if v}
                if len(value) > 3 or any(len(k) > 2 for k in value):
                    value = None
            memo[id(node)] = value
        value = memo[id(row.body)]
        terms = None if value is None else [(k, v) for k, v in value.items() if k]
        if (terms is not None and len(terms) == 2
            and all(len(k) == 2 and k[0] == k[1] for k, v in terms)
            and terms[0][1] == terms[1][1] and terms[0][1] > 0):
            return
    raise Refusal("no syntactic phasor seed")


def recognize(model, budget):
    from discopt.modeling.core import Constraint, VarType, objective_sense_sign

    if not model._constraints or model._objective is None or model._builder_linear_blocks:
        raise Refusal("model representation")
    variables = list(model._variables)
    if any(v.var_type != VarType.CONTINUOUS or v.size != 1 for v in variables):
        raise Refusal("noncontinuous or array variable")
    _screen(model)
    index = {id(v): i for i, v in enumerate(variables)}
    memo = {}
    source = []
    for c in model._constraints:
        if not isinstance(c, Constraint) or float(c.rhs) != 0:
            raise Refusal("constraint handler or rhs")
        p = _expression(c.body, index, budget, memo)
        sense = c.sense if isinstance(c.sense, str) else c.sense.value
        if sense not in ("<=", ">=", "=="):
            raise Refusal("sense")
        source.append((p, sense))
    obj = _expression(model._objective.expression, index, budget, memo)
    sense = Q(int(objective_sense_sign(model)))
    obj = {k: v * sense for k, v in obj.items()}
    trig = []
    candidates = {}
    for p, _ in source:
        for key in p:
            atoms = [a for a in key if isinstance(a, tuple)]
            if atoms:
                aa = [a for a in key if isinstance(a, int)]
                if len(atoms) != 1 or len(aa) != 2 or aa[0] == aa[1]:
                    raise Refusal("trig product")
                aset = set(dict(atoms[0][1]))
                for a in aa:
                    candidates[a] = candidates.get(a, aset) & aset
                trig.append((aa, atoms[0]))
    beta = {}
    if trig:
        while any(len(s) != 1 for s in candidates.values()):
            budget.charge(len(trig))
            old = sum(map(len, candidates.values()))
            for (a, b), _ in trig:
                if len(candidates[a]) == 1 and len(candidates[b]) > 1:
                    candidates[b] -= candidates[a]
                if len(candidates[b]) == 1 and len(candidates[a]) > 1:
                    candidates[a] -= candidates[b]
            if any(not x for x in candidates.values()) or old == sum(map(len, candidates.values())):
                raise Refusal("ambiguous magnitude-angle map")
        beta = {a: next(iter(v)) for a, v in candidates.items()}
        if len(set(beta.values())) != len(beta) or set(beta) & set(beta.values()):
            raise Refusal("noninjective magnitude-angle map")
        buses = sorted(beta)
        vi = {a: i for i, a in enumerate(buses)}
        voltage, angles = set(beta), set(beta.values())
    else:
        cross = {a for p, _ in source for k in p if len(k) == 2 and k[0] != k[1] for a in k}
        pairs = set()
        for p, _ in source:
            pp = {k: v for k, v in p.items() if k}
            if (
                len(pp) == 2
                and all(len(k) == 2 and k[0] == k[1] and k[0] in cross for k in pp)
                and len(set(pp.values())) == 1
                and next(iter(pp.values())) > 0
            ):
                pairs.add(tuple(sorted(k[0] for k in pp)))
        buses = sorted(pairs)
        if not buses or len({a for pair in buses for a in pair}) != 2 * len(buses):
            raise Refusal("missing or overlapping norm pairs")
        vi = {a: 2 * i + t for i, pair in enumerate(buses) for t, a in enumerate(pair)}
        voltage, angles = set(vi), set()
        if not cross <= voltage:
            raise Refusal("uncovered quadratic coordinate")
    n = len(buses)
    bounds = [
        (float(np.asarray(v.lb).reshape(())), float(np.asarray(v.ub).reshape(())))
        for v in variables
    ]
    norms = [[Q(0), None] for _ in buses]
    norm_sources = [[] for _ in buses]
    singles = set()
    for rid, (p, _) in enumerate(source):
        if len(p) == 2 and () in p:  # normalized singleton includes its side
            keys = [k for k in p if k]
        else:
            keys = list(p)
        if len(keys) != 1 or len(keys[0]) != 1 or not isinstance(keys[0][0], int):
            continue
        a = keys[0][0]
        coef = p[keys[0]]
        side = -p.get((), Q(0)) / coef
        sense_r = source[rid][1]
        lo, hi = bounds[a]
        if sense_r == "==" or (sense_r == "<=" and coef < 0) or (sense_r == ">=" and coef > 0):
            lo = max(lo, downward(side))
        if sense_r == "==" or (sense_r == "<=" and coef > 0) or (sense_r == ">=" and coef < 0):
            hi = min(hi, -downward(-side))
        # Exact singleton division need not be dyadic: retain exact ends.
        bounds[a] = (Q(lo) if math.isfinite(lo) else lo, Q(hi) if math.isfinite(hi) else hi)
        if (
            sense_r == "==" or (sense_r == "<=" and coef < 0) or (sense_r == ">=" and coef > 0)
        ) and side >= lo:
            bounds[a] = (side, bounds[a][1])
        if (
            sense_r == "==" or (sense_r == "<=" and coef > 0) or (sense_r == ">=" and coef < 0)
        ) and side <= hi:
            bounds[a] = (bounds[a][0], side)
        singles.add(rid)
        if trig and a in voltage:
            norm_sources[vi[a]].append(rid)
    if trig:
        for a, i in vi.items():
            lo, hi = bounds[a]
            if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
                raise Refusal("magnitude interval")
            lo, hi = Q(lo), Q(hi)
            norms[i] = [Q(0) if lo <= 0 <= hi else min(lo * lo, hi * hi), max(lo * lo, hi * hi)]
    retained = []
    edges = set()
    for rid, (p, sense_r) in enumerate(source):
        budget.charge(len(p))
        if rid in singles:
            continue
        if all(len(k) <= 1 and all(a in voltage | angles for a in k) for k in p):
            continue
        network, matrix = {}, {}

        def put(i, j, value):
            ij = (min(i, j), max(i, j))
            matrix[ij] = matrix.get(ij, Q(0)) + value / (1 if i == j else 2)

        for key, coef in p.items():
            ats = [a for a in key if isinstance(a, tuple)]
            aa = [a for a in key if isinstance(a, int)]
            if ats:
                a, b = aa
                i, j = vi[a], vi[b]
                arg = dict(ats[0][1])
                if set(arg) != {beta[a], beta[b]}:
                    raise Refusal("inconsistent angle map")
                if ats[0][0] == "cos":
                    put(2 * i, 2 * j, coef)
                    put(2 * i + 1, 2 * j + 1, coef)
                else:
                    sg = arg[beta[a]]
                    put(2 * i + 1, 2 * j, coef * sg)
                    put(2 * i, 2 * j + 1, -coef * sg)
            elif any(a in voltage for a in aa):
                if len(aa) != 2 or any(a not in voltage for a in aa):
                    raise Refusal("voltage degree")
                if trig:
                    if aa[0] != aa[1]:
                        raise Refusal("unrecognized polar term")
                    i = vi[aa[0]]
                    put(2 * i, 2 * i, coef)
                    put(2 * i + 1, 2 * i + 1, coef)
                else:
                    put(vi[aa[0]], vi[aa[1]], coef)
            else:
                if (
                    any(a in angles for a in aa)
                    or len(key) > 2
                    or (len(key) == 2 and key[0] != key[1])
                ):
                    raise Refusal("nonseparable network")
                network[key] = coef
        if not trig and not any(k for k in network) and matrix:
            dd = list(matrix)
            if (
                len(dd) == 2
                and all(i == j for i, j in dd)
                and dd[0][0] // 2 == dd[1][0] // 2
                and len(set(matrix.values())) == 1
                and next(iter(matrix.values())) > 0
            ):
                i = dd[0][0] // 2
                coef = next(iter(matrix.values()))
                side = -network.get((), Q(0)) / coef
                if sense_r in (">=", "=="):
                    norms[i][0] = max(norms[i][0], side)
                if sense_r in ("<=", "=="):
                    norms[i][1] = side if norms[i][1] is None else min(norms[i][1], side)
                norm_sources[i].append(rid)
                continue
        if sense_r == "==" and any(len(k) == 2 for k in network):
            raise Refusal("nonaffine network equality")
        sg = -1 if sense_r == ">=" else 1
        if any(v * sg < 0 for k, v in network.items() if len(k) == 2):
            raise Refusal("negative curvature")
        for i, j in matrix:
            if i // 2 != j // 2:
                edges.add((min(i // 2, j // 2), max(i // 2, j // 2)))
        constant = network.pop((), Q(0))
        retained.append(
            Row(
                {k: v * sg for k, v in network.items()},
                {k: v * sg for k, v in matrix.items()},
                -constant * sg,
                sense_r == "==",
                rid,
                sg,
            )
        )
    if not edges or any(h is None or h < multiplier or multiplier < 0 for multiplier, h in norms):
        raise Refusal("finite bus norms")
    if any(
        any(a in voltage | angles for a in key)
        or len(key) > 2
        or (len(key) == 2 and (key[0] != key[1] or val < 0))
        for key, val in obj.items()
    ):
        raise Refusal("objective")
    # Exact complex symmetry on complete pairs; real checking does not silently
    # replace a nearly Hermitian matrix by a different matrix.
    if not trig:
        for row in retained:
            for i, j in row.matrix:
                a, b = i // 2, j // 2

                def get(u, v):
                    return row.matrix.get((min(u, v), max(u, v)), Q(0))

                if get(2 * a, 2 * b) != get(2 * a + 1, 2 * b + 1) or get(2 * a, 2 * b + 1) != -get(
                    2 * a + 1, 2 * b
                ):
                    raise Refusal("Hermitian identity")
    adj = {i: set() for i in range(n)}
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    order, supports = [], []
    while adj:
        budget.charge(len(adj))
        i = min(adj, key=lambda j: (len(adj[j]), j))
        nb = adj.pop(i)
        order.append(i)
        supports.append(nb | {i})
        budget.charge(len(nb) ** 2)
        for j in nb:
            adj[j].update(nb - {j})
            adj[j].discard(i)
    cliques = []
    for c in supports:
        budget.charge(len(supports))
        if not any(c < d for d in supports):
            cliques.append(sorted(c))
    return Network(
        retained,
        obj,
        bounds,
        [tuple(x) for x in norms],
        buses,
        beta,
        bool(trig),
        voltage,
        angles,
        cliques,
        order,
        supports,
        signature(model),
        source,
        norm_sources,
    )


def squared_endpoint_active(lo, hi, value, upper):
    """Usefulness condition only: a signed interval's active end may square inside."""
    lo, hi, value = map(Q, (lo, hi, value))
    low = Q(0) if lo <= 0 <= hi else min(lo * lo, hi * hi)
    high = max(lo * lo, hi * hi)
    return value * value == (high if upper else low)


@dataclass
class Certificate:
    bound: float
    exact: Q
    infeasible: bool = False
    point: object = None
    allowance: Q = Q(0)


def _network_minimum(problem, multipliers, objective, bounds, budget):
    poly = dict(objective)
    for multiplier, row in zip(multipliers, problem.rows):
        poly = _add(poly, {k: multiplier * v for k, v in row.network.items()}, budget)
        poly[()] = budget.rational(poly.get((), Q(0)) - multiplier * row.side)
    return poly


def check(
    problem,
    multipliers,
    diagonal,
    budget,
    *,
    objective_free=False,
    bounds=None,
    norms=None,
    allowances=None,
):
    """Any finite proposal is valid input; success is independent of convergence."""
    if len(multipliers) != len(problem.rows) or len(diagonal) != len(problem.norms):
        raise Refusal("proposal shape")
    lam = [
        rational(multiplier) if r.equality else max(Q(0), rational(multiplier))
        for multiplier, r in zip(multipliers, problem.rows)
    ]
    diagonal = [rational(d) for d in diagonal]
    bounds = problem.bounds if bounds is None else bounds
    norms = problem.norms if norms is None else norms
    objective = {} if objective_free else problem.objective
    poly = _network_minimum(problem, lam, objective, bounds, budget)
    for a, (lo, hi) in enumerate(bounds):
        if a in problem.voltage | problem.angles:
            continue
        if (
            not poly.get((a, a), 0)
            and poly.get((a,), 0)
            and (not math.isfinite(lo) or not math.isfinite(hi))
        ):
            choices = [
                i for i, r in enumerate(problem.rows) if r.equality and set(r.network) == {(a,)}
            ]
            if not choices:
                raise Refusal("uncancelled unbounded coordinate")
            i = choices[0]
            lam[i] -= poly[a,] / problem.rows[i].network[a,]
    poly = _network_minimum(problem, lam, objective, bounds, budget)
    phi = poly.get((), Q(0))
    for a, (lo, hi) in enumerate(bounds):
        if a in problem.voltage | problem.angles:
            continue
        q, c = poly.get((a, a), Q(0)), poly.get((a,), Q(0))
        if q < 0:
            raise Refusal("negative total curvature")
        if q:
            z = -c / (2 * q)
            if math.isfinite(lo):
                z = max(z, Q(lo))
            if math.isfinite(hi):
                z = min(z, Q(hi))
            term = q * z * z + c * z
        elif c:
            z = lo if c > 0 else hi
            if not math.isfinite(z):
                raise Refusal("unbounded infimum")
            term = c * Q(z)
        else:
            continue
        budget.rational(term)
        scaled = term * (1 << 40)
        phi += Q(scaled.numerator // scaled.denominator, 1 << 40)
        budget.rational(phi)
    n = len(norms)
    matrix = {}
    for multiplier, row in zip(lam, problem.rows):
        for ij, v in row.matrix.items():
            budget.charge()
            matrix[ij] = budget.rational(matrix.get(ij, Q(0)) + multiplier * v)
    for i in range(n):
        for t in (0, 1):
            ij = (2 * i + t, 2 * i + t)
            matrix[ij] = matrix.get(ij, Q(0)) - diagonal[i]
    # Sparse unpivoted Cholesky in the symbolic order. The columns, not a
    # successful factorization flag, are the PSD proposals subsequently checked.
    position = {b: j for j, b in enumerate(problem.order)}
    shift = max(1e-9, max((abs(float(v)) for v in matrix.values()), default=1) * 1e-12)
    factors = None
    for _ in range(48):
        work = dict((ij, float(v)) for ij, v in matrix.items())
        for i in range(2 * n):
            work[i, i] = work.get((i, i), 0.0) + shift
        trial = []
        try:
            for k, bus in enumerate(problem.order):
                support = problem.supports[k]
                for t in (0, 1):
                    pivot = 2 * bus + t
                    candidates = [
                        2 * j + u
                        for j in support
                        for u in (0, 1)
                        if position[j] > k or (j == bus and u >= t)
                    ]
                    budget.charge(len(candidates) ** 2)
                    d = work.get((pivot, pivot), 0.0)
                    if not math.isfinite(d) or d <= 0:
                        raise ArithmeticError
                    root = math.sqrt(d)
                    col = {
                        i: work.get((min(i, pivot), max(i, pivot)), 0.0) / root for i in candidates
                    }
                    col[pivot] = root
                    if any(not math.isfinite(v) for v in col.values()):
                        raise ArithmeticError
                    trial.append(col)
                    remaining = [i for i in candidates if i != pivot]
                    for i in remaining:
                        for j in remaining:
                            if i <= j:
                                ij = (i, j)
                                work[ij] = work.get(ij, 0.0) - col[i] * col[j]
            factors = trial
            break
        except ArithmeticError:
            shift *= 2
    if factors is None:
        raise Refusal("factor proposal")
    shift = rational(shift)
    residual = dict(matrix)
    for i in range(2 * n):
        residual[i, i] = residual.get((i, i), Q(0)) + shift
    for column in factors:
        col = {i: rational(v) for i, v in column.items()}
        budget.charge(len(col) ** 2)
        for i, v in col.items():
            for j, w in col.items():
                if i <= j:
                    ij = (i, j)
                    residual[ij] = budget.rational(residual.get(ij, Q(0)) - v * w)
    home = {}
    for c, clique in enumerate(problem.cliques):
        budget.charge(len(clique) ** 2)
        for i in clique:
            for j in clique:
                if i <= j:
                    home.setdefault((i, j), c)
    sums = [{} for _ in problem.cliques]
    for (i, j), v in residual.items():
        budget.charge()
        c = home.get((min(i // 2, j // 2), max(i // 2, j // 2)))
        if c is None:
            raise Refusal("residual outside symbolic pattern")
        sums[c][i] = sums[c].get(i, Q(0)) + abs(v)
        if i != j:
            sums[c][j] = sums[c].get(j, Q(0)) + abs(v)
    value = phi
    budget.charge(len(norms) * len(sums))
    for i, (lo, hi) in enumerate(norms):
        g = sum(max(s.get(2 * i, Q(0)), s.get(2 * i + 1, Q(0))) for s in sums)
        delta = diagonal[i] - shift - g
        value += min(delta * lo, delta * hi)
        budget.rational(value)
    allowance = Q(0)
    if allowances is not None:
        if len(allowances) != len(lam):
            raise Refusal("allowance shape")
        allowance = sum(abs(multiplier) * e for multiplier, e in zip(lam, allowances))
        value -= allowance
    budget.charge()
    return Certificate(
        downward(value),
        value,
        objective_free and allowances is not None and value > 0,
        allowance=allowance,
    )


def local_proposal(model, problem, budget):
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solvers.nlp_pounce import solve_nlp

    evaluator = make_evaluator(model)
    mapping = {}
    for start, stop, con in evaluator.constraint_row_map():
        if stop - start != 1:
            raise Refusal("native row map")
        mapping[id(con)] = start
    if len(mapping) != len(model._constraints):
        raise Refusal("native row coverage")
    x = np.zeros(len(problem.bounds))
    for a, (lo, hi) in enumerate(problem.bounds):
        if problem.polar and a in problem.voltage:
            x[a] = min(max(1.0, float(lo)), float(hi))
        elif math.isfinite(lo) and math.isfinite(hi):
            x[a] = float((lo + hi) / 2)
    if not problem.polar:
        for (a, b), (lo, hi) in zip(problem.buses, problem.norms):
            x[a] = math.sqrt(float((lo + hi) / 2))
            x[b] = 0.0
    budget.charge()
    left = max(0.0, budget.end - time.monotonic())
    if left < 0.05:
        raise Refusal("local proposal deadline")
    result = solve_nlp(
        evaluator,
        x,
        options={
            "tol": 1e-10,
            "constr_viol_tol": 1e-10,
            "max_iter": 150,
            "max_cpu_time": left * 0.6,
            "bound_relax_factor": 0.0,
            "print_level": 0,
        },
    )
    budget.charge()
    raw = result.multipliers
    if raw is None or len(raw) != evaluator.n_constraints or not np.isfinite(raw).all():
        return None
    lookup = [mapping[id(c)] for c in model._constraints]
    lam = [float(raw[lookup[row.source]]) * row.sign for row in problem.rows]
    diagonal = []
    for i, sources in enumerate(problem.norm_sources):
        total = 0.0
        for rid in sources:
            poly, _ = problem.source_rows[rid]
            if problem.polar:
                a = problem.buses[i]
                v = float(result.x[a])
                lo, hi = problem.bounds[a]
                # The signed-interval KKT transfer has no usefulness guarantee
                # unless the squared endpoint is retained. Arbitrary diagonals
                # remain valid proposals, but skip this unsupported transfer.
                if v <= 0 or lo < 0:
                    continue
                total += float(raw[lookup[rid]]) * float(poly.get((a,), 0)) / (2 * v)
            else:
                a = problem.buses[i][0]
                total += float(raw[lookup[rid]]) * float(poly.get((a, a), 0))
        if problem.polar:
            a = problem.buses[i]
            v = float(result.x[a])
            if v > 0 and problem.bounds[a][0] >= 0:
                low = getattr(result, "bound_multipliers_lower", None)
                high = getattr(result, "bound_multipliers_upper", None)
                if low is not None and high is not None:
                    total += (float(high[a]) - float(low[a])) / (2 * v)
        diagonal.append(-total)
    return lam, diagonal, np.asarray(result.x, dtype=float)
