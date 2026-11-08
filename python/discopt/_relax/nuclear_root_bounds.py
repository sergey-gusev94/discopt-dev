"""A finite upper bound on the terminal eigenvalue of nuclear reload models.

The nuclear reload models choose fuel placement over several burn steps and
minimize minus the reactor eigenvalue at the last step, ``lambda_T``. Nothing in
the model bounds ``lambda_T`` from above, so the relaxation of the objective is
unbounded. This module recognizes the structure from the model's own rows and
proves ``lambda_T <= U`` with

    U = beta + sum_i c_i * max(0, A_i - beta * V_i),   A_j = sum_i V_i * K * G_ij,

for the fixed ``beta = 0x1.3333333333333p+0``. The proof is in the minlp-bench
report, topic ``nuclear-root-bounds``. With node ``i``, time ``t = 0..T``,
fresh fuel types ``F`` and other types ``H``, the rows it needs are

    k[i,t+1] = k[i,t] - a * phi[i,t] * k[i,t]              burn, a > 0
    lambda_T * phi[i,T] = sum_j G[i,j] * phi[j,T] * k[j,T]  eigenvalue, G >= 0
    sum_i V[i] * phi[i,T] * k[i,T] = 1                      normalization, V > 0
    phi[i,T] * k[i,T] <= c[i]                               peaking, c >= 0
    k[i,0] = K * sum_F y[i,f] + sum_H y[i,h] * kappa[h]     reload, K > 0
    sum_tau y[i,tau] = 1,  sum_i V[i] * y[i,tau] = 1        node and type
    kappa[h] = sum_i V[i] * y[i,pi(h)] * k[i,T]             average

with ``k``, ``phi`` and ``lambda_T`` bounded below by zero, integer selectors
``y`` in ``{0, 1}``, and a predecessor map ``pi`` that reaches ``F`` from every
``h``. Only these rows are used; every other row can only shrink the feasible
set. Rows at times before ``T`` other than the burn rows are not needed.

Numerical contract. Every coefficient is the exact rational value of its stored
binary64 number, and all recognition and the bound are computed exactly with
``Fraction``. The bound is then rounded up to the next binary64 number, so it
encloses the exact value for the stored data. Anything unsupported, ambiguous or
over budget refuses, which leaves the solve unchanged. The theorem covers exactly
feasible points; a point that satisfies the rows only within the solver's
tolerances can exceed ``U`` slightly.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction
from typing import Any

#: Size caps. Larger models refuse before any expression is read.
_MAX_VARIABLES = 1024
_MAX_ROWS = 1024
#: Terms in any polynomial, including intermediate ones.
_MAX_TERMS = 64
#: Expression nodes read over the whole model, and children of one sum.
_MAX_VISITS = 20_000
_MAX_CHILDREN = 1024
#: Work units shared by every step: node visits, term operations and checks.
_MAX_WORK = 2_000_000
#: Numerator and denominator bit lengths of any exact value.
_MAX_BITS = 4096
#: The bound refuses beyond this magnitude.
_MAX_BOUND = 1e20
#: The fixed dual multiplier of the knapsack bound, about 1.2.
BETA = Fraction(float.fromhex("0x1.3333333333333p+0"))


class _Refuse(Exception):
    pass


class _Work:
    def __init__(self, deadline: float):
        self.deadline = deadline
        self.used = 0
        self.visits = 0

    def charge(self, units: int = 1) -> None:
        self.used += units
        if self.used > _MAX_WORK or time.perf_counter() >= self.deadline:
            raise _Refuse

    def exact(self, value: Fraction) -> Fraction:
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > _MAX_BITS:
            raise _Refuse
        return value


def _number(value) -> Fraction:
    """The exact value of a finite scalar binary64 number."""
    if getattr(value, "shape", ()) != ():
        raise _Refuse
    value = float(value)
    if not math.isfinite(value):
        raise _Refuse
    return Fraction(value)


def _add_into(target: dict, source: dict, scale: Fraction, work: _Work) -> None:
    for key, value in source.items():
        work.charge()
        total = work.exact(target.get(key, Fraction(0)) + scale * value)
        if total:
            target[key] = total
        else:
            target.pop(key, None)
    if len(target) > _MAX_TERMS:
        raise _Refuse


def _multiply(left: dict, right: dict, work: _Work) -> dict:
    result: dict = {}
    for a, x in left.items():
        for b, y in right.items():
            work.charge()
            key = tuple(sorted(a + b))
            if len(key) > 2:
                raise _Refuse
            total = work.exact(result.get(key, Fraction(0)) + x * y)
            if total:
                result[key] = total
            else:
                result.pop(key, None)
    if len(result) > _MAX_TERMS:
        raise _Refuse
    return result


def _polynomial(expression, index: dict, cache: dict[int, dict], work: _Work) -> dict:
    """Expand ``expression`` into ``{(): c, (i,): c, (i, j): c}`` with ``i <= j``.

    Supported nodes are scalar variables and constants, ``+``, ``-``, ``*``,
    division by a nonzero constant, powers 1 and 2, negation and sums over
    terms. Anything else refuses. The walk is iterative, and shared subtrees are
    expanded once.
    """
    from discopt.modeling.core import BinaryOp, Constant, SumOverExpression, UnaryOp, Variable

    stack = [(expression, False)]
    while stack:
        node, ready = stack.pop()
        work.charge()
        if id(node) in cache:
            continue
        kind = type(node)
        if not ready:
            work.visits += 1
            work.charge()
            if work.visits > _MAX_VISITS or len(stack) > _MAX_VISITS:
                raise _Refuse
            stack.append((node, True))
            if kind is BinaryOp:
                stack.extend(((node.right, False), (node.left, False)))
            elif kind is UnaryOp:
                stack.append((node.operand, False))
            elif kind is SumOverExpression:
                if len(node.terms) > _MAX_CHILDREN:
                    raise _Refuse
                stack.extend((term, False) for term in reversed(node.terms))
            elif kind not in (Variable, Constant):
                raise _Refuse
            continue
        if kind is Variable:
            if id(node) not in index:
                raise _Refuse
            result: dict = {(index[id(node)],): Fraction(1)}
        elif kind is Constant:
            value = work.exact(_number(node.value))
            result = {(): value} if value else {}
        elif kind is UnaryOp:
            if node.op != "neg":
                raise _Refuse
            result = {key: -value for key, value in cache[id(node.operand)].items()}
        elif kind is SumOverExpression:
            result = {}
            work.charge(len(node.terms))
            for term in node.terms:
                _add_into(result, cache[id(term)], Fraction(1), work)
        else:
            left, right = cache[id(node.left)], cache[id(node.right)]
            if node.op in ("+", "-"):
                result = dict(left)
                _add_into(result, right, Fraction(1 if node.op == "+" else -1), work)
            elif node.op == "*":
                result = _multiply(left, right, work)
            elif node.op == "/":
                if set(right) != {()}:
                    raise _Refuse
                result = {key: work.exact(value / right[()]) for key, value in left.items()}
            elif node.op == "**":
                if right == {(): Fraction(1)}:
                    result = left
                elif right == {(): Fraction(2)}:
                    result = _multiply(left, left, work)
                else:
                    raise _Refuse
            else:
                raise _Refuse
        # Negation, division and copies build up to _MAX_TERMS values each.
        work.charge(len(result))
        cache[id(node)] = result
    return cache[id(expression)]


class _Row:
    """``sum terms[key] * x^key == rhs`` (equality) or ``<= rhs`` (inequality)."""

    __slots__ = ("terms", "rhs", "equality")

    def __init__(self, terms: dict, rhs: Fraction, equality: bool):
        self.terms = terms
        self.rhs = rhs
        self.equality = equality

    def scaled(self, key, value: Fraction, work: _Work) -> dict:
        """The terms of an equality row divided so that ``key`` has ``value``."""
        factor = value / self.terms[key]
        work.charge(len(self.terms))
        return {k: work.exact(c * factor) for k, c in self.terms.items()}


class _Structure:
    """The source model as exact rows, with indexes for role discovery."""

    def __init__(self, model, work: _Work):
        from discopt.modeling.core import Constraint, ObjectiveSense, VarType

        variables = model._variables
        constraints = model._constraints
        if not 0 < len(variables) <= _MAX_VARIABLES or not 0 < len(constraints) <= _MAX_ROWS:
            raise _Refuse
        objective = model._objective
        if objective is None or objective.sense != ObjectiveSense.MINIMIZE:
            raise _Refuse
        for variable in variables:
            if variable.shape != ():
                raise _Refuse
        index = {id(variable): i for i, variable in enumerate(variables)}
        if len(index) != len(variables):
            raise _Refuse
        self.variables = variables
        self.lower = [float(v.lb) for v in variables]
        self.selector_domain = [
            v.var_type in (VarType.INTEGER, VarType.BINARY)
            and float(v.lb) == 0
            and float(v.ub) == 1
            for v in variables
        ]
        cache: dict[int, dict] = {}
        target = _polynomial(objective.expression, index, cache, work)
        if len(target) != 1:
            raise _Refuse
        ((key, value),) = target.items()
        if len(key) != 1 or value != -1:
            raise _Refuse
        self.target = key[0]

        self.rows: list[_Row] = []
        #: Equality rows by the variables that appear in them linearly.
        self.linear_in: dict[int, list[_Row]] = {}
        #: Rows by the products they contain, and products by variable.
        self.product_in: dict[tuple, list[_Row]] = {}
        self.products_of: dict[int, list[tuple]] = {}
        for constraint in constraints:
            if type(constraint) is not Constraint or constraint.sense not in ("==", "<=", ">="):
                raise _Refuse
            terms = dict(_polynomial(constraint.body, index, cache, work))
            rhs = work.exact(_number(constraint.rhs) - terms.pop((), Fraction(0)))
            if constraint.sense == ">=":
                terms = {k: -c for k, c in terms.items()}
                rhs = -rhs
            row = _Row(terms, rhs, constraint.sense == "==")
            self.rows.append(row)
            for key in terms:
                work.charge()
                if len(key) == 1:
                    if row.equality:
                        self.linear_in.setdefault(key[0], []).append(row)
                elif key[0] != key[1]:
                    if key not in self.product_in:
                        self.product_in[key] = []
                        for i in key:
                            self.products_of.setdefault(i, []).append(key)
                    self.product_in[key].append(row)

    def nonnegative(self, i: int) -> bool:
        return self.lower[i] >= 0


def _product(a: int, b: int) -> tuple:
    return (a, b) if a <= b else (b, a)


def _other(key: tuple[int, ...], i: int) -> int:
    return key[1] if key[0] == i else key[0]


def _unique(candidates: list) -> Any:
    if len(candidates) != 1:
        raise _Refuse
    return candidates[0]


def _recognize(model, work: _Work):
    """Return ``(target index, exact U)``, or raise ``_Refuse``."""
    s = _Structure(model, work)
    target = s.target
    role: dict[int, str] = {target: "lambda"}

    def claim(i: int, name: str) -> None:
        if role.setdefault(i, name) != name:
            raise _Refuse

    # Burn rows: k_to - k_from + a * phi * k_from == 0 after scaling, a > 0.
    # The proof needs a > 0 in each row, not one common a.
    burn: dict[int, tuple[int, int]] = {}
    incoming: set[int] = set()
    for row in s.rows:
        work.charge()
        if not row.equality or row.rhs != 0 or len(row.terms) != 3:
            continue
        linear = [k[0] for k in row.terms if len(k) == 1]
        products = [k for k in row.terms if len(k) == 2 and k[0] != k[1]]
        if len(linear) != 2 or len(products) != 1:
            continue
        (product,) = products
        inside = [i for i in linear if i in product]
        if len(inside) != 1:
            continue
        source = inside[0]
        sink = linear[0] if linear[1] == source else linear[1]
        flux = _other(product, source)
        if flux in linear:
            continue
        terms = row.scaled((sink,), Fraction(1), work)
        if terms[(source,)] != -1 or terms[product] <= 0:
            continue
        if source in burn or sink in incoming:
            raise _Refuse
        burn[source] = (sink, flux)
        incoming.add(sink)

    # Chains from heads; every node has the same number of times.
    heads = sorted(i for i in burn if i not in incoming)
    if len(heads) < 2:
        raise _Refuse
    chains = []
    for head in heads:
        chain, i = [head], head
        while i in burn:
            work.charge()
            i, flux = burn[i]
            chain.append(i)
            if len(chain) > len(s.variables):
                raise _Refuse
        chains.append(chain)
    if any(len(chain) != len(chains[0]) for chain in chains):
        raise _Refuse
    for chain in chains:
        for t, k in enumerate(chain):
            claim(k, "k")
            if not s.nonnegative(k):
                raise _Refuse
            if t + 1 < len(chain):
                flux = burn[k][1]
                claim(flux, "phi")
                if not s.nonnegative(flux):
                    raise _Refuse
    nodes = len(chains)
    terminal = [chain[-1] for chain in chains]
    node_of_terminal = {k: i for i, k in enumerate(terminal)}

    # Peaking rows at the terminal time give the terminal fluxes and c.
    flux_t, cap = [], []
    for k in terminal:
        found = []
        for key in s.products_of.get(k, ()):
            for row in s.product_in[key]:
                work.charge()
                if not row.equality and len(row.terms) == 1 and row.terms[key] > 0:
                    found.append((_other(key, k), work.exact(row.rhs / row.terms[key])))
        flux, c = _unique(found)
        claim(flux, "phi")
        if not s.nonnegative(flux) or c < 0 or flux == target:
            raise _Refuse
        flux_t.append(flux)
        cap.append(c)
    if len(set(flux_t)) != nodes or not s.nonnegative(target):
        raise _Refuse
    p = [_product(terminal[i], flux_t[i]) for i in range(nodes)]
    node_of_p = {key: i for i, key in enumerate(p)}

    # The terminal normalization row gives V.
    candidates = []
    for row in s.product_in.get(p[0], ()):
        work.charge(len(row.terms))
        if row.equality and row.rhs != 0 and len(row.terms) == nodes:
            if all(key in node_of_p for key in row.terms):
                candidates.append(row)
    row = _unique(candidates)
    weights = [work.exact(row.terms[p[i]] / row.rhs) for i in range(nodes)]
    if any(v <= 0 for v in weights):
        raise _Refuse

    # Terminal eigenvalue rows give G: lambda_T * phi_i - sum_j G_ij p_j == 0.
    matrix: list[dict[int, Fraction]] = []
    for i in range(nodes):
        key = _product(target, flux_t[i])
        candidates = []
        for row in s.product_in.get(key, ()):
            work.charge(len(row.terms))
            if row.equality and row.rhs == 0 and all(k == key or k in node_of_p for k in row.terms):
                candidates.append(row)
        terms = _unique(candidates).scaled(key, Fraction(1), work)
        entries = {node_of_p[k]: -c for k, c in terms.items() if k != key}
        if any(g < 0 for g in entries.values()):
            raise _Refuse
        matrix.append(entries)

    # Reload rows: k_i0 - K * sum_F y - sum_H y * kappa == 0, with K common.
    fresh_value = None
    selector_node: dict[int, int] = {}
    selector_role: dict[int, int | None] = {}
    node_selectors: list[list[int]] = []
    for i, chain in enumerate(chains):
        head = chain[0]
        candidates = []
        for row in s.linear_in.get(head, ()):
            work.charge(len(row.terms))
            if row.rhs != 0 or len(row.terms) < 2:
                continue
            ok = True
            for key in row.terms:
                if key == (head,):
                    continue
                if len(key) == 1:
                    ok = ok and s.selector_domain[key[0]]
                elif key[0] == key[1] or s.selector_domain[key[0]] == s.selector_domain[key[1]]:
                    ok = False
            if ok:
                candidates.append(row)
        terms = _unique(candidates).scaled((head,), Fraction(1), work)
        selectors = []
        for key, c in terms.items():
            work.charge()
            if key == (head,):
                continue
            if len(key) == 1:
                y, kappa = key[0], None
                if c >= 0 or (fresh_value is not None and -c != fresh_value):
                    raise _Refuse
                fresh_value = -c
            else:
                y = key[0] if s.selector_domain[key[0]] else key[1]
                kappa = _other(key, y)
                if c != -1:
                    raise _Refuse
                claim(kappa, "kappa")
            claim(y, "y")
            if y in selector_node:
                raise _Refuse
            selector_node[y] = i
            selector_role[y] = kappa
            selectors.append(y)
        node_selectors.append(selectors)
    if fresh_value is None:
        raise _Refuse

    # Node rows: sum of the node's selectors == 1.
    for selectors in node_selectors:
        wanted = set(selectors)
        for row in s.linear_in.get(selectors[0], ()):
            work.charge(len(row.terms))
            if {k[0] for k in row.terms} == wanted and all(
                len(k) == 1 and c == row.rhs for k, c in row.terms.items()
            ):
                break
        else:
            raise _Refuse

    # Type rows: sum_i V_i y_i == 1 with one selector per node and one role.
    selector_type: dict[int, int] = {}
    type_selectors: list[list[int]] = []
    type_role: list[int | None] = []
    for row in s.rows:
        work.charge()
        if not row.equality or row.rhs == 0 or len(row.terms) != nodes:
            continue
        if not all(len(k) == 1 and k[0] in selector_node for k in row.terms):
            continue
        members = [k[0] for k in row.terms]
        work.charge(len(members))
        if len({selector_node[y] for y in members}) != nodes:
            continue
        if len({selector_role[y] for y in members}) != 1:
            continue
        if any(row.terms[(y,)] / row.rhs != weights[selector_node[y]] for y in members):
            continue
        for y in members:
            if y in selector_type:
                raise _Refuse
            selector_type[y] = len(type_selectors)
        by_node = sorted(members, key=selector_node.__getitem__)
        type_selectors.append(by_node)
        type_role.append(selector_role[members[0]])
    if len(selector_type) != len(selector_node):
        raise _Refuse
    kappas = [kappa for kappa in type_role if kappa is not None]
    if len(set(kappas)) != len(kappas):
        raise _Refuse

    # Average rows: kappa_h - sum_i V_i * y_i,pi(h) * k_iT == 0.
    predecessor: dict[int, int] = {}
    for h, kappa in enumerate(type_role):
        if kappa is None:
            continue
        sources: list[int] = []
        for row in s.linear_in.get(kappa, ()):
            work.charge(len(row.terms))
            if row.rhs != 0 or len(row.terms) != nodes + 1:
                continue
            terms = row.scaled((kappa,), Fraction(1), work)
            types, ok = set(), True
            for key, c in terms.items():
                if key == (kappa,):
                    continue
                if len(key) != 2 or key[0] == key[1]:
                    ok = False
                    break
                y = key[0] if key[0] in selector_node else key[1]
                k = _other(key, y)
                owner = selector_node.get(y)
                if owner is None or node_of_terminal.get(k) != owner or c != -weights[owner]:
                    ok = False
                    break
                types.add(selector_type[y])
            if ok and len(types) == 1:
                sources.append(types.pop())
        predecessor[h] = _unique(sources)
    for start in predecessor:
        h, steps = start, 0
        while h in predecessor:
            work.charge()
            h, steps = predecessor[h], steps + 1
            if steps > len(type_role):
                raise _Refuse

    # The bound, exactly: A_j = sum_i V_i K G_ij, then D(beta).
    column = [Fraction(0)] * nodes
    for i, entries in enumerate(matrix):
        for j, g in entries.items():
            work.charge()
            column[j] = work.exact(column[j] + weights[i] * fresh_value * g)
    bound = BETA
    for i in range(nodes):
        work.charge()
        bound = work.exact(bound + cap[i] * max(Fraction(0), column[i] - BETA * weights[i]))
    return target, bound


def _round_up(value: Fraction) -> float:
    result = float(value)
    if Fraction(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def eigenvalue_bound(model, deadline: float):
    """Return ``(i, U)`` such that ``model._variables[i] <= U`` holds, or ``None``.

    ``U`` is a binary64 number at least the exact bound for the stored data.
    The work is capped by ``_MAX_WORK`` units and ``deadline`` (``perf_counter``).
    """
    work = _Work(deadline)
    try:
        target, bound = _recognize(model, work)
    except (_Refuse, ZeroDivisionError):
        return None
    # The bound is at least beta > 0, so only its size can fail.
    if bound > _MAX_BOUND:
        return None
    return target, _round_up(bound)
