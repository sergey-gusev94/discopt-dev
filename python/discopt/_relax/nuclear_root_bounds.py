"""Original-row recognition and tolerance-aware peaking bound for reload models.

The three reload grammars and the numerical contracts are documented in the
minlp-bench nuclear-root-bounds chapter. Depletion is deliberately unpublished.
No names, saved certificates, calibration values or incumbent are consulted.
"""

from __future__ import annotations

import math
import time
from collections import deque
from fractions import Fraction as Q
from types import SimpleNamespace

from .nuclear_certificate import Refuse, publication, upper

_MAX_VARIABLES = 32768
_MAX_ROWS = 32768
_MAX_TERMS = 1024
_MAX_WORK = 200_000_000
_MAX_VISITS = 1_000_000
_MAX_BITS = 4096
_MAX_BOUND = 1e20
_MAX_SCREEN_WORK = _MAX_VISITS + _MAX_ROWS
_MAX_EXPANSION_WORK = 32_000_000
_MIN_COEFFICIENT = Q(1, 2**500)
_ZERO, _ONE = Q(0), Q(1)


class _Work:
    def __init__(self, deadline):
        self.deadline, self.used, self.visits = deadline, 0, 0
        self.expansion_work = 0

    def expansion(self, amount):
        self.expansion_work += amount
        if self.expansion_work > _MAX_EXPANSION_WORK:
            raise Refuse
        self.charge(amount)

    def charge(self, amount=1):
        self.used += amount
        if self.used > _MAX_WORK or time.perf_counter() >= self.deadline:
            raise Refuse

    def exact(self, value):
        self.charge()
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > _MAX_BITS:
            raise Refuse
        return value


def _number(x):
    if getattr(x, "shape", ()) != ():
        raise Refuse
    x = float(x)
    if not math.isfinite(x):
        raise Refuse
    return Q(x)


def _objective_carrier(expression, index, work):
    """Only sign flips, unit factors and zero additions may surround the carrier.

    Polynomial cancellation does not certify the numerical objective evaluator:
    (1e20*x+x)-1e20*x-2*x evaluates as -2*x rather than -x.
    """
    from discopt.modeling.core import BinaryOp, Constant, SumOverExpression, UnaryOp, Variable

    def literal(node, values):
        return type(node) is Constant and _number(node.value) in values

    sign = 1
    for _ in range(513):
        work.charge()
        if type(expression) is Variable:
            if sign != -1 or id(expression) not in index:
                raise Refuse
            return index[id(expression)]
        if type(expression) is UnaryOp and expression.op == "neg":
            sign = -sign
            expression = expression.operand
        elif type(expression) is SumOverExpression:
            if len(expression.terms) > _MAX_TERMS:
                raise Refuse
            work.charge(len(expression.terms))
            expression = _unique([x for x in expression.terms if not literal(x, (Q(0),))])
        elif type(expression) is BinaryOp:
            left, right, op = expression.left, expression.right, expression.op
            if op in ("+", "-") and literal(right, (Q(0),)):
                expression = left
            elif op in ("+", "-") and literal(left, (Q(0),)):
                expression = right
                if op == "-":
                    sign = -sign
            elif op == "*" and literal(left, (Q(-1), Q(1))):
                sign *= int(_number(left.value))
                expression = right
            elif op in ("*", "/") and literal(right, (Q(-1), Q(1))):
                sign *= int(_number(right.value))
                expression = left
            else:
                raise Refuse
        else:
            raise Refuse
    raise Refuse


def _unique(values):
    if len(values) != 1:
        raise Refuse
    return values[0]


def _screen_bilinear_equality(constraints, work):
    """Require a possible burn/eigen row before any rational row capture.

    Every supported formulation has a bilinear equality. In particular, a model
    with only affine equalities and quadratic epigraph inequalities cannot match.
    Count distinct nodes, as the cached full capture does. The independent
    allowance covers its entire visit limit plus all rows; repeated references
    neither consume visits nor fill the queue. Do not debit full-capture work.
    """
    from discopt.modeling.core import BinaryOp, Constant, Constraint, SumOverExpression, UnaryOp

    remaining = _MAX_SCREEN_WORK
    seen = set()
    pending = deque()
    references = 0

    def push(node):
        nonlocal references
        references += 1
        # Each reference would require a full capture call, even on a cache hit.
        if references > _MAX_EXPANSION_WORK:
            raise Refuse
        if references % 1024 == 0 and time.perf_counter() >= work.deadline:
            raise Refuse
        key = id(node)
        if key not in seen:
            seen.add(key)
            if len(seen) > _MAX_VISITS:
                raise Refuse
            pending.append(node)

    for con in constraints:
        remaining -= 1
        if remaining < 0 or type(con) is not Constraint:
            raise Refuse
        if con.sense == "==":
            push(con.body)
    # Search all rows breadth first so a large unrelated equality cannot hide
    # a shallow burn/eigen row later in the model.
    while pending:
        remaining -= 1
        if remaining < 0:
            raise Refuse
        if remaining % 1024 == 0 and time.perf_counter() >= work.deadline:
            raise Refuse
        node = pending.popleft()
        if type(node) is BinaryOp:
            if (
                node.op == "*"
                and type(node.left) is not Constant
                and type(node.right) is not Constant
            ):
                return
            push(node.left)
            push(node.right)
        elif type(node) is UnaryOp:
            push(node.operand)
        elif type(node) is SumOverExpression:
            if len(node.terms) > _MAX_TERMS:
                raise Refuse
            for child in node.terms:
                push(child)
    raise Refuse


def _dyadic(x):
    if x.denominator & (x.denominator - 1) or x.numerator.bit_length() > 4096:
        raise Refuse
    return x


def _product(i, j):
    return tuple(sorted((i, j)))


def _merge(a, b, scale, work):
    work.expansion(len(a))  # the dictionary copy also visits every stored term
    out = dict(a)
    for k, c in b.items():
        work.expansion(1)
        work.charge()
        value = c if scale == 1 else -c if scale == -1 else scale * c
        x = work.exact(out.get(k, _ZERO) + value)
        if x:
            out[k] = x
        else:
            out.pop(k, None)
    if len(out) > _MAX_TERMS:
        raise Refuse
    return out


def _times(a, b, work):
    out = {}
    for i, x in a.items():
        for j, y in b.items():
            work.expansion(1)
            work.charge()
            k = tuple(sorted(i + j))
            if len(k) > 2:
                raise Refuse
            v = work.exact(out.get(k, _ZERO) + x * y)
            if v:
                out[k] = v
            else:
                out.pop(k, None)
    if len(out) > _MAX_TERMS:
        raise Refuse
    return out


def _capture(expression, index, cache, work, depth=0):
    """Exact polynomial plus uncancelled majorant and a scalar amplification.

    Required witnesses use sums of scalar monomials. A product of two sums is
    conservatively refused. Constants evaluated before variables must be exact,
    normal binary64 values, so underflow cannot occur before both variables.
    This restricted grammar gives the uniform underflow bound in _Profile.
    """
    from discopt.modeling.core import BinaryOp, Constant, SumOverExpression, UnaryOp, Variable

    work.charge()
    work.expansion(1)
    if id(expression) in cache:
        return cache[id(expression)]
    work.visits += 1
    if depth > 512 or work.visits > _MAX_VISITS:
        raise Refuse
    kind = type(expression)
    if kind is Variable:
        if id(expression) not in index:
            raise Refuse
        p = {(index[id(expression)],): Q(1)}
        answer = p, p, 1, Q(1)
    elif kind is Constant:
        v = _number(expression.value)
        answer = ({(): v} if v else {}), ({(): abs(v)} if v else {}), 1, max(Q(1), abs(v))
    elif kind is UnaryOp and expression.op == "neg":
        p, a, count, amp = _capture(expression.operand, index, cache, work, depth + 1)
        work.expansion(len(p))
        answer = {k: -c for k, c in p.items()}, a, count + 1, amp
    elif kind is SumOverExpression:
        if len(expression.terms) > _MAX_TERMS:
            raise Refuse
        p, a, count, amp = {}, {}, 1, Q(1)
        for child in expression.terms:
            pp, aa, cc, ff = _capture(child, index, cache, work, depth + 1)
            p, a = _merge(p, pp, Q(1), work), _merge(a, aa, Q(1), work)
            count += cc + 2
            amp = max(amp, ff)
        answer = p, a, count, amp
    elif kind is BinaryOp:
        left = _capture(expression.left, index, cache, work, depth + 1)
        right = _capture(expression.right, index, cache, work, depth + 1)
        p, a, count, amp = left
        q, b, other_count, other_amp = right
        op = expression.op
        work.expansion(len(p) + len(q))
        if op in ("+", "-"):
            answer = (
                _merge(p, q, Q(1 if op == "+" else -1), work),
                _merge(a, b, Q(1), work),
                count + other_count + 2,
                max(amp, other_amp),
            )
        elif op == "*":
            if any(len(k) for k in p) and any(len(k) for k in q) and (len(p) != 1 or len(q) != 1):
                raise Refuse
            answer = (
                _times(p, q, work),
                _times(a, b, work),
                count + other_count + 2,
                amp * other_amp,
            )
        elif op == "/" and set(q) == {()} and q[()]:
            v = q[()]
            work.expansion(len(p) + len(a))
            answer = (
                {k: work.exact(c / v) for k, c in p.items()},
                {k: work.exact(c / abs(v)) for k, c in a.items()},
                count + other_count + 2,
                amp * max(Q(1), 1 / abs(v)),
            )
        else:
            raise Refuse
    else:
        raise Refuse
    p, a, count, amp = answer
    # Charge validation scans before doing their rational comparisons.
    work.expansion(2 * len(p) + len(a))
    if len(p) > _MAX_TERMS or len(a) > _MAX_TERMS or amp > _MAX_BOUND:
        raise Refuse
    # The threshold has numerator one. Cross-multiply exactly instead of
    # dispatching millions of Fraction rich comparisons during row capture.
    # Those extra Python frames are especially costly inside solve_model.
    if any(0 < c.numerator * _MIN_COEFFICIENT.denominator < c.denominator for c in a.values()):
        raise Refuse  # scalar AD products must stay normal before coordinates
    if not any(k for k in p):
        value = p.get((), Q(0))
        if (
            not math.isfinite(float(value))
            or Q(float(value)) != value
            or (value and abs(value) < _MIN_COEFFICIENT)
        ):
            raise Refuse
    cache[id(expression)] = answer
    work.charge(len(p) + len(a))
    return answer


class _Profile:
    """The union of the original declared and absolute row checkers."""

    def __init__(self, nodes):
        import ctypes
        import sys

        from discopt._tape_nlp_evaluator import pounce_usable, tape_backend_requested

        if sys.platform != "linux" or ctypes.CDLL(None).fegetround() != 0:
            raise Refuse
        if not tape_backend_requested() or not pounce_usable():
            raise Refuse
        tiny = math.ldexp(1.0, -1074)
        if tiny * 2 == 0 or tiny / tiny != 1 or math.ldexp(1.0, -1022) / 2 == 0:
            raise Refuse
        from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL, INT_TOL

        u = Q(1, 2**53)
        self.abs = upper(Q(ABS_TOL) / (1 - u) ** 8)
        self.brel = Q(BOUND_REL_TOL)
        self.absolute = upper(max(Q("0.0001"), Q(ABS_TOL)) / (1 - u) ** 8)
        self.integral = upper(Q(INT_TOL) + 8 * u)
        # Reverse/forward scalar AD and weighted derivative evaluations use
        # fewer than 64 operations per supported expression visit. Counting the
        # whole model (rather than a path) also covers shared compiled subtrees.
        count = 64 * (nodes + 1)
        if count * u >= Q(1, 8):
            raise Refuse
        self.gamma = upper(count * u / (1 - count * u))
        self.count = count
        # The acceptance tolerances are fixed for this profile. All selectors
        # use the same floor at zero, including their continuous aliases.
        self._negative_binary = -self.floor(0)

    def floor(self, value):
        value = _number(value)
        u = Q(1, 2**53)
        slack = (self.abs + self.brel * abs(value) + 4 * u * max(Q(1), abs(value))) / (1 - 4 * u)
        return -upper(-(value - slack))

    def negative_binary(self):
        return self._negative_binary

    def allowance(self, side, amp, count):
        # A restricted scalar monomial contains at most two coordinates.
        # No constant subexpression underflows before them. A local underflow
        # can therefore be amplified by at most ONE remaining coordinate and
        # by the captured scalar factors. eta*MAX_BINARY64 < 2^-50. This also
        # covers the weighted derivative; 64*visits counts its extra operations.
        count = 64 * (count + 1)
        u = Q(1, 2**53)
        if count * u >= Q(1, 8):
            raise Refuse
        gamma = upper(count * u / (1 - count * u))
        omega = upper(Q(count, 2**45) * amp)
        if omega > _MAX_BOUND:
            raise Refuse
        a = self.absolute + self.abs * (1 + abs(side) + omega)
        b = 2 * self.abs * (1 + gamma)
        return a + omega, b + gamma


class _Row:
    def __init__(self, terms, rhs, equality, majorant, side, amp, count, profile, work):
        self.terms, self.rhs, self.equality = terms, rhs, equality
        ratios = []
        work.expansion(len(majorant))
        for k, a in majorant.items():
            if k:
                if k not in terms or not terms[k]:
                    raise Refuse
                ratios.append(a / abs(terms[k]))
        mult = max(ratios, default=Q(1))
        constant = max(Q(0), majorant.get((), Q(0)) - mult * abs(rhs))
        a, b = profile.allowance(side, amp, count)
        self.eps = upper(a + b * constant)
        self.tau = upper(b * mult)
        if self.tau >= 1:
            raise Refuse
        self.work = work

    def band(self, scale):
        if not scale:
            raise Refuse
        return upper(self.eps / abs(scale)), self.tau

    def scaled(self, key, value=Q(1)):
        scale = value / self.terms[key]
        self.work.charge(len(self.terms))
        return {k: _dyadic(self.work.exact(c * scale)) for k, c in self.terms.items()}


class _Structure:
    def __init__(self, model, work):
        from discopt.modeling.core import Constraint, ObjectiveSense, VarType

        variables, constraints = model._variables, model._constraints
        if not 0 < len(variables) <= _MAX_VARIABLES or not 0 < len(constraints) <= _MAX_ROWS:
            raise Refuse
        if model._objective is None or model._objective.sense != ObjectiveSense.MINIMIZE:
            raise Refuse
        index = {id(v): i for i, v in enumerate(variables)}
        if len(index) != len(variables) or any(v.shape != () for v in variables):
            raise Refuse
        cache = {}
        self.target = _objective_carrier(model._objective.expression, index, work)
        _screen_bilinear_equality(constraints, work)
        self.lower = [float(v.lb) for v in variables]
        self.binary = [
            v.var_type in (VarType.INTEGER, VarType.BINARY)
            and float(v.lb) == 0
            and float(v.ub) == 1
            for v in variables
        ]
        captured = []
        for con in constraints:
            if type(con) is not Constraint or con.sense not in ("==", "<=", ">="):
                raise Refuse
            p, a, count, amp = _capture(con.body, index, cache, work)
            work.expansion(len(p) + len(a))
            p, a = dict(p), dict(a)
            side = _number(con.rhs)
            a[()] = a.get((), Q(0)) + abs(side)
            rhs = work.exact(side - p.pop((), Q(0)))
            if con.sense == ">=":
                p, rhs = {k: -c for k, c in p.items()}, -rhs
            captured.append((p, rhs, con.sense == "==", a, side, amp, count))
        if sum(len(p) + len(a) for p, _, _, a, _, _, _ in captured) > 500_000:
            raise Refuse
        self.profile = _Profile(work.visits)
        self.alias = {}
        self.alias_rows = {}
        raw_rows = [
            _Row(p, r, e, a, side, amp, count, self.profile, work)
            for p, r, e, a, side, amp, count in captured
        ]
        for row in raw_rows:
            if (
                row.equality
                and row.rhs == 0
                and len(row.terms) == 2
                and all(len(k) == 1 for k in row.terms)
            ):
                (a,), (b,) = row.terms
                if self.binary[a] != self.binary[b] and row.terms[(a,)] == -row.terms[(b,)]:
                    x, y = (b, a) if self.binary[a] else (a, b)
                    if x in self.alias:
                        raise Refuse
                    self.alias[x], self.alias_rows[x] = y, row
        # Canonicalization is tentative: aliased roots may serve only selectors.
        self.alias_roots = set(self.alias.values())
        self.distance = {i: self.profile.integral for i, b in enumerate(self.binary) if b}
        self.negative = {i: self.profile.negative_binary() for i, b in enumerate(self.binary) if b}
        upper_binary = -self.profile.floor(-1)
        if self.profile.integral >= Q(1, 2) or upper_binary >= Q(3, 2):
            raise Refuse
        for x, y in self.alias.items():
            row = self.alias_rows[x]
            ea, ta = row.band(row.terms[(x,)])
            error = upper((ea + 2 * ta * upper_binary) / (1 - ta))
            self.distance[y] = max(self.distance[y], upper(self.profile.integral + error))
            negative = upper(self.profile.negative_binary() + error)
            if math.isfinite(self.lower[x]):
                # A remote declared bound is optional here: the alias already
                # supplies a finite floor. Do not lose it to an oversized box.
                try:
                    negative = min(negative, max(Q(0), -self.profile.floor(self.lower[x])))
                except Refuse:
                    pass
            self.negative[y] = max(self.negative[y], negative)
        self.rows, self.linear_in, self.all_linear_in, self.product_in, self.products_of = (
            [],
            {},
            {},
            {},
            {},
        )
        alias_row_ids = {id(r) for r in self.alias_rows.values()}
        for original in raw_rows:
            if id(original) in alias_row_ids:
                continue
            terms = {}
            for key, c in original.terms.items():
                canonical = tuple(sorted(self.alias.get(i, i) for i in key))
                if canonical in terms:
                    raise Refuse  # no selector occurrence can disappear in a map
                terms[canonical] = c
            original.terms = terms
            self.rows.append(original)
            for key in terms:
                work.charge()
                if len(key) == 1:
                    self.all_linear_in.setdefault(key[0], []).append(original)
                    if original.equality:
                        self.linear_in.setdefault(key[0], []).append(original)
                elif len(key) == 2:
                    if key not in self.product_in:
                        self.product_in[key] = []
                        for i in set(key):
                            self.products_of.setdefault(i, []).append(key)
                    self.product_in[key].append(original)
        self.work = work

    def normalized(self, row):
        return {k: _dyadic(self.work.exact(c / row.rhs)) for k, c in row.terms.items()}

    def nonselector(self, i):
        if i in self.alias or i in self.alias_roots:
            raise Refuse

    def physical(self, i):
        self.nonselector(i)
        if not math.isfinite(self.lower[i]) or self.lower[i] < 0:
            raise Refuse

    def exact_row(self, terms, rhs=Q(1)):
        first = next(iter(terms))
        source = (
            self.linear_in.get(first[0], []) if len(first) == 1 else self.product_in.get(first, [])
        )
        matches = [
            r
            for r in source
            if r.equality
            and r.rhs
            and set(r.terms) == set(terms)
            and all(r.terms[k] * rhs == c * r.rhs for k, c in terms.items())
        ]
        return _unique(matches)


def _recognize(model, work):
    s = _Structure(model, work)
    burn, incoming = {}, set()
    for row in s.rows:
        if not row.equality or row.rhs or len(row.terms) != 3:
            continue
        linear = [k[0] for k in row.terms if len(k) == 1]
        pairs = [k for k in row.terms if len(k) == 2 and k[0] != k[1]]
        if len(linear) != 2 or len(pairs) != 1:
            continue
        pair = pairs[0]
        source = [i for i in linear if i in pair]
        if len(source) != 1:
            continue
        start = source[0]
        sink = next(i for i in linear if i != start)
        flux = next(i for i in pair if i != start)
        p = row.scaled((sink,))
        if p[(start,)] != -1 or p[pair] <= 0:
            continue
        if start in burn or sink in incoming:
            raise Refuse
        burn[start] = (sink, flux, p[pair], row)
        incoming.add(sink)
    heads = sorted(set(burn) - incoming)
    if len(heads) < 2:
        raise Refuse
    chains = []
    for start in heads:
        chain = [start]
        while chain[-1] in burn:
            work.charge()
            chain.append(burn[chain[-1]][0])
            if len(chain) > len(s.lower):
                raise Refuse
        chains.append(chain)
    n, nt = len(chains), len(chains[0])
    if any(len(c) != nt for c in chains) or len(burn) != n * (nt - 1):
        raise Refuse
    states = [[c[t] for c in chains] for t in range(nt)]
    flat = [i for c in chains for i in c]
    if len(set(flat)) != len(flat):
        raise Refuse
    if s.target in flat:
        raise Refuse
    claimed = {i: "fuel" for i in flat}
    claimed[s.target] = "lambda"
    flux, peaks, cap, weights, norm = [], [], [], [], []
    for t in range(nt):
        phi, rows, limits = [], [], []
        for i, k in enumerate(states[t]):
            found = []
            for pair in s.products_of.get(k, []):
                if pair[0] == pair[1]:
                    continue
                for row in s.product_in[pair]:
                    if not row.equality and len(row.terms) == 1 and row.terms[pair] > 0:
                        found.append(
                            (
                                next(x for x in pair if x != k),
                                row,
                                _dyadic(row.rhs / row.terms[pair]),
                            )
                        )
            p, r, c = _unique(found)
            if p in claimed or c < 0:
                raise Refuse
            claimed[p] = "flux"
            s.physical(k)
            s.physical(p)
            if t < nt - 1 and burn[k][1] != p:
                raise Refuse
            phi.append(p)
            rows.append(r)
            limits.append(c)
        pairs = [_product(k, p) for k, p in zip(states[t], phi)]
        matches = [
            r
            for r in s.product_in.get(pairs[0], [])
            if r.equality and r.rhs and set(r.terms) == set(pairs)
        ]
        r = _unique(matches)
        p = s.normalized(r)
        v = [p[k] for k in pairs]
        if any(x <= 0 for x in v):
            raise Refuse
        flux.append(phi)
        peaks.append(rows)
        cap.append(limits)
        weights.append(v)
        norm.append(r)
    s.physical(s.target)
    pairs = {_product(k, p): i for i, (k, p) in enumerate(zip(states[-1], flux[-1]))}
    eigen, matrix = [], []
    for i, p in enumerate(flux[-1]):
        key = _product(s.target, p)
        matches = [
            r
            for r in s.product_in.get(key, [])
            if r.equality and not r.rhs and all(k == key or k in pairs for k in r.terms)
        ]
        r = _unique(matches)
        coeff = r.scaled(key, Q(-1))
        g = {pairs[k]: c for k, c in coeff.items() if k != key}
        if any(x < 0 for x in g.values()):
            raise Refuse
        eigen.append(r)
        matrix.append(g)
    reload, selectors, node_rows, fresh_selectors = [], [], [], []
    fresh = None
    kinds = set()
    assignments = []
    amount_rows = []
    donor_nodes = set()
    fresh_counts = []
    terminals = {k: i for i, k in enumerate(states[-1])}
    for i, chain in enumerate(chains):
        start = chain[0]
        found = []
        for r in s.linear_in.get(start, []):
            if r.rhs or len(r.terms) < 2:
                continue
            p = r.scaled((start,))
            if any(c >= 0 for k, c in p.items() if k != (start,)):
                continue
            if not any(len(k) == 1 and s.binary[k[0]] for k in p if k != (start,)):
                continue
            if any(len(k) == 2 and sum(s.binary[v] for v in k) != 1 for k in p):
                continue
            found.append((r, p))
        r, p = _unique(found)
        rest = {k: -c for k, c in p.items() if k != (start,)}
        fr = [(k[0], c) for k, c in rest.items() if len(k) == 1 and s.binary[k[0]]]
        if not fr or len(set(c for _, c in fr)) != 1:
            raise Refuse
        value = fr[0][1]
        if value <= 0 or (fresh is not None and fresh != value):
            raise Refuse
        fresh_counts.append(len(fr))
        fresh = value
        ys = [v for v, _ in fr]
        old = {k: c for k, c in rest.items() if not (len(k) == 1 and s.binary[k[0]])}
        own = {}
        amounts = []
        if all(len(k) == 2 for k in old):
            for pair, c in old.items():
                if c != 1:
                    raise Refuse
                y = _unique([v for v in pair if s.binary[v]])
                other = next(v for v in pair if v != y)
                if y in ys or y in own:
                    raise Refuse
                own[y] = other
            ys += list(own)
            kind = (2 if all(v in terminals for v in own.values()) else 1) if own else 0
            if kind == 2:
                donor_nodes.update(terminals[v] for v in own.values())
        elif all(len(k) == 1 for k in old):
            kind = 3
            if len(fr) != 1:
                raise Refuse
            for (z,), c in old.items():
                if c != 1:
                    raise Refuse
                s.physical(z)
                found = []
                for rr in s.all_linear_in.get(z, []):
                    if (
                        rr.equality
                        or rr.rhs
                        or len(rr.terms) != 2
                        or (z,) not in rr.terms
                        or rr.terms[(z,)] <= 0
                    ):
                        continue
                    other = next(k for k in rr.terms if k != (z,))
                    if (
                        len(other) == 1
                        and s.binary[other[0]]
                        and -rr.terms[other] / rr.terms[(z,)] == fresh
                    ):
                        found.append((other[0], z, rr))
                y, z, rr = _unique(found)
                if y in ys:
                    raise Refuse
                ys.append(y)
                amounts.append((y, z, rr))
        else:
            raise Refuse
        if len(ys) != len(set(ys)) or any(y in claimed for y in ys):
            raise Refuse
        for y in ys:
            claimed[y] = "selector"
        node = s.exact_row({(y,): Q(1) for y in ys})
        (kinds.add(kind) if kind else None)
        reload.append(r)
        selectors.append(ys)
        node_rows.append(node)
        fresh_selectors.append(fr[0][0])
        assignments.append(own)
        amount_rows.append(amounts)
    kind = _unique(list(kinds)) if kinds else 3
    averages = {}
    avg_selectors = {}
    depth = 1
    selector_rows = list(node_rows)
    if kind == 3 and any(count != 1 for count in fresh_counts):
        raise Refuse
    if kind == 1:
        owner = {y: i for i, ys in enumerate(selectors) for y in ys}
        role = {y: assignments[i].get(y) for i, ys in enumerate(selectors) for y in ys}
        groups = []
        group_of = {}
        types = []
        for r in s.rows:
            if (
                not r.equality
                or not r.rhs
                or len(r.terms) != n
                or not all(len(k) == 1 and k[0] in owner for k in r.terms)
            ):
                continue
            ys = [k[0] for k in r.terms]
            if len({owner[y] for y in ys}) != n or len({role[y] for y in ys}) != 1:
                continue
            pp = s.normalized(r)
            if any(pp[(y,)] != weights[-1][owner[y]] for y in ys):
                continue
            if any(y in group_of for y in ys):
                raise Refuse
            by_node = sorted(ys, key=owner.__getitem__)
            for y in ys:
                group_of[y] = len(groups)
            groups.append(by_node)
            types.append(role[ys[0]])
            selector_rows.append(r)
        if len(group_of) != len(owner) or len([x for x in types if x is not None]) != len(
            set(x for x in types if x is not None)
        ):
            raise Refuse
        pred = {}
        for group, kappa in enumerate(types):
            if kappa is None:
                continue
            s.nonselector(kappa)
            if kappa in claimed:
                raise Refuse
            claimed[kappa] = "average"
            matches = []
            for r in s.linear_in.get(kappa, []):
                if r.rhs or len(r.terms) != n + 1:
                    continue
                pp = r.scaled((kappa,))
                sources = []
                seen = set()
                good = True
                for key, c in pp.items():
                    if key == (kappa,):
                        continue
                    if len(key) != 2:
                        good = False
                        break
                    yy = [v for v in key if v in owner]
                    if len(yy) != 1:
                        good = False
                        break
                    y = yy[0]
                    z = next(v for v in key if v != y)
                    ii = owner[y]
                    if terminals.get(z) != ii or ii in seen or c != -weights[-1][ii]:
                        good = False
                        break
                    seen.add(ii)
                    sources.append(group_of[y])
                if good and len(set(sources)) == 1:
                    matches.append((r, sources[0]))
            r, source = _unique(matches)
            averages[kappa] = r
            avg_selectors[kappa] = groups[source]
            pred[group] = source
        for group in pred:
            seen = set()
            d = 1
            while group in pred:
                if group in seen:
                    raise Refuse
                seen.add(group)
                group = pred[group]
                d += 1
                work.charge()
            depth = max(depth, d)
    data = SimpleNamespace(
        n=n,
        nt=nt,
        target=s.target,
        lower=s.lower,
        chains=chains,
        flux=flux,
        weights=weights,
        norm=norm,
        peaks=peaks,
        cap=cap,
        eigen=eigen,
        matrix=matrix,
        rates=[[burn[c[t]][2] for c in chains] for t in range(nt - 1)],
        burns=[[burn[c[t]][3] for c in chains] for t in range(nt - 1)],
        fresh=fresh,
        kind=kind,
        reload=reload,
        selectors=selectors,
        node_rows=node_rows,
        selector_rows=selector_rows,
        fresh_selectors=fresh_selectors,
        amount_rows=amount_rows,
        distance=s.distance,
        negative=s.negative,
        averages=averages,
        average_selectors=avg_selectors,
        depth=depth,
        donors=donor_nodes,
    )
    return s.target, publication(data, s.profile, work)


def eigenvalue_bound(model, deadline):
    """Return a containing original-variable upper bound, or leave the model alone."""
    work = _Work(deadline)
    try:
        target, (bound, detail) = _recognize(model, work)
        if bound < 0 or bound > _MAX_BOUND:
            return None
        # The solve entry cannot publish or install a bound below this box.
        # Without a usable proposal there is no admitted work to charge.
        if float(upper(bound)) < float(model._variables[target].lb):
            return None
        return target, float(upper(bound))
    except (
        Refuse,
        ZeroDivisionError,
        OverflowError,
        ValueError,
        TypeError,
        RecursionError,
        MemoryError,
    ):
        return None


def retain_bound(result, bound):
    """Keep an independently proved root bound after a budgeted solve exit.

    An invalid number from the solver is not compared as if it were a proof.
    The certificate supplies neither an incumbent nor a closed gap.
    """
    if result.status not in ("time_limit", "node_limit", "feasible", "unknown"):
        return False
    if not math.isfinite(bound):
        return False
    objective = result.objective
    if objective is not None and (not math.isfinite(objective) or objective < bound):
        return False
    previous = result.bound
    if (
        result.bound_valid
        and previous is not None
        and math.isfinite(previous)
        and previous >= bound
    ):
        return False
    from discopt.solvers._gap import reported_gap
    from discopt.solvers._publication import record_feature_bound

    result._set_bound(bound, valid=True, source="root_relaxation")
    record_feature_bound("nuclear-root-bounds", bound)
    result.root_bound = bound
    result.gap = result.root_gap = reported_gap(objective, bound)
    result.gap_certified = False
    return True
