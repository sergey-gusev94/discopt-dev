"""Exclusive shared-service perspective cuts, owned by one outer solve.

Discovery proves identities on stored binary64 data using exact rationals.
LPs choose references only: neither their status nor their objective is a bound.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
import math
import sys
import time
import warnings

from discopt.modeling.core import (
    BinaryOp, Constant, Constraint, ObjectiveSense, SumOverExpression,
    UnaryOp, Variable, VarType,
)

SEEDS = (1, 2, 4, 8, 16, 32, 64, 128)
MAX_ROWS = 128
MAX_ROUNDS = 16


class Decline(Exception):
    """Unsupported source expression, with no authority to change the model."""


class Budget(Decline):
    pass


@dataclass(frozen=True)
class Mode:
    service: int
    load: int
    indicator: int
    c: Q
    alpha: Q


class Parser:
    def __init__(self, model):
        self.variables = model._variables
        self.columns = {id(v): j for j, v in enumerate(self.variables)}
        self.visits = self.operations = 0

    def charge(self, count=1):
        self.operations += count
        if self.operations > 200000:
            raise Budget()

    def clean(self, p):
        self.charge(len(p))
        p = {k: v for k, v in p.items() if v}
        if len(p) > 4096 or (len(p) > 32 and any(len(k) > 1 for k in p)) or any(len(k) > 2 for k in p):
            raise Decline()
        if any(max(v.numerator.bit_length(), v.denominator.bit_length()) > 2048 for v in p.values()):
            raise Budget()
        return p

    def add(self, p, q):
        out = p.copy()
        for k, v in q.items():
            out[k] = out.get(k, Q(0)) + v
        return self.clean(out)

    def mul(self, p, q):
        self.charge(len(p) * len(q))
        out = {}
        for k, v in p.items():
            for l, w in q.items():
                key = tuple(sorted(k + l))
                out[key] = out.get(key, Q(0)) + v * w
        return self.clean(out)

    def positive(self, p):
        # A positive constant plus nonnegative affine contributions.
        return (p.get((), 0) > 0 and all(
            len(k) == 1 and a > 0 and float(self.variables[k[0]].lb) >= 0
            for k, a in p.items() if k))

    def expression(self, e, depth=0):
        self.visits += 1
        if self.visits > 100000:
            raise Budget()
        if depth > 512:
            raise Decline()
        if type(e) is Variable and id(e) in self.columns:
            return {(self.columns[id(e)],): Q(1)}, {(): Q(1)}
        if type(e) is Constant and e.value.shape == () and math.isfinite(float(e.value)):
            return {(): Q(float(e.value))}, {(): Q(1)}
        if type(e) is UnaryOp and e.op == 'neg':
            p, d = self.expression(e.operand, depth + 1)
            return {k: -a for k, a in p.items()}, d
        if type(e) is SumOverExpression:
            p, d = {}, {(): Q(1)}
            for child in e.terms:
                q, f = self.expression(child, depth + 1)
                p, d = self.add(self.mul(p, f), self.mul(q, d)), self.mul(d, f)
            return p, d
        if type(e) is not BinaryOp:
            raise Decline()
        p, d = self.expression(e.left, depth + 1)
        q, f = self.expression(e.right, depth + 1)
        if e.op in ('+', '-'):
            if e.op == '-':
                q = {k: -a for k, a in q.items()}
            return self.add(self.mul(p, f), self.mul(q, d)), self.mul(d, f)
        if e.op == '*':
            return self.mul(p, q), self.mul(d, f)
        if e.op == '/' and self.positive(q):
            return self.mul(p, f), self.mul(d, q)
        if e.op == '**' and f == {(): Q(1)} and q == {(): Q(2)}:
            return self.mul(p, p), self.mul(d, d)
        if e.op == '**' and f == {(): Q(1)} and q == {(): Q(-1)} and self.positive(p):
            return d, p
        raise Decline()


def discover(model):
    """Return groups and exactly decoded affine rows; never approximate a premise."""
    vs = model._variables
    if model._parameters or any(v.shape != () for v in vs):
        return [], []
    binary = {j for j, v in enumerate(vs) if v.var_type in (VarType.BINARY, VarType.INTEGER)
              and 0 <= float(v.lb) <= float(v.ub) <= 1}
    if len(binary) < 2:
        return [], []
    nonneg = {j for j, v in enumerate(vs) if float(v.lb) >= 0}
    parser = Parser(model)
    affine, nonlinear = [], []
    try:
        for con in model._constraints:
            parser.charge()
            if type(con) is not Constraint or con.rhs != 0:
                continue
            try:
                p, d = parser.expression(con.body)
            except Budget:
                raise
            except Decline:
                continue
            sense = getattr(con.sense, 'value', con.sense)
            for sign in ((1, -1) if sense == '==' else (1,) if sense == '<=' else (-1,) if sense == '>=' else ()):
                row = {k: sign * a for k, a in p.items() if a}
                # Affine premises must have a constant denominator.
                if all(len(k) <= 1 for k in row) and d == {(): Q(1)}:
                    affine.append((row, sense == '=='))
                elif any(len(k) == 2 for k in row):
                    nonlinear.append(row)
        gates = {}
        packing = []
        for row, _ in affine:
            terms = {k[0]: a for k, a in row.items() if k}
            if len(terms) == 2 and row.get((), 0) >= 0:
                for t, a in terms.items():
                    y = next(j for j in terms if j != t)
                    if t in nonneg and t not in binary and a > 0 and y in binary and terms[y] < 0:
                        gates.setdefault(t, set()).add(y)
            if terms and all(j in nonneg and a > 0 for j, a in terms.items()):
                packing.append((terms, -row.get((), Q(0))))
        modes = []
        for p in nonlinear:
            for pair, q in p.items():
                if len(pair) != 2 or pair[0] == pair[1] or q <= 0:
                    continue
                for s, t in (pair, pair[::-1]):
                    if s not in nonneg or s in binary or t not in gates:
                        continue
                    for y in sorted(gates[t]):
                        parser.charge(len(p))
                        active = {}
                        for mon, a in p.items():
                            key = tuple(j for j in mon if j != y)
                            active[key] = active.get(key, Q(0)) + a
                        active = {k: a for k, a in active.items() if a}
                        c, al = active.get((t,), 0), -active.get((s,), 0)
                        if c > 0 and al > 0 and active == {tuple(sorted((s, t))): q, (t,): c, (s,): -al}:
                            modes.append(Mode(s, t, y, c / q, al / q))
                            if len(modes) > 4096:
                                raise Budget()
        groups = []
        seen = set()
        for s in sorted({m.service for m in modes}):
            for terms, side in packing:
                parser.charge(len(modes))
                eligible = [m for m in modes if m.service == s and m.indicator in terms
                            and terms[m.indicator] >= side]
                # Conservative equal-coefficient packing premise; a subset is safe.
                for a in sorted({terms[m.indicator] for m in eligible}):
                    group = tuple(dict.fromkeys(m for m in eligible if terms[m.indicator] == a))
                    ys = [m.indicator for m in group]
                    if len(group) >= 2 and len(set(ys)) == len(ys) and group not in seen:
                        seen.add(group)
                        groups.append(group)
        return groups, affine
    except Budget:
        return [], []


def reference(t, y, alpha):
    if not all(map(math.isfinite, (t, y, alpha))) or y <= 1e-9:
        return 1.0
    tau = min(max(t / y, 0.0), alpha * (1 - 1 / 128))
    if tau >= alpha:
        return 128.0
    return min(128.0, max(1.0, alpha / (alpha - tau)))


def coefficients(group, anchors):
    """Round the final merged row outward; service stays exactly -1."""
    exact = {}
    for m, anchor in zip(group, anchors):
        k = Q(float(anchor))
        a = m.c / m.alpha * k * k
        b = m.c * (k - 1) ** 2
        exact[m.load] = exact.get(m.load, Q(0)) + a
        exact[m.indicator] = exact.get(m.indicator, Q(0)) - b
    if group[0].service in exact:
        raise Decline()
    out = {}
    for j, a in exact.items():
        value = float(a)
        if not math.isfinite(value) or abs(value) > 1e12:
            raise Decline()
        if Q(value) > a:
            value = math.nextafter(value, -math.inf)
        out[j] = value
    out[group[0].service] = -1.0
    return out


def prepare(model, seconds=5.0):
    """Compute <=128 cuts privately, then return source constraints for this solve."""
    start = time.perf_counter()
    groups, affine = discover(model)
    cuts, seen = [], set()
    def store(row):
        key = tuple(sorted(row.items()))
        if key in seen or len(cuts) >= MAX_ROWS:
            return False
        seen.add(key)
        cuts.append(row)
        return True
    for k in SEEDS:
        for group in groups:
            try:
                store(coefficients(group, [k] * len(group)))
            except (Decline, OverflowError):
                continue
    # The LP is a reference generator only. Unsupported objectives retain seeds.
    if groups and len(cuts) < MAX_ROWS and model._objective is not None:
        parser = Parser(model)
        try:
            obj, den = parser.expression(model._objective.expression)
        except Decline:
            obj, den = {}, {}
        if den == {(): Q(1)} and all(len(k) <= 1 for k in obj):
            import numpy as np
            from scipy.optimize import linprog, OptimizeWarning
            from scipy.sparse import csr_matrix
            n = len(model._variables)
            c = np.zeros(n)
            sign = -1 if model._objective.sense == ObjectiveSense.MAXIMIZE else 1
            for key, a in obj.items():
                if key:
                    c[key[0]] = sign * float(a)
            base = [({k[0]: float(a) for k, a in p.items() if k}, float(-p.get((), 0))) for p, _ in affine]
            bounds = [(float(v.lb), float(v.ub)) for v in model._variables]
            # Seed is round 1; <=15 independent batches, with a final resolve unnecessary
            # here because no LP objective or solution is returned to the solver.
            for _ in range(MAX_ROUNDS - 1):
                remaining = seconds - (time.perf_counter() - start)
                if remaining <= 0 or len(cuts) >= MAX_ROWS:
                    break
                rows = base + [(r, 0.0) for r in cuts]
                ii, jj, aa = [], [], []
                for i, (r, _) in enumerate(rows):
                    for j, a in r.items():
                        ii.append(i); jj.append(j); aa.append(a)
                A = csr_matrix((aa, (ii, jj)), shape=(len(rows), n))
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='Unrecognized options detected', category=OptimizeWarning)
                    res = linprog(c, A_ub=A, b_ub=[b for _, b in rows], bounds=bounds,
                                  method='highs-ds', options={'time_limit': min(5.0, remaining), 'parallel': False})
                if not res.success or res.x is None or not np.all(np.isfinite(res.x)):
                    break
                added = False
                for group in groups:
                    try:
                        row = coefficients(group, [reference(res.x[m.load], res.x[m.indicator], float(m.alpha)) for m in group])
                    except (Decline, OverflowError):
                        continue
                    products = [Q(a) * Q(float(res.x[j])) for j, a in row.items()]
                    activity = sum(products, Q(0))
                    # A conservative enclosure of Discopt's relative row tolerance;
                    # exact residuals leave a positive but tolerance-sized miss alone.
                    tol = Q(2e-4) * max(Q(1), sum(map(abs, products), Q(0)))
                    if activity > tol:
                        added |= store(row)
                if not added:
                    break
    result = []
    for row in cuts:
        body = sum(a * model._variables[j] for j, a in row.items() if a)
        result.append(Constraint(body, '<=', 0.0))
    print(f'[feature] name=shared-service-perspective applicable={int(bool(groups))} acted={int(bool(result))} seconds={time.perf_counter()-start:.6f}', file=sys.stderr)
    return result
