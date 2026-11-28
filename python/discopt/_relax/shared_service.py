"""Exclusive shared-service perspective cuts, owned by one outer solve.

Discovery proves identities on stored binary64 data using exact rationals.
LPs choose references only: neither their status nor their objective is a bound.
"""
from __future__ import annotations

from contextlib import contextmanager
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
MAX_REFERENCE_LPS = 8
MAX_REFERENCE_ITERATIONS = 1000

class PreparedRows(list):
    """Rows and whether discovery matched, including qualification refusals."""
    def __init__(self, rows=(), *, matched=False, seconds=0.0):
        super().__init__(rows)
        self.matched = matched
        self.seconds = seconds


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


def _nonlinear_shape(expr, budget):
    """Node types only: look for scalar column interactions before rationals."""
    stack=[expr]; nonlinear=False;columns=set()
    while stack:
        e=stack.pop();budget[0]+=1
        if budget[0]>100000:raise Budget()
        if type(e) is Variable:columns.add(id(e))
        if nonlinear and len(columns)>3:return None
        if type(e) is BinaryOp:
            if e.op in ('*','/'):
                # Constant scaling does not make an affine row a candidate.
                if type(e.left) is not Constant and type(e.right) is not Constant:
                    nonlinear=True
            elif e.op=='**':
                if type(e.right) is not Constant or e.right.value.shape!=():return None
                value=float(e.right.value)
                if not math.isfinite(value):return None
                if value!=1:nonlinear=True
            stack.extend((e.left,e.right))
        elif type(e) is UnaryOp:stack.append(e.operand)
        elif type(e) is SumOverExpression:stack.extend(e.terms)
    return (True if 2<=len(columns)<=3 else None) if nonlinear else False


def _discover(model):
    vs=model._variables
    if model._parameters or any(v.shape!=() for v in vs):return [],[],None
    binary={j for j,v in enumerate(vs) if v.var_type in (VarType.BINARY,VarType.INTEGER)
            and 0<=float(v.lb)<=float(v.ub)<=1}
    if len(binary)<2:return [],[],None
    continuous={j for j,v in enumerate(vs) if v.var_type==VarType.CONTINUOUS}
    nonneg={j for j,v in enumerate(vs) if float(v.lb)>=0}
    parser=Parser(model);candidates=[];linear=[];affine=[];potential=[]
    try:
        budget=[0]
        for con in model._constraints:
            if type(con) is not Constraint or con.rhs!=0:continue
            shape=_nonlinear_shape(con.body,budget)
            if shape is not None:(candidates if shape else linear).append(con)
        for con in candidates:
            try:p,d=parser.expression(con.body)
            except Budget:raise
            except Decline:continue
            sense=getattr(con.sense,'value',con.sense)
            for sign in ((1,-1) if sense=='==' else (1,) if sense=='<=' else (-1,) if sense=='>=' else ()):
                row={k:sign*a for k,a in p.items() if a}
                for pair,q in row.items():
                    if len(pair)!=2 or pair[0]==pair[1] or q<=0:continue
                    for service,load in (pair,pair[::-1]):
                        if service not in nonneg or service not in continuous or load not in nonneg or load not in continuous:continue
                        ys={j for mon in row for j in mon if j in binary}
                        for y in sorted(ys) if ys else [None]:
                            active={}
                            for mon,a in row.items():
                                key=tuple(j for j in mon if j!=y);active[key]=active.get(key,Q(0))+a
                            active={k:a for k,a in active.items() if a}
                            c=active.get((load,),0);al=-active.get((service,),0)
                            if c>0 and al>0 and active=={tuple(sorted(pair)):q,(load,):c,(service,):-al}:
                                potential.append((service,load,y,c/q,al/q,(row,d,con,sign,q)))
        if not potential:return [],[],None
        # Only capacity candidates pay for exact affine-premise decoding.
        links={};packing=[]
        for con in linear:
            parser.charge()
            try:p,d=parser.expression(con.body)
            except Budget:raise
            except Decline:continue
            if d!={():Q(1)} or any(len(k)>1 for k in p):continue
            sense=getattr(con.sense,'value',con.sense)
            for sign in ((1,-1) if sense=='==' else (1,) if sense=='<=' else (-1,) if sense=='>=' else ()):
                row={k:sign*a for k,a in p.items() if a};affine.append((row,sense=='=='))
                terms={k[0]:a for k,a in row.items() if k}
                if len(terms)==2 and row.get((),0)>=0:
                    for t,a in terms.items():
                        y=next(j for j in terms if j!=t)
                        if t in nonneg and t in continuous and a>0 and y in binary and terms[y]<0:
                            links.setdefault((t,y),(row,con,sign))
                if terms and all(j in nonneg and a>0 for j,a in terms.items()):packing.append((row,con,sign))
        modes=[];capacities={}
        for service,load,y,c,alpha,source in potential:
            for t,z in links:
                parser.charge()
                if load==t and (y is None or y==z):
                    m=Mode(service,load,z,c,alpha)
                    if m not in capacities:modes.append(m);capacities[m]=source
                    if len(modes)>4096:raise Budget()
        groups=[];seen=set();packs={}
        for service in sorted({m.service for m in modes}):
            for source in packing:
                row,_,_=source;terms={k[0]:a for k,a in row.items() if k};side=-row.get((),Q(0))
                parser.charge(len(modes))
                eligible=[m for m in modes if m.service==service and m.indicator in terms and terms[m.indicator]>=side]
                for a in sorted({terms[m.indicator] for m in eligible}):
                    group=tuple(m for m in eligible if terms[m.indicator]==a)
                    roles={m.load for m in group}|{m.indicator for m in group}
                    if len(group)>=2 and len(roles)==2*len(group) and service not in roles and group not in seen:
                        seen.add(group);groups.append(group);packs[group]=source
        return groups,affine,(capacities,links,packs)
    except Budget:return [],[],None


def discover(model):
    groups,affine,_=_discover(model)
    return groups,affine


def reference(t, y, alpha):
    if not all(map(math.isfinite, (t, y, alpha))) or y <= 1e-9:
        return 1.0
    tau = min(max(t / y, 0.0), alpha * (1 - 1 / 128))
    if tau >= alpha:
        return 128.0
    return min(128.0, max(1.0, alpha / (alpha - tau)))


def coefficients(group, anchors):
    """Round the final merged row outward; service stays exactly -1/2."""
    exact = {}
    for m, anchor in zip(group, anchors):
        k = Q(float(anchor))
        a = m.c / m.alpha * k * k / 2
        b = m.c * (k - 1) ** 2 / 2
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
    out[group[0].service] = -0.5
    return out


@contextmanager
def unlifted_attempt(rows):
    """Refuse a rewrite after model ownership has restored the source problem."""
    from discopt._feature_markers import feature_marker
    from discopt.solvers import _publication

    started = time.perf_counter()
    feature_marker("shared-service-perspective", applicable=True, acted=False, seconds=rows.seconds)
    try:
        with _publication.require_unlifted_rows() as guard:
            yield
    except _publication.LiftedRowsRefused as exc:
        if exc.guard is not guard:
            raise
        feature_marker(
            "shared-service-perspective", applicable=True, acted=False,
            seconds=time.perf_counter() - started,
        )
    else:
        feature_marker("shared-service-perspective", applicable=True, acted=True, seconds=0.0)


def _will_recentre(model):
    from discopt.modeling import _recentre

    if not _recentre.recentre_enabled():
        return False
    try:
        ratio = _recentre.recentre_ratio()
    except ValueError:
        return True
    return bool(_recentre.plan_shifts(model, ratio))


def prepare(model, rounds=MAX_ROUNDS):
    """Compute <=128 cuts privately, then return source constraints for this solve."""
    from discopt._feature_markers import feature_marker

    start = time.perf_counter()
    groups, affine, proof = _discover(model)
    if not groups:
        feature_marker('shared-service-perspective', applicable=False, acted=False, seconds=time.perf_counter()-start)
        return PreparedRows()
    from discopt.solvers._publication import is_lifted, recentred

    if is_lifted() or recentred(model) or _will_recentre(model):
        feature_marker("shared-service-perspective", applicable=True, acted=False, seconds=time.perf_counter()-start)
        return PreparedRows(matched=True)
    from discopt._relax.shared_service_tolerance import qualify, Refuse
    qualified={};certificate_work=[0]
    for group in groups[:MAX_ROWS//len(SEEDS)]:
        try:qualified[group]=qualify(model,group,proof[0],proof[1],proof[2][group],certificate_work)
        except (Refuse, OverflowError, ValueError, KeyError):continue
    groups=list(qualified)
    cuts, seen = [], set()
    def certified(group, anchors):
        row=coefficients(group,anchors)
        errors,ds,dy=qualified[group]
        side=ds/2
        exact={}
        for m,k in zip(group,anchors):
            a=m.c/m.alpha*Q(float(k))**2/2;b=m.c*(Q(float(k))-1)**2/2
            off,active,dt,_=errors[m]
            side+=a*(off+active)+b*dy
            exact[m.load]=exact.get(m.load,Q(0))+a
            exact[m.indicator]=exact.get(m.indicator,Q(0))-b
        for j,a in exact.items():
            margin=dy if any(m.indicator==j for m in group) else max(e[2] for m,e in errors.items() if m.load==j)
            side+=(a-Q(row[j]))*margin
        # On the only box where the row can be positive, also pay for its
        # own dot-product evaluation. Beyond twice that radius its negative
        # service term dominates the binary64 forward-error bound.
        radius=2*sum(Q(row[m.load])*errors[m][3]+abs(Q(row[m.indicator]))*dy for m in group)+ds
        magnitude=2*max(Q(0),radius)+1+side
        for m in group:
            magnitude+=abs(Q(row[m.load]))*max(errors[m][3],errors[m][2])+abs(Q(row[m.indicator]))*(1+dy)
        n=2*len(row)+4;gamma=Q(n)*Q(2)**-52/(1-Q(n)*Q(2)**-52)
        side+=2*gamma*magnitude+2*Q(n)*Q(2)**-1074
        value=float(side)
        if not math.isfinite(value) or value>1e12:raise Decline()
        if Q(value)<side:value=math.nextafter(value,math.inf)
        return row,value
    def store(item):
        row,side=item
        key = (tuple(sorted(row.items())),side)
        if key in seen or len(cuts) >= MAX_ROWS:
            return False
        seen.add(key)
        cuts.append((row,side))
        return True
    for k in SEEDS:
        for group in groups:
            try:
                store(certified(group, [k] * len(group)))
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
            iterations=MAX_REFERENCE_ITERATIONS
            for _ in range(min(MAX_REFERENCE_LPS,max(0,min(rounds,MAX_ROUNDS)-1))):
                if len(cuts) >= MAX_ROWS or iterations<=0:
                    break
                rows = base + list(cuts)
                ii, jj, aa = [], [], []
                for i, (r, _) in enumerate(rows):
                    for j, a in r.items():
                        ii.append(i); jj.append(j); aa.append(a)
                A = csr_matrix((aa, (ii, jj)), shape=(len(rows), n))
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='Unrecognized options detected', category=OptimizeWarning)
                    res = linprog(c, A_ub=A, b_ub=[b for _, b in rows], bounds=bounds,
                                  method='highs-ds', options={'maxiter': iterations, 'parallel': False})
                iterations-=min(iterations,max(1,int(getattr(res,"nit",iterations))))
                if not res.success or res.x is None or not np.all(np.isfinite(res.x)):
                    break
                added = False
                for group in groups:
                    try:
                        row,side = certified(group, [reference(res.x[m.load], res.x[m.indicator], float(m.alpha)) for m in group])
                    except (Decline, OverflowError):
                        continue
                    products = [Q(a) * Q(float(res.x[j])) for j, a in row.items()]
                    activity = sum(products, Q(0))
                    # A conservative enclosure of Discopt's relative row tolerance;
                    # exact residuals leave a positive but tolerance-sized miss alone.
                    tol = Q(2e-4) * max(Q(1), sum(map(abs, products), Q(0)))
                    if activity > Q(side)+tol:
                        added |= store((row,side))
                if not added:
                    break
    result = []
    for row,side in cuts:
        body = sum(a * model._variables[j] for j, a in row.items() if a)
        result.append(Constraint(body-side, '<=', 0.0))
    seconds = time.perf_counter() - start
    if not result:
        feature_marker("shared-service-perspective", applicable=True, acted=False, seconds=seconds)
    return PreparedRows(result, matched=True, seconds=seconds)
