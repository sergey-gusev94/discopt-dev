"""Paid station-pattern bounds. No native fixing or unpaid publication.

Default off until the code and corpus decision panels pass.
The import-time snapshot selects the optional LP/proposal backends. Exact
supports and their complete search frontiers are the only bound authority.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as Q
import functools
import inspect
import math
import sys
import time
import warnings

from discopt.modeling.core import (Constraint, ObjectiveSense, VarType, Variable, Constant,
                                  UnaryOp, BinaryOp, SumOverExpression)
from discopt._relax.shared_service import Parser, _discover, Decline
from discopt._relax.shared_service_tolerance import (
    Interval, expression, tolerance, outward, Refuse, U as UNIT, TINY,
)
from discopt.validation.feasibility import ABS_TOL, INT_TOL, BOUND_REL_TOL, INTERNAL_ROW_ABS_TOL

from discopt._relax.shared_service_entry import AVAILABLE, load_backends


def _linprog(*args, **kwargs):
    return load_backends()[0](*args, **kwargs)


def _csc_matrix(*args, **kwargs):
    return load_backends()[1](*args, **kwargs)


def _propose(*args, **kwargs):
    return load_backends()[2](*args, **kwargs)


def _price(*args, **kwargs):
    return load_backends()[3](*args, **kwargs)


def require(ok, reason):
    if not ok:
        raise Refuse(reason)


def pair(a, b):
    return tuple(sorted((a, b)))


@dataclass
class Mode:
    t: int
    y: int
    K: Q
    b: Q
    c: Q
    alpha: Q
    M: Q
    upper: Q
    source: tuple
    link: tuple
    R: Q = Q(0)


@dataclass
class Station:
    s: int
    F: Q
    lo: Q
    hi: float
    z: list
    d: list
    a: list
    modes: list
    load: tuple
    packing: tuple
    ds: Q = Q(0)
    omega: Q = Q(0)


class SetupWork:
    def __init__(self, end, limit=2000000):
        self.end, self.limit, self.used = end, limit, 0

    def charge(self, count=1):
        require(0 <= count <= self.limit-self.used, 'setup budget')
        self.used += count
        require(time.perf_counter() < self.end, 'deadline')


def capture(model, work=None):
    """Capacity-first recognition followed by complete row/column ownership."""
    from discopt.validation.feasibility import has_declared_logic
    require(not has_declared_logic(model), "declared logic")
    vs = model._variables
    parser = Parser(model, work)
    require(model._objective is not None and model._objective.sense == ObjectiveSense.MINIMIZE,
            'objective sense')
    require(not model._parameters and not model._builder_linear_blocks and
            all(v.shape == () for v in parser.iter_variables()), 'source layout')
    groups, _, proof = _discover(model, parser=parser)
    require(groups and proof is not None, 'capacity structure')
    objective, den = parser.expression(model._objective.expression)
    require(den == {(): Q(1)} and all(len(k) <= 1 for k in objective), 'linear objective')
    binary = {j for j, v in enumerate(parser.iter_variables()) if v.var_type in (VarType.BINARY, VarType.INTEGER)
              and float(v.lb) == 0 and float(v.ub) == 1}
    rows = []
    for con in model._constraints:
        parser.charge()
        require(type(con) is Constraint and con.rhs == 0, 'source row')
        p, den = parser.expression(con.body)
        sense = getattr(con.sense, 'value', con.sense)
        require(sense in ('==', '<=', '>='), 'row sense')
        rows.append((p, den, con, sense))
    affine = []
    for p, den, con, sense in rows:
        parser.charge(1+len(p))
        if den == {(): Q(1)} and all(len(k) <= 1 for k in p):
            affine.append((p, con, sense))
    items = []
    item_of = {}
    used = set()
    for p, con, sense in affine:
        parser.charge(1+len(p))
        terms = {k[0]: a for k, a in p.items() if k}
        if sense != '==' or not terms or not all(j in binary for j in terms):
            continue
        a = next(iter(terms.values()))
        if a <= 0 or p.get((), 0) != -a or any(v != a for v in terms.values()):
            continue
        for j in terms:
            require(j not in item_of, 'assignment overlap')
            item_of[j] = len(items)
        items.append((p, con))
        used.add(id(con))
    require(items, 'assignments')
    stations = []
    roles = set()
    capacities, links, packs = proof
    for group in groups:
        parser.charge(1+len(group))
        s = group[0].service
        require(vs[s].var_type == VarType.CONTINUOUS and s not in roles and float(vs[s].lb) >= 0 and objective.get((s,), 0) > 0,
                'service ownership')
        roles.add(s)
        modes = []
        for m in group:
            parser.charge()
            require(vs[m.load].var_type == VarType.CONTINUOUS and m.load not in roles and m.indicator not in roles and
                    m.indicator in binary and float(vs[m.load].lb) == 0 and
                    objective.get((m.load,), 0) == 0, 'mode ownership')
            roles.update((m.load, m.indicator))
            p, den, con, sign, q = capacities[m]
            st = pair(s, m.load)
            f1 = {st: q, (m.load,): q*m.c, (s,): -q*m.alpha}
            f2 = {st: q, (m.load,): q*m.c, pair(s, m.indicator): -q*m.alpha}
            f3 = {st: q, pair(m.load, m.indicator): q*m.c,
                  pair(s, m.indicator): -q*m.alpha}
            require(p in (f1, f2, f3) and getattr(con.sense, 'value', con.sense) != '==',
                    'capacity identity')
            link, lc, ls = links[(m.load, m.indicator)]
            require(set(link) == {(m.load,), (m.indicator,)} and
                    getattr(lc.sense, 'value', lc.sense) != '==', 'off link')
            M = -link[(m.indicator,)]/link[(m.load,)]
            upper = min(Q(float(vs[m.load].ub)), M) if math.isfinite(float(vs[m.load].ub)) else M
            require(M > 0 and upper > 0, 'utilization bound')
            modes.append(Mode(m.load, m.indicator, Q(0), objective.get((m.indicator,), Q(0)),
                              m.c, m.alpha, M, upper, (p, den, con, sign, q), (link, lc, ls)))
            used.update((id(con), id(lc)))
        ys = {m.y for m in modes}
        pack, pc, ps = packs[group]
        a = -pack.get((), Q(0))
        require(a > 0 and pack == {(): -a, **{(y,): a for y in ys}} and
                getattr(pc.sense, 'value', pc.sense) != '==', 'packing identity')
        used.add(id(pc))
        ts = {m.t for m in modes}
        loads = []
        for p, con, sense in affine:
            parser.charge(1+len(p))
            sign = -1 if sense == '>=' else 1
            p = {k: sign*a for k, a in p.items()}
            if p.get((), 0) != 0:
                continue
            neg = {k[0] for k, a in p.items() if k and a < 0}
            pos = {k[0] for k, a in p.items() if k and a > 0}
            if neg == ts and pos and pos <= item_of.keys():
                loads.append((p, con))
        require(len(loads) == 1, 'station load')
        load, lc = loads[0]
        parser.charge(3*len(items))
        z, d, a = [None]*len(items), [Q(0)]*len(items), [Q(0)]*len(items)
        for key, v in load.items():
            j = key[0]
            if v > 0:
                i = item_of[j]
                require(z[i] is None and j not in roles, 'assignment alias')
                z[i], d[i], a[i] = j, v, objective.get((j,), Q(0))
                roles.add(j)
            else:
                for m in modes:
                    if m.t == j:
                        m.K = -v
        require(all(j is not None for j in z), 'complete station assignments')
        used.add(id(lc))
        stations.append(Station(s, objective[(s,)], Q(float(vs[s].lb)), float(vs[s].ub),
                                z, d, a, modes, (load, lc), (pack, pc)))
    for item, (p, _) in enumerate(items):
        parser.charge(1+len(p))
        require(len(p) == len(stations)+1, 'assignment row identity')
        for st in stations:
            parser.charge()
            require((st.z[item],) in p, 'assignment row identity')
    require(len(roles) == len(vs) and len(used) == len(rows), 'complete ownership')
    return stations, items, objective, parser


def cost(st, mode, chosen):
    D = sum((st.d[i] for i in chosen), Q(0))
    a = sum((st.a[i] for i in chosen), Q(0))
    if mode < 0:
        return st.F*st.lo if not chosen else None
    m = st.modes[mode]
    if D >= m.K*m.alpha or D > m.K*m.upper:
        return None
    service = max(st.lo, m.c*D/(m.K*m.alpha-D))
    if math.isfinite(st.hi) and service > Q(st.hi):
        return None
    return m.b + a + st.F*service


def greedy(stations, n, end=None):
    chosen = [(-1, []) for _ in stations]
    for i in sorted(range(n), key=lambda i: stations[0].d[i], reverse=True):
        choices = []
        for j, st in enumerate(stations):
            old, subset = chosen[j]
            for k in range(len(st.modes)):
                require(end is None or time.perf_counter() < end, 'deadline')
                v = cost(st, k, subset+[i])
                if v is not None:
                    choices.append((v-cost(st, old, subset), j, k))
        require(choices, 'greedy cover')
        _, j, k = min(choices)
        chosen[j] = (k, chosen[j][1]+[i])
    return chosen


def objective_magnitudes(expr, columns, count=None, setup=None):
    """Uncancelled affine contributions in the stored objective program.

    Unit constants at arithmetic nodes also cover underflow amplified by
    later scalar multiplications (one is larger than a subnormal error).
    Polynomial cancellation alone is insufficient: a nominally positive
    service cost can disappear inside a large floating cancellation.
    """
    if setup is not None: setup.charge()
    if count is None:
        count=[0]
    count[0]+=1
    require(count[0]<=20000, 'objective program budget')
    if type(expr) is Variable:
        return {columns[id(expr)]:Q(1)},Q(0),count
    if type(expr) is Constant and expr.value.shape == ():
        return {},abs(Q(float(expr.value))),count
    if type(expr) is UnaryOp and expr.op == 'neg':
        return objective_magnitudes(expr.operand,columns,count,setup)
    if type(expr) is SumOverExpression:
        children=expr.terms
    elif type(expr) is BinaryOp and expr.op in ('+','-'):
        children=(expr.left,expr.right)
    elif type(expr) is BinaryOp and expr.op == '*':
        for constant,child in ((expr.left,expr.right),(expr.right,expr.left)):
            if type(constant) is Constant and constant.value.shape == ():
                terms,offset,_=objective_magnitudes(child,columns,count,setup)
                factor=abs(Q(float(constant.value)))
                return {j:a*factor for j,a in terms.items()},offset*factor+1,count
        raise Refuse('objective program is not affine')
    else:
        raise Refuse('objective program is not affine')
    terms,offset={},Q(1)
    for child in children:
        other,value,_=objective_magnitudes(child,columns,count,setup)
        offset+=value
        for j,a in other.items():
            if setup is not None: setup.charge()
            terms[j]=terms.get(j,Q(0))+a
    return terms,offset,count


def qualify(model, stations, items, objective, chosen, end, setup=None):
    """Live native acceptance envelope on a certified objective cutoff box."""
    from discopt.validation.feasibility import verify_point
    import numpy as np
    if setup is None: setup=SetupWork(end)
    vs = model._variables
    setup.charge(len(vs))
    x = [Q(0)]*len(vs)
    for st, (k, subset) in zip(stations, chosen):
        setup.charge(1+len(subset))
        x[st.s] = st.lo
        for i in subset:
            x[st.z[i]] = 1
        if k >= 0:
            m = st.modes[k]
            D = sum((st.d[i] for i in subset), Q(0))
            x[m.y], x[m.t] = Q(1), D/m.K
            x[st.s] = max(st.lo, m.c*D/(m.K*m.alpha-D))
    checked = verify_point(model, np.array(list(map(float, x))), with_objective=True)
    require(checked.ok and checked.objective is not None, 'native witness')
    exact = objective.get((), Q(0)) + sum((a*x[k[0]] for k, a in objective.items() if k), Q(0))
    upper = max(exact, Q(float(checked.objective))) + 1
    dy = Q(INT_TOL) + 8*UNIT
    binary = [j for st in stations for j in st.z+[m.y for m in st.modes]]
    floors = {}
    for st in stations:
        st.ds = Q(ABS_TOL)+Q(BOUND_REL_TOL)*abs(st.lo)+8*UNIT*(1+abs(st.lo))
        floors[st.s] = st.lo-st.ds
        st.omega = dy*(sum(map(abs, st.a))+sum(abs(m.b) for m in st.modes))
    # Below the exact objective cutoff U, positive service coefficients give
    # finite boxes. All binary coefficients enter with their signed minima.
    binary_floor = sum((min(Q(0), objective.get((j,), Q(0))) -
                        dy*abs(objective.get((j,), Q(0))) for j in binary), Q(0))
    columns = {id(v): j for j, v in enumerate(vs)}
    magnitudes,constant,operations=objective_magnitudes(model._objective.expression,columns,setup=setup)
    priced_columns=set(binary)|{st.s for st in stations}
    require(all(a == 0 or j in priced_columns for j,a in magnitudes.items()),
            'uncancelled utilization objective')
    nops=8*operations[0]+16
    require(nops*UNIT < 1, 'objective accumulation')
    gamma=nops*UNIT/(1-nops*UNIT)
    eta=max(gamma*magnitudes.get(st.s,Q(0))/st.F for st in stations)
    require(eta < 1, 'objective cannot enclose positive service costs')
    negative_service=sum(st.F*max(Q(0),-floors[st.s]) for st in stations)
    absolute_negative=sum(magnitudes.get(st.s,Q(0))*max(Q(0),-floors[st.s]) for st in stations)
    error_constant=gamma*(constant+absolute_negative+
                         sum(magnitudes.get(j,Q(0))*(1+dy) for j in binary))+nops*TINY
    total=(upper-objective.get((),Q(0))+negative_service-binary_floor+error_constant)/(1-eta)
    require(total >= 0, 'cutoff box')
    box = {j: Interval(-dy, 1+dy) for j in binary}
    for st in stations:
        box[st.s] = Interval(floors[st.s], total/st.F)
        for m in st.modes:
            from discopt._relax.shared_service_tolerance import affine_magnitude, CHECK_EPS
            columns = {id(v): j for j, v in enumerate(vs)}
            link, con, _ = m.link
            count = [0]
            at, ay, constant = affine_magnitude(con.body, columns, m.t, m.y, count)
            count_ops = 2*count[0]+4
            gamma = count_ops*UNIT/(1-count_ops*UNIT)
            rho = CHECK_EPS*(1+gamma)+gamma
            a, b = link[(m.t,)], abs(link[(m.y,)])
            require(a > rho*at, 'off-link envelope')
            absolute = max(CHECK_EPS, Q(INTERNAL_ROW_ABS_TOL)*(1+UNIT)**3)
            hi = (b*(1+dy)+absolute+(2*count_ops+8)*TINY+
                  rho*(ay*(1+dy)+constant))/(a-rho*at)
            lb, ub = float(vs[m.t].lb), float(vs[m.t].ub)
            if math.isfinite(ub):
                hi = min(hi, Q(ub)+Q(ABS_TOL)+Q(BOUND_REL_TOL)*abs(Q(ub))+
                         8*UNIT*(1+abs(Q(ub))))
            box[m.t] = Interval(Q(lb)-Q(ABS_TOL)-Q(BOUND_REL_TOL)*abs(Q(lb))-8*UNIT, hi)
    columns = {id(v): j for j, v in enumerate(vs)}
    visits = [0]
    def allowance(con, local=None):
        require(time.perf_counter() < end, 'deadline')
        count = [0]
        jet = expression(con.body, columns, box if local is None else local, count, setup=setup)
        visits[0] += count[0]
        require(visits[0] <= 20000, 'qualification budget')
        # Preserve both the final scale-aware verifier and the ordinary solver's
        # absolute row check. Dropping their distance caps is conservative.
        return tolerance(jet, box if local is None else local, INTERNAL_ROW_ABS_TOL)
    for p, con in items:
        a = -p[()]
        require(allowance(con)/a + sum(dy for k in p if k) < 1, 'rounded assignment')
    for st in stations:
        p, con = st.packing
        require(allowance(con)/(-p[()])+len(st.modes)*dy < 1, 'rounded packing')
        rho = allowance(st.load[1])+dy*sum(st.d)
        leaks = []
        for m in st.modes:
            p, con, _ = m.link
            leaks.append((allowance(con)+abs(p[(m.y,)])*dy)/p[(m.t,)])
        closed = rho+sum(m.K*e for m, e in zip(st.modes, leaks))
        require(closed < min(st.d), 'closed load band')
        for m, leak in zip(st.modes, leaks):
            p, den, con, sign, q = m.source
            local = dict(box)
            local[m.y] = Interval(1-dy, 1+dy)
            tau = allowance(con, local)
            # Direct rational and conditional consequences avoid multiplying by
            # the service ceiling. Other supported cleared rows pay 1/(c-ds).
            if den != {(): Q(1)}:
                dslope = den.get((st.s,), Q(0))
                require(dslope > 0 and den == {(): dslope*m.c, (st.s,): dslope} and
                        pair(st.s, m.y) not in p, 'rational denominator')
                require(m.c-st.ds > 0, 'denominator margin')
                e = max(Q(0), tau*dslope/q)
            elif (m.t,) not in p:
                denominator = m.c*(1-dy)-st.ds
                require(denominator > 0, 'conditional denominator margin')
                e = m.alpha*dy+max(Q(0), tau/q)/denominator
            else:
                require(m.c-st.ds > 0, 'capacity margin')
                e = max(Q(0), tau/q)/(m.c-st.ds)
                if pair(st.s, m.y) in p:
                    e += m.alpha*dy
            m.R = max(Q(0), rho+sum(k.K*e for k, e in zip(st.modes, leaks))-m.K*leak+m.K*e)
    count = [0]
    objjet = expression(model._objective.expression, columns, box, count, limit=20000-visits[0], setup=setup)
    objective_error = Q(objjet.error)
    return upper, box, objective_error


def numerical_prices(stations, n, chosen, end, nodes, counter=None, work=None):
    """Restricted LP and floating pricing propose item prices only."""
    import numpy as np
    if work is None:work=SetupWork(end)
    work.charge(len(stations)*(n+1))
    pool = {(j, k, tuple(sorted(subset))) for j, (k, subset) in enumerate(chosen)}
    for j, st in enumerate(stations):
        pool.add((j, -1, ()))
        for i in range(n):
            require(time.perf_counter() < end, 'deadline')
            for k in range(len(st.modes)):
                if cost(st, k, [i]) is not None:
                    pool.add((j, k, (i,)))
    pi = None
    anchors = {}
    for _ in range(128):
        remaining = end-time.perf_counter()
        require(remaining > 0, 'deadline')
        work.charge(len(pool)*(n+2))
        keys = sorted(pool)
        rows, cols = [], []
        for col, (j, k, subset) in enumerate(keys):
            work.charge(2+len(subset))
            rows.append(n+j); cols.append(col)
            for i in subset:
                rows.append(i); cols.append(col)
        work.charge(len(rows))
        A = _csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(n+len(stations), len(keys)))
        costs=[]
        for j,k,subset in keys:
            work.charge(1+len(subset))
            costs.append(float(cost(stations[j],k,subset)))
        remaining=end-time.perf_counter()
        require(remaining>0,'deadline')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            work.charge(len(keys))
            iterations = work.limit-work.used
            require(iterations > 0, 'LP iteration budget')
            result = _linprog(costs,
                              A_eq=A, b_eq=np.ones(n+len(stations)), bounds=(0, None),
                              method='highs-ds', options={'time_limit': remaining, 'threads': 1, 'maxiter': iterations})
        used = getattr(result, 'nit', None)
        require(isinstance(used, (int, np.integer)) and 0 <= used <= iterations, 'LP iteration count')
        work.charge(int(used))
        require(work.used < work.limit, 'LP iteration budget')
        require(result.success, 'proposal LP')
        pi = result.eqlin.marginals[:n]
        old = len(pool)
        for j, st in enumerate(stations):
            for k, m in enumerate(st.modes):
                work.charge(24*n)
                subset, visits = _propose(list(map(float, st.d)), [float(a)-p for a, p in zip(st.a, pi)],
                                         float(st.F*m.c), float(m.K*m.alpha), float(m.b),
                                         float(st.F*st.lo), max(0., end-time.perf_counter()), max(0, 1500000-nodes))
                nodes += visits
                if counter is not None:counter[0]=nodes
                subset = tuple(sorted(subset))
                if cost(st, k, subset) is not None:
                    pool.add((j, k, subset))
                    anchors[j, k] = sum((st.d[i] for i in subset), Q(0))
        require(len(pool) < 100000 and len(pool)*(1024+16*n) < 128*1024*1024, 'pattern storage')
        if len(pool) == old or nodes >= 1500000:
            break
    require(pi is not None, 'proposal prices')
    return list(map(Q, map(float, pi))), anchors, nodes


def integer_support(constant, terms, work=None):
    def charge(count=1):
        if work is not None:
            work.charge(count)
    charge(len(terms)+3)
    den = constant.denominator
    for value in terms:
        charge()
        den = math.lcm(den, value.denominator)
        require(den.bit_length() <= 4096, 'support precision')
    charge()
    scaled = []
    for value in terms:
        charge()
        scaled.append(str(value.numerator*(den//value.denominator)))
    charge()
    return (str(constant.numerator*(den//constant.denominator)), str(den), scaled)


def paid_price(st, pi, anchors, end, nodes, counter=None, work=None):
    if work is None:work=SetupWork(end)
    best = st.F*(st.lo-st.ds)-st.omega
    complete = True
    n = len(pi)
    for k, m in enumerate(st.modes):
        work.charge(2*n*(n.bit_length()+1)+3*n+64)
        C = m.K*m.alpha
        def ordering(i):
            work.charge()
            return (st.a[i]-pi[i])/st.d[i]
        order = sorted(range(n), key=ordering)
        q = []
        for i in order:
            work.charge()
            q.append(st.a[i]-pi[i])
        supports, points = [], []
        for h in range(48):
            work.charge()
            points.append(Q(float(m.R+C*(1-Q(float(.5**(h/8)))))))
        points.append(anchors.get(k, m.R))
        for x in points:
            work.charge(n+1)
            x = min(max(m.R, x), m.R+C*Q(1023)/1024)
            load = x-m.R
            g = st.F*m.c*C/(C-load)**2
            v = st.F*(m.c*load/(C-load)-st.ds)
            floor = st.F*(st.lo-st.ds)
            if v < floor:
                v, g = floor, Q(0)
            a = m.b-st.omega+v-g*x
            terms = []
            for i, value in zip(order, q):
                work.charge()
                terms.append(value+g*st.d[i])
            supports.append(integer_support(a, terms, work))
        cap = C+m.R
        den = math.lcm(C.denominator, m.R.denominator)
        for d in st.d:
            work.charge()
            den = math.lcm(den, d.denominator)
            require(den.bit_length() <= 4096, 'load precision')
        work.charge(n)
        weights = []
        for i in order:
            work.charge()
            weights.append(str(st.d[i].numerator*(den//st.d[i].denominator)))
        base = m.b-st.omega-st.F*st.ds
        floor = m.b-st.omega+st.F*(st.lo-st.ds)
        fc = st.F*m.c
        costden = math.lcm(base.denominator, floor.denominator, fc.denominator)
        for value in q:
            work.charge()
            costden = math.lcm(costden, value.denominator)
            require(costden.bit_length() <= 4096, 'cost precision')
        def scaled(value):
            work.charge()
            return str(value.numerator*(costden//value.denominator))
        work.charge(n+8)
        leaf = (str(C.numerator*(den//C.denominator)),
                str(m.R.numerator*(den//m.R.denominator)), str(costden),
                scaled(base), scaled(floor), scaled(fc), [scaled(value) for value in q])
        capacity = str(cap.numerator*(den//cap.denominator))
        work.charge(0)
        num, denominator, visits, finished = _price(weights, capacity,
            supports, max(0., end-time.perf_counter()), max(0, 2000000-nodes), leaf)
        nodes += visits
        if counter is not None:counter[0]=nodes
        best = min(best, Q(int(num), int(denominator)))
        complete &= finished
    return best, nodes, complete


def prepare(model, seconds=2., owner_started=None):
    entered = time.perf_counter()
    # Include timed module imports in the owner marker without charging them
    # twice against the remaining preparation deadline.
    start = entered if owner_started is None else owner_started
    end = entered+min(2., max(0., seconds))
    matched = acted = False
    nodes = 0
    reason = 'unavailable'
    counter=[0]
    try:
        require(AVAILABLE, 'unavailable')
        work=SetupWork(end)
        stations, items, objective, parser = capture(model, work)
        matched = True
        chosen = greedy(stations, len(items), end)
        upper, box, objective_error = qualify(model, stations, items, objective, chosen, end, work)
        pi, anchors, nodes = numerical_prices(stations, len(items), chosen, end, nodes, counter, work)
        lower = objective.get((), Q(0))+sum(pi)-objective_error
        complete = True
        for j, st in enumerate(stations):
            bound, nodes, finished = paid_price(st, pi, {k: v for (jj, k), v in anchors.items() if jj == j}, end, nodes, counter, work)
            lower += bound
            complete &= finished
        require(time.perf_counter() < end, 'deadline')
        lower = min(lower, upper)-objective_error
        # Exact power-of-two scaling preserves all objective coefficients.
        largest = max(abs(a) for k, a in objective.items() if k)
        exponent = math.frexp(float(largest))[1]
        scale = Q(2)**(-exponent)
        terms = []
        for k, a in objective.items():
            work.charge()
            if k:
                c = a*scale
                value = float(c)
                require(math.isfinite(value) and Q(value) == c and value != 0, 'floor coefficient conversion')
                terms.append(value*model._variables[k[0]])
        from discopt.modeling.core import SumOverExpression
        body = SumOverExpression(terms)
        side = (lower-objective.get((), Q(0)))*scale
        # Row evaluation error is subtracted before converting the side.
        columns = {id(v): j for j, v in enumerate(model._variables)}
        jet = expression(body, columns, box, limit=20000, setup=work)
        # Pay the final subtraction and stored side conversion too. The
        # geometric factor covers their dependence on this outward allowance.
        error = 4*(Q(jet.error)+UNIT*(Q(jet.value.mag())+abs(side))+TINY)/(1-4*UNIT)
        stored_side=outward(side-error,False)
        require(Q(stored_side)<=side-error,'floor side conversion')
        row = body >= stored_side
        require(time.perf_counter() < end, 'deadline')
        acted = True
        reason = f'paid_bound={float(lower):.12g} complete={int(complete)}'
        return row
    except Exception as exc:  # A private backend failure must leave the ordinary solve intact.
        reason = str(exc) or type(exc).__name__
        return None
    finally:
        nodes=max(nodes,counter[0])
        elapsed = time.perf_counter()-start
        print(f'[feature] name=shared-service-models applicable={int(matched)} acted={int(acted)} seconds={elapsed:.9f}', file=sys.stderr)
        print(f'[shared-service-models] nodes={nodes} {reason}', file=sys.stderr)

