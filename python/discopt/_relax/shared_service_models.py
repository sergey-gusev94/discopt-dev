"""Paid station-pattern bounds. No native fixing or unpaid publication.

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

from discopt.modeling.core import Constraint, ObjectiveSense, VarType
from discopt._relax.shared_service import Parser, _discover, Decline
from discopt._relax.shared_service_tolerance import (
    Interval, expression, tolerance, outward, Refuse, U as UNIT, TINY,
)
from discopt.validation.feasibility import ABS_TOL, INT_TOL, BOUND_REL_TOL

try:
    from scipy.optimize import linprog as _linprog
    from scipy.sparse import csc_matrix as _csc_matrix
    from discopt._rust import service_propose as _propose, service_price as _price
    AVAILABLE = True
except ImportError:
    _linprog = _csc_matrix = _propose = _price = None
    AVAILABLE = False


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


def capture(model):
    """Capacity-first recognition followed by complete row/column ownership."""
    vs = model._variables
    require(model._objective is not None and model._objective.sense == ObjectiveSense.MINIMIZE,
            'objective sense')
    require(not model._parameters and not model._builder_linear_blocks and
            all(v.shape == () for v in vs), 'source layout')
    groups, _, proof = _discover(model)
    require(groups and proof is not None, 'capacity structure')
    parser = Parser(model)
    objective, den = parser.expression(model._objective.expression)
    require(den == {(): Q(1)} and all(len(k) <= 1 for k in objective), 'linear objective')
    binary = {j for j, v in enumerate(vs) if v.var_type in (VarType.BINARY, VarType.INTEGER)
              and float(v.lb) == 0 and float(v.ub) == 1}
    rows = []
    for con in model._constraints:
        require(type(con) is Constraint and con.rhs == 0, 'source row')
        p, den = parser.expression(con.body)
        sense = getattr(con.sense, 'value', con.sense)
        require(sense in ('==', '<=', '>='), 'row sense')
        rows.append((p, den, con, sense))
    affine = [(p, con, sense) for p, den, con, sense in rows
              if den == {(): Q(1)} and all(len(k) <= 1 for k in p)]
    items = []
    item_of = {}
    used = set()
    for p, con, sense in affine:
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
        s = group[0].service
        require(s not in roles and float(vs[s].lb) >= 0 and objective.get((s,), 0) > 0,
                'service ownership')
        roles.add(s)
        modes = []
        for m in group:
            require(m.load not in roles and m.indicator not in roles and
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


def greedy(stations, n):
    chosen = [(-1, []) for _ in stations]
    for i in sorted(range(n), key=lambda i: stations[0].d[i], reverse=True):
        choices = []
        for j, st in enumerate(stations):
            old, subset = chosen[j]
            for k in range(len(st.modes)):
                v = cost(st, k, subset+[i])
                if v is not None:
                    choices.append((v-cost(st, old, subset), j, k))
        require(choices, 'greedy cover')
        _, j, k = min(choices)
        chosen[j] = (k, chosen[j][1]+[i])
    return chosen


def qualify(model, stations, items, objective, chosen, end):
    """Live native acceptance envelope on the exact-objective cutoff box."""
    from discopt.validation.feasibility import verify_point
    import numpy as np
    vs = model._variables
    x = [Q(0)]*len(vs)
    for st, (k, subset) in zip(stations, chosen):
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
    floor_total = sum(st.F*floors[st.s] for st in stations)
    slack = upper-objective.get((), Q(0))-binary_floor-floor_total
    require(slack >= 0, 'cutoff box')
    box = {j: Interval(-dy, 1+dy) for j in binary}
    for st in stations:
        box[st.s] = Interval(floors[st.s], floors[st.s]+slack/st.F)
        for m in st.modes:
            lb, ub = float(vs[m.t].lb), float(vs[m.t].ub)
            margin = Q(ABS_TOL)+Q(BOUND_REL_TOL)*abs(Q(ub)) if math.isfinite(ub) else None
            require(margin is not None, 'finite utilization ceiling')
            box[m.t] = Interval(Q(lb)-Q(ABS_TOL)-Q(BOUND_REL_TOL)*abs(Q(lb))-8*UNIT,
                                Q(ub)+margin+8*UNIT*(1+abs(Q(ub))))
    columns = {id(v): j for j, v in enumerate(vs)}
    work = [0]
    def allowance(con, local=None):
        require(time.perf_counter() < end, 'deadline')
        count = [0]
        jet = expression(con.body, columns, box if local is None else local, count)
        work[0] += count[0]
        require(work[0] <= 20000, 'qualification budget')
        return tolerance(jet, box if local is None else local)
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
    objjet = expression(model._objective.expression, columns, box, count)
    objective_error = Q(objjet.error)
    return upper, box, objective_error


def numerical_prices(stations, n, chosen, end, nodes):
    """Restricted LP and floating pricing propose item prices only."""
    import numpy as np
    pool = {(j, k, tuple(sorted(subset))) for j, (k, subset) in enumerate(chosen)}
    for j, st in enumerate(stations):
        pool.add((j, -1, ()))
        for i in range(n):
            for k in range(len(st.modes)):
                if cost(st, k, [i]) is not None:
                    pool.add((j, k, (i,)))
    pi = None
    anchors = {}
    for _ in range(128):
        remaining = end-time.perf_counter()
        require(remaining > 0, 'deadline')
        keys = sorted(pool)
        rows, cols = [], []
        for col, (j, k, subset) in enumerate(keys):
            rows.append(n+j); cols.append(col)
            for i in subset:
                rows.append(i); cols.append(col)
        A = _csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(n+len(stations), len(keys)))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = _linprog([float(cost(stations[j], k, subset)) for j, k, subset in keys],
                              A_eq=A, b_eq=np.ones(n+len(stations)), bounds=(0, None),
                              method='highs-ds', options={'time_limit': remaining, 'threads': 1})
        require(result.success, 'proposal LP')
        pi = result.eqlin.marginals[:n]
        old = len(pool)
        for j, st in enumerate(stations):
            for k, m in enumerate(st.modes):
                subset, visits = _propose(list(map(float, st.d)), [float(a)-p for a, p in zip(st.a, pi)],
                                         float(st.F*m.c), float(m.K*m.alpha), float(m.b),
                                         float(st.F*st.lo), max(0., end-time.perf_counter()), max(0, 1500000-nodes))
                nodes += visits
                subset = tuple(sorted(subset))
                if cost(st, k, subset) is not None:
                    pool.add((j, k, subset))
                    anchors[j, k] = sum((st.d[i] for i in subset), Q(0))
        require(len(pool) < 100000, 'pattern storage')
        if len(pool) == old or nodes >= 1500000:
            break
    require(pi is not None, 'proposal prices')
    return list(map(Q, map(float, pi))), anchors, nodes


def integer_support(constant, terms):
    den = math.lcm(constant.denominator, *(x.denominator for x in terms))
    require(den.bit_length() <= 4096, 'support precision')
    return (str(constant.numerator*(den//constant.denominator)), str(den),
            [str(x.numerator*(den//x.denominator)) for x in terms])


def paid_price(st, pi, anchors, end, nodes):
    best = st.F*(st.lo-st.ds)-st.omega
    complete = True
    for k, m in enumerate(st.modes):
        C = m.K*m.alpha
        order = sorted(range(len(pi)), key=lambda i: (st.a[i]-pi[i])/st.d[i])
        q = [st.a[i]-pi[i] for i in order]
        supports = []
        points = [Q(float(m.R+C*(1-Q(float(.5**(h/8)))))) for h in range(48)]
        points += [anchors.get(k, m.R)]
        for x in points:
            x = min(max(m.R, x), m.R+C*Q(1023)/1024)
            load = x-m.R
            g = st.F*m.c*C/(C-load)**2
            v = st.F*(m.c*load/(C-load)-st.ds)
            floor = st.F*(st.lo-st.ds)
            if v < floor:
                v, g = floor, Q(0)
            a = m.b-st.omega+v-g*x
            supports.append(integer_support(a, [v+g*st.d[i] for i, v in zip(order, q)]))
        cap = C+m.R
        den = math.lcm(cap.denominator, *(d.denominator for d in st.d))
        weights = [str(st.d[i].numerator*(den//st.d[i].denominator)) for i in order]
        num, denominator, visits, finished = _price(weights, str(cap.numerator*(den//cap.denominator)),
            supports, max(0., end-time.perf_counter()), max(0, 2000000-nodes))
        nodes += visits
        best = min(best, Q(int(num), int(denominator)))
        complete &= finished
    return best, nodes, complete


def prepare(model, seconds=5.):
    start = time.perf_counter()
    end = start+min(5., max(0., seconds))
    matched = acted = False
    nodes = 0
    reason = 'unavailable'
    try:
        require(AVAILABLE, 'unavailable')
        stations, items, objective, parser = capture(model)
        matched = True
        chosen = greedy(stations, len(items))
        upper, box, objective_error = qualify(model, stations, items, objective, chosen, end)
        pi, anchors, nodes = numerical_prices(stations, len(items), chosen, end, nodes)
        lower = objective.get((), Q(0))+sum(pi)-objective_error
        complete = True
        for j, st in enumerate(stations):
            bound, nodes, finished = paid_price(st, pi, {k: v for (jj, k), v in anchors.items() if jj == j}, end, nodes)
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
        error = Q(expression(body, columns, box).error)
        row = body >= outward(side-error, False)
        require(time.perf_counter() < end, 'deadline')
        acted = True
        reason = f'paid_bound={float(lower):.12g} complete={int(complete)}'
        return row
    except (Refuse, Decline, ArithmeticError, ValueError, KeyError, TypeError, AttributeError) as exc:
        reason = str(exc) or type(exc).__name__
        return None
    finally:
        elapsed = time.perf_counter()-start
        print(f'[feature] name=shared-service-models applicable={int(matched)} acted={int(acted)} seconds={elapsed:.9f}', file=sys.stderr)
        print(f'[shared-service-models] nodes={nodes} {reason}', file=sys.stderr)


class _Call:
    def __init__(self, dispatch, model, args, kwargs):
        from discopt.modeling import core
        self.dispatch, self.model = dispatch, model
        self.args, self.kwargs = (model, *args), kwargs
        self.context = core._solve_owns_model(model)
        self.owner = self.context.__enter__()
        try:
            if self.owner:
                bound = dispatch.signature.bind_partial(model, *args, **kwargs)
                # User callbacks and alternate backends can change the model or
                # bypass the constraint floor, so these routes refuse unchanged.
                admissible = not any(bound.arguments.get(k) for k in (
                    'lazy_constraints', 'incumbent_callback', 'node_callback', 'cut_callback', 'stream', 'solver', 'debug'))
                seconds = bound.arguments.get('time_limit', 3600.)
                if admissible and seconds is not None and seconds > 0:
                    start = time.perf_counter()
                    row = prepare(model, min(5., float(seconds)))
                    if row is not None:
                        bound.arguments['time_limit'] = max(0., float(seconds)-(time.perf_counter()-start))
                        model._constraints.append(row)
                        self.args, self.kwargs = bound.args, bound.kwargs
        except BaseException:
            self.context.__exit__(*sys.exc_info())
            raise

    def finish(self, result):
        from discopt.modeling import core
        self.context.__exit__(None, None, None)
        self.context = None
        if self.owner and getattr(result, '_problem_fingerprint', None) is not None:
            from discopt._evaluator_cache import solution_state_fingerprint
            result._problem_fingerprint = solution_state_fingerprint(self.model)
        if self.owner:
            core._attach_block_duals(self.model, result)
        return result

    def exit(self):
        if self.context is not None:
            self.context.__exit__(*sys.exc_info())
            self.context = None


class _Dispatch:
    def __init__(self, fn):
        self.inner, self.signature = fn, inspect.signature(fn)

    def enter(self, model, args, kwargs):
        return _Call(self, model, args, kwargs)


def enabled_solve(fn, baseline):
    """Replace the existing ownership frame; never add a solve frame."""
    dispatch = _Dispatch(fn)

    @functools.wraps(fn)
    def wrapper(model, *args, **kwargs):
        owner = dispatch.enter(model, args, kwargs)
        result = None
        solution_state_fingerprint = None  # pin baseline's six fast locals
        try:
            result = dispatch.inner(*owner.args, **owner.kwargs)
            return owner.finish(result)
        finally:
            owner.exit()

    require(wrapper.__code__.co_nlocals == baseline.__code__.co_nlocals and
            len(wrapper.__code__.co_freevars) == len(baseline.__code__.co_freevars), 'ownership frame layout')
    # CPython allocates the frame from co_stacksize as well as its locals. No
    # recursive solver work runs inside the setup/teardown helpers above.
    require(wrapper.__code__.co_stacksize <= baseline.__code__.co_stacksize, 'ownership frame stack')
    wrapper.__code__ = wrapper.__code__.replace(co_stacksize=baseline.__code__.co_stacksize)
    return wrapper
