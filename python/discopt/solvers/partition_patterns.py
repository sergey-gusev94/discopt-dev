"""Private partition-pattern implementation, awaiting solver integration.

The source rows remain authoritative. The pool and cover search are private;
the native kernel returns only a bound on interruption, never a point.
The adapter currently refuses such attempts pending bound transport. All data
arithmetic uses the stored binary64 dyadics, with bounded exact integers.

No solve entry point installs this module yet. Source acceptance adapters and
partial-bound transport still require integration and independent review.
"""
from __future__ import annotations

import math
import time
from fractions import Fraction as Q
from itertools import combinations

import numpy as np

from discopt.modeling.core import (
    BinaryOp, Constant, ObjectiveSense, SolveResult, SumExpression,
    UnaryOp, Variable, VarType,
)


class Refusal(Exception):
    """No certificate; the source solve is still needed."""


class Budget:
    def __init__(self, seconds):
        self.start = time.perf_counter()
        self.deadline = self.start + min(30., max(0., seconds) / 2)
        self.work = 0

    def tick(self, amount=1):
        self.work += amount
        if self.work > 200_000 or time.perf_counter() >= self.deadline:
            raise Refusal('capture budget')


def checked(q):
    if max(q.numerator.bit_length(), q.denominator.bit_length()) > 126:
        raise Refusal('coefficient range')
    return q


def scalar(x):
    a = np.asarray(x)
    if a.size != 1 or not math.isfinite(float(a.reshape(-1)[0])):
        raise Refusal('nonscalar or nonfinite source')
    return Q(float(a.reshape(-1)[0]))


def polynomial(root, owned, budget):
    """Expand a validated scalar sum/product program; retain raw error magnitudes.

    Monomials retain degrees before idempotence for sensitivity and roundoff.
    Every source reference is charged, including shared references.
    """
    terms = [(Q(1), (), (root,))]
    result = {}
    magnitude = sensitivity = Q(0)
    visits = 0
    while terms:
        c, monomial, factors = terms.pop()
        while factors:
            budget.tick()
            visits += 1
            node, factors = factors[-1], factors[:-1]
            if type(node) is Constant:
                c = checked(c * scalar(node.value))
            elif type(node) is Variable and id(node) in owned:
                monomial += (owned[id(node)],)
                if len(monomial) > 2:
                    raise Refusal('degree')
            elif type(node) is UnaryOp and node.op == 'neg':
                c = -c
                factors += (node.operand,)
            elif type(node) is SumExpression and node.axis is None:
                factors += (node.operand,)
            elif type(node) is BinaryOp:
                if node.op in ('+', '-'):
                    terms.append((c if node.op == '+' else -c, monomial, factors + (node.right,)))
                    factors += (node.left,)
                elif node.op == '*':
                    factors += (node.left, node.right)
                elif node.op == '/' and type(node.right) is Constant and scalar(node.right.value):
                    c = checked(c / scalar(node.right.value))
                    factors += (node.left,)
                elif node.op == '**' and type(node.right) is Constant and scalar(node.right.value) in (1, 2):
                    factors += (node.left,) * int(scalar(node.right.value))
                else:
                    raise Refusal('source operator')
            else:
                raise Refusal('source atom')
        key = tuple(sorted(set(monomial)))
        result[key] = checked(result.get(key, Q(0)) + c)
        magnitude += abs(c)
        sensitivity += abs(c) * len(monomial)
    result = {m: c for m, c in result.items() if c}
    return result, (magnitude, sensitivity, visits)


def allowance(raw, eta):
    m, h, visits = raw
    # Every admitted operation is a scalar binary64 sum/product/division by a
    # constant; degree <=2 and visits bounds every evaluation path's length.
    u = Q(1, 2**53)
    k = 4 * visits + 16
    if k*u >= 1:
        raise Refusal('evaluation range')
    m *= (1+eta)**2
    h *= (1+eta)
    phi = k*u/(1-k*u)*m
    tau = max(Q(1, 10_000), Q(1, 10**6)*max(1, h*(1+eta))/(1-Q(1, 10**6)))
    return 2*(tau+phi+eta*h)


def evaluate(poly, ones):
    return sum(c for m, c in poly.items() if all(v in ones for v in m))


def source(model, budget):
    variables = list(model._variables)
    if not variables or model._objective is None or getattr(model, '_builder', None) is not None:
        raise Refusal('source ownership')
    fixed = {}
    carrier = None
    for i, v in enumerate(variables):
        budget.tick()
        if v.size != 1:
            raise Refusal('vector variables')
        lo, hi = float(np.asarray(v.lb).reshape(-1)[0]), float(np.asarray(v.ub).reshape(-1)[0])
        if v.var_type in (VarType.BINARY, VarType.INTEGER) and lo in (0, 1) and hi in (0, 1) and lo <= hi:
            if lo == hi:
                fixed[i] = int(lo)
        else:
            # A free scalar objective carrier is the sole continuous exception.
            if carrier is not None or v.var_type != VarType.CONTINUOUS or not (np.isneginf(v.lb).all() and np.isposinf(v.ub).all()):
                raise Refusal('domain')
            carrier = i
    owned = {id(v): i for i, v in enumerate(variables)}
    obj, objraw = polynomial(model._objective.expression, owned, budget)
    sign = 1 if model._objective.sense == ObjectiveSense.MINIMIZE else -1
    obj = {m: sign*c for m, c in obj.items()}
    original = []
    for row in model._constraints:
        if row.rhs != 0 or row.sense not in ('<=', '>=', '=='):
            raise Refusal('row side')
        p, raw = polynomial(row.body, owned, budget)
        original.append((p, row.sense, raw))
    binary_obj = obj
    carrier_lift = None
    if carrier is not None:
        a = obj.get((carrier,), 0)
        owners = [j for j, (p, _, _) in enumerate(original) if any(carrier in m for m in p)]
        if a <= 0 or len(owners) != 1 or any(carrier in m and m != (carrier,) for m in obj):
            raise Refusal('carrier ownership')
        j = owners[0]
        p, sense, raw = original[j]
        b = p.get((carrier,), 0)
        if not b or any(carrier in m and m != (carrier,) for m in p) or (sense == '<=' and b >= 0) or (sense == '>=' and b <= 0):
            raise Refusal('carrier direction')
        carrier_lift = {m: -c/b for m, c in p.items() if carrier not in m}
        binary_obj = {m: c for m, c in obj.items() if carrier not in m}
        for m, c in carrier_lift.items():
            binary_obj[m] = checked(binary_obj.get(m, 0)+a*c)
    rows = []
    margins = []
    for j, (p, sense, raw) in enumerate(original):
        if carrier is not None and j == owners[0]:
            continue
        af, ap = allowance(raw, Q(0)), allowance(raw, Q(1, 100_000))
        if sense in ('<=', '=='):
            rows.append(p); margins.append((af, ap))
        if sense in ('>=', '=='):
            rows.append({m: -c for m, c in p.items()}); margins.append((af, ap))
    for i, value in fixed.items():
        rows.append({(i,): Q(1 if value == 0 else -1), (): Q(-value if value else 0)})
        margins.append((Q(1, 1000), Q(1, 1000)))
    return variables, binary_obj, rows, margins, original, obj, sign, carrier, carrier_lift


def pair_representation(nv, rows):
    n = math.isqrt(2*nv)+1
    if n*(n-1)//2 != nv or n < 3 or n > 63:
        raise Refusal('pair cardinality')
    metric = {}
    for j, p in enumerate(rows):
        nonconstant = {m[0]: c for m, c in p.items() if len(m) == 1}
        if len(p) == 3 and len(nonconstant) == 3 and sorted(nonconstant.values()) == [-1, -1, 1]:
            key = frozenset(nonconstant)
            metric.setdefault(key, {})[next(v for v, c in nonconstant.items() if c == 1)] = j
    triples = [t for t, orientations in metric.items() if len(orientations) == 3]
    if len(triples) != math.comb(n, 3):
        raise Refusal('triangle orientations')
    adj = [set() for _ in range(nv)]
    for t in triples:
        for a, b in combinations(t, 2):
            adj[a].add(b); adj[b].add(a)
    # Recover endpoint stars as maximal cliques in a complete graph's line graph.
    # With >=5 endpoints the unique large clique is exposed by each adjacent pair.
    stars = set()
    if n >= 5:
        for t in triples:
            for a,b in combinations(t,2):
                c = next(v for v in t if v not in (a,b))
                candidate = frozenset(({a, b} | (adj[a] & adj[b])) - {c})
                if len(candidate) == n-1 and all(v in adj[u] for u, v in combinations(candidate, 2)):
                    stars.add(candidate)
        if len(stars) != n:
            raise Refusal('endpoint reconstruction')
        ends = {}
        for u, star in enumerate(sorted(stars, key=lambda s: tuple(sorted(s)))):
            for v in star:
                ends.setdefault(v, []).append(u)
        if any(len(e) != 2 for e in ends.values()) or len(ends) != nv:
            raise Refusal('pair bijection')
    else:
        # Tiny line-graph ambiguity: propose every endpoint labelling, then certify.
        from itertools import permutations
        canonical = list(combinations(range(n), 2))
        ends = None
        for perm in permutations(range(nv)):
            proposal = dict(zip(perm, canonical))
            implied = {frozenset(v for v, e in proposal.items() if set(e) <= set(t)) for t in combinations(range(n), 3)}
            if implied == set(triples):
                ends = proposal; break
        if ends is None:
            raise Refusal('small pair reconstruction')
    edge = {tuple(e): v for v, e in ends.items()}
    if set(edge) != set(combinations(range(n), 2)):
        raise Refusal('pair coverage')
    required = set()
    for a, b, c in combinations(range(n), 3):
        t = frozenset((edge[a,b], edge[a,c], edge[b,c]))
        if t not in metric or len(metric[t]) != 3:
            raise Refusal('triangle certificate')
        required.update(metric[t].values())
    owners = {}
    for j, p in enumerate(rows):
        if j in required:
            continue
        centre = set(range(n))
        for m in p:
            for v in m:
                centre.intersection_update(ends[v])
        if not centre:
            raise Refusal('nonstar row')
        owners[j] = min(centre)
    return n, ends, owners, required


def substitute(poly, maps):
    out = {}
    for m, c in poly.items():
        terms = {(): c}
        for v in m:
            temp = {}
            for a, x in terms.items():
                for b, y in maps[v].items():
                    key = tuple(sorted(set(a+b)))
                    temp[key] = checked(temp.get(key, 0)+x*y)
            terms = temp
        for m, c in terms.items():
            out[m] = checked(out.get(m, 0)+c)
    return {m: c for m, c in out.items() if c}


def block_representation(nv, obj, rows):
    # Linking equalities are detected from their explicitly captured opposite sides.
    linking = []
    used = set()
    for j, p in enumerate(rows):
        if p.get(()) != -1 or any(len(m) != 1 or c != 1 for m, c in p.items() if m):
            continue
        for k in range(j+1, len(rows)):
            if rows[k] == {m: -c for m, c in p.items()}:
                linking.append(set(m[0] for m in p if m)); used.update((j,k)); break
    if not linking:
        raise Refusal('no linking equalities')
    parent = list(range(nv))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def join(vs):
        if vs:
            first = min(vs)
            for v in vs:
                parent[find(v)] = find(first)
    for j, p in enumerate(rows):
        if j not in used:
            join({v for m in p for v in m})
    for m in obj:
        join(set(m))
    blocks = {}
    for v in range(nv):
        blocks.setdefault(find(v), set()).add(v)
    blocks = list(blocks.values())
    private = [[] for _ in blocks]
    owner = {v: b for b, block in enumerate(blocks) for v in block}
    for j, p in enumerate(rows):
        if j not in used:
            vs = {v for m in p for v in m}
            if not vs:
                if p.get((), 0) > 0:
                    raise Refusal('constant contradiction')
                continue
            private[owner[min(vs)]].append(j)
    for block, jj in zip(blocks, private):
        if len(block) > 1 and not jj:
            raise Refusal('row-free label block')
        if any(len(block&r) > 1 for r in linking):
            raise Refusal('linking row meets block twice')
    return blocks, private, linking, used


def integers(poly, n, denominator):
    a, q = [0]*n, [[0]*n for _ in range(n)]
    constant = 0
    for m, c in poly.items():
        v = checked(c*denominator)
        if v.denominator != 1:
            raise Refusal('integer conversion')
        v = int(v)
        if len(m) == 0:
            constant = v
        elif len(m) == 1:
            a[m[0]] = v
        else:
            q[m[0]][m[1]] = q[m[1]][m[0]] = v
    return constant, a, q


def attempt(model, seconds):
    from discopt._rust import PartitionPool
    budget = Budget(seconds)
    variables, obj, rows, margins, original, source_obj, sign, carrier, lift = source(model, budget)
    binaries = [i for i in range(len(variables)) if i != carrier]
    # Source extraction uses original indices. Compact them for recognition.
    compact = {v: i for i, v in enumerate(binaries)}
    maps = {v: {(i,): Q(1)} for v, i in compact.items()}
    obj = substitute(obj, maps)
    rows = [substitute(p, maps) for p in rows]
    kappa = obj.pop((), Q(0))
    denominator = math.lcm(*(c.denominator for c in obj.values())) if obj else 1
    groups = []
    try:
        n, ends, owners, structural = pair_representation(len(binaries), rows)
        if any(margins[j][0] >= 1 for j in structural):
            raise Refusal('ambiguous triangle')
        # Each star row becomes a polynomial in membership. With its owner in
        # the cluster, a missing endpoint variable is identically separated.
        transformed = []
        for j, u in owners.items():
            mapping = {}
            for v, endpoints in ends.items():
                if u not in endpoints:
                    continue
                w = next(w for w in endpoints if w != u)
                mapping[v] = {(): Q(1), (w,): Q(-1)}
            p = substitute(rows[j], mapping)
            transformed.append((1<<u, p, margins[j]))
        cost = {}
        for m, c in obj.items():
            centre = set(range(n))
            for v in m:
                centre.intersection_update(ends[v])
            if not centre:
                raise Refusal('objective privacy')
            if len(m) == 1:
                u, v = ends[m[0]]
                for key, val in [((u,), c/2), ((v,), c/2), (tuple(sorted((u,v))), -c)]:
                    cost[key] = cost.get(key, 0)+val
            else:
                u = min(centre)
                mapping = {v: {(): Q(1), (next(w for w in ends[v] if w != u),): Q(-1)} for v in m}
                p = substitute({m:c}, mapping)
                for key, val in p.items():
                    kk = tuple(sorted(set(key+(u,))))
                    if len(kk) > 2:
                        # A cubic part-cost is supported by the representation,
                        # but this native polynomial interface is quadratic.
                        raise Refusal('cubic part cost')
                    cost[kk] = cost.get(kk, 0)+val
        groups.append((list(range(n)), [1<<i for i in range(n)], 0, 0, cost, transformed, True))
        kind = 'P'
        back = ends
    except Refusal:
        blocks, private, linking, structural = block_representation(len(binaries), obj, rows)
        if any(margins[j][0] >= 1 for j in structural):
            raise Refusal('ambiguous linking row')
        n = len(linking)
        back = []
        for block, jj in zip(blocks, private):
            vs = sorted(block)
            mapping = {v: {(i,):Q(1)} for i, v in enumerate(vs)}
            transformed = [(0, substitute(rows[j], mapping), margins[j]) for j in jj]
            switches = []
            for sw in vs:
                if not any(sw in r for r in linking):
                    continue
                if all(v == sw or any(rows[j] == {(v,):Q(1),(sw,):Q(-1)} for j in jj) for v in vs) and all(evaluate(rows[j], set()) <= 0 for j in jj):
                    switches.append(sw)
            sw = switches[0] if switches else None
            if sw is not None:
                vs = [sw]+[v for v in vs if v != sw]
                mapping = {v: {(i,):Q(1)} for i,v in enumerate(vs)}
                transformed = [(0, substitute(rows[j],mapping),margins[j]) for j in jj]
            supports = [sum(1<<i for i, row in enumerate(linking) if v in row) for v in vs]
            extra = 0 if sw is not None else 1<<n
            if extra:
                n += 1
            cost = substitute({m:c for m,c in obj.items() if m and m[0] in block}, mapping)
            groups.append((vs, supports, int(sw is not None), extra, cost, transformed, sw is not None))
            back.append(vs)
        kind = 'E'
    # All group costs share a common exact scale, including the P half costs.
    denominator = math.lcm(denominator, *(c.denominator for g in groups for c in g[4].values()))
    if sum(len(g[0])**2*(1+len(g[5])) for g in groups) > 2_000_000:
        raise Refusal('dense row storage')
    pool = PartitionPool(n, max(.001, budget.deadline-time.perf_counter()))
    offsets = []
    for vs, supports, fixed, extra, cost, transformed, omit in groups:
        if time.perf_counter() >= budget.deadline:
            raise Refusal('row conversion deadline')
        offsets.append(pool.summary()[0])
        native_rows = []
        for owner, p, (af, ap) in transformed:
            den = math.lcm(*(c.denominator for c in p.values())) if p else 1
            c, a, q = integers(p, len(vs), den)
            # The residual is integer in this row's scale. r > A is exactly
            # r > floor(A), including the strict equality/ambiguity boundary.
            native_rows.append((owner,c,a,q,math.floor(af*den),math.floor(ap*den)))
        pool.group(supports, fixed, extra, integers(cost, len(vs), denominator), native_rows, omit)
    summary = pool.summary()
    if not summary[3]:
        raise Refusal('ambiguous final exclusion')
    proposals = []
    # LP output proposes multipliers only; prove() corrects them over every column.
    remaining = budget.deadline-time.perf_counter()
    proposal_until = time.perf_counter()+max(0.,remaining)/4
    if remaining > .01:
        try:
            rr, cc, costs = pool.matrix()
        except ValueError as e:
            if 'LP storage' not in str(e):
                raise
        else:
            from scipy.optimize import linprog
            from scipy.sparse import csc_matrix
            matrix = csc_matrix((np.ones(len(rr)), (rr,cc)), shape=(n,len(costs)))
            lp = linprog(costs, A_eq=matrix, b_eq=np.ones(n), bounds=(0,None), method='highs', options={'time_limit':remaining/4, 'threads':1})
            if lp.eqlin.marginals is not None and np.isfinite(lp.eqlin.marginals).all():
                proposals.append([round(float(v)) for v in lp.eqlin.marginals])
    proposals.append(pool.ascent(max(0., proposal_until-time.perf_counter())))
    complete, bound, winner, scans = pool.prove(proposals)
    # Pending a checked root-bound adapter, interrupted certificates remain private.
    if not complete:
        raise Refusal('unfinished cover proof')
    selected = pool.winners(winner)
    ones = set()
    if kind == 'P':
        labels = {v: j for j, (cover, _, _) in enumerate(selected) for v in range(n) if cover>>v&1}
        ones = {v for v,(a,b) in back.items() if labels[a] != labels[b]}
    else:
        import bisect
        for index, (_, pattern, _) in zip(winner, selected):
            b = bisect.bisect_right(offsets,index)-1
            ones.update(v for i,v in enumerate(back[b]) if pattern>>i&1)
    original_ones = {binaries[i] for i in ones}
    values = [Q(int(i in original_ones)) for i in range(len(variables))]
    if carrier is not None:
        values[carrier] = evaluate(lift, original_ones)
        if Q(float(values[carrier])) != values[carrier]:
            raise Refusal('nonrepresentable carrier lift')
    for p,sense,_ in original:
        value = sum(c*math.prod(values[v] for v in m) for m,c in p.items())
        if (sense == '<=' and value>0) or (sense == '>=' and value<0) or (sense == '==' and value!=0):
            raise Refusal('winner source row')
    exact_obj = sum(c*math.prod(values[v] for v in m) for m,c in source_obj.items())
    if exact_obj != kappa+Q(bound,denominator*65536):
        raise Refusal('objective identity')
    from discopt.validation.feasibility import verify_point
    flat = np.array([float(v) for v in values])
    if not verify_point(model,flat,with_objective=True).ok:
        raise Refusal('native verification')
    value = float(sign*exact_obj)
    if Q(value) != sign*exact_obj:
        raise Refusal('nonrepresentable objective')
    if time.perf_counter() >= budget.deadline:
        raise Refusal('verification deadline')
    return SolveResult(status='optimal', objective=value, bound=value, gap=0.,
        x={v.name:np.array(float(x)).reshape(v.shape) for v,x in zip(variables,values)},
        wall_time=time.perf_counter()-budget.start,node_count=0,gap_certified=True,
        bound_valid=True,bound_source='exact_search',algorithm_route='partition-patterns',
        solver_stats={'partitionpatterns/columns':summary[0], 'partitionpatterns/search_scans':scans, 'partitionpatterns/enumeration_seconds':summary[5]} ,termination='gap')
