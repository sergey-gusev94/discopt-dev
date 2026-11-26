"""Checked fixed-separation layout certificates; floating native proposals are untrusted.

The first route publishes only a complete exact-data certificate with a checked
double witness within 1e-9 absolute. Partial or unsupported attempts refuse. In
particular no unpaid partial bound escapes into the ordinary solver.
"""

from __future__ import annotations

import heapq
import math
import time
from collections import defaultdict
from fractions import Fraction as Q


class Refusal(Exception):
    """No certificate; the owning model and solve arguments remain unchanged."""


def require(condition):
    if not condition:
        raise Refusal


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise Refusal from error
    require(math.isfinite(value) and abs(value) <= 2**40)
    return Q(value)


def exact_float(value):
    out = float(value)
    require(math.isfinite(out) and Q(out) == value)
    return out


def down(value):
    out = float(value)
    require(math.isfinite(out))
    return math.nextafter(out, -math.inf) if Q(out) > value else out


def up(value):
    out = float(value)
    require(math.isfinite(out))
    return math.nextafter(out, math.inf) if Q(out) < value else out


class Budget:
    """Work counters that bound the attempt, and a wall-clock deadline.

    ``expired`` records that the deadline, not a counter, ended the attempt.
    ``recognition`` (optional) caps the visits of ``Layout``'s expression
    walk while it runs; without it the cap is tested only after the walk.
    """

    def __init__(self, seconds=2.0, recognition=None):
        self.started = time.perf_counter()
        self.deadline = self.started + seconds
        self.visits = self.qps = 0
        self.updates = 0
        self.expired = False
        self.recognition = recognition

    def step(self, count=1):
        self.visits += count
        require(self.visits <= 1000000)
        if time.perf_counter() >= self.deadline:
            self.expired = True
            raise Refusal()


class Layout:
    """A private immutable capture, including exact source rows and their lift."""

    def __init__(self, model, budget):
        from discopt.modeling.core import (
            BinaryOp,
            Constant,
            Constraint,
            ObjectiveSense,
            UnaryOp,
            Variable,
            VarType,
        )

        variables = model._variables
        require(0 < len(variables) <= 4096 and len(model._constraints) <= 8192)
        require(not model._builder_linear_blocks)
        require(
            model._builder_linear_objective is None and model._builder_quadratic_objective is None
        )
        require(not getattr(model._objective, "_is_placeholder", False))
        require(all(type(c) is Constraint for c in model._constraints))
        require(model._objective is not None and model._objective.sense == ObjectiveSense.MINIMIZE)
        require(all(type(v) is Variable and v.shape == () for v in variables))
        require(all(getattr(v.lb, "ndim", 0) == getattr(v.ub, "ndim", 0) == 0 for v in variables))
        self.variables = tuple(variables)
        self.bounds = [(float(v.lb), float(v.ub)) for v in variables]
        require(
            all(not math.isnan(lo) and not math.isnan(hi) and lo <= hi for lo, hi in self.bounds)
        )
        self.binaries = {i for i, v in enumerate(variables) if v.var_type == VarType.BINARY}
        require(
            self.binaries
            and all(v.var_type in (VarType.BINARY, VarType.CONTINUOUS) for v in variables)
        )
        require(all(self.bounds[i] == (0.0, 1.0) for i in self.binaries))
        ids = {id(v): i for i, v in enumerate(variables)}
        memo = {}
        stored_bytes = 0

        def add(a, b, scale=Q(1)):
            result = dict(a)
            for k, v in b.items():
                result[k] = result.get(k, Q(0)) + scale * v
                if result[k] == 0:
                    del result[k]
            require(len(result) <= 4096)
            return result

        def multiply(a, b):
            require(len(a) * len(b) <= 4096)
            result = {}
            for i, c in a.items():
                for j, d in b.items():
                    k = tuple(sorted(i + j))
                    require(len(k) <= 2)
                    result[k] = result.get(k, Q(0)) + c * d
            return {k: v for k, v in result.items() if v}

        def polynomial(root):
            nonlocal stored_bytes
            stack = [(root, False, 0)]
            while stack:
                node, ready, depth = stack.pop()
                budget.step()
                require(budget.recognition is None or budget.visits <= budget.recognition)
                # The walk is iterative. Flat sums from file readers can be
                # represented by deep binary DAGs without requiring recursion.
                require(depth <= 4096)
                ident = id(node)
                if ident in memo:
                    continue
                if type(node) is Variable:
                    require(ident in ids)
                    memo[ident] = {(ids[ident],): Q(1)}
                elif type(node) is Constant:
                    require(node.value.size == 1)
                    memo[ident] = {(): number(node.value)}
                else:
                    require(type(node) in (BinaryOp, UnaryOp))
                    children = [node.left, node.right] if type(node) is BinaryOp else [node.operand]
                    if not ready:
                        stack.append((node, True, depth))
                        stack.extend((child, False, depth + 1) for child in children)
                        continue
                    parts = [memo[id(child)] for child in children]
                    if type(node) is UnaryOp:
                        require(node.op == "neg")
                        result = {k: -v for k, v in parts[0].items()}
                    elif node.op in ("+", "-"):
                        result = add(parts[0], parts[1], Q(1) if node.op == "+" else Q(-1))
                    elif node.op == "*":
                        result = multiply(*parts)
                    elif node.op == "**":
                        require(set(parts[1]) <= {()} and parts[1].get((), Q(0)) in (0, 1, 2))
                        exponent = parts[1].get((), Q(0))
                        result = (
                            {(): Q(1)}
                            if exponent == 0
                            else parts[0]
                            if exponent == 1
                            else multiply(parts[0], parts[0])
                        )
                    else:
                        raise Refusal
                    require(
                        all(
                            max(v.numerator.bit_length(), v.denominator.bit_length()) <= 16384
                            for v in result.values()
                        )
                    )
                    memo[ident] = result
                stored_bytes += sum(
                    96
                    + (abs(v.numerator).bit_length() + v.denominator.bit_length()) // 8
                    + 8 * len(k)
                    for k, v in memo[ident].items()
                )
                require(stored_bytes <= 32 * 1024 * 1024)
            return memo[id(root)]

        self.objective = dict(polynomial(model._objective.expression))
        centers = {k[0] for k, v in self.objective.items() if len(k) == 2}
        require(centers and len(centers) <= 32)
        require(all(len(k) < 2 or (k[0] == k[1] and v > 0) for k, v in self.objective.items()))
        require(not (centers & self.binaries))
        rows = []
        for con in model._constraints:
            poly = dict(polynomial(con.body))
            require(all(len(k) <= 1 for k in poly))
            rhs = number(con.rhs) - poly.pop((), Q(0))
            row = {k[0]: v for k, v in poly.items() if v}
            sense = getattr(con.sense, "value", con.sense)
            require(sense in ("<=", ">=", "=="))
            if sense == ">=":
                row = {i: -v for i, v in row.items()}
                rhs = -rhs
            rows.append((row, rhs, sense == "=="))
        self.rows = tuple(rows)
        self.partitions = []
        owner = {}
        used = set()
        for k, (row, rhs, equality) in enumerate(rows):
            if equality and len(row) == 4 and set(row) <= self.binaries:
                a = next(iter(row.values()))
                if a and rhs == a and set(row.values()) == {a}:
                    require(not (set(row) & set(owner)))
                    owner.update({b: len(self.partitions) for b in row})
                    self.partitions.append(tuple(sorted(row)))
                    used.add(k)
        require(set(owner) == self.binaries and len(self.partitions) <= 120)
        copies = {}
        for k, (row, rhs, equality) in enumerate(rows):
            if k in used or equality or rhs or len(row) != 2:
                continue
            bs = set(row) & self.binaries
            if len(bs) != 1:
                continue
            b = next(iter(bs))
            v = next(iter(set(row) - bs))
            if v not in centers and row[v] > 0 and row[b] < 0:
                require(v not in copies and self.bounds[v][0] == 0)
                copies[v] = (b, -row[b] / row[v])
                used.add(k)
        copy_center = {}
        caps = defaultdict(list)
        for k, (row, rhs, equality) in enumerate(rows):
            if k in used or not equality or rhs or len(row) != 5:
                continue
            cc = set(row) & centers
            if len(cc) != 1:
                continue
            v = next(iter(cc))
            cp = set(row) - cc
            require(cp <= set(copies) and all(row[i] == -row[v] for i in cp))
            bs = {copies[i][0] for i in cp}
            require(len(bs) == 4 and len({owner[b] for b in bs}) == 1)
            link_caps = [copies[i][1] for i in cp]
            effective = [
                min(copies[i][1], Q(self.bounds[i][1]))
                if math.isfinite(self.bounds[i][1])
                else copies[i][1]
                for i in cp
            ]
            require(len(set(link_caps)) == len(set(effective)) == 1)
            for i in cp:
                require(i not in copy_center)
                copy_center[i] = v
            caps[v].append(effective[0])
            used.add(k)
        require(set(copy_center) == set(copies))
        self.centers = tuple(sorted(centers))
        index = {v: i for i, v in enumerate(self.centers)}
        self.lo = []
        self.hi = []
        for v in self.centers:
            lo, hi = self.bounds[v]
            number(lo)
            number(hi)
            if caps[v]:
                lo = max(lo, 0.0)
                hi = min(hi, *(exact_float(x) for x in caps[v]))
            require(lo <= hi)
            self.lo.append(lo)
            self.hi.append(hi)
        self.relations = {}
        for k, (row, rhs, equality) in enumerate(rows):
            if k in used or equality or len(row) != 3:
                continue
            bs = set(row) & self.binaries
            if not bs:
                continue
            require(len(bs) == 1)
            b = next(iter(bs))
            ij = set(row) - bs
            require(len(ij) == 2 and sum(row[i] for i in ij) == 0)
            i = next(i for i in ij if row[i] > 0)
            j = next(i for i in ij if row[i] < 0)
            a = row[i]
            if ij <= centers:
                require(row[b] > 0)
                d = (row[b] - rhs) / a
                require(rhs >= a * (Q(self.hi[index[i]]) - Q(self.lo[index[j]])))
            else:
                require(ij <= set(copies) and rhs == 0 and all(copies[v][0] == b for v in ij))
                d = row[b] / a
                i, j = copy_center[i], copy_center[j]
            require(d > 0 and b not in self.relations)
            self.relations[b] = (index[i], index[j], exact_float(d))
            used.add(k)
        require(set(self.relations) == self.binaries)
        absolute = defaultdict(list)
        for k, (row, rhs, equality) in enumerate(rows):
            if k in used:
                continue
            require(not equality and not rhs and len(row) == 3)
            aux = set(row) - centers
            require(len(aux) == 1)
            s = next(iter(aux))
            require(s not in self.binaries and s not in copies and row[s] < 0)
            pair = {i: row[i] / (-row[s]) for i in set(row) & centers}
            require(len(pair) == 2 and set(pair.values()) == {Q(-1), Q(1)})
            absolute[s].append(pair)
            used.add(k)
        self.absolute = {}
        self.edges = []
        for s, rr in absolute.items():
            require(len(rr) == 2 and rr[0] == {i: -v for i, v in rr[1].items()})
            lo, hi = self.bounds[s]
            require(lo <= 0 and hi == math.inf and self.objective.get((s,), Q(0)) >= 0)
            i, j = sorted(rr[0])
            self.absolute[s] = (i, j)
            self.edges.append((index[i], index[j], exact_float(self.objective.get((s,), Q(0)))))
        require(used == set(range(len(rows))))
        require(centers | self.binaries | set(copies) | set(absolute) == set(range(len(variables))))
        require(all(self.objective.get((i,), Q(0)) == 0 for i in self.binaries | set(copies)))
        self.copy_center = copy_center
        self.copies = copies
        self.c = [exact_float(self.objective[(v, v)]) for v in self.centers]
        self.e = [exact_float(self.objective.get((v,), Q(0))) for v in self.centers]
        self.constant = self.objective.get((), Q(0))
        exact_float(self.constant)
        parent = list(range(len(centers)))

        def find(v):
            while parent[v] != v:
                v = parent[v]
            return v

        def join(i, j):
            parent[find(i)] = find(j)

        for i, j, _ in self.edges:
            join(i, j)
        groups = []
        for bs in self.partitions:
            pairs = defaultdict(list)
            for b in bs:
                i, j, d = self.relations[b]
                pairs[tuple(sorted((i, j)))].append((i, j, d))
                join(i, j)
            require(len(pairs) == 2)
            group = []
            for pair in sorted(pairs):
                rr = pairs[pair]
                require(len(rr) == 2 and rr[0] == (rr[1][1], rr[1][0], rr[1][2]))
                group.extend(rr)
            require(len(set(v for i, j, _ in group for v in (i, j))) == 4)
            groups.append(group)
        graph = defaultdict(set)
        for g in groups:
            i, j = find(g[0][0]), find(g[2][0])
            require(i != j)
            graph[i].add(j)
            graph[j].add(i)
        color = {}
        for v in range(len(centers)):
            r = find(v)
            if r in color:
                continue
            color[r] = 0
            stack = [r]
            while stack:
                i = stack.pop()
                for j in graph[i]:
                    if j in color:
                        require(color[j] != color[i])
                    else:
                        color[j] = 1 - color[i]
                        stack.append(j)
        require(max(sum(color[find(v)] == a for v in range(len(centers))) for a in (0, 1)) <= 16)
        self.groups = [g if color[find(g[0][0])] == 0 else g[2:] + g[:2] for g in groups]
        self.n = len(centers)
        require(budget.visits <= 200000)

    def value(self, x):
        return (
            self.constant
            + sum(Q(c) * z * z + Q(e) * z for c, e, z in zip(self.c, self.e, x))
            + sum(Q(w) * abs(x[i] - x[j]) for i, j, w in self.edges)
        )

    def feasible(self, rows, x):
        return all(Q(lo) <= z <= Q(hi) for lo, hi, z in zip(self.lo, self.hi, x)) and all(
            x[j] - x[i] >= Q(d) for i, j, d in rows
        )

    def lift(self, point):
        x = [0.0] * len(self.variables)
        for i, v in enumerate(self.centers):
            x[v] = point[i]
        selected = set()
        for bs in self.partitions:
            b = next(
                (
                    b
                    for b in bs
                    if Q(point[self.relations[b][1]]) - Q(point[self.relations[b][0]])
                    >= Q(self.relations[b][2])
                ),
                None,
            )
            require(b is not None)
            x[b] = 1.0
            selected.add(b)
        for v, (b, _) in self.copies.items():
            x[v] = x[self.copy_center[v]] if b in selected else 0.0
        for s, (i, j) in self.absolute.items():
            x[s] = up(abs(Q(x[i]) - Q(x[j])))
        q = list(map(Q, x))
        require(
            all(
                (not math.isfinite(lo) or z >= Q(lo)) and (not math.isfinite(hi) or z <= Q(hi))
                for (lo, hi), z in zip(self.bounds, q)
            )
        )
        for row, rhs, equality in self.rows:
            v = sum(a * q[i] for i, a in row.items())
            require(v == rhs if equality else v <= rhs)
        value = sum(a * math.prod(q[i] for i in key) for key, a in self.objective.items())
        return x, value


def dual(p, rows, tau, mu, budget):
    """Exact evaluation on stored doubles; native proposals have no authority."""
    require(len(tau) == len(p.edges) and len(mu) == len(rows))
    b = [Q(0)] * p.n
    for (i, j, w), t in zip(p.edges, tau):
        require(math.isfinite(t))
        t = Q(max(-w, min(w, t)))
        b[i] += t
        b[j] -= t
    value = p.constant
    for (i, j, d), m in zip(rows, mu):
        require(math.isfinite(m))
        m = Q(max(0.0, m))
        b[i] += m
        b[j] -= m
        value += m * Q(d)
    for c, e, lo, hi, bi in zip(p.c, p.e, p.lo, p.hi, b):
        c, t = Q(c), Q(e) + bi
        z = max(Q(lo), min(Q(hi), -t / (2 * c)))
        value += c * z * z + t * z
    budget.step(len(rows) + len(p.edges) + p.n)
    require(max(value.numerator.bit_length(), value.denominator.bit_length()) <= 16384)
    return value


def empty(p, rows, budget):
    arcs = (
        list(rows)
        + [(p.n, i, lo) for i, lo in enumerate(p.lo)]
        + [(i, p.n, -hi) for i, hi in enumerate(p.hi)]
    )
    dist = [Q(0)] * (p.n + 1)
    for _ in range(p.n + 1):
        next_dist = list(dist)
        for i, j, d in arcs:
            next_dist[j] = max(next_dist[j], dist[i] + Q(d))
        budget.step(len(arcs))
        if next_dist == dist:
            return False
        dist = next_dist
    return True


def polish(p, rows, proposal, budget):
    """Recover a rational active-face minimizer and check its exact dual."""
    n = p.n
    root = n
    for tol in (1e-4, 1e-6, 1e-8):
        budget.step()
        parent = list(range(n + 1))
        offset = [Q(0)] * (n + 1)

        def find(i):
            if parent[i] != i:
                old = parent[i]
                parent[i] = find(old)
                offset[i] += offset[old]
            return parent[i]

        consistent = True

        def join(i, j, d):
            nonlocal consistent
            a, b = find(i), find(j)
            shift = Q(d) + offset[i] - offset[j]
            if a == b:
                consistent &= shift == 0
            else:
                parent[b] = a
                offset[b] = shift

        for i in range(n):
            if abs(proposal[i] - p.lo[i]) < tol:
                join(root, i, p.lo[i])
            if abs(proposal[i] - p.hi[i]) < tol:
                join(root, i, p.hi[i])
        for i, j, d in rows:
            if abs(proposal[j] - proposal[i] - d) < tol:
                join(i, j, d)
        for i, j, _ in p.edges:
            if abs(proposal[i] - proposal[j]) < tol:
                join(i, j, 0)
        if not consistent:
            continue
        for i in range(n + 1):
            find(i)
        c = [Q(0)] * (n + 1)
        e = [Q(0)] * (n + 1)
        base = [Q(0)] * (n + 1)
        for i in range(n):
            c[parent[i]] += Q(p.c[i])
            e[parent[i]] += 2 * Q(p.c[i]) * offset[i] + Q(p.e[i])
        for i, j, w in p.edges:
            if parent[i] != parent[j]:
                t = Q(w if proposal[i] > proposal[j] else -w)
                e[parent[i]] += t
                e[parent[j]] -= t
        for i in range(n + 1):
            if parent[i] == i:
                base[i] = (
                    -offset[root] if i == parent[root] else -e[i] / (2 * c[i]) if c[i] else Q(0)
                )
        x = [base[parent[i]] + offset[i] for i in range(n)]
        if not p.feasible(rows, x):
            continue
        h = [2 * Q(p.c[i]) * x[i] + Q(p.e[i]) for i in range(n)] + [Q(0)]
        cap = Q(1) + sum(abs(v) for v in h) + sum(2 * Q(w) for _, _, w in p.edges)
        graph = [[] for _ in range(n + 3)]
        net = [Q(0)] * (n + 1)
        handles = []

        def add(i, j, capacity):
            k = len(graph[i])
            rev = len(graph[j])
            graph[i].append([j, rev, capacity])
            graph[j].append([i, k, Q(0)])
            return k

        def arc(i, j, low, high, kind, index):
            k = add(i, j, high - low)
            net[i] += low
            net[j] -= low
            handles.append((i, k, low, high - low, kind, index))

        tau = [Q(0)] * len(p.edges)
        mu = [Q(0)] * len(rows)
        for k, (i, j, w) in enumerate(p.edges):
            if x[i] == x[j]:
                arc(i, j, Q(-w), Q(w), 0, k)
            else:
                tau[k] = Q(w if x[i] > x[j] else -w)
                h[i] += tau[k]
                h[j] -= tau[k]
        for k, (i, j, d) in enumerate(rows):
            if x[j] - x[i] == Q(d):
                arc(i, j, Q(0), cap, 1, k)
        for i in range(n):
            if x[i] == Q(p.lo[i]):
                arc(root, i, Q(0), cap, 2, i)
            if x[i] == Q(p.hi[i]):
                arc(i, root, Q(0), cap, 2, i)
            h[root] -= h[i]
        src, sink = n + 1, n + 2
        needed = Q(0)
        for i in range(n + 1):
            demand = -h[i] - net[i]
            if demand > 0:
                add(src, i, demand)
                needed += demand
            elif demand < 0:
                add(i, sink, -demand)

        def send(i, amount, seen):
            if i == sink:
                return amount
            seen.add(i)
            for edge in graph[i]:
                j, rev, capacity = edge
                if capacity > 0 and j not in seen:
                    got = send(j, min(amount, capacity), seen)
                    if got:
                        edge[2] -= got
                        graph[j][rev][2] += got
                        return got
            return Q(0)

        for _ in range(32768):
            budget.step()
            if not needed:
                break
            got = send(src, needed, set())
            if not got:
                break
            needed -= got
        if needed:
            continue
        for i, k, low, capacity, kind, index in handles:
            flow = low + capacity - graph[i][k][2]
            if kind == 0:
                tau[index] = flow
            elif kind == 1:
                mu[index] = flow
        b = [Q(0)] * n
        lower = p.constant
        for (i, j, w), t in zip(p.edges, tau):
            require(-Q(w) <= t <= Q(w))
            b[i] += t
            b[j] -= t
        for (i, j, d), m in zip(rows, mu):
            require(m >= 0)
            b[i] += m
            b[j] -= m
            lower += m * Q(d)
        for i in range(n):
            z = max(Q(p.lo[i]), min(Q(p.hi[i]), -(Q(p.e[i]) + b[i]) / (2 * Q(p.c[i]))))
            lower += Q(p.c[i]) * z * z + (Q(p.e[i]) + b[i]) * z
        if lower == p.value(x):
            return x, lower, parent, offset
    return None


def rounded(p, rows, polished):
    point, _, parent, offsets = polished
    out = [0.0] * p.n
    for r in set(parent):
        members = [i for i in range(p.n) if parent[i] == r]
        if not members:
            continue
        mag = max(1.0, *(abs(float(point[i])) for i in members))
        step = math.ldexp(1.0, math.frexp(mag)[1] - 51)
        base = point[members[0]] - offsets[members[0]]
        t = Q(round(float(base) / step) * step)
        if parent[p.n] == r:
            t = -offsets[p.n]
        for i in members:
            out[i] = exact_float(t + offsets[i])
    require(p.feasible(rows, list(map(Q, out))))
    return out


def search(p, budget, proposal=None):
    if proposal is None:
        from discopt._rust import rectangle_layout_proposal_py as proposal

    def solve(rows, parent=None, sweeps=32):
        budget.step()
        budget.qps += 1
        require(budget.qps <= 512)
        budget.updates += sweeps * (len(p.edges) + len(rows))
        require(budget.updates <= 1000000)
        if empty(p, rows, budget):
            return None
        answer = proposal(
            p.c,
            p.e,
            p.lo,
            p.hi,
            p.edges,
            rows,
            parent[1] if parent else [],
            parent[2] if parent else [],
            sweeps,
        )
        require(answer is not None)
        x, tau, mu = answer
        require(len(x) == p.n and all(math.isfinite(z) for z in x))
        return x, tau, mu, dual(p, rows, tau, mu, budget)

    root = solve([])
    require(root is not None)
    heap = [(float(root[3]), 0, {}, [], root, root[3])]
    serial = 0
    upper = None
    incumbent = None
    terminal = []
    maps = 0
    while heap:
        budget.step()
        _, _, mapping, rows, state, lower = heapq.heappop(heap)
        if upper is not None and lower >= upper:
            continue
        maps += 1
        require(maps <= 4096)
        branch = None
        worst = 1e-8
        for g, group in enumerate(p.groups):
            if g not in mapping:
                overlap = min(d - state[0][j] + state[0][i] for i, j, d in group)
                if overlap > worst:
                    worst = overlap
                    branch = g
        if branch is None:
            exact = polish(p, rows, state[0], budget)
            if exact is None:
                state = solve(rows, state, 128)
                require(state is not None)
                lower = max(lower, state[3])
                exact = polish(p, rows, state[0], budget)
            if exact is not None:
                all_rows = list(rows)
                for group in p.groups:
                    r = next((r for r in group if exact[0][r[1]] - exact[0][r[0]] >= Q(r[2])), None)
                    if r is None:
                        break
                    all_rows.append(r)
                else:
                    point = rounded(p, all_rows, exact)
                    v = p.value(list(map(Q, point)))
                    if upper is None or v < upper:
                        upper = v
                        incumbent = point
                    terminal.append(exact[1])
                    continue
            branch = next((g for g in range(len(p.groups)) if g not in mapping), None)
            if branch is None:
                terminal.append(lower)
                continue
        for k in range(4):
            child_map = dict(mapping)
            child_map[branch] = k
            child_rows = rows + [p.groups[branch][k]]
            if k >= 2:
                child_rows += [(i, j, -d) for i, j, d in p.groups[branch][:2]]
            child = solve(child_rows, state, 8)
            if child is None:
                continue
            child_lower = max(lower, child[3])
            if upper is None or child_lower < upper:
                serial += 1
                heapq.heappush(
                    heap, (float(child_lower), serial, child_map, child_rows, child, child_lower)
                )
    require(incumbent is not None)
    return incumbent, min([upper] + terminal), maps
