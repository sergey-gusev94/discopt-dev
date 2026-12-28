"""Additive polar-pair cone supports (default on after the minlp-bench decision; =0 is off).

Entry evidence: native SCIP supports move the powerflow0009p root bound and retain
an unseeded lnts50 incumbent. The in-house LP path is tested separately. The owner
is the minlp-bench polar-pair-cones topic; a feature-on suite and paired decision
run decide whether these switches graduate or are removed. No source row changes.
"""

from __future__ import annotations

import contextvars
import functools
import itertools
import math
import os
import sys
import time
from dataclasses import dataclass, field
from fractions import Fraction as F

import numpy as np

GRID = 65536
MAX_PREFILTER_WORK = 200000
MAX_VISITS = 2000000
MAX_TERMS = 32768
MAX_RATIONAL_BITS = 16384
# Share of the solve's time limit that row building and support separation may
# spend. Past it the feature adds no rows and separates no supports; the rows it
# already added stay valid, so only the extra strength is forgone.
WORK_FRACTION = 0.1
ACTIVE = contextvars.ContextVar("discopt_polar_active", default=False)
STATE = contextvars.ContextVar("discopt_polar_state", default=None)
BLOCKED = contextvars.ContextVar("discopt_polar_declined_solve", default=False)
ENTRY_CLOCK = contextvars.ContextVar("discopt_polar_entry_clock", default=None)
ROUTE_CLOCK = contextvars.ContextVar("discopt_polar_route_clock", default=None)
DEADLINE = contextvars.ContextVar("discopt_polar_deadline", default=None)
# One entry per Model.solve on the stack: None when an enclosing solve decided,
# else the context tokens to reset, the admitted State or None, and the gate time.
_SCOPES = contextvars.ContextVar("discopt_polar_scopes", default=())
# Every variable begin() can change. A solve entry records their values first
# and restores them if the entry fails before it completes.
SCOPE_VARS = (ACTIVE, STATE, BLOCKED, ENTRY_CLOCK, ROUTE_CLOCK, DEADLINE, _SCOPES)


def enabled():
    return any(
        os.environ.get(k, "1") == "1"
        for k in ("DISCOPT_POLAR_SHARING", "DISCOPT_POLAR_PAIR_CONES")
    )


# Read at import. With the switches off then, the solve entry calls nothing here.
AVAILABLE = enabled()


def charge(work, amount=1):
    if work is not None:
        work[0] -= amount
        if work[0] < 0:
            from discopt._relax.canonical_expr import RelaxationBuildAborted

            raise RelaxationBuildAborted("polar recognition work budget exhausted")


def _check_rational_bits(*sizes):
    # Each size is reserved before arithmetic, including unreduced integer
    # intermediates. The matching visit budget separately bounds call counts.
    if max(sizes) > MAX_RATIONAL_BITS:
        from discopt._relax.canonical_expr import RelaxationBuildAborted

        raise RelaxationBuildAborted("polar rational bit budget exhausted")


def _rational_sizes(value):
    sizes = value.numerator.bit_length(), value.denominator.bit_length()
    _check_rational_bits(*sizes)
    return sizes


def _rational_mul(a, b):
    an, ad = _rational_sizes(a)
    bn, bd = _rational_sizes(b)
    # Bound unreduced integer products before Fraction can compute them.
    _check_rational_bits(an + bn, ad + bd)
    return a * b


def _rational_add(a, b):
    an, ad = _rational_sizes(a)
    bn, bd = _rational_sizes(b)
    # Fraction's gcd reductions can only decrease these intermediate sizes.
    _check_rational_bits(max(an + bd, bn + ad) + 1, ad + bd)
    return a + b


def _rational_neg(value):
    _rational_sizes(value)
    return -value


def _rational_compare(a, b):
    an, ad = _rational_sizes(a)
    bn, bd = _rational_sizes(b)
    _check_rational_bits(an + bd, bn + ad)
    left = a.numerator * b.denominator
    right = b.numerator * a.denominator
    return (left > right) - (left < right)


_RationalSortKey = functools.cmp_to_key(_rational_compare)


def _match_sort_key(hit):
    coefs, const = hit[1]
    angle_key = (tuple((i, _RationalSortKey(v)) for i, v in coefs),
                 _RationalSortKey(const))
    return hit[0], angle_key, hit[2], hit[3]


def paired_groups(hits):
    """Yield only scale/angle groups containing both sine and cosine.

    Matches already reserve visits; MAX_TERMS <= 2**15 bounds this sort by
    64T fixed-size comparisons. Rational comparisons reserve their bit sizes.
    Sort a separate list so ordinary product and row construction keep order.
    """
    for key, group in itertools.groupby(sorted(hits, key=_match_sort_key),
                                        key=lambda hit: (hit[0], hit[1])):
        orientations = {"sin": set(), "cos": set()}
        for hit in group:
            orientations[hit[2]].add(hit[3])
        if all(orientations.values()):
            yield key, orientations


def affine(node, work=None, memo=None):
    """Exact coefficients of a flat canonical affine node, memoized by identity."""
    charge(work)
    if memo is None:
        memo = {}
    key = id(node)
    if key not in memo:
        memo[key] = _affine(node, work, memo)
    return memo[key]


def _affine(node, work, memo):
    # New rationals come only from finite binary64 values (at most 1075 bits)
    # or 0/1. Growth thereafter goes through the checked operations above.
    if node.kind == "var":
        return {int(node.payload): F(1)}, F(0)
    if node.kind == "const":
        if not math.isfinite(float(node.payload)):
            return None
        return {}, F(float(node.payload))
    if node.kind == "sum" and len(node.children) <= 8:
        coefs, const = node.payload
        if not math.isfinite(float(const)):
            return None
        out = {}
        c = F(float(const))
        for child, weight in zip(node.children, coefs):
            # Canonical sums are flat. Do not recursively rediscover affine
            # structure through a shared non-affine DAG.
            if child.kind not in ("var", "const"):
                return None
            a = affine(child, work, memo)
            if a is None or not math.isfinite(float(weight)):
                return None
            w = F(float(weight))
            c = _rational_add(c, _rational_mul(w, a[1]))
            for i, v in a[0].items():
                out[i] = _rational_add(out.get(i, F(0)), _rational_mul(w, v))
        return {i: v for i, v in out.items() if v}, c
    return None


def angle(node, work=None, memo=None):
    a = affine(node, work, memo)
    if a is None or not a[0]:
        return None
    coefs = tuple(sorted(a[0].items()))
    sign = 1 if coefs[0][1].numerator > 0 else -1
    if sign < 0:
        return (tuple((i, _rational_neg(v)) for i, v in coefs),
                _rational_neg(a[1])), sign
    return (coefs, a[1]), sign


def product(node, work=None, memo=None):
    """Bare scalar factors and one affine sin/cos, including stored scalar weights."""
    if node.kind != "prod" or len(node.children) > 4:
        return None
    scale = []
    trig = None
    scalar = F(1)
    charge(work)
    stack = [(node, 1)]
    seen = set()
    while stack:
        child, exp = stack.pop()
        if id(child) in seen:
            # Repeated factors cannot be a supported distinct-scale/trig
            # product. Refuse before revisiting any shared subgraph.
            return None
        seen.add(id(child))
        if exp != 1:
            return None
        if child.kind == "prod":
            charge(work, len(child.children))
            stack.extend(zip(child.children, child.payload[0]))
            continue
        if child.kind == "sum" and len(child.children) == 1 and child.payload[1] == 0:
            if not math.isfinite(float(child.payload[0][0])):
                return None
            scalar = _rational_mul(scalar, F(float(child.payload[0][0])))
            charge(work)
            stack.append((child.children[0], 1))
            continue
        if child.kind == "call" and child.payload in ("sin", "cos") and trig is None:
            trig = child
        else:
            a = affine(child, work, memo)
            if a is None:
                return None
            if not a[0]:
                scalar = _rational_mul(scalar, a[1])
            elif len(a[0]) == 1 and a[1] == 0:
                i, c = next(iter(a[0].items()))
                scale.append(i)
                scalar = _rational_mul(scalar, c)
            else:
                return None
    if (
        trig is None
        or not scalar
        or len(scale) not in (1, 2, 3)
        or len(set(scale)) != len(scale)
    ):
        return None
    key = angle(trig.children[0], work, memo)
    if key is None:
        return None
    return tuple(sorted(scale)), key[0], trig.payload, key[1], scalar, trig


def nodes(dag, work=None):
    # Account for materializing the snapshot before copying the intern table.
    # A nearly exhausted budget must not pay for a large unvisited suffix.
    count = len(dag._intern)
    charge(work, count)
    if count > MAX_VISITS:
        from discopt._relax.canonical_expr import RelaxationBuildAborted

        raise RelaxationBuildAborted("polar node budget exhausted")
    return dag.nodes


def recognitions(dag, work=None):
    """Native products plus bounded, exact distributive views of factored sums."""
    from discopt._relax.canonical_expr import CNode

    memo = {}
    for n in nodes(dag, work):
        charge(work, 1 + len(n.children))
        hit = product(n, work, memo)
        if hit is not None:
            yield hit
        if (
            n.kind != "prod"
            or len(n.children) != 2
            or tuple(n.payload[0]) != (1.0, 1.0)
        ):
            continue
        r, sm = n.children
        if r.kind == "sum":
            r, sm = sm, r
        if sm.kind != "sum" or not 1 < len(sm.children) <= 8:
            continue
        for ch in sm.children:
            virtual = CNode(
                "prod", ("polar_gate", r.key, ch.key), (r, ch), ((1.0, 1.0),)
            )
            hit = product(virtual, work, memo)
            if hit is not None:
                yield hit


@dataclass
class RawProbe:
    # Children precede parents. Depth and copy reservations share this scan.
    records: list = field(repr=False)
    depth: int
    raw_work: int
    copy_work: int


def prefilter(model):
    """One charged scalar-grammar walk, without shape or array expansion.

    Reserve variable/root/child collections, including duplicate references,
    before reading them. Keep a children-first record list for the private copy
    and compute depth on return from each node; shared DAGs are never expanded.
    """
    from discopt.modeling import core
    from discopt._flat_index import flat_index_in_shape

    work = MAX_PREFILTER_WORK - len(model._variables)
    if work < 0 or model._builder is not None:
        return None
    declared = {}
    size = 0
    for v in model._variables:
        if type(v) is not core.Variable or v.model is not model:
            return None
        size += int(v.size)
        if size > MAX_VISITS:
            return None
        declared[id(v)] = v
    work -= len(model._constraints) + (model._objective is not None)
    if work < 0:
        return None
    stack = []
    rows = []
    for c in model._constraints:
        if type(c) is not core.Constraint:
            return None
        rows.append(c)
        stack.append((c.body, False))
    if model._objective is not None:
        stack.append((model._objective.expression, False))
    records, depths, active, found = [], {}, set(), set()
    active_children = {}
    while stack:
        n, expanded = stack.pop()
        key = id(n)
        if key in depths:
            continue
        if expanded:
            children = active_children.pop(key)
            depths[key] = 1 + max((depths[id(ch)] for ch in children), default=0)
            records.append(n)
            active.remove(key)
            continue
        if key in active or getattr(n, "_discopt_atom", None) is not None:
            return None
        kind = type(n)
        if kind in (core.Constant, core.Parameter):
            if np.ndim(n.value) != 0 or (kind is core.Parameter and n.model is not model):
                return None
            children = ()
        elif kind is core.Variable:
            if key not in declared or n.shape != ():
                return None
            children = ()
        elif kind is core.IndexExpression:
            index = n.index if type(n.index) is tuple else (n.index,)
            if (type(n.base) is not core.Variable or id(n.base) not in declared
                    or len(index) > 32
                    or any(type(i) is not int or i.bit_length() > 64 for i in index)
                    or flat_index_in_shape(index, n.base.shape) is None):
                return None
            # The base is already reserved in the declared variable list. A
            # shaped variable is valid here only, never as a scalar operand.
            children = ()
        elif kind is core.BinaryOp:
            if type(n.op) is not str or len(n.op) > 8:
                return None
            children = (n.left, n.right)
        elif kind is core.UnaryOp:
            if type(n.op) is not str or len(n.op) > 8:
                return None
            children = (n.operand,)
        elif kind is core.FunctionCall:
            if type(n.func_name) is not str or len(n.func_name) > 64:
                return None
            if n.func_name in ("sin", "cos"):
                found.add(n.func_name)
            children = n.args
        elif kind is core.SumOverExpression:
            children = n.terms
        else:
            return None
        work -= len(children) + (kind is core.IndexExpression)
        if work < 0:
            return None
        active.add(key)
        active_children[key] = children
        stack.append((n, True))
        stack.extend((ch, False) for ch in children)
    if found != {"sin", "cos"}:
        return None
    # Declared array bases and unused columns also need private offset memos.
    records.extend(v for key, v in declared.items() if key not in depths)
    copy_work = [MAX_VISITS]
    raw = {id(n) for n in records}
    seen = set()
    for record in itertools.chain(records, rows,
                                   (model._objective,) if model._objective is not None else ()):
        _check_record(record, model, raw, seen, copy_work)
    return RawProbe(records, max(depths.values(), default=0),
                    MAX_PREFILTER_WORK - work, MAX_VISITS - copy_work[0])


def _check_record(record, model, raw, seen, work):
    """Bound shallow record copies and inspect their shared data once.

    Model metadata is never read or copied. Owner references must name this
    model; embedded expressions must belong to the reserved raw graph.
    """
    from discopt.modeling import core

    charge(work, 2 * len(record.__dict__))
    stack = list(record.__dict__.values())
    atoms = (type(None), bool, float, complex, core.VarType,
             core.ConstraintSense, core.ObjectiveSense, type(Ellipsis), str, bytes)
    while stack:
        value = stack.pop()
        charge(work)
        kind = type(value)
        if kind in atoms:
            continue
        if kind is int:
            if value.bit_length() > 64:
                charge(work, MAX_VISITS + 1)
        elif kind is core.Model:
            if value is not model:
                charge(work, MAX_VISITS + 1)
        elif isinstance(value, core.Expression):
            if id(value) not in raw:
                charge(work, MAX_VISITS + 1)
        elif id(value) in seen:
            continue
        elif kind is np.ndarray and not value.dtype.hasobject:
            charge(work, value.size + value.nbytes // 8 + 1)
        elif kind.__module__ == "numpy" and isinstance(value, np.generic) and not value.dtype.hasobject:
            charge(work, value.nbytes // 8 + 1)
        elif kind in (list, tuple, set, frozenset):
            charge(work, len(value))
            stack.extend(value)
        elif kind is dict:
            charge(work, 2 * len(value))
            for key, item in value.items():
                stack.extend((key, item))
        elif kind is slice:
            stack.extend((value.start, value.stop, value.step))
        else:
            charge(work, MAX_VISITS + 1)
        seen.add(id(value))


@dataclass
class State:
    model: object
    declared: tuple
    variables: tuple = field(init=False)
    acted: bool = False
    applicable: bool = False
    seconds: float = 0.0
    builds: int = 0
    separation_calls: int = 0
    plans: dict = field(default_factory=dict)
    build_rows: int = 0
    support_rows: int = 0
    work_limit: float = math.inf
    stopped: bool = False
    recognition_work: int = 0
    copy_work: int = 0

    def __post_init__(self):
        self.variables = tuple((v, int(v.size)) for v in self.model._variables)

    def spent(self):
        """Whether the feature adds no more rows or supports in this solve."""
        return self.stopped or self.seconds >= self.work_limit


def original_columns(state, ctx):
    """Certify the original flat prefix by variable object identity AND size.

    Native factorable reform appends variables and preserves these objects.
    Names, coincident bounds and approximate defining rows are not mappings.
    """
    known = getattr(ctx, "_polar_original_prefix", None)
    if known is not None:
        return known
    current = ctx.model._variables
    ok = (
        state is not None
        and len(current) >= len(state.variables)
        and all(
            v is current[k] and size == int(current[k].size)
            for k, (v, size) in enumerate(state.variables)
        )
    )
    ctx._polar_original_prefix = ok
    return ok


def binary_indices(model):
    from discopt._relax.model_utils import flat_variable_bounds

    lb, ub = flat_variable_bounds(model)
    out = set()
    off = 0
    for v in model._variables:
        for i in range(off, off + int(v.size)):
            if v.var_type.name == "BINARY" or (
                v.var_type.name == "INTEGER" and lb[i] >= 0 and ub[i] <= 1
            ):
                out.add(i)
        off += int(v.size)
    return out


def owns_gate_clock(model, entry):
    """Whether this owner, rather than its caller, must charge the outer gate."""
    pending = ENTRY_CLOCK.get()
    return pending is not None and pending[0] is model and pending[1] == entry


def current_deadline():
    """The original absolute solve deadline, shared by routes and certificates."""
    return DEADLINE.get()


def remaining_time_limit(limit, deadline):
    """Convert an absolute deadline at a legacy duration-only API boundary.

    A duration may cap an allocated slice, but never establishes a new deadline.
    Repeated boundary checks therefore cannot deduct elapsed time twice.
    """
    if deadline is None:
        return limit
    remaining = max(0.0, deadline - time.perf_counter())
    return remaining if limit is None else min(max(0.0, float(limit)), remaining)


def available_time(limit):
    return remaining_time_limit(limit, DEADLINE.get())


def reserved_deadline(reserve):
    deadline = DEADLINE.get()
    return None if deadline is None else deadline - reserve


def route_time_limit(model, limit, start, elapsed=0.0):
    """Charge a direct solve's gate without adding locals to its hot frame."""
    owner = ROUTE_CLOCK.get()
    if owner is not None and owner[0] is model and owner[1] == start:
        return remaining_time_limit(
            max(0.0, float(limit) - (time.perf_counter() - start)), DEADLINE.get()
        )
    return limit - elapsed


def solve_clock_start(model, entry, time_limit=None):
    """Keep the original reporting clock and establish its deadline once."""
    pending = ENTRY_CLOCK.get()
    if owns_gate_clock(model, entry):
        ENTRY_CLOCK.set(None)
        if entry == "solve_model":
            ROUTE_CLOCK.set((model, pending[2]))
        start = pending[2]
        # Leave invalid-input diagnostics to the owner's existing validator.
        try:
            limit = float(time_limit)
        except (TypeError, ValueError, OverflowError):
            limit = math.nan
        if limit >= 0 and DEADLINE.get() is None:
            DEADLINE.set(start + limit)
            state = STATE.get()
            if state is not None:
                state.work_limit = WORK_FRACTION * limit
        return start
    return time.perf_counter()


def recognition_clone(model, probe):
    """Copy only reserved expression records, never another model or metadata.

    Canonicalization reads scalar leaf data and writes only private record/offset
    caches. Leaf arrays and unrelated metadata are shared read-only; no generic
    deepcopy protocol, builder, model-owner walk or user-key insertion runs here.
    """
    from discopt.modeling import core
    source = core.Model()
    nodes = {id(node): node for node in probe.records}
    copies = {key: object.__new__(type(node)) for key, node in nodes.items()}
    for key, node in nodes.items():
        copied = copies[key]
        copied.__dict__ = node.__dict__.copy()
        for attr in ("left", "right", "operand", "base"):
            if hasattr(node, attr):
                setattr(copied, attr, copies[id(getattr(node, attr))])
        for attr in ("args", "terms"):
            if hasattr(node, attr):
                setattr(copied, attr, tuple(copies[id(n)] for n in getattr(node, attr)))
        if isinstance(node, (core.Variable, core.Parameter)):
            copied.model = source
    source._variables = [copies[id(v)] for v in model._variables]
    for row in model._constraints:
        copied = object.__new__(core.Constraint)
        copied.__dict__ = row.__dict__.copy()
        copied.body = copies[id(row.body)]
        source._constraints.append(copied)
    if model._objective is not None:
        source._objective = object.__new__(core.Objective)
        source._objective.__dict__ = model._objective.__dict__.copy()
        source._objective.expression = copies[id(model._objective.expression)]
    return source


def admission(model, *, gate_start):
    """Return scope state, releasing recognition data before the solver runs."""
    probe = prefilter(model)
    if not probe:
        return None
    from discopt._relax.canonical_expr import canonicalize
    from discopt._relax.model_utils import flat_variable_bounds

    # Canonicalization also fills model-local offset/shape/index memos. Keep
    # those writes private rather than changing later ordinary solves. The
    # canonical DAG is only an admission probe; no clone data enters State.
    source = recognition_clone(model, probe)

    def recognize(source):
        return canonicalize(source, max_work=MAX_VISITS, scalar_probe=True)

    # Size the private recursion stack by DAG depth, not expanded tree size.
    # Tree counts grow exponentially; depth needs only bounded-size integers.
    from discopt._relax.convexity.rules import _run_with_deep_recursion

    depth = probe.depth
    try:
        # Account for a deep caller as well as this graph. The lookup is bounded
        # by the caller's recursion limit and retains no caller frame.
        sys._getframe(max(0, sys.getrecursionlimit() - 8 * depth - 64))
    except ValueError:
        dag = recognize(source)
    else:
        dag = _run_with_deep_recursion(
            lambda: recognize(source),
            depth_need=max(sys.getrecursionlimit() + 1, min(4000 + 8 * depth, 1000000)),
        )
    work = [MAX_VISITS]
    matches = list(recognitions(dag, work))
    if len(matches) > MAX_TERMS:
        return None
    lb, ub = flat_variable_bounds(model)
    admitted = False
    binary = binary_indices(model)
    for (sc, a), orientations in paired_groups(matches):
        if os.environ.get("DISCOPT_POLAR_SHARING", "1") == "1" and any(
            len(signs) == 2 for signs in orientations.values()
        ):
            admitted = True
        if os.environ.get("DISCOPT_POLAR_PAIR_CONES", "1") == "1":
            if len(sc) == 2 or (
                len(sc) == 1 and (lb[sc[0]] >= 0 or ub[sc[0]] <= 0)
            ):
                admitted = True
            if (
                len(sc) == 3
                and sum(i in binary for i in sc) == 1
                and os.environ.get("DISCOPT_POLAR_PAIR_PERSPECTIVE", "1") == "1"
            ):
                admitted = True
    if not admitted:
        return None
    state = State(
        model,
        tuple(zip(map(float, lb), map(float, ub))),
        seconds=time.perf_counter() - gate_start,
    )
    state.recognition_work = MAX_VISITS - work[0]
    state.copy_work = probe.copy_work
    return state


def begin(model):
    """Decide admission at a public solve's entry; :func:`end` closes the scope.

    Called from the outermost frame of ``Model.solve``, which exists with the
    switches off too, and returns before the solve runs. A refused solve, like
    a solve with the switches off, therefore runs the ordinary solver in the
    ordinary frames: CPython 3.12's speed of unchanged code can depend on the
    call depth at which it runs, so any extra frame could change it. Only the
    outermost solve decides; nested solves inherit its decision.
    """
    if not enabled() or BLOCKED.get() or STATE.get() is not None:
        _SCOPES.set(_SCOPES.get() + (None,))
        return
    gate_start = time.perf_counter()
    try:
        state = admission(model, gate_start=gate_start)
    except Exception:
        # This optional gate must fail closed on unsupported input or an
        # unexpected recognition error; the ordinary solve then runs as usual.
        state = None
    seconds = time.perf_counter() - gate_start
    if state is None:
        # A refusal keeps the ordinary route budgets, including their setup
        # allowances: no polar clock or deadline is installed. The marker
        # reports the bounded gate cost separately.
        tokens = ((BLOCKED, BLOCKED.set(True)),)
    else:
        # The owner's solve clock starts before the gate, so the gate is
        # charged to the solve's own time limit.
        tokens = (
            (STATE, STATE.set(state)),
            (ACTIVE, ACTIVE.set(True)),
            (ENTRY_CLOCK, ENTRY_CLOCK.set((model, "solve", gate_start))),
            (DEADLINE, DEADLINE.set(DEADLINE.get())),
            (ROUTE_CLOCK, ROUTE_CLOCK.set(ROUTE_CLOCK.get())),
        )
    _SCOPES.set(_SCOPES.get() + ((tokens, state, seconds),))


def end(model):
    """Close the scope :func:`begin` opened and print the activity record.

    The tokens are reset even if the scope pop or another reset is interrupted.
    """
    scopes = _SCOPES.get()
    scope = scopes[-1]
    try:
        _SCOPES.set(scopes[:-1])
    finally:
        if scope is not None:
            _reset(scope[0])
    if scope is None:
        return
    tokens, state, seconds = scope
    if state is None:
        print(
            f"[feature] name=polarpair applicable=0 acted=0 seconds={seconds:.6f}",
            file=sys.stderr,
            flush=True,
        )
        return
    print(
        f"[feature] name=polarpair applicable={int(state.applicable)} acted={int(state.acted)} seconds={state.seconds:.6f}",
        file=sys.stderr,
        flush=True,
    )
    print(
        f"[polarpair] build_rows={state.build_rows} support_rows={state.support_rows} builds={state.builds} capped={int(state.seconds >= state.work_limit)} stopped={int(state.stopped)} recognition_work={state.recognition_work} copy_work={state.copy_work}",
        file=sys.stderr,
        flush=True,
    )


def _reset(tokens):
    """Reset each ``(var, token)`` pair, the last first; each reset runs even if
    a later one raises."""
    if tokens:
        try:
            var, token = tokens[-1]
            var.reset(token)
        finally:
            _reset(tokens[:-1])


def without_feature(fn, *args, **kwargs):
    """Call ``fn`` without the feature, as in a solve with the switches off.

    Used, from inside the function and only when :data:`ACTIVE` is set, for the
    root-relaxation fallback, which recovers a bound when the search has none,
    so a feature LP that produced no bound does not also cost the fallback, and
    for the native-kernel spec builds, which cannot use the rows. Outside an
    admitted solve those functions run in their ordinary frames.
    """
    token = ACTIVE.set(False)
    try:
        return fn(*args, **kwargs)
    finally:
        ACTIVE.reset(token)


def row_count():
    """Rows and supports this solve has added so far (0 outside a solve)."""
    state = STATE.get()
    return 0 if state is None else state.build_rows + state.support_rows


def use_polar_selection(milp):
    """Keep the polar rule on LPs already built with the feature.

    A stop is shared across solve contexts. Only earlier builds can carry
    polar metadata after a stop. Sharing alone leaves an empty specs list.
    """
    if not ACTIVE.get():
        return False
    state = STATE.get()
    return state is None or not state.stopped or hasattr(milp, "_polar_specs")


def stop_after_unbounded_node(rows_before):
    """Stop the feature after a node LP that carried new rows gave no bound.

    ``rows_before`` is :func:`row_count` before the node's solve. The feature
    stops only when that node's solve added rows or supports, so a node that
    carried none (rows built at earlier nodes, a spent share) leaves it running.
    Returns whether it stopped now; the caller then solves the node again
    without the feature, if time is left.
    """
    state = STATE.get()
    if not ACTIVE.get() or state is None or state.stopped or row_count() == rows_before:
        return False
    state.stopped = True
    return True


def direction(values):
    """Integer norm check certifies the actual dyadic direction, not its proposal."""
    vals = list(map(float, values))
    if not all(map(math.isfinite, vals)):
        return None
    m = max(map(abs, vals), default=0)
    if not m:
        return None
    norm = math.hypot(*(v / m for v in vals))
    k = tuple(math.trunc((v / m) / norm * GRID) for v in vals)
    if sum(v * v for v in k) > GRID * GRID:
        return None
    return tuple(F(v, GRID) for v in k)


def certified_row(coeffs, rhs=F(0)):
    """Accept only exactly representable final coefficients and side.

    No small nonzero term is silently dropped, including on unbounded columns.
    The coarse grid survives the LP sanitizer's thresholds. Sparse assembly is
    subsequently checked against this exact row before it becomes solver input.
    """
    out = {}
    for i, c in coeffs.items():
        if not c:
            continue
        try:
            a = float(c)
        except OverflowError:
            return None
        if not math.isfinite(a) or F(a) != c or abs(a) < 1e-5 or abs(a) > 1e6:
            return None
        out[int(i)] = a
    try:
        b = float(rhs)
    except OverflowError:
        return None
    if not math.isfinite(b) or F(b) != rhs or abs(b) > 1e6:
        return None
    return out, b


@dataclass
class Plan:
    """Box-independent recognition and native products, pinned for this solve."""

    dag: object
    products: tuple
    factored: tuple
    eligible: set
    canon: object
    flat: object = None
    monic: dict = field(default_factory=dict)

    def monomial(self, scales, trig):
        key = (scales, id(trig))
        if key not in self.monic:
            self.monic[key] = self.canon._prod(
                [(self.canon._var(i), 1.0) for i in scales] + [(trig, 1.0)]
            )
        return self.monic[key]


@dataclass
class RefusedPlan:
    """Pin a refused DAG so its identity cannot be recycled within this solve."""

    dag: object
    reason: str


def prepare(dag, state):
    """Cache every outcome and charge failed work against the solve budget."""
    from discopt._relax.canonical_expr import _Canonicalizer, RelaxationBuildAborted

    cached = state.plans.get(id(dag))
    if isinstance(cached, RefusedPlan):
        raise RelaxationBuildAborted(cached.reason)
    if cached is not None:
        return cached
    available = MAX_VISITS - state.recognition_work
    if available <= 0:
        # A global refusal is enough: do not retain arbitrarily many later DAGs.
        # In particular, do not even materialize dag.nodes after exhaustion.
        raise RelaxationBuildAborted("polar solve work budget exhausted")
    work = [available]
    try:
        charge(work)  # uncached plan setup, even for an empty DAG
        hits = list(recognitions(dag, work))
        if len(hits) > MAX_TERMS:
            raise RelaxationBuildAborted("polar term budget exhausted")
        eligible = {key for key, _ in paired_groups(hits)}
        canon = _Canonicalizer(dag.model, work_budget=work)
        canon._intern = dag._intern
        products = []
        factored = []
        # Snapshot: new monomials are interned below and must not extend this scan.
        for node in nodes(dag, work):
            hit = product(node, work)
            if hit is not None and (hit[0], hit[1]) in eligible:
                products.append((node, hit))
            if (
                node.kind != "prod"
                or len(node.children) != 2
                or tuple(node.payload[0]) != (1.0, 1.0)
            ):
                continue
            z, sm = node.children
            if z.kind == "sum":
                z, sm = sm, z
            if sm.kind != "sum" or not 1 < len(sm.children) <= 8:
                continue
            terms = tuple(canon._prod([(z, 1.0), (ch, 1.0)]) for ch in sm.children)
            matches = [product(t, work) for t in terms]
            if any(h is not None and (h[0], h[1]) in eligible for h in matches):
                factored.append((node, z, sm, terms))
                products.extend(
                    (t, h)
                    for t, h in zip(terms, matches)
                    if h is not None and (h[0], h[1]) in eligible
                )
        if len(products) > MAX_TERMS:
            raise RelaxationBuildAborted("polar exposed-term budget exhausted")
        # New native monomials cost at most a fixed number of operations per term.
        # Reserve those operations before adding any LP data.
        charge(work, 32 * len(products) + 32 * len(factored))
        canon._work_budget = None
        plan = Plan(dag, tuple(products), tuple(factored), eligible, canon)
    except RelaxationBuildAborted as error:
        state.plans[id(dag)] = RefusedPlan(dag, str(error))
        raise
    else:
        state.plans[id(dag)] = plan
        return plan
    finally:
        # A failed reservation consumes the remaining quota conservatively.
        # Actual scan/intern work is charged on every exit, not just success.
        state.recognition_work += available - max(0, work[0])


def relaxation_rep(ctx, plan, node):
    """Reuse the ordinary lift, or add a free LP-only graph coordinate.

    Do not call a bound-dependent native envelope builder for a new feature
    carrier: its box may have come from tolerance-accepted model rows. The
    aggregate identities and cones supply our additional coupling instead.
    """
    from discopt._relax.uniform_relax import LinForm

    old = ctx._rep.get(id(node))
    if old is not None:
        return old
    if node.kind in ("var", "const"):
        return ctx.rep(node)
    col = ctx.new_aux(-math.inf, math.inf)
    out = LinForm.col(col)
    ctx._rep[id(node)] = out
    if ctx.track_aux_exprs:
        from discopt._relax.canonical_expr import reconstruct

        ctx.aux_expr[col] = reconstruct(node, ctx.model, _flat=plan.flat)
    return out


def unit_col(ctx, plan, node, sc, scalar, trig):
    lt = relaxation_rep(ctx, plan, node)
    if not lt.const and len(lt.coeffs) == 1:
        i, c = next(iter(lt.coeffs.items()))
        if F(float(c)) == scalar:
            return i
    # A scaled nonlinear monomial can be kept as one factor by canonicalization.
    # Expose its monic product additively, retaining every original envelope.
    pure = plan.monomial(sc, trig)
    carrier = relaxation_rep(ctx, plan, pure)
    if carrier.const or len(carrier.coeffs) != 1:
        return None
    col, weight = next(iter(carrier.coeffs.items()))
    if weight != 1:
        return None
    coeffs = {j: F(float(v)) for j, v in lt.coeffs.items()}
    coeffs[col] = coeffs.get(col, F(0)) - scalar
    rows = [
        certified_row(coeffs, F(-float(lt.const))),
        certified_row({j: -v for j, v in coeffs.items()}, F(float(lt.const))),
    ]
    if any(r is None for r in rows):
        return None
    for row, rhs in rows:
        if row:
            ctx.add_row(row, rhs)
    return col


def radius_margin(lb, ub):
    """Bound-check allowance from validation.feasibility, on DECLARED bounds.

    For sign s, |r|-s*r <= 2 delta, with delta the allowed violation of
    that declared sign bound. Fractions include the stored tolerance constants.
    Inherited/FBBT signs are never premises of a generated support.
    """
    from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL

    sign = 1 if lb >= 0 else (-1 if ub <= 0 else 0)
    if not sign:
        return None
    bound = lb if sign > 0 else -ub
    if not math.isfinite(bound):
        return None
    # Factor two beyond the mathematical 2*delta also encloses the bound
    # checker's rounded multiply/add/subtract. All terms are nonnegative.
    q = 4 * (F(float(ABS_TOL)) + F(float(BOUND_REL_TOL)) * F(float(abs(bound))))
    v = float(q)
    if F(v) < q:
        v = math.nextafter(v, math.inf)
    return sign, F(v)


def declared_box(state, ctx, i):
    """Enclose every value accepted by the original variable-bound check."""
    if not original_columns(state, ctx) or i >= len(state.declared):
        return None
    from discopt.validation.feasibility import ABS_TOL, BOUND_REL_TOL

    lb, ub = state.declared[i]
    if not all(map(math.isfinite, (lb, ub))):
        return None
    # Double the exact bound allowance to enclose its rounded evaluation too.
    lo = F(lb) - 2 * (F(ABS_TOL) + F(BOUND_REL_TOL) * abs(F(lb)))
    hi = F(ub) + 2 * (F(ABS_TOL) + F(BOUND_REL_TOL) * abs(F(ub)))
    # A fixed binary grid keeps all following coefficient arithmetic exact.
    lo = F((lo * GRID).__floor__(), GRID)
    hi = F((hi * GRID).__ceil__(), GRID)
    if max(abs(lo), abs(hi)) > F(1e6):
        return None
    return lo, hi


def new_square(ctx, state, i):
    """Square secant over an acceptance-expanded DECLARED box, or refusal."""
    bb = declared_box(state, ctx, i)
    if bb is None:
        return None
    lo, hi = bb
    col = len(ctx.col_lb)
    proposal = certified_row({col: F(1), i: -(lo + hi)}, -lo * hi)
    if proposal is None:
        return None
    upper = max(lo * lo, hi * hi)
    value = float(upper)
    if F(value) < upper:
        value = math.nextafter(value, math.inf)
    col = ctx.new_aux(0.0, value)
    ctx.add_row(*proposal)
    # This row's only premise is the original declared bound checker. It never
    # uses a sign/box inferred from an approximate model equality or inequality.
    return col


def expose_factored_sums(ctx, plan):
    """Keep the source envelopes and add exact LP aggregate identities."""
    for node, z, sm, terms in plan.factored:
        lt = ctx._rep.get(id(node))
        if lt is None:
            continue
        co = {j: F(float(v)) for j, v in lt.coeffs.items()}
        const = F(float(lt.const))
        weights, offset = sm.payload
        for term_node, weight in zip(terms, weights):
            term = relaxation_rep(ctx, plan, term_node)
            w = F(float(weight))
            const -= w * F(float(term.const))
            for j, v in term.coeffs.items():
                co[j] = co.get(j, F(0)) - w * F(float(v))
        zlt = ctx.rep(z)
        const -= F(float(offset)) * F(float(zlt.const))
        for i, v in zlt.coeffs.items():
            co[i] = co.get(i, F(0)) - F(float(offset)) * F(float(v))
        for sg in (1, -1):
            row = certified_row({j: sg * v for j, v in co.items()}, -sg * const)
            if row and row[0]:
                ctx.add_row(*row)


def switched_allowance(state, ctx, z, factors):
    """Support side and square floors for every accepted switch value, or None.

    The switch needs a DECLARED lower bound of at least zero; a column that only
    counts as binary from its current bounds has no proved accepted range. Its
    acceptance-expanded declared box gives z >= -delta, and the factors' boxes
    give |x_k| <= X_k. Then ||(2P, 2Q, U_i - U_j)|| - (U_i + U_j) =
    (|z| - z)(x_i**2 + x_j**2) <= 2*delta*(X_i**2 + X_j**2), and
    U_k = z*x_k**2 >= -delta*X_k**2. Both hold for the verifier and the tree,
    whose box tolerance is smaller than the verifier's.
    """
    if not original_columns(state, ctx) or z >= len(state.declared):
        return None
    if not state.declared[z][0] >= 0:
        return None
    zb = declared_box(state, ctx, z)
    boxes = [declared_box(state, ctx, i) for i in factors]
    if zb is None or any(b is None for b in boxes):
        return None
    delta = max(F(0), -zb[0])
    squares = [max(lo * lo, hi * hi) for lo, hi in boxes]
    side = 2 * delta * sum(squares)
    b = float(side)
    if F(b) < side:
        b = math.nextafter(b, math.inf)
    return F(b), tuple(-delta * x2 for x2 in squares)


def build(ctx, dag):
    """Register existing product carriers and add LP-only sharing links/squares."""
    if not enabled() or not ACTIVE.get():
        return
    state = STATE.get()
    if state.spent():
        return
    start = time.perf_counter()
    groups = {}
    from discopt._relax.canonical_expr import RelaxationBuildAborted

    try:
        plan = prepare(dag, state)
    except RelaxationBuildAborted:
        state.seconds += time.perf_counter() - start
        return
    if plan.flat is None:
        # The ordinary builder already computes this list once for its analysis.
        plan.flat = ctx._analysis.flat_expr
    first_extra_row = len(ctx.rows)
    expose_factored_sums(ctx, plan)
    for node, hit in plan.products:
        sc, a, t, sg, c, trig = hit
        col = unit_col(ctx, plan, node, sc, c, trig)
        if col is not None and col >= ctx.n_orig:
            groups.setdefault((sc, a), []).append((t, sg if t == "sin" else 1, col))
    specs = []
    links = []
    switched = {}
    squares = {}
    counts = {"base": 0, "perspective": 0, "sharing": 0}
    binary = binary_indices(ctx.model)

    def square(i):
        # Native source-expression envelopes already exist at this hook. Never
        # infer a square definition from a tolerance-accepted model equality.
        if i not in squares:
            old = ctx.monomial_map.get((i, 2))
            squares[i] = (
                old
                if old is not None and old >= ctx.n_orig
                else new_square(ctx, state, i)
            )
        return squares[i]

    def diag(z, i, floor=F(0)):
        u = square(i)
        if u is None or z is None:
            return u
        if (z, i) not in switched:
            node = plan.canon._prod(
                [(plan.canon._var(z), 1.0), (plan.canon._var(i), 2.0)]
            )
            term = relaxation_rep(ctx, plan, node)
            if term.const or len(term.coeffs) != 1:
                return None
            w, c = next(iter(term.coeffs.items()))
            if c != 1 or w < ctx.n_orig:
                return None
            # A floor on a relaxation-only coordinate: z*x_i**2 >= -delta_z*X_i**2
            # for every accepted z >= -delta_z. No new source-box secants or
            # on/off hull rows are emitted by this feature.
            low = float(floor)
            if F(low) > floor:
                low = math.nextafter(low, -math.inf)
            ctx.col_lb[w] = max(low, ctx.col_lb[w])
            switched[z, i] = w
        return switched[z, i]

    for (sc, a), ts in groups.items():
        ps = [t for t in ts if t[0] == "cos"]
        qs = [t for t in ts if t[0] == "sin"]
        if not ps or not qs:
            continue
        p, q = ps[0], qs[0]
        state.applicable = True
        if os.environ.get("DISCOPT_POLAR_SHARING", "1") == "1":
            if any(t[2] != (q if t[0] == "sin" else p)[2] for t in ts):
                counts["sharing"] += 1
            for t in ts:
                r = q if t[0] == "sin" else p
                if t[2] != r[2]:
                    for sign in (1, -1):
                        row = certified_row(
                            {t[2]: F(sign), r[2]: F(-sign * t[1] * r[1])}
                        )
                        if row:
                            links.append(row)
        if os.environ.get("DISCOPT_POLAR_PAIR_CONES", "1") != "1":
            continue
        if len(sc) == 1:
            i = sc[0]
            # Only declared signs, not an inherited trig-dependent tightening.
            if not original_columns(state, ctx) or i >= len(state.declared):
                continue
            margin = radius_margin(*state.declared[i])
            if margin:
                sign, rhs = margin
                specs.append((p[2], q[2], q[1], i, sign, None, rhs))
                counts["base"] += 1
        else:
            zs = [i for i in sc if i in binary] if len(sc) == 3 else []
            if len(sc) == 3 and (
                len(zs) != 1 or os.environ.get("DISCOPT_POLAR_PAIR_PERSPECTIVE", "1") != "1"
            ):
                continue
            z = zs[0] if zs else None
            fs = [i for i in sc if i != z]
            if len(fs) != 2:
                continue
            rhs, floors = F(0), (F(0), F(0))
            if z is not None:
                paid = switched_allowance(state, ctx, z, fs)
                if paid is None:
                    continue
                rhs, floors = paid
            u, v = diag(z, fs[0], floors[0]), diag(z, fs[1], floors[1])
            if u is not None and v is not None and u >= ctx.n_orig and v >= ctx.n_orig:
                specs.append((p[2], q[2], q[1], u, None, v, rhs))
                counts["perspective" if z is not None else "base"] += 1
    for row, rhs in links:
        before = len(ctx.rows)
        ctx.add_row(row, rhs)
        if len(ctx.rows) > before and ctx.rows[-1] == (row, rhs):
            state.acted = True
    # These additions may consume this build box. Never inherit them onto a larger box.
    if len(ctx.rows) > first_extra_row:
        state.acted = True
    state.build_rows += len(ctx.rows) - first_extra_row
    ctx.root_box_rows.extend(range(first_extra_row, len(ctx.rows)))
    ctx.polar_specs = specs[:8192]
    ctx.polar_counts = counts
    state.seconds += time.perf_counter() - start
    state.builds += 1


def supports(specs, x):
    out = []
    for spec in specs:
        p, q, sg, u, sign, v = spec[:6]
        allowance = spec[6] if len(spec) > 6 else F(0)
        columns = (p, q, u) if v is None else (p, q, u, v)
        # Never overwrite two certified coefficients through a dict-key alias.
        if len(set(columns)) != len(columns):
            continue
        if v is None:
            d = direction((x[p], sg * x[q]))
            if d is None:
                continue
            coefs = {p: d[0], q: sg * d[1], u: F(-sign)}
        else:
            d = direction((2 * x[p], 2 * sg * x[q], x[u] - x[v]))
            if d is None:
                continue
            coefs = {p: 2 * d[0], q: 2 * sg * d[1], u: d[2] - 1, v: -d[2] - 1}
        row = certified_row(coefs, allowance)
        if row and sum(a * x[j] for j, a in row[0].items()) > row[1] + 1e-7:
            out.append(row)
        if len(out) >= 512:
            break
    return out


def separate(milp, res, backend, deadline, *, certify=None):
    """Append and verify actual CSR rows, then use the ordinary certified LP path."""
    specs = getattr(milp, "_polar_specs", ())
    if not specs or res is None or res.status != "optimal" or res.x is None:
        return res
    import scipy.sparse as sp

    state = STATE.get()
    start = time.perf_counter()
    if state and (state.separation_calls or state.spent()):
        return res
    if state:
        state.separation_calls += 1
    if state and math.isfinite(state.work_limit):
        # The feature's remaining time share also caps the support re-solves.
        cap = start + state.work_limit - state.seconds
        deadline = cap if deadline is None else min(deadline, cap)
    for _ in range(8):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        cuts = supports(specs, res.x)
        if not cuts:
            break
        rr = []
        cc = []
        vv = []
        rhs = []
        for k, (a, b) in enumerate(cuts):
            rhs.append(b)
            for j, c in a.items():
                rr.append(k)
                cc.append(j)
                vv.append(c)
        rows = sp.csr_matrix((vv, (rr, cc)), shape=(len(cuts), len(milp._c)))
        # Certify the final assembled sparse rows, including no coefficient loss.
        for k, (a, b) in enumerate(cuts):
            stored = rows.getrow(k)
            if dict(zip(map(int, stored.indices), map(float, stored.data))) != a:
                raise RuntimeError("polar support changed during sparse row assembly")
        milp._A_ub = (
            rows if milp._A_ub is None else sp.vstack((milp._A_ub, rows), format="csr")
        )
        milp._b_ub = (
            np.asarray(rhs) if milp._b_ub is None else np.concatenate((milp._b_ub, rhs))
        )
        if state:
            state.acted = True
            state.support_rows += len(cuts)
        tl = None if deadline is None else max(0.001, deadline - time.perf_counter())
        new = milp.solve(time_limit=tl, backend=backend)
        if (
            new is None
            or new.status != "optimal"
            or new.objective is None
            or new.bound is None
            or new.x is None
            or not math.isfinite(new.objective)
            or not math.isfinite(new.bound)
        ):
            break
        # The node consumer supplies its complete certificate rule. Standalone
        # callers conservatively require both raw and native safe bounds to hold.
        if certify is not None:
            old_bound, new_bound = certify(res), certify(new)
            if new_bound is None or (old_bound is not None and new_bound < old_bound):
                break
            stagnant = old_bound is not None and new_bound <= old_bound
        else:
            if (
                res.bound is not None
                and math.isfinite(res.bound)
                and new.bound < res.bound
            ):
                break
            old_safe = getattr(res, "safe_bound", None)
            new_safe = getattr(new, "safe_bound", None)
            if old_safe is not None and math.isfinite(old_safe):
                if (
                    new_safe is None
                    or not math.isfinite(new_safe)
                    or new_safe < old_safe
                ):
                    break
            stagnant = new.bound <= res.bound if res.bound is not None else False
        res = new
        if stagnant:
            break
    if state:
        state.seconds += time.perf_counter() - start
    return res
