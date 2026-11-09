"""Additive polar-pair cone supports (default off, minlp-bench code-panel candidate).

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
ACTIVE = contextvars.ContextVar("discopt_polar_safe_trig", default=False)
STATE = contextvars.ContextVar("discopt_polar_state", default=None)
BLOCKED = contextvars.ContextVar("discopt_polar_declined_solve", default=False)
ENTRY_CLOCK = contextvars.ContextVar("discopt_polar_entry_clock", default=None)
DEADLINE = contextvars.ContextVar("discopt_polar_deadline", default=None)


def enabled():
    return any(
        os.environ.get(k) == "1"
        for k in ("DISCOPT_POLAR_SHARING", "DISCOPT_POLAR_PAIR_CONES")
    )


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


def prefilter(model):
    """Bound raw variable/root/child references, including duplicate edges.

    Reserve each collection before reading it or extending the stack. Every
    popped reference has already been charged, whether its node is new or not.
    The same allowance covers row-type checks; no later raw row scan is needed.
    """
    from discopt.modeling.core import (
        Constraint, Constant, Variable, Parameter, IndexExpression, BinaryOp,
        UnaryOp, FunctionCall, MatMulExpression, SumExpression, SumOverExpression,
    )
    native = (Constant, Variable, Parameter, IndexExpression, BinaryOp, UnaryOp,
              FunctionCall, MatMulExpression, SumExpression, SumOverExpression)

    work = MAX_PREFILTER_WORK - len(model._variables)
    if work < 0:
        return False
    size = 0
    for v in model._variables:
        size += int(v.size)
        if size > MAX_VISITS:
            return False
    work -= len(model._constraints) + (model._objective is not None)
    if work < 0:
        return False
    stack = []
    for c in model._constraints:
        # The ordinary solver lowers GDP/logic rows later. Leave unsupported
        # rows to that solver without canonicalizing or copying them here.
        if not isinstance(c, Constraint):
            return False
        stack.append(c.body)
    if model._objective is not None:
        stack.append(model._objective.expression)
    seen = set()
    found = set()
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        if type(n) not in native:
            return False
        op = getattr(n, "op", None)
        if op is not None and (type(op) is not str or len(op) > 8):
            return False
        name = getattr(n, "func_name", None)
        if name is not None and (type(name) is not str or len(name) > 64):
            return False
        if name in ("sin", "cos"):
            found.add(name)
        if hasattr(n, "left") and hasattr(n, "right"):
            work -= 2
            if work < 0:
                return False
            stack.extend((n.left, n.right))
        if isinstance(n, IndexExpression):
            work -= 1
            if work < 0:
                return False
            stack.append(n.base)
        if hasattr(n, "operand"):
            work -= 1
            if work < 0:
                return False
            stack.append(n.operand)
        if hasattr(n, "args"):
            work -= len(n.args)
            if work < 0:
                return False
            stack.extend(n.args)
        if hasattr(n, "terms"):
            work -= len(n.terms)
            if work < 0:
                return False
            stack.extend(n.terms)
    return found == {"sin", "cos"}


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
    range_calls: int = 0
    recognition_work: int = 0
    copy_work: int = 0

    def __post_init__(self):
        self.variables = tuple((v, int(v.size)) for v in self.model._variables)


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


def clear_range_caches(model):
    """Discard all persistent Python bounds/convexity that may predate the scope."""
    from discopt._relax.uniform_relax import clear_analysis_cache
    from discopt._relax.convexity.patterns import clear_declared_box_cache

    clear_analysis_cache(model)
    clear_declared_box_cache(model)
    model.__dict__.pop("_convexity_classification_cache", None)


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


def solve_clock_start(model, entry, time_limit=None):
    """Keep the original reporting clock and establish its deadline once."""
    pending = ENTRY_CLOCK.get()
    if owns_gate_clock(model, entry):
        ENTRY_CLOCK.set(None)
        start = pending[2]
        # Leave invalid-input diagnostics to the owner's existing validator.
        try:
            limit = float(time_limit)
        except (TypeError, ValueError, OverflowError):
            limit = math.nan
        if limit >= 0 and DEADLINE.get() is None:
            DEADLINE.set(start + limit)
        return start
    return time.perf_counter()


def recognition_copy_work(model):
    """Reserve scan/copy work after a successful raw prefilter.

    Builder replay is not expression work, so builder-backed models refuse in
    constant time. For the remaining models, bound the entire copied graph,
    including array storage and metadata, not just its expression nodes. Only
    plain containers and the core's ordinary copy types are accepted: an unknown
    object's copy protocol could do unbounded work. No solve cache is consulted.
    """
    from discopt.modeling import core

    objects = (core.Model, core.Constraint, core.Objective, core.Constant,
               core.Variable, core.Parameter, core.IndexExpression, core.BinaryOp,
               core.UnaryOp, core.FunctionCall, core.MatMulExpression,
               core.SumExpression, core.SumOverExpression)
    atoms = (type(None), bool, float, complex, core.VarType,
             core.ConstraintSense, core.ObjectiveSense, type(Ellipsis))
    # Revisit only the raw roots already bounded by prefilter. In particular,
    # do not use Model._expression_roots, which also reads unrelated row kinds.
    from discopt.serialize import _children
    raw = {id(v) for v in model._variables}
    pending = [c.body for c in model._constraints]
    if model._objective is not None:
        pending.append(model._objective.expression)
    expanded = set()
    while pending:
        node = pending.pop()
        if id(node) in expanded:
            continue
        expanded.add(id(node))
        raw.add(id(node))
        pending.extend(_children(node))

    work = [MAX_VISITS]
    stack = [model]
    seen = set()
    while stack:
        value = stack.pop()
        charge(work)  # one bounded inspection/copy unit per reference
        kind = type(value)
        if id(value) in seen and kind is not tuple:
            continue
        if kind is tuple and id(value) in seen and value:
            # deepcopy may rescan immutable tuples on every occurrence. A
            # repeated shallow tuple is cheap; refuse nested shared tuples.
            charge(work, len(value))
            if any(type(item) not in atoms + (int, str, bytes) for item in value):
                charge(work, MAX_VISITS + 1)
        seen.add(id(value))
        if isinstance(value, core.Expression) and id(value) not in raw:
            charge(work, MAX_VISITS + 1)
        # deepcopy does not memoize tuples whose elements all copy by identity.
        # Charge every occurrence so repeated immutable tuples cannot hide work.
        if kind in atoms:
            continue
        if kind is int:
            if value.bit_length() > 64:
                charge(work, MAX_VISITS + 1)
            charge(work)
        elif kind in (str, bytes):
            pass  # immutable: deepcopy reuses the original string/bytes
        elif kind is np.ndarray and not value.dtype.hasobject:
            charge(work, value.nbytes // 8 + value.size + 1)
        elif kind.__module__ == "numpy" and isinstance(value, np.generic) and not value.dtype.hasobject:
            charge(work, value.nbytes // 8 + 1)
        elif kind in (list, tuple, set, frozenset):
            charge(work, len(value))  # reserve before iterating/allocating
            stack.extend(value)
        elif kind is slice:
            stack.extend((value.start, value.stop, value.step))
        elif kind is dict:
            charge(work, 2 * len(value))
            for key, item in value.items():
                stack.extend((key, item))
        elif kind in objects:
            if kind is core.Model and (value is not model or value._builder is not None):
                charge(work, MAX_VISITS + 1)
            charge(work, 2 * len(value.__dict__))
            for key, item in value.__dict__.items():
                # These are exactly the attributes Model.__deepcopy__ skips
                # or shares; expression-local memos are copied and counted.
                if kind is core.Model and (core._is_model_cache(key) or key == "_nl_repr"):
                    continue
                stack.extend((key, item))
        else:
            charge(work, MAX_VISITS + 1)
    return MAX_VISITS - work[0]


def recognition_clone(model):
    """Copy only reserved expression records, never another model or metadata.

    Canonicalization reads scalar leaf data and writes only private record/offset
    caches. Leaf arrays and unrelated metadata are shared read-only; no generic
    deepcopy protocol, builder, model-owner walk or user-key insertion runs here.
    """
    from discopt.modeling import core
    from discopt.serialize import _children

    source = core.Model()
    nodes = {}
    stack = list(model._variables) + [c.body for c in model._constraints]
    if model._objective is not None:
        stack.append(model._objective.expression)
    while stack:
        node = stack.pop()
        if id(node) in nodes:
            continue
        nodes[id(node)] = node
        stack.extend(_children(node))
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


def recognition_depth(model):
    """Longest path over the already reserved raw DAG, with one identity memo."""
    from discopt.serialize import _children
    from discopt._relax.canonical_expr import RelaxationBuildAborted

    roots = [c.body for c in model._constraints]
    if model._objective is not None:
        roots.append(model._objective.expression)
    depths, active = {}, set()
    stack = [(node, False) for node in roots]
    while stack:
        node, expanded = stack.pop()
        key = id(node)
        if key in depths:
            continue
        children = _children(node)
        if expanded:
            depths[key] = 1 + max((depths[id(c)] for c in children), default=0)
            active.remove(key)
        else:
            if key in active:
                raise RelaxationBuildAborted("cyclic recognition expression")
            active.add(key)
            stack.append((node, True))
            stack.extend((c, False) for c in children)
    return max(depths.values(), default=0)


def admission(model, *, public, gate_start):
    """Return scope state, releasing recognition data before the solver runs."""
    if not prefilter(model):
        return None
    from discopt._relax.canonical_expr import canonicalize
    from discopt._relax.model_utils import flat_variable_bounds

    # Canonicalization also fills model-local offset/shape/index memos. Keep
    # those writes private rather than changing later ordinary solves. The
    # canonical DAG is only an admission probe; no clone data enters State.
    copy_work = recognition_copy_work(model)
    source = recognition_clone(model)

    def recognize(source):
        return canonicalize(source, max_work=MAX_VISITS)

    # Size the private recursion stack by DAG depth, not expanded tree size.
    # Tree counts grow exponentially; depth needs only bounded-size integers.
    from discopt._relax.convexity.rules import _run_with_deep_recursion

    depth = recognition_depth(source)
    if depth < 100:
        dag = recognize(source)
    else:
        dag = _run_with_deep_recursion(
            lambda: recognize(source), depth_need=min(4000 + 8 * depth, 1000000)
        )
    work = [MAX_VISITS]
    matches = list(recognitions(dag, work))
    if len(matches) > MAX_TERMS:
        return None
    # Every match already spent a recognition visit. Reuse that reservation
    # for a bounded comparison sort instead of hashing adversarial angle data:
    # T <= MAX_TERMS <= 2**15, at most 64T comparisons of fixed-size signatures.
    matches.sort(key=_match_sort_key)
    lb, ub = flat_variable_bounds(model)
    admitted = False
    binary = binary_indices(model)
    for (sc, a), group in itertools.groupby(matches, key=lambda hit: (hit[0], hit[1])):
        orientations = {"sin": set(), "cos": set()}
        for hit in group:
            orientations[hit[2]].add(hit[3])
        if not all(orientations.values()):
            continue
        if os.environ.get("DISCOPT_POLAR_SHARING") == "1" and any(
            len(signs) == 2 for signs in orientations.values()
        ):
            admitted = True
        if os.environ.get("DISCOPT_POLAR_PAIR_CONES") == "1":
            if len(sc) == 2 or (
                len(sc) == 1 and (lb[sc[0]] >= 0 or ub[sc[0]] <= 0)
            ):
                admitted = True
            if (
                len(sc) == 3
                and sum(i in binary for i in sc) == 1
                and os.environ.get("DISCOPT_POLAR_PAIR_PERSPECTIVE") == "1"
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
    state.copy_work = copy_work
    return state


def scoped(fn):
    """Scope the safe interval policy to matched models, before preprocessing.

    Both the original solve and direct LP builds use this decorator. Off only
    reads the switches. Nested calls inherit the safe policy; no global monkeypatch.
    """

    @functools.wraps(fn)
    def wrap(model, *args, **kwargs):
        gate_start = time.perf_counter() if enabled() else 0.0

        def call_with_clock():
            if fn.__name__ not in ("solve", "solve_model"):
                return fn(model, *args, **kwargs)
            token = ENTRY_CLOCK.set((model, fn.__name__, gate_start))
            deadline_token = DEADLINE.set(DEADLINE.get())
            try:
                return fn(model, *args, **kwargs)
            finally:
                ENTRY_CLOCK.reset(token)
                DEADLINE.reset(deadline_token)

        def declined():
            if fn.__name__ not in ("solve_model", "solve"):
                return fn(model, *args, **kwargs)
            elapsed = time.perf_counter() - gate_start
            token = BLOCKED.set(True)
            try:
                # A refusal must retain the ordinary route budgets, including
                # their existing setup allowances. Installing the polar clock
                # here also installs its absolute deadline, which charges
                # unrelated solver setup and can change a refused solve. The
                # marker below counts the bounded gate cost separately.
                return fn(model, *args, **kwargs)
            finally:
                BLOCKED.reset(token)
                print(
                    f"[feature] name=polarpair applicable=0 acted=0 seconds={elapsed:.6f}",
                    file=sys.stderr,
                    flush=True,
                )

        if not enabled() or BLOCKED.get():
            return fn(model, *args, **kwargs)
        previous = STATE.get()
        if previous is not None:
            return fn(model, *args, **kwargs)
        try:
            state = admission(model, public=fn.__name__ == "solve", gate_start=gate_start)
        except Exception:
            # This optional gate must fail closed on unsupported input or an
            # unexpected recognition error. Keep the ordinary solve OUTSIDE
            # this handler so its own diagnostics and exceptions propagate.
            state = None
        if state is None:
            return declined()
        # Do not reuse bounds or curvature cached by an earlier unsafe/off solve.
        clear_range_caches(model)
        token = STATE.set(state)
        safe = ACTIVE.set(True)
        try:
            return call_with_clock()
        finally:
            ACTIVE.reset(safe)
            STATE.reset(token)
            clear_range_caches(model)
            print(
                f"[feature] name=polarpair applicable={int(state.applicable)} acted={int(state.acted)} seconds={state.seconds:.6f}",
                file=sys.stderr,
                flush=True,
            )
            print(
                f"[polarpair] build_rows={state.build_rows} support_rows={state.support_rows} range_calls={state.range_calls} recognition_work={state.recognition_work} copy_work={state.copy_work}",
                file=sys.stderr,
                flush=True,
            )

    return wrap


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
        kinds = {}
        for hit in hits:
            kinds.setdefault((hit[0], hit[1]), set()).add(hit[2])
        eligible = {key for key, ts in kinds.items() if ts == {"sin", "cos"}}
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


def build(ctx, dag):
    """Register existing product carriers and add LP-only sharing links/squares."""
    if not enabled() or not ACTIVE.get():
        return
    state = STATE.get()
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

    def diag(z, i):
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
            # Nonnegativity concerns only a relaxation-only coordinate. No new
            # source-box secants or on/off hull rows are emitted by this feature.
            ctx.col_lb[w] = max(0.0, ctx.col_lb[w])
            switched[z, i] = w
        return switched[z, i]

    for (sc, a), ts in groups.items():
        ps = [t for t in ts if t[0] == "cos"]
        qs = [t for t in ts if t[0] == "sin"]
        if not ps or not qs:
            continue
        p, q = ps[0], qs[0]
        state.applicable = True
        if os.environ.get("DISCOPT_POLAR_SHARING") == "1":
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
        if os.environ.get("DISCOPT_POLAR_PAIR_CONES") != "1":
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
                len(zs) != 1 or os.environ.get("DISCOPT_POLAR_PAIR_PERSPECTIVE") != "1"
            ):
                continue
            z = zs[0] if zs else None
            fs = [i for i in sc if i != z]
            if len(fs) != 2:
                continue
            u, v = diag(z, fs[0]), diag(z, fs[1])
            if u is not None and v is not None and u >= ctx.n_orig and v >= ctx.n_orig:
                specs.append((p[2], q[2], q[1], u, None, v, F(0)))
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
    if state and state.separation_calls:
        return res
    if state:
        state.separation_calls += 1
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
