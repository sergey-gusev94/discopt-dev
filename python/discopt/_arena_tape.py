"""Numerical tapes from the operation's detached canonical source.

Maximal admitted affine subexpressions use exact exported coefficients, one
entry per original column. Both tape arms consume this image; disabling arena
lowering selects the same canonical data through the Python compiler. A source
or export refusal never selects the old expression collector. Original row
slots, objective sense and source maps stay with the operation."""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Optional

import numpy as np

from discopt._nl_expr_compiler import _FLATTEN_MIN_TERMS, _pow, _sqrt
from discopt.export._common import has_builder_only_constraint_rows

# Opcodes -- must track `crates/discopt-python/src/expr_bindings.rs::tape_program`.
OP_UNSUPPORTED = 0
OP_CONST = 1
OP_VAR = 2
OP_ADD = 3
OP_SUB = 4
OP_MUL = 5
OP_DIV = 6
OP_POW = 7
OP_NEG = 8
OP_ABS = 9
OP_SUMOVER = 10
OP_FUNC_BASE = 20

#: ``math_func_code`` order in ``expr_bindings.rs``. Code 99 is that function's
#: catch-all for a ``MathFunc`` it does not map; it is deliberately absent here so
#: it resolves to "unsupported" rather than to some neighbouring function.
# MathFunc index -> the NlExpr method of the same meaning. Every name here must
# be a REAL method on `pounce.NlExpr`: the scan calls it through `getattr`, so a
# name that does not exist raises `AttributeError` mid-solve instead of falling
# back. `test_1215_arena_tape_func_table.py` asserts the whole table against the
# live class, which is how the `log2` entry below was caught.
#
# `Log2` (index 2) is deliberately absent: NlExpr has `log` and `log10` but no
# `log2`, so it is lowered in the scan the same way the Python compiler lowers
# it. Indices past the end (Acos, Tanh, Erf, ...) are simply not lowered here --
# `.get()` returns None and the model falls back to the Python DAG path.
_FUNC_LOG2 = 2
#: ``Sqrt`` is lowered through ``_nl_expr_compiler._sqrt``, not the bare method.
_FUNC_SQRT = 4

_FUNC_METHOD = {
    0: "exp",
    1: "log",
    3: "log10",
    4: "sqrt",
    5: "sin",
    6: "cos",
    7: "tan",
    8: "atan",
    9: "sinh",
    10: "cosh",
    11: "asin",
}

_LOG = logging.getLogger(__name__)

_ENV = "DISCOPT_ARENA_TAPE"


def arena_tape_enabled() -> bool:
    """Select the arena arm; the Python arm uses the same canonical source.

    This flag changes lowering only. It cannot disable exact source authority.
    """
    return os.environ.get(_ENV, "1") not in ("0", "false", "False")


def _num(obj: Any, attr: str) -> Any:
    """Read a ``PyModelRepr`` field that may be exposed as a property or a method."""
    v = getattr(obj, attr)
    return v() if callable(v) else v


class _Program:
    """The six flat arrays of the arena's tape encoding, n-ary operands sliced out.

    Built from the source owner's ``tape_program()`` (one slot per arena node;
    refuses array bodies). The unqualified expanded array export is suspended.
    Operands have lower indices than their parents, as required by :func:`lower`.
    """

    __slots__ = ("op", "a", "b", "k", "_args_flat", "_args_ptr", "n")

    def __init__(self, arrays: Any) -> None:
        op, a, b, k, args_flat, args_ptr = arrays
        self.op = np.asarray(op)
        self.a = np.asarray(a)
        self.b = np.asarray(b)
        self.k = np.asarray(k)
        self._args_flat = np.asarray(args_flat)
        self._args_ptr = np.asarray(args_ptr)
        self.n = int(self.op.shape[0])

    def args(self, i: int) -> np.ndarray:
        return self._args_flat[self._args_ptr[i] : self._args_ptr[i + 1]]


def _chain_leaves(prog: _Program, root: int) -> Optional[list[tuple[int, int]]]:
    """Signed leaves of the maximal ``+``/``-`` chain at *root*, left-to-right.

    The exact analogue of :func:`discopt._nl_expr_compiler._additive_chain`,
    including its ``None`` return for a chain shorter than
    :data:`_FLATTEN_MIN_TERMS` (so the caller falls through to ordinary binary
    lowering) and its explicit stack -- the shape being flattened is precisely
    the one deep enough to overflow a recursive walk.
    """
    op, a, b = prog.op, prog.a, prog.b
    out: list[tuple[int, int]] = []
    stack: list[tuple[int, int]] = [(root, 1)]
    while stack:
        nid, sign = stack.pop()
        o = op[nid]
        if o == OP_ADD or o == OP_SUB:
            rsign = sign if o == OP_ADD else -sign
            # push right first so the left subtree pops (and so lowers) first
            stack.append((int(b[nid]), rsign))
            stack.append((int(a[nid]), sign))
        else:
            out.append((sign, int(nid)))
    if len(out) < _FLATTEN_MIN_TERMS:
        return None
    return out


#: Node budget for one structural-equality test in :func:`_arena_sum_of_squares`.
#: Square bases are small in practice; a larger one is declared "not a square",
#: which keeps the edge-honest ``sqrt`` -- the behaviour before #1933.
_STRUCT_EQ_BUDGET = 4096


def _arena_struct_eq(prog: _Program, x: int, y: int) -> bool:
    """Structural equality of two arena subtrees (same ops, constants, variables)."""
    op, a, b, k = prog.op, prog.a, prog.b, prog.k
    stack = [(x, y)]
    budget = _STRUCT_EQ_BUDGET
    while stack:
        p, q = stack.pop()
        if p == q:
            continue
        budget -= 1
        if budget < 0:
            return False
        o = op[p]
        if o != op[q] or o == OP_UNSUPPORTED:
            return False
        if o in (OP_CONST, OP_VAR):
            if k[p] != k[q]:
                return False
            continue
        if o == OP_SUMOVER:
            tp, tq = prog.args(p), prog.args(q)
            if tp.shape != tq.shape:
                return False
            stack.extend(zip(tp.tolist(), tq.tolist()))
            continue
        if (a[p] < 0) != (a[q] < 0) or (b[p] < 0) != (b[q] < 0):
            return False
        if a[p] >= 0:
            stack.append((int(a[p]), int(a[q])))
        if b[p] >= 0:
            stack.append((int(b[p]), int(b[q])))
    return True


def _arena_sum_of_squares(prog: _Program, root: int) -> bool:
    """The arena analogue of :func:`discopt._nl_expr_compiler._is_sum_of_squares`.

    A nonnegatively weighted sum of ``b**2`` / ``b*b`` terms plus constants ``>= 0``,
    through ``+``/``-``/``neg`` chains and n-ary sums. The two must decide alike so
    the arena and the Python-DAG path build the same tape for ``sqrt``.
    """
    op, a, b, k = prog.op, prog.a, prog.b, prog.k

    def const(i: int) -> Optional[float]:
        return float(k[i]) if op[i] == OP_CONST else None

    def square(i: int) -> bool:
        if op[i] == OP_POW:
            return const(int(b[i])) == 2.0
        return op[i] == OP_MUL and _arena_struct_eq(prog, int(a[i]), int(b[i]))

    stack: list[tuple[int, float]] = [(root, 1.0)]
    while stack:
        i, sign = stack.pop()
        o = op[i]
        if o == OP_ADD or o == OP_SUB:
            stack.append((int(a[i]), sign))
            stack.append((int(b[i]), sign if o == OP_ADD else -sign))
            continue
        if o == OP_NEG:
            stack.append((int(a[i]), -sign))
            continue
        if o == OP_SUMOVER:
            stack.extend((int(t), sign) for t in prog.args(i))
            continue
        c = const(i)
        if c is not None:
            if not sign * c >= 0.0:  # also rejects NaN
                return False
            continue
        if o == OP_MUL:
            cl, cr = const(int(a[i])), const(int(b[i]))
            if cl is not None and square(int(b[i])):
                if not sign * cl >= 0.0:
                    return False
                continue
            if cr is not None and square(int(a[i])):
                if not sign * cr >= 0.0:
                    return False
                continue
        if sign > 0.0 and square(i):
            continue
        return False
    return True


def lower(prog: _Program, roots: list[int], E: Any) -> list:
    """Lower the arena to a ``cache`` of tape nodes, ``None`` where unsupported.

    Two passes. The first walks *backwards* from the roots marking which nodes
    are actually reachable and, at each additive chain root, recording its
    flattened leaves and marking those (not the chain's interior nodes) as
    needed -- mirroring ``_nl_expr_compiler._children``, which descends straight
    to a chain's leaves so the interiors are never lowered. Because a child's id
    is always below its parent's, one backward sweep suffices.

    The second pass walks *forwards* and materialises each needed node; every
    operand it reads has a lower id and so is already in ``cache``.
    """
    n = prog.n
    op, a, b, k = prog.op, prog.a, prog.b, prog.k

    needed = np.zeros(n, dtype=bool)
    chains: dict[int, list[tuple[int, int]]] = {}
    for r in roots:
        needed[r] = True

    for i in range(n - 1, -1, -1):
        if not needed[i]:
            continue
        o = op[i]
        if o == OP_ADD or o == OP_SUB:
            ch = _chain_leaves(prog, i)
            if ch is not None:
                chains[i] = ch
                for _, leaf in ch:
                    needed[leaf] = True
                continue
        if a[i] >= 0:
            needed[a[i]] = True
        if b[i] >= 0:
            needed[b[i]] = True
        if o == OP_SUMOVER:
            for t in prog.args(i):
                needed[t] = True

    cache: list = [None] * n
    for i in range(n):
        if not needed[i]:
            continue
        o = int(op[i])

        if o == OP_UNSUPPORTED:
            continue
        if o == OP_CONST:
            cache[i] = E.const_(float(k[i]))
            continue
        if o == OP_VAR:
            cache[i] = E.var(int(k[i]))
            continue

        ch = chains.get(i)
        if ch is not None:
            # A separate flag rather than re-using `parts` as its own "dropped"
            # sentinel: one unsupported leaf drops the whole chain, and a list
            # that is sometimes `None` is both harder to read and untypeable.
            parts: list[Any] = []
            complete = True
            for sign, leaf in ch:
                p = cache[leaf]
                if p is None:
                    complete = False
                    break
                parts.append(p if sign > 0 else -p)
            if complete:
                cache[i] = E.sum(parts)
            continue

        if o == OP_SUMOVER:
            terms = [cache[t] for t in prog.args(i)]
            if any(t is None for t in terms):
                continue
            # Same degenerate-arity rules as `_nl_expr_compiler`: a sum over no
            # terms is the constant 0, a sum over one term is that term.
            if not terms:
                cache[i] = E.const_(0.0)
            elif len(terms) == 1:
                cache[i] = terms[0]
            else:
                cache[i] = E.sum(terms)
            continue

        if o in (OP_NEG, OP_ABS):
            arg = cache[a[i]]
            if arg is None:
                continue
            cache[i] = -arg if o == OP_NEG else abs(arg)
            continue

        if o >= OP_FUNC_BASE:
            fidx = o - OP_FUNC_BASE
            arg = cache[a[i]]
            if arg is None:
                continue
            if fidx == _FUNC_LOG2:
                # Exactly the form `_nl_expr_compiler` uses, because the two
                # paths must build the same tape: `log(a) * (1/ln 2)`.
                cache[i] = E.log(arg) * E.const_(1.0 / math.log(2.0))
                continue
            if fidx == _FUNC_SQRT:
                # Same edge-honest form as `_nl_expr_compiler._sqrt` (#1491), and
                # the same norm exception for a sum of squares (#1933).
                if _arena_sum_of_squares(prog, int(a[i])):
                    cache[i] = E.sqrt(arg)
                else:
                    cache[i] = _sqrt(E, arg)
                continue
            method = _FUNC_METHOD.get(fidx)
            if method is None:
                continue
            cache[i] = getattr(arg, method)()
            continue

        lhs, rhs = cache[a[i]], cache[b[i]]
        if lhs is None or rhs is None:
            continue
        if o == OP_ADD:
            cache[i] = lhs + rhs
        elif o == OP_SUB:
            cache[i] = lhs - rhs
        elif o == OP_MUL:
            cache[i] = lhs * rhs
        elif o == OP_DIV:
            cache[i] = lhs / rhs
        elif o == OP_POW:
            cache[i] = _pow(E, lhs, rhs)

    return cache


def _offsets_agree(repr_: Any, model: Any) -> bool:
    """True if the arena's flat variable slots match the evaluator's ordering.

    ``E.var(slot)`` uses the slot ``tape_program`` resolved from the arena's own
    block offsets, while the evaluator's ``x`` vector is ``model._variables`` in
    declaration order. A disagreement would alias one variable onto another --
    wrong derivatives with no error -- so it is checked rather than assumed, and
    a mismatch falls back instead of raising: the Python path is still correct
    for such a model.
    """
    shapes = _num(repr_, "var_shapes")
    names = _num(repr_, "var_names")
    if len(shapes) != len(model._variables) or len(names) != len(model._variables):
        return False
    for sh, nm, var in zip(shapes, names, model._variables):
        size = int(np.prod(sh)) if len(sh) else 1
        # Size alone would not catch a PERMUTATION of equally-sized blocks, which
        # is the aliasing this guard exists to prevent, so the block name is
        # checked too.
        if size != int(var.size) or str(nm) != str(var.name):
            return False
    return True


def try_build_arena_tape(model: Any, E: Any) -> Optional[tuple[Any, list]]:
    """Lower the same canonical image as the Python compiler arm."""
    if not arena_tape_enabled():
        return None
    from discopt._certified_views import SourceRefusal
    from discopt._source_capture import operation

    with operation(model) as op:
        rep = op.canonical
        roots = [rep.objective_id(), *rep.constraint_ids()]
        cache = lower(_Program(rep.tape_program()), roots, E)
        if any(cache[r] is None for r in roots):
            raise SourceRefusal("canonical source has no arena tape")
        return cache[roots[0]], [cache[r] for r in roots[1:]]


def try_build_expanded_tape(model: Any, E: Any) -> Optional[tuple[Any, list, list[int]]]:
    r"""``(objective, constraint rows, rows-per-constraint)`` from ``expand``, or ``None``.

    **This is the verification harness for** ``discopt_core::expand``\ **, not a
    production lowering path.** Nothing in the solve path calls it, deliberately.

    It exists because `expand` -- the Rust fan-out of an array-valued body into N
    scalar rows -- is written for the ``.nl`` writer, whose consumer is Rust, and
    its correctness has to be provable from Python. Lowering its output to POUNCE
    nodes here lets `issue1215_expanded_tape_differential.py` compare objective,
    gradient, every constraint value and the full Jacobian against the Python DAG
    walk, and pin the ROW ORDER, which a tolerance check on values alone would
    not catch.

    It is not used for the tape because it is **1.77x slower** there, measured:
    ``_nl_expr_compiler`` lowers array-at-a-time -- 242 ``_lower_uncached`` calls
    for 20 000 rows -- and lets numpy's ``frompyfunc`` create the per-element
    POUNCE nodes in C, whereas an expanded program must be consumed one scalar
    instruction at a time from Python. Routing the tape through here replaces a C
    loop with a Python one. See ``docs/dev/performance-plan.md`` §45.

    ``rows_per_constraint`` is returned rather than assumed: it is what would
    drive ``_constraint_flat_sizes``, which attributes duals, the row map and
    feasibility reports back to the ``Constraint`` each row came from.
    """
    if not arena_tape_enabled():
        return None
    # O(1), for the reason given in `try_build_arena_tape` above.
    if has_builder_only_constraint_rows(model):
        return None
    if getattr(model, "_objective", None) is None:
        return None
    from discopt.export._common import builder_objective

    if builder_objective(model) is not None:
        return None

    from discopt._repr_cache import readonly_model_repr

    try:
        repr_ = readonly_model_repr(model)  # only queried below
    except Exception as exc:  # noqa: BLE001 -- see try_build_arena_tape
        _LOG.debug("expanded tape declined; model_to_repr refused: %s", exc)
        return None
    if not _offsets_agree(repr_, model):
        return None

    try:
        (op, a, b, k, args_flat, args_ptr, obj_root, row_roots, rows_per) = (
            repr_.tape_program_expanded()
        )
    except ValueError as exc:
        # `expand` refuses rather than guessing -- an inexact fan-out is a
        # different model. Fall back to the Python walk, which is unchanged.
        _LOG.debug("expanded tape declined: %s", exc)
        return None

    prog = _Program((op, a, b, k, args_flat, args_ptr))
    roots = [int(obj_root), *(int(r) for r in row_roots)]
    cache = lower(prog, roots, E)
    obj = cache[int(obj_root)]
    if obj is None:
        return None
    cons = [cache[int(r)] for r in row_roots]
    if any(c is None for c in cons):
        return None
    return obj, cons, [int(v) for v in rows_per]
