"""Adapters for the operation's native exact affine source views.

Numerical callbacks own detached data. Refusal never selects an older collector.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import scipy.sparse as sp


class SourceRow(NamedTuple):
    source_row: int
    sense: str
    rhs: float
    name: str | None


def source_rows(rep):
    return [
        SourceRow(i, rep.constraint_sense(i), rep.constraint_rhs(i), rep.constraint_name(i))
        for i in range(rep.n_constraints)
    ]


class SourceRefusal(RuntimeError):
    """A source or consequence has no authority on this operation."""


def expression_tape(expr, model, E):
    from discopt._arena_tape import _Program, lower
    from discopt._source_capture import operation

    with operation(model) as op:
        original = op.expr_id(expr)
        derived, mapping = op.repr.canonical_repr()
        root = mapping[original]
        if root >= derived.n_nodes:
            raise SourceRefusal("expression is internal to a canonical affine view")
        tape = lower(_Program(derived.tape_program()), [root], E)[root]
        if tape is None:
            raise SourceRefusal("canonical expression has no numerical tape")
        return tape


def affine_rows(model):
    from discopt._source_capture import operation

    with operation(model) as op:
        rep = op.repr
        rows, cols, values, constants = [], [], [], []
        for i, root in enumerate(rep.constraint_ids()):
            view = rep.exact_affine(root)
            if view is None:
                return None
            c, terms = view
            constants.append(c)
            for j, a in terms:
                rows.append(i)
                cols.append(j)
                values.append(a)
        matrix = sp.csr_matrix((values, (rows, cols)), shape=(rep.n_constraints, rep.n_vars))
        return (
            matrix,
            np.asarray(constants),
            [(i, i + 1, con) for i, con in enumerate(source_rows(rep))],
        )


def suspend(consumer):
    reason = f"{consumer}: consequential route suspended pending exact qualification"
    from discopt._source_capture import _active_operation

    active = _active_operation()
    if active is not None:
        active.latch_failure(reason)
    raise SourceRefusal(reason)
