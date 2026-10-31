"""Source-bound scalar affine classification and standard-form assembly.

Admitted affine data comes from one native operation. Unqualified quadratic,
array, algebraic and numerical-probing certificate ladders are suspended."""

from __future__ import annotations

import contextlib
import contextvars
import logging
from enum import Enum
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, cast

import numpy as np

if TYPE_CHECKING:
    # Annotation-only: ``LPData``/``QPData`` are typed as jnp arrays to match the
    # JAX differentiation consumers (``differentiable_qp`` etc.); at runtime they hold numpy from
    # the JAX-free extractors. ``from __future__ import annotations`` keeps these
    # strings, so no JAX import happens at module load.
    import jax.numpy as jnp

# NOTE: ``jax`` is imported lazily inside the ``extract_*`` data functions that
# build jnp arrays. ``classify_problem`` and the dataclasses are purely
# structural (annotations are strings under ``from __future__ import
# annotations``), so importing this module — done on every ``Model.solve`` to
# route the problem class — does not pull in JAX. That keeps LP/MILP/MIQP solves
# free of JAX/XLA cold-start.
from discopt._relax.std_form import logical_block as _logical_block
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    IndexExpression,
    Model,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
)

logger = logging.getLogger(__name__)


class ProblemClass(Enum):
    """Classification of an optimization problem."""

    LP = "lp"  # linear obj + linear constraints + all continuous
    QP = "qp"  # ≤quadratic obj + linear constraints + all continuous
    QCP = "qcp"  # linear obj + at least one quadratic constraint + all continuous
    QCQP = "qcqp"  # ≤quadratic obj + at least one quadratic constraint + all continuous
    MILP = "milp"  # linear obj + linear constraints + has integer/binary
    MIQP = "miqp"  # ≤quadratic obj + linear constraints + has integer/binary
    MIQCP = "miqcp"  # linear obj + at least one quadratic constraint + has integer/binary
    MIQCQP = "miqcqp"  # ≤quadratic obj + quadratic constraints + has integer/binary
    NLP = "nlp"  # general nonlinear + all continuous
    MINLP = "minlp"  # general nonlinear + has integer/binary


def classify_problem(model: Model) -> ProblemClass:
    """Classify admitted affine forms; nonlinear forms confer no convex proof."""
    from discopt._source_capture import operation

    with operation(model) as op:
        rep = op.repr
        integer = any(t != "continuous" for t in rep.var_types())
        affine = all(
            rep.exact_affine(r) is not None for r in [rep.objective_id(), *rep.constraint_ids()]
        )
        return (
            (ProblemClass.MILP if integer else ProblemClass.LP)
            if affine
            else (ProblemClass.MINLP if integer else ProblemClass.NLP)
        )


def _quadratic_form_is_linear(form) -> bool:
    """True iff an arena quadratic form (``ModelRepr.*_quadratic_form``) has no
    nonzero second-degree coefficient.

    Exact, not a tolerance: the walk sums literal coefficients without
    differencing, so ``0.0*x**2`` and ``(x-x)**2`` come back with an empty Q while
    ``1e-300*x**2`` keeps its term. ``None`` (the walk declined) is not linear.
    """
    if form is None:
        return False
    return not any(v != 0.0 for v in form[2])


# Dense-Q budget for QP extraction (#863). Above this the extractor emits a sparse
# Q instead: a wide model with a narrow objective (watercontamination0202 is 106,711
# variables whose objective touches 101) cannot hold (n, n) float64 at all -- that
# is 91 GB. 256 MB corresponds to n ~= 5,657.
_QP_DENSE_Q_MAX_BYTES = 256 * 1024 * 1024

# Dense-constraint-matrix budget, the exact counterpart for A_eq / A_ub (#863).
# ``watercontamination0202`` is 107,209 rows x 106,711 columns; (m, n) float64 there
# is 91.5 GB, an equal-sized wall to the 91 GB dense Q above. Above this budget the
# extractors emit scipy CSR and consumers densify through ``dense_A()``.
_DENSE_A_MAX_BYTES = 256 * 1024 * 1024

# #1619 (A-12): a consumer that handles scipy.sparse end to end can ask for CSR at
# ANY size, not only beyond the budget above. The budget exists for consumers that
# densify (``dense_A()``); for one that does not, the dense form is pure cost -- the
# 2000-row chain LP of #1619 is 96 MB dense for 6,000 nonzeros, and its peak was
# 541 MB of copies of it. A ContextVar rather than a keyword because the matrix is
# assembled four rungs down the extraction ladder; the flag is scoped by
# :func:`sparse_constraint_matrices` and is off everywhere else, so every other
# caller keeps the dense-under-budget layout exactly.
_FORCE_SPARSE_A: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "discopt_force_sparse_A", default=False
)


#: #1619 (A-22): the same switch for the quadratic objective's ``Q`` (read by
#: :func:`_materialise_Q` and :func:`_quadratic_form_to_coefficients`), scoped by
#: :func:`sparse_qp_matrices`.
_FORCE_SPARSE_Q: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "discopt_force_sparse_Q", default=False
)


@contextlib.contextmanager
def sparse_qp_matrices():
    """Within this block, ``Q`` and the constraint matrices are emitted as CSR at any size.

    For a QP caller whose every consumer of ``Q``, ``A_eq`` and ``A_ub`` is
    sparse-aware (#1619 A-22): the ``solver="pounce"`` QP route. A dense ``Q`` of
    the issue's 4000-variable chain QP is 128 MB for 4000 nonzeros.
    """
    token_q = _FORCE_SPARSE_Q.set(True)
    try:
        with sparse_constraint_matrices():
            yield
    finally:
        _FORCE_SPARSE_Q.reset(token_q)


@contextlib.contextmanager
def sparse_constraint_matrices():
    """Within this block, constraint matrices are emitted as scipy CSR at any size.

    For a caller whose every consumer of ``A_eq`` / ``A_ub`` is sparse-aware (#1619).
    The entries are the same COO triples either way; only the container differs.
    """
    token = _FORCE_SPARSE_A.set(True)
    try:
        yield
    finally:
        _FORCE_SPARSE_A.reset(token)


# The quadratic/linear coefficients are read off the expression arena, always.
#
# There used to be a numeric probe here, and a wall-clock budget to stop it from
# eating a whole solve. Both are gone. The probe recovered a Hessian by finite
# differences -- one full model evaluation per SUPPORT PAIR, O(|support|^2) -- for
# a function whose coefficients the arena already holds exactly. Measured over the
# 150-instance MINLPLib MIQP family, probing cost 71,330 s against 5.99 s for the
# walk (up to 28,288 s on ``unitcommit_200_100_1_mod_8`` alone), and the walk
# declined on none of them. Extending that census to every readable BQP / IQP /
# MBQP / MIQP / QCP / MIQCP / BQCP instance -- 424 objectives and all 1,407,252 of
# their constraint rows, up to ``acopf_case13659pegase_qcqp`` at n = 199,281 /
# m = 191,097 -- the walk declined on nothing there either: 0 of 424 and 0 of
# 1,407,252. That is what lets a decline here be a loud refusal rather than a
# guess, and it is the number to re-measure before adding an operator the walk
# does not handle.
#
# It was also less accurate, which is the half that actually mattered. The probe
# identities are differences of nearly-equal floats, so they cancel: #866 records a
# sum of squares recovered as ``Q = 0`` and certified as a false optimum, and on
# ``chimera_mis-01`` the probe spent 275 s and then failed its own verification
# (-171.42 against a true -174.09). Budgeting that was a band-aid on an algorithm
# that should not have been running; deleting it is the fix. Where the walk
# declines, the fallback is the AD tape -- also exact -- and never a probe.


def _sp_issparse(x) -> bool:
    import scipy.sparse as _sp

    return bool(_sp.issparse(x))


#: What ``row_sense`` on :class:`LPData`/:class:`QPData` means, once, for both.
_ROW_SENSE_DOC = """``(m,)`` declared sense of each row of ``A_eq``: ``+1.0`` for a
    ``<=`` row, ``-1.0`` for a ``>=`` row, ``0.0`` for a true equality. Straight from
    :func:`discopt._relax.std_form.logical_block`, which is the code that chose the
    slack layout in the first place.

    ``None`` means "not carried" -- a consumer then falls back to inferring the
    senses from the marshaled matrix (``solver._decompose_eq_slack_form``), which is
    what every consumer used to do. That inference tests a slack coefficient against
    ``1e-15`` and reads its sign, i.e. it re-derives a structural fact the producer
    knew exactly and discarded (issue #1230 V3)."""


class LPData(NamedTuple):
    """Standard-form LP data: min c'x + d s.t. A_eq x = b_eq, x_l <= x <= x_u."""

    c: jnp.ndarray  # (n,) objective coefficients
    A_eq: jnp.ndarray  # (m, n) equality constraint matrix
    b_eq: jnp.ndarray  # (m,) equality RHS
    x_l: jnp.ndarray  # (n,) lower bounds
    x_u: jnp.ndarray  # (n,) upper bounds
    obj_const: float = 0.0  # constant term in objective
    row_sense: Optional[np.ndarray] = None  # (m,) see _ROW_SENSE_DOC


class QPData(NamedTuple):
    """Standard-form QP: min 0.5 x'Qx + c'x + d s.t. A_eq x = b_eq, bounds."""

    Q: jnp.ndarray  # (n, n) quadratic objective matrix (symmetric)
    c: jnp.ndarray  # (n,) linear objective coefficients
    A_eq: jnp.ndarray  # (m, n) equality constraint matrix
    b_eq: jnp.ndarray  # (m,) equality RHS
    x_l: jnp.ndarray  # (n,) lower bounds
    x_u: jnp.ndarray  # (n,) upper bounds
    obj_const: float = 0.0  # constant term in objective
    row_sense: Optional[np.ndarray] = None  # (m,) see _ROW_SENSE_DOC


LPData.row_sense.__doc__ = _ROW_SENSE_DOC
QPData.row_sense.__doc__ = _ROW_SENSE_DOC


def dense_Q(Q) -> np.ndarray:
    """Materialise a ``QPData.Q`` as a dense ``float64`` array.

    ``Q`` may be a dense array or a scipy sparse matrix (#863: a wide model with a
    narrow objective — ``watercontamination0202`` is 106,711 variables whose
    objective touches 101 — cannot hold a dense ``(n, n)`` ``Q``; that is 91 GB).

    Returns numpy, which is what these fields actually hold at runtime (the module
    header notes ``QPData`` is *annotated* for the JAX differentiation consumers but
    populated by the JAX-free extractors). The call sites that feed POUNCE's
    ``solve_qp_kkt`` cast at the boundary rather than have this function lie about
    its type.

    Every consumer must go through this rather than calling ``np.asarray`` on ``Q``
    directly. ``np.asarray`` on a scipy sparse matrix does **not** raise — it
    returns a 0-d object array wrapping the matrix — so a missed call site would
    silently feed garbage into a solver instead of failing loudly. That is the whole
    reason this helper exists.
    """
    try:
        import scipy.sparse as _sp

        if _sp.issparse(Q):
            return np.asarray(Q.toarray(), dtype=np.float64)
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        pass
    # Inspect BEFORE coercing to float64: np.asarray(obj_array, dtype=float) raises
    # a bare ValueError, which hides what actually went wrong.
    arr = np.asarray(Q)
    if arr.dtype == object or arr.ndim != 2:
        raise TypeError(
            f"QPData.Q densified to dtype={arr.dtype} ndim={arr.ndim}; a sparse "
            "matrix probably reached np.asarray without going through dense_Q()"
        )
    return np.asarray(arr, dtype=np.float64)


def dense_A(A) -> np.ndarray:
    """Materialise a constraint matrix as a dense ``float64`` 2-D array.

    Covers ``LPData.A_eq``, ``QPData.A_eq`` and ``QCPData.A_ub`` / ``A_eq``. Each
    may be a dense array or a scipy sparse matrix (#863). The dense form is
    ``(m, n)``: on ``watercontamination0202`` — 106,711 variables, 107,209 rows —
    that is **91.5 GB**, an equal-sized wall to the 91 GB dense ``Q`` that the same
    issue removed, and it is why extraction on that instance never returns.

    The sibling of :func:`dense_Q`, and for the same reason. ``np.asarray`` on a
    scipy sparse matrix does **not** raise — it returns a 0-d object array wrapping
    the matrix — so a consumer that keeps calling ``np.asarray(lp_data.A_eq)``
    directly would silently feed garbage into a solver instead of failing. Every
    consumer must go through this, and it raises loudly (``TypeError`` naming the
    cause) if it ever yields an object array or a non-2-D result, which is the
    signature of a missed call site.

    Returns numpy, which is what these fields actually hold at runtime (the module
    header notes the data classes are *annotated* for the JAX consumers but
    populated by the JAX-free extractors); the sites that feed POUNCE's
    ``solve_qp_kkt`` cast at that boundary rather than have this function lie
    about its type.
    """
    try:
        import scipy.sparse as _sp

        if _sp.issparse(A):
            return np.asarray(A.toarray(), dtype=np.float64)
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        pass
    # Inspect BEFORE coercing to float64: np.asarray(obj_array, dtype=float) raises
    # a bare ValueError, which hides what actually went wrong.
    arr = np.asarray(A)
    if arr.dtype == object or arr.ndim != 2:
        raise TypeError(
            f"constraint matrix densified to dtype={arr.dtype} ndim={arr.ndim}; a "
            "sparse matrix probably reached np.asarray without going through dense_A()"
        )
    return np.asarray(arr, dtype=np.float64)


class QuadraticConstraintData(NamedTuple):
    """Quadratic row data: 0.5 x'Qx + c'x sense rhs."""

    Q: jnp.ndarray
    c: jnp.ndarray
    sense: str
    rhs: float


class QCPData(NamedTuple):
    """Standard-form QCP/QCQP data with explicit linear and quadratic rows."""

    Q: jnp.ndarray  # (n, n) quadratic objective matrix (symmetric)
    c: jnp.ndarray  # (n,) linear objective coefficients
    A_ub: jnp.ndarray  # (m_ub, n) linear inequality matrix
    b_ub: jnp.ndarray  # (m_ub,) linear inequality RHS
    A_eq: jnp.ndarray  # (m_eq, n) linear equality matrix
    b_eq: jnp.ndarray  # (m_eq,) linear equality RHS
    quadratic_constraints: tuple[QuadraticConstraintData, ...]
    x_l: jnp.ndarray  # (n,) lower bounds
    x_u: jnp.ndarray  # (n,) upper bounds
    obj_const: float = 0.0  # constant term in objective


def _get_variable_bounds(model: Model):
    """Use the captured domain, never a live or temporary Python box."""
    from discopt._repr_cache import readonly_model_repr

    rep = readonly_model_repr(model)
    return (
        np.asarray([rep.var_lb(j)[0] for j in range(rep.n_var_blocks)]),
        np.asarray([rep.var_ub(j)[0] for j in range(rep.n_var_blocks)]),
    )


# ---------------------------------------------------------------------------
# Algebraic coefficient extraction (no autodiff)
# ---------------------------------------------------------------------------


def _compute_var_offset(var: Variable, model: Model) -> int:
    """Return the starting offset of a variable in the flat x vector.

    Delegates to ``Model._flat_var_offset``, which memoizes an exclusive prefix-sum
    table and rebuilds it only when the (append-only) variable list grows, so each
    lookup is O(1). This function used to re-sum ``model._variables[: var._index]``
    from scratch — O(n_vars) per *variable reference* — which is the very quadratic
    that #654 removed everywhere else and that never got removed here.

    That omission is why extraction on ``watercontamination0202`` never returned.
    It has 106,711 variables and 107,209 constraints; the walk resolves an offset
    per variable reference per row, at a measured mean ``var._index`` of 59,909.
    Measured on that instance, sampling rows with a stride across the whole range
    (sampling only the FIRST rows hides it — they reference the lowest indices,
    where the scan is cheapest):

        rescan (before)      4.108 ms/row  ->  440 s over 107,209 rows
        memoized (after)     0.012 ms/row  ->    1.3 s
                                                340x

    Pure speedup: ``_variables`` only ever grows and a Variable's ``_index`` /
    ``size`` are immutable after construction, so the returned offset is identical
    to the rescan's (see the docstring on ``Model._flat_var_offset``).
    """
    return model._flat_var_offset(var)


# #1720: the dense autodiff LP extractor builds a dense ``(rows, n)`` Jacobian and
# then dense ``A`` rows of the same size; peak memory is a small multiple of this.
# A 1000x1000 transport LP is 2000 x 1,000,000 float64 = 16 GB of Jacobian, and it
# was SIGKILLed at ~38 GB. Beyond this budget the extractor refuses loudly. Not a
# tuning knob: a model this size is never meant to reach a dense extractor, and the
# refusal is the signal that a sparse rung is missing a construct.
_AUTODIFF_DENSE_MAX_BYTES = 2 * 1024**3


class LPExtractionTooLargeError(RuntimeError):
    """The only extractor that accepts the model would need a dense matrix too large to build."""


class _NotLinearError(Exception):
    """Raised when an expression is not linear."""


class _NotQuadraticError(Exception):
    """Raised when an expression is not quadratic (at most degree 2)."""


#: The documented declines of every rung of the ``extract_*_data`` ladders (#1520).
#: Each rung raises one of these when it cannot represent the model; anything else
#: is a defect in the rung and propagates rather than silently falling through.
_EXTRACTION_DECLINES = (_NotLinearError, _NotQuadraticError)

#: What ``discopt._rust.model_to_repr`` raises for a model it cannot represent
#: (#1520): ``ValueError`` for an unrepresentable construct (a disjunctive row, a
#: bad sense, a shape it cannot lower), ``TypeError`` for an expression type its
#: converter has no arm for (``CustomCall``, an unsupported index component) and
#: ``IndexError`` for a subscript it refuses (a boolean index, an out-of-range
#: component). Every narrowed ``model_to_repr`` call site absorbs exactly these.
MODEL_TO_REPR_DECLINES = (ValueError, TypeError, IndexError)
_MODEL_TO_REPR_DECLINES = MODEL_TO_REPR_DECLINES


def _repr_needs_objective(model: Model) -> bool:
    """True when ``model_to_repr`` cannot be asked about ``model`` at all: it has
    no Python objective and no fast-API builder that could carry one.

    ``model_to_repr`` reads ``model._objective.expression`` unconditionally on
    that path and fails with a bare ``AttributeError`` on ``None`` -- not one of
    :data:`_MODEL_TO_REPR_DECLINES`, and too generic to catch without hiding
    defects -- so callers test for it up front (#1520).
    """
    return getattr(model, "_objective", None) is None and getattr(model, "_builder", None) is None


def _model_repr_or_decline(model: Model, decline: type[Exception]):
    """Reuse the active operation; source refusal never selects another collector."""
    from discopt._repr_cache import readonly_model_repr

    return readonly_model_repr(model)


def _extract_linear_coefficients(expr, model: Model, n: int):
    """Dense compatibility view of the operation's exact sparse scalar form."""
    terms, constant = _extract_linear_coefficients_sparse(expr, model, n)
    out = np.zeros(n)
    for column, coefficient in terms.items():
        out[column] = coefficient
    return out, constant


def _extract_linear_coefficients_sparse(expr, model: Model, n: int):
    """Sparse scalar coefficients from the same detached exact operation."""
    from discopt._certified_views import SourceRefusal
    from discopt._source_capture import operation

    with operation(model) as op:
        if n != op.repr.n_vars:
            raise SourceRefusal("affine extraction width differs from source columns")
        view = op.repr.exact_affine(op.expr_id(expr))
        if view is None:
            raise SourceRefusal("expression is not affine")
        constant, terms = view
        return dict(terms), constant


def _materialise_Q(terms: dict[tuple[int, int], float], n: int) -> np.ndarray:
    """Assemble a Hessian from ``{(row, col): value}`` accumulated entries (#863).

    Dense while ``(n, n)`` float64 fits ``_QP_DENSE_Q_MAX_BYTES``, scipy CSR beyond
    it. ``dense_Q()`` re-densifies for consumers.

    #863's bit-identity argument used to read "the dict performs the same ``+=``
    additions in the same order starting from the same 0.0", which was true when this
    was written and is **no longer**: #1397 made each cell an exact ``math.fsum`` of
    its contributions, because the cell's *sign* is read downstream as a convexity
    certificate and a running ``+=`` could invert it. So this now assembles values
    that differ from the dense predecessor's in the last ulp — by construction, in the
    direction of the exact sum. The assembly itself is still a plain write and adds no
    error of its own; what changed is the summation upstream, not this function.

    The dict is what makes the sparse arm reachable at all. ``np.zeros((n, n))`` is
    91 GB on ``watercontamination0202`` (106,711 variables); macOS *allows* that
    allocation because zero pages are mapped lazily, so it does not raise — it just
    makes the first full read of the array catastrophic. Measured on that instance,
    a single ``Q @ x`` against the lazily-allocated dense Q (holding 4,017 nonzeros)
    took **16.0 s**. Accumulating entries instead keeps peak memory at O(nnz), so
    the dense matrix never has to exist even transiently.

    Mirrors :func:`_materialise_A`, which did the same for the constraint matrix.
    """
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if (n * n * 8) <= _QP_DENSE_Q_MAX_BYTES and not _FORCE_SPARSE_Q.get():
        Q = np.zeros((n, n), dtype=np.float64)
        for (_i, _j), _v in terms.items():
            Q[_i, _j] = _v
        return Q
    import scipy.sparse as _sp

    if not terms:
        # csr_matrix((data, (row, col))) needs non-empty index arrays to infer dtype.
        return cast(np.ndarray, _sp.csr_matrix((n, n), dtype=np.float64))
    r = np.fromiter((k[0] for k in terms), dtype=np.intp, count=len(terms))
    c = np.fromiter((k[1] for k in terms), dtype=np.intp, count=len(terms))
    v = np.fromiter(terms.values(), dtype=np.float64, count=len(terms))
    # Annotated ndarray because that is what every consumer sees after dense_Q();
    # the sparse arm is deliberately outside the annotation, exactly as the repr
    # extractor's producer is (c525f519).
    return cast(np.ndarray, _sp.csr_matrix((v, (r, c)), shape=(n, n)))


def _quadratic_terms_nonempty(terms: dict[tuple[int, int], float], tol: float = 1e-12) -> bool:
    """``_quadratic_row_has_terms`` on the pre-materialisation accumulator.

    Identical predicate (entries absent from the dict are exactly 0.0 in both arms),
    but it never needs the matrix, so a QCP row can be classified linear-or-quadratic
    without materialising anything (#863).
    """
    return any(abs(_v) > tol for _v in terms.values())


def _extract_quadratic_coefficients(expr, model: Model, n: int):
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_extract_quadratic_coefficients")


def _extract_quadratic_terms(expr, model: Model, n: int):
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_extract_quadratic_terms")


def _try_extract_const_var(expr, model: Model):
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_try_extract_const_var")


def _is_const_expr(expr) -> bool:
    """Check if an expression is a pure constant (no variables)."""
    if isinstance(expr, Constant):
        return True
    if isinstance(expr, (Variable, IndexExpression)):
        return False
    if isinstance(expr, BinaryOp):
        return _is_const_expr(expr.left) and _is_const_expr(expr.right)
    if isinstance(expr, UnaryOp):
        return _is_const_expr(expr.operand)
    if isinstance(expr, SumOverExpression):
        return all(_is_const_expr(t) for t in expr.terms)
    if isinstance(expr, SumExpression):
        return _is_const_expr(expr.operand)
    return False


def _eval_const(expr) -> float:  # type: ignore[return-value]
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_eval_const")


def _extract_constraints_algebraic(model: Model, n_orig: int, *, for_qp: bool = False):
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_extract_constraints_algebraic")


def _quadratic_row_has_terms(Q: np.ndarray, tol: float = 1e-12) -> bool:
    """True when ``Q`` holds a nonzero entry above ``tol``.

    Sparse-aware (#875): ``np.abs`` on a scipy sparse matrix returns a sparse matrix,
    and ``np.any`` on one does not mean what it does on an ndarray — the stored
    values are the only candidates, so test those directly. Explicit zeros can be
    stored, hence the ``> tol`` test rather than ``nnz``.
    """
    if _sp_issparse(Q):
        return bool(np.any(np.abs(Q.data) > tol))
    return bool(np.any(np.abs(Q) > tol))


def _empty_matrix(n_cols: int) -> np.ndarray:
    return np.zeros((0, n_cols), dtype=np.float64)


def _materialise_A(
    rows: list[int], cols: list[int], vals: list[float], m: int, n: int
) -> np.ndarray:
    """Assemble a constraint matrix from COO triples (#863).

    Dense while ``(m, n)`` float64 fits ``_DENSE_A_MAX_BYTES`` — bit-identical to the
    ``np.stack`` of dense full-width rows this replaced — and scipy CSR beyond it,
    because a model with both many rows and many columns cannot hold ``(m, n)``
    floats at all: ``watercontamination0202`` is 107,209 x 106,711, which is 91.5 GB.
    ``dense_A()`` re-densifies for consumers.

    The COO form is what makes the sparse arm reachable at all. ``np.stack`` needs
    every dense row resident simultaneously; contributing rows as triples keeps peak
    memory at O(nnz), so the dense matrix never has to exist even transiently.

    Entries absent from the triples are 0.0 in both arms, so dropping explicitly
    zero coefficients (as ``_append_dense_row_coo`` does) cannot change the
    densified result.
    """
    if m == 0:
        return _empty_matrix(n)
    r = np.asarray(rows, dtype=np.intp)
    c = np.asarray(cols, dtype=np.intp)
    v = np.asarray(vals, dtype=np.float64)
    if (m * n * 8) <= _DENSE_A_MAX_BYTES and not _FORCE_SPARSE_A.get():
        A = np.zeros((m, n), dtype=np.float64)
        A[r, c] = v
        return A
    import scipy.sparse as _sp

    # Annotated ndarray because that is what every consumer sees after dense_A();
    # the sparse arm is deliberately outside the annotation, exactly as dense_Q's
    # producer is (c525f519).
    return cast(np.ndarray, _sp.csr_matrix((v, (r, c)), shape=(m, n)))


def _append_row_coo(
    rows: list[int], cols: list[int], vals: list[float], r: int, terms: dict[int, float]
) -> None:
    """Append row ``r``'s entries from a ``{column: coefficient}`` mapping."""
    for _j, _v in terms.items():
        rows.append(r)
        cols.append(_j)
        vals.append(_v)


def _append_dense_row_coo(
    rows: list[int], cols: list[int], vals: list[float], r: int, vec: np.ndarray
) -> None:
    """Append only the nonzeros of the dense coefficient row ``vec`` as row ``r``.

    For the extractors whose row source is already a dense vector (the QCP
    walks). Converting each row as it is produced and
    dropping it holds peak memory at O(nnz) rather than O(m*n).

    ``np.nonzero`` retains NaN/inf (they compare unequal to 0), so the finiteness
    guard in ``_extract_lp_data_from_repr`` still sees them.
    """
    (nz,) = np.nonzero(vec)
    if nz.size == 0:
        return
    rows.extend([r] * int(nz.size))
    cols.extend(nz.tolist())
    vals.extend(np.asarray(vec, dtype=np.float64)[nz].tolist())


def _all_finite(arr) -> bool:
    """``np.isfinite(arr).all()`` for a dense array or a scipy sparse matrix.

    Unstored sparse entries are exactly 0.0, which is finite, so checking ``.data``
    is equivalent to checking the densified matrix — without densifying it.
    """
    if _sp_issparse(arr):
        return bool(np.isfinite(arr.data).all())
    a = np.asarray(arr)
    return bool(a.size == 0 or np.isfinite(a).all())


def _extract_qcp_constraints_algebraic(
    model: Model,
    n_orig: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[QuadraticConstraintData, ...]]:
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_extract_qcp_constraints_algebraic")


def extract_lp_data_algebraic(model: Model, *, for_qp: bool = False) -> LPData:
    """Compatibility entry using the same native owner, with no float collector."""
    return _extract_lp_data_from_repr(model, for_qp=for_qp)


def extract_qp_data_algebraic(model: Model) -> QPData:
    """Suspended until its source and consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("extract_qp_data_algebraic")


def extract_qcp_data_algebraic(model: Model) -> QCPData:
    """Suspended until its source and consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("extract_qcp_data_algebraic")


def _linear_terms_from_repr(repr_, n: int, constraint: int | None):
    """One source owner's exact exported coefficients, without a fallback."""
    from discopt._certified_views import SourceRefusal

    root = repr_.objective_id() if constraint is None else repr_.constraint_ids()[constraint]
    view = repr_.exact_affine(root)
    if view is None:
        raise SourceRefusal("row is structurally nonlinear")
    constant, terms = view
    return dict(terms), constant


class _LPRows(NamedTuple):
    """The constraint half of a standard-form extraction, with no objective.

    ``A_eq`` and ``b_eq`` already carry the slack block; ``n_slack`` says how many
    of ``A_eq``'s columns it is, so a caller can pad its own objective to match.
    """

    A_eq: object
    b_eq: np.ndarray
    x_l: np.ndarray
    x_u: np.ndarray
    n_slack: int
    #: ``(m,)`` declared row senses; see ``LPData.row_sense``.
    row_sense: np.ndarray


def _lp_rows_from_repr(model: Model, repr_, *, for_qp: bool = False) -> _LPRows:
    """Constraints, slacks and bounds off the Rust arena. No objective.

    Split out of :func:`_extract_lp_data_from_repr` because it has two callers
    that want different halves: the LP extractor, which adds a linear objective,
    and :func:`_assemble_qp_from_repr`, which brings a *quadratic* one.

    That second caller is why the split is a correctness fix and not tidying. It
    used to call the whole LP extractor and discard the objective it returned.
    While the objective arm was a numeric probe that silently projected a
    quadratic objective onto its linear part, discarding the answer was merely
    wasteful. The arm reads the arena now and refuses a nonlinear objective
    (:func:`_linear_terms_from_repr`), so routing a QP through it raised on every
    quadratic objective -- every model the QP path exists for.

    Rows are reduced to their nonzeros as they are produced (#863): retaining
    ``n_con`` dense ``(n_orig,)`` vectors and ``np.stack``-ing them is 91.5 GB on
    ``watercontamination0202`` and needs every row resident at once.
    """
    n_orig = repr_.n_vars
    n_con = repr_.n_constraints

    eq_terms: list[dict[int, float]] = []
    eq_rhs: list[float] = []
    ineq_terms: list[dict[int, float]] = []
    ineq_senses: list[str] = []
    ineq_rhs: list[float] = []

    for i in range(n_con):
        sense = repr_.constraint_sense(i)
        row_terms, g_at_zero = _linear_terms_from_repr(repr_, n_orig, i)

        if sense == "==":
            eq_terms.append(row_terms)
            eq_rhs.append(repr_.exact_row_view(i)[0])
        elif sense == "<=":
            ineq_terms.append(row_terms)
            ineq_senses.append("le")
            ineq_rhs.append(repr_.exact_row_view(i)[0])
        elif sense == ">=":
            ineq_terms.append(row_terms)
            ineq_senses.append("ge")
            ineq_rhs.append(repr_.exact_row_view(i)[0])

    n_eq = len(eq_terms)
    n_ineq = len(ineq_terms)

    # Layout owned by :mod:`discopt._relax.std_form`; ``for_qp`` pins the
    # inequality-only block for ``_assemble_qp_from_repr``'s IPM consumer.
    block = _logical_block(
        ["eq"] * n_eq + list(ineq_senses),
        n_orig,
        eq_logicals=False if for_qp else None,
        inf_value=np.inf,
    )
    n_slack = block.n_logical
    n_total = n_orig + n_slack

    coo_rows: list[int] = []
    coo_cols: list[int] = []
    coo_vals: list[float] = []
    b_vals: list[float] = []

    for i in range(n_eq):
        _append_row_coo(coo_rows, coo_cols, coo_vals, i, eq_terms[i])
        b_vals.append(eq_rhs[i])

    for i in range(n_ineq):
        r = n_eq + i
        _append_row_coo(coo_rows, coo_cols, coo_vals, r, ineq_terms[i])
        b_vals.append(ineq_rhs[i])

    # body <= 0 becomes body + s = 0; body >= 0 becomes body - s = 0; s >= 0.
    # An equality's logical (row-logical layout only) is fixed at 0 by its box.
    _lrows, _lcols, _lvals = block.entries()
    coo_rows.extend(int(v) for v in _lrows)
    coo_cols.extend(int(v) for v in _lcols)
    coo_vals.extend(float(v) for v in _lvals)

    m_total = n_eq + n_ineq
    A_eq = _materialise_A(coo_rows, coo_cols, coo_vals, m_total, n_total)
    b_eq = np.array(b_vals, dtype=np.float64)

    x_l_orig = np.asarray([repr_.var_lb(j)[0] for j in range(n_orig)])
    x_u_orig = np.asarray([repr_.var_ub(j)[0] for j in range(n_orig)])
    x_l = np.concatenate([x_l_orig, block.lb])
    x_u = np.concatenate([x_u_orig, block.ub])

    # This extractor reduces each constraint to a single scalar row. Vector-/
    # matrix-valued constraints (DAE collocation residuals, `Variable @ Constant`
    # MOL stencils) cannot be represented that way, so a non-finite coefficient
    # here cannot supply a valid LP. Refuse before backend delivery; suspended
    # tape/autodiff collectors cannot restart this source operation.
    for _name, _arr in (("A_eq", A_eq), ("b_eq", b_eq)):
        if not _all_finite(_arr):
            raise _NotLinearError(
                f"repr-based LP extraction produced non-finite {_name}; the model "
                "has vector-valued constraints that are not scalar-representable"
            )

    return _LPRows(
        A_eq=A_eq, b_eq=b_eq, x_l=x_l, x_u=x_u, n_slack=n_slack, row_sense=block.row_sense
    )


def _extract_lp_data_from_repr(model: Model, *, for_qp: bool = False) -> LPData:
    """Assemble one captured scalar LP and validate source publication."""
    from discopt._source_capture import operation

    with operation(model) as op:
        repr_ = op.repr
        n_orig = repr_.n_vars

        rows = _lp_rows_from_repr(model, repr_, for_qp=for_qp)
        A_eq, b_eq, x_l, x_u, n_slack = rows.A_eq, rows.b_eq, rows.x_l, rows.x_u, rows.n_slack

        obj_terms, obj_at_zero = _linear_terms_from_repr(repr_, n_orig, None)
        c_full = np.zeros(n_orig + n_slack, dtype=np.float64)
        for _j, _v in obj_terms.items():
            c_full[_j] = _v

        if repr_.objective_sense == "maximize":
            c_full = -c_full
            obj_at_zero = -obj_at_zero

        if not _all_finite(c_full):
            raise _NotLinearError(
                "repr-based LP extraction produced non-finite c; the model has a "
                "vector-valued objective that is not scalar-representable"
            )

        return LPData(
            c=np.asarray(c_full),  # type: ignore[arg-type]
            # Preserve sparsity: np.asarray() on a sparse matrix silently yields a 0-d
            # object array rather than raising, which would smuggle garbage into every
            # consumer (#863). Consumers densify via dense_A().
            A_eq=A_eq if _sp_issparse(A_eq) else np.asarray(A_eq),  # type: ignore[arg-type]
            b_eq=np.asarray(b_eq),  # type: ignore[arg-type]
            x_l=np.asarray(x_l),  # type: ignore[arg-type]
            x_u=np.asarray(x_u),  # type: ignore[arg-type]
            obj_const=obj_at_zero,
            row_sense=rows.row_sense,
        )


def _extract_qp_data_symbolic(model: Model) -> QPData:
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_extract_qp_data_symbolic")


def _quadratic_form_to_coefficients(form, n: int):
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_quadratic_form_to_coefficients")


def _quadratic_coefficients(
    repr_, n_vars: int, constraint: int | None, tape_factory=None, maximize: bool = False
):
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_quadratic_coefficients")


def _tape_quadratic_coefficients(tape, n_vars: int, constraint: int | None, maximize: bool = False):
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_tape_quadratic_coefficients")


def _extraction_tape(model: Model, repr_, n_orig: int):
    """A tape evaluator aligned to ``repr_``, or ``None`` when there isn't one.

    Both guards are load-bearing. ``Q``/``c`` are indexed by this module's flat
    variable order and rows by ``repr_``'s constraint order; a tape disagreeing
    about either would be silently MISALIGNED rather than wrong-loud -- which is
    the failure mode :func:`_qp_terms_tape` already guards the variable half of.
    """
    from discopt._tape_nlp_evaluator import try_build

    ev = try_build(model)
    if ev is None:
        return None
    if ev.n_variables != n_orig or ev.n_constraints != repr_.n_constraints:
        logger.debug(
            "extraction tape rejected: tape is (%d vars, %d cons), repr is (%d, %d)",
            ev.n_variables,
            ev.n_constraints,
            n_orig,
            repr_.n_constraints,
        )
        return None
    return ev


def _assemble_qp_from_repr(model, repr_, n_orig: int, Q, c_vec, d: float) -> QPData:
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_assemble_qp_from_repr")


def _extract_qcp_data_from_repr(model: Model) -> QCPData:
    """Suspended until its source and consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_extract_qcp_data_from_repr")


def extract_lp_data(model: Model, *, for_qp: bool = False) -> LPData:
    """Assemble LP data from the one admitted source; refusal propagates."""
    return _extract_lp_data_from_repr(model, for_qp=for_qp)


def _extract_lp_data_vectorized(model: Model, *, for_qp: bool = False) -> LPData | None:
    """Suspended until its source and consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_extract_lp_data_vectorized")


def _extract_lp_data_tape(model: Model, *, for_qp: bool = False) -> LPData | None:
    """Suspended until its source and consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_extract_lp_data_tape")


def _extract_lp_data_autodiff(model: Model, *, for_qp: bool = False) -> LPData:
    """Suspended until its source and consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_extract_lp_data_autodiff")


def extract_qp_data(model: Model) -> QPData:
    """Suspended until its source and consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("extract_qp_data")


def extract_qcp_data(model: Model) -> QCPData:
    """Suspended until its source and consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("extract_qcp_data")


def _qp_terms_tape(model: Model, n_orig: int) -> tuple[Any, np.ndarray, float] | None:
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_qp_terms_tape")


def _qp_terms_jax(model: Model, n_orig: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Suspended until its source/consequence contract is qualified."""
    from discopt._certified_views import suspend

    suspend("_qp_terms_jax")


def _extract_qp_data_autodiff(model: Model) -> QPData:
    """Extract QP standard form using autodiff (original slow path).

    Tape first, JAX only if the tape cannot represent the model. Until #75 this
    function imported ``jax`` unconditionally, which made it a *default* JAX
    consumer on a branch meant to have none: back then ``extract_qp_data`` fell
    through to here whenever the numeric probe that used to sit above it could not
    reproduce the objective, and that refusal was routine on larger instances
    (measured on ``chimera_mis-01``, a 2032-variable MIQP with no nonlinear
    constraint anywhere: the probe recovered -171.42 against a true -174.09, fell
    through, and the solve imported 210 jax modules via ``qubo_local_search`` →
    ``extract_qp_data``). The probe is deleted and the symbolic walk above answers
    that class outright, so this rung is reached far less often -- but it is still
    the general one, and still the fallback for anything the walks decline.

    Entry experiment before the swap (CLAUDE.md §4), tape phase asserted
    jax-free throughout: on 7 QP/MIQP instances (n = 2 … 2032, incl.
    ``chimera_mis-01``) the tape reproduced the JAX ``Q`` to relative error
    **0.0** and ``c`` to at most 9.8e-15, with the Hessian confirmed constant at
    two distinct points. The JAX branch is retained rather than deleted so an
    unrepresentable model still gets an answer.
    """
    from discopt.modeling.core import ObjectiveSense

    n_orig = sum(v.size for v in model._variables)

    terms = _qp_terms_tape(model, n_orig)
    if terms is None:
        terms = _qp_terms_jax(model, n_orig)
    Q, c_vec, obj_const = terms

    # Extract LP data for constraints (they're all linear). ``for_qp``: this is
    # the IPM's QP, which wants no zero-fixed logical per equality row.
    lp_data = extract_lp_data(model, for_qp=True)
    n_slack = lp_data.c.shape[0] - n_orig

    # Extend Q with zeros for slack variables
    Q_full: Any
    if n_slack > 0:
        n_total = n_orig + n_slack
        if _sp_issparse(Q):
            Q_full = cast(Any, Q).tocoo()
            Q_full.resize((n_total, n_total))
            Q_full = Q_full.tocsr()
        else:
            Q_full = np.zeros((n_total, n_total), dtype=np.float64)
            Q_full[:n_orig, :n_orig] = Q
        c_full = np.concatenate([c_vec, np.zeros(n_slack, dtype=np.float64)])
    else:
        Q_full = Q
        c_full = c_vec

    # Handle objective sense: negate for maximization (solvers always minimize)
    assert model._objective is not None
    if model._objective.sense == ObjectiveSense.MAXIMIZE:
        Q_full = -Q_full
        c_full = -c_full
        obj_const = -obj_const

    return QPData(
        # numpy, not jnp: ``QPData`` is *annotated* for the JAX differentiation
        # consumers but populated by the JAX-free extractors (see the module
        # header). The ignores became necessary here only when this rung
        # stopped returning jnp
        # arrays, which is the point of the change.
        Q=Q_full,  # type: ignore[arg-type]
        c=c_full,  # type: ignore[arg-type]
        A_eq=lp_data.A_eq,
        b_eq=lp_data.b_eq,
        x_l=lp_data.x_l,
        x_u=lp_data.x_u,
        obj_const=obj_const,
        row_sense=lp_data.row_sense,
    )
