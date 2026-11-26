"""Source-preserving option hull preparation and completed pre-route solve.

Import-time availability is owned by solver.py. A refusal never writes to the
entry dictionary, its budgets, the model, or its solution records.
"""

from __future__ import annotations

import math
import os
import time
from contextvars import ContextVar
from fractions import Fraction as Q
from weakref import WeakSet

from .option_hull import (
    _BOUND_SLOPE,
    Refusal,
    Row,
    Work,
    components,
    discopt_certificate,
    rational,
    selector_row,
    upper,
)

from discopt._solve_features import OPTION, enabled

_ACTIVE = ContextVar("option_zonotopes_active", default=False)
# Cache only refusals, never cuts or successful certificates. A refusal is
# conservative even if this live object is later edited; a new model gets a
# fresh attempt. Weak references neither mutate nor retain caller models.
_REFUSED = WeakSet()


def _affine(expression, offsets, work, limits=None, side=None):
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        IndexExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    # A postorder walk avoids extra recursive frames on deep NL sums. The cache
    # belongs to this row; every visited reference and merge is budgeted.
    stack = [(expression, False)]
    memo = {}
    edges = {}
    eta = Q(1, 2**1074)
    inflate = 1 + Q(1, 2**53)
    def error_bound(value):
        # Outward dyadic compression keeps repeated (1+u) products bounded.
        return work.number(Q(upper(value)))

    while stack:
        e, done = stack.pop()
        work.charge()
        if id(e) in memo:
            continue
        typ = type(e)
        if typ is Constant:
            if e.value.size != 1:
                raise Refusal("array affine expression")
            x = rational(e.value.item())
            memo[id(e)] = ({}, x, {}, abs(x), 1, Q(0), Q(1), Q(1))
            continue
        if typ is Variable:
            if e.size != 1:
                raise Refusal("array variable without scalar index")
            i = offsets[id(e)]
            memo[id(e)] = ({i: Q(1)}, Q(0), {i: Q(1)}, Q(0), 1, Q(0), Q(1), Q(1))
            continue
        if typ is IndexExpression and type(e.base) is Variable:
            i = _column(e, offsets)
            memo[id(e)] = ({i: Q(1)}, Q(0), {i: Q(1)}, Q(0), 1, Q(0), Q(1), Q(1))
            continue
        if typ is SumOverExpression:
            if len(e.terms) > 262144:
                raise Refusal("capture references")
            work.charge(len(e.terms))
            children = list(e.terms)
        else:
            children = (
                [e.operand]
                if typ is UnaryOp and e.op == "neg"
                else (
                    [e.left, e.right] if typ is BinaryOp and e.op in ["+", "-", "*", "/"] else None
                )
            )
        if children is None:
            raise Refusal("nonaffine or unsupported expression")
        edges[id(e)] = children
        if not done:
            stack.append((e, True))
            stack.extend((c, False) for c in reversed(children))
            continue
        values = [memo[id(c)] for c in children]
        if typ is SumOverExpression:
            aa = {}
            mm = {}
            b = Q(0)
            cmag = Q(0)
            operations = max(0, len(values) - 1)
            underflow = Q(0)
            for a, c, mag, cm, n, error, _, _ in values:
                work.charge(len(a) + len(mag) + 1)
                for i, v in a.items():
                    aa[i] = work.number(aa.get(i, Q(0)) + v)
                for i, v in mag.items():
                    mm[i] = work.number(mm.get(i, Q(0)) + v)
                b = work.number(b + c)
                cmag = work.number(cmag + cm)
                operations += n
                underflow = error_bound((underflow + error) * inflate + eta)
            memo[id(e)] = ({i: v for i, v in aa.items() if v}, b, mm, cmag, operations, underflow,
                           min(v[6] for v in values) if values else Q(1),
                           max(v[7] for v in values) if values else Q(1))
            continue
        if len(values) == 1:
            a, b, mag, c, n, error, small, big = values[0]
            memo[id(e)] = ({i: -v for i, v in a.items()}, -b, mag, c, n + 1, error, small, big)
            continue
        a, b, ma, ca, na, ea, sa, ba = values[0]
        c, d, mc, cc, nc, ec, sc, bc = values[1]
        work.charge(len(a) + len(c) + len(ma) + len(mc))
        if e.op in ["*", "/"]:
            if e.op == "*" and not a:
                a, b, c, d, ma, mc, ca, cc, na, nc, ea, ec, sa, sc, ba, bc = c, d, a, b, mc, ma, cc, ca, nc, na, ec, ea, sc, sa, bc, ba
            if c or mc or (e.op == "/" and not d):
                raise Refusal("nonlinear multiplication or division")
            if e.op == "/":
                # Literal division has reciprocal rounding as well as product
                # error. Refuse it rather than silently certify a multiplication.
                raise Refusal("division expression")
            # A computed scalar has its own error multiplied by an unbounded
            # operand. Admit literal scalar factors only.
            if nc != 1 or ec:
                raise Refusal("computed scalar multiplier")
            # Tape constant folding may reassociate products. Bound every
            # partial product in any order, not just the written AST order.
            small = work.number(sa * min(Q(1), abs(d)))
            big = work.number(ba * max(Q(1), abs(d)))
            if small < Q(1, 2**900) or big > 2**900:
                raise Refusal("scalar product range")
            # A contraction of one finite input cannot overflow. Within a
            # row, however, several such terms can overflow during summation.
            # Check the whole row when any multiplied input is unbounded.
            contraction = na == 1 and len(ma) == 1 and not ca and abs(d) <= 1
            if limits is not None:
                if any(limits[i] is None for i in ma):
                    if contraction and side is None:
                        pass  # Standalone expression, with no row premise.
                    elif side is None or na != 1 or len(ma) != 1 or ca:
                        raise Refusal("unbounded product operand")
                else:
                    peak = (ca + sum(v * limits[i] for i, v in ma.items())) * abs(d) / small
                    if peak > 2**1000:
                        raise Refusal("product operand range")
            memo[id(e)] = (
                {i: work.number(v * d) for i, v in a.items()},
                work.number(b * d),
                {i: work.number(v * cc) for i, v in ma.items()},
                work.number(ca * cc),
                na + nc + 1,
                error_bound(ea * abs(d) * inflate + eta),
                small, big,
            )
        else:
            sign = 1 if e.op == "+" else -1
            aa = dict(a)
            mm = dict(ma)
            for i, v in c.items():
                aa[i] = work.number(aa.get(i, Q(0)) + sign * v)
            for i, v in mc.items():
                mm[i] = work.number(mm.get(i, Q(0)) + v)
            memo[id(e)] = (
                {i: v for i, v in aa.items() if v},
                work.number(b + sign * d),
                mm,
                ca + cc,
                na + nc + 1,
                error_bound((ea + ec) * inflate + eta),
                min(sa, sc), max(ba, bc),
            )
    result = list(memo[id(expression)])
    # Tape sums may be balanced instead of left-to-right. Pay up to N later
    # roundings on every absolute error, regardless of the sum order.
    n = 4 * result[4] + 8
    result[5] = error_bound(result[5] / (1 - n * Q(1, 2**53)))
    if limits is not None and side is not None:
        unknown = {i for i in result[2] if limits[i] is None}
        if not unknown:
            peak = result[3] + sum(v * limits[i] for i, v in result[2].items())
            if peak > 2**1000:
                raise Refusal("row operand range")
            return tuple(result)
        if len(unknown) > 2:
            raise Refusal("unbounded scaled row")
        # Count literal occurrences, including shared-DAG references. Exact
        # coefficient collection alone cannot distinguish x from .6*x+.4*x;
        # the latter can have extra rounding/overflow before collection.
        occurrences = {}
        todo = [expression]
        while todo:
            work.charge()
            node = todo.pop()
            if not unknown.intersection(memo[id(node)][2]):
                continue
            if id(node) in edges:
                todo.extend(edges[id(node)])
            else:
                for i in unknown.intersection(memo[id(node)][0]):
                    occurrences[i] = occurrences.get(i, 0) + 1
                    if occurrences[i] > 1:
                        raise Refusal("unbounded scaled row")
        _check_unbounded_row(result, side, limits, occurrences, work)
    return tuple(result)


def _column(e, offsets):
    """Column of a variable indexed by one integer per axis."""
    import numpy as np

    var = e.base
    try:
        index = e.index if isinstance(e.index, tuple) else (e.index,)
        if len(index) != len(var.shape) or any(
            type(j) not in (int, np.int32, np.int64) for j in index
        ):
            raise Refusal("nonscalar index")
        index = tuple(j + n if j < 0 else j for j, n in zip(index, var.shape))
        return offsets[id(var)] + int(np.ravel_multi_index(index, var.shape))
    except (IndexError, ValueError, KeyError, TypeError):
        raise Refusal("unknown variable index") from None


def _limit(lo, hi, work):
    """Finite magnitude limit of a column with exact declared bounds lo and hi."""
    m = max(abs(lo), abs(hi))
    return work.number((m + max(Q(1e-4), Q(1, 10**6) + m * Q(1e-4))) / (1 - _BOUND_SLOPE))


def _premise_rows(con, offsets, work, limits):
    """Counted operations and the <= rows of one constraint that is an affine premise."""
    try:
        parsed = _affine(con.body, offsets, work, limits, rational(con.rhs))
        a, c, mag, cmag, operations, underflow, _, _ = parsed
    except Refusal as exc:
        if str(exc) in ["work/deadline", "rational bit limit"]:
            raise
        return 0, []
    a = {i: v for i, v in a.items() if v}
    if not a or set(mag) - set(a):
        # A cancelled nuisance column still affects literal floating
        # evaluation. Its value has no certified component box here.
        return operations, []
    rhs = rational(con.rhs) - c
    sense = getattr(con.sense, "value", con.sense)
    signs = [1, -1] if sense == "==" else [1] if sense == "<=" else [-1] if sense == ">=" else []
    return operations, [
        Row({i: sign * v for i, v in a.items()}, sign * rhs, mag, cmag, operations, underflow)
        for sign in signs
    ]


def _check_unbounded_row(parsed, side, limits, occurrences, work):
    """Allow at most two inputs, with at most one expanding leaf.

    Finite results use the ordinary activity allowance. Only one variable
    product can overflow. If it overflows negatively, its exact magnitude is
    at least MAX_FLOAT + half an ulp; the other unbounded contribution is at
    most MAX_FLOAT. The bounded remainder and row side are below 2**900,
    much smaller than half an ulp at MAX_FLOAT (2**970), so an accepted -inf
    upper activity already satisfies the exact upper row. Positive overflow
    rejects that upper side. No inf-inf cancellation is possible.
    """
    a, c, mag, cmag = parsed[:4]
    work.charge(len(a) + len(mag) + 1)
    unknown = {i for i in mag if limits[i] is None}
    if not 1 <= len(unknown) <= 2:
        raise Refusal("unbounded scaled row")
    if any(occurrences[i] != 1 or mag[i] != abs(a.get(i, 0)) for i in unknown):
        raise Refusal("unbounded scaled row")
    if sum(abs(a[i]) > 1 for i in unknown) > 1:
        raise Refusal("unbounded scaled row")
    # Matrix checks re-test positive overflow against a representability floor
    # |a_i| * (2**-51 * |x_i|). Keep that floor finite even at MAX_FLOAT;
    # otherwise +inf > +inf is false and the matrix route can accept it.
    if any(abs(a[i]) > 2**50 for i in unknown):
        raise Refusal("unbounded scaled row")
    remainder = abs(side - c) + cmag + sum(v * limits[i] for i, v in mag.items() if i not in unknown)
    if remainder > 2**900:
        raise Refusal("unbounded scaled row")


def _screen(model, deadline, work_limit):
    """Cheap necessary conditions for a component, checked before exact capture.

    Returns False only when capture and components cannot find a component, so
    preparation would return no rows. Returns True when the conditions hold, and
    also when a size guard, an unknown constraint kind or this screen's own work
    limits leave the answer to the full capture. Exact capture reads every row
    and bound; this screen reads row supports and prices only the candidate
    selector rows, with its own budget. It does not change capture's rows,
    budget or result.
    """
    import numpy as np

    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        Constraint,
        IndexExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
        VarType,
    )

    if sum(v.size for v in model._variables) > 262144:
        return True
    offsets = {}
    integer = set()
    binary = set()
    n = 0
    for var in model._variables:
        offsets[id(var)] = n
        if var.var_type in (VarType.INTEGER, VarType.BINARY):
            for j, (lo, hi) in enumerate(zip(np.ravel(var.lb), np.ravel(var.ub))):
                integer.add(n + j)
                if lo == 0 and hi == 1:
                    binary.add(n + j)
        n += min(np.size(var.lb), np.size(var.ub))
    if len(binary) < 2:
        return False
    blocks = getattr(model, "_builder_linear_blocks", ())
    if len(model._constraints) + sum(A.shape[0] for A, *_ in blocks) > 32768:
        return True
    if sum(A.nnz for A, *_ in blocks) > 262144:
        return True

    # The support of a row is the set of its literal variable leaves. Capture
    # keeps a row only if its exact coefficients have that same support. A row
    # is dropped here only where _affine refuses it, and the screen never
    # rejects on an upper limit, so extra rows only weaken it.
    # The walk prices nothing and counts every reference it pops. Half of
    # capture's work limit keeps its cost well below capture's on models it
    # cannot decide.
    supports = []
    nodes = 0
    walk_limit = work_limit // 2
    for con in list(model._constraints) + model._builder_linear_constraints(lazy=True):
        if not isinstance(con, Constraint):
            return True
        if time.monotonic() >= deadline:
            raise Refusal("work/deadline")
        stack = [con.body]
        seen = set()
        support = set()
        while stack:
            e = stack.pop()
            # Charge every popped reference, so repeated references cannot
            # escape the walk budget.
            nodes += 1
            if nodes > walk_limit:
                return True
            if id(e) in seen:
                continue
            seen.add(id(e))
            typ = type(e)
            if typ is Constant:
                if e.value.size != 1:
                    break
            elif typ is Variable:
                if e.size != 1:
                    break
                if id(e) not in offsets:
                    return True
                support.add(offsets[id(e)])
            elif typ is IndexExpression and type(e.base) is Variable:
                try:
                    support.add(_column(e, offsets))
                except Refusal:
                    break
            elif typ is SumOverExpression:
                if len(e.terms) > 262144:
                    break
                stack.extend(reversed(e.terms))
            elif typ is UnaryOp and e.op == "neg":
                stack.append(e.operand)
            elif typ is BinaryOp and (
                e.op in ("+", "-") or e.op == "*" and Constant in (type(e.left), type(e.right))
            ):
                # _affine refuses a division, and a product unless one factor
                # is a literal constant.
                stack.extend((e.right, e.left))
            else:
                break
        else:
            supports.append((con, support))

    # Exact selector groups. Their rows are small, so price them as capture would.
    work = Work(work_limit, deadline)
    limits = dict.fromkeys(binary, _limit(Q(0), Q(1), work))
    groups = set()
    for con, support in supports:
        if 2 <= len(support) <= 32 and support <= binary:
            try:
                _, rows = _premise_rows(con, offsets, work, limits)
            except Refusal:
                return True
            groups.update(frozenset(r.a) for r in rows if selector_row(r, binary))

    # Some group needs an option row with continuous columns, and its block
    # needs a component of at least two columns: an option row or a pure block
    # row with two continuous columns of the block.
    # The scan charges the same work as components does for its group loop;
    # an exhausted budget or a passed deadline leaves the answer to capture.
    incidence = {}
    for j, (_, support) in enumerate(supports):
        for v in support:
            incidence.setdefault(v, []).append(j)

    def tested(j):
        work.charge(len(supports[j][1]) + 1)
        return supports[j][1]

    try:
        for group in groups:
            work.charge(sum(len(incidence[v]) for v in group) + 1)
            options = [
                s
                for s in map(tested, {j for v in group for j in incidence[v]})
                if s & integer <= group and s - integer
            ]
            block = set().union(*options) - integer
            if any(len(s - integer) >= 2 for s in options):
                return True
            for v in block:
                if any(len(s) >= 2 and s <= block for s in map(tested, incidence[v])):
                    return True
    except Refusal:
        return True
    return False


def capture(model, work):
    """Read native model rows. Unsupported nonlinear rows are not premises."""
    import numpy as np

    from discopt.modeling.core import Constraint, VarType

    offsets = {}
    lb = []
    ub = []
    integer = set()
    columns = []
    if sum(v.size for v in model._variables) > 262144:
        raise Refusal("column capture budget")
    for var in model._variables:
        offsets[id(var)] = len(lb)
        for j, (lo, hi) in enumerate(zip(np.ravel(var.lb), np.ravel(var.ub))):
            work.charge()
            i = len(lb)
            lb.append(rational(lo) if math.isfinite(lo) else None)
            ub.append(rational(hi) if math.isfinite(hi) else None)
            if var.var_type in (VarType.INTEGER, VarType.BINARY):
                integer.add(i)
            columns.append(var if var.size == 1 else var[np.unravel_index(j, var.shape)])
    if sum(i in integer and lb[i] == 0 and ub[i] == 1 for i in range(len(lb))) < 2:
        return [], lb, ub, integer, columns
    # A checked declared box is independent of the prospective cut premises.
    # Use its widest native bound allowance to rule out tape reassociation
    # overflow before relying on the affine row as a certificate premise.
    limits = [
        _limit(lo, hi, work) if lo is not None and hi is not None else None
        for lo, hi in zip(lb, ub)
    ]
    blocks = getattr(model, "_builder_linear_blocks", ())
    if len(model._constraints) + sum(A.shape[0] for A, *_ in blocks) > 32768:
        raise Refusal("row capture budget")
    if sum(A.nnz for A, *_ in blocks) > 262144:
        raise Refusal("builder capture references")
    # Lazy builder views avoid writing/moving the caller's builder-resident rows.
    constraints = list(model._constraints) + model._builder_linear_constraints(lazy=True)
    rows = []
    refs = 0
    for con in constraints:
        if not isinstance(con, Constraint):
            raise Refusal("unsupported constraint kind")
        operations, premises = _premise_rows(con, offsets, work, limits)
        refs += operations
        if refs > 262144:
            raise Refusal("capture references")
        rows.extend(premises)
    return rows, lb, ub, integer, columns


def _check_environment():
    """Premises of the binary64 error bound; do not change the caller's mode."""
    from discopt.solvers._float_environment import standard_float_environment

    if not standard_float_environment():
        raise Refusal("unsupported floating-point environment or rounding mode")
    if os.environ.get("DISCOPT_NLP_EVAL", "tape").strip().lower() != "tape":
        raise Refusal("unsupported evaluator")


def _check_tape(model):
    # Non-cached construction leaves source caches untouched. An available
    # POUNCE can still decline this particular model and fall back to JAX.
    from discopt._tape_nlp_evaluator import tape_backend_requested, try_build

    if not tape_backend_requested():
        raise Refusal("unsupported evaluator")
    if try_build(model) is None:
        raise Refusal("unsupported evaluator model")


def prepare(model, *, deadline=math.inf, work_limit=4_000_000):
    """Return containing rows and counters; caller-owned state is read-only."""
    _check_environment()
    if not _screen(model, deadline, work_limit):
        return [], []
    work = Work(work_limit, deadline)
    rows, lb, ub, integer, _ = capture(model, work)
    result = []
    details = []
    for comp in components(rows, lb, ub, integer, work):
        try:
            cuts, detail = discopt_certificate(comp, work)
        except Refusal as exc:
            if str(exc) == "work/deadline":
                raise
            continue
        if len(result) + len(cuts) > 4096:
            raise Refusal("output budget")
        result.extend(cuts)
        details.append(detail)
    if result:
        # A copied opaque evaluator may retain caller-owned mutable state.
        # Only admitted models pay for this bounded whole-expression walk.
        from discopt.modeling.core import (
            BinaryOp,
            Constant,
            FunctionCall,
            IndexExpression,
            MatMulExpression,
            Parameter,
            SumExpression,
            SumOverExpression,
            UnaryOp,
            Variable,
        )
        from discopt.serialize import _children

        known = (
            Constant,
            Variable,
            Parameter,
            IndexExpression,
            BinaryOp,
            UnaryOp,
            FunctionCall,
            MatMulExpression,
            SumExpression,
            SumOverExpression,
        )
        stack = [c.body for c in model._constraints]
        if model._objective is not None:
            stack.append(model._objective.expression)
        seen = set()
        while stack:
            node = stack.pop()
            work.charge()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if type(node) not in known:
                raise Refusal("opaque evaluator")
            if type(node) in (SumOverExpression, FunctionCall):
                children = node.terms if type(node) is SumOverExpression else node.args
                if len(children) > 262144:
                    raise Refusal("capture references")
                work.charge(len(children))
                stack.extend(children)
            else:
                stack.extend(_children(node))
    if result:
        work.charge()
        _check_tape(model)
        work.charge()
    return result, details


def _add_rows(model, *, rows):
    # Invoked by the transformation registry on its private deep copy.
    import numpy as np

    columns = [
        v if v.size == 1 else v[np.unravel_index(j, v.shape)]
        for v in model._variables
        for j in range(v.size)
    ]
    for a, b in rows:
        expr = sum((value * columns[i] for i, value in sorted(a.items())), 0.0)
        model.subject_to(expr <= b)


def _clone(model, rows):
    from discopt.transformations import Transformation

    return Transformation(
        "option-zonotopes",
        _add_rows,
        "in_place",
        "Certified outer hull rows for affine alternatives",
        exact=False,
    ).create_using(model, rows=rows)


def _marker(applicable, acted, seconds):
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
        print(
            f"[feature] name=option-zonotopes applicable={int(applicable)} "
            f"acted={int(acted)} seconds={max(0.0, seconds):.9f}",
            flush=True,
        )


def enter(entry):
    """Complete an admitted clone solve, or return None without input writes."""
    if _ACTIVE.get() or not enabled(OPTION):
        return None
    from discopt.solvers._publication import (
        LiftedRowsRefused,
        is_lifted,
        recentred,
        require_unlifted_rows,
    )

    model = entry["model"]
    if is_lifted() or model in _REFUSED:
        return None
    if recentred(model):
        _marker(False, False, 0.0)
        return None
    t = time.monotonic()
    blocked = (
        "lazy_constraints",
        "incumbent_callback",
        "node_callback",
        "cut_callback",
        "warm_start",
        "initial_point",
        "decomposition",
        "decomposition_structure",
        "ipopt_options",
        "pounce_options",
        "subnlp_options",
        "highs_options",
    )
    if any(entry.get(k) is not None for k in blocked) or entry.get("solver") not in (None, "auto"):
        _marker(False, False, time.monotonic() - t)
        return None
    try:
        cuts, _ = prepare(model, deadline=t + max(0.0, float(entry["time_limit"])))
        if not cuts:
            _REFUSED.add(model)
            _marker(False, False, time.monotonic() - t)
            return None
        clone = _clone(model, cuts)
        _check_tape(clone)
    except (Refusal, ValueError, TypeError, KeyError, MemoryError, RecursionError, OverflowError):
        _REFUSED.add(model)
        _marker(False, False, time.monotonic() - t)
        return None
    seconds = time.monotonic() - t
    if seconds >= float(entry["time_limit"]):
        _REFUSED.add(model)
        _marker(False, False, seconds)
        return None
    args = dict(entry)
    args["model"] = clone
    args["time_limit"] = max(0.0, float(entry["time_limit"]) - seconds)
    # Existing solve entry arguments include the original **kwargs dictionary.
    kwargs = args.pop("kwargs", {})
    args.update(kwargs)
    _marker(True, False, seconds)
    token = _ACTIVE.set(True)
    try:
        from discopt.solver import solve_model

        try:
            with require_unlifted_rows() as guard:
                result = solve_model(**args)
        except LiftedRowsRefused as exc:
            if exc.guard is not guard:
                raise
            return _solve_source(entry, t, solve_model)
    finally:
        _ACTIVE.reset(token)
    # Same variable layout and source objective; unknown/incomplete results stay
    # unknown. No certificate is fabricated from a missing/invalid inner bound.
    if getattr(result, "x", None) is not None:
        import numpy as np

        from discopt.validation.feasibility import verify_point

        flat = np.concatenate(
            [np.asarray(result.x[v.name], dtype=float).reshape(-1) for v in model._variables]
        )
        verdict = verify_point(model, flat, with_objective=True)
        if not verdict.ok or (
            verdict.objective is not None
            and result.objective is not None
            and abs(verdict.objective - result.objective) > 1e-7 * max(1.0, abs(verdict.objective))
        ):
            # The clone contains every source row; a source-check disagreement
            # cannot authorize a result, cutoff, or cheaper route budget.
            _marker(True, False, time.monotonic() - t - seconds)
            return _solve_source(entry, t, solve_model)
    _marker(True, True, 0.0)
    result.wall_time += seconds
    return result


def _solve_source(entry, started, solve_model):
    spent = time.monotonic() - started
    primary = float(entry["time_limit"])
    fallback = dict(entry)
    fallback["time_limit"] = max(0.0, primary - spent)
    if "incumbent_time_extension" in fallback:
        extension_spent = max(0.0, spent - primary)
        fallback["incumbent_time_extension"] = max(
            0.0, float(entry.get("incumbent_time_extension") or 0.0) - extension_spent
        )
    fallback.update(fallback.pop("kwargs", {}))
    guard = _ACTIVE.set(True)
    try:
        result = solve_model(**fallback)
    finally:
        _ACTIVE.reset(guard)
    result.wall_time += spent
    return result
