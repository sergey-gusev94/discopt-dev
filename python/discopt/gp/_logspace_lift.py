"""Check that the built log rows cover the factorable search's row allowances."""

from __future__ import annotations

import math
import os
import sys
from copy import copy
from decimal import Decimal, localcontext
from fractions import Fraction as Q

from discopt._relax.factorable_reform import _structural_key
from discopt.modeling.core import VarType
from discopt.solvers._publication import MAX_MATRIX_CHECK_TERMS

from .logspace import Refusal, _direct, _log


def certify_factorable_lift(augmented):
    """Return the shared rewrite guard's admission check for this attempt."""
    source_rows = tuple(augmented._constraints)
    source_variables = tuple(augmented._variables)
    plan = augmented._logspace_plan

    def admit(source, lifted):
        proof = []
        try:
            _certify(plan, source_rows, source_variables, source, lifted, proof)
        except (Refusal, ArithmeticError, ValueError, TypeError, KeyError, RecursionError) as exc:
            accepted = False
            proof.append(str(exc) or "unsupported factorable row")
        else:
            accepted = True
        if os.environ.get("DISCOPT_FEATURE_MARKERS") == "1":
            detail = " ".join(proof)
            print(f"[logspace-lift] admit={int(accepted)} {detail}", file=sys.stderr)
        return accepted

    return admit


def _same_objects(left, right):
    return len(left) == len(right) and all(a is b for a, b in zip(left, right))


def _certify(plan, source_rows, source_variables, source, lifted, proof):
    provenance = getattr(lifted, "_factorable_provenance", None)
    if provenance is None:
        raise Refusal("no factorable provenance")
    del lifted._factorable_provenance
    original, definitions, rebuilt = provenance
    if (
        source is not original
        or not _same_objects(source_rows, source._constraints)
        or not _same_objects(source_variables, source._variables)
        or not _same_objects(source_variables, lifted._variables[: len(source_variables)])
        or len(rebuilt) != len(source_rows)
        or not _same_objects(definitions + rebuilt, lifted._constraints)
    ):
        raise Refusal("factorable provenance mismatch")

    physical = len(plan.low)
    aux_start = sum(v.size for v in source_variables)
    # Only physical and appended factorable columns may occur in a premise.
    parser = copy(plan)
    parser.offset = dict(plan.offset)
    parser.low = list(plan.low) + [-math.inf] * (aux_start - physical)
    parser.high = list(plan.high) + [math.inf] * (aux_start - physical)
    for j, variable in enumerate(lifted._variables[len(source_variables) :], aux_start):
        if variable.shape or variable.var_type != VarType.CONTINUOUS:
            raise Refusal("non-scalar or discrete factorable auxiliary")
        parser.offset[id(variable)] = j
        for bounds, value, sign in ((parser.low, variable.lb, -1), (parser.high, variable.ub, 1)):
            value = float(value)
            if math.isfinite(value):
                q = Q(value)
                width = (plan.tau + plan.boundtau * abs(q)) / (1 - plan.boundtau)
                value = _direct(q + sign * width, sign > 0)
            bounds.append(value)
    if len(definitions) != len(parser.low) - aux_start:
        raise Refusal("factorable auxiliaries lack defining rows")

    exact = {}
    errors = {}
    for j, row in enumerate(definitions, aux_start):
        terms, beta = _row(parser, row, "==")
        if len(terms) != 2 or any(h > j for term in terms for h, _ in term):
            raise Refusal("auxiliary definitions are not ordered monomial equations")
        (lhs, a), (rhs, b) = terms.items()
        if j in dict(rhs):
            lhs, a, rhs, b = rhs, b, lhs, a
        if dict(lhs).get(j) != 1 or j in dict(rhs) or a * b >= 0:
            raise Refusal("definition does not isolate one positive auxiliary")
        lhs = tuple((h, e) for h, e in lhs if h != j)
        ratio = _product(parser, rhs, lhs, -1)
        minimum = parser.minimum(rhs, abs(b))
        if minimum <= 0:
            raise Refusal("no positive lower bound on the defining monomial")
        # |U - V| <= rowtau + beta*(U + V), with V the defining monomial.
        # Divide by V and solve for the error in U/V before taking logs.
        relative = (plan.rowtau / minimum + 2 * beta) / (1 - beta)
        if relative >= 1:
            raise Refusal("auxiliary residual allows a zero ratio")
        errors[j] = Q(_log(1 / (1 - relative), True)) + _term_error(ratio, errors)
        exact[j] = _substitute(parser, ratio, -b / a, exact)

    for i, (old, new) in enumerate(zip(source_rows, rebuilt)):
        if new is old:
            continue
        if i >= len(plan.rows):
            raise Refusal(f"changed added row {i}")
        if old.sense == new.sense and old.rhs == new.rhs:
            # The factorable walker also rebuilds nodes with identical operations.
            pins = []
            if _structural_key(old.body, pins) == _structural_key(new.body, pins):
                continue
        if i in plan.other_premises:
            raise Refusal(f"row {i} supplies an unsupported premise")
        if i not in plan.gp_premises:
            continue
        expected, _ = plan.rows[i]
        terms, beta = _row(parser, new, old.sense)
        projected = {}
        for k, coefficient in terms.items():
            term, value = _substitute(parser, k, coefficient, exact)
            # The relative error bound applies to each sign separately.
            projected = parser.add(projected, {term: value})
        scale, mismatch = _scale(parser, expected, projected)
        positive_error = max(_term_error(k, errors) for k, c in terms.items() if c > 0)
        negative_error = max(_term_error(k, errors) for k, c in terms.items() if c < 0)
        mb, pb, built = plan.gp_premises[i]
        need = _required_slack(
            plan.rowtau / scale, beta, mismatch, positive_error, negative_error, mb, pb
        )
        proof.append(f"row={i} eta_needed={float(need):.9g} eta_built={float(built):.9g}")
        if need > built:
            raise Refusal("insufficient built allowance")


def _row(parser, row, sense):
    if row.rhs != 0 or row.sense not in ("<=", ">=", "=="):
        raise Refusal("unsupported row side or sense")
    if (row.sense == "==") != (sense == "=="):
        raise Refusal("changed row type")
    parser.intermediates, parser.finite_required, parser.rawcurved = [], {}, set()
    columns = set()
    before = parser.visits
    terms = parser.parse(row.body, columns=columns)
    if parser.rawcurved:
        raise Refusal("opposing exponents within a lifted term")
    if len(columns) > MAX_MATRIX_CHECK_TERMS or any(parser.low[j] <= 0 for j in columns):
        raise Refusal("lifted row requires positive columns")
    eps = Q(parser.visits - before + 8 * len(columns) + 9) * Q(2) ** -40
    log_low = {j: _log(Q(parser.low[j])) for j in columns}
    log_high = {
        j: _log(Q(parser.high[j]), True) if math.isfinite(parser.high[j]) else math.inf
        for j in columns
    }
    parser.tick(512 * len(columns))
    parser.check_evaluation_range(log_low, log_high, eps)
    # Bound the Jacobian term scale by the largest absolute exponent sum.
    # Allow rounding in forming the term scale and the matrix recheck floor.
    degree = max((sum(abs(a) for _, a in k) for k in terms), default=Q(0))
    beta = eps + (Q(2, 10**9) + Q(2) ** -51) * max(1, degree)
    if beta >= Q(1, 2):
        raise Refusal("large lifted evaluation allowance")
    return ({k: -c for k, c in terms.items()} if row.sense == ">=" else terms), beta


def _product(parser, left, right, power):
    powers = dict(left)
    for j, exponent in right:
        powers[j] = parser.guard(powers.get(j, Q(0)) + power * exponent)
    parser.tick(len(left))
    return tuple(sorted((j, exponent) for j, exponent in powers.items() if exponent))


def _substitute(parser, term, coefficient, exact):
    result = tuple((j, a) for j, a in term if j not in exact)
    for j, a in term:
        if j in exact:
            powers, factor = exact[j]
            if factor != 1:
                if a.denominator != 1 or abs(a) > 64:
                    raise Refusal("unsupported power of an auxiliary coefficient")
                coefficient = parser.guard(coefficient * factor ** int(a))
            result = _product(parser, result, powers, a)
    return result, coefficient


def _term_error(term, errors):
    return sum((abs(a) * errors[j] for j, a in term if j in errors), Q(0))


def _scale(parser, source, projected):
    """Find the positive monomial scale and enclose coefficient folding error."""
    if len(source) != len(projected):
        raise Refusal("lift changes the monomial support")
    # A monomial factor shifts every exponent vector by the same amount,
    # so lexicographic order in the union of columns matches the terms.
    keys = sorted({j for k in (*source, *projected) for j, _ in k})

    def ordered(polynomial):
        parser.tick(len(keys) * len(polynomial))

        def exponents(term):
            powers = dict(term)
            return tuple(powers.get(j, 0) for j in keys)

        return sorted(polynomial, key=exponents)

    pairs = list(zip(ordered(source), ordered(projected)))
    first, lifted_first = pairs[0]
    shift = _product(parser, lifted_first, first, -1)
    factor = projected[lifted_first] / source[first]
    if factor <= 0 or any(parser.low[j] <= 0 for j, _ in shift):
        raise Refusal("no positive clearing scale")
    mismatch = Q(0)
    for k, lifted_k in pairs:
        if _product(parser, k, shift, 1) != lifted_k:
            raise Refusal("lift is not a monomial multiple of the source row")
        mismatch = max(mismatch, abs(projected[lifted_k] / (source[k] * factor) - 1))
    if mismatch >= 1:
        raise Refusal("lift changes a term's sign")
    minimum = parser.minimum(shift, factor)
    if minimum <= 0:
        raise Refusal("clearing scale lacks a positive lower bound")
    return minimum, mismatch


def _exp_up(value):
    with localcontext() as ctx:
        ctx.prec = 80
        rounded = Decimal(value.numerator) / Decimal(value.denominator)
        return Q(rounded.next_plus().exp().next_plus())


def _required_slack(absolute, beta, mismatch, positive_error, negative_error, mb, pb):
    lower = (1 - beta) * (1 - mismatch) / _exp_up(positive_error)
    upper = (1 + beta) * (1 + mismatch) * _exp_up(negative_error)
    denominator = max(mb, (lower * pb - absolute) / upper)
    if denominator <= 0:
        raise Refusal("no positive lower bound on the negative term")
    return Q(_log((upper + absolute / denominator) / lower, True))
