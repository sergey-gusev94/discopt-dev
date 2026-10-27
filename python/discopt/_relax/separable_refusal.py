"""Exact, bounded refusal of a futile expanded separable-bound match.

A nonzero mixed difference witnesses a mixed coefficient in a quadratic.
Conservative dyadic envelopes ensure floating-point distribution preserves it.
The check proves the expanded matcher cannot return an accepted bound. If
that legacy traversal completes, it returns ``None``; deep inputs may instead
fail before that point. The check supplies no optimization certificate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from discopt.modeling.core import BinaryOp, Constant, SumOverExpression, UnaryOp, Variable

_MAX_NODES = 2048
_MAX_EDGES = 4096
_MAX_PENDING = 4096
_MAX_NUMERATOR = 1 << 53
_MAX_DENOMINATOR_EXPONENT = 900
_MIN_EXPANSION = 4096


class _Unknown(Exception):
    """The bounded check has no refusal certificate."""


@dataclass(frozen=True)
class _Polynomial:
    degree: int
    occurrences: int
    numerator: int
    denominator: int
    values: tuple[int, int, int, int]


def _literal(node) -> float:
    if type(node) is not Constant or node.value.shape != ():
        raise _Unknown
    value = float(node.value)
    if not math.isfinite(value):
        raise _Unknown
    return value


def _children(node):
    kind = type(node)
    if kind in (Constant, Variable):
        return ()
    if kind is UnaryOp and node.op == "neg":
        return (node.operand,)
    if kind is SumOverExpression:
        return node.terms
    if kind is BinaryOp:
        if node.op in ("+", "-", "*"):
            return node.left, node.right
        if node.op == "**" and _literal(node.right) in (0.0, 1.0, 2.0):
            return (node.left,)
        if node.op == "/":
            divisor = _literal(node.right)
            if divisor and math.frexp(abs(divisor))[0] == 0.5:
                return (node.left,)
    raise _Unknown


def _check(result: _Polynomial) -> _Polynomial:
    if (
        result.degree > 2
        or result.numerator >= _MAX_NUMERATOR
        or result.denominator > _MAX_DENOMINATOR_EXPONENT
    ):
        raise _Unknown
    return result


def _capture(root, variables: dict[int, int], expansion_limit: int) -> _Polynomial:
    memo = {}
    active = set()
    edges = 0
    stack = [(root, False)]
    while stack:
        node, complete = stack.pop()
        key = id(node)
        if key in memo:
            continue
        if not complete:
            if key in active or len(memo) + len(active) >= _MAX_NODES:
                raise _Unknown
            children = _children(node)
            edges += len(children)
            if edges > _MAX_EDGES or len(stack) + len(children) + 1 > _MAX_PENDING:
                raise _Unknown
            active.add(key)
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(children))
            continue
        active.remove(key)
        kind = type(node)
        if kind is Constant:
            numerator, denominator = _literal(node).as_integer_ratio()
            result = _Polynomial(
                0, 1, max(1, abs(numerator)), denominator.bit_length() - 1, (numerator,) * 4
            )
        elif kind is Variable:
            if key not in variables or node.shape != ():
                raise _Unknown
            odd = variables[key] % 2
            result = _Polynomial(1, 1, 1, 0, (0, 1 - odd, odd, 1))
        elif kind is BinaryOp and node.op == "*":
            left, right = memo[id(node.left)], memo[id(node.right)]
            result = _Polynomial(
                left.degree + right.degree,
                min(expansion_limit + 1, left.occurrences * right.occurrences),
                left.numerator * right.numerator,
                left.denominator + right.denominator,
                tuple(a * b for a, b in zip(left.values, right.values)),
            )
        elif kind is BinaryOp and node.op == "**":
            base = memo[id(node.left)]
            power = int(_literal(node.right))
            result = _Polynomial(
                base.degree * power,
                min(expansion_limit + 1, base.occurrences**power),
                max(1, base.numerator**power),
                base.denominator * power,
                tuple(value**power for value in base.values),
            )
        elif kind is BinaryOp and node.op == "/":
            base = memo[id(node.left)]
            divisor = _literal(node.right)
            # frexp gives divisor=sign*2**(exponent-1); dyadic division
            # changes a common denominator, without a rounded reciprocal.
            exponent = math.frexp(abs(divisor))[1] - 1
            denominator = base.denominator + exponent
            shift = max(0, -denominator)
            sign = 1 if divisor > 0 else -1
            result = _Polynomial(
                base.degree,
                base.occurrences,
                base.numerator << shift,
                max(0, denominator),
                tuple(sign * (value << shift) for value in base.values),
            )
        else:
            children = _children(node)
            parts = [memo[id(child)] for child in children]
            denominator = max((part.denominator for part in parts), default=0)
            weights = [1 << (denominator - part.denominator) for part in parts]
            signs = [1] * len(parts)
            if kind is UnaryOp:
                signs[0] = -1
            elif kind is BinaryOp and node.op == "-":
                signs[1] = -1
            result = _Polynomial(
                max((part.degree for part in parts), default=0),
                min(expansion_limit + 1, sum(part.occurrences for part in parts)),
                max(1, sum(weight * part.numerator for part, weight in zip(parts, weights))),
                denominator,
                tuple(
                    sum(
                        sign * weight * part.values[lane]
                        for sign, weight, part in zip(signs, weights, parts)
                    )
                    for lane in range(4)
                ),
            )
        memo[key] = _check(result)
    return memo[id(root)]


def futile_separable_expansion(term, model, *, expansion_limit: int) -> bool:
    """Prove that this raw term's expanded separable match must fail.

    Call only after exact univariate recognition fails, in integer-power
    expansion mode. A zero probe is inconclusive. The expansion upper limit
    matters: an oversized square can otherwise remain intact and receive the
    existing even-power bound, so mathematical nonseparability alone is not
    enough to skip that path.
    """
    if (
        type(term) is not BinaryOp
        or term.op not in ("*", "**", "/")
        or not 32 <= len(model._variables) <= 128
    ):
        return False
    variables = {id(variable): index for index, variable in enumerate(model._variables)}
    try:
        result = _capture(term, variables, expansion_limit)
    except _Unknown:
        return False
    if result.degree != 2 or not _MIN_EXPANSION <= result.occurrences <= expansion_limit:
        return False
    zero, left, right, both = result.values
    return both - left - right + zero != 0
