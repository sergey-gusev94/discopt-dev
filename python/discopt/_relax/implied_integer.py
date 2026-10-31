"""Implied-integer consequences require the bounded source and row-side owner.

The former independent Fraction collector and live-source mutation are retired.
No integer restriction is inferred by this first-design correction.
"""

from __future__ import annotations

from discopt.modeling.core import Model


def detect_implied_integers(model: Model) -> set[tuple[int, int]]:
    """Refuse unqualified integrality inference, including nonzero row sides."""
    from discopt._certified_views import suspend

    suspend("detect_implied_integers")


def mark_implied_integers(model: Model) -> int:
    """Refuse before changing any source variable type or other model content."""
    from discopt._certified_views import suspend

    suspend("mark_implied_integers")
