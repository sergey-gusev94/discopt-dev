"""The per-solve ``[feature]`` lines that the MINLP benchmark harness reads.

Normal solves print nothing: stdout belongs to the caller, and ``--format json`` writes
its document there. The harness asks for the lines with ``DISCOPT_FEATURE_MARKERS=1``.
"""

from __future__ import annotations

import os


def feature_marker(name: str, *, applicable: object, acted: object, seconds: float) -> None:
    """Print one feature's marker line, only when ``DISCOPT_FEATURE_MARKERS=1``."""
    if os.environ.get("DISCOPT_FEATURE_MARKERS", "0") == "1":
        print(
            f"[feature] name={name} applicable={int(bool(applicable))} "
            f"acted={int(bool(acted))} seconds={seconds:.6f}",
            flush=True,
        )
