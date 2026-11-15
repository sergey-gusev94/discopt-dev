"""The approved baseline worker and accepted inline caller-chain contracts."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("route", ["worker", "inline", "inline_off"])
def test_ordinary_entropy_caller_chain(route, tmp_path):
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        pytest.skip("the recorded solve-frame contract is for CPython 3.12")
    root = Path(__file__).parent
    fixture = json.loads((root / "solve_frame_layout.json").read_text())
    expected = fixture[route]
    output = tmp_path / "frames.json"
    # Pin defaults and startup-off separately; inherited experiment flags must
    # not silently select a different path.
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    if route == "inline_off":
        env.update({switch: "0" for switch in fixture["off_switches"]})
    subprocess.run(
        [sys.executable, str(root / "_frame_layout_probe.py"),
         "inline" if route == "inline_off" else route, str(output)],
        env=env, check=True, capture_output=True, text=True, timeout=90,
    )
    actual = json.loads(output.read_text())
    for row in actual:
        if row["name"] == "<module>":
            row["file"] = "<driver>"
        elif row["file"].endswith("/threading.py"):
            row["file"] = "stdlib/threading.py"
    assert len(actual) == {"worker": 13, "inline": 24, "inline_off": 17}[route]
    assert actual == expected


@pytest.mark.parametrize("decorator,switch", [
    ("_scoped_composite_envelopes", "DISCOPT_COMPOSITE_ENVELOPES"),
    ("_fractional_homogenization", "DISCOPT_FRACTIONAL_HOMOGENIZATION"),
])
def test_disabled_decorator_returns_original(decorator, switch, monkeypatch):
    import discopt.solver as solver

    def solve(model):
        return model

    monkeypatch.setenv(switch, "0")
    assert getattr(solver, decorator)(solve) is solve


@pytest.mark.parametrize("enabled", [
    None,
    "DISCOPT_SHARED_SERVICE_PERSPECTIVE",
    "DISCOPT_TRIM_LOSS_CELLS",
    "DISCOPT_NUCLEAR_ROOT_BOUNDS",
    "DISCOPT_CHORDAL_SHOR",
    "DISCOPT_FRUSTRATED_CYCLES",
])
def test_ownership_body_selection(enabled, monkeypatch):
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        pytest.skip("the recorded solve-frame contract is for CPython 3.12")
    from discopt.modeling import core

    for switch in (
        "DISCOPT_SHARED_SERVICE_PERSPECTIVE", "DISCOPT_TRIM_LOSS_CELLS",
        "DISCOPT_NUCLEAR_ROOT_BOUNDS", "DISCOPT_CHORDAL_SHOR",
    ):
        monkeypatch.setenv(switch, "1" if switch == enabled else "0")
    monkeypatch.setattr(core._frustrated_cycles, "ENABLED", enabled == "DISCOPT_FRUSTRATED_CYCLES")

    def solve(model):
        return model

    wrapped = core._solve_leaves_model_unchanged(solve)
    # Chordal owns an additional lifetime when enabled. Inspect the ownership
    # body inside it, whose capacity must stay unchanged in every enabled mode.
    while wrapped.__code__.co_qualname != "_solve_leaves_model_unchanged.<locals>.wrapper":
        wrapped = wrapped.__wrapped__
    assert (wrapped.__code__.co_nlocals, wrapped.__code__.co_stacksize) == (
        (6, 7) if enabled is None else (13, 8)
    )
