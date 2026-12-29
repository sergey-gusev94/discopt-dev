"""The approved baseline worker and accepted inline caller-chain contracts."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("levels", ["0", "1"])
@pytest.mark.parametrize("onehot", ["0", "1"])
@pytest.mark.parametrize("route", ["worker", "inline", "inline_off"])
def test_ordinary_entropy_caller_chain(route, onehot, levels, tmp_path):
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        pytest.skip("the recorded solve-frame contract is for CPython 3.12")
    root = Path(__file__).parent
    fixture = json.loads((root / "solve_frame_layout.json").read_text())
    expected = fixture[route]
    if route == "inline":
        # The approved chain includes the now optional composite scope.
        expected = [
            row for row in expected if row["name"] != "_scoped_composite_envelopes.<locals>.wrapped"
        ]
    output = tmp_path / "frames.json"
    # Pin defaults and startup-off separately; inherited experiment flags must
    # not silently select a different path.
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    if route == "inline_off":
        env.update({switch: "0" for switch in fixture["off_switches"]})
    env["DISCOPT_ONEHOT_TRANSPORT_FLOOR"] = onehot
    env["DISCOPT_BOOLEAN_EXACT_LEVELS"] = levels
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
    assert len(actual) == {"worker": 13, "inline": 23, "inline_off": 17}[route]
    assert actual == expected
