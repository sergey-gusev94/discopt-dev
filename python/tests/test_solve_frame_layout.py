"""The approved baseline worker and accepted inline caller-chain contracts."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("route", ["worker", "inline"])
def test_ordinary_entropy_caller_chain(route, tmp_path):
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        pytest.skip("the recorded solve-frame contract is for CPython 3.12")
    root = Path(__file__).parent
    expected = json.loads((root / "solve_frame_layout.json").read_text())[route]
    output = tmp_path / "frames.json"
    # Feature defaults define the admitted ordinary path. Inherited experiment
    # flags must not silently turn this into a switch-off-only regression.
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    subprocess.run(
        [sys.executable, str(root / "_frame_layout_probe.py"), route, str(output)],
        env=env, check=True, capture_output=True, text=True, timeout=90,
    )
    actual = json.loads(output.read_text())
    for row in actual:
        if row["name"] == "<module>":
            row["file"] = "<driver>"
        elif row["file"].endswith("/threading.py"):
            row["file"] = "stdlib/threading.py"
    assert len(actual) == (13 if route == "worker" else 24)
    assert actual == expected
