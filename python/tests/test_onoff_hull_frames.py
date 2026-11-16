"""The baseline ordinary caller chain stays pinned in both startup modes."""

import json
import os
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize("route", ["inline", "worker"])
@pytest.mark.parametrize("enabled", ["0", "1"])
def test_baseline_frame_fingerprint(route, enabled, tmp_path):
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        pytest.skip("pinned CPython 3.12 data-stack contract")
    root = Path(__file__).parent
    expected = json.loads((root / "onoff_hull_frame_layout.json").read_text())[route]
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(
        DISCOPT_ONOFF_HULL=enabled,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    output = tmp_path / "frames.json"
    subprocess.run(
        [sys.executable, str(root / "_onoff_hull_frame_probe.py"), route, str(output)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    actual = json.loads(output.read_text())
    for row in actual:
        if row["name"] == "<module>":
            row["file"] = "<driver>"
        elif row["file"].endswith("/threading.py"):
            row["file"] = "stdlib/threading.py"
    assert actual == expected


@pytest.mark.parametrize("startup", ["0", "1"])
def test_import_time_availability(startup):
    env = dict(os.environ, DISCOPT_ONOFF_HULL=startup)
    code = """
import os
from discopt.modeling import core
before=core._onoff_hull_step
os.environ['DISCOPT_ONOFF_HULL']='0' if before else '1'
assert core._onoff_hull_step is before
assert (before is not None)==(STARTUP=='1')
""".replace("STARTUP", repr(startup))
    subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
