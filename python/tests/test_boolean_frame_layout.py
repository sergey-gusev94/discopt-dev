"""Compare refusing startup-on/off routes against the pinned baseline frames."""

import json, os, subprocess, sys
from pathlib import Path
import pytest


@pytest.mark.parametrize("route", ["worker", "inline"])
@pytest.mark.parametrize("enabled", [False, True])
def test_baseline_fingerprint(route, enabled, tmp_path):
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        pytest.skip("pinned CPython 3.12")
    root = Path(__file__).parent
    expected = json.loads((root / "boolean_frame_layout.json").read_text())[route]
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        DISCOPT_BOOLEAN_EXACT=str(int(enabled)),
        DISCOPT_BOOLEAN_EXACT_LEVELS=str(int(enabled)),
    )
    output = tmp_path / "frames.json"
    subprocess.run(
        [sys.executable, str(root / "_boolean_frame_probe.py"), route, str(output)],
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
def test_import_availability_snapshot(startup):
    env = dict(os.environ, DISCOPT_BOOLEAN_EXACT=startup, DISCOPT_BOOLEAN_EXACT_LEVELS=startup)
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import os, discopt
from discopt import _boolean_availability as a
assert a.AVAILABLE == {startup == "1"}
os.environ['DISCOPT_BOOLEAN_EXACT']='0'
assert not a.enabled()
os.environ['DISCOPT_BOOLEAN_EXACT']='1'
os.environ['DISCOPT_BOOLEAN_EXACT_LEVELS']='1'
assert a.enabled() == {startup == "1"}
assert a.levels_enabled() == {startup == "1"}
""",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_startup_disabled_level_extension_cannot_be_enabled_later():
    env = dict(os.environ, DISCOPT_BOOLEAN_EXACT="1", DISCOPT_BOOLEAN_EXACT_LEVELS="0")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os, discopt
from discopt import _boolean_availability as a
assert a.AVAILABLE and not a.LEVELS_AVAILABLE
os.environ['DISCOPT_BOOLEAN_EXACT_LEVELS']='1'
assert a.enabled() and not a.levels_enabled()
""",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
