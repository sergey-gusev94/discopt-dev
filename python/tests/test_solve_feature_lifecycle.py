"""Startup selection and per-call work must agree in fresh library processes."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from discopt import _solve_features as features

FLAGS = features.OWNERSHIP_FEATURES + (features.COMPOSITE, features.FRACTIONAL)
# Independent of the production list: omitting a feature must not omit its case.
OWNERSHIP_SWITCHES = (features.SHARED_SERVICE, features.TRIM_LOSS, features.NUCLEAR,
                      features.CHORDAL, features.FRUSTRATED, features.LOWDIM,
                      features.STATION)
NON_COMPOSITE = tuple(flag for flag in FLAGS if flag != features.COMPOSITE)


def probe(mode, feature, entry, order, startup):
    root = Path(__file__).parent
    fixture = json.loads((root / "solve_frame_layout.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update({switch: "0" for switch in fixture["off_switches"]})
    env.update({switch: "1" if startup in ("on", "others_on") else "0" for switch in FLAGS})
    if startup == "default":
        del env[feature]
    if startup == "single":
        env[feature] = "1"
    if startup == "others_on":
        env[feature] = "0"
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               RAYON_NUM_THREADS="1", DISCOPT_FEATURE_MARKERS="1",
               SOLVE_FEATURE_TEST_FLAGS=json.dumps(FLAGS), SOLVE_FEATURE_TEST_START=startup)
    # Keep the request scope present in the nuclear leak regression.
    if feature == features.NUCLEAR:
        env["DISCOPT_PARTITION_PATTERNS"] = "1"
    driver = "_single_ownership_probe.py" if startup == "single" else "_solve_feature_probe.py"
    result = subprocess.run(
        [sys.executable, str(root / driver), mode, feature, entry, order],
        env=env, capture_output=True, text=True, timeout=90,
    )
    if startup == "single" and feature == features.CHORDAL and result.returncode == 77:
        pytest.skip("optional Clarabel is not installed; ownership selection was checked")
    assert result.returncode == 0, result.stdout + result.stderr
    if startup == "single":
        marker = feature.removeprefix("DISCOPT_").lower().replace("_", "-")
        assert f"name={marker} applicable=1 acted=1 " in result.stdout + result.stderr


def test_composite_envelopes_are_off_by_default():
    probe("off", features.COMPOSITE, "model", "after", "default")


@pytest.mark.parametrize("entry", ["model", "solver"])
@pytest.mark.parametrize("order", ["before", "after"])
@pytest.mark.parametrize("feature", NON_COMPOSITE)
def test_startup_off_late_enable_is_fully_inert(entry, order, feature):
    probe("off", feature, entry, order, "off")


@pytest.mark.parametrize("entry", ["model", "solver"])
@pytest.mark.parametrize("order", ["before", "after"])
@pytest.mark.parametrize("feature", FLAGS)
def test_installed_lifecycle_can_be_reenabled(entry, order, feature):
    probe("on", feature, entry, order, "on")


@pytest.mark.parametrize("startup", ["off", "on"])
@pytest.mark.parametrize("order", ["before", "after"])
@pytest.mark.parametrize("feature", features.OWNERSHIP_FEATURES)
def test_both_solve_entries_use_one_startup_selection(startup, order, feature):
    probe("selection", feature, "model", order, startup)


@pytest.mark.parametrize("entry", ["model", "solver"])
@pytest.mark.parametrize("feature", NON_COMPOSITE)
def test_another_installed_body_cannot_enable_a_startup_off_feature(entry, feature):
    probe("off", feature, entry, "after", "others_on")


@pytest.mark.parametrize("entry", ["model", "solver"])
@pytest.mark.parametrize("feature", OWNERSHIP_SWITCHES)
def test_one_ownership_feature_installs_its_complete_lifecycle(entry, feature):
    probe("single", feature, entry, "after", "single")
