"""Opt-in checks on real data: the public fysical SO-101 lighting study (CC BY 4.0).

Download the two ACT rollouts (normal and low light) into one folder:
  huggingface-cli download --repo-type dataset fysical/rollout_s2smoke_act_S050_30000_20261105_094228 \
      --local-dir $RC_REAL_DATA/act_normal
  huggingface-cli download --repo-type dataset fysical/rollout_s2smoke_act_S050_30000_lowlight_20261106_093046 \
      --local-dir $RC_REAL_DATA/act_low
then run:  RC_REAL_DATA=/path/to/folder pytest
Skipped when RC_REAL_DATA is not set.
"""
import csv
import os
import statistics
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import checks  # noqa: E402

REAL = os.environ.get("RC_REAL_DATA")
pytestmark = pytest.mark.skipif(not REAL, reason="set RC_REAL_DATA to run on the fysical datasets")

# Front-camera median brightness measured on Dec 18, 2026 (0-255).
EXPECTED_FRONT_LUMA = {"act_normal": 161.0, "act_low": 154.3}


@pytest.fixture(scope="module", params=sorted(EXPECTED_FRONT_LUMA))
def result(request, tmp_path_factory):
    name = request.param
    out = tmp_path_factory.mktemp(name)
    checks.run(os.path.join(REAL, name), str(out), stride=3)
    with open(out / "episodes.csv") as f:
        return name, list(csv.DictReader(f))


def test_recording_is_clean(result):
    _, rows = result
    for r in rows:
        assert r["R1_lengths_agree"] == "PASS"
        assert r["R2_no_dropped_frames"] == "PASS"
        assert r["R4_camera_not_frozen"] == "PASS"
        assert r["R5_usable_exposure"] == "PASS"  # even in low light: auto-exposure hides it


def test_timestamps_are_computed(result):
    _, rows = result
    assert all(r["R3_measured_timestamps"] == "WARN" for r in rows)


def test_front_brightness_matches_reported(result):
    name, rows = result
    luma = statistics.median(float(r["luma"]) for r in rows if r["camera"] == "observation.images.front")
    assert luma == pytest.approx(EXPECTED_FRONT_LUMA[name], abs=1.0)
