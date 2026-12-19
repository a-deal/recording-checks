"""Opt-in checks on real data: the public fysical SO-101 lighting study (CC BY 4.0).

Download the two ACT rollouts (normal and low light) into one folder:
  huggingface-cli download --repo-type dataset fysical/rollout_s2smoke_act_S050_30000_20261105_094228 \
      --local-dir $RC_REAL_DATA/act_normal
  huggingface-cli download --repo-type dataset fysical/rollout_s2smoke_act_S050_30000_lowlight_20261106_093046 \
      --local-dir $RC_REAL_DATA/act_low
then run:  RC_REAL_DATA=/path/to/folder pytest
Skipped when RC_REAL_DATA is not set.
"""

from __future__ import annotations

import csv
import os
import statistics

import pytest

import checks

# Front-camera median brightness measured on Dec 18, 2026 (0-255).
EXPECTED_FRONT_LUMA = {"act_normal": 161.0, "act_low": 154.3}

# Absolute luma tolerance. Decode and rounding can move the median by a little under 1.
LUMA_TOLERANCE = 1.0

pytestmark = pytest.mark.skipif(
    not os.environ.get("RC_REAL_DATA"),
    reason="set RC_REAL_DATA to run on the fysical datasets",
)


def real_data_root() -> str:
    """Return the folder that holds act_normal and act_low."""
    root = os.environ.get("RC_REAL_DATA")
    if root is None:
        return ""
    return root


def read_result_rows(csv_path: str) -> list[dict[str, str]]:
    """Read every row from a finished episodes.csv."""
    with open(csv_path) as csv_file:
        return list(csv.DictReader(csv_file))


@pytest.fixture(scope="module", params=sorted(EXPECTED_FRONT_LUMA))
def result(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[str, list[dict[str, str]]]:
    """Run checks on one fysical rollout and return its name plus CSV rows."""
    name = request.param
    out = tmp_path_factory.mktemp(name)
    dataset_dir = os.path.join(real_data_root(), name)
    checks.run(dataset_dir, str(out), stride=3)
    csv_path = str(out / "episodes.csv")
    rows = read_result_rows(csv_path)
    return name, rows


def result_rows(result: tuple[str, list[dict[str, str]]]) -> list[dict[str, str]]:
    """Return the CSV rows from a real-data fixture result."""
    return result[1]


def result_name(result: tuple[str, list[dict[str, str]]]) -> str:
    """Return the dataset name from a real-data fixture result."""
    return result[0]


def test_recording_is_clean(result: tuple[str, list[dict[str, str]]]) -> None:
    """These fysical rollouts should pass length, timing, freeze, and exposure checks."""
    rows = result_rows(result)
    for row in rows:
        assert row["R1_lengths_agree"] == "PASS"
        assert row["R2_no_dropped_frames"] == "PASS"
        assert row["R4_camera_not_frozen"] == "PASS"
        # Even in low light the exposure check passes, because auto-exposure hides the drop.
        assert row["R5_usable_exposure"] == "PASS"


def test_timestamps_are_computed(result: tuple[str, list[dict[str, str]]]) -> None:
    """These files store nominal timestamps, so R3 should warn on every row."""
    rows = result_rows(result)
    for row in rows:
        assert row["R3_measured_timestamps"] == "WARN"


def front_luma_values(rows: list[dict[str, str]]) -> list[float]:
    """Collect front-camera luma values from result rows."""
    values = []
    for row in rows:
        if row["camera"] == "observation.images.front":
            values.append(float(row["luma"]))
    return values


def test_front_brightness_matches_reported(result: tuple[str, list[dict[str, str]]]) -> None:
    """Front-camera median brightness should match the value recorded on Dec 18."""
    name = result_name(result)
    rows = result_rows(result)
    luma = statistics.median(front_luma_values(rows))
    expected = EXPECTED_FRONT_LUMA[name]
    assert luma == pytest.approx(expected, abs=LUMA_TOLERANCE)
