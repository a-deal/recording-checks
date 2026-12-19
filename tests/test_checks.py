"""Plant known faults in a small synthetic dataset and check that each one is caught."""

from __future__ import annotations

import csv

import make_fake_dataset
import pytest

import checks

# Clean episodes in the fake dataset. Episodes 1-3 carry the planted faults.
CLEAN_EPISODES = [0, 4, 5, 6]


def read_episode_rows(csv_path: str) -> dict[int, dict[str, str]]:
    """Read episodes.csv and key each row by episode index.

    The fake dataset has one camera, so episode index uniquely identifies a row.
    """
    rows: dict[int, dict[str, str]] = {}
    with open(csv_path) as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            episode_index = int(row["episode"])
            rows[episode_index] = row
    return rows


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory) -> dict[int, dict[str, str]]:
    """Build the fake dataset, run checks, and return CSV rows keyed by episode."""
    root = tmp_path_factory.mktemp("fake")
    out = tmp_path_factory.mktemp("out")
    make_fake_dataset.build(root)
    checks.run(str(root), str(out), stride=3)
    csv_path = str(out / "episodes.csv")
    return read_episode_rows(csv_path)


def test_dark_episode_fails_exposure(rows: dict[int, dict[str, str]]) -> None:
    """Episode 1 is dark, so the exposure check must fail."""
    assert rows[1]["R5_usable_exposure"] == "FAIL"


def test_dropped_frame_fails_timing(rows: dict[int, dict[str, str]]) -> None:
    """Episode 2 drops a joint-data frame, so the timing check must fail."""
    assert rows[2]["R2_no_dropped_frames"] == "FAIL"


def test_frozen_camera_fails(rows: dict[int, dict[str, str]]) -> None:
    """Episode 3 freezes the camera, so the frozen-camera check must fail."""
    assert rows[3]["R4_camera_not_frozen"] == "FAIL"


def test_dark_episode_flagged_as_outlier(rows: dict[int, dict[str, str]]) -> None:
    """The dark episode should look unlike the rest of the dataset."""
    assert rows[1]["R6_like_the_rest"].startswith("WARN")


def failing_requirements(row: dict[str, str]) -> dict[str, str]:
    """Return requirement columns whose value is FAIL."""
    fails = {}
    keys = list(row)
    for key in keys:
        value = row[key]
        if key.startswith("R") and value == "FAIL":
            fails[key] = value
    return fails


@pytest.mark.parametrize("episode", CLEAN_EPISODES)
def test_clean_episodes_have_no_fails(rows: dict[int, dict[str, str]], episode: int) -> None:
    """Clean episodes must not raise any FAIL verdict."""
    row = rows[episode]
    fails = failing_requirements(row)
    assert not fails, "false alarm on episode " + str(episode) + ": " + str(fails)
