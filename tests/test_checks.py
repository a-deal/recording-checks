"""Plant known faults in a small synthetic dataset and check that each one is caught."""
import csv
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import checks  # noqa: E402
import make_fake_dataset  # noqa: E402


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    root = tmp_path_factory.mktemp("fake")
    out = tmp_path_factory.mktemp("out")
    make_fake_dataset.build(root)
    checks.run(str(root), str(out), stride=3)
    with open(out / "episodes.csv") as f:
        return {int(r["episode"]): r for r in csv.DictReader(f)}


def test_dark_episode_fails_exposure(rows):
    assert rows[1]["R5_usable_exposure"] == "FAIL"


def test_dropped_frame_fails_timing(rows):
    assert rows[2]["R2_no_dropped_frames"] == "FAIL"


def test_frozen_camera_fails(rows):
    assert rows[3]["R4_camera_not_frozen"] == "FAIL"


def test_dark_episode_flagged_as_outlier(rows):
    assert rows[1]["R6_like_the_rest"].startswith("WARN")


@pytest.mark.parametrize("episode", [0, 4, 5, 6])
def test_clean_episodes_have_no_fails(rows, episode):
    r = rows[episode]
    fails = {k: v for k, v in r.items() if k.startswith("R") and v == "FAIL"}
    assert not fails, f"false alarm on episode {episode}: {fails}"
