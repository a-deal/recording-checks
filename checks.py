#!/usr/bin/env python3
"""Recording checks for LeRobot datasets (v3, with v2.x fallback).

Treat every recorded episode like a hardware test: a few plain requirements,
checked automatically, pass / warn / fail per episode.

  python checks.py run  DATASET_DIR [--out OUT_DIR] [--stride N]
  python checks.py compare OUT_DIR_A OUT_DIR_B

`run` writes episodes.csv (one row per episode and camera) and report.md.
`compare` prints how much the pixels changed between two runs' medians.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import sys
from collections.abc import Sequence
from typing import Union

import av
import numpy as np
import pyarrow.parquet as pq

# Thresholds are settings, not truths. Change them for your setup.
LIMITS = {
    # Frame intervals. A gap longer than this many frames counts as a dropped frame.
    "max_gap_frames": 1.5,
    # Frames. Video length and joint-data length may differ by at most this many frames.
    "max_len_mismatch_frames": 2,
    # Frames. More identical frames in a row than this means the camera froze.
    "max_frozen_run": 5,
    # Mean absolute pixel difference on a 0-255 scale. Below this, two frames count as identical.
    "frozen_diff": 0.5,
    # Brightness on a 0-255 scale. Median luma below this is too dark to use.
    "luma_min": 40,
    # Brightness on a 0-255 scale. Median luma above this is too bright to use.
    "luma_max": 215,
    # Fraction of pixels, 0 to 1. A larger share crushed (<=5) or blown (>=250) fails exposure.
    "max_clipped": 0.05,
    # Robust z-score, dimensionless. Farther than this from the dataset median is an outlier.
    "outlier_z": 3.5,
}

# Rec. 601 luma weights. These match the original brightness calculation.
LUMA_RED_WEIGHT = 0.299
LUMA_GREEN_WEIGHT = 0.587
LUMA_BLUE_WEIGHT = 0.114

# Spatial downsample used before image stats. Every 4th pixel keeps decode cheap.
PIXEL_STRIDE = 4

# Pixels at or below this luma count as crushed. Scale is 0-255.
CRUSHED_LUMA = 5

# Pixels at or above this luma count as blown. Scale is 0-255.
BLOWN_LUMA = 250

# Timestamp slack in seconds. Seek can land a millisecond off the stored boundary.
TIMESTAMP_SLACK_S = 1e-3

# Absolute timestamp error. Values this close to frame_index / fps were computed, not measured.
NOMINAL_TIMESTAMP_TOLERANCE = 1e-4

# MAD scale that makes a normal distribution's robust z-score match a regular z-score.
MAD_TO_SIGMA = 1.4826

# Guard so a constant metric does not divide by zero.
MIN_POSITIVE = 1e-9

# Default frames-per-second when info.json omits fps.
DEFAULT_FPS = 30

# Default image-stat stride. Every third decoded frame is measured.
DEFAULT_STRIDE = 3

# Default v2 chunk size when info.json omits chunks_size.
DEFAULT_CHUNKS_SIZE = 1000

CsvValue = Union[str, int, float, bool]
Row = dict[str, CsvValue]
FrameSample = tuple[int, float]


def csv_column_sort_key(column_name: str) -> tuple[bool, str]:
    """Sort metric columns first, then requirement columns, each alphabetically."""
    starts_with_letter = column_name[:1].isalpha()
    is_requirement = column_name[:1] == "R"
    requirement_or_non_letter = (not starts_with_letter) or is_requirement
    return (requirement_or_non_letter, column_name)


def require_dataset_layout(root: str) -> None:
    """Stop with a clear error when the folder is missing or is not a LeRobot dataset."""
    if not os.path.isdir(root):
        raise FileNotFoundError("Dataset folder not found: " + root)
    info_path = os.path.join(root, "meta", "info.json")
    if not os.path.isfile(info_path):
        message = (
            root
            + " is not a LeRobot dataset: missing meta/info.json. "
            + "Expected a LeRobot v3 layout with meta/, data/, and videos/."
        )
        raise FileNotFoundError(message)
    data_dir = os.path.join(root, "data")
    parquet_paths = glob.glob(os.path.join(data_dir, "**", "*.parquet"), recursive=True)
    if not parquet_paths:
        message = (
            root
            + " is not a LeRobot v3 dataset: no parquet files under data/. "
            + "Expected data/chunk-*/file-*.parquet."
        )
        raise FileNotFoundError(message)


def load_info(root: str) -> dict:
    """Read meta/info.json from a dataset folder."""
    info_path = os.path.join(root, "meta", "info.json")
    with open(info_path) as info_file:
        return json.load(info_file)


def video_keys(info: dict) -> list[str]:
    """Return feature names whose dtype is video, in info.json order."""
    keys = []
    features = info.get("features", {})
    for feature_name in features:
        feature = features[feature_name]
        if feature.get("dtype") == "video":
            keys.append(feature_name)
    return keys


def parquet_columns_present(path: str, wanted: Sequence[str]) -> list[str]:
    """Return the wanted column names that actually exist in this parquet file."""
    schema_names = pq.read_schema(path).names
    present = []
    for column_name in wanted:
        if column_name in schema_names:
            present.append(column_name)
    return present


def load_frames_table(root: str) -> dict[int, list[FrameSample]]:
    """Load per-episode (frame_index, timestamp) pairs from data parquet files."""
    columns_wanted = ["episode_index", "frame_index", "timestamp"]
    rows: dict[int, list[FrameSample]] = {}
    pattern = os.path.join(root, "data", "**", "*.parquet")
    parquet_paths = sorted(glob.glob(pattern, recursive=True))
    for path in parquet_paths:
        present = parquet_columns_present(path, columns_wanted)
        table = pq.read_table(path, columns=present)
        columns = table.to_pydict()
        episode_indices = columns["episode_index"]
        frame_indices = columns["frame_index"]
        timestamps = columns["timestamp"]
        for row_index in range(len(episode_indices)):
            episode_index = episode_indices[row_index]
            frame_index = frame_indices[row_index]
            timestamp = timestamps[row_index]
            if episode_index not in rows:
                rows[episode_index] = []
            rows[episode_index].append((frame_index, timestamp))
    episode_indices = list(rows)
    for episode_index in episode_indices:
        rows[episode_index].sort()
    return rows


def episode_parquet_paths(root: str) -> list[str]:
    """Return sorted meta/episodes parquet paths, or an empty list when none exist."""
    pattern = os.path.join(root, "meta", "episodes", "**", "*.parquet")
    return sorted(glob.glob(pattern, recursive=True))


def load_v3_video_segments(
    root: str,
    info: dict,
    keys: Sequence[str],
    episode_files: Sequence[str],
) -> dict[int, dict[str, tuple[str, float | None, float | None]]]:
    """Map each v3 episode and camera to a video path plus from/to timestamps."""
    segments: dict[int, dict[str, tuple[str, float | None, float | None]]] = {}
    video_path_template = info.get("video_path", "")
    for path in episode_files:
        table = pq.read_table(path).to_pydict()
        episode_indices = table["episode_index"]
        for row_index in range(len(episode_indices)):
            episode_index = episode_indices[row_index]
            for camera_key in keys:
                try:
                    relative_path = video_path_template.format(
                        video_key=camera_key,
                        chunk_index=table["videos/" + camera_key + "/chunk_index"][row_index],
                        file_index=table["videos/" + camera_key + "/file_index"][row_index],
                    )
                    from_timestamp = table["videos/" + camera_key + "/from_timestamp"][row_index]
                    to_timestamp = table["videos/" + camera_key + "/to_timestamp"][row_index]
                    if episode_index not in segments:
                        segments[episode_index] = {}
                    absolute_path = os.path.join(root, relative_path)
                    segments[episode_index][camera_key] = (
                        absolute_path,
                        from_timestamp,
                        to_timestamp,
                    )
                except KeyError:
                    # A camera listed in info.json may be absent from this episode table.
                    pass
    return segments


def load_v2_video_segments(
    root: str,
    info: dict,
    keys: Sequence[str],
) -> dict[int, dict[str, tuple[str, float | None, float | None]]]:
    """Map each v2 episode and camera to a whole video file. from/to stay None."""
    segments: dict[int, dict[str, tuple[str, float | None, float | None]]] = {}
    video_path_template = info.get("video_path", "")
    chunks_size = info.get("chunks_size", DEFAULT_CHUNKS_SIZE)
    frames = load_frames_table(root)
    for episode_index in frames:
        for camera_key in keys:
            relative_path = video_path_template.format(
                episode_chunk=episode_index // chunks_size,
                video_key=camera_key,
                episode_index=episode_index,
            )
            if episode_index not in segments:
                segments[episode_index] = {}
            absolute_path = os.path.join(root, relative_path)
            segments[episode_index][camera_key] = (absolute_path, None, None)
    return segments


def load_episode_video_segments(
    root: str,
    info: dict,
    keys: Sequence[str],
) -> dict[int, dict[str, tuple[str, float | None, float | None]]]:
    """Return {episode: {key: (path, from_ts, to_ts)}}; from/to None means whole file."""
    episode_files = episode_parquet_paths(root)
    video_path_template = info.get("video_path", "")
    is_v3 = bool(episode_files) and ("file_index" in video_path_template)
    if is_v3:
        return load_v3_video_segments(root, info, keys, episode_files)
    return load_v2_video_segments(root, info, keys)


def compute_luma(rgb_float: np.ndarray) -> np.ndarray:
    """Convert an HxWx3 float image to a luma plane with Rec. 601 weights."""
    red = rgb_float[..., 0]
    green = rgb_float[..., 1]
    blue = rgb_float[..., 2]
    return LUMA_RED_WEIGHT * red + LUMA_GREEN_WEIGHT * green + LUMA_BLUE_WEIGHT * blue


def laplacian_response(luma: np.ndarray) -> np.ndarray:
    """Return a 4-neighbour Laplacian on the interior pixels of a luma plane."""
    center = luma[1:-1, 1:-1]
    above = luma[:-2, 1:-1]
    below = luma[2:, 1:-1]
    left = luma[1:-1, :-2]
    right = luma[1:-1, 2:]
    return -4 * center + above + below + left + right


def frame_stats(rgb: np.ndarray) -> dict[str, float]:
    """Compute brightness, contrast, sharpness, clipping, and colour ratios for one frame.

    rgb is HxWx3 uint8 and already downsampled.
    """
    rgb_float = rgb.astype(np.float32)
    luma = compute_luma(rgb_float)
    laplacian = laplacian_response(luma)
    green_mean = rgb_float[..., 1].mean()
    green_for_ratio = max(green_mean, 1e-6)
    crushed_or_blown = (luma <= CRUSHED_LUMA) | (luma >= BLOWN_LUMA)
    stats = {
        "luma": float(luma.mean()),
        "contrast": float(luma.std()),
        "sharpness": float(laplacian.var()),
        "clipped": float(crushed_or_blown.mean()),
        "r_g": float(rgb_float[..., 0].mean() / green_for_ratio),
        "b_g": float(rgb_float[..., 2].mean() / green_for_ratio),
    }
    return stats


def frame_timestamp_s(frame: av.VideoFrame, stream: av.video.stream.VideoStream) -> float | None:
    """Return the frame timestamp in seconds, or None when the decoder omitted pts."""
    if frame.pts is None:
        return None
    return float(frame.pts * stream.time_base)


def should_skip_before_start(timestamp_s: float | None, start_s: float | None) -> bool:
    """True when this decoded frame is still before the episode start, after seek slack."""
    if start_s is None:
        return False
    if timestamp_s is None:
        return False
    return timestamp_s < start_s - TIMESTAMP_SLACK_S


def should_stop_after_end(timestamp_s: float | None, end_s: float | None) -> bool:
    """True when this decoded frame is at or past the episode end, after seek slack."""
    if end_s is None:
        return False
    if timestamp_s is None:
        return False
    return timestamp_s >= end_s - TIMESTAMP_SLACK_S


def median_sample_stats(samples: list[dict[str, float]]) -> dict[str, float]:
    """Take the median of each image-stat key across sampled frames."""
    if not samples:
        return {}
    medians = {}
    first_sample = samples[0]
    for key in first_sample:
        values = []
        for sample in samples:
            values.append(sample[key])
        medians[key] = statistics.median(values)
    return medians


def video_segment_stats(
    path: str,
    start_s: float | None,
    end_s: float | None,
    stride: int,
) -> dict[str, int | float]:
    """Decode one episode video segment and return median image stats plus freeze length."""
    container = av.open(path)
    stream = container.streams.video[0]
    if start_s is not None and start_s > 0:
        seek_pts = int(start_s / stream.time_base)
        container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
    frame_count = 0
    frozen_run = 0
    max_frozen_run = 0
    previous_image = None
    samples: list[dict[str, float]] = []
    for frame in container.decode(stream):
        timestamp_s = frame_timestamp_s(frame, stream)
        if should_skip_before_start(timestamp_s, start_s):
            continue
        if should_stop_after_end(timestamp_s, end_s):
            break
        image = frame.to_ndarray(format="rgb24")[::PIXEL_STRIDE, ::PIXEL_STRIDE]
        image_i16 = image.astype(np.int16)
        if previous_image is not None:
            mean_abs_diff = np.abs(image_i16 - previous_image).mean()
            if mean_abs_diff < LIMITS["frozen_diff"]:
                frozen_run += 1
                max_frozen_run = max(max_frozen_run, frozen_run)
            else:
                frozen_run = 0
        previous_image = image_i16
        if frame_count % stride == 0:
            samples.append(frame_stats(image))
        frame_count += 1
    container.close()
    stats = median_sample_stats(samples)
    stats["video_frames"] = frame_count
    stats["max_frozen_run"] = max_frozen_run
    return stats


def timestamps_are_nominal(
    timestamps: np.ndarray,
    frame_indices: np.ndarray,
    period_s: float,
) -> bool:
    """True when timestamps match frame_index / fps within float32 rounding."""
    if len(timestamps) <= 2:
        return False
    expected = timestamps[0] + (frame_indices - frame_indices[0]) * period_s
    max_error = np.abs(timestamps - expected).max()
    return bool(max_error < NOMINAL_TIMESTAMP_TOLERANCE)


def timing_checks(frames: Sequence[FrameSample], fps: float) -> dict[str, int | float | bool]:
    """Measure length, duration, timestamp gaps, and whether timestamps look computed."""
    timestamps = np.array([sample[1] for sample in frames], dtype=np.float64)
    frame_indices = np.array([sample[0] for sample in frames])
    period_s = 1.0 / fps
    if len(timestamps) > 1:
        deltas = np.diff(timestamps)
    else:
        deltas = np.array([period_s])
    if len(timestamps):
        duration_s = float(timestamps[-1] - timestamps[0])
    else:
        duration_s = 0.0
    if len(deltas):
        max_gap_frames = float(deltas.max() / period_s)
    else:
        max_gap_frames = 0.0
    if len(frame_indices) > 1:
        index_breaks = int((np.diff(frame_indices) != 1).sum())
    else:
        index_breaks = 0
    gap_limit = LIMITS["max_gap_frames"] * period_s
    result = {
        "data_frames": len(timestamps),
        "duration_s": duration_s,
        "gaps": int((deltas > gap_limit).sum()),
        "max_gap_frames": max_gap_frames,
        "backwards": int((deltas <= 0).sum()),
        "index_breaks": index_breaks,
        "nominal_timestamps": timestamps_are_nominal(timestamps, frame_indices, period_s),
    }
    return result


def lengths_agree(row: Row) -> str:
    """PASS when video and joint-data lengths differ by at most the allowed frame count."""
    data_frames = row["data_frames"]
    video_frames = row.get("video_frames", data_frames)
    mismatch = abs(video_frames - data_frames)
    if mismatch <= LIMITS["max_len_mismatch_frames"]:
        return "PASS"
    return "FAIL"


def no_dropped_frames(row: Row) -> str:
    """PASS when there are no timestamp gaps, backward steps, or frame-index breaks."""
    if row["gaps"] == 0 and row["backwards"] == 0 and row["index_breaks"] == 0:
        return "PASS"
    return "FAIL"


def measured_timestamps(row: Row) -> str:
    """WARN when timestamps look computed from frame_index / fps."""
    if row["nominal_timestamps"]:
        return "WARN"
    return "PASS"


def camera_not_frozen(row: Row) -> str:
    """PASS when the longest identical-frame run is within the frozen-camera limit."""
    frozen_run = row.get("max_frozen_run", 0)
    if frozen_run <= LIMITS["max_frozen_run"]:
        return "PASS"
    return "FAIL"


def usable_exposure(row: Row) -> str | None:
    """PASS or FAIL exposure when luma was measured; otherwise skip the check."""
    if "luma" not in row:
        return None
    luma_ok = LIMITS["luma_min"] <= row["luma"] <= LIMITS["luma_max"]
    clipped_ok = row["clipped"] <= LIMITS["max_clipped"]
    if luma_ok and clipped_ok:
        return "PASS"
    return "FAIL"


def verdicts(row: Row) -> dict[str, str]:
    """Return R1-R5 verdicts for one episode-camera row."""
    result = {}
    result["R1_lengths_agree"] = lengths_agree(row)
    result["R2_no_dropped_frames"] = no_dropped_frames(row)
    result["R3_measured_timestamps"] = measured_timestamps(row)
    result["R4_camera_not_frozen"] = camera_not_frozen(row)
    exposure = usable_exposure(row)
    if exposure is not None:
        result["R5_usable_exposure"] = exposure
    return result


def metric_values(rows: Sequence[Row], key: str) -> np.ndarray:
    """Collect one numeric metric from rows that have it."""
    values = []
    for row in rows:
        if key in row:
            values.append(row[key])
    return np.array(values)


def robust_outliers(rows: list[Row], key: str) -> None:
    """Mark rows whose metric is more than outlier_z robust z-scores from the median."""
    values = metric_values(rows, key)
    if len(values) < 5:
        return
    median = np.median(values)
    mad = np.median(np.abs(values - median)) * MAD_TO_SIGMA
    if not mad:
        mad = MIN_POSITIVE
    for row in rows:
        if key not in row:
            continue
        z_score = abs(row[key] - median) / mad
        if z_score > LIMITS["outlier_z"]:
            if "_outlier" not in row:
                row["_outlier"] = []
            row["_outlier"].append(key)


def cameras_in_rows(rows: Sequence[Row]) -> list[str]:
    """Return unique camera names from result rows, in first-seen order."""
    cameras = []
    seen = set()
    for row in rows:
        camera = row["camera"]
        if camera not in seen:
            seen.add(camera)
            cameras.append(camera)
    return cameras


def rows_for_camera(rows: Sequence[Row], camera: str) -> list[Row]:
    """Return the subset of rows that belong to one camera."""
    subset = []
    for row in rows:
        if row["camera"] == camera:
            subset.append(row)
    return subset


def flag_dataset_outliers(rows: list[Row]) -> None:
    """Run robust outlier checks separately for each camera."""
    cameras = cameras_in_rows(rows)
    metric_keys = ("luma", "r_g", "b_g", "sharpness")
    for camera in cameras:
        subset = rows_for_camera(rows, camera)
        for key in metric_keys:
            robust_outliers(subset, key)


def outlier_verdict(row: Row) -> str:
    """Turn stored outlier metric names into the R6 CSV value."""
    if "_outlier" not in row:
        return "PASS"
    outlier_keys = row.pop("_outlier")
    return "WARN:" + "+".join(outlier_keys)


def apply_verdicts(rows: list[Row]) -> None:
    """Attach R1-R6 verdicts to every row after outlier flags are known."""
    for row in rows:
        row.update(verdicts(row))
        row["R6_like_the_rest"] = outlier_verdict(row)


def collect_csv_fields(rows: Sequence[Row]) -> list[str]:
    """Collect CSV column names and sort them the same way as the original writer."""
    field_set = set()
    for row in rows:
        for key in row:
            field_set.add(key)
    return sorted(field_set, key=csv_column_sort_key)


def rounded_csv_row(row: Row) -> dict[str, CsvValue]:
    """Round float cells to 4 decimals so the CSV stays stable and readable."""
    rounded = {}
    keys = list(row)
    for key in keys:
        value = row[key]
        if isinstance(value, float):
            rounded[key] = round(value, 4)
        else:
            rounded[key] = value
    return rounded


def write_episodes_csv(out_dir: str, rows: Sequence[Row]) -> None:
    """Write one CSV row per episode and camera."""
    fields = collect_csv_fields(rows)
    csv_path = os.path.join(out_dir, "episodes.csv")
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(rounded_csv_row(row))


def requirement_names(row: Row) -> list[str]:
    """Return sorted R* column names from one result row."""
    names = []
    for key in row:
        if key.startswith("R"):
            names.append(key)
    return sorted(names)


def unique_episodes(rows: Sequence[Row]) -> list[CsvValue]:
    """Return unique episode ids from result rows."""
    episodes = []
    seen = set()
    for row in rows:
        episode = row["episode"]
        if episode not in seen:
            seen.add(episode)
            episodes.append(episode)
    return episodes


def unique_cameras_sorted(rows: Sequence[Row]) -> list[str]:
    """Return unique camera names, sorted for the report."""
    cameras = cameras_in_rows(rows)
    return sorted(cameras)


def count_verdicts(rows: Sequence[Row], requirement: str) -> dict[str, int]:
    """Count pass, warn, and fail values for one requirement column."""
    counts = {"pass": 0, "warn": 0, "fail": 0}
    for row in rows:
        value = str(row.get(requirement, ""))
        if value == "PASS":
            counts["pass"] += 1
        elif value.startswith("WARN"):
            counts["warn"] += 1
        elif value == "FAIL":
            counts["fail"] += 1
    return counts


def camera_median_line(camera: str, rows: Sequence[Row]) -> str | None:
    """Format one medians-per-camera table row, or None when luma was not measured."""
    subset = []
    for row in rows:
        if row["camera"] == camera and "luma" in row:
            subset.append(row)
    if not subset:
        return None
    metric_keys = ("luma", "contrast", "sharpness", "clipped", "r_g", "b_g")
    medians = {}
    for key in metric_keys:
        values = []
        for row in subset:
            values.append(row[key])
        medians[key] = statistics.median(values)
    line = (
        "| "
        + camera
        + " | "
        + format(medians["luma"], ".1f")
        + " | "
        + format(medians["contrast"], ".1f")
        + " | "
        + format(medians["sharpness"], ".1f")
        + " | "
        + format(medians["clipped"], ".3f")
        + " | "
        + format(medians["r_g"], ".3f")
        + " | "
        + format(medians["b_g"], ".3f")
        + " |"
    )
    return line


def row_has_flag(row: Row, requirements: Sequence[str]) -> bool:
    """True when any requirement on this row is WARN or FAIL."""
    for requirement in requirements:
        value = str(row.get(requirement, ""))
        if value.startswith(("FAIL", "WARN")):
            return True
    return False


def flagged_rows(rows: Sequence[Row], requirements: Sequence[str]) -> list[Row]:
    """Return rows that have at least one WARN or FAIL."""
    flagged = []
    for row in rows:
        if row_has_flag(row, requirements):
            flagged.append(row)
    return flagged


def flag_summary(row: Row, requirements: Sequence[str]) -> str:
    """Format the non-PASS requirement values for one flagged row."""
    flags = []
    for requirement in requirements:
        value = str(row.get(requirement, "PASS"))
        if not value.startswith("PASS"):
            flags.append(requirement + "=" + str(row[requirement]))
    return ", ".join(flags)


def write_report(root: str, out_dir: str, rows: Sequence[Row], fps: float) -> None:
    """Write report.md and print the same markdown to stdout."""
    requirements = requirement_names(rows[0])
    dataset_name = os.path.basename(os.path.abspath(root))
    episode_count = len(unique_episodes(rows))
    camera_list = ", ".join(unique_cameras_sorted(rows))
    lines = []
    lines.append("# Recording checks: " + dataset_name)
    lines.append("")
    lines.append(
        str(episode_count) + " episodes, cameras: " + camera_list + ", " + str(fps) + " fps."
    )
    lines.append("")
    lines.append("| requirement | pass | warn | fail |")
    lines.append("|---|---|---|---|")
    for requirement in requirements:
        counts = count_verdicts(rows, requirement)
        lines.append(
            "| "
            + requirement
            + " | "
            + str(counts["pass"])
            + " | "
            + str(counts["warn"])
            + " | "
            + str(counts["fail"])
            + " |"
        )
    lines.append("")
    lines.append("## Medians per camera")
    lines.append("")
    lines.append("| camera | luma | contrast | sharpness | clipped | r/g | b/g |")
    lines.append("|---|---|---|---|---|---|---|")
    for camera in unique_cameras_sorted(rows):
        median_line = camera_median_line(camera, rows)
        if median_line is not None:
            lines.append(median_line)
    flagged = flagged_rows(rows, requirements)
    lines.append("")
    lines.append("## Episodes to look at (" + str(len(flagged)) + ")")
    lines.append("")
    for row in flagged[:50]:
        lines.append(
            "- episode "
            + str(row["episode"])
            + " / "
            + str(row["camera"])
            + ": "
            + flag_summary(row, requirements)
        )
    report_text = "\n".join(lines) + "\n"
    report_path = os.path.join(out_dir, "report.md")
    with open(report_path, "w") as report_file:
        report_file.write(report_text)
    print("\n".join(lines))


def camera_keys_or_placeholder(keys: Sequence[str]) -> list[str | None]:
    """Use the video keys when present; otherwise emit one placeholder camera row."""
    if keys:
        camera_list: list[str | None] = list(keys)
        return camera_list
    return [None]


def maybe_video_stats(
    episode_index: int,
    camera_key: str | None,
    segments: dict[int, dict[str, tuple[str, float | None, float | None]]],
    stride: int,
) -> dict[str, int | float]:
    """Decode video stats when this episode and camera have a file on disk."""
    if not camera_key:
        return {}
    if episode_index not in segments:
        return {}
    if camera_key not in segments[episode_index]:
        return {}
    segment = segments[episode_index][camera_key]
    path = segment[0]
    start_s = segment[1]
    end_s = segment[2]
    if not os.path.exists(path):
        return {}
    return video_segment_stats(path, start_s, end_s, stride)


def build_episode_rows(
    frames: dict[int, list[FrameSample]],
    keys: Sequence[str],
    segments: dict[int, dict[str, tuple[str, float | None, float | None]]],
    fps: float,
    stride: int,
) -> list[Row]:
    """Build one result row per episode and camera, without verdicts yet."""
    rows: list[Row] = []
    camera_keys = camera_keys_or_placeholder(keys)
    for episode_index in sorted(frames):
        timing = timing_checks(frames[episode_index], fps)
        for camera_key in camera_keys:
            if camera_key:
                camera_name = camera_key
            else:
                camera_name = "-"
            row: Row = {"episode": episode_index, "camera": camera_name}
            row.update(timing)
            video_stats = maybe_video_stats(episode_index, camera_key, segments, stride)
            row.update(video_stats)
            rows.append(row)
        print("episode " + str(episode_index) + " done", file=sys.stderr)
    return rows


def run(root: str, out: str, stride: int) -> None:
    """Run all checks on one dataset folder and write episodes.csv plus report.md."""
    require_dataset_layout(root)
    info = load_info(root)
    fps = info.get("fps", DEFAULT_FPS)
    keys = video_keys(info)
    frames = load_frames_table(root)
    segments = load_episode_video_segments(root, info, keys)
    rows = build_episode_rows(frames, keys, segments, fps, stride)
    flag_dataset_outliers(rows)
    apply_verdicts(rows)
    os.makedirs(out, exist_ok=True)
    write_episodes_csv(out, rows)
    write_report(root, out, rows, fps)


def read_csv_rows(path: str) -> list[dict]:
    """Read every row from a CSV file as a list of string dictionaries."""
    with open(path) as csv_file:
        return list(csv.DictReader(csv_file))


def rows_with_luma(rows: Sequence[dict]) -> list[dict]:
    """Keep compare-input rows that recorded a luma value."""
    kept = []
    for row in rows:
        if row.get("luma"):
            kept.append(row)
    return kept


def camera_metric_medians(rows: Sequence[dict]) -> dict[str, dict[str, float]]:
    """Median luma, contrast, r_g, and b_g per camera from a finished episodes.csv."""
    medians: dict[str, dict[str, float]] = {}
    cameras = []
    seen = set()
    for row in rows:
        camera = row["camera"]
        if camera not in seen:
            seen.add(camera)
            cameras.append(camera)
    metric_keys = ("luma", "contrast", "r_g", "b_g")
    for camera in sorted(cameras):
        subset = []
        for row in rows:
            if row["camera"] == camera:
                subset.append(row)
        camera_medians = {}
        for key in metric_keys:
            values = []
            for row in subset:
                values.append(float(row[key]))
            camera_medians[key] = statistics.median(values)
        medians[camera] = camera_medians
    return medians


def load_compare_medians(result_dir: str) -> dict[str, dict[str, float]]:
    """Load per-camera medians from one run's episodes.csv."""
    csv_path = os.path.join(result_dir, "episodes.csv")
    rows = rows_with_luma(read_csv_rows(csv_path))
    return camera_metric_medians(rows)


def shared_cameras(
    left: dict[str, dict[str, float]],
    right: dict[str, dict[str, float]],
) -> list[str]:
    """Return camera names present in both compare inputs, sorted."""
    shared = []
    for camera in left:
        if camera in right:
            shared.append(camera)
    return sorted(shared)


def compare(left_dir: str, right_dir: str) -> None:
    """Print how much brightness, contrast, and colour changed between two runs."""
    left_medians = load_compare_medians(left_dir)
    right_medians = load_compare_medians(right_dir)
    left_name = os.path.basename(left_dir.rstrip("/"))
    right_name = os.path.basename(right_dir.rstrip("/"))
    print("| camera | metric | " + left_name + " | " + right_name + " | change |")
    print("|---|---|---|---|---|")
    metric_keys = ("luma", "contrast", "r_g", "b_g")
    for camera in shared_cameras(left_medians, right_medians):
        for key in metric_keys:
            left_value = left_medians[camera][key]
            right_value = right_medians[camera][key]
            change_pct = 100 * (right_value - left_value) / left_value
            print(
                "| "
                + camera
                + " | "
                + key
                + " | "
                + format(left_value, ".2f")
                + " | "
                + format(right_value, ".2f")
                + " | "
                + format(change_pct, "+.1f")
                + "% |"
            )


def default_output_dir(dataset_dir: str) -> str:
    """Default run output folder: results/<dataset folder name>."""
    dataset_name = os.path.basename(os.path.abspath(dataset_dir))
    return os.path.join("results", dataset_name)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser with the same run and compare subcommands as before."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("dataset")
    run_parser.add_argument("--out", default=None)
    run_parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_STRIDE,
        help="compute image stats on every Nth frame",
    )
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("a")
    compare_parser.add_argument("b")
    return parser


def main() -> None:
    """Parse CLI arguments and dispatch to run or compare."""
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "run":
        output_dir = args.out
        if output_dir is None:
            output_dir = default_output_dir(args.dataset)
        try:
            run(args.dataset, output_dir, args.stride)
        except (FileNotFoundError, ValueError) as error:
            print(str(error), file=sys.stderr)
            sys.exit(1)
    else:
        compare(args.a, args.b)


if __name__ == "__main__":
    main()
