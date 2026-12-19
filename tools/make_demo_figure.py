#!/usr/bin/env python3
"""Build a 1920x1080 demo figure comparing two LeRobot datasets.

  python tools/make_demo_figure.py DATASET_A DATASET_B RESULTS_A RESULTS_B --out PNG

The top row shows the middle frame of episode 0 for each shared camera.
Numbers under each frame and on the bottom bars come from the results CSVs,
using the same medians and percent changes as `checks.py compare`.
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

import av
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

# Output size in pixels. The figure is saved at this exact resolution.
FIGURE_WIDTH_PX = 1920
FIGURE_HEIGHT_PX = 1080

# Matplotlib canvas. 19.2 x 10.8 inches at 100 dpi is 1920 x 1080 pixels.
FIGURE_DPI = 100
FIGURE_WIDTH_IN = 19.2
FIGURE_HEIGHT_IN = 10.8

# Episode whose middle frame is shown for every camera.
DEMO_EPISODE = 0

# Timestamp slack in seconds. Matches checks.py so the decoded window is the same.
TIMESTAMP_SLACK_S = 1e-3

# Default v2 chunk size when info.json omits chunks_size.
DEFAULT_CHUNKS_SIZE = 1000

# Metrics drawn as percent-change bars, in the same order compare prints them
# after dropping contrast.
BAR_METRICS = ("luma", "r_g", "b_g")

# Dark canvas colours. Light text stays readable on these.
BACKGROUND = "#111111"
FOREGROUND = "#f2f2f2"
MUTED = "#b0b0b0"
BAR_POSITIVE = "#7fb3d5"
BAR_NEGATIVE = "#e59866"
BAR_ZERO = "#888888"

FIGURE_TITLE = "Same task, two lighting setups: what the camera recorded"


def dataset_name(dataset_dir: str) -> str:
    """Return the folder name used as the dataset label."""
    return os.path.basename(os.path.abspath(dataset_dir))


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


def require_results_csv(results_dir: str) -> str:
    """Return the episodes.csv path, or stop if the results folder is incomplete."""
    csv_path = os.path.join(results_dir, "episodes.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError("Results folder is missing episodes.csv: " + results_dir)
    return csv_path


def load_info(root: str) -> dict:
    """Read meta/info.json from a dataset folder."""
    info_path = os.path.join(root, "meta", "info.json")
    with open(info_path) as info_file:
        return json.load(info_file)


def video_keys(info: dict) -> list[str]:
    """Return feature names whose dtype is video, in info.json order."""
    keys = []
    features = info.get("features", {})
    feature_names = list(features)
    for feature_name in feature_names:
        feature = features[feature_name]
        if feature.get("dtype") == "video":
            keys.append(feature_name)
    return keys


def episode_parquet_paths(root: str) -> list[str]:
    """Return sorted meta/episodes parquet paths, or an empty list when none exist."""
    pattern = os.path.join(root, "meta", "episodes", "**", "*.parquet")
    return sorted(glob.glob(pattern, recursive=True))


def load_v3_episode_segment(
    root: str,
    info: dict,
    camera_key: str,
    episode_index: int,
) -> tuple[str, float | None, float | None]:
    """Return the v3 video path and from/to timestamps for one episode and camera."""
    video_path_template = info.get("video_path", "")
    episode_files = episode_parquet_paths(root)
    for path in episode_files:
        table = pq.read_table(path).to_pydict()
        episode_indices = table["episode_index"]
        for row_index in range(len(episode_indices)):
            if episode_indices[row_index] != episode_index:
                continue
            relative_path = video_path_template.format(
                video_key=camera_key,
                chunk_index=table["videos/" + camera_key + "/chunk_index"][row_index],
                file_index=table["videos/" + camera_key + "/file_index"][row_index],
            )
            from_timestamp = table["videos/" + camera_key + "/from_timestamp"][row_index]
            to_timestamp = table["videos/" + camera_key + "/to_timestamp"][row_index]
            absolute_path = os.path.join(root, relative_path)
            return absolute_path, from_timestamp, to_timestamp
    raise FileNotFoundError(
        "Episode " + str(episode_index) + " camera " + camera_key + " not found in " + root
    )


def load_v2_episode_segment(
    root: str,
    info: dict,
    camera_key: str,
    episode_index: int,
) -> tuple[str, float | None, float | None]:
    """Return the v2 whole-file video path for one episode and camera."""
    video_path_template = info.get("video_path", "")
    chunks_size = info.get("chunks_size", DEFAULT_CHUNKS_SIZE)
    relative_path = video_path_template.format(
        episode_chunk=episode_index // chunks_size,
        video_key=camera_key,
        episode_index=episode_index,
    )
    absolute_path = os.path.join(root, relative_path)
    return absolute_path, None, None


def load_episode_segment(
    root: str,
    camera_key: str,
    episode_index: int,
) -> tuple[str, float | None, float | None]:
    """Return the video path and optional from/to timestamps for one episode camera."""
    info = load_info(root)
    episode_files = episode_parquet_paths(root)
    video_path_template = info.get("video_path", "")
    is_v3 = bool(episode_files) and ("file_index" in video_path_template)
    if is_v3:
        return load_v3_episode_segment(root, info, camera_key, episode_index)
    return load_v2_episode_segment(root, info, camera_key, episode_index)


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


def decode_episode_frames(
    path: str,
    start_s: float | None,
    end_s: float | None,
) -> list[np.ndarray]:
    """Decode every unmodified RGB frame that belongs to one episode video segment."""
    if not os.path.isfile(path):
        raise FileNotFoundError("Video file not found: " + path)
    container = av.open(path)
    stream = container.streams.video[0]
    if start_s is not None and start_s > 0:
        seek_pts = int(start_s / stream.time_base)
        container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
    frames = []
    for frame in container.decode(stream):
        timestamp_s = frame_timestamp_s(frame, stream)
        if should_skip_before_start(timestamp_s, start_s):
            continue
        if should_stop_after_end(timestamp_s, end_s):
            break
        image = frame.to_ndarray(format="rgb24")
        frames.append(image)
    container.close()
    return frames


def middle_frame(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Return the middle frame. An even count uses the later of the two centre frames."""
    if not frames:
        raise ValueError("No frames decoded for the demo episode.")
    middle_index = len(frames) // 2
    return frames[middle_index]


def load_middle_frame(dataset_dir: str, camera_key: str) -> np.ndarray:
    """Load the unmodified middle frame of episode 0 for one camera."""
    segment = load_episode_segment(dataset_dir, camera_key, DEMO_EPISODE)
    path = segment[0]
    start_s = segment[1]
    end_s = segment[2]
    frames = decode_episode_frames(path, start_s, end_s)
    return middle_frame(frames)


def read_csv_rows(path: str) -> list[dict]:
    """Read every row from a CSV file as a list of string dictionaries."""
    with open(path) as csv_file:
        return list(csv.DictReader(csv_file))


def rows_with_luma(rows: Sequence[dict]) -> list[dict]:
    """Keep rows that recorded a luma value, matching checks.py compare."""
    kept = []
    for row in rows:
        if row.get("luma"):
            kept.append(row)
    return kept


def cameras_in_rows(rows: Sequence[dict]) -> list[str]:
    """Return unique camera names from CSV rows, sorted."""
    cameras = []
    seen = set()
    for row in rows:
        camera = row["camera"]
        if camera not in seen:
            seen.add(camera)
            cameras.append(camera)
    return sorted(cameras)


def camera_metric_medians(rows: Sequence[dict]) -> dict[str, dict[str, float]]:
    """Median luma, r_g, and b_g per camera, using the same method as checks.py compare."""
    medians: dict[str, dict[str, float]] = {}
    cameras = cameras_in_rows(rows)
    metric_keys = ("luma", "r_g", "b_g")
    for camera in cameras:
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


def load_result_medians(results_dir: str) -> dict[str, dict[str, float]]:
    """Load per-camera medians from one run's episodes.csv."""
    csv_path = require_results_csv(results_dir)
    rows = rows_with_luma(read_csv_rows(csv_path))
    return camera_metric_medians(rows)


def shared_cameras(
    left: dict[str, dict[str, float]],
    right: dict[str, dict[str, float]],
) -> list[str]:
    """Return camera names present in both result sets, sorted."""
    shared = []
    left_cameras = list(left)
    for camera in left_cameras:
        if camera in right:
            shared.append(camera)
    return sorted(shared)


def format_median(value: float) -> str:
    """Format a median the same way checks.py compare prints it."""
    return format(value, ".2f")


def percent_change(left_value: float, right_value: float) -> float:
    """Return the A-to-B percent change used by checks.py compare."""
    return 100 * (right_value - left_value) / left_value


def format_percent(change_pct: float) -> str:
    """Format a percent change the same way checks.py compare prints it."""
    return format(change_pct, "+.1f") + "%"


def frame_caption(dataset_label: str, camera_key: str) -> str:
    """Label a frame with dataset name and camera."""
    return dataset_label + "  " + camera_key


def stats_caption(medians: dict[str, float]) -> str:
    """Format the three CSV medians shown under one frame."""
    brightness = format_median(medians["luma"])
    red_green = format_median(medians["r_g"])
    blue_green = format_median(medians["b_g"])
    return brightness + "   r/g " + red_green + "   b/g " + blue_green


def bar_label(camera_key: str, metric_key: str) -> str:
    """Label one percent-change bar with camera and metric."""
    return camera_key + "  " + metric_key


def bar_colour(change_pct: float) -> str:
    """Pick a bar colour from the sign of the percent change."""
    if change_pct > 0:
        return BAR_POSITIVE
    if change_pct < 0:
        return BAR_NEGATIVE
    return BAR_ZERO


def collect_bar_rows(
    cameras: Sequence[str],
    left_medians: dict[str, dict[str, float]],
    right_medians: dict[str, dict[str, float]],
) -> list[dict[str, str | float]]:
    """Build one bar record per camera and metric, using compare percent changes."""
    rows = []
    for camera in cameras:
        for metric_key in BAR_METRICS:
            left_value = left_medians[camera][metric_key]
            right_value = right_medians[camera][metric_key]
            change_pct = percent_change(left_value, right_value)
            row = {
                "label": bar_label(camera, metric_key),
                "change_pct": change_pct,
                "text": format_percent(change_pct),
            }
            rows.append(row)
    return rows


def style_image_axis(axis: plt.Axes) -> None:
    """Hide ticks and spines so the unmodified frame fills the panel."""
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_facecolor(BACKGROUND)
    spines = list(axis.spines)
    for spine_name in spines:
        axis.spines[spine_name].set_visible(False)


def draw_frame_panel(
    axis: plt.Axes,
    image: np.ndarray,
    caption: str,
    stats_text: str,
) -> None:
    """Draw one unmodified frame with its dataset/camera label and CSV medians."""
    axis.imshow(image)
    style_image_axis(axis)
    axis.set_title(caption, color=FOREGROUND, fontsize=10, pad=6)
    axis.set_xlabel(stats_text, color=MUTED, fontsize=10, labelpad=6)


def draw_bar_strip(axis: plt.Axes, bar_rows: Sequence[dict[str, str | float]]) -> None:
    """Draw one horizontal bar per metric per camera, labelled with the percent change."""
    labels = []
    values = []
    colours = []
    texts = []
    for row in bar_rows:
        labels.append(str(row["label"]))
        change_pct = float(row["change_pct"])
        values.append(change_pct)
        colours.append(bar_colour(change_pct))
        texts.append(str(row["text"]))
    positions = list(range(len(labels)))
    axis.barh(positions, values, color=colours, height=0.7)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, color=FOREGROUND, fontsize=9)
    axis.invert_yaxis()
    axis.axvline(0.0, color=MUTED, linewidth=0.8)
    axis.set_facecolor(BACKGROUND)
    axis.tick_params(axis="x", colors=MUTED, labelsize=8, labelbottom=False)
    axis.tick_params(axis="y", pad=4)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["bottom"].set_color(MUTED)
    axis.spines["left"].set_color(MUTED)
    max_abs = 1.0
    for value in values:
        abs_value = abs(value)
        max_abs = max(max_abs, abs_value)
    axis.set_xlim(-max_abs * 1.35, max_abs * 1.35)
    for index in range(len(values)):
        value = values[index]
        text = texts[index]
        if value >= 0:
            text_x = value + max_abs * 0.04
            align = "left"
        else:
            text_x = value - max_abs * 0.04
            align = "right"
        axis.text(text_x, index, text, color=FOREGROUND, va="center", ha=align, fontsize=9)


def build_figure(
    dataset_a: str,
    dataset_b: str,
    results_a: str,
    results_b: str,
) -> plt.Figure:
    """Assemble the 1920x1080 comparison figure from frames and CSV medians."""
    left_medians = load_result_medians(results_a)
    right_medians = load_result_medians(results_b)
    cameras = shared_cameras(left_medians, right_medians)
    if not cameras:
        raise ValueError("The two results folders share no cameras with luma values.")
    name_a = dataset_name(dataset_a)
    name_b = dataset_name(dataset_b)
    figure = plt.figure(
        figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN),
        dpi=FIGURE_DPI,
        facecolor=BACKGROUND,
    )
    figure.suptitle(FIGURE_TITLE, color=FOREGROUND, fontsize=18, y=0.97)
    column_count = 2 * len(cameras)
    frame_grid = figure.add_gridspec(
        1,
        column_count,
        left=0.03,
        right=0.98,
        top=0.90,
        bottom=0.48,
        wspace=0.18,
    )
    column = 0
    for camera in cameras:
        image_a = load_middle_frame(dataset_a, camera)
        image_b = load_middle_frame(dataset_b, camera)
        axis_a = figure.add_subplot(frame_grid[0, column])
        draw_frame_panel(
            axis_a,
            image_a,
            frame_caption(name_a, camera),
            stats_caption(left_medians[camera]),
        )
        column += 1
        axis_b = figure.add_subplot(frame_grid[0, column])
        draw_frame_panel(
            axis_b,
            image_b,
            frame_caption(name_b, camera),
            stats_caption(right_medians[camera]),
        )
        column += 1
    bar_axis = figure.add_axes([0.22, 0.07, 0.74, 0.34])
    bar_rows = collect_bar_rows(cameras, left_medians, right_medians)
    draw_bar_strip(bar_axis, bar_rows)
    return figure


def save_figure(figure: plt.Figure, output_path: str) -> None:
    """Write the PNG and close the figure."""
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=FIGURE_DPI,
        facecolor=figure.get_facecolor(),
    )
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the two datasets, their results, and the output PNG."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("dataset_a")
    parser.add_argument("dataset_b")
    parser.add_argument("results_a")
    parser.add_argument("results_b")
    parser.add_argument("--out", required=True, help="output PNG path")
    return parser


def main() -> None:
    """Parse CLI arguments and write the demo figure."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        require_dataset_layout(args.dataset_a)
        require_dataset_layout(args.dataset_b)
        figure = build_figure(
            args.dataset_a,
            args.dataset_b,
            args.results_a,
            args.results_b,
        )
        save_figure(figure, args.out)
    except (FileNotFoundError, ValueError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
    print(args.out)


if __name__ == "__main__":
    main()
