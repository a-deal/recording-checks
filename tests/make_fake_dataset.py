"""Build a tiny fake LeRobot v3 dataset with known faults, to test checks.py.

Episodes (30 fps, one camera "front", all in one video file):
  0: normal
  1: dark (exposure problem)
  2: one dropped frame in the joint data (timing problem)
  3: camera frozen for 10 frames
  4-6: normal
"""

from __future__ import annotations

import json
import os
import sys

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Capture rate of the fake recordings, in frames per second.
FPS = 30

# Frames per fake episode.
FRAMES_PER_EPISODE = 60

# Fake image height in pixels.
FRAME_HEIGHT = 96

# Fake image width in pixels.
FRAME_WIDTH = 128

# Number of fake episodes, including the planted-fault ones.
EPISODE_COUNT = 7

# mpeg4 bitrate in bits per second. High enough that freeze detection still sees identical frames.
VIDEO_BIT_RATE = 8_000_000

# Pixel noise standard deviation. Small enough that clean frames stay near the base brightness.
NOISE_STD = 6

# Front camera feature name used by LeRobot datasets.
CAMERA_KEY = "observation.images.front"


def ensure_dataset_dirs(root: str) -> None:
    """Create the meta, data, and video folders for the fake v3 layout."""
    os.makedirs(root + "/meta/episodes/chunk-000", exist_ok=True)
    os.makedirs(root + "/data/chunk-000", exist_ok=True)
    os.makedirs(root + "/videos/" + CAMERA_KEY + "/chunk-000", exist_ok=True)


def dataset_info() -> dict:
    """Return a minimal LeRobot v3 info.json payload for the fake dataset."""
    info = {
        "codebase_version": "v3.0",
        "fps": FPS,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {CAMERA_KEY: {"dtype": "video"}},
    }
    return info


def write_info(root: str) -> None:
    """Write meta/info.json for the fake dataset."""
    info_path = root + "/meta/info.json"
    with open(info_path, "w") as info_file:
        json.dump(dataset_info(), info_file)


def open_video_writer(root: str) -> av.container.OutputContainer:
    """Open the single fake video file and add an mpeg4 stream."""
    video_path = root + "/videos/" + CAMERA_KEY + "/chunk-000/file-000.mp4"
    container = av.open(video_path, "w")
    stream = container.add_stream("mpeg4", rate=FPS)
    stream.codec_context.width = FRAME_WIDTH
    stream.codec_context.height = FRAME_HEIGHT
    stream.codec_context.pix_fmt = "yuv420p"
    stream.codec_context.bit_rate = VIDEO_BIT_RATE
    return container


def empty_joint_table() -> dict[str, list[float]]:
    """Create empty joint-data columns for the fake parquet file."""
    table = {"episode_index": [], "frame_index": [], "timestamp": []}
    return table


def empty_episode_table() -> dict[str, list[float]]:
    """Create empty episode-index columns for the fake v3 episode parquet."""
    table = {
        "episode_index": [],
        "videos/" + CAMERA_KEY + "/chunk_index": [],
        "videos/" + CAMERA_KEY + "/file_index": [],
        "videos/" + CAMERA_KEY + "/from_timestamp": [],
        "videos/" + CAMERA_KEY + "/to_timestamp": [],
    }
    return table


def base_brightness(episode_index: int) -> int:
    """Episode 1 is dark; every other episode uses a mid-grey background."""
    if episode_index == 1:
        return 8
    return 120


def cube_colour(episode_index: int) -> list[int]:
    """Return the moving-cube RGB colour. The dark episode uses a dim cube."""
    if episode_index == 1:
        return [30, 4, 4]
    return [200, 30, 30]


def render_frame(
    rng: np.random.Generator,
    episode_index: int,
    frame_index: int,
) -> np.ndarray:
    """Draw one noisy frame with a red cube sliding across the image."""
    noise = rng.normal(0, NOISE_STD, (FRAME_HEIGHT, FRAME_WIDTH, 3))
    image = np.clip(base_brightness(episode_index) + noise, 0, 255).astype(np.uint8)
    cube_x = (frame_index * 2) % (FRAME_WIDTH - 20)
    cube_top = FRAME_HEIGHT // 3
    image[cube_top : cube_top + 20, cube_x : cube_x + 20] = cube_colour(episode_index)
    return image


def should_reuse_frozen_frame(episode_index: int, frame_index: int) -> bool:
    """Episode 3 holds one frozen image for frames 20 through 29."""
    if episode_index != 3:
        return False
    return 20 <= frame_index < 30


def encode_frame(
    container: av.container.OutputContainer,
    stream: av.video.stream.VideoStream,
    image: np.ndarray,
    pts: int,
) -> None:
    """Encode one RGB frame into the fake video."""
    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
    frame.pts = pts
    packets = stream.encode(frame)
    for packet in packets:
        container.mux(packet)


def append_joint_row(
    joint_table: dict[str, list[float]],
    episode_index: int,
    frame_index: int,
) -> None:
    """Append one joint-data row. Timestamps are the nominal frame_index / fps values."""
    joint_table["episode_index"].append(episode_index)
    joint_table["frame_index"].append(frame_index)
    joint_table["timestamp"].append(frame_index / FPS)


def should_drop_joint_frame(episode_index: int, frame_index: int) -> bool:
    """Episode 2 skips joint-data frame 30 so the timing check has a planted drop."""
    return episode_index == 2 and frame_index == 30


def write_tables(root: str, joint_table: dict, episode_table: dict) -> None:
    """Write the fake joint parquet and episode parquet files."""
    joint_path = root + "/data/chunk-000/file-000.parquet"
    episode_path = root + "/meta/episodes/chunk-000/file-000.parquet"
    pq.write_table(pa.table(joint_table), joint_path)
    pq.write_table(pa.table(episode_table), episode_path)


def build_dataset(root: str) -> None:
    """Write the fake videos, joint parquet, and episode parquet under root."""
    ensure_dataset_dirs(root)
    write_info(root)
    container = open_video_writer(root)
    stream = container.streams.video[0]
    rng = np.random.default_rng(0)
    joint_table = empty_joint_table()
    episode_table = empty_episode_table()
    timestamp_pts = 0
    for episode_index in range(EPISODE_COUNT):
        episode_table["episode_index"].append(episode_index)
        episode_table["videos/" + CAMERA_KEY + "/chunk_index"].append(0)
        episode_table["videos/" + CAMERA_KEY + "/file_index"].append(0)
        episode_table["videos/" + CAMERA_KEY + "/from_timestamp"].append(timestamp_pts / FPS)
        frozen_image: np.ndarray | None = None
        for frame_index in range(FRAMES_PER_EPISODE):
            image = None
            if should_reuse_frozen_frame(episode_index, frame_index) and frozen_image is not None:
                image = frozen_image
            if image is None:
                image = render_frame(rng, episode_index, frame_index)
            if episode_index == 3 and frame_index == 19:
                frozen_image = image
            encode_frame(container, stream, image, timestamp_pts)
            timestamp_pts += 1
            if should_drop_joint_frame(episode_index, frame_index):
                continue
            append_joint_row(joint_table, episode_index, frame_index)
        episode_table["videos/" + CAMERA_KEY + "/to_timestamp"].append(timestamp_pts / FPS)
    flush_packets = stream.encode()
    for packet in flush_packets:
        container.mux(packet)
    container.close()
    write_tables(root, joint_table, episode_table)
    print("fake dataset at", root)


def build(root: object) -> object:
    """Write the fake dataset to `root` and return the path."""
    build_dataset(str(root))
    return root


def main() -> None:
    """Build a fake dataset at the path given on the command line."""
    build(sys.argv[1])


if __name__ == "__main__":
    main()
