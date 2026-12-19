"""Build a tiny fake LeRobot v3 dataset with known faults, to test checks.py.

Episodes (30 fps, one camera "front", all in one video file):
  0: normal
  1: dark (exposure problem)
  2: one dropped frame in the joint data (timing problem)
  3: camera frozen for 10 frames
  4-6: normal
"""
import json
import os
import sys

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

fps, n, H, W = 30, 60, 96, 128


def build(root):
    """Write the fake dataset to `root` and return the path."""
    _build(str(root))
    return root


def _build(root):
    os.makedirs(f"{root}/meta/episodes/chunk-000", exist_ok=True)
    os.makedirs(f"{root}/data/chunk-000", exist_ok=True)
    os.makedirs(f"{root}/videos/observation.images.front/chunk-000", exist_ok=True)
    info = {"codebase_version": "v3.0", "fps": fps,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {"observation.images.front": {"dtype": "video"}}}
    json.dump(info, open(f"{root}/meta/info.json", "w"))

    out = av.open(f"{root}/videos/observation.images.front/chunk-000/file-000.mp4", "w")
    s = out.add_stream("mpeg4", rate=fps)
    s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = W, H, "yuv420p"
    s.codec_context.bit_rate = 8_000_000
    rng = np.random.default_rng(0)
    data = {"episode_index": [], "frame_index": [], "timestamp": []}
    eps = {"episode_index": [], "videos/observation.images.front/chunk_index": [],
           "videos/observation.images.front/file_index": [],
           "videos/observation.images.front/from_timestamp": [], "videos/observation.images.front/to_timestamp": []}
    t = 0
    for e in range(7):
        eps["episode_index"].append(e)
        eps["videos/observation.images.front/chunk_index"].append(0)
        eps["videos/observation.images.front/file_index"].append(0)
        eps["videos/observation.images.front/from_timestamp"].append(t / fps)
        frozen = None
        for i in range(n):
            base = 8 if e == 1 else 120
            if e == 3 and 20 <= i < 30:
                img = frozen if frozen is not None else None
            else:
                img = None
            if img is None:
                img = np.clip(base + rng.normal(0, 6, (H, W, 3)), 0, 255).astype(np.uint8)
                x = (i * 2) % (W - 20)  # a red cube moving across the frame
                img[H // 3:H // 3 + 20, x:x + 20] = [200, 30, 30] if e != 1 else [30, 4, 4]
            if e == 3 and i == 19:
                frozen = img
            fr = av.VideoFrame.from_ndarray(img, format="rgb24")
            fr.pts = t
            for p in s.encode(fr):
                out.mux(p)
            t += 1
            if e == 2 and i == 30:
                continue  # joint data skips this frame
            data["episode_index"].append(e)
            data["frame_index"].append(i)
            data["timestamp"].append(i / fps)
        eps["videos/observation.images.front/to_timestamp"].append(t / fps)
    for p in s.encode():
        out.mux(p)
    out.close()
    pq.write_table(pa.table(data), f"{root}/data/chunk-000/file-000.parquet")
    pq.write_table(pa.table(eps), f"{root}/meta/episodes/chunk-000/file-000.parquet")
    print("fake dataset at", root)


if __name__ == "__main__":
    build(sys.argv[1])
