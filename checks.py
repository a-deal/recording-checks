#!/usr/bin/env python3
"""Recording checks for LeRobot datasets (v3, with v2.x fallback).

Treat every recorded episode like a hardware test: a few plain requirements,
checked automatically, pass / warn / fail per episode.

  python checks.py run  DATASET_DIR [--out OUT_DIR] [--stride N]
  python checks.py compare OUT_DIR_A OUT_DIR_B

`run` writes episodes.csv (one row per episode and camera) and report.md.
`compare` prints how much the pixels changed between two runs' medians.
"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys

import numpy as np
import pyarrow.parquet as pq

# Thresholds are settings, not truths. Change them for your setup.
LIMITS = {
    "max_gap_frames": 1.5,        # a gap longer than 1.5 frame intervals is a dropped frame
    "max_len_mismatch_frames": 2,  # video vs joint-data length may differ by at most 2 frames
    "max_frozen_run": 5,           # more than 5 identical frames in a row = frozen camera
    "frozen_diff": 0.5,            # mean abs pixel difference below this counts as identical
    "luma_min": 40, "luma_max": 215,  # usable exposure range (0-255)
    "max_clipped": 0.05,           # share of pixels crushed (<=5) or blown (>=250)
    "outlier_z": 3.5,              # robust z-score vs the rest of the dataset
}


# ---------- loading ----------

def load_info(root):
    with open(os.path.join(root, "meta", "info.json")) as f:
        return json.load(f)


def video_keys(info):
    return [k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"]


def load_frames_table(root):
    cols_wanted = ["episode_index", "frame_index", "timestamp"]
    rows = {}
    for path in sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True)):
        t = pq.read_table(path, columns=[c for c in cols_wanted if c in pq.read_schema(path).names])
        d = t.to_pydict()
        for e, fi, ts in zip(d["episode_index"], d["frame_index"], d["timestamp"]):
            rows.setdefault(e, []).append((fi, ts))
    for e in rows:
        rows[e].sort()
    return rows


def load_episode_video_segments(root, info, keys):
    """Return {episode: {key: (path, from_ts, to_ts)}}; from/to None means whole file."""
    segs = {}
    ep_files = sorted(glob.glob(os.path.join(root, "meta", "episodes", "**", "*.parquet"), recursive=True))
    vpath = info.get("video_path", "")
    if ep_files and "file_index" in vpath:  # v3: many episodes per video file
        for path in ep_files:
            d = pq.read_table(path).to_pydict()
            for i, e in enumerate(d["episode_index"]):
                for k in keys:
                    try:
                        p = vpath.format(video_key=k,
                                         chunk_index=d[f"videos/{k}/chunk_index"][i],
                                         file_index=d[f"videos/{k}/file_index"][i])
                        segs.setdefault(e, {})[k] = (os.path.join(root, p),
                                                     d[f"videos/{k}/from_timestamp"][i],
                                                     d[f"videos/{k}/to_timestamp"][i])
                    except KeyError:
                        pass
    else:  # v2.x: one video file per episode
        chunks = info.get("chunks_size", 1000)
        for e in load_frames_table(root):
            for k in keys:
                p = vpath.format(episode_chunk=e // chunks, video_key=k, episode_index=e)
                segs.setdefault(e, {})[k] = (os.path.join(root, p), None, None)
    return segs


# ---------- image statistics ----------

def frame_stats(rgb):
    """rgb: HxWx3 uint8, already downsampled."""
    f = rgb.astype(np.float32)
    luma = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    lap = (-4 * luma[1:-1, 1:-1] + luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:])
    g = max(f[..., 1].mean(), 1e-6)
    return {
        "luma": float(luma.mean()),
        "contrast": float(luma.std()),
        "sharpness": float(lap.var()),
        "clipped": float(((luma <= 5) | (luma >= 250)).mean()),
        "r_g": float(f[..., 0].mean() / g),
        "b_g": float(f[..., 2].mean() / g),
    }


def video_segment_stats(path, t0, t1, stride):
    import av
    container = av.open(path)
    stream = container.streams.video[0]
    if t0 is not None and t0 > 0:
        container.seek(int(t0 / stream.time_base), stream=stream, backward=True, any_frame=False)
    n, frozen_run, max_frozen, prev = 0, 0, 0, None
    samples = []
    for frame in container.decode(stream):
        ts = float(frame.pts * stream.time_base) if frame.pts is not None else None
        if t0 is not None and ts is not None and ts < t0 - 1e-3:
            continue
        if t1 is not None and ts is not None and ts >= t1 - 1e-3:
            break
        img = frame.to_ndarray(format="rgb24")[::4, ::4]
        if prev is not None:
            if np.abs(img.astype(np.int16) - prev).mean() < LIMITS["frozen_diff"]:
                frozen_run += 1
                max_frozen = max(max_frozen, frozen_run)
            else:
                frozen_run = 0
        prev = img.astype(np.int16)
        if n % stride == 0:
            samples.append(frame_stats(img))
        n += 1
    container.close()
    out = {k: statistics.median(s[k] for s in samples) for k in samples[0]} if samples else {}
    out.update(video_frames=n, max_frozen_run=max_frozen)
    return out


# ---------- checks ----------

def timing_checks(frames, fps):
    ts = np.array([t for _, t in frames], dtype=np.float64)
    fi = np.array([i for i, _ in frames])
    dt = np.diff(ts) if len(ts) > 1 else np.array([1.0 / fps])
    period = 1.0 / fps
    return {
        "data_frames": len(ts),
        "duration_s": float(ts[-1] - ts[0]) if len(ts) else 0.0,
        "gaps": int((dt > LIMITS["max_gap_frames"] * period).sum()),
        "max_gap_frames": float(dt.max() / period) if len(dt) else 0.0,
        "backwards": int((dt <= 0).sum()),
        "index_breaks": int((np.diff(fi) != 1).sum()) if len(fi) > 1 else 0,
        # timestamps that equal frame_index / fps (to float32 rounding) were computed, not measured
        "nominal_timestamps": bool(len(ts) > 2 and np.abs(ts - ts[0] - (fi - fi[0]) * period).max() < 1e-4),
    }


def verdicts(row):
    v = {}
    v["R1_lengths_agree"] = ("PASS" if abs(row.get("video_frames", row["data_frames"]) - row["data_frames"])
                             <= LIMITS["max_len_mismatch_frames"] else "FAIL")
    v["R2_no_dropped_frames"] = "PASS" if row["gaps"] == 0 and row["backwards"] == 0 and row["index_breaks"] == 0 else "FAIL"
    v["R3_measured_timestamps"] = "WARN" if row["nominal_timestamps"] else "PASS"
    v["R4_camera_not_frozen"] = "PASS" if row.get("max_frozen_run", 0) <= LIMITS["max_frozen_run"] else "FAIL"
    if "luma" in row:
        ok = LIMITS["luma_min"] <= row["luma"] <= LIMITS["luma_max"] and row["clipped"] <= LIMITS["max_clipped"]
        v["R5_usable_exposure"] = "PASS" if ok else "FAIL"
    return v


def robust_outliers(rows, key):
    vals = np.array([r[key] for r in rows if key in r])
    if len(vals) < 5:
        return
    med = np.median(vals)
    mad = np.median(np.abs(vals - med)) * 1.4826 or 1e-9
    for r in rows:
        if key in r and abs(r[key] - med) / mad > LIMITS["outlier_z"]:
            r.setdefault("_outlier", []).append(key)


def run(root, out, stride):
    info = load_info(root)
    fps = info.get("fps", 30)
    keys = video_keys(info)
    frames = load_frames_table(root)
    segs = load_episode_video_segments(root, info, keys)
    rows = []
    for e in sorted(frames):
        t = timing_checks(frames[e], fps)
        for k in (keys or [None]):
            row = {"episode": e, "camera": k or "-"}
            row.update(t)
            if k and e in segs and k in segs[e]:
                p, t0, t1 = segs[e][k]
                if os.path.exists(p):
                    row.update(video_segment_stats(p, t0, t1, stride))
            rows.append(row)
        print(f"episode {e} done", file=sys.stderr)
    for cam in set(r["camera"] for r in rows):
        sub = [r for r in rows if r["camera"] == cam]
        for key in ("luma", "r_g", "b_g", "sharpness"):
            robust_outliers(sub, key)
    for r in rows:
        r.update(verdicts(r))
        r["R6_like_the_rest"] = "WARN:" + "+".join(r.pop("_outlier")) if "_outlier" in r else "PASS"
    os.makedirs(out, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (not k[:1].isalpha() or k[0] == "R", k))
    with open(os.path.join(out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    write_report(root, out, rows, fps)


def write_report(root, out, rows, fps):
    reqs = sorted(k for k in rows[0] if k.startswith("R"))
    lines = [f"# Recording checks: {os.path.basename(os.path.abspath(root))}", "",
             f"{len({r['episode'] for r in rows})} episodes, cameras: {', '.join(sorted({r['camera'] for r in rows}))}, {fps} fps.", "",
             "| requirement | pass | warn | fail |", "|---|---|---|---|"]
    for q in reqs:
        vals = [str(r.get(q, "")) for r in rows]
        lines.append(f"| {q} | {sum(v == 'PASS' for v in vals)} | {sum(v.startswith('WARN') for v in vals)} | {sum(v == 'FAIL' for v in vals)} |")
    lines += ["", "## Medians per camera", "", "| camera | luma | contrast | sharpness | clipped | r/g | b/g |", "|---|---|---|---|---|---|---|"]
    for cam in sorted({r["camera"] for r in rows}):
        sub = [r for r in rows if r["camera"] == cam and "luma" in r]
        if sub:
            m = {k: statistics.median(r[k] for r in sub) for k in ("luma", "contrast", "sharpness", "clipped", "r_g", "b_g")}
            lines.append(f"| {cam} | {m['luma']:.1f} | {m['contrast']:.1f} | {m['sharpness']:.1f} | {m['clipped']:.3f} | {m['r_g']:.3f} | {m['b_g']:.3f} |")
    bad = [r for r in rows if any(str(r.get(q, "")).startswith(("FAIL", "WARN")) for q in reqs)]
    lines += ["", f"## Episodes to look at ({len(bad)})", ""]
    for r in bad[:50]:
        flags = [f"{q}={r[q]}" for q in reqs if not str(r.get(q, "PASS")).startswith("PASS")]
        lines.append(f"- episode {r['episode']} / {r['camera']}: {', '.join(flags)}")
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def compare(a, b):
    def med(path):
        with open(os.path.join(path, "episodes.csv")) as f:
            rows = [r for r in csv.DictReader(f) if r.get("luma")]
        out = {}
        for cam in sorted({r["camera"] for r in rows}):
            sub = [r for r in rows if r["camera"] == cam]
            out[cam] = {k: statistics.median(float(r[k]) for r in sub) for k in ("luma", "contrast", "r_g", "b_g")}
        return out
    ma, mb = med(a), med(b)
    print(f"| camera | metric | {os.path.basename(a.rstrip('/'))} | {os.path.basename(b.rstrip('/'))} | change |")
    print("|---|---|---|---|---|")
    for cam in sorted(set(ma) & set(mb)):
        for k in ("luma", "contrast", "r_g", "b_g"):
            x, y = ma[cam][k], mb[cam][k]
            print(f"| {cam} | {k} | {x:.2f} | {y:.2f} | {100 * (y - x) / x:+.1f}% |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("dataset")
    r.add_argument("--out", default=None)
    r.add_argument("--stride", type=int, default=3, help="compute image stats on every Nth frame")
    c = sp.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.dataset, args.out or os.path.join("results", os.path.basename(os.path.abspath(args.dataset))), args.stride)
    else:
        compare(args.a, args.b)


if __name__ == "__main__":
    main()
