# recording-checks

**Treat every robot recording like a hardware test.** These are a few plain requirements, checked automatically on every episode of a LeRobot dataset, with a pass, warn or fail for each one.

Robots learn from recorded demonstrations. When a trained policy fails, the cause is often the recording rather than the model. Typical faults: camera frames and joint readings out of step, dropped frames, a frozen camera, or lighting that the camera quietly compensated for. You usually find out days later, after training. These checks run before training.

## The requirements

| # | Requirement | How it's checked |
|---|---|---|
| R1 | Video and joint data have the same length | Decoded video frames vs. joint rows per episode, within 2 frames |
| R2 | No dropped or out-of-order frames | Timestamp gaps over 1.5 frame intervals, timestamps that go backwards, breaks in the frame index |
| R3 | Timestamps are measured, not computed | Warns when every timestamp is exactly frame_index / fps, because sync can't be verified from the file alone |
| R4 | The camera isn't frozen | More than 5 identical frames in a row |
| R5 | Exposure is usable | Median brightness between 40 and 215 (0 to 255), with under 5% of pixels crushed or blown out |
| R6 | The episode looks like the rest of the dataset | Brightness, colour balance (r/g, b/g) or sharpness more than 3.5 robust z-scores from the dataset median |

Every threshold is a setting in `LIMITS` at the top of `checks.py`. Change them for your setup.

### Why measure the pixels and not the room
In a public SO-101 study ([fysical/so101-lighting-autoexposure](https://huggingface.co/datasets/fysical/so101-lighting-autoexposure), CC BY 4.0), the room light dropped about 11x between conditions. The front-camera images came out only about 3% darker, because auto-exposure absorbed the drop. Policy success barely moved (20/40 vs 19/40). So a lux reading tells you little about what the policy actually saw; the frames do. Separately, [RoboLight](https://arxiv.org/html/2603.04249v1) (KTH, 2026) found that colour shifts hurt policies more consistently than brightness changes. That's why R6 tracks colour balance, not only brightness.

## Use

```bash
pip install -r requirements.txt

# get a dataset (LeRobot v3 layout)
huggingface-cli download --repo-type dataset Juro2008/so101_jenga_old_light --local-dir data/jenga_old
huggingface-cli download --repo-type dataset Juro2008/so101_jenga_new_light --local-dir data/jenga_new

python checks.py run data/jenga_old --out results/jenga_old
python checks.py run data/jenga_new --out results/jenga_new
python checks.py compare results/jenga_old results/jenga_new
```

`run` writes `episodes.csv` (one row per episode and camera) and `report.md` (pass/warn/fail counts, medians per camera, and the episodes worth opening). `compare` shows how much brightness, contrast and colour changed between two datasets. `--stride N` computes image stats on every Nth frame; the default is 3.

## First results: the fysical SO-101 lighting study

Run on the 8 scored rollout datasets from [fysical/so101-lighting-autoexposure](https://huggingface.co/datasets/fysical/so101-lighting-autoexposure): four policies, normal light (about 520 lux) vs. low light (about 45 lux), 10 episodes each, front and wrist cameras. That's 160 episode-camera checks.

| | front camera | wrist camera |
|---|---|---|
| median brightness, normal → low light | 161.0 → 155.4 (**-3.5%**) | 161.3 → 129.4 (**-19.8%**) |
| colour balance b/g | 0.93 → 0.97 (+3.8%) | 0.99 → 1.00 (+1.5%) |

- **An 11x drop in room light became a 3.5% drop in the front camera's pixels.** This reproduces the study's published 3% / 19% figures with independent code. The 11x figure comes from the study's lux readings, not from this tool.
- **Every low-light episode passes the exposure check (R5).** A brightness threshold would not have flagged a single one. The change only shows up when you compare conditions (`checks.py compare`) and log the camera's settings. Note that R6 judges each dataset on its own, so it did not flag the low-light runs either.
- **Every episode warns on R3:** the timestamps equal frame_index / fps, so camera-to-joint sync can't be verified from these files. The study's card says the same.
- Lengths agree, no dropped frames and no frozen cameras in any episode (R1, R2, R4).

To reproduce, download any of the `fysical/rollout_s2smoke_*` datasets linked from that card, then run `checks.py run` on each and `checks.py compare` across conditions.

## Tests

```bash
pytest                               # synthetic dataset with planted faults
RC_REAL_DATA=/path/to/data pytest    # also the real fysical rollouts (see tests/test_real_data.py)
```

The test builds a small synthetic dataset with four planted faults (a dark episode, a dropped frame in the joint data, a camera frozen for 10 frames, and an outlier) and confirms that each one is caught with no false fails on the clean episodes. The real-data test runs the checks on two fysical rollouts (normal and low light) and asserts the results reported above; it is skipped unless the data is downloaded.

## Status and next
- **Now:** the checks are written, tested on synthetic data with planted faults, and run on the fysical SO-101 lighting study (above).
- **Next:** the same checks on recordings from my own SO-101 leader/follower pair, with auto-exposure on vs. off. After that, a per-episode record that ties each recording to its camera settings and environment, so a failure can be traced to what changed.

Open the episodes it flags in [Rerun](https://rerun.io) to see the failure.
