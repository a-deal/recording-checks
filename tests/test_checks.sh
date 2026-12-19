#!/usr/bin/env bash
# Builds a fake dataset with four planted faults and checks that each one is caught.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
python3 "$here/tests/make_fake_dataset.py" "$tmp/fake" >/dev/null 2>&1
python3 "$here/checks.py" run "$tmp/fake" --out "$tmp/out" >/dev/null 2>&1
csv="$tmp/out/episodes.csv"
python3 - "$csv" <<'PY'
import csv, sys
rows = {int(r["episode"]): r for r in csv.DictReader(open(sys.argv[1]))}
assert rows[1]["R5_usable_exposure"] == "FAIL", "dark episode not caught"
assert rows[2]["R2_no_dropped_frames"] == "FAIL", "dropped frame not caught"
assert rows[3]["R4_camera_not_frozen"] == "FAIL", "frozen camera not caught"
assert rows[1]["R6_like_the_rest"].startswith("WARN"), "outlier not flagged"
for e in (0, 4, 5, 6):
    r = rows[e]
    assert all(r[k] in ("PASS", "WARN") for k in r if k.startswith("R")), f"false alarm on episode {e}"
    assert r["R5_usable_exposure"] == "PASS" and r["R2_no_dropped_frames"] == "PASS"
print("all planted faults caught, no false fails on clean episodes")
PY
