"""Step 17: record a 20-minute replay for the GitHub Pages map.

    python3 scripts/export_replay.py              # -> docs/replay/replay.json

Takes the busiest test day, runs the edge service (ONNX models) scan by scan
over a 20-minute window, and saves everything the map needs.

One aircraft gets an injected reversal (a 180 degree turn at 6 deg/s, the
step 9 test manoeuvre) so the map can show an advisory flag. Step 9 found the
flag catches only about 1 in 5 reversals (it needs a fast aircraft), so the
script tries aircraft fastest first, keeps the first one the flag catches,
places the window around it, and prints how many it tried. The page says
this aircraft was altered, and that the flag misses most such manoeuvres.
Everything else is real ADS-B with simulated radar.
"""
import argparse
import json

import numpy as np

from air_picture.data import REPO_ROOT
from air_picture.edge import load_onnx_bundle
from air_picture.radar import RadarConfig, busiest_window
from air_picture.replay import record, with_injected_manoeuvre
from air_picture.tracks import load_tracks

parser = argparse.ArgumentParser()
parser.add_argument("--minutes", type=float, default=20)
parser.add_argument("--max-tries", type=int, default=30)
args = parser.parse_args()

radar = RadarConfig()
bundle = load_onnx_bundle(REPO_ROOT / "models" / "edge")
test = load_tracks("test")
date = test.groupby("date")["track"].nunique().idxmax()
day = test[test["date"] == date]
INJECT_AT_S = 8 * 60          # where the reversal sits in the replay

# Candidates: (aircraft, time) pairs anywhere on the day, every 30 s, where the aircraft is seen for
# 2 minutes either side and stays clear of the radar's blind zone (1 km). They are tried fastest
# first: a 6 deg/s reversal at 40 m/s has a radius of only ~380 m and ends up ~1.4 km from the
# straight-line prediction, under the 1,826 m flag threshold, so the flag can only catch it on
# faster aircraft. The 20-minute window is then placed around the chosen aircraft.
candidates = []
for tid, g in day.groupby("track"):
    g = g.sort_values("t")
    speed = np.hypot(np.diff(g["east_m"]), np.diff(g["north_m"])) / np.diff(g["t"])
    kept = 0
    for t_inject in np.arange(g["t"].min() + 120, g["t"].max() - 120, 30.0):
        span = (g["t"] >= t_inject - 120) & (g["t"] <= t_inject + 120)
        r = np.hypot(g.loc[span, "east_m"], g.loc[span, "north_m"])
        if span.sum() > 60 and r.between(1_000, 30_000).all():
            candidates.append((float(np.median(speed[span.to_numpy()[1:]])), tid, t_inject))
            kept += 1
        if kept == 2:                                   # at most two start times per aircraft
            break
candidates.sort(key=lambda c: -c[0])
print(f"{date}: {day['track'].nunique()} aircraft, {len(candidates)} (aircraft, time) candidates")

replay, t_used = None, None
for tries, (speed, tid, t_inject) in enumerate(candidates[:args.max_tries], 1):
    t0 = t_inject - INJECT_AT_S
    attempt = record(with_injected_manoeuvre(day, tid, t_inject), t0, args.minutes, bundle, radar)
    print(f"  try {tries}: aircraft at {speed:.0f} m/s, window {t0 / 3600:.2f} h UTC, "
          f"flagged track-scans {attempt['meta']['flagged_track_scans']}")
    if attempt["meta"]["flagged_track_scans"]:
        replay, t_used = attempt, t_inject
        break
if replay is None:
    print("no injected reversal was flagged; saving the busiest window without one")
    t0 = busiest_window(day, args.minutes * 60)
    replay, tries = record(day, t0, args.minutes, bundle, radar), 0

replay["meta"] |= {"date": date, "injected": {"kind": "reversal", "at_s": INJECT_AT_S if t_used else None,
                                              "aircraft_tried": tries, "flagged": tries > 0}}
out = REPO_ROOT / "docs" / "replay" / "replay.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(replay, separators=(",", ":")))
statuses = {}
for s in replay["scans"]:
    statuses[s["status"]] = statuses.get(s["status"], 0) + 1
print(f"saved {out.relative_to(REPO_ROOT)}: {len(replay['scans'])} scans, {out.stat().st_size / 1e3:.0f} kB, "
      f"statuses {statuses}")
