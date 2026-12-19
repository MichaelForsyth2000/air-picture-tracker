"""Why do aircraft get split into several tracks? Runs on a TRAINING day so
any tuning done from it doesn't touch the test week.

For every confirmed track that ended while its aircraft was still flying
(a "break"), it records the range and speed at the moment the track was lost.
"""
import sys

import numpy as np
import pandas as pd

from air_picture.multitarget import TrackerConfig, run_tracker, track_purity
from air_picture.radar import RadarConfig, busiest_window, truth_at
from air_picture.tracks import load_tracks

split = sys.argv[1] if len(sys.argv) > 1 else "train"
radar = RadarConfig()
tracks = load_tracks(split)
date = tracks.groupby("date")["track"].nunique().idxmax()
day = tracks[tracks["date"] == date]
t0 = busiest_window(day)
scores, tracker = run_tracker(day, t0, t0 + 3600, radar, TrackerConfig(), seed=0)

main = {p["id"]: p["main_source"] for p in track_purity(tracker, min_hits=1)}
rows = []
for tr in tracker.finished:
    if tr.status != "confirmed" or tr.id not in main or main[tr.id] == "clutter":
        continue
    g = day[day["track"] == main[tr.id]]
    later, _ = truth_at(g, np.array([tr.t + 20.0]))
    if np.isnan(later[0]) or tr.t + 20 > t0 + 3600:
        continue                     # aircraft really left, or the hour ended: not a break
    e, n = truth_at(g, np.array([tr.t, tr.t + 4.0]))
    rows.append({"range_km": np.hypot(e[0], n[0]) / 1000,
                 "speed_ms": np.hypot(e[1] - e[0], n[1] - n[0]) / 4.0})
breaks = pd.DataFrame(rows)
n_aircraft = len({s for s in main.values() if s != "clutter"})
print(f"{split} day {date}: {n_aircraft} aircraft tracked, {len(breaks)} breaks")
if len(breaks):
    near = (breaks["range_km"] < 1.5).sum()
    fast = (breaks["speed_ms"] > 110).sum()
    print(f"  within 1.5 km of the radar (blind zone under 0.5 km): {near}")
    print(f"  aircraft faster than 110 m/s: {fast}")
    print(f"  elsewhere: {len(breaks) - near - fast}")
    print(breaks.describe().round(1).to_string())
    