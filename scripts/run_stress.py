"""Step 10: stress test. How do the trackers degrade when the radar gets worse?

Same busiest test hour as steps 5 and 6. Each row changes ONE radar
setting from the baseline, so any change in score is down to that setting:
fewer detections (pd), more false alarms (clutter), noisier bearing
(a cheaper or longer-range radar) and a slower scan. None of the trackers
are retuned: in the field you don't get to retune for a bad day.

Writes results/stress.csv and figures/stress.png. Stone Soup is the slow
part (most of the ~5-10 minutes).
"""
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from air_picture.benchmark import run_stonesoup
from air_picture.data import REPO_ROOT
from air_picture.multitarget import TrackerConfig, run_tracker
from air_picture.radar import RadarConfig, busiest_window
from air_picture.tracks import load_tracks

BASE = RadarConfig()
SETTINGS = [
    ("baseline", {}),
    ("pd 0.7", {"pd": 0.7}),
    ("pd 0.5", {"pd": 0.5}),
    ("clutter 20", {"clutter_per_scan": 20.0}),
    ("clutter 50", {"clutter_per_scan": 50.0}),
    ("bearing 0.3 deg", {"sigma_bearing_deg": 0.3}),
    ("bearing 0.6 deg", {"sigma_bearing_deg": 0.6}),
    ("scan 8 s", {"scan_period_s": 8.0}),
]

test = load_tracks("test")
date = test.groupby("date")["track"].nunique().idxmax()
day = test[test["date"] == date]
t0 = busiest_window(day)
t1 = t0 + 3600
print(f"{date}, {t0 / 3600:.1f}-{t1 / 3600:.1f} h UTC")


def summarise(setting, tracker, scores, runtime):
    return {"setting": setting, "tracker": tracker,
            "gospa_mean_m": scores["gospa"].mean(),
            "missed_share": scores["missed"].sum() / scores["n_true"].sum(),
            "false_per_scan": scores["false"].mean(),
            "runtime_s": runtime}


rows = []
for label, change in SETTINGS:
    radar = replace(BASE, **change)
    for name in ("imm", "cv"):
        start = time.perf_counter()
        scores, _ = run_tracker(day, t0, t1, radar, TrackerConfig(filter_name=name), seed=0)
        rows.append(summarise(label, f"mine ({name.upper()})", scores, time.perf_counter() - start))
    start = time.perf_counter()
    scores, _ = run_stonesoup(day, t0, t1, radar, q=20.0, seed=0)
    rows.append(summarise(label, "Stone Soup", scores, time.perf_counter() - start))
    print(f"{label}: " + ", ".join(f"{r['tracker']} {r['gospa_mean_m']:.0f} m" for r in rows[-3:]))

table = pd.DataFrame(rows)
table.to_csv(REPO_ROOT / "results" / "stress.csv", index=False)
pd.set_option("display.width", 200)
print(table.round(3).to_string(index=False))

pivot = table.pivot(index="setting", columns="tracker", values="gospa_mean_m").loc[[s for s, _ in SETTINGS]]
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(pivot))
colours = {"mine (IMM)": "tab:orange", "mine (CV)": "tab:grey", "Stone Soup": "tab:blue"}
for i, (name, colour) in enumerate(colours.items()):
    ax.bar(x + (i - 1) * 0.27, pivot[name], width=0.27, color=colour, label=name)
ax.set_xticks(x)
ax.set_xticklabels(pivot.index, rotation=20, ha="right")
ax.set_ylabel("mean GOSPA (m, lower is better)")
ax.set_title("Tracker performance as the radar gets worse (one setting changed at a time)")
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(REPO_ROOT / "figures" / "stress.png", dpi=150)
print("Saved figures/stress.png")