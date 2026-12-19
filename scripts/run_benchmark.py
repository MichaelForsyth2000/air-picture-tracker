"""Step 6: my trackers vs Stone Soup on the same simulated radar hour.

Same test hour, same radar seed, same GOSPA. Writes results/benchmark.csv.
"""
import time

import numpy as np
import pandas as pd

from air_picture.benchmark import run_stonesoup, stonesoup_purity
from air_picture.data import REPO_ROOT
from air_picture.multitarget import TrackerConfig, run_tracker, track_purity
from air_picture.radar import RadarConfig, busiest_window
from air_picture.tracks import load_tracks

radar = RadarConfig()
test = load_tracks("test")
date = test.groupby("date")["track"].nunique().idxmax()
day = test[test["date"] == date]
t0 = busiest_window(day)
t1 = t0 + 3600
print(f"{date}, {t0 / 3600:.1f}-{t1 / 3600:.1f} h UTC")


def summarise(label, scores, n_tracks, purity, runtime):
    matched = (scores["n_true"] - scores["missed"]).sum()
    return {
        "tracker": label,
        "gospa_mean_m": scores["gospa"].mean(),
        "localisation_rms_m": np.sqrt((scores["localisation"] ** 2).sum() / max(matched, 1)),
        "missed_share": scores["missed"].sum() / scores["n_true"].sum(),
        "false_per_scan": scores["false"].mean(),
        "confirmed_tracks": n_tracks,
        "purity_mean": np.mean(purity) if len(purity) else np.nan,
        "runtime_s": runtime,
    }


rows = []
for name in ["imm", "cv"]:
    start = time.perf_counter()
    scores, tracker = run_tracker(day, t0, t1, radar, TrackerConfig(filter_name=name), seed=0)
    confirmed = [tr for tr in tracker.finished if tr.status == "confirmed"]
    purity = [p["purity"] for p in track_purity(tracker)]
    rows.append(summarise(f"mine ({name.upper()})", scores, len(confirmed), purity,
                          time.perf_counter() - start))
    print(rows[-1]["tracker"], "done")

start = time.perf_counter()
scores, ss_tracks = run_stonesoup(day, t0, t1, radar, q=20.0, seed=0)
rows.append(summarise("Stone Soup (CV, EKF)", scores, len(ss_tracks), stonesoup_purity(ss_tracks),
                      time.perf_counter() - start))
print("Stone Soup done")

table = pd.DataFrame(rows)
table.to_csv(REPO_ROOT / "results" / "benchmark.csv", index=False)
pd.set_option("display.width", 200)
print(table.round(3).to_string(index=False))
