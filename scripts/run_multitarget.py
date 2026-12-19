"""Step 5: track every aircraft at once through clutter, score with GOSPA.

Runs the multi-target tracker over the busiest hour of the busiest test
day, once with IMM and once with CV inside each track. Writes
results/multitarget.csv and figures/multitarget_example.png.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

summary, runs = [], {}
for name in ["imm", "cv"]:
    start = time.perf_counter()
    scores, tracker = run_tracker(day, t0, t1, radar, TrackerConfig(filter_name=name), seed=0)
    runs[name] = (scores, tracker)
    purity = pd.DataFrame(track_purity(tracker))
    confirmed = [tr for tr in tracker.finished if tr.status == "confirmed"]
    summary.append({
        "filter": name,
        "gospa_mean_m": scores["gospa"].mean(),
        "localisation_rms_m": np.sqrt((scores["localisation"] ** 2).sum()
                                      / max((scores["n_true"] - scores["missed"]).sum(), 1)),
        "missed_share": scores["missed"].sum() / scores["n_true"].sum(),
        "false_per_scan": scores["false"].mean(),
        "aircraft_mean": scores["n_true"].mean(),
        "confirmed_tracks": len(confirmed),
        "true_aircraft": day[(day["t"] >= t0) & (day["t"] <= t1)]["track"].nunique(),
        "purity_mean": purity["purity"].mean() if len(purity) else np.nan,
        "runtime_s": time.perf_counter() - start,
    })
    print(f"{name}: GOSPA {summary[-1]['gospa_mean_m']:.0f} m, {summary[-1]['runtime_s']:.0f} s")

summary = pd.DataFrame(summary)
summary.to_csv(REPO_ROOT / "results" / "multitarget.csv", index=False)
pd.set_option("display.width", 200)
print(summary.round(3).to_string(index=False))
print("Track count higher than aircraft count = track breaks (one aircraft split "
      "into several tracks) plus false tracks.")

# Figure: confirmed IMM tracks over the hour, and GOSPA parts over time
scores, tracker = runs["imm"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))
window = day[(day["t"] >= t0) & (day["t"] <= t1)]
for _, g in window.groupby("track"):
    ax1.plot(g["east_m"] / 1000, g["north_m"] / 1000, color="0.7", lw=2.5)
ax1.plot([], [], color="0.7", lw=2.5, label="Truth (ADS-B)")
cmap = plt.get_cmap("tab20")
for k, tr in enumerate([tr for tr in tracker.finished if tr.status == "confirmed"]):
    hist = np.array(tr.history)
    ax1.plot(hist[:, 0] / 1000, hist[:, 1] / 1000, color=cmap(k % 20), lw=0.9)
ax1.plot([], [], color="tab:blue", lw=0.9, label="Tracker (each colour = one track)")
ax1.set(xlabel="East of KBTP (km)", ylabel="North of KBTP (km)", aspect="equal",
        title=f"Multi-target tracking, {date}, one hour")
ax1.legend(loc="upper right")
minutes = (scores["time"] - t0) / 60
ax2.plot(minutes, scores["gospa"], "k", lw=1, label="GOSPA total")
ax2.plot(minutes, scores["localisation"], "tab:blue", lw=1, label="Localisation part")
ax2.set(xlabel="Minutes", ylabel="GOSPA (m)", title="Score per scan (lower is better)")
ax2b = ax2.twinx()
ax2b.plot(minutes, scores["n_true"], "tab:green", lw=1, alpha=0.6, label="Aircraft in coverage")
ax2b.set(ylabel="Aircraft")
ax2.legend(loc="upper left")
ax2b.legend(loc="upper right")
fig.tight_layout()
fig.savefig(REPO_ROOT / "figures" / "multitarget_example.png", dpi=150)
print("Saved figures/multitarget_example.png")
