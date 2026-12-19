"""Step 4: tune and compare CV, CA and IMM filters on single aircraft.

1. Tuning on TRAIN tracks: for each filter, pick the process noise q that
   gives the smallest median error 30 s ahead (the job we care about).
   NEES is reported alongside: a well-tuned filter should also be close to
   consistent (NEES near 2), and if it isn't, that's a finding to explain.
2. Final comparison on TEST tracks with the chosen q.
Writes results/filters_tuning.csv, results/filters.csv and
figures/filters_example.png.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from air_picture.data import REPO_ROOT
from air_picture.single_target import evaluate, run_track, summarise
from air_picture.tracks import load_tracks

# Wide grids: real aircraft manoeuvre more than textbook defaults. If the
# chosen q is at either end of its grid, extend the grid and rerun.
Q_GRID = {
    "cv": [0.5, 2.0, 5.0, 20.0, 50.0, 200.0],
    "ca": [0.01,0.05, 0.2, 1.0, 5.0, 20.0],
    "imm": [0.1, 0.5, 2.0, 5.0, 20.0, 50.0],
}
N_TRACKS = 100

train, test = load_tracks("train"), load_tracks("test")
results = REPO_ROOT / "results"

# 1. Tune q on train
tuning = []
for name, grid in Q_GRID.items():
    for q in grid:
        tuning.append(summarise(evaluate(train, name, N_TRACKS, q), name, q))
        print(f"tuning {name} q={q}: 30 s error {tuning[-1]['pred30_median_m']:.0f} m, "
              f"NEES {tuning[-1]['nees_mean']:.2f}")
tuning = pd.DataFrame(tuning)
tuning.to_csv(results / "filters_tuning.csv", index=False)
best_q = tuning.sort_values("pred30_median_m").groupby("filter")["q"].first()

# 2. Test with the chosen q
final = pd.DataFrame([summarise(evaluate(test, name, N_TRACKS, best_q[name], seed=1), name, best_q[name])
                      for name in Q_GRID])
final.to_csv(results / "filters.csv", index=False)
pd.set_option("display.width", 200)
print(final.round(2).to_string(index=False))
for name, q in best_q.items():
    if q in (min(Q_GRID[name]), max(Q_GRID[name])):
        print(f"Note: {name} chose q={q}, at the edge of its grid. Extend the grid and rerun.")

# Example: the test track with the most turning, according to the IMM
def mean_turn_probability(tid):
    res = run_track(test[test["track"] == tid], "imm", q=best_q["imm"])
    return res["p_turn"].mean() if len(res) > 20 else 0.0   # skip tracks the radar barely saw


sample = test["track"].unique()[:60]
turniest = max(sample, key=mean_turn_probability)
track = test[test["track"] == turniest]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
ax1.plot(track["east_m"] / 1000, track["north_m"] / 1000, "k", lw=1, label="Truth (ADS-B)")
for name, colour in [("cv", "tab:blue"), ("imm", "tab:red")]:
    res = run_track(track, name, q=best_q[name])
    ax2.plot(res["time"] - res["time"].iloc[0], res["pred30_m"], colour, lw=1,
             label=f"{name.upper()} 30 s prediction error")
    if name == "imm":
        ax2b = ax2.twinx()
        ax2b.fill_between(res["time"] - res["time"].iloc[0], res["p_turn"], color="0.85")
        ax2b.set(ylabel="IMM probability of turning", ylim=(0, 1))
        ax2.set_zorder(ax2b.get_zorder() + 1)
        ax2.patch.set_visible(False)
ax1.set(xlabel="East (km)", ylabel="North (km)", aspect="equal", title=f"Test track {turniest}")
ax2.set(xlabel="Time since start (s)", ylabel="Error (m)", title="Prediction 30 s ahead")
ax1.legend()
ax2.legend(loc="upper left")
fig.tight_layout()
fig.savefig(REPO_ROOT / "figures" / "filters_example.png", dpi=150)
print("Saved figures/filters_example.png")
