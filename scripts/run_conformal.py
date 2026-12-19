"""Step 8: 90% conformal prediction regions around the learned motion model.

Calibrates on the CALIBRATION week (March 2021), checks coverage on the
TEST week (April 2021): overall, straight vs turning, and new airframes.
Needs models/motion_model.joblib from step 7. Writes results/conformal.csv
and figures/conformal_example.png.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from air_picture.conformal import calibrate, evaluate, radii, turning
from air_picture.data import REPO_ROOT
from air_picture.motion import HORIZONS_S, build_samples, from_body, predict
from air_picture.tracks import load_tracks

N_CALIB, N_TEST = 400, 300

models = joblib.load(REPO_ROOT / "models" / "motion_model.joblib")
train, calib, test = load_tracks("train"), load_tracks("calibration"), load_tracks("test")
calib_s = build_samples(calib, N_CALIB, seed=2)
test_s = build_samples(test, N_TEST, seed=1)       # same test sample as step 7
print(f"calibration {len(calib_s):,} samples, test {len(test_s):,} samples")

regions = calibrate(models, calib_s)
turn = turning(test_s)
new = ~test_s["icao"].isin(set(train["icao"])).to_numpy()
subsets = {"all": np.ones(len(test_s), bool), "straight": ~turn, "turning": turn, "new airframes": new}
table = evaluate(models, regions, test_s, subsets)
table.to_csv(REPO_ROOT / "results" / "conformal.csv", index=False)
print(f"turning samples: {turn.sum():,} of {len(test_s):,}")
pd.set_option("display.width", 200)
print(table.round(3).to_string(index=False))

# Example: the test track with the most turning, 30 s cones every ~20 s
h = 30
counts = test_s.groupby("track").size()
turn_share = pd.Series(turn, index=test_s.index).groupby(test_s["track"]).mean()
tid = turn_share[counts > 40].idxmax()
s = test_s[test_s["track"] == tid].iloc[::5]
g = test[test["track"] == tid]
r_fixed, r_adapt = radii(regions, s, h)
bx, by = predict(models, s, h)
ex, ny = from_body(bx, by, s["heading"].to_numpy())
cx, cy = (s["east"].to_numpy() + ex) / 1000, (s["north"].to_numpy() + ny) / 1000

fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
for ax, r, title in ((axes[0], r_fixed, "fixed"), (axes[1], r_adapt, "adaptive")):
    ax.plot(g["east_m"] / 1000, g["north_m"] / 1000, color="0.5", lw=1, label="ADS-B truth")
    for x0, y0, x1, y1, rad in zip(s["east"] / 1000, s["north"] / 1000, cx, cy, r / 1000):
        ax.add_patch(plt.Circle((x1, y1), rad, color="tab:orange", alpha=0.15, lw=0))
        ax.plot([x0, x1], [y0, y1], color="tab:orange", lw=0.6)
    ax.plot(cx, cy, ".", color="tab:orange", label=f"learned prediction {h} s ahead")
    ax.set_title(f"{title} 90% region (median radius {np.median(r):.0f} m)")
    ax.set_aspect("equal")
    ax.set_xlabel("east (km)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("north (km)")
axes[0].legend(loc="best", fontsize=8)
fig.tight_layout()
fig.savefig(REPO_ROOT / "figures" / "conformal_example.png", dpi=150)
print("Saved figures/conformal_example.png")