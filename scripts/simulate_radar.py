"""Simulate one busy hour of radar on a test day, check the noise, plot it."""
import sys

import matplotlib.pyplot as plt
import numpy as np

from air_picture.data import REPO_ROOT
from air_picture.radar import RadarConfig, busiest_window, simulate
from air_picture.tracks import load_tracks

config = RadarConfig()
tracks = load_tracks("test")
# Default: the test day with the most tracks; or pass a date, e.g. 2021-04-20
busiest_day = tracks.groupby("date")["track"].nunique().idxmax()
date = sys.argv[1] if len(sys.argv) > 1 else busiest_day
day = tracks[tracks["date"] == date]
t0 = busiest_window(day)
det, truth = simulate(day, t0, t0 + 3600, config, seed=0)

real = det[~det["is_clutter"]]
n_scans = int(3600 / config.scan_period_s)
print(f"{date}, {t0 / 3600:.1f}-{t0 / 3600 + 1:.1f} h UTC, {n_scans} scans")
print(f"Aircraft in coverage: {truth['track'].nunique()}, "
      f"mean per scan {truth.groupby('scan').size().mean():.1f}")
print(f"Detections: {len(real):,} real, {det['is_clutter'].sum():,} false alarms")
print(f"Measured detection probability: {len(real) / len(truth):.3f} (set {config.pd})")

# Verification: the simulated errors should match the configured noise
m = real.merge(truth, on=["scan", "track"], suffixes=("", "_true"))
r_true = np.hypot(m["east_m_true"], m["north_m_true"])
b_true = np.mod(np.arctan2(m["east_m_true"], m["north_m_true"]), 2 * np.pi)
dr = m["range_m"] - r_true
db = np.degrees(np.angle(np.exp(1j * (m["bearing_rad"] - b_true))))
print(f"Range error std {dr.std():.1f} m (set {config.sigma_range_m})")
print(f"Bearing error std {db.std():.3f} deg (set {config.sigma_bearing_deg})")
print(f"Cross-range error at 10/40 km: {10_000 * np.radians(config.sigma_bearing_deg):.0f} / "
      f"{40_000 * np.radians(config.sigma_bearing_deg):.0f} m (1 sigma)")

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(det.loc[det["is_clutter"], "east_m"] / 1000, det.loc[det["is_clutter"], "north_m"] / 1000,
           s=2, c="0.75", label="False alarms")
ax.scatter(real["east_m"] / 1000, real["north_m"] / 1000, s=2, c="tab:red", label="Detections")
for _, tr in truth.groupby("track"):
    ax.plot(tr["east_m"] / 1000, tr["north_m"] / 1000, "k", lw=0.5)
ax.plot([], [], "k", lw=0.5, label="True tracks (ADS-B)")
ax.set(xlabel="East of KBTP (km)", ylabel="North of KBTP (km)", aspect="equal",
       title=f"Simulated radar, {date}, one hour (Pd {config.pd}, "
             f"{config.clutter_per_scan:.0f} false alarms/scan)")
ax.legend(loc="upper right", markerscale=4)
fig.tight_layout()
out = REPO_ROOT / "figures" / "radar_example.png"
fig.savefig(out, dpi=150)
print("Saved", out)
