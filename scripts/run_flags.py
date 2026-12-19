"""Step 9: odd-manoeuvre flags, false alarms vs detection.

1. Score every check with three detectors (surprise 10 s, surprise 30 s,
   turn-rate rule). Thresholds = quantiles of the CALIBRATION week scores.
2. False alarms per flight hour on clean TEST tracks.
3. Detection rate and delay on TEST tracks with synthetic manoeuvres
   injected at a random time.
Needs models/motion_model.joblib (step 7). Writes results/flags_sweep.csv
and figures/flags_operating_curve.png.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from air_picture.conformal import calibrate
from air_picture.data import REPO_ROOT
from air_picture.flags import (MANOEUVRES, count_events, detector_scores, flags_for,
                               flight_hours, inject)
from air_picture.motion import build_samples, track_samples
from air_picture.tracks import load_tracks

N_CALIB, N_TEST, N_INJECT = 400, 300, 150
QUANTILES = [0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
DETECT_WINDOW_S = 90

models = joblib.load(REPO_ROOT / "models" / "motion_model.joblib")
calib, test = load_tracks("calibration"), load_tracks("test")
calib_s = build_samples(calib, N_CALIB, seed=2)
test_s = build_samples(test, N_TEST, seed=1)
regions = calibrate(models, calib_s)               # step 8 difficulty models, for the context detectors
calib_scores = detector_scores(models, calib_s, regions)
test_scores = detector_scores(models, test_s, regions)
hours = flight_hours(test_s)
print(f"calibration {len(calib_s):,} checks, clean test {len(test_s):,} checks, {hours:.1f} flight hours")

# Injected manoeuvres: same tracks and start times for every detector
rng = np.random.default_rng(3)
durations = test.groupby("track")["t"].agg(lambda t: t.max() - t.min())
long_ids = durations[durations > 240].index.to_numpy()
ids = rng.choice(long_ids, size=min(N_INJECT, len(long_ids)), replace=False)
cases = []
for i, tid in enumerate(ids):
    g = test[test["track"] == tid]
    t_start = rng.uniform(g["t"].min() + 90, g["t"].max() - DETECT_WINDOW_S - 30)
    for kind in MANOEUVRES:
        s = track_samples(inject(g, t_start, kind, rng), seed=100 + i)
        if len(s):
            s = s.assign(track=tid)
            cases.append((kind, t_start, s, detector_scores(models, s, regions)))
print(f"{len(cases)} injected cases")

rows = []
for det in calib_scores.columns:
    for q in QUANTILES:
        thr = float(np.nanquantile(calib_scores[det], q))
        fa = count_events(flags_for(test_scores[det].to_numpy(), thr, test_s), test_s) / hours
        for kind in MANOEUVRES:
            hits, delays = [], []
            for k, t_start, s, sc in cases:
                if k != kind:
                    continue
                f = flags_for(sc[det].to_numpy(), thr, s)
                t = s["time"].to_numpy()
                win = f & (t >= t_start) & (t <= t_start + DETECT_WINDOW_S)
                hits.append(win.any())
                if win.any():
                    delays.append(t[win].min() - t_start)
            rows.append({"detector": det, "quantile": q, "threshold": thr, "kind": kind,
                         "false_alarms_per_hour": fa, "detection_rate": np.mean(hits),
                         "median_delay_s": np.median(delays) if delays else np.nan})
sweep = pd.DataFrame(rows)
sweep.to_csv(REPO_ROOT / "results" / "flags_sweep.csv", index=False)
pd.set_option("display.width", 200)
print(sweep[sweep["quantile"] == 0.99].round(2).to_string(index=False))

fig, axes = plt.subplots(1, len(MANOEUVRES), figsize=(13, 4), sharey=True)
colours = {"surprise_10s": "tab:orange", "surprise_30s": "tab:red", "turn_rate": "tab:blue",
           "context_10s": "tab:olive", "context_30s": "tab:green"}
for ax, kind in zip(axes, MANOEUVRES):
    for det, colour in colours.items():
        d = sweep[(sweep.detector == det) & (sweep.kind == kind)]
        ax.plot(d["false_alarms_per_hour"], d["detection_rate"], "o-", color=colour, label=det)
    ax.set_title(kind)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("false alarms per flight hour (clean test tracks)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel(f"detected within {DETECT_WINDOW_S} s")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(REPO_ROOT / "figures" / "flags_operating_curve.png", dpi=150)
print("Saved figures/flags_operating_curve.png")
