"""Run a filter along one aircraft's own radar detections and score it.

This is the single-target test: no false alarms and no mix-ups between
aircraft (that's step 5). It answers two questions for each filter:

1. Accuracy: position error of the filtered track, and of its prediction
   10, 30 and 60 s ahead, against the ADS-B truth.
2. Consistency: does the filter's own covariance match its real errors?
   NEES (normalised estimation error squared) on position should average 2
   (two dimensions), and about 95% of steps should fall under 5.99, the 95%
   point of a chi-square with 2 degrees of freedom. NIS is the same check on
   the measurement residuals, and needs no truth at all.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from air_picture.filters import make_filter, polar_to_cartesian
from air_picture.radar import RadarConfig, simulate, truth_at

HORIZONS_S = (10, 30, 60)
CHI2_2DOF_95 = 5.991


def run_track(track, name, config=RadarConfig(), q=None, seed=0):
    """Simulate radar for one track (no clutter) and run filter `name` along it.

    Returns one row per update (from the 3rd detection on) with errors,
    NEES, NIS and the prediction error at each horizon.
    """
    quiet = replace(config, clutter_per_scan=0.0)
    t0, t1 = track["t"].min(), track["t"].max()
    det, _ = simulate(track, t0, t1, quiet, seed=seed)
    if len(det) < 5:
        return pd.DataFrame()
    sigma_b = np.radians(config.sigma_bearing_deg)
    zs = [polar_to_cartesian(r, b, config.sigma_range_m, sigma_b)
          for r, b in zip(det["range_m"], det["bearing_rad"])]
    times = det["time"].to_numpy()

    f = make_filter(name, q)
    f.init(zs[0][0], zs[0][1], zs[1][0], zs[1][1], times[1] - times[0])
    rows = []
    for k in range(2, len(det)):
        f.predict(times[k] - times[k - 1])
        nis, _ = f.update(*zs[k])
        pos, P = f.position()
        true_e, true_n = truth_at(track, np.array([times[k]]))
        err = pos - np.array([true_e[0], true_n[0]])
        row = {
            "time": times[k],
            "range_km": np.hypot(*zs[k][0]) / 1000,
            "err_m": float(np.hypot(*err)),
            "meas_err_m": float(np.hypot(*(zs[k][0] - [true_e[0], true_n[0]]))),
            "nees": float(err @ np.linalg.solve(P, err)),
            "nis": nis,
        }
        for h in HORIZONS_S:
            te, tn = truth_at(track, np.array([times[k] + h]))
            if np.isnan(te[0]):
                row[f"pred{h}_m"] = np.nan
                continue
            p, _ = f.predict_ahead(h)
            row[f"pred{h}_m"] = float(np.hypot(p[0] - te[0], p[1] - tn[0]))
        if name == "imm":
            row["p_turn"] = float(f.mu[1] + f.mu[2])
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(tracks, name, n_tracks=200, q=None, config=RadarConfig(), seed=0):
    """Run `name` on a random sample of tracks and summarise."""
    rng = np.random.default_rng(seed)
    ids = tracks["track"].unique()
    ids = rng.choice(ids, size=min(n_tracks, len(ids)), replace=False)
    parts = []
    for i, tid in enumerate(ids):
        res = run_track(tracks[tracks["track"] == tid], name, config, q, seed=seed + i)
        if len(res):
            parts.append(res.assign(track=tid))
    return pd.concat(parts, ignore_index=True)


def summarise(res, name, q=None):
    """One row of headline numbers for a filter run."""
    out = {
        "filter": name,
        "q": q,
        "updates": len(res),
        "meas_rmse_m": np.sqrt(np.mean(res["meas_err_m"] ** 2)),
        "filt_rmse_m": np.sqrt(np.mean(res["err_m"] ** 2)),
        "nees_mean": res["nees"].mean(),
        "nees_in_95": (res["nees"] < CHI2_2DOF_95).mean(),
        "nis_mean": res["nis"].mean(),
    }
    for h in HORIZONS_S:
        col = res[f"pred{h}_m"].dropna()
        out[f"pred{h}_median_m"] = col.median()
        out[f"pred{h}_p90_m"] = col.quantile(0.9)
    return out
