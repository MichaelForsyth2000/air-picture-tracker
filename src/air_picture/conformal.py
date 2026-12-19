"""Conformal prediction regions ("cones") around the learned motion model.

A prediction is only useful to an operator if it comes with an honest
"it will be inside here". Split conformal prediction gives that with a
guarantee that needs no assumptions about the model: take errors on data
the model never saw (the calibration week), pick the right quantile, and
on new data from the same conditions the region covers the truth at the
chosen rate (90% here).

Two versions, both circles around the learned prediction:

- fixed: one radius per horizon. Simple, but too big for an aircraft
  flying straight and too small for one in a turn.
- adaptive: radius = scale x predicted difficulty. A small tree model
  predicts how big the error is likely to be (from the same features),
  and conformal calibrates the scale. Coverage stays honest; the cones
  get narrow when the aircraft is predictable and wide when it isn't.

The calibration week is split in half by track: one half trains the
difficulty model, the other half sets the quantile, so the guarantee
holds. Samples from the same track are correlated, so coverage is
checked on the test weeks rather than taken on trust.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from air_picture.motion import FEATURES, HORIZONS_S, predict

ALPHA = 0.1                      # 90% regions
TURN_RATE_RAD_S = np.radians(1.0)  # "turning" if heading changed > 1 deg/s over the last 8 s


def learned_errors(models, samples):
    """Euclidean error of the learned prediction at each horizon (NaN if no truth)."""
    out = {}
    for h in HORIZONS_S:
        px, py = predict(models, samples, h)
        out[h] = np.hypot(px - samples[f"true_x_{h}"], py - samples[f"true_y_{h}"]).to_numpy()
    return out


def conformal_quantile(scores, alpha=ALPHA):
    """Finite-sample split conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    scores = np.sort(scores[~np.isnan(scores)])
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return scores[min(k, n) - 1]


def split_by_track(samples, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.array(samples["track"].unique(), dtype=object)
    rng.shuffle(ids)
    first = samples["track"].isin(ids[: len(ids) // 2])
    return samples[first], samples[~first]


def calibrate(models, calib, alpha=ALPHA, seed=0):
    """Fit fixed and adaptive regions on the calibration samples."""
    part_a, part_b = split_by_track(calib, seed)
    err_a, err_b = learned_errors(models, part_a), learned_errors(models, part_b)
    regions = {"alpha": alpha, "fixed": {}, "difficulty": {}, "scale": {}}
    for h in HORIZONS_S:
        regions["fixed"][h] = conformal_quantile(np.concatenate([err_a[h], err_b[h]]), alpha)
        ok = ~np.isnan(err_a[h])
        diff = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=50,
                                             random_state=seed)
        diff.fit(part_a[FEATURES][ok], np.log(err_a[h][ok] + 10.0))
        regions["difficulty"][h] = diff
        scores = err_b[h] / difficulty(regions, part_b, h)
        regions["scale"][h] = conformal_quantile(scores, alpha)
    return regions


def difficulty(regions, samples, h):
    return np.exp(regions["difficulty"][h].predict(samples[FEATURES]))


def radii(regions, samples, h):
    """Radius (m) of the fixed and adaptive 90% region for every sample."""
    fixed = np.full(len(samples), regions["fixed"][h])
    adaptive = regions["scale"][h] * difficulty(regions, samples, h)
    return fixed, adaptive


def evaluate(models, regions, samples, subsets):
    """Coverage and mean area of both regions, for each named subset mask."""
    err = learned_errors(models, samples)
    rows = []
    for h in HORIZONS_S:
        r_fixed, r_adapt = radii(regions, samples, h)
        for label, mask in subsets.items():
            ok = mask & ~np.isnan(err[h])
            if not ok.any():
                continue
            for method, r in (("fixed", r_fixed), ("adaptive", r_adapt)):
                rows.append({
                    "horizon_s": h, "subset": label, "method": method, "samples": int(ok.sum()),
                    "coverage": float(np.mean(err[h][ok] <= r[ok])),
                    "median_radius_m": float(np.median(r[ok])),
                    "mean_area_km2": float(np.mean(np.pi * r[ok] ** 2) / 1e6),
                })
    return pd.DataFrame(rows)


def turning(samples):
    return (samples["turn_rate_8"].abs() > TURN_RATE_RAD_S).to_numpy()