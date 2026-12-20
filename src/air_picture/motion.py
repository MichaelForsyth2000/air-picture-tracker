"""Learned motion model: predict where an aircraft will be 10, 30 and 60 s ahead.

The idea is residual learning on top of physics. A straight-line
(constant-velocity) extrapolation of the filtered track is the baseline,
and a gradient-boosted tree model learns the correction: how far real
aircraft end up from that straight line, given what they've been doing.

Everything is in the aircraft's own frame ("body frame"): x points along
its current velocity, y to its left. That way a left turn looks the same
whether the aircraft is heading north or west, so the model needs far
less data to learn it.

Only things a real tracker knows are used as inputs: the IMM-filtered
track history (no ADS-B truth). Truth is only used as the target.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from air_picture.filters import make_filter, polar_to_cartesian
from air_picture.radar import RadarConfig, simulate, truth_at

HORIZONS_S = (10, 30, 60)
LAGS_S = (4, 8, 16, 32)
SAMPLE_EVERY = 3          # use every 3rd update: neighbouring updates are near copies
IMM_Q = 0.5               # tuned in step 4 (best prediction error)
CV_Q = 2.0

FEATURES = (
    ["speed", "p_turn", "p_left", "track_age_s", "range_km"]
    + [f"turn_rate_{lag}" for lag in LAGS_S]
    + [f"accel_{lag}" for lag in LAGS_S]
    + [f"hist_x_{lag}" for lag in LAGS_S]
    + [f"hist_y_{lag}" for lag in LAGS_S]
)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def to_body(dx, dy, heading):
    """Rotate east/north offsets into the body frame (x along heading, y left)."""
    c, s = np.cos(heading), np.sin(heading)
    return c * dx + s * dy, -s * dx + c * dy


def from_body(bx, by, heading):
    c, s = np.cos(heading), np.sin(heading)
    return c * bx - s * by, s * bx + c * by


def history_features(mu, hist_t, hist_x, hist_v, t_first):
    """Model inputs at the newest point of one track's IMM history.

    mu: the IMM's current model probabilities [straight, left, right].
    hist_t, hist_x, hist_v: times, filtered positions and velocities so far.
    Returns a dict with the FEATURES plus time, position and heading, or
    None if the aircraft is too slow for its heading to mean anything.
    Used both for offline training and by the live service, so the model
    always sees inputs built the same way.
    """
    t = hist_t[-1]
    pos, vel = np.asarray(hist_x[-1]), np.asarray(hist_v[-1])
    speed = float(np.hypot(*vel))
    if speed < 15:              # hovering helicopters / bad starts: heading meaningless
        return None
    heading = float(np.arctan2(vel[1], vel[0]))
    row = {"time": t, "east": float(pos[0]), "north": float(pos[1]), "heading": heading, "speed": speed,
           "p_turn": float(mu[1] + mu[2]), "p_left": float(mu[1]),
           "track_age_s": t - t_first, "range_km": float(np.hypot(*pos)) / 1000}
    ht = np.asarray(hist_t)
    hx, hv = np.asarray(hist_x), np.asarray(hist_v)
    for lag in LAGS_S:
        if t - lag < ht[0]:
            for name in ("turn_rate", "accel", "hist_x", "hist_y"):
                row[f"{name}_{lag}"] = np.nan
            continue
        vx = np.interp(t - lag, ht, hv[:, 0])
        vy = np.interp(t - lag, ht, hv[:, 1])
        px = np.interp(t - lag, ht, hx[:, 0])
        py = np.interp(t - lag, ht, hx[:, 1])
        row[f"turn_rate_{lag}"] = wrap(heading - np.arctan2(vy, vx)) / lag
        row[f"accel_{lag}"] = (speed - np.hypot(vx, vy)) / lag
        row[f"hist_x_{lag}"], row[f"hist_y_{lag}"] = to_body(px - pos[0], py - pos[1], heading)
    return row


def track_samples(track, config=RadarConfig(), seed=0):
    """Run IMM and CV along one aircraft's radar detections (no clutter).

    Returns one row per sampled update: features from the IMM history,
    targets (true future offset in the body frame) and the CV and IMM
    baseline predictions, all relative to the current filtered position.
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

    imm, cv = make_filter("imm", IMM_Q), make_filter("cv", CV_Q)
    for f in (imm, cv):
        f.init(zs[0][0], zs[0][1], zs[1][0], zs[1][1], times[1] - times[0])

    hist_t, hist_x, hist_v = [], [], []
    rows = []
    for k in range(2, len(det)):
        dt = times[k] - times[k - 1]
        for f in (imm, cv):
            f.predict(dt)
            f.update(*zs[k])
        x, _ = imm._combine([m.x for m in imm.models], [m.P for m in imm.models])
        t = times[k]
        hist_t.append(t)
        hist_x.append(x[:2])
        hist_v.append(x[2:4])
        if k % SAMPLE_EVERY:
            continue

        row = history_features(imm.mu, hist_t, hist_x, hist_v, times[0])
        if row is None:
            continue
        pos, heading = np.array([row["east"], row["north"]]), row["heading"]

        for h in HORIZONS_S:
            te, tn = truth_at(track, np.array([t + h]))
            if np.isnan(te[0]):
                row[f"true_x_{h}"] = row[f"true_y_{h}"] = np.nan
            else:
                row[f"true_x_{h}"], row[f"true_y_{h}"] = to_body(te[0] - pos[0], tn[0] - pos[1], heading)
            for name, f in (("cv", cv), ("imm", imm)):
                p, _ = f.predict_ahead(h)
                row[f"{name}_x_{h}"], row[f"{name}_y_{h}"] = to_body(p[0] - pos[0], p[1] - pos[1], heading)
        rows.append(row)
    return pd.DataFrame(rows)


def build_samples(tracks, n_tracks=None, config=RadarConfig(), seed=0):
    """Samples from a random set of tracks (all of them if n_tracks is None)."""
    rng = np.random.default_rng(seed)
    ids = tracks["track"].unique()
    if n_tracks is not None and n_tracks < len(ids):
        ids = rng.choice(ids, size=n_tracks, replace=False)
    parts = []
    for i, tid in enumerate(ids):
        g = tracks[tracks["track"] == tid]
        s = track_samples(g, config, seed=seed + i)
        if len(s):
            parts.append(s.assign(track=tid, icao=g["icao"].iloc[0]))
    return pd.concat(parts, ignore_index=True)


def straight_line(samples, h):
    """Constant-velocity extrapolation of the IMM-filtered state, in the body frame."""
    return samples["speed"].to_numpy() * h, np.zeros(len(samples))


def fit(samples, seed=0):
    """One small tree model per horizon and axis, learning truth minus straight line."""
    models = {}
    X = samples[FEATURES]
    for h in HORIZONS_S:
        ok = samples[f"true_x_{h}"].notna()
        sx, sy = straight_line(samples, h)
        for axis, base in (("x", sx), ("y", sy)):
            target = samples[f"true_{axis}_{h}"].to_numpy() - base
            model = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                loss="absolute_error", random_state=seed)
            models[(h, axis)] = model.fit(X[ok], target[ok])
    return models


def predict(models, samples, h):
    """Learned prediction (body frame) at horizon h."""
    sx, sy = straight_line(samples, h)
    X = samples[FEATURES]
    return sx + models[(h, "x")].predict(X), sy + models[(h, "y")].predict(X)


def errors(models, samples):
    """Prediction error (m) of each method at each horizon, one row per sample."""
    out = pd.DataFrame({"track": samples["track"], "icao": samples["icao"]})
    for h in HORIZONS_S:
        tx, ty = samples[f"true_x_{h}"], samples[f"true_y_{h}"]
        for name in ("cv", "imm"):
            out[f"{name}_{h}"] = np.hypot(samples[f"{name}_x_{h}"] - tx, samples[f"{name}_y_{h}"] - ty)
        lx, ly = predict(models, samples, h)
        out[f"learned_{h}"] = np.hypot(lx - tx, ly - ty)
    return out


def summarise(err, label):
    rows = []
    for name in ("cv", "imm", "learned"):
        row = {"subset": label, "method": name}
        for h in HORIZONS_S:
            col = err[f"{name}_{h}"].dropna()
            row[f"median_{h}s_m"] = col.median()
            row[f"p90_{h}s_m"] = col.quantile(0.9)
        rows.append(row)
    return rows