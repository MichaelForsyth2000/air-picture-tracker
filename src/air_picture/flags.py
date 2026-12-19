"""Odd-manoeuvre flags: advisory alerts when an aircraft stops behaving as expected.

There are no labelled "odd manoeuvres" in ADS-B data, so the main flag is
built from surprise rather than a list of rules:

  h seconds ago the motion model predicted where this aircraft would be.
  If its tracked position now is far from that, something unexpected
  happened.

Every detector gives a score per check, and a flag needs CONSECUTIVE
checks over the threshold in a row. Thresholds are set on the
calibration week as quantiles of normal scores, then:

- false alarms are counted on clean TEST tracks (events per flight hour),
- detection rate and delay are measured by injecting synthetic
  manoeuvres into real TEST tracks, because only then do we know exactly
  when something odd started.

Sweeping the threshold gives an operating curve (detections vs false
alarms per hour), so the alert rate is a choice made with evidence, not
a hidden constant.

Baseline: a plain rule on turn rate. It's the kind of rule people write
first, and it fires on every steep turn in the airport circuit.

Flags are advisory: they say "look at this track", never what to do.
"""
import numpy as np
import pandas as pd

from air_picture.conformal import difficulty
from air_picture.motion import from_body, predict

CONSECUTIVE = 2


def surprise_distance(models, samples, h, scale=None):
    """Metres between each tracked position and the learned prediction made h s earlier.

    With scale (one value per sample), the distance is divided by the scale
    of the sample the prediction came from, e.g. its predicted difficulty.
    NaN when there is no prediction from about h s before (start of track).
    """
    bx, by = predict(models, samples, h)
    ex, ny = from_body(bx, by, samples["heading"].to_numpy())
    pred_e = samples["east"].to_numpy() + ex
    pred_n = samples["north"].to_numpy() + ny
    t_all = samples["time"].to_numpy()
    e_all, n_all = samples["east"].to_numpy(), samples["north"].to_numpy()
    score = np.full(len(samples), np.nan)
    for _, idx in samples.groupby("track").indices.items():
        t = t_all[idx]
        for j, i in enumerate(idx):
            k = np.argmin(np.abs(t - (t[j] - h)))      # prediction made closest to h s ago
            if k >= j or abs(t[k] - (t[j] - h)) > 6.0:
                continue
            src = idx[k]
            score[i] = np.hypot(e_all[i] - pred_e[src], n_all[i] - pred_n[src])
            if scale is not None:
                score[i] /= scale[src]
    return score


def detector_scores(models, samples, regions=None):
    """All detectors' scores, one column each (bigger = more unusual).

    With conformal regions from step 8, adds 'context' versions: surprise
    divided by how hard that moment was predicted to be, so a steep turn in
    the circuit (normal, hard to predict) counts for less than the same
    miss on a straight cross-country leg.
    """
    cols = {
        "surprise_10s": surprise_distance(models, samples, 10),
        "surprise_30s": surprise_distance(models, samples, 30),
        "turn_rate": np.degrees(samples["turn_rate_8"].abs().to_numpy()),
    }
    if regions is not None:
        for h in (10, 30):
            cols[f"context_{h}s"] = surprise_distance(models, samples, h,
                                                      scale=difficulty(regions, samples, h))
    return pd.DataFrame(cols, index=samples.index)


def consecutive(mask, samples, n=CONSECUTIVE):
    """True where mask has been true for n checks in a row within the same track."""
    out = np.zeros(len(mask), bool)
    for _, idx in samples.groupby("track").indices.items():
        run = 0
        for i in idx:
            run = run + 1 if mask[i] else 0
            out[i] = run >= n
    return out


def flags_for(score, threshold, samples):
    return consecutive(np.nan_to_num(score, nan=-np.inf) > threshold, samples)


def count_events(flag, samples):
    """A new event starts at a flagged check whose previous check wasn't flagged."""
    events = 0
    for _, idx in samples.groupby("track").indices.items():
        on = flag[idx]
        events += int(np.sum(on & ~np.r_[False, on[:-1]]))
    return events


def flight_hours(samples):
    return samples.groupby("track")["time"].agg(lambda t: t.max() - t.min()).sum() / 3600


# ---------- synthetic manoeuvres for measuring detection ----------

MANOEUVRES = {
    # name: (turn rate deg/s, total heading change deg, speed factor)
    "reversal": (6.0, 180.0, 1.0),
    "dogleg": (3.0, 90.0, 1.0),
    "slow_down": (0.0, 0.0, 0.5),
}


def inject(track, t_start, kind, rng):
    """Copy of an ADS-B track with a manoeuvre starting at t_start.

    Every step after t_start is rotated by a heading offset that grows at
    the given rate up to the total, and scaled by the speed factor, so the
    rest of the flight keeps its own small wiggles but goes somewhere else.
    """
    rate, total, speed = MANOEUVRES[kind]
    sign = rng.choice([-1.0, 1.0])
    g = track.sort_values("t").reset_index(drop=True).copy()
    t = g["t"].to_numpy()
    e, n = g["east_m"].to_numpy(), g["north_m"].to_numpy()
    de, dn = np.diff(e), np.diff(n)
    after = t[1:] > t_start
    ang = sign * np.radians(np.minimum(rate * (t[1:] - t_start), total)) * after
    scale = np.where(after, speed, 1.0)
    c, s = np.cos(ang), np.sin(ang)
    g["east_m"] = np.r_[e[0], e[0] + np.cumsum(scale * (c * de - s * dn))]
    g["north_m"] = np.r_[n[0], n[0] + np.cumsum(scale * (s * de + c * dn))]
    return g
