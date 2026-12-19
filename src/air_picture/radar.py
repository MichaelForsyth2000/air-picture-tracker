"""Simulated airfield surveillance radar at KBTP, driven by real ADS-B tracks.

The real aircraft motion comes from ADS-B. The radar is simulated: a rotating
antenna at the airport sweeps once every scan period, and each time the beam
passes an aircraft it may (with probability pd) report a noisy range and
bearing. Each scan also adds false alarms (clutter) scattered over the area.

Everything is seeded, so a result can always be reproduced exactly.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RadarConfig:
    scan_period_s: float = 4.0       # one antenna rotation (typical airfield radar 4-5 s)
    sigma_range_m: float = 50.0      # 1-sigma range noise
    sigma_bearing_deg: float = 0.15  # 1-sigma bearing noise
    pd: float = 0.9                  # probability of detection per scan
    clutter_per_scan: float = 5.0    # mean number of false alarms per scan
    min_range_m: float = 500.0
    max_range_m: float = 40_000.0

    def as_dict(self):
        return asdict(self)


def truth_at(track, times):
    """Linearly interpolate one track's east/north at the given times.

    Times outside the track's span return NaN (no extrapolation).
    """
    t = track["t"].to_numpy()
    east = np.interp(times, t, track["east_m"].to_numpy(), left=np.nan, right=np.nan)
    north = np.interp(times, t, track["north_m"].to_numpy(), left=np.nan, right=np.nan)
    return east, north


def _bearing(east, north):
    """Bearing clockwise from north, in radians, 0 to 2*pi."""
    return np.mod(np.arctan2(east, north), 2 * np.pi)


def simulate(tracks, t_start, t_end, config=RadarConfig(), seed=0):
    """Simulate radar detections for all tracks between t_start and t_end.

    Returns (detections, truth):
      detections: one row per detection with scan, time, range_m, bearing_rad,
                  east_m, north_m (measured, converted to x/y), track (the true
                  track id, or None for clutter) and is_clutter.
      truth:      true east/north of every aircraft at its detection time in
                  every scan, detected or not (for scoring the tracker later).
    """
    rng = np.random.default_rng(seed)
    period = config.scan_period_s
    scan_starts = np.arange(t_start, t_end, period)
    scans = np.arange(len(scan_starts))
    sigma_b = np.radians(config.sigma_bearing_deg)

    truth_rows, det_rows = [], []
    active = tracks[(tracks["t"] <= t_end) & (tracks["t"] >= t_start - period)]
    for track_id, track in active.groupby("track"):
        # Position at the start of each scan gives the bearing, and the bearing
        # gives the moment the beam actually passes the aircraft.
        e0, n0 = truth_at(track, scan_starts)
        t_hit = scan_starts + _bearing(e0, n0) / (2 * np.pi) * period
        east, north = truth_at(track, t_hit)
        r = np.hypot(east, north)
        visible = ~np.isnan(east) & (r >= config.min_range_m) & (r <= config.max_range_m)
        if not visible.any():
            continue
        truth_rows.append(pd.DataFrame({
            "scan": scans[visible], "time": t_hit[visible], "track": track_id,
            "east_m": east[visible], "north_m": north[visible],
        }))

        detected = visible & (rng.random(len(scans)) < config.pd)
        n = detected.sum()
        r_meas = r[detected] + rng.normal(0, config.sigma_range_m, n)
        b_meas = _bearing(east[detected], north[detected]) + rng.normal(0, sigma_b, n)
        det_rows.append(pd.DataFrame({
            "scan": scans[detected], "time": t_hit[detected],
            "range_m": r_meas, "bearing_rad": np.mod(b_meas, 2 * np.pi),
            "track": track_id, "is_clutter": False,
        }))

    # Clutter: Poisson number per scan, spread uniformly over the covered area
    n_clutter = rng.poisson(config.clutter_per_scan, len(scans))
    scan_of = np.repeat(scans, n_clutter)
    total = n_clutter.sum()
    r_min2, r_max2 = config.min_range_m ** 2, config.max_range_m ** 2
    r_c = np.sqrt(rng.uniform(r_min2, r_max2, total))
    b_c = rng.uniform(0, 2 * np.pi, total)
    det_rows.append(pd.DataFrame({
        "scan": scan_of, "time": scan_starts[scan_of] + b_c / (2 * np.pi) * period,
        "range_m": r_c, "bearing_rad": b_c, "track": None, "is_clutter": True,
    }))

    det = pd.concat(det_rows, ignore_index=True)
    det["east_m"] = det["range_m"] * np.sin(det["bearing_rad"])
    det["north_m"] = det["range_m"] * np.cos(det["bearing_rad"])
    det = det.sort_values("time").reset_index(drop=True)

    cols = ["scan", "time", "track", "east_m", "north_m"]
    truth = (pd.concat(truth_rows, ignore_index=True) if truth_rows
             else pd.DataFrame(columns=cols))
    return det, truth.sort_values(["scan", "track"]).reset_index(drop=True)


def busiest_window(tracks, length_s=3600.0):
    """Start time of the hour (or other length) with the most aircraft airborne."""
    starts = np.arange(tracks["t"].min(), tracks["t"].max() - length_s, 300.0)
    counts = [tracks.loc[(tracks["t"] >= s) & (tracks["t"] < s + length_s), "track"].nunique()
              for s in starts]
    return float(starts[int(np.argmax(counts))])
