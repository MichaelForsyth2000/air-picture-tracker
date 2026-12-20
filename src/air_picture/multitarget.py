"""Multi-target tracker: gating, global nearest neighbour assignment, M-of-N
track management, and GOSPA scoring.

Each radar scan brings a mix of real detections (unlabelled, as far as the
tracker knows) and false alarms. For every scan the tracker:

1. Gates: for each track and detection, predicts the track to the
   detection's own time and keeps the pair only if the Mahalanobis distance
   is inside the 99% gate.
2. Assigns: solves the track-to-detection assignment that minimises the
   total cost (Hungarian algorithm, scipy's linear_sum_assignment). Each
   track takes at most one detection, each detection feeds at most one track.
3. Updates assigned tracks, counts misses on the rest.
4. Starts new tracks from leftover detections: a leftover becomes a "seed",
   and a seed that is followed by a plausible detection on the next scan
   becomes a tentative track. Tentative tracks are confirmed after 3 hits
   in their first 4 scans; tracks are dropped after too many misses.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from air_picture.filters import make_filter, polar_to_cartesian
from air_picture.radar import simulate, truth_at

GATE_CHI2_99 = 9.21          # 99% point of chi-square with 2 degrees of freedom
MAX_SPEED_MS = 250.0         # fastest aircraft we expect below 18,000 ft (jets reach ~200 m/s)
PREGATE_M = 3000.0           # cheap distance check before the Mahalanobis gate


@dataclass
class TrackerConfig:
    filter_name: str = "imm"
    q: float = 20.0                 # higher than the prediction-tuned q: association needs honest covariance
    confirm_hits: int = 3           # M of N: confirm after 3 hits ...
    confirm_window: int = 4         # ... within the first 4 scans
    max_misses_tentative: int = 2
    max_misses_confirmed: int = 3   # 3 scans = 12 s of coasting
    blind_margin_m: float = 500.0   # misses don't count while the track is predicted
    max_blind_scans: int = 10       # ... inside the radar's blind zone (+ margin), up to 40 s


@dataclass
class Track:
    id: int
    filt: object
    t: float                       # time of last update
    status: str = "tentative"
    scans_seen: int = 1
    hits: int = 2                  # the two detections that started it
    misses: int = 0
    blind_scans: int = 0
    labels: list = field(default_factory=list)   # true source of each detection (scoring only)
    history: list = field(default_factory=list)  # filtered positions, for plotting
    last_z: tuple = None           # last associated measurement (z, R), for the live service


class Tracker:
    def __init__(self, radar_config, config=TrackerConfig()):
        self.radar = radar_config
        self.cfg = config
        self.sigma_b = np.radians(radar_config.sigma_bearing_deg)
        self.tracks = []
        self.seeds = []            # leftover detections from the previous scan
        self.next_id = 0

    def _measure(self, row):
        return polar_to_cartesian(row.range_m, row.bearing_rad, self.radar.sigma_range_m, self.sigma_b)

    def step(self, scan_det, scan_end):
        """Process one scan of detections (a DataFrame slice) ending at time scan_end."""
        rows = list(scan_det.itertuples())
        meas = [self._measure(r) for r in rows]
        n_t, n_d = len(self.tracks), len(rows)

        # 1-2. Gate and assign
        cost = np.full((n_t, n_d), np.inf)
        for i, tr in enumerate(self.tracks):
            pos_now, _ = tr.filt.position()
            for j, (r, (z, R)) in enumerate(zip(rows, meas)):
                if np.hypot(*(z - pos_now)) > PREGATE_M:
                    continue
                p, P = tr.filt.predict_ahead(r.time - tr.t)
                S = P + R
                y = z - p
                d2 = float(y @ np.linalg.solve(S, y))
                if d2 < GATE_CHI2_99:
                    cost[i, j] = d2 + np.log(np.linalg.det(S))
        assigned_tracks, used = set(), set()
        if n_t and n_d:
            big = 1e9
            rr, cc = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
            for i, j in zip(rr, cc):
                if np.isfinite(cost[i, j]):
                    assigned_tracks.add(i)
                    used.add(j)
                    tr, r = self.tracks[i], rows[j]
                    tr.filt.predict(r.time - tr.t)
                    tr.filt.update(*meas[j])
                    tr.last_z = meas[j]
                    tr.t = r.time
                    tr.hits += 1
                    tr.misses = 0
                    tr.labels.append(getattr(r, "track", None))
                    tr.history.append(tr.filt.position()[0])

        # 3. Misses, confirmation, deletion
        keep = []
        for i, tr in enumerate(self.tracks):
            tr.scans_seen += 1
            if i not in assigned_tracks:
                # Over the antenna the radar can't see anything: coast without
                # counting a miss, for a limited time.
                p, _ = tr.filt.predict_ahead(scan_end - tr.t)
                in_blind_zone = np.hypot(*p) < self.radar.min_range_m + self.cfg.blind_margin_m
                if in_blind_zone and tr.blind_scans < self.cfg.max_blind_scans:
                    tr.blind_scans += 1
                else:
                    tr.misses += 1
            if tr.status == "tentative":
                if tr.hits >= self.cfg.confirm_hits and tr.scans_seen <= self.cfg.confirm_window + 1:
                    tr.status = "confirmed"
                elif tr.misses > self.cfg.max_misses_tentative or tr.scans_seen > self.cfg.confirm_window + 1:
                    continue
            elif tr.misses > self.cfg.max_misses_confirmed:
                continue
            keep.append(tr)
        self.tracks = keep

        # 4. New tracks from seed + leftover pairs
        leftovers = [(rows[j], meas[j]) for j in range(n_d) if j not in used]
        taken = set()
        for s_row, (z1, R1) in self.seeds:
            best, best_d = None, np.inf
            for k, (r, (z2, _)) in enumerate(leftovers):
                dt = r.time - s_row.time
                d = np.hypot(*(z2 - z1))
                if k not in taken and 0 < dt and d < MAX_SPEED_MS * dt + 3 * np.sqrt(np.trace(R1)) and d < best_d:
                    best, best_d = k, d
            if best is not None:
                taken.add(best)
                r, (z2, R2) = leftovers[best]
                f = make_filter(self.cfg.filter_name, self.cfg.q)
                f.init(z1, R1, z2, R2, r.time - s_row.time)
                labels = [getattr(s_row, "track", None), getattr(r, "track", None)]
                self.tracks.append(Track(self.next_id, f, r.time, labels=labels, history=[z1, z2]))
                self.next_id += 1
        self.seeds = [leftovers[k] for k in range(len(leftovers)) if k not in taken]

    def estimates(self, t, confirmed_only=True):
        """Positions of all (confirmed) tracks predicted to time t: list of (id, xy)."""
        out = []
        for tr in self.tracks:
            if confirmed_only and tr.status != "confirmed":
                continue
            p, _ = tr.filt.predict_ahead(t - tr.t)
            out.append((tr.id, p))
        return out


def gospa(truth_xy, est_xy, c=500.0, p=2):
    """GOSPA distance (alpha = 2) between two sets of 2D points.

    Returns (total, localisation, missed, false): total**p equals
    localisation**p + c**p/2 * (missed + false), and localisation is the
    error over matched pairs closer than c. Rahmathullah et al. (2017).
    """
    X, Y = np.asarray(truth_xy).reshape(-1, 2), np.asarray(est_xy).reshape(-1, 2)
    if len(X) and len(Y):
        D = np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=2)
        r, k = linear_sum_assignment(np.minimum(D, c) ** p)
        matched = D[r, k] < c
        loc = float(np.sum(D[r, k][matched] ** p))
        n_match = int(matched.sum())
    else:
        loc, n_match = 0.0, 0
    missed, false = len(X) - n_match, len(Y) - n_match
    total = (loc + c ** p / 2 * (missed + false)) ** (1 / p)
    return total, loc ** (1 / p), missed, false


def run_tracker(tracks, t_start, t_end, radar_config, tracker_config=TrackerConfig(), seed=0):
    """Simulate radar over a time window, run the tracker and score every scan.

    Returns (scores, tracker): scores has one row per scan with the GOSPA
    total and parts, the true and estimated number of aircraft.
    """
    det, _ = simulate(tracks, t_start, t_end, radar_config, seed=seed)
    tracker = Tracker(radar_config, tracker_config)
    window = tracks[(tracks["t"] >= t_start - 60) & (tracks["t"] <= t_end + 60)]
    groups = {tid: g for tid, g in window.groupby("track")}
    rows = []
    finished = []
    period = radar_config.scan_period_s
    by_scan = dict(tuple(det.groupby("scan")))
    for scan in range(int((t_end - t_start) / period)):
        scan_det = by_scan.get(scan, det.iloc[0:0])
        before = {tr.id: tr for tr in tracker.tracks}
        tracker.step(scan_det, t_start + (scan + 1) * period)
        after = {tr.id for tr in tracker.tracks}
        finished += [tr for tid, tr in before.items() if tid not in after]
        t_eval = t_start + (scan + 1) * period
        truth_xy = []
        for g in groups.values():
            e, n = truth_at(g, np.array([t_eval]))
            if not np.isnan(e[0]) and radar_config.min_range_m <= np.hypot(e[0], n[0]) <= radar_config.max_range_m:
                truth_xy.append([e[0], n[0]])
        # Score only estimates inside radar coverage, the same rule as truth.
        # Coasted tracks in the blind zone stay alive but aren't scored as false.
        est = [(tid, p) for tid, p in tracker.estimates(t_eval)
               if radar_config.min_range_m <= np.hypot(p[0], p[1]) <= radar_config.max_range_m]
        total, loc, missed, false = gospa(truth_xy, [p for _, p in est])
        rows.append({"scan": scan, "time": t_eval, "gospa": total, "localisation": loc,
                     "missed": missed, "false": false, "n_true": len(truth_xy), "n_tracks": len(est)})
    tracker.finished = finished + tracker.tracks
    return pd.DataFrame(rows), tracker


def track_purity(tracker, min_hits=5):
    """For each confirmed track: share of its detections from its main true aircraft."""
    out = []
    for tr in tracker.finished:
        if tr.status != "confirmed" or len(tr.labels) < min_hits:
            continue
        labels = ["clutter" if pd.isna(lab) else lab for lab in tr.labels]
        values, counts = np.unique(labels, return_counts=True)
        out.append({"id": tr.id, "hits": len(labels), "main_source": values[counts.argmax()],
                    "purity": counts.max() / len(labels)})
    return out
