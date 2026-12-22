"""Step 18: robustness tests for the assurance pack.

    python3 scripts/run_robustness.py              # -> results/robustness.csv
    python3 scripts/run_robustness.py --out robustness_before_fix.csv

Runs the live service (the ONNX edge models, exactly as deployed) over
10 minutes of the busiest test hour, once per scenario. Each fault runs
from minute 4 to minute 5, except the ghost, which runs from minute 4 to the end:

  baseline       nothing wrong
  dropout        no scans arrive for 60 s (radar or link down)
  blank          scans keep arriving but are empty for 60 s (radar blinded)
  clutter storm  150 extra false plots per scan for 60 s (jamming or weather)
  ghost          a false target that moves like an aircraft (60 m/s, straight),
                 e.g. a radar ghost or a spoofed target
  out of order   one old scan is sent again after minute 4

For each one it records what the service told the user (did the status go to
"degraded", and why), how much worse the picture got (GOSPA, false tracks),
and how long it took to recover. The point is to check the hazard log's
claims against the running system, including the faults it can NOT see.
"""
import argparse
import re

import numpy as np
import pandas as pd
from fastapi import HTTPException

from air_picture.data import REPO_ROOT
from air_picture.edge import load_onnx_bundle
from air_picture.multitarget import gospa
from air_picture.radar import RadarConfig, busiest_window, simulate, truth_at
from air_picture.service import AirPicture, Detection, Scan
from air_picture.tracks import load_tracks

parser = argparse.ArgumentParser()
parser.add_argument("--minutes", type=float, default=10)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="robustness.csv", help="file name in results/")
args = parser.parse_args()

FAULT_START_S, FAULT_END_S = 240.0, 300.0
STORM_PLOTS = 150
GHOST_SPEED_MS, GHOST_START = 60.0, (15_000.0, 5_000.0)    # starts 15 km east, 5 km north, flies west
FALSE_TRACK_M = 1_000.0       # a track this far from every aircraft (and the ghost) counts as false

radar = RadarConfig()
period = radar.scan_period_s
bundle = load_onnx_bundle(REPO_ROOT / "models" / "edge")
test = load_tracks("test")
date = test.groupby("date")["track"].nunique().idxmax()
day = test[test["date"] == date]
t0 = busiest_window(day, args.minutes * 60)
t1 = t0 + args.minutes * 60
n_scans = int(args.minutes * 60 / period)
det, _ = simulate(day, t0, t1, radar, seed=args.seed)
groups = [g for _, g in day[(day["t"] >= t0 - 60) & (day["t"] <= t1 + 60)].groupby("track")]
rng = np.random.default_rng(args.seed + 1)


def scan_end(k):
    return t0 + (k + 1) * period


def truth(k):
    """True aircraft positions inside radar coverage at the end of scan k."""
    pts = []
    for g in groups:
        e, n = truth_at(g, np.array([scan_end(k)]))
        if not np.isnan(e[0]) and radar.min_range_m <= np.hypot(e[0], n[0]) <= radar.max_range_m:
            pts.append([e[0], n[0]])
    return np.array(pts).reshape(-1, 2)


def ghost_at(t):
    s = t - (t0 + FAULT_START_S)
    return GHOST_START[0] - GHOST_SPEED_MS * s, GHOST_START[1]


def storm_plots(k):
    start = scan_end(k) - period
    r = np.sqrt(rng.uniform(radar.min_range_m ** 2, radar.max_range_m ** 2, STORM_PLOTS))
    b = rng.uniform(0, 2 * np.pi, STORM_PLOTS)
    return pd.DataFrame({"time": start + b / (2 * np.pi) * period, "range_m": r, "bearing_rad": b})


def ghost_plot(k):
    """One noisy detection of the ghost (with the radar's own Pd and noise), or none."""
    start = scan_end(k) - period
    e, n = ghost_at(start)
    b = np.mod(np.arctan2(e, n), 2 * np.pi)
    if rng.random() > radar.pd:
        return pd.DataFrame(columns=["time", "range_m", "bearing_rad"])
    return pd.DataFrame({"time": [start + b / (2 * np.pi) * period],
                         "range_m": [np.hypot(e, n) + rng.normal(0, radar.sigma_range_m)],
                         "bearing_rad": [np.mod(b + rng.normal(0, np.radians(radar.sigma_bearing_deg)), 2 * np.pi)]})


def to_scan(k, frame):
    dets = [Detection(time=float(r.time), range_m=float(r.range_m), bearing_deg=float(np.degrees(r.bearing_rad)))
            for r in frame.sort_values("time").itertuples()]
    return Scan(scan_end=scan_end(k), detections=dets)


TRUTH = [truth(k) for k in range(n_scans)]
BY_SCAN = {k: g[["time", "range_m", "bearing_rad"]] for k, g in det.groupby("scan")}


def run(scenario):
    service = AirPicture(bundle)
    rows, ghost_seen_s, ghost_flags, rejected = [], None, 0, None
    for k in range(n_scans):
        t = (k + 1) * period
        in_fault = FAULT_START_S < t <= FAULT_END_S
        frame = BY_SCAN.get(k, pd.DataFrame(columns=["time", "range_m", "bearing_rad"]))
        if scenario == "dropout" and in_fault:
            continue                                   # nothing arrives at all
        if scenario == "blank" and in_fault:
            frame = frame.iloc[0:0]
        if scenario == "clutter storm" and in_fault:
            frame = pd.concat([frame, storm_plots(k)], ignore_index=True)
        if scenario == "ghost" and t > FAULT_START_S:
            frame = pd.concat([frame, ghost_plot(k)], ignore_index=True)
        out = service.step(to_scan(k, frame))
        if scenario == "out of order" and rejected is None and t > FAULT_START_S:
            try:
                service.step(to_scan(k - 1, frame))
                rejected = False
            except HTTPException as e:
                rejected = e.status_code == 409

        est = np.array([[tr.east_m, tr.north_m] for tr in out.tracks]).reshape(-1, 2)
        total, _, missed, _ = gospa(TRUTH[k], est)
        known = TRUTH[k]
        if scenario == "ghost" and t > FAULT_START_S:
            g = np.array([ghost_at(scan_end(k))])
            on_ghost = [tr for tr in out.tracks if np.hypot(tr.east_m - g[0, 0], tr.north_m - g[0, 1]) < 500]
            if on_ghost and ghost_seen_s is None:
                ghost_seen_s = t - FAULT_START_S
            ghost_flags += any(tr.flag for tr in on_ghost)
            known = np.vstack([known, g])
        far = [np.min(np.hypot(*(known - p).T)) > FALSE_TRACK_M if len(known) else True for p in est]
        rows.append({"t": t, "status": out.status, "reasons": out.reasons, "gospa": total,
                     "matched": len(TRUTH[k]) - missed, "false_tracks": int(np.sum(far)),
                     "flags": sum(tr.flag for tr in out.tracks)})
    return pd.DataFrame(rows), ghost_seen_s, ghost_flags, rejected


def short(reason):
    """'158 detections in one scan: possible...' -> 'N detections in one scan'."""
    return re.sub(r"\d+", "N", reason.split(":")[0].split(" since")[0])


base, *_ = run("baseline")
results = []
for scenario in ["baseline", "dropout", "blank", "clutter storm", "ghost", "out of order"]:
    r, ghost_seen_s, ghost_flags, rejected = run(scenario)
    fault = r[(r["t"] > FAULT_START_S) & (r["t"] <= FAULT_END_S + period)]   # + first scan after
    after = r[(r["t"] > FAULT_END_S) & (r["t"] <= FAULT_END_S + 120)]
    # Recovery: first time after the fault that as many aircraft are tracked as in the baseline run
    # at the same moment, and it stays that way for 3 scans in a row.
    both = r.merge(base[["t", "matched"]], on="t", suffixes=("", "_base"))
    ok = (both["matched"] >= both["matched_base"]) & (both["t"] > FAULT_END_S)
    run3 = ok & ok.shift(-1, fill_value=False) & ok.shift(-2, fill_value=False)
    recovery = float(both.loc[run3, "t"].iloc[0] - FAULT_END_S) if run3.any() else np.nan
    reasons = sorted({short(x) for xs in fault["reasons"] for x in xs})
    results.append({
        "scenario": scenario,
        "fault_scans_degraded": f"{(fault['status'] == 'degraded').sum()}/{len(fault)}",
        "reasons": "; ".join(reasons) or "none",
        "gospa_fault_m": round(fault["gospa"].mean(), 1),
        "gospa_after_m": round(after["gospa"].mean(), 1),
        "gospa_baseline_m": round(base[(base["t"] > FAULT_START_S)
                                       & (base["t"] <= FAULT_END_S + 120)]["gospa"].mean(), 1),
        "false_tracks_per_scan": round(r[r["t"] > FAULT_START_S]["false_tracks"].mean(), 2),
        "recovery_s": recovery,
        "degraded_outside_fault": int((r[(r["t"] <= FAULT_START_S) | (r["t"] > FAULT_END_S + period)]["status"]
                                       == "degraded").sum()),
        "flags": int(r["flags"].sum()),
        "ghost_confirmed_after_s": ghost_seen_s,
        "ghost_flagged_scans": ghost_flags if scenario == "ghost" else None,
        "old_scan_rejected": rejected,
    })
    print(f"{scenario:14s} degraded {results[-1]['fault_scans_degraded']:6s} ({results[-1]['reasons']}), "
          f"GOSPA fault/after {results[-1]['gospa_fault_m']}/{results[-1]['gospa_after_m']} m, "
          f"false tracks/scan {results[-1]['false_tracks_per_scan']}, recovery {recovery} s")

out = pd.DataFrame(results)
(REPO_ROOT / "results").mkdir(exist_ok=True)
out.to_csv(REPO_ROOT / "results" / args.out, index=False)
print(f"{date}, {t0 / 3600:.2f}-{t1 / 3600:.2f} h UTC, fault from minute {FAULT_START_S / 60:.0f} to "
      f"{FAULT_END_S / 60:.0f}")
print(out[["scenario", "ghost_confirmed_after_s", "ghost_flagged_scans", "old_scan_rejected",
           "degraded_outside_fault"]].to_string(index=False))
