"""Step 11: replay an hour of simulated radar through the service.

By default runs the service in-process (no server needed). With --url it
sends the scans over HTTP to a running service instead, e.g. the Docker
container:  python3 scripts/replay_scans.py --url http://127.0.0.1:8000

Prints latency percentiles, the service's status counts and the GOSPA of
the tracks it returned, so you can check it matches the offline tracker.
"""
import argparse
import time

import numpy as np

from air_picture.multitarget import gospa
from air_picture.radar import RadarConfig, busiest_window, simulate, truth_at
from air_picture.tracks import load_tracks

parser = argparse.ArgumentParser()
parser.add_argument("--url", help="base URL of a running service (default: in-process)")
parser.add_argument("--minutes", type=float, default=60)
args = parser.parse_args()

if args.url:
    import httpx
    client = httpx.Client(base_url=args.url, timeout=10)
else:
    from fastapi.testclient import TestClient
    from air_picture.service import app
    client = TestClient(app)

radar = RadarConfig()
test = load_tracks("test")
date = test.groupby("date")["track"].nunique().idxmax()
day = test[test["date"] == date]
t0 = busiest_window(day)
t1 = t0 + args.minutes * 60
det, _ = simulate(day, t0, t1, radar, seed=0)
by_scan = dict(tuple(det.groupby("scan")))
groups = [g for _, g in day.groupby("track")]

print(client.get("/health").json()["status"])
client.post("/reset")
latencies, server_ms, statuses, scores, flags = [], [], {}, [], 0
for scan in range(int((t1 - t0) / radar.scan_period_s)):
    rows = by_scan.get(scan)
    scan_end = t0 + (scan + 1) * radar.scan_period_s
    body = {"scan_end": scan_end, "detections": [] if rows is None else [
        {"time": r.time, "range_m": r.range_m, "bearing_deg": float(np.degrees(r.bearing_rad))}
        for r in rows.itertuples()]}
    start = time.perf_counter()
    resp = client.post("/scan", json=body)
    latencies.append((time.perf_counter() - start) * 1000)
    resp.raise_for_status()
    out = resp.json()
    server_ms.append(out["latency_ms"])
    statuses[out["status"]] = statuses.get(out["status"], 0) + 1
    flags += sum(t["flag"] for t in out["tracks"])
    truth = []
    for g in groups:
        e, n = truth_at(g, np.array([scan_end]))
        if not np.isnan(e[0]) and radar.min_range_m <= np.hypot(e[0], n[0]) <= radar.max_range_m:
            truth.append([e[0], n[0]])
    est = [[t["east_m"], t["north_m"]] for t in out["tracks"]
           if radar.min_range_m <= np.hypot(t["east_m"], t["north_m"]) <= radar.max_range_m]
    scores.append(gospa(truth, est)[0])

print(f"{len(latencies)} scans, {date} {t0 / 3600:.1f}-{t1 / 3600:.1f} h UTC")
print(f"round-trip latency ms: median {np.median(latencies):.1f}, p95 {np.percentile(latencies, 95):.1f}, "
      f"max {np.max(latencies):.1f} (server side median {np.median(server_ms):.1f})")
print(f"status counts: {statuses}; flagged track-scans: {flags}")
print(f"mean GOSPA of service output: {np.mean(scores):.0f} m")
print("last audit record:", client.get("/audit", params={"last": 1}).json())

