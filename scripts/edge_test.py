"""Step 12: does the edge node keep up, how much does it save, and does it
survive losing its link to the cloud?

Run the service as a constrained edge container first, e.g.
  docker run --rm --cpus 0.5 --memory 512m -e EDGE_MODEL_DIR=/app/models/edge -p 8003:8000 air-picture
then:
  python3 scripts/edge_test.py --url http://127.0.0.1:8003

Replays the busiest test hour as fast as the edge can take it and reports:
1. Latency per scan against the radar's 4 s scan budget.
2. Bandwidth: raw detections the radar would otherwise send to the cloud,
   vs the compact track report the edge sends instead.
3. A 60 s cloud outage in the middle: tracking carries on locally, track
   reports queue on the edge and are delivered in order when the link
   returns. Nothing is lost unless the outage outlasts the queue.
Without --url it runs the service in-process (handy for a quick check).
"""
import argparse
import json
import time

import numpy as np

from air_picture.edge import StoreAndForward
from air_picture.radar import RadarConfig, busiest_window, simulate
from air_picture.tracks import load_tracks

parser = argparse.ArgumentParser()
parser.add_argument("--url", help="base URL of the edge service (default: in-process)")
parser.add_argument("--minutes", type=float, default=30)
parser.add_argument("--outage-start-min", type=float, default=10)
parser.add_argument("--outage-s", type=float, default=60)
args = parser.parse_args()

if args.url:
    import httpx
    client = httpx.Client(base_url=args.url, timeout=30)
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
outage = (t0 + args.outage_start_min * 60, t0 + args.outage_start_min * 60 + args.outage_s)

# The "cloud": a list we append to, unreachable during the outage window.
cloud_received, clock = [], {"t": t0}


def send_to_cloud(report):
    if outage[0] <= clock["t"] < outage[1]:
        raise ConnectionError("link down")
    cloud_received.append(report)


link = StoreAndForward(send_to_cloud)
health = client.get("/health").json()
print(f"edge backend: {health.get('backend')}, models: {health.get('models')}")
client.post("/reset")
server_ms, raw_bytes, report_bytes, tracks_during_outage = [], [], [], []
for scan in range(int((t1 - t0) / radar.scan_period_s)):
    rows = by_scan.get(scan)
    scan_end = t0 + (scan + 1) * radar.scan_period_s
    clock["t"] = scan_end
    body = {"scan_end": scan_end, "detections": [] if rows is None else [
        {"time": r.time, "range_m": r.range_m, "bearing_deg": float(np.degrees(r.bearing_rad))}
        for r in rows.itertuples()]}
    resp = client.post("/scan", json=body)
    resp.raise_for_status()
    out = resp.json()
    server_ms.append(out["latency_ms"])
    raw_bytes.append(len(json.dumps(body)))
    # What the edge sends up: id, position, velocity, 30 s cone and flag per track.
    report = {"scan_end": scan_end, "status": out["status"], "tracks": [
        {"id": t["id"], "e": round(t["east_m"]), "n": round(t["north_m"]), "spd": round(t["speed_ms"], 1),
         "hdg": round(t["heading_deg"]), "r30": round(next((c["radius_m"] for c in t["cones"]
                                                           if c["horizon_s"] == 30), 0)),
         "flag": t["flag"]} for t in out["tracks"]]}
    report_bytes.append(len(json.dumps(report)))
    if outage[0] <= scan_end < outage[1]:
        tracks_during_outage.append(len(out["tracks"]))
    link.submit(report)
link.flush()

budget = radar.scan_period_s * 1000
in_order = all(a["scan_end"] < b["scan_end"] for a, b in zip(cloud_received, cloud_received[1:]))
print(f"\n1. Latency over {len(server_ms)} scans (server side): median {np.median(server_ms):.1f} ms, "
      f"p95 {np.percentile(server_ms, 95):.1f} ms, max {np.max(server_ms):.1f} ms "
      f"= {np.max(server_ms) / budget:.1%} of the {budget:.0f} ms scan budget")
print(f"2. Bandwidth: raw detections {np.mean(raw_bytes) / 1000:.2f} kB/scan "
      f"({np.mean(raw_bytes) * 8 / radar.scan_period_s / 1000:.1f} kbit/s) vs track report "
      f"{np.mean(report_bytes) / 1000:.2f} kB/scan ({np.mean(report_bytes) * 8 / radar.scan_period_s / 1000:.1f} kbit/s): "
      f"{1 - np.sum(report_bytes) / np.sum(raw_bytes):.0%} less to send")
print(f"3. {args.outage_s:.0f} s cloud outage: edge kept tracking "
      f"({np.mean(tracks_during_outage):.1f} tracks per scan during it); queue peaked at "
      f"{link.peak_queue} reports / {link.peak_bytes / 1000:.1f} kB; afterwards {link.sent} of "
      f"{len(report_bytes)} reports delivered, {link.dropped} dropped, in order: {in_order}")
