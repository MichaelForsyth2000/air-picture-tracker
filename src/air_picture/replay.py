"""Recording a replay of the live service for the GitHub Pages map (step 17).

The service runs exactly as it does on the edge node (ONNX models from
models/edge), fed with simulated radar scans built from real ADS-B tracks.
Every scan's inputs and outputs are recorded and converted to latitude and
longitude, so a static web page can play them back on a map with no server.

What goes in the file:
- plots: every radar detection in the scan (real and clutter, flagged so
  the page can show them differently, since only the simulator knows)
- tracks: the service's confirmed tracks, 30 s prediction cone, advisory flag
- truth: where the aircraft really were (ADS-B), to judge the tracker by eye
- status and reasons, as the service reported them

Privacy: aircraft are numbered 1, 2, 3 ... in the file. No ICAO address,
tail number or date-specific identifier is published, even though the
TrajAir data is public.
"""
from dataclasses import asdict

import numpy as np
import pandas as pd
import pymap3d

from air_picture.data import KBTP_ELEV_M, KBTP_LAT, KBTP_LON
from air_picture.flags import inject
from air_picture.radar import RadarConfig, simulate, truth_at
from air_picture.service import AirPicture, Detection, Scan

DECIMALS = 5          # about 1 m in latitude/longitude


def to_latlon(east, north):
    lat, lon, _ = pymap3d.enu2geodetic(np.asarray(east, float), np.asarray(north, float), 0.0,
                                       KBTP_LAT, KBTP_LON, KBTP_ELEV_M)
    return np.round(lat, DECIMALS), np.round(lon, DECIMALS)


def with_injected_manoeuvre(day, track_id, t_start, kind="reversal", seed=0):
    """The day's tracks with one aircraft's path changed by flags.inject (step 9)."""
    rng = np.random.default_rng(seed)
    changed = inject(day[day["track"] == track_id], t_start, kind, rng)
    return pd.concat([day[day["track"] != track_id], changed], ignore_index=True)


def record(day, t0, minutes, bundle, radar=RadarConfig(), seed=0):
    """Run the service over one window and return the replay as a dict ready for JSON."""
    t1 = t0 + minutes * 60
    det, _ = simulate(day, t0, t1, radar, seed=seed)
    by_scan = dict(tuple(det.groupby("scan")))
    window = day[(day["t"] >= t0 - 60) & (day["t"] <= t1 + 60)]
    groups = {tid: g for tid, g in window.groupby("track")}
    number = {tid: k + 1 for k, tid in enumerate(sorted(groups))}   # anonymous aircraft numbers
    service = AirPicture(bundle)
    scans, flags = [], 0
    for k in range(int((t1 - t0) / radar.scan_period_s)):
        rows = by_scan.get(k)
        scan_end = t0 + (k + 1) * radar.scan_period_s
        dets = [] if rows is None else [
            Detection(time=float(r.time), range_m=float(r.range_m), bearing_deg=float(np.degrees(r.bearing_rad)))
            for r in rows.itertuples()]
        out = service.step(Scan(scan_end=scan_end, detections=dets))

        plots = []
        if rows is not None:
            lat, lon = to_latlon(rows["east_m"], rows["north_m"])
            plots = [[a, b, int(c)] for a, b, c in zip(lat, lon, rows["is_clutter"])]
        tracks = []
        for t in out.tracks:
            lat, lon = to_latlon([t.east_m], [t.north_m])
            cone = next((c for c in t.cones if c.horizon_s == 30), None)
            c_lat, c_lon = to_latlon([cone.east_m], [cone.north_m]) if cone else ([None], [None])
            tracks.append({"id": t.id, "lat": lat[0], "lon": lon[0], "speed_ms": round(t.speed_ms, 1),
                           "heading_deg": round(t.heading_deg), "cone30": [c_lat[0], c_lon[0],
                                                                          round(cone.radius_m) if cone else None],
                           "flag": t.flag, "flag_reason": t.flag_reason})
            flags += t.flag
        truth = []
        for tid, g in groups.items():
            e, n = truth_at(g, np.array([scan_end]))
            if not np.isnan(e[0]) and radar.min_range_m <= np.hypot(e[0], n[0]) <= radar.max_range_m:
                lat, lon = to_latlon(e, n)
                truth.append([number[tid], lat[0], lon[0]])
        scans.append({"t": round(scan_end - t0, 1), "status": out.status, "reasons": out.reasons,
                      "latency_ms": round(out.latency_ms, 1), "plots": plots, "tracks": tracks, "truth": truth})
    meta = {"radar_lat": KBTP_LAT, "radar_lon": KBTP_LON, "radar": asdict(radar), "minutes": minutes,
            "start_utc_s": round(t0), "backend": bundle.get("backend"), "flagged_track_scans": flags}
    return {"meta": meta, "scans": scans}

