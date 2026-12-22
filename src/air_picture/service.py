"""Live tracking service: one radar scan in, the air picture out.

POST /scan   one scan of detections -> confirmed tracks, each with its
             10/30/60 s prediction cones and an advisory flag
GET  /health service status and which model bundle is loaded
GET  /audit  the last scans processed (inputs summary, outputs, timing)
GET  /tracks the current air picture (the latest scan's result)
GET  /tracks/{id}  one track
POST /fuse   cloud role: fuse several radars' track reports into one picture
POST /reset  forget all tracks (e.g. after the radar restarts)

One service instance = one radar. State (the tracks) lives in memory.

Responsible-AI behaviour built in:
- every response says whether the service is "ok" or "degraded", and why
  (gap in the scan sequence, clutter storm, an empty scan, inputs outside
  the radar's coverage), so a user knows when not to trust the picture;
- flags are advisory ("look at this track") and carry the reason;
- every scan is written to an audit log with timings;
- cones come from conformal calibration, so "90%" means what it says
  under the conditions it was calibrated for (see step 8).
"""
import os
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from air_picture.conformal import radii
from air_picture.filters import make_filter
from air_picture.motion import HORIZONS_S, IMM_Q, from_body, history_features, predict
from air_picture.multitarget import Tracker, TrackerConfig
from air_picture.radar import RadarConfig

BUNDLE_PATH = Path(os.environ.get("BUNDLE_PATH", Path(__file__).resolve().parents[2]
                                  / "models" / "service_bundle.joblib"))
EDGE_MODEL_DIR = os.environ.get("EDGE_MODEL_DIR")   # set on an edge node: use the ONNX models
FLAG_HORIZON_S = 30
FLAG_CHECK_EVERY_S = 12.0     # same spacing as the offline checks in step 9
FLAG_CONSECUTIVE = 2
HISTORY_KEEP_S = 60.0
AUDIT_KEEP = 500


# ---------- request and response shapes ----------

class Detection(BaseModel):
    time: float = Field(description="seconds (any fixed origin, e.g. since midnight UTC)")
    range_m: float = Field(gt=0, description="slant range from the radar, metres")
    bearing_deg: float = Field(ge=0, lt=360, description="clockwise from north, degrees")


class Scan(BaseModel):
    scan_end: float = Field(description="time the antenna finished this rotation, seconds")
    detections: list[Detection] = Field(default_factory=list)


class Cone(BaseModel):
    horizon_s: int
    east_m: float
    north_m: float
    radius_m: float


class TrackOut(BaseModel):
    id: int
    east_m: float
    north_m: float
    speed_ms: float
    heading_deg: float
    cov_m2: list[float] = Field(description="position covariance [east-east, east-north, north-north], m^2")
    cones: list[Cone]
    flag: bool
    flag_reason: str | None = None


class ReportTrack(BaseModel):
    east_m: float
    north_m: float
    cov_m2: list[float] = Field(min_length=3, max_length=3)


class RadarReport(BaseModel):
    radar: str
    tracks: list[ReportTrack]


class FuseRequest(BaseModel):
    reports: list[RadarReport] = Field(description="each radar's tracks, in the shared east/north frame, "
                                                   "all predicted to the same time")
    method: str = Field("ci", pattern="^(ci|naive)$")


class ScanResult(BaseModel):
    scan_end: float
    status: str
    reasons: list[str]
    latency_ms: float
    tracks: list[TrackOut]


# ---------- the service ----------

class AirPicture:
    """Tracker + motion model + cones + flags, fed one scan at a time."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.radar = RadarConfig(**bundle["radar"])
        self.reset()

    def reset(self):
        self.tracker = Tracker(self.radar, TrackerConfig())
        self.shadow = {}          # track id -> per-track state for the motion model
        self.last_scan_end = None
        self.audit = deque(maxlen=AUDIT_KEEP)
        self.last_result = None   # the latest ScanResult, for GET /tracks

    def _health_reasons(self, scan, frame):
        reasons = []
        period = self.radar.scan_period_s
        if self.last_scan_end is not None:
            gap = scan.scan_end - self.last_scan_end
            if gap <= 0:
                raise HTTPException(409, f"scan_end {scan.scan_end} is not after the last scan "
                                         f"({self.last_scan_end}); send scans in order or POST /reset")
            if gap > 2.5 * period:
                reasons.append(f"gap of {gap:.0f} s since last scan: tracks may have been dropped")
        # Count confirmed tracks only: a storm spawns many tentative tracks, and counting
        # those raised the limit until the storm hid itself (found by step 18's robustness test).
        confirmed = sum(tr.status == "confirmed" for tr in self.tracker.tracks)
        if len(frame) > 3 * self.radar.clutter_per_scan + 4 * max(confirmed, 5):
            reasons.append(f"{len(frame)} detections in one scan: possible clutter storm or jamming, "
                           "expect false tracks")
        # A real radar always sees some clutter, so a completely empty scan is suspicious:
        # the radar may be blinded, and aircraft that vanish are not necessarily gone.
        if len(frame) == 0 and self.radar.clutter_per_scan >= 3:
            reasons.append("no detections at all in this scan: the radar may be blinded or jammed, "
                           "missing aircraft are not necessarily gone")
        if len(frame):
            outside = (frame["range_m"] > self.radar.max_range_m).mean()
            if outside > 0.2:
                reasons.append(f"{outside:.0%} of detections beyond {self.radar.max_range_m / 1000:.0f} km: "
                               "outside the range the models were calibrated for")
        return reasons

    def _update_shadow(self, tr):
        """Keep a low-noise IMM per track (as in training) and its recent history."""
        st = self.shadow.get(tr.id)
        if st is None:
            imm = make_filter("imm", IMM_Q)
            for m, src in zip(imm.models, tr.filt.models):
                m.x, m.P = src.x.copy(), src.P.copy()
            st = self.shadow[tr.id] = {"imm": imm, "t": tr.t, "t_first": tr.t, "hist_t": [],
                                       "hist_x": [], "hist_v": [], "preds": [], "last_check": -np.inf,
                                       "surprise_run": 0, "flag": False, "flag_reason": None}
        elif tr.t > st["t"] and tr.last_z is not None:
            st["imm"].predict(tr.t - st["t"])
            st["imm"].update(*tr.last_z)
            st["t"] = tr.t
        else:
            return st
        x, _ = st["imm"]._combine([m.x for m in st["imm"].models], [m.P for m in st["imm"].models])
        st["hist_t"].append(tr.t)
        st["hist_x"].append(x[:2])
        st["hist_v"].append(x[2:4])
        while st["hist_t"][0] < tr.t - HISTORY_KEEP_S:
            for key in ("hist_t", "hist_x", "hist_v"):
                st[key].pop(0)
        return st

    def _check_flag(self, st, feats):
        """Advisory flag: tracked position far from where the model put it 30 s ago."""
        t = feats["time"]
        if t - st["last_check"] < FLAG_CHECK_EVERY_S:
            return
        st["last_check"] = t
        old = [p for p in st["preds"] if abs(t - p[0] - FLAG_HORIZON_S) <= 6.0]
        if old:
            _, pe, pn = min(old, key=lambda p: abs(t - p[0] - FLAG_HORIZON_S))
            miss = float(np.hypot(feats["east"] - pe, feats["north"] - pn))
            st["surprise_run"] = st["surprise_run"] + 1 if miss > self.bundle["flag_threshold_m"] else 0
            st["flag"] = st["surprise_run"] >= FLAG_CONSECUTIVE
            st["flag_reason"] = (f"{miss:.0f} m from where it was predicted {FLAG_HORIZON_S} s ago "
                                 "(unusual for this airspace)") if st["flag"] else None
        st["preds"] = [p for p in st["preds"] if p[0] > t - FLAG_HORIZON_S - 10]

    def step(self, scan):
        start = time.perf_counter()
        b = np.radians([d.bearing_deg for d in scan.detections])
        frame = pd.DataFrame({"time": [d.time for d in scan.detections],
                              "range_m": [d.range_m for d in scan.detections],
                              "bearing_rad": b})
        reasons = self._health_reasons(scan, frame)
        self.tracker.step(frame.sort_values("time") if len(frame) else frame, scan.scan_end)
        self.last_scan_end = scan.scan_end

        alive = {tr.id for tr in self.tracker.tracks}
        self.shadow = {k: v for k, v in self.shadow.items() if k in alive}
        # Build every confirmed track's features first, then call each model once
        # for all tracks together (much faster than once per track).
        live, feats = [], []
        for tr in self.tracker.tracks:
            st = self._update_shadow(tr)
            if tr.status != "confirmed" or not st["hist_t"]:
                continue
            live.append((tr, st))
            feats.append(history_features(st["imm"].mu, st["hist_t"], st["hist_x"], st["hist_v"],
                                          st["t_first"]))
        rows = [f for f in feats if f is not None]
        table = pd.DataFrame(rows)
        cones_by_row = [[] for _ in rows]
        for h in HORIZONS_S if rows else []:
            bx, by = predict(self.bundle["models"], table, h)
            ex, ny = from_body(bx, by, table["heading"].to_numpy())
            _, r_adapt = radii(self.bundle["regions"], table, h)
            for k, f in enumerate(rows):
                cones_by_row[k].append(Cone(horizon_s=h, east_m=f["east"] + float(ex[k]),
                                            north_m=f["north"] + float(ny[k]), radius_m=float(r_adapt[k])))

        out, k = [], 0
        for (tr, st), f in zip(live, feats):
            cones = []
            if f is not None:
                cones = cones_by_row[k]
                k += 1
                flag_cone = next(c for c in cones if c.horizon_s == FLAG_HORIZON_S)
                if not st["preds"] or st["preds"][-1][0] < f["time"]:
                    st["preds"].append((f["time"], flag_cone.east_m, flag_cone.north_m))
                self._check_flag(st, f)
            p, P = tr.filt.predict_ahead(scan.scan_end - tr.t)
            v = tr.filt._combine([m.x for m in tr.filt.models], [m.P for m in tr.filt.models])[0][2:4]
            out.append(TrackOut(id=tr.id, east_m=float(p[0]), north_m=float(p[1]),
                                speed_ms=float(np.hypot(*v)),
                                heading_deg=float(np.degrees(np.arctan2(v[0], v[1])) % 360),
                                cov_m2=[float(P[0, 0]), float(P[0, 1]), float(P[1, 1])], cones=cones, flag=st["flag"], flag_reason=st["flag_reason"]))
        latency = (time.perf_counter() - start) * 1000
        if latency > 0.5 * self.radar.scan_period_s * 1000:
            reasons.append(f"processing took {latency:.0f} ms, over half the scan period")
        result = ScanResult(scan_end=scan.scan_end, status="degraded" if reasons else "ok",
                            reasons=reasons, latency_ms=latency, tracks=out)
        self.audit.append({"scan_end": scan.scan_end, "detections": len(frame), "tracks": len(out),
                           "flags": sum(t.flag for t in out), "status": result.status,
                           "reasons": reasons, "latency_ms": round(latency, 2)})
        self.last_result = result
        return result


app = FastAPI(title="Air picture tracker",
              description="Simulated-radar multi-target tracker with learned motion model, "
                          "conformal prediction cones and advisory flags. Surveillance only.")
_state = {}


def model_source():
    return Path(EDGE_MODEL_DIR) / "edge_meta.json" if EDGE_MODEL_DIR else BUNDLE_PATH


def picture():
    if "picture" not in _state:
        if not model_source().exists():
            raise HTTPException(503, f"models not found at {model_source()}; run "
                                     "scripts/export_service_bundle.py (and export_onnx.py for edge)")
        if EDGE_MODEL_DIR:
            from air_picture.edge import load_onnx_bundle
            bundle = load_onnx_bundle(EDGE_MODEL_DIR)
        else:
            bundle = joblib.load(BUNDLE_PATH) | {"backend": "scikit-learn"}
        _state["picture"] = AirPicture(bundle)
    return _state["picture"]


@app.get("/health")
def health():
    ok = model_source().exists()
    info = {"status": "ok" if ok else "no models", "models": str(model_source())}
    if ok:
        pic = picture()
        info |= {"backend": pic.bundle["backend"], "bundle_created": pic.bundle["created"],
                 "trained_on": pic.bundle["trained_on"], "radar": pic.bundle["radar"],
                 "live_tracks": len(pic.tracker.tracks)}
    return info


@app.post("/scan", response_model=ScanResult)
def scan(body: Scan):
    return picture().step(body)


@app.get("/audit")
def audit(last: int = 50):
    return list(picture().audit)[-last:]


@app.get("/tracks", response_model=ScanResult | None)
def tracks():
    """The current picture: the result of the latest scan (null before the first scan)."""
    return picture().last_result


@app.get("/tracks/{track_id}", response_model=TrackOut)
def track(track_id: int):
    last = picture().last_result
    match = [t for t in (last.tracks if last else []) if t.id == track_id]
    if not match:
        raise HTTPException(404, f"no confirmed track {track_id} in the latest scan")
    return match[0]


@app.post("/fuse")
def fuse(body: FuseRequest):
    """Stateless track-to-track fusion (covariance intersection by default)."""
    from air_picture.fusion import fuse_pictures
    pictures = [[(np.array([t.east_m, t.north_m]),
                  np.array([[t.cov_m2[0], t.cov_m2[1]], [t.cov_m2[1], t.cov_m2[2]]])) for t in r.tracks]
                for r in body.reports]
    fused = fuse_pictures(pictures, body.method)
    return {"method": body.method, "radars": [r.radar for r in body.reports], "tracks": [
        {"east_m": float(x[0]), "north_m": float(x[1]),
         "cov_m2": [float(P[0, 0]), float(P[0, 1]), float(P[1, 1])], "radars": n} for x, P, n in fused]}


@app.post("/reset")
def reset():
    picture().reset()
    return {"status": "reset"}
