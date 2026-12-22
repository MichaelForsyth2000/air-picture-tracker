"""The live service (steps 11-13), end to end, with the ONNX edge models that are
committed in models/edge. Same code path the edge node and Azure run."""
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("onnxruntime")
from fastapi.testclient import TestClient  # noqa: E402

from air_picture import service  # noqa: E402
from air_picture.data import REPO_ROOT  # noqa: E402
from air_picture.radar import simulate  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service, "EDGE_MODEL_DIR", str(REPO_ROOT / "models" / "edge"))
    service._state.clear()
    with TestClient(service.app) as c:
        yield c
    service._state.clear()


def scans_from(tracks, radar, t_end=240, seed=0):
    det, _ = simulate(tracks, 0, t_end, radar, seed=seed)
    out = []
    for k in range(int(t_end / radar.scan_period_s)):
        rows = det[det["scan"] == k]
        out.append({"scan_end": (k + 1) * radar.scan_period_s, "detections": [
            {"time": float(r.time), "range_m": float(r.range_m), "bearing_deg": float(np.degrees(r.bearing_rad))}
            for r in rows.itertuples()]})
    return out


def test_health_reports_the_onnx_backend(client):
    info = client.get("/health").json()
    assert info["status"] == "ok" and info["backend"] == "onnx"


def test_picture_builds_up_with_cones_and_status(client, tracks, radar):
    assert client.get("/tracks").json() is None                       # nothing before the first scan
    for body in scans_from(tracks, radar):
        result = client.post("/scan", json=body).json()
    assert result["status"] == "ok" and result["reasons"] == []
    assert len(result["tracks"]) == 3
    for t in result["tracks"]:
        assert [c["horizon_s"] for c in t["cones"]] == [10, 30, 60]
        radii = [c["radius_m"] for c in t["cones"]]
        assert radii == sorted(radii) and radii[0] > 0               # cones widen with horizon
        assert 0 <= t["heading_deg"] < 360 and 30 < t["speed_ms"] < 80
    assert client.get("/tracks").json()["scan_end"] == result["scan_end"]
    one = result["tracks"][0]["id"]
    assert client.get(f"/tracks/{one}").json()["id"] == one
    assert client.get("/tracks/99999").status_code == 404
    audit = client.get("/audit", params={"last": 5}).json()
    assert len(audit) == 5 and audit[-1]["tracks"] == 3


def test_out_of_order_scan_is_refused(client):
    client.post("/scan", json={"scan_end": 100.0, "detections": []})
    assert client.post("/scan", json={"scan_end": 100.0, "detections": []}).status_code == 409


def test_bad_detection_is_rejected(client):
    bad = {"scan_end": 4.0, "detections": [{"time": 1.0, "range_m": -5, "bearing_deg": 10}]}
    assert client.post("/scan", json=bad).status_code == 422


def test_gap_and_clutter_storm_mark_the_picture_degraded(client, radar):
    client.post("/scan", json={"scan_end": 4.0, "detections": []})
    gap = client.post("/scan", json={"scan_end": 40.0, "detections": []}).json()
    assert gap["status"] == "degraded" and "gap" in gap["reasons"][0]
    rng = np.random.default_rng(0)
    storm = [{"time": 41.0 + i * 0.01, "range_m": float(rng.uniform(1000, 30000)),
              "bearing_deg": float(rng.uniform(0, 359))} for i in range(200)]
    result = client.post("/scan", json={"scan_end": 44.0, "detections": storm}).json()
    assert result["status"] == "degraded" and any("clutter storm" in r for r in result["reasons"])


def test_storm_is_still_reported_after_it_has_spawned_tentative_tracks(client):
    """Step 18 found that tentative tracks from a storm raised the storm limit until it hid itself."""
    rng = np.random.default_rng(1)
    for k in range(1, 6):
        storm = [{"time": (k - 1) * 4 + i * 0.02, "range_m": float(rng.uniform(1000, 30000)),
                  "bearing_deg": float(rng.uniform(0, 359))} for i in range(150)]
        result = client.post("/scan", json={"scan_end": k * 4.0, "detections": storm}).json()
        assert any("clutter storm" in r for r in result["reasons"]), k


def test_empty_scan_is_reported(client):
    result = client.post("/scan", json={"scan_end": 4.0, "detections": []}).json()
    assert result["status"] == "degraded" and "no detections" in result["reasons"][0]


def test_reset_forgets_tracks(client, tracks, radar):
    for body in scans_from(tracks, radar, t_end=80):
        client.post("/scan", json=body)
    client.post("/reset")
    assert client.get("/tracks").json() is None
    assert client.post("/scan", json={"scan_end": 1.0, "detections": []}).status_code == 200


def test_fuse_endpoint(client):
    cov = [2500.0, 0.0, 2500.0]
    body = {"reports": [
        {"radar": "A", "tracks": [{"east_m": 0, "north_m": 0, "cov_m2": cov}]},
        {"radar": "B", "tracks": [{"east_m": 30, "north_m": 10, "cov_m2": cov},
                                  {"east_m": 9000, "north_m": 0, "cov_m2": cov}]}]}
    out = client.post("/fuse", json=body).json()
    assert sorted(t["radars"] for t in out["tracks"]) == [1, 2]
    naive = client.post("/fuse", json=body | {"method": "naive"}).json()
    ci_var = next(t for t in out["tracks"] if t["radars"] == 2)["cov_m2"][0]
    nv_var = next(t for t in naive["tracks"] if t["radars"] == 2)["cov_m2"][0]
    assert nv_var <= ci_var                                          # naive is the more confident one
    assert client.post("/fuse", json=body | {"method": "magic"}).status_code == 422