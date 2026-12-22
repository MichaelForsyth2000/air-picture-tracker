"""The Pages map replay (step 17): recorded from the real service, in lat/lon,
and with nothing that identifies an aircraft."""
import json

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from air_picture.data import KBTP_LAT, KBTP_LON, REPO_ROOT  # noqa: E402
from air_picture.edge import load_onnx_bundle  # noqa: E402
from air_picture.replay import record, to_latlon, with_injected_manoeuvre  # noqa: E402


def test_to_latlon_puts_the_radar_at_kbtp():
    lat, lon = to_latlon([0.0, 0.0], [0.0, 11_132.0])        # 11.1 km north is about 0.1 degrees
    assert np.isclose(lat[0], KBTP_LAT, atol=1e-5) and np.isclose(lon[0], KBTP_LON, atol=1e-5)
    assert np.isclose(lat[1] - KBTP_LAT, 0.1, atol=0.001)


def test_injected_manoeuvre_changes_only_that_aircraft(tracks):
    changed = with_injected_manoeuvre(tracks, 1, t_start=300)
    for tid in (2, 3):
        a = tracks[tracks["track"] == tid].sort_values("t")["east_m"].to_numpy()
        b = changed[changed["track"] == tid].sort_values("t")["east_m"].to_numpy()
        assert np.allclose(a, b)
    a = tracks[tracks["track"] == 1].sort_values("t")
    b = changed[changed["track"] == 1].sort_values("t")
    assert np.allclose(a["east_m"][:300], b["east_m"][:300])
    assert not np.allclose(a["east_m"][-100:], b["east_m"][-100:])


def test_record_makes_a_small_anonymous_replay(tracks):
    replay = record(tracks, 0, 3, load_onnx_bundle(REPO_ROOT / "models" / "edge"))
    scans = replay["scans"]
    assert len(scans) == 45 and replay["meta"]["backend"] == "onnx"
    last = scans[-1]
    assert last["status"] == "ok" and len(last["tracks"]) == 3 and len(last["truth"]) == 3
    assert sorted(a for a, _, _ in last["truth"]) == [1, 2, 3]        # renumbered aircraft
    for t in last["tracks"]:
        assert abs(t["lat"] - KBTP_LAT) < 0.4 and abs(t["lon"] - KBTP_LON) < 0.5
        assert t["cone30"][2] > 0
    text = json.dumps(replay)
    assert "icao" not in text and "tail" not in text
    assert len(text) < 60_000                                          # 3 minutes stays small


def test_page_loads_the_replay_file():
    page = (REPO_ROOT / "docs" / "index.html").read_text()
    assert 'fetch("replay/replay.json")' in page
    assert "simulated" in page and "CC BY 4.0" in page
