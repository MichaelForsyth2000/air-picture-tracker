"""Multi-target tracker, GOSPA scoring and track-to-track fusion (steps 5 and 13b)."""
from dataclasses import replace

import numpy as np

from air_picture.fusion import covariance_intersection, fuse_pictures, naive_fusion
from air_picture.multitarget import gospa, run_tracker, track_purity


def test_gospa_basic_cases():
    pts = [[0, 0], [1000, 0]]
    assert gospa(pts, pts)[0] == 0
    total, loc, missed, false = gospa(pts, [[0, 30]])                # one found 30 m off, one missed
    assert (missed, false) == (1, 0) and np.isclose(loc, 30)
    assert np.isclose(total, np.sqrt(30 ** 2 + 500 ** 2 / 2))
    total, _, missed, false = gospa([], [[0, 0]])                     # a false track
    assert (missed, false) == (0, 1) and np.isclose(total, 500 / np.sqrt(2))
    assert gospa([], [])[0] == 0


def test_tracker_finds_all_aircraft_through_clutter(tracks, radar):
    scores, tracker = run_tracker(tracks, 0, 600, radar, seed=0)
    settled = scores.iloc[10:]                                         # after the first 40 s
    assert (settled["n_true"] == 3).all()
    assert (settled["missed"] == 0).mean() > 0.9
    assert settled["false"].mean() < 0.2                               # clutter rarely becomes a track
    assert settled["localisation"].median() < 100
    purity = track_purity(tracker)
    assert purity and min(p["purity"] for p in purity) > 0.9


def test_tracker_degrades_gracefully_with_poor_detection(tracks, radar):
    good, _ = run_tracker(tracks, 0, 600, radar, seed=0)
    poor, _ = run_tracker(tracks, 0, 600, replace(radar, pd=0.6), seed=0)
    assert poor["gospa"].mean() > good["gospa"].mean()
    assert (poor.iloc[10:]["missed"] == 0).mean() > 0.5               # worse, but still tracking


def test_naive_fusion_of_equal_tracks_halves_the_covariance():
    x, P = naive_fusion(np.array([0.0, 0.0]), np.eye(2) * 100, np.array([10.0, 0.0]), np.eye(2) * 100)
    assert np.allclose(x, [5, 0]) and np.allclose(P, np.eye(2) * 50)


def test_covariance_intersection_is_never_more_confident_than_naive():
    rng = np.random.default_rng(0)
    for _ in range(20):
        A, B = rng.normal(size=(2, 2)), rng.normal(size=(2, 2))
        Pa, Pb = A @ A.T + np.eye(2), B @ B.T + np.eye(2)
        xa, xb = rng.normal(size=2), rng.normal(size=2)
        _, P_ci = covariance_intersection(xa, Pa, xb, Pb)
        _, P_nv = naive_fusion(xa, Pa, xb, Pb)
        assert np.trace(P_ci) >= np.trace(P_nv) - 1e-9
        assert np.trace(P_ci) <= min(np.trace(Pa), np.trace(Pb)) * 1.0001   # no worse than the best input


def test_fuse_pictures_matches_the_same_aircraft_only():
    P = np.eye(2) * 50.0 ** 2
    radar_a = [(np.array([0.0, 0.0]), P), (np.array([10_000.0, 0.0]), P)]
    radar_b = [(np.array([40.0, -30.0]), P), (np.array([-20_000.0, 5_000.0]), P)]
    fused = fuse_pictures([radar_a, radar_b])
    counts = sorted(n for _, _, n in fused)
    assert counts == [1, 1, 2]                                        # one shared, two seen by one radar
    shared = next(x for x, _, n in fused if n == 2)
    assert np.hypot(*shared) < 50
    assert fuse_pictures([]) == []