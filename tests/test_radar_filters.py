"""Simulated radar and the single-target filters (steps 3-4)."""
from dataclasses import replace

import numpy as np
import pandas as pd

from air_picture.filters import make_filter, polar_to_cartesian
from air_picture.radar import simulate, truth_at


def test_radar_is_reproducible(tracks, radar):
    a, _ = simulate(tracks, 0, 200, radar, seed=7)
    b, _ = simulate(tracks, 0, 200, radar, seed=7)
    c, _ = simulate(tracks, 0, 200, radar, seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_perfect_radar_sees_every_aircraft_once_per_scan(tracks, radar):
    perfect = replace(radar, pd=1.0, clutter_per_scan=0.0)
    det, truth = simulate(tracks, 0, 400, perfect, seed=0)
    assert not det["is_clutter"].any()
    per_scan = det.groupby("scan")["track"].nunique()
    assert (per_scan == 3).all()
    assert len(det) == len(truth)


def test_radar_noise_matches_config(tracks, radar):
    no_clutter = replace(radar, pd=1.0, clutter_per_scan=0.0)
    det, truth = simulate(tracks, 0, 600, no_clutter, seed=1)
    merged = det.merge(truth, on=["scan", "track"], suffixes=("", "_true"))
    r_err = merged["range_m"] - np.hypot(merged["east_m_true"], merged["north_m_true"])
    assert abs(r_err.mean()) < 10
    assert 40 < r_err.std() < 60                          # configured sigma is 50 m


def test_detection_probability_and_clutter(tracks, radar):
    det, truth = simulate(tracks, 0, 600, radar, seed=2)
    real = det[~det["is_clutter"]]
    assert 0.85 < len(real) / len(truth) < 0.95          # pd = 0.9
    clutter_per_scan = det["is_clutter"].sum() / det["scan"].nunique()
    assert 4 < clutter_per_scan < 6                       # mean 5
    r = np.hypot(det["east_m"], det["north_m"])
    assert r[det["is_clutter"]].between(radar.min_range_m, radar.max_range_m).all()


def test_truth_does_not_extrapolate(tracks):
    one = tracks[tracks["track"] == 1]
    e, n = truth_at(one, np.array([-10.0, 100.0, 10_000.0]))
    assert np.isnan(e[0]) and np.isnan(e[2]) and not np.isnan(e[1])


def test_polar_to_cartesian_north_and_east():
    z, R = polar_to_cartesian(1000.0, 0.0, 50.0, 0.01)
    assert np.allclose(z, [0, 1000])
    assert np.isclose(R[1, 1], 50.0 ** 2) and np.isclose(R[0, 0], (1000 * 0.01) ** 2)
    z, _ = polar_to_cartesian(1000.0, np.pi / 2, 50.0, 0.01)
    assert np.allclose(z, [1000, 0])


def _run_filter(name, track, steps=60, dt=4.0, seed=0):
    rng = np.random.default_rng(seed)
    R = np.diag([30.0 ** 2, 30.0 ** 2])
    t = np.arange(steps) * dt
    e = np.interp(t, track["t"], track["east_m"])
    n = np.interp(t, track["t"], track["north_m"])
    zs = np.c_[e, n] + rng.normal(0, 30, (steps, 2))
    f = make_filter(name)
    f.init(zs[0], R, zs[1], R, dt)
    errors, nees = [], []
    for k in range(2, steps):
        f.predict(dt)
        f.update(zs[k], R)
        p, P = f.position()
        d = p - [e[k], n[k]]
        errors.append(np.hypot(*d))
        nees.append(d @ np.linalg.solve(P, d))
    return np.array(errors), np.array(nees)


def test_filters_beat_raw_measurements_on_straight_flight(tracks):
    one = tracks[tracks["track"] == 1]
    for name in ("cv", "ca", "imm"):
        err, nees = _run_filter(name, one)
        assert err[10:].mean() < 30 * np.sqrt(np.pi / 2)  # mean error of a raw measurement
        assert 0.5 < nees[10:].mean() < 4.0               # consistent: about 2 for 2D position


def test_imm_follows_a_turn_better_than_cv(tracks):
    turn = tracks[tracks["track"] == 3]
    err_cv, _ = _run_filter("cv", turn, steps=100)
    err_imm, _ = _run_filter("imm", turn, steps=100)
    in_turn = slice(50, 70)                               # 200-280 s: the turn and just after
    assert err_imm[in_turn].mean() < err_cv[in_turn].mean()
