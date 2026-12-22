"""Shared test fixtures. Everything here is synthetic: the tests never need the
TrajAir download, the AIM pages, the trained bundle or an API key, so they
run the same on a laptop and in GitHub Actions."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from air_picture.radar import RadarConfig


def straight(track_id, e0, n0, speed, heading_deg, duration=600.0):
    t = np.arange(0.0, duration + 1, 1.0)
    h = np.radians(heading_deg)
    return pd.DataFrame({"track": track_id, "t": t,
                         "east_m": e0 + speed * np.sin(h) * t,
                         "north_m": n0 + speed * np.cos(h) * t})


def turning(track_id, e0, n0, speed, duration=600.0, rate_deg_s=3.0, turn_start=200.0, turn_len=60.0):
    """Straight, then a standard-rate turn (180 degrees in 60 s), then straight again."""
    t = np.arange(0.0, duration + 1, 1.0)
    rate = np.where((t >= turn_start) & (t < turn_start + turn_len), np.radians(rate_deg_s), 0.0)
    heading = np.radians(90.0) + np.cumsum(rate)          # starts flying east
    east = e0 + np.cumsum(speed * np.sin(heading))
    north = n0 + np.cumsum(speed * np.cos(heading))
    return pd.DataFrame({"track": track_id, "t": t, "east_m": east, "north_m": north})


@pytest.fixture
def tracks():
    """Three aircraft well inside radar coverage and well apart from each other."""
    return pd.concat([
        straight(1, -12_000, 6_000, 60.0, 90.0),
        straight(2, 8_000, -14_000, 50.0, 0.0),
        turning(3, -6_000, -6_000, 55.0),
    ], ignore_index=True)


@pytest.fixture
def radar():
    return RadarConfig()


class HashEmbedder:
    """Stand-in for the fastembed model: a bag of hashed words, so texts that share
    words get similar vectors. Deterministic and needs no download."""
    name = "hash-test"

    def _vec(self, text):
        v = np.zeros(64)
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        return v + 1e-6

    def passages(self, texts):
        return np.array([self._vec(t) for t in texts])

    def query(self, text):
        return self._vec(text)


@pytest.fixture
def embedder():
    return HashEmbedder()
