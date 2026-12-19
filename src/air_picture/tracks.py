"""Build one table of clean tracks from all days, with an honest split by week.

The four TrajAir weeks are in different seasons, so splitting by week (not
by random track) means the model is always judged on days it never saw:

    train        7days1 (Sep 2020) + 7days3 (Jan 2021)
    calibration  7days2 (Mar 2021)   used later to size the conformal cones
    test         7days4 (Apr 2021)   the last week, touched only for final results
"""
import pandas as pd

from air_picture.data import REPO_ROOT, add_segments, list_days, load_raw_day

SPLITS = {
    "7days1": "train",
    "7days3": "train",
    "7days2": "calibration",
    "7days4": "test",
}

# Tracks shorter than this are too short to predict 60 s ahead and score it
MIN_DURATION_S = 120.0
MIN_REPORTS = 30

TRACKS_FILE = REPO_ROOT / "data" / "processed" / "tracks.pkl"


def build_tracks(days=None):
    """Load every day, segment into tracks and keep the usable ones.

    Track ids are made unique across days by adding the date, e.g.
    '2020-09-18_10837576_0'.
    """
    if days is None:
        days = list_days()
    parts = []
    for _, day in days.iterrows():
        df = add_segments(load_raw_day(day["path"]))
        g = df.groupby("track")["t"]
        duration = g.transform("max") - g.transform("min")
        count = g.transform("size")
        df = df[(duration >= MIN_DURATION_S) & (count >= MIN_REPORTS)].copy()
        date = str(day["date"].date())
        df["track"] = date + "_" + df["track"]
        df["date"] = date
        df["week"] = day["week"]
        df["split"] = SPLITS[day["week"]]
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def split_summary(tracks):
    """Days, aircraft, tracks and flight hours per split."""
    per_track = tracks.groupby("track").agg(
        split=("split", "first"),
        date=("date", "first"),
        icao=("icao", "first"),
        duration_s=("t", lambda t: t.max() - t.min()),
    )
    out = per_track.groupby("split").agg(
        days=("date", "nunique"),
        aircraft=("icao", "nunique"),
        tracks=("duration_s", "size"),
        flight_hours=("duration_s", lambda d: round(d.sum() / 3600, 1)),
        median_track_min=("duration_s", lambda d: round(d.median() / 60, 1)),
    )
    return out.reindex(["train", "calibration", "test"]).reset_index()


def load_tracks(split=None):
    """Read the saved track table, optionally only one split."""
    tracks = pd.read_pickle(TRACKS_FILE)
    if split is not None:
        tracks = tracks[tracks["split"] == split]
    return tracks.reset_index(drop=True)