"""Load and clean TrajAir raw ADS-B data (Patrikar et al., CMU AirLab, CC BY 4.0).

The raw files hold one CSV per day with one row per ADS-B report. This module
turns them into clean per-aircraft tracks in a local east/north/up frame
centred on Pittsburgh-Butler Regional Airport (KBTP).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pymap3d

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "raw" / "trajair"

# KBTP airport reference point (AirNav) and elevation
KBTP_LAT = 40.7765833
KBTP_LON = -79.9510833
KBTP_ELEV_M = 380.5

FT_TO_M = 0.3048
KT_TO_MS = 0.514444

RAW_NAMES = {
    "ID": "icao",
    "Altitude": "alt_ft",
    "Speed": "speed_kt",
    "Heading": "heading_deg",
    "Lat": "lat",
    "Lon": "lon",
    "Age": "age_s",
    "Range": "range_km",
    "Bearing": "bearing_deg",
    "Tail": "tail",
}

# A gap longer than this starts a new track segment for the same aircraft
MAX_GAP_S = 60.0

# Study area: the airspace a short-range airfield radar would cover
MAX_RANGE_KM = 40.0
MAX_ALT_FT = 18000.0      # class A starts at 18,000 ft; jets cruising above are left out
# A real aircraft here can't jump faster than this between two reports
MAX_SPEED_MS = 350.0


def list_days(data_dir=DATA_DIR):
    """Return a table of the raw daily files: week, date, path."""
    rows = []
    for path in sorted(Path(data_dir).glob("7days*/raw_data/*_adsb/*.csv")):
        week = path.parts[-4]                      # e.g. '7days1'
        date = pd.to_datetime(path.parent.name[:8], format="%m-%d-%y")
        rows.append({"week": week, "date": date, "path": path})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def load_raw_day(path):
    """Read one raw daily CSV and return clean reports in the local frame.

    Columns: icao, tail, time (UTC), t (s since UTC midnight at the start of the file), lat, lon,
    alt_ft, speed_kt, heading_deg, east_m, north_m, up_m.
    """
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns=RAW_NAMES)
    df["time"] = pd.to_datetime(df["Date"] + " " + df["Time"],
                                format="%m/%d/%Y %H:%M:%S.%f", utc=True)
    df = df.dropna(subset=["lat", "lon", "alt_ft"])

    # ADS-B receivers repeat the last known position until a new one arrives.
    # Keep only reports where the position or altitude actually changed.
    df = df.sort_values(["icao", "time"])
    same = (
        (df["icao"] == df["icao"].shift())
        & (df["lat"] == df["lat"].shift())
        & (df["lon"] == df["lon"].shift())
        & (df["alt_ft"] == df["alt_ft"].shift())
    )
    df = df[~same]

    east, north, up = pymap3d.geodetic2enu(
        df["lat"].to_numpy(), df["lon"].to_numpy(), df["alt_ft"].to_numpy() * FT_TO_M,
        KBTP_LAT, KBTP_LON, KBTP_ELEV_M,
    )
    df["east_m"], df["north_m"], df["up_m"] = east, north, up
    # Seconds since UTC midnight at the start of the file. Collection ran
    # 1 am to 11 pm local time, which crosses UTC midnight, so t can exceed
    # 86,400 s instead of jumping back to zero.
    day_start = df["time"].min().floor("D")
    df["t"] = (df["time"] - day_start).dt.total_seconds()

    df = clean_reports(df)
    keep = ["icao", "tail", "time", "t", "lat", "lon", "alt_ft", "speed_kt",
            "heading_deg", "east_m", "north_m", "up_m"]
    return df[keep].reset_index(drop=True)


def clean_reports(df):
    """Remove reports that can't be real aircraft positions in the study area.

    - altitude 0 ft or below (missing or invalid altitude)
    - outside MAX_RANGE_KM or above MAX_ALT_FT
    - single-report position glitches: a point is dropped when the implied
      speed both into it and out of it is above MAX_SPEED_MS (bad ADS-B
      position decodes can land hundreds of km away)
    """
    rng = np.hypot(df["east_m"], df["north_m"]) / 1000
    df = df[(df["alt_ft"] > 0) & (df["alt_ft"] <= MAX_ALT_FT) & (rng <= MAX_RANGE_KM)]
    df = df.sort_values(["icao", "time"])

    g = df.groupby("icao")
    dt = g["t"].diff()
    dist = np.hypot(g["east_m"].diff(), g["north_m"].diff())
    speed_in = dist / dt
    speed_out = speed_in.groupby(df["icao"]).shift(-1)
    glitch = (speed_in > MAX_SPEED_MS) & (speed_out > MAX_SPEED_MS)
    return df[~glitch]


def add_segments(df, max_gap_s=MAX_GAP_S, max_speed_ms=MAX_SPEED_MS):
    """Split each aircraft's reports into segments wherever the gap > max_gap_s
    or the position jumps faster than max_speed_ms (a run of bad positions
    that the single-point glitch filter can't remove).

    Adds a 'track' column, e.g. 'a1b2c3_0', 'a1b2c3_1'.
    """
    df = df.sort_values(["icao", "time"]).copy()
    g = df.groupby("icao")
    gap = g["t"].diff()
    jump = np.hypot(g["east_m"].diff(), g["north_m"].diff()) / gap
    new_segment = gap.isna() | (gap > max_gap_s) | (jump > max_speed_ms)
    segment = new_segment.groupby(df["icao"]).cumsum() - 1
    df["track"] = df["icao"].astype(str) + "_" + segment.astype(str)
    return df.reset_index(drop=True)


def track_summary(df):
    """One row per track: aircraft, duration, number of reports, update interval."""
    g = df.groupby("track")
    out = pd.DataFrame({
        "icao": g["icao"].first(),
        "tail": g["tail"].first(),
        "start": g["time"].min(),
        "duration_s": g["t"].max() - g["t"].min(),
        "reports": g.size(),
        "median_dt_s": g["t"].apply(lambda t: np.median(np.diff(t)) if len(t) > 1 else np.nan),
        "max_range_km": g.apply(lambda d: np.hypot(d["east_m"], d["north_m"]).max() / 1000,
                                include_groups=False),
        "min_alt_ft": g["alt_ft"].min(),
        "max_alt_ft": g["alt_ft"].max(),
    })
    return out.reset_index()

