"""Check the downloaded TrajAir raw data and summarise each day."""
import numpy as np
import pandas as pd

from air_picture.data import add_segments, list_days, load_raw_day, track_summary

days = list_days()
print(f"{len(days)} raw daily files in {days['week'].nunique()} weeks")

rows = []
for _, day in days.iterrows():
    df = add_segments(load_raw_day(day["path"]))
    tracks = track_summary(df)
    long = tracks[tracks["duration_s"] >= 60]
    rows.append({
        "week": day["week"],
        "date": day["date"].date(),
        "reports": len(df),
        "aircraft": df["icao"].nunique(),
        "tracks_1min+": len(long),
        "median_dt_s": round(float(np.median(long["median_dt_s"])), 1),
        "max_range_km": round(float(tracks["max_range_km"].max()), 1),
        "alt_ft": f"{df['alt_ft'].min():.0f}-{df['alt_ft'].max():.0f}",
    })

summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
print("Total tracks of 1 min or more:", summary["tracks_1min+"].sum())
