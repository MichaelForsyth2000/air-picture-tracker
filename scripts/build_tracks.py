"""Build data/processed/tracks.pkl (gitignored) and results/split_summary.csv."""
from air_picture.data import REPO_ROOT
from air_picture.tracks import TRACKS_FILE, build_tracks, split_summary

tracks = build_tracks()
TRACKS_FILE.parent.mkdir(parents=True, exist_ok=True)
tracks.to_pickle(TRACKS_FILE)
print(f"Saved {len(tracks):,} reports in {tracks['track'].nunique():,} tracks to {TRACKS_FILE}")

summary = split_summary(tracks)
print(summary.to_string(index=False))

# Same aircraft can appear in several weeks (the flight school's planes do).
# That's fine: we test on new days, not new airframes, and say so.
train_ac = set(tracks.loc[tracks["split"] == "train", "icao"])
test_ac = set(tracks.loc[tracks["split"] == "test", "icao"])
print(f"Test aircraft also seen in training: {len(test_ac & train_ac)} of {len(test_ac)}")

out = REPO_ROOT / "results" / "split_summary.csv"
out.parent.mkdir(exist_ok=True)
summary.to_csv(out, index=False)
print("Saved", out)
