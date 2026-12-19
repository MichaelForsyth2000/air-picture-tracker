"""Step 7: learned motion model vs CV and IMM, 10/30/60 s ahead.

Train on TRAIN tracks, report on TEST tracks (different weeks), plus the
test aircraft that never appear in training ("new airframes"). Writes
results/motion_model.csv, figures/motion_model.png and
models/motion_model.joblib (models/ is gitignored).
"""
import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from air_picture.data import REPO_ROOT
from air_picture.motion import HORIZONS_S, build_samples, errors, fit, summarise
from air_picture.tracks import load_tracks

N_TRAIN, N_TEST = 800, 300

train, test = load_tracks("train"), load_tracks("test")
start = time.perf_counter()
train_s = build_samples(train, N_TRAIN, seed=0)
test_s = build_samples(test, N_TEST, seed=1)
print(f"samples: train {len(train_s):,} from {train_s.track.nunique()} tracks, "
      f"test {len(test_s):,} from {test_s.track.nunique()} tracks "
      f"({time.perf_counter() - start:.0f} s)")

models = fit(train_s)
(REPO_ROOT / "models").mkdir(exist_ok=True)
joblib.dump(models, REPO_ROOT / "models" / "motion_model.joblib")

err = errors(models, test_s)
new = ~err["icao"].isin(set(train["icao"]))
rows = summarise(err, "test") + summarise(err[new], "test, new airframes")
table = pd.DataFrame(rows)
table.to_csv(REPO_ROOT / "results" / "motion_model.csv", index=False)
pd.set_option("display.width", 200)
print(f"new-airframe samples: {new.sum():,} of {len(err):,}")
print(table.round(0).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
for name, colour in (("cv", "tab:grey"), ("imm", "tab:blue"), ("learned", "tab:orange")):
    sub = table[(table.subset == "test") & (table.method == name)].iloc[0]
    axes[0].plot(HORIZONS_S, [sub[f"median_{h}s_m"] for h in HORIZONS_S], "o-", color=colour, label=name.upper() if name != "learned" else "learned")
    axes[1].plot(HORIZONS_S, [sub[f"p90_{h}s_m"] for h in HORIZONS_S], "o-", color=colour)
axes[0].set_title("Median prediction error (test weeks)")
axes[1].set_title("90th percentile")
for ax in axes:
    ax.set_xlabel("seconds ahead")
    ax.set_ylabel("error (m)")
    ax.grid(alpha=0.3)
axes[0].legend()
fig.tight_layout()
fig.savefig(REPO_ROOT / "figures" / "motion_model.png", dpi=150)
print("Saved figures/motion_model.png")