"""Step 13b: two edge radars, one fused air picture.

Radar A sits at the airport, radar B 18 km to the east-north-east. Both
are given a 20 km range so that each sees traffic the other can't, and
they overlap over the airport. Each runs its own tracker on its own
simulated detections (independent noise, clutter and misses). Every scan
the cloud fuses the two pictures.

Reports GOSPA against all aircraft inside EITHER radar's coverage for:
A alone, B alone, naive fusion and covariance intersection. Also NEES of
the fused two-radar tracks: about 2 means honest covariances, much more
than 2 means overconfident. Writes results/fusion.csv and figures/fusion.png.
"""
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from air_picture.data import REPO_ROOT
from air_picture.fusion import fuse_pictures
from air_picture.multitarget import Tracker, TrackerConfig, gospa
from air_picture.radar import RadarConfig, busiest_window, simulate, truth_at
from air_picture.tracks import load_tracks

RADARS = {"A": np.array([0.0, 0.0]), "B": np.array([15_000.0, 10_000.0])}
CONFIG = replace(RadarConfig(), max_range_m=20_000.0)

test = load_tracks("test")
date = test.groupby("date")["track"].nunique().idxmax()
day = test[test["date"] == date]
t0 = busiest_window(day)
t1 = t0 + 3600
period = CONFIG.scan_period_s
n_scans = int((t1 - t0) / period)
print(f"{date}, {t0 / 3600:.1f}-{t1 / 3600:.1f} h UTC, radar B at {RADARS['B'] / 1000} km")

# Each radar sees the world from where it stands: shift positions into its own frame.
trackers, scans = {}, {}
for k, (name, origin) in enumerate(RADARS.items()):
    local = day.assign(east_m=day["east_m"] - origin[0], north_m=day["north_m"] - origin[1])
    det, _ = simulate(local, t0, t1, CONFIG, seed=10 + k)
    scans[name] = dict(tuple(det.groupby("scan")))
    trackers[name] = Tracker(CONFIG, TrackerConfig())

groups = [g for _, g in day.groupby("track")]


def covered(xy, origin):
    r = np.hypot(*(np.asarray(xy) - origin))
    return CONFIG.min_range_m <= r <= CONFIG.max_range_m


rows, nees = [], {"naive": [], "ci": []}
example = None
for scan in range(n_scans):
    t_eval = t0 + (scan + 1) * period
    pictures = {}
    for name, origin in RADARS.items():
        tr = trackers[name]
        tr.step(scans[name].get(scan, pd.DataFrame(columns=["time", "range_m", "bearing_rad", "track"])), t_eval)
        pic = []
        for t in tr.tracks:
            if t.status != "confirmed":
                continue
            p, P = t.filt.predict_ahead(t_eval - t.t)
            if covered(p + origin, origin):          # score only inside its own coverage
                pic.append((p + origin, P))
        pictures[name] = pic
    truth = []
    for g in groups:
        e, n = truth_at(g, np.array([t_eval]))
        if not np.isnan(e[0]) and any(covered([e[0], n[0]], o) for o in RADARS.values()):
            truth.append([e[0], n[0]])
    truth = np.array(truth).reshape(-1, 2)

    out = {"A only": [x for x, _ in pictures["A"]], "B only": [x for x, _ in pictures["B"]]}
    for method in ("naive", "ci"):
        fused = fuse_pictures([pictures["A"], pictures["B"]], method)
        out[f"fused ({method})"] = [x for x, _, _ in fused]
        for x, P, n_src in fused:              # consistency of the two-radar tracks
            if n_src == 2 and len(truth):
                d = np.linalg.norm(truth - x, axis=1)
                if d.min() < 500:
                    e = truth[d.argmin()] - x
                    nees[method].append(float(e @ np.linalg.solve(P, e)))
        if method == "ci" and example is None and sum(f[2] == 2 for f in fused) >= 3:
            example = (truth, pictures, fused)
    for label, est in out.items():
        total, loc, missed, false = gospa(truth, est)
        rows.append({"scan": scan, "picture": label, "gospa": total, "missed": missed,
                     "false": false, "n_true": len(truth)})

scores = pd.DataFrame(rows)
table = scores.groupby("picture").agg(gospa_mean_m=("gospa", "mean"),
                                      missed=("missed", "sum"), n_true=("n_true", "sum"),
                                      false_per_scan=("false", "mean")).reset_index()
table["missed_share"] = table["missed"] / table["n_true"]
table["nees_two_radar_tracks"] = table["picture"].map(
    {"fused (naive)": np.mean(nees["naive"]), "fused (ci)": np.mean(nees["ci"])})
table = table[["picture", "gospa_mean_m", "missed_share", "false_per_scan", "nees_two_radar_tracks"]]
table.to_csv(REPO_ROOT / "results" / "fusion.csv", index=False)
pd.set_option("display.width", 200)
print(table.round(3).to_string(index=False))
print(f"two-radar tracks checked for NEES: {len(nees['ci'])} (2.0 = honest covariance)")

# Figure: coverage circles and one moment of the fused picture
truth, pictures, fused = example
fig, ax = plt.subplots(figsize=(7, 6))
for name, origin in RADARS.items():
    ax.add_patch(plt.Circle(origin / 1000, CONFIG.max_range_m / 1000, fill=False, ls="--", color="0.6"))
    ax.plot(*origin / 1000, "k^", ms=9)
    ax.annotate(f"radar {name}", origin / 1000, xytext=(5, 5), textcoords="offset points")
ax.plot(truth[:, 0] / 1000, truth[:, 1] / 1000, "o", mfc="none", mec="0.3", ms=10, label="truth (ADS-B)")
for name, marker, colour in (("A", "x", "tab:blue"), ("B", "+", "tab:green")):
    xy = np.array([x for x, _ in pictures[name]]).reshape(-1, 2)
    ax.plot(xy[:, 0] / 1000, xy[:, 1] / 1000, marker, color=colour, ms=8, label=f"radar {name} track")
fx = np.array([x for x, _, _ in fused]).reshape(-1, 2)
ax.plot(fx[:, 0] / 1000, fx[:, 1] / 1000, ".", color="tab:red", ms=6, label="fused track (CI)")
ax.set_aspect("equal")
ax.set_xlabel("east of airport (km)")
ax.set_ylabel("north of airport (km)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(REPO_ROOT / "figures" / "fusion.png", dpi=150)
print("Saved figures/fusion.png")
