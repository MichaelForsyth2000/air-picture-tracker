"""Plot one day of traffic: plan view and altitude over time."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from air_picture.data import REPO_ROOT, add_segments, list_days, load_raw_day

days = list_days()
index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
day = days.iloc[index]
df = add_segments(load_raw_day(day["path"]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
for _, tr in df.groupby("track"):
    if len(tr) < 10:
        continue
    ax1.plot(tr["east_m"] / 1000, tr["north_m"] / 1000, lw=0.6)
    ax2.plot(tr["t"] / 3600, tr["alt_ft"], lw=0.6)

# Runway 8/26: 4801 ft long, 072 deg true, centred on the reference point
half = 4801 * 0.3048 / 2 / 1000
ang = np.radians(72)
ax1.plot([-half * np.sin(ang), half * np.sin(ang)],
         [-half * np.cos(ang), half * np.cos(ang)], "k", lw=3, label="Runway 08/26")
ax1.set(xlabel="East of KBTP (km)", ylabel="North of KBTP (km)", aspect="equal",
        title=f"{day['date'].date()}: {df['icao'].nunique()} aircraft")
ax1.legend(loc="upper right")
ax2.set(xlabel="Hours since UTC midnight", ylabel="Altitude (ft MSL)", title="Altitude")
fig.tight_layout()

out = REPO_ROOT / "figures" / "day_overview.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150)
print("Saved", out)
