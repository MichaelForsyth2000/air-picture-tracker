"""Step 11: package everything the live service needs into one file.

models/service_bundle.joblib holds the step 7 motion model, the step 8
adaptive cone models (calibrated on the calibration week), the step 9
flag threshold (surprise 30 s, 1% of normal checks) and the radar
settings the service expects. Re-run this whenever step 7 is retrained.
"""
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn

from air_picture.conformal import calibrate
from air_picture.data import REPO_ROOT
from air_picture.flags import surprise_distance
from air_picture.motion import build_samples
from air_picture.radar import RadarConfig
from air_picture.tracks import load_tracks

models = joblib.load(REPO_ROOT / "models" / "motion_model.joblib")
calib_s = build_samples(load_tracks("calibration"), 400, seed=2)
regions = calibrate(models, calib_s)
threshold = float(np.nanquantile(surprise_distance(models, calib_s, 30), 0.99))

bundle = {
    "models": models,
    "regions": regions,
    "flag_threshold_m": threshold,
    "radar": RadarConfig().as_dict(),
    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "sklearn_version": sklearn.__version__,
    "trained_on": "TrajAir 7days1 + 7days3 (train), 7days2 (calibration); simulated radar",
}
path = REPO_ROOT / "models" / "service_bundle.joblib"
joblib.dump(bundle, path)
print(f"saved {path.relative_to(REPO_ROOT)}: flag threshold {threshold:.0f} m, "
      f"90% cone scale at 30 s {regions['scale'][30]:.2f}, sklearn {sklearn.__version__}")

