"""Step 12: export the service models to ONNX for the edge node.

Reads models/service_bundle.joblib (step 11) and writes models/edge/:
one .onnx file per tree model plus edge_meta.json (cone scales, flag
threshold, radar settings). Checks every ONNX model against the
scikit-learn original on real calibration-week inputs.
"""
import json

import joblib
import numpy as np
from skl2onnx import to_onnx

from air_picture.data import REPO_ROOT
from air_picture.edge import OnnxRegressor, model_files
from air_picture.motion import FEATURES, HORIZONS_S, build_samples
from air_picture.tracks import load_tracks

bundle = joblib.load(REPO_ROOT / "models" / "service_bundle.joblib")
out = REPO_ROOT / "models" / "edge"
out.mkdir(parents=True, exist_ok=True)
check = build_samples(load_tracks("calibration"), 50, seed=5)[FEATURES]
example = check.to_numpy(dtype=np.float32)[:1]

total_kb, worst = 0.0, 0.0
for h in HORIZONS_S:
    files = model_files(h)
    pairs = [(bundle["models"][(h, "x")], files["x"]), (bundle["models"][(h, "y")], files["y"]),
             (bundle["regions"]["difficulty"][h], files["difficulty"])]
    for model, name in pairs:
        onx = to_onnx(model, example, target_opset=18)
        (out / name).write_bytes(onx.SerializeToString())
        total_kb += (out / name).stat().st_size / 1000
        diff = np.max(np.abs(OnnxRegressor(out / name).predict(check) - model.predict(check)))
        worst = max(worst, float(diff))

meta = {
    "features": list(FEATURES),
    "alpha": bundle["regions"]["alpha"],
    "scale": {str(h): float(s) for h, s in bundle["regions"]["scale"].items()},
    "fixed": {str(h): float(r) for h, r in bundle["regions"]["fixed"].items()},
    "flag_threshold_m": bundle["flag_threshold_m"],
    "radar": bundle["radar"],
    "created": bundle["created"],
    "trained_on": bundle["trained_on"],
}
(out / "edge_meta.json").write_text(json.dumps(meta, indent=2))
print(f"wrote {len(HORIZONS_S) * 3} ONNX models to models/edge/ ({total_kb:.0f} kB in total)")
print(f"largest difference from scikit-learn on {len(check):,} real inputs: {worst:.2e} "
      "(metres for motion models, log-metres for difficulty)")