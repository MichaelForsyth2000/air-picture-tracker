"""Edge deployment helpers: ONNX models and store-and-forward reporting.

An edge node is a small computer next to the radar. It runs the whole
tracker locally and sends only the finished air picture to the cloud.
Two things make that work on weak hardware and a flaky link:

1. ONNX models. The gradient-boosted trees are exported to ONNX and run
   with onnxruntime: about 20x faster per call than scikit-learn, and no
   pickle, so the edge doesn't have to match the training machine's
   scikit-learn version.
2. Store-and-forward. If the link to the cloud drops, reports queue up
   on the edge (up to a limit) and are sent in order when it comes back.
   Tracking never depends on the link.
"""
import json
from collections import deque
from pathlib import Path

import numpy as np

from air_picture.motion import FEATURES, HORIZONS_S


class OnnxRegressor:
    """Wraps an ONNX tree model so it looks like a scikit-learn regressor (.predict)."""

    def __init__(self, path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1          # edge box: don't fight the tracker for cores
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, X):
        X = np.asarray(X[FEATURES] if hasattr(X, "columns") else X, dtype=np.float32)
        return self.session.run(None, {self.input_name: X})[0].ravel().astype(float)


def model_files(h):
    return {"x": f"motion_{h}s_x.onnx", "y": f"motion_{h}s_y.onnx", "difficulty": f"difficulty_{h}s.onnx"}


def load_onnx_bundle(folder):
    """Same shape as the joblib bundle, but every model is an OnnxRegressor."""
    folder = Path(folder)
    meta = json.loads((folder / "edge_meta.json").read_text())
    models, difficulty = {}, {}
    for h in HORIZONS_S:
        files = model_files(h)
        models[(h, "x")] = OnnxRegressor(folder / files["x"])
        models[(h, "y")] = OnnxRegressor(folder / files["y"])
        difficulty[h] = OnnxRegressor(folder / files["difficulty"])
    regions = {"alpha": meta["alpha"], "difficulty": difficulty,
               "scale": {int(h): s for h, s in meta["scale"].items()},
               "fixed": {int(h): r for h, r in meta["fixed"].items()}}
    return {"models": models, "regions": regions, "flag_threshold_m": meta["flag_threshold_m"],
            "radar": meta["radar"], "created": meta["created"],
            "trained_on": meta["trained_on"] + " (ONNX export)", "backend": "onnx"}


class StoreAndForward:
    """Sends reports to the cloud; queues them while the link is down.

    send_fn(report) must raise on failure. The queue is bounded: if the
    outage outlasts it, the OLDEST reports are dropped (a stale picture
    is worth less than a recent one) and the drop is counted, never hidden.
    """

    def __init__(self, send_fn, max_queue=900):
        self.send_fn = send_fn
        self.queue = deque()
        self.max_queue = max_queue
        self.dropped = 0
        self.sent = 0
        self.peak_queue = 0
        self.peak_bytes = 0

    def submit(self, report):
        self.queue.append(report)
        if len(self.queue) > self.max_queue:
            self.queue.popleft()
            self.dropped += 1
        self.flush()

    def flush(self):
        self.peak_queue = max(self.peak_queue, len(self.queue))
        self.peak_bytes = max(self.peak_bytes, sum(len(json.dumps(r)) for r in self.queue))
        while self.queue:
            try:
                self.send_fn(self.queue[0])
            except Exception:
                return False
            self.queue.popleft()
            self.sent += 1
        return True