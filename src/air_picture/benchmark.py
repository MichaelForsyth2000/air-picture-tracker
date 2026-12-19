"""Stone Soup benchmark: the same radar detections tracked by Dstl's
open-source framework, scored with the same GOSPA.

Stone Soup set-up, chosen to match my CV tracker as closely as possible:
constant-velocity motion (same q), extended Kalman filter directly on
range/bearing, Mahalanobis gate, global nearest neighbour (2D assignment),
tracks confirmed after 3 associated detections, deleted after 4 scans
without an update. Stone Soup has no blind-zone coasting, so that's one
deliberate difference.

Stone Soup's state order is [x, vx, y, vy] and its bearing is measured
anticlockwise from the x (east) axis; mine is clockwise from north. The
conversion is bearing_ss = pi/2 - bearing_mine.
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from stonesoup.base import Property
from stonesoup.buffered_generator import BufferedGenerator
from stonesoup.dataassociator.neighbour import GNNWith2DAssignment
from stonesoup.deleter.time import UpdateTimeStepsDeleter
from stonesoup.hypothesiser.distance import DistanceHypothesiser
from stonesoup.initiator.simple import MultiMeasurementInitiator
from stonesoup.measures import Mahalanobis
from stonesoup.models.measurement.nonlinear import CartesianToBearingRange
from stonesoup.models.transition.linear import (CombinedLinearGaussianTransitionModel,
                                                ConstantVelocity)
from stonesoup.predictor.kalman import KalmanPredictor
from stonesoup.reader.base import DetectionReader
from stonesoup.tracker.simple import MultiTargetTracker
from stonesoup.types.angle import Bearing
from stonesoup.types.array import StateVector
from stonesoup.types.detection import Detection
from stonesoup.types.state import GaussianState
from stonesoup.updater.kalman import ExtendedKalmanUpdater

from air_picture.multitarget import gospa
from air_picture.radar import simulate, truth_at

EPOCH = datetime(2000, 1, 1)


def to_datetime(t):
    return EPOCH + timedelta(seconds=float(t))


class ScanReader(DetectionReader):
    """Feeds my simulated detections to Stone Soup one scan at a time.

    Each detection keeps its own timestamp (the moment the beam passed it),
    and Stone Soup predicts every track to that exact time when gating.
    Stone Soup components declare their settings as Property fields
    instead of writing an __init__.
    """
    detections_table: pd.DataFrame = Property(doc="Simulated detections from radar.simulate")
    t_start: float = Property(doc="Window start, s")
    period: float = Property(doc="Scan period, s")
    n_scans: int = Property(doc="Number of scans")
    measurement_model: CartesianToBearingRange = Property(doc="Range/bearing model")

    @BufferedGenerator.generator_method
    def detections_gen(self):
        det = self.detections_table
        by_scan = dict(tuple(det.groupby("scan")))
        for scan in range(self.n_scans):
            rows = by_scan.get(scan, det.iloc[0:0])
            dets = {
                Detection(StateVector([Bearing(np.pi / 2 - r.bearing_rad), r.range_m]),
                          timestamp=to_datetime(r.time), measurement_model=self.measurement_model,
                          metadata={"source": r.track})
                for r in rows.itertuples()
            }
            yield to_datetime(self.t_start + (scan + 1) * self.period), dets


def build_tracker(reader, q, measurement_model):
    transition = CombinedLinearGaussianTransitionModel([ConstantVelocity(q), ConstantVelocity(q)])
    predictor = KalmanPredictor(transition)
    updater = ExtendedKalmanUpdater(measurement_model)
    hypothesiser = DistanceHypothesiser(predictor, updater, measure=Mahalanobis(), missed_distance=3.03)
    associator = GNNWith2DAssignment(hypothesiser)
    deleter = UpdateTimeStepsDeleter(time_steps_since_update=4)
    prior = GaussianState(StateVector([0, 0, 0, 0]), np.diag([0, 60.0 ** 2, 0, 60.0 ** 2]))
    initiator = MultiMeasurementInitiator(
        prior_state=prior, measurement_model=measurement_model,
        deleter=UpdateTimeStepsDeleter(time_steps_since_update=2),
        data_associator=associator, updater=updater, min_points=3)
    tracker = MultiTargetTracker(initiator=initiator, deleter=deleter, detector=reader,
                                 data_associator=associator, updater=updater)
    return tracker, predictor


def run_stonesoup(tracks, t_start, t_end, radar_config, q=20.0, seed=0):
    """Same simulated radar (same seed) as run_tracker, tracked by Stone Soup.

    Returns (scores, all_tracks) with scores in the same format as run_tracker.
    """
    det, _ = simulate(tracks, t_start, t_end, radar_config, seed=seed)
    model = CartesianToBearingRange(
        ndim_state=4, mapping=(0, 2),
        noise_covar=np.diag([np.radians(radar_config.sigma_bearing_deg) ** 2,
                             radar_config.sigma_range_m ** 2]))
    period = radar_config.scan_period_s
    n_scans = int((t_end - t_start) / period)
    reader = ScanReader(det, t_start, period, n_scans, model)
    tracker, predictor = build_tracker(reader, q, model)

    window = tracks[(tracks["t"] >= t_start - 60) & (tracks["t"] <= t_end + 60)]
    groups = [g for _, g in window.groupby("track")]
    rows, all_tracks = [], set()
    for scan, (time, current) in enumerate(tracker):
        all_tracks |= current
        t_eval = t_start + (scan + 1) * period
        truth_xy = []
        for g in groups:
            e, n = truth_at(g, np.array([t_eval]))
            if not np.isnan(e[0]) and radar_config.min_range_m <= np.hypot(e[0], n[0]) <= radar_config.max_range_m:
                truth_xy.append([e[0], n[0]])
        est = []
        for track in current:
            pred = predictor.predict(track.state, timestamp=time)
            x, y = float(pred.state_vector[0, 0]), float(pred.state_vector[2, 0])
            if radar_config.min_range_m <= np.hypot(x, y) <= radar_config.max_range_m:
                est.append([x, y])
        total, loc, missed, false = gospa(truth_xy, est)
        rows.append({"scan": scan, "time": t_eval, "gospa": total, "localisation": loc,
                     "missed": missed, "false": false, "n_true": len(truth_xy), "n_tracks": len(est)})
    return pd.DataFrame(rows), all_tracks


def stonesoup_purity(all_tracks, min_hits=5):
    """Share of each track's detections that came from its main true aircraft."""
    out = []
    for track in all_tracks:
        sources = [s.hypothesis.measurement.metadata.get("source") for s in track.states
                   if hasattr(s, "hypothesis") and s.hypothesis.measurement is not None]
        sources = ["clutter" if pd.isna(x) else x for x in sources]
        if len(sources) < min_hits:
            continue
        _, counts = np.unique(sources, return_counts=True)
        out.append(counts.max() / len(sources))
    return out