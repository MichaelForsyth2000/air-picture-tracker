# Air picture tracker: system notes

Facts about this system for the analyst assistant to search and cite. Numbers come from the results files named in each section.

## Scope and intended use

The system is a surveillance and decision-support demonstrator. It builds an air picture (where aircraft are and where they are likely to go next) and raises advisory flags for an analyst to look at. It is not a targeting system, it does not control any aircraft, and no flag is an instruction. Every output is advisory. A human decides what, if anything, to do.

## Data and ground truth

Ground truth is ADS-B from the TrajAir dataset (CMU AirLab, CC BY 4.0), recorded around Pittsburgh-Butler Regional Airport (KBTP), a general aviation airfield with mostly light aircraft flying circuits around runway 08/26. Positions are in metres east, north and up of the KBTP reference point. Splits are by week: train = 7days1 (September 2020) and 7days3 (January 2021), calibration = 7days2 (March 2021), test = 7days4 (April 2021). About 36% of test aircraft also appear in training, so results are also reported for new airframes only (results/split_summary.csv).

## Simulated radar

The radar is simulated from the real ADS-B tracks; it is not a real radar. One 2D rotating radar at the airport: scan period 4 s, range noise 50 m, bearing noise 0.15 degrees, probability of detection 0.9, on average 5 clutter detections per scan, coverage 0.5 to 40 km. Inside 0.5 km is a blind zone (cone of silence) where tracks coast. Real radars also have multipath, terrain masking and target-dependent detection, which this simulation does not model.

## Tracker

Each track uses an interacting multiple model (IMM) filter mixing constant velocity and coordinated turns of plus or minus 3 degrees per second. Detections are assigned to tracks by global nearest neighbour with the Hungarian algorithm inside a 99% gate. A track is confirmed after 3 detections in 4 scans and deleted after more than 3 missed scans. Accuracy is scored with GOSPA (cutoff 500 m). On the busiest test hour the IMM tracker scores 233 m GOSPA against 244 m for Stone Soup, Dstl's open-source tracking framework, and runs about 10 times faster (results/benchmark.csv).

## Learned motion model

Gradient-boosted trees learn the correction to a straight-line prediction, in the aircraft's own body frame, from 32 s of filtered track history. Median prediction error at 10/30/60 s is 75/210/535 m against 84/269/793 m for the IMM (results/motion_model.csv). It also wins on aircraft never seen in training.

## Prediction cones

Each prediction comes with a circle (cone) meant to contain the true position 90% of the time, calibrated by split conformal prediction on the calibration week. Fixed-size cones are too small in turns (81 to 84% coverage). Adaptive cones, scaled by a learned difficulty model, keep coverage at 88 to 92% in both straight flight and turns while being smaller on average (results/conformal.csv). The 90% only holds under conditions like the calibration week.

## Advisory flags

A track is flagged when its position is far from where the learned model predicted it 30 s earlier, on two checks in a row. The threshold (about 1,826 m) is set so that clean traffic gives roughly 0.12 to 0.18 false alarms per flight hour. At that setting only about 20% of injected 180-degree reversals are flagged within 90 s (results/flags_sweep.csv). Steep turns are normal at a training airfield, so motion alone is a weak signal of odd behaviour. A flag means "look at this track", never "this aircraft is a threat".

## Service status and audit

The live service answers each scan with status "ok" or "degraded" and the reasons. Reasons include a gap in the scan sequence longer than 2.5 scan periods, a clutter storm (far more detections than expected), more than 20% of detections beyond the calibrated range, or processing taking over half the scan period. Scans that arrive out of order are rejected. The last 500 scans are kept in an audit log at /audit.

## Stress test

With one radar setting changed at a time, GOSPA rises from 233 m at baseline to 454 m when probability of detection falls to 0.5, to 297 m with 50 clutter detections per scan, 335 m with 0.6-degree bearing noise and 349 m with an 8 s scan (results/stress.csv). The IMM tracker is best in 6 of 8 settings. Stone Soup is better at probability of detection 0.5 and with 50 clutter detections per scan.

## Edge node

The edge version runs the same service with the models exported to ONNX, in a container limited to half a CPU and 512 MB. Median processing is 4.5 ms per scan (maximum 44 ms) against the 4 s scan budget. Sending track reports instead of raw plots halves the bandwidth (1.8 to 0.9 kbit/s). During a 60 s communications outage the edge node queues its reports and delivers all of them, in order, when the link returns.

## Cloud deployment

The cloud service runs on Azure Container Apps in UK South, deployed by GitHub Actions with OIDC (no stored passwords). It scales to zero when idle, so the first request after a quiet spell can take 20 to 60 s. Measured from a laptop in the UK, a scan round trip takes a median 33 ms (p95 65 ms), of which about 10 ms is processing.

## Two-radar fusion

The cloud fuses track reports from two radars, one at the airport and one 18 km away, each with 20 km range. Fusion cuts GOSPA from 262 m (better radar alone) to 178 m and missed aircraft from 13% to 4% (results/fusion.csv). Covariance intersection was not more accurate than naive fusion in this simulation (178 vs 173 m), because the two radars' errors were mostly independent. It is used because it never claims more confidence than the data supports when errors are correlated.

## Known limits

The radar is simulated. The airspace is one general aviation airfield, so behaviour that is normal elsewhere may look odd here and the other way round. Calibrated 90% cones and false-alarm rates hold only for conditions like the calibration week. The system has not been tested by real operators. The assistant can be wrong, so it must cite its sources so that a person can check them.