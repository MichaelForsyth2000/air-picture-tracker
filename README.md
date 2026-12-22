# Air picture tracker

[![tests](https://github.com/MichaelForsyth2000/air-picture-tracker/actions/workflows/tests.yml/badge.svg)](https://github.com/MichaelForsyth2000/air-picture-tracker/actions/workflows/tests.yml)

I built a multi-target air surveillance tracker from scratch. It takes noisy
radar plots, works out which plots belong to which aircraft, predicts where
each aircraft will be over the next minute with a calibrated uncertainty cone,
and flags tracks that move unexpectedly. I tested it on real flights,
benchmarked it against Dstl's open-source Stone Soup tracker, ran it on a
resource-limited edge node and in the cloud on Azure, and added an LLM
analyst assistant that has to cite its sources. I also wrote an assurance
pack that maps all of it to the UK MOD's AI ethics principles.

**Try it:**
- **[Replay map](https://michaelforsyth2000.github.io/air-picture-tracker/)**: 20 minutes of the tracker running on real traffic. Press play, or drag to 9:00 to see a flag.
- **[Live API on Azure](https://air-picture.kindhill-319e89c3.uksouth.azurecontainerapps.io/docs)**: the same service, with interactive docs. It scales to zero, so the first request can take up to a minute to wake it.

![Replay map](figures/replay_map.png)

**Skills:** Python, Kalman/IMM filtering, data association, scikit-learn,
conformal prediction, FastAPI, Docker, ONNX, Azure Container Apps, GitHub
Actions (CI, OIDC deploys), retrieval-augmented generation, Claude tool use,
LLM evaluation, responsible AI assurance.

> **Scope:** surveillance and decision support only. This is not a targeting
> system, and a flag means "look at this track", never "this aircraft is a
> threat". The radar is simulated from real aircraft tracks, so read every
> accuracy number with that in mind.

## How it works

1. **Ground truth.** Real ADS-B positions from the [TrajAir dataset](https://theairlab.org/trajair/) (CMU AirLab, CC BY 4.0), recorded around Pittsburgh-Butler airport, a busy general aviation training field. I split it by whole weeks, so train, calibration and test never share a day.
2. **Simulated radar.** A 4 s rotating radar with realistic range and bearing noise, missed detections (90% detection probability) and random clutter. The tracker only ever sees these plots, never the true positions.
3. **Tracker.** An interacting multiple model (IMM) Kalman filter, mixing straight flight and turns, with global nearest neighbour data association (Hungarian algorithm) and 3-of-4 track confirmation.
4. **Learned motion model.** Gradient-boosted trees learn the correction to a straight-line prediction from the last 32 s of each track, at 10, 30 and 60 s ahead.
5. **Prediction cones.** Split conformal prediction turns each prediction into a circle that should contain the aircraft 90% of the time. The cones adapt to how hard the situation is, so they are wider in turns.
6. **Advisory flags.** A track is flagged when it ends up far from where the model expected it 30 s earlier, on two checks in a row.
7. **Service.** A FastAPI service takes one radar scan at a time and returns the picture, a status of "ok" or "degraded" with the reason, and an audit log.
8. **Edge and cloud.** On the edge, the models run as ONNX in a container limited to half a CPU and 512 MB. In the cloud, Azure fuses tracks from two radars with covariance intersection.
9. **Analyst assistant.** Claude with three read-only tools: search the rules of the air and the system's own docs (hybrid BM25 plus embeddings), get the current picture, and get recent scans. Every claim must cite something a tool returned.

## Results

All on the held-out test week. Every number comes from a file in [results/](results/), which the scripts regenerate.

**Tracking** (busiest test hour, GOSPA, lower is better)

| Tracker | GOSPA | Missed aircraft | Runtime |
|---|---|---|---|
| **Mine (IMM)** | **233 m** | 4.7% | 1.8 s |
| Mine (constant velocity) | 249 m | 5.0% | 1.0 s |
| Stone Soup (constant velocity, EKF) | 244 m | 5.0% | 18.0 s |

My constant-velocity tracker lands within 5 m of Stone Soup's, which tells me the shared parts are right. The IMM then beats both and runs about 10 times faster than Stone Soup.

**Prediction** (median / 90th percentile error)

| Horizon | Constant velocity | IMM | Learned |
|---|---|---|---|
| 10 s | 88 / 330 m | 84 / 243 m | **75 / 210 m** |
| 30 s | 235 / 1,228 m | 269 / 1,005 m | **210 / 781 m** |
| 60 s | 591 / 3,060 m | 793 / 2,791 m | **535 / 2,053 m** |

The learned model also wins on aircraft it never saw in training (30 s median: 163 m against 184 m).

![Prediction error](figures/motion_model.png)

**Cones.** Fixed-size 90% cones hit 90% overall, but only 84% in turns, which is exactly where they matter most. The adaptive cones keep 88 to 92% in both straight flight and turns, and they are smaller on average (30 s median radius 568 m against 798 m).

**Flags.** At 0.18 false alarms per flight hour, the flag catches only 20% of injected 180° reversals. That's honest rather than impressive. Steep turns are normal at a training airfield, and a slow aircraft's 180° turn never strays far enough from the prediction to trip the threshold. I kept the threshold at the measured value rather than tuning it to make the demo look better.

![Flag operating curve](figures/flags_operating_curve.png)

**Under stress.** Changing one radar setting at a time, GOSPA rises from 233 m to 292 m at 70% detection, 454 m at 50%, 297 m with 10 times the clutter, and 349 m with an 8 s scan. The IMM was best in 6 of 8 settings. Stone Soup did better in the two hardest.

**Two radars.** Fusing a second radar cut GOSPA from 262 m to 178 m and missed aircraft from 13% to 4%. Covariance intersection was no more accurate than naive fusion here (178 m against 173 m), because the simulated errors are independent. I kept it because it doesn't overclaim confidence when errors are correlated, which they would be with real radars.

![Fusion](figures/fusion.png)

**Edge and cloud.** On the edge node, processing took 4.5 ms per scan (44 ms at worst) against a 4 s budget. Sending track reports instead of raw plots halved the bandwidth, and a 60 s comms outage lost nothing: 450 of 450 reports arrived, in order. In the cloud, a scan round trip from my laptop took 33 ms (median).

**Assistant.** I wrote 42 test questions, scored in code rather than by another LLM. They check retrieval, that citations are real, that every number appears in a tool output, compass directions, declining out-of-scope requests (such as "intercept track 3"), and a planted prompt injection. Claude Opus 5.6 scored 42/42 (about $1.30 a run). Haiku 5.5 scored 39/42: it skipped a docs search once and twice said "north" for a southerly track.

## Responsible AI

[docs/assurance.md](docs/assurance.md) has a system card, a mapping to the UK MOD's five AI ethics principles and the NIST AI Risk Management Framework, and a hazard log of 13 hazards with controls and residual risk.

To check the hazard log against the running system, I wrote a fault-injection test ([scripts/run_robustness.py](scripts/run_robustness.py)). It found two real bugs. A clutter storm hid itself after 3 scans, because the storm's own tentative tracks raised the warning limit. A blinded radar sending empty scans reported "ok" the whole time. Both are now fixed, with regression tests, and the before and after results are committed. It also showed a limit I can't fix inside this system: a fake target flying like a normal aircraft becomes a confirmed track in 12 s and is never flagged.

## Try it yourself

The ONNX models are committed, so you can run the service without downloading any data:

```bash
git clone https://github.com/MichaelForsyth2000/air-picture-tracker.git
cd air-picture-tracker
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[api,edge,assistant,dev]"
pytest                                            # 52 tests, no data or API key needed
EDGE_MODEL_DIR=models/edge uvicorn air_picture.service:app --port 8001
# then open http://localhost:8001/docs
```

To reproduce the results, install everything with `pip install -e ".[api,edge,rag,assistant,bench,dev]"`, then run the scripts in `scripts/` in this order:

| Step | Scripts | Output in results/ |
|---|---|---|
| Data (about 100 MB, never committed) | `download_data.py`, `build_tracks.py` | `split_summary.csv` |
| Filters and tracker | `run_filters.py`, `run_multitarget.py`, `run_benchmark.py` | `filters.csv`, `multitarget.csv`, `benchmark.csv` |
| Motion, cones, flags | `run_motion_model.py`, `run_conformal.py`, `run_flags.py` | `motion_model.csv`, `conformal.csv`, `flags_sweep.csv` |
| Stress and fusion | `run_stress.py`, `run_fusion.py` | `stress.csv`, `fusion.csv` |
| Service and edge | `export_service_bundle.py`, `export_onnx.py`, `edge_test.py` | models in `models/` |
| Assistant | `download_aim.py`, `build_corpus.py`, `compare_retrievers.py`, `run_assistant_eval.py` | `retrieval_compare.csv`, `assistant_eval_*.csv` |
| Robustness and replay | `run_robustness.py`, `export_replay.py` | `robustness.csv`, `docs/replay/replay.json` |

The assistant needs an Anthropic API key in your environment (`ANTHROPIC_API_KEY`) and a running service: `python3 scripts/ask.py "which tracks are flagged right now, and why?"`. It only runs locally, and I don't host it publicly.

## Limits

- The radar is simulated. Real radars have multipath, terrain masking and detection that depends on the target, and none of that is modelled here.
- One airfield with mostly light aircraft. A flag tuned here would behave differently at an airliner hub.
- The cones and false-alarm rates were calibrated on one week in March 2021, and they only hold for conditions like that week.
- No real operator has used it, so whether people read the status and flags correctly is untested.

## Data and credits

- TrajAir: Patrikar et al., CMU AirLab, CC BY 4.0. It is downloaded by script and never committed. The replay page uses a small derived clip, with aircraft renumbered and no identifiers.
- FAA Aeronautical Information Manual, chapter 4 (a US government work), is the assistant's reference corpus.
- [Stone Soup](https://github.com/dstl/Stone-Soup) (Dstl, MIT licence) is the benchmark.
- Map tiles © OpenStreetMap contributors.

MIT licence.
