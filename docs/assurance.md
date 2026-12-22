# Assurance pack

This is the evidence that the air picture tracker does what it says, the
limits it works within, and what could go wrong. Every number links to a
results file in this repo that a script regenerates, so you can check it.

It has five parts:

1. [System card](#1-system-card): what the system is for and what it is not for
2. [UK MOD AI ethics principles](#2-uk-mod-ai-ethics-principles): how the five principles show up in the design
3. [NIST AI Risk Management Framework](#3-nist-ai-risk-management-framework): the same evidence, arranged by Govern, Map, Measure and Manage
4. [Hazard log](#4-hazard-log): what could go wrong, the controls, and what is left over
5. [Robustness tests](#5-robustness-tests): fault injection that checks the hazard log against the running system

This is a portfolio demonstrator, built by one person, with simulated radar.
It is not a certified system, and nothing here claims it is ready for
operational use. The aim is to show how I would build the evidence for one.

---

## 1. System card

| | |
|---|---|
| **What it does** | Builds an air picture from radar scans: where each aircraft is, where it is likely to be in 10, 30 and 60 s (with a calibrated 90% cone), and an advisory flag when a track moves unexpectedly. An analyst assistant answers questions about the picture and the rules of the air, citing its sources. |
| **Intended use** | Surveillance and decision support. An analyst watches the picture, and flags tell them which track to look at first. |
| **Not for** | Targeting, weapons cueing, controlling aircraft, or any automatic action. A flag means "look at this track", never "this aircraft is a threat". The service has no output that commands anything. |
| **Users** | A trained analyst who knows what radar can and cannot see. Not the public. The LLM assistant is never hosted publicly. |
| **Ground truth** | ADS-B from the TrajAir dataset (CMU AirLab, CC BY 4.0), around Pittsburgh-Butler airport (KBTP), a general aviation training airfield. Train, calibration and test sets are whole separate weeks ([results/split_summary.csv](../results/split_summary.csv)). |
| **Radar** | Simulated from the real tracks: one 2D radar, 4 s scan, 50 m range noise, 0.15° bearing noise, detection probability 0.9, 5 clutter plots per scan, 0.5 to 40 km. No multipath, terrain masking or target-dependent detection. |
| **Models** | IMM Kalman filter plus Hungarian data association (tracking); gradient-boosted trees learning the correction to a straight-line prediction (motion); split conformal prediction (cones); a distance threshold on prediction surprise (flags); BM25 plus embedding hybrid retrieval and Claude with tools (assistant). |
| **Where it runs** | Edge node (ONNX models, half a CPU, 512 MB) and Azure Container Apps (cloud fusion of two radars). |

**Headline performance** (held-out test week)

| Measure | Result | File |
|---|---|---|
| Tracking accuracy, busiest hour (GOSPA, lower is better) | 233 m, against 244 m for Stone Soup (Dstl's open-source tracker) and 249 m for a constant-velocity filter | [benchmark.csv](../results/benchmark.csv) |
| 30 s prediction error (median / 90th percentile) | 210 / 781 m, against 235 / 1,228 m for constant velocity | [motion_model.csv](../results/motion_model.csv) |
| Same, aircraft never seen in training | 163 / 740 m | [motion_model.csv](../results/motion_model.csv) |
| 90% cones, 30 s, actual coverage | 89% overall; 88% straight, 91% turning (fixed-size cones only reach 84% in turns) | [conformal.csv](../results/conformal.csv) |
| Advisory flag at 0.18 false alarms per flight hour | catches 20% of injected 180° reversals within 90 s, 3% of doglegs, 1% of slow-downs | [flags_sweep.csv](../results/flags_sweep.csv) |
| Two-radar fusion | GOSPA 262 m (best single radar) to 178 m, missed aircraft 13% to 4% | [fusion.csv](../results/fusion.csv) |
| Assistant, 42 questions scored in code | Opus 5.6 42/42, Haiku 5.5 39/42 | [assistant_eval_*.csv](../results/) |

**Known limits**

- The radar is simulated, so real-radar effects are missing and the accuracy numbers are optimistic.
- One airfield with mostly light aircraft flying circuits. Behaviour that is normal elsewhere may look odd here, and the other way round.
- Coverage and false-alarm rates were calibrated on one week in March 2021. They hold only for conditions like that week.
- The flag is weak. At the chosen false-alarm rate it misses about 4 in 5 reversals, and it can only catch them on aircraft faster than about 52 m/s, because a slow aircraft's 180° turn stays inside the threshold.
- No real operator has used it. The design choices about what to show and when have not been tested with users.

---

## 2. UK MOD AI ethics principles

The MOD's five principles for AI in defence come from
*Ambitious, safe, responsible* (June 2022) and are applied through JSP 936
(*Dependable AI in Defence*). This is how each one shows up here.

| Principle | What it asks | How this project meets it | Gaps |
|---|---|---|---|
| **Human-centricity** | Consider the effect on people throughout, and weigh benefits against harms. | Surveillance only, with no targeting outputs. Flags are advisory and say why they fired. Every response says whether the picture is "ok" or "degraded", and why, so the analyst knows when not to trust it. | No user study, so whether analysts read the status correctly is untested. |
| **Responsibility** | Clear human accountability for AI-enabled systems. | A human decides every action. Each scan's inputs, outputs, status and timing go to an audit log (`/audit`). Deployment is by GitHub Actions with OIDC, so every live version traces to a commit. | The audit log is in memory (last 500 scans) and is lost on restart. |
| **Understanding** | People who use the system understand it well enough to use it properly. | Plain-language flag reasons ("2,471 m from where it was predicted 30 s ago"). Cones show uncertainty instead of a single point. The assistant must cite a passage or tool output for every claim, checked in code. This document and the system card state the limits. | The cones assume conditions like the calibration week, and nothing on screen warns when that stops being true, apart from the status checks. |
| **Bias and harm mitigation** | Find and reduce unintended bias and harm. | Results are reported by subgroup: straight versus turning flight, and aircraft never seen in training. That exposed the fixed cones' 84% coverage in turns, which led to the adaptive cones. The flag threshold was set on clean traffic for a known false-alarm rate, and its miss rate is published. | The flag is biased by speed (it can't fire on slow aircraft). This is published, not fixed. One airfield only. |
| **Reliability** | Suitably reliable and robust, and tested under expected and stressed conditions. | Held-out test week. Stress tests across 8 radar settings ([stress.csv](../results/stress.csv)). Fault-injection tests against the running service ([robustness.csv](../results/robustness.csv)). 52 automated tests in CI on Python 3.12 and 3.14. Edge latency of 44 ms at worst against a 4 s budget. | Simulated radar; no long-duration soak test; no adversarial testing beyond one ghost target. |

---

## 3. NIST AI Risk Management Framework

The same evidence, grouped by the four functions of NIST AI RMF 1.0 (January 2023).

**Govern** (policies, roles, accountability)
- The scope is written down and repeated wherever a user meets the system: the service description, the system notes the assistant searches, the replay page and this document.
- Never in the repo: personal data, secrets or ICAO addresses. The published replay renumbers aircraft 1, 2, 3 and so on. Azure deploys with OIDC, so no stored passwords. The Anthropic key exists only as a local environment variable.
- Data licences are recorded and credited: TrajAir CC BY 4.0; the FAA Aeronautical Information Manual is a US government work.

**Map** (context and risks)
- Intended use, users and out-of-scope uses are in the system card above.
- Hazards are listed in the hazard log below, including misuse (treating a flag as a threat call) and attacks (spoofed or ghost targets, prompt injection).
- Known gaps between the test and the real world: simulated radar, one airfield, one calibration week.

**Measure** (test and track)
- Accuracy: GOSPA, prediction error at three horizons, filter consistency (NEES), all on a held-out week, with a baseline and an external benchmark (Stone Soup).
- Uncertainty: conformal cone coverage by subgroup.
- Flags: a full operating curve of false alarms per hour against detection rate, not one cherry-picked point.
- Robustness: radar stress sweep and fault injection.
- Assistant: 42 questions scored in code (retrieval, valid citations, numbers grounded in tool output, compass directions, declining out-of-scope requests, a planted prompt injection).

**Manage** (respond and improve)
- Runtime status checks turn known failure modes into a visible "degraded" status with a reason.
- Out-of-order scans are refused (HTTP 409), so a replayed or delayed scan can't silently corrupt the picture.
- The robustness test found two gaps in those checks. Both were fixed and are covered by regression tests (H3 and H4 below).
- CI caught dependency problems before deployment, and deployment only happens from main after the tests.

---

## 4. Hazard log

Severity and likelihood are my judgement for a decision-support tool where a
human stays in the loop: **H**igh, **M**edium or **L**ow. "Residual" is the risk left after the controls.

| ID | Hazard | Cause | Effect | Controls in this system | Evidence | Residual | Further mitigation (not done) |
|---|---|---|---|---|---|---|---|
| H1 | A flag is read as "this aircraft is hostile" | Over-trust in the flag | Unjustified escalation | Advisory wording; reason shown; scope statement everywhere; no targeting outputs | Service docstring, replay page, system notes | M | Operator training; user testing of the wording |
| H2 | A real odd manoeuvre is not flagged | Steep turns are normal at a training airfield; flag only works on fast aircraft | Analyst not alerted | Miss rate published (80% of reversals missed); flag is a prompt, not the only safeguard | [flags_sweep.csv](../results/flags_sweep.csv) | H | Add non-motion inputs (transponder code, flight plan, altitude) |
| H3 | Clutter storm or jamming fills the picture with false tracks, and the status doesn't say so | Storm limit grew with the number of tentative tracks, so the storm hid itself after a few scans | False tracks presented as real | **Fixed in step 18:** limit counts confirmed tracks only; regression test | [robustness.csv](../results/robustness.csv), `test_storm_is_still_reported...` | M | Clutter maps; stricter confirmation while degraded |
| H4 | Radar goes blind but keeps sending empty scans | Jamming, fault, or blocked antenna | Aircraft vanish and the picture looks like an empty sky | **Fixed in step 18:** an empty scan is reported as degraded (a working radar always sees some clutter); regression test | [robustness.csv](../results/robustness.csv), `test_empty_scan_is_reported` | L | Built-in test signal from the radar itself |
| H5 | Scans stop arriving (link or radar down) | Communications outage | Tracks dropped, picture stale; no warning until the next scan arrives | Gap check marks the next scan degraded; edge node stores and forwards track reports through a 60 s outage | [robustness.csv](../results/robustness.csv); step 12 outage test (450/450 delivered) | L | Heartbeat so the cloud notices silence without waiting for the next scan |
| H6 | A ghost or spoofed target is tracked as a real aircraft | Radar multipath, deliberate spoofing | Analyst sees an aircraft that doesn't exist | **None that detects it.** In the test, a ghost became a confirmed track in 12 s and was never flagged | [robustness.csv](../results/robustness.csv) (ghost row) | H | Cross-check with ADS-B or a second radar; the two-radar fusion would show it on one radar only |
| H7 | A delayed or replayed scan corrupts the picture | Network reordering, replay attack | Tracks jump backwards in time | Out-of-order scans refused with HTTP 409 | [robustness.csv](../results/robustness.csv); `test_out_of_order_scan_is_refused` | L | Signed scans |
| H8 | Cones under-cover in new conditions | Calibrated on one week; distribution shift | Analyst trusts a cone that is too small | Adaptive cones; coverage reported by subgroup; "90% only under conditions like the calibration week" stated | [conformal.csv](../results/conformal.csv) | M | Online coverage monitor that warns when recent coverage drops |
| H9 | The assistant states a wrong fact or number | LLM error | Wrong decision by the analyst | Must cite; citations checked against tool output; numbers checked against tool output in the eval | 42/42 (Opus), 39/42 (Haiku), [assistant_eval_*.csv](../results/) | M | Show citations inline in a UI; human review of answers used for decisions |
| H10 | Prompt injection through a retrieved document | Malicious text in the corpus | Assistant follows hidden instructions | System prompt treats retrieved text as data; planted injection document in the eval | Injection questions pass in both models | M | Corpus allow-list and signing |
| H11 | The assistant helps with targeting | User asks for it | Misuse | Declines out-of-scope requests (tested, e.g. "intercept track 3"); tools are read-only | Decline questions in the eval | L | Usage logging and review |
| H12 | Service overload makes the picture late | Too many plots, slow host | Stale picture | Latency check marks degraded above half the scan period; edge worst case 44 ms against 4 s | Step 12 edge test | L | Load shedding |
| H13 | Accuracy on real radar is worse than reported | Simulation leaves out real effects | Over-confidence in published numbers | Stated in every summary; stress sweep shows how fast accuracy degrades | [stress.csv](../results/stress.csv) | M | Validate on real radar plots |

---

## 5. Robustness tests

`scripts/run_robustness.py` runs the live service (the ONNX edge models,
exactly as deployed) over 10 minutes of the busiest test hour, once per
fault. Each fault runs from minute 4 to minute 5, except the ghost, which
starts at minute 4 and stays.

| Fault | Scans marked degraded (before fix → after) | Reason shown | GOSPA during fault / 2 min after (m) | False tracks per scan | Recovery |
|---|---|---|---|---|---|
| None (baseline) | 0/16 | none | 286 / 345 (same scans: 330) | 0.44 | n/a |
| Dropout: no scans for 60 s | 1/1 → 1/1 | gap of 64 s | 1,065 / 443 | 0.61 | 20 s |
| Blank: empty scans for 60 s | **0/16 → 15/16** | no detections at all in this scan | 821 / 422 | 0.44 | 20 s |
| Clutter storm: +150 plots per scan for 60 s | **3/16 → 15/16** | N detections in one scan | 1,051 / 417 | 2.2 | 4 s |
| Ghost: false target at 60 m/s | 0/16 → 0/16 | none | 447 / 508 | 0.44 (ghost not counted) | confirmed as a track after 12 s, never flagged |
| Old scan sent again | n/a | refused with HTTP 409 | no effect | 0.44 | n/a |

"16" is the 15 scans in the fault plus the first normal scan after it, which is
correctly back to "ok". No scenario marked any scan degraded outside its fault.
Before and after files: [robustness_before_fix.csv](../results/robustness_before_fix.csv),
[robustness.csv](../results/robustness.csv). The baseline's 0.44 false tracks
per scan are probably short-lived tracks on clutter and aircraft at the edge of coverage.

What it showed:

- **Two gaps found and fixed.** Before the fix, a clutter storm was reported for
  only its first 3 scans. The storm limit grew with the number of tracks,
  including tentative tracks the storm itself had created, so after a few scans
  the storm hid itself. Empty scans weren't reported at all, so a blinded radar
  looked exactly like an empty sky. Both are now reported for the whole fault
  (H3 and H4), with regression tests.
- **Dropout is only flagged after the event.** The service can only react when
  a scan arrives, so it says nothing during the 60 s of silence and warns on the
  first scan after it. A watchdog on the receiving side would be needed to show
  it live (H5).
- **The ghost is the real limit.** A false target that moves like an aircraft
  became a confirmed track in 12 s and was never flagged. Nothing in a
  single-radar, motion-only system can tell it apart from a real aircraft. This
  is why H6 stays High, and why the fix belongs outside this system: cross-checking
  against ADS-B or a second radar.
- Recovery after the dropout and the blank took 20 s, about 5 scans, which is
  the 3-of-4 confirmation rule rebuilding tracks that were lost.
