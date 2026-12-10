# Next steps for Daksh: make the online map trustworthy

**Your job in one line:** the filter and the known-map localiser work in the conditions tested; make SGMH-SLAM hold
under 1 m on a track it has never seen, with real-car sensor noise.

You own estimation and mapping: motion + perception inputs, the ESEKF and hypotheses, consensus and recovery,
uncertainty fusion, mapping and loop closure. Keep using the colour-NN scorer; do not wait for Sakshi's GNN.

## What works now (do not break it)

| Piece | Result | How it was checked |
| --- | --- | --- |
| ESEKF, tuned process noise | 0.034–0.038 m, NEES 2.9–3.3 on 4 held-out tracks | Ideal corrections 0.05–0.30 s late, out of order |
| Delayed-correction replay | Final state identical to the in-line result | Predictions injected during handover; `shift` policy re-integrates nothing under the lock |
| Known map, FSDS | 0.20 m mean, 0.41 m max (dead reckoning 1.59 m) | TrainingMap, 3 m/s, `freeze_map` |
| Slow-loop latency | 19 ms median, 34 ms p95 | Laptop CPU, known map |

Keep `src/sgmh_slam/test/` green (`python -m pytest test/test_esekf.py test/test_landmark_map.py test/test_core_closed_loop.py`).

## Where it breaks

| Online run | SLAM mean error | Dead reckoning |
| --- | --- | --- |
| Headless simulator, perfect ranking | 0.61 m median | — |
| Headless simulator, colour-NN | 1.3–8.6 m | — |
| FSDS, clean sensors | 3.90 m | 1.21 m |
| FSDS, realistic noise (`noise=1`) | 9.55 m | 25.58 m |

```mermaid
flowchart LR
  A["Early wrong pick<br/>(near-tie, periodic straight)"] --> B["ESEKF accepts it<br/>(R too small)"]
  B --> C["Map written from<br/>the wrong pose"]
  C --> D["Next frames ranked<br/>against a shifted map"]
  D --> B
  C --> E["Nothing ever<br/>corrects the map"]
  style E fill:#fee2e2,stroke:#dc2626,stroke-width:2px
```

Three things feed this loop, and they are yours:

1. **No loop closure.** Once the map is shifted, it stays shifted for the whole run.
2. **R is a scaled heuristic, not derived.** `R = r_scale × (kernel covariance + within-mode spread) + floors`, inflated
   on near-ties by `ranking_margin_gain`. With perfect ranking it is still over-confident (NEES 10.8 known map, 12–15 online,
   without scaling). The same cones then update both the pose and the map, so their information is counted twice.
3. **Never run on real sensor data.** All inputs so far are simulated; FSDS's IMU is near-perfect.

## The correct direction

```mermaid
flowchart TD
  R1["1. Derive R from the matched cones<br/>(information of the residuals, map-cone<br/>covariance included)"] --> R2["2. Stop double counting:<br/>pose update and map update<br/>must not reuse the same evidence as independent"]
  R2 --> R3["3. Loop closure:<br/>recognise a revisited place,<br/>correct the map, not only the pose"]
  R3 --> R4["4. Real sensors:<br/>esekf_node on a recorded bag"]
  R4 --> R5["5. FSDS online, noise=1, 2 laps"]
```

1. **R from the measurement, not a knob.** In `sgmh_core.py` (`process` → `_finish`, lines around `r_scale` and
   `ranking_margin_gain`), compute R from the geometry of the matched cones (how well they constrain x, y and yaw),
   adding each map cone's covariance (`LandmarkMap.cov`). Success: NEES 2–5 with oracle ranking and `r_scale = 1`.
2. **No double counting.** Today `on_posterior` writes cones into the map using the pose they just corrected.
   Derive the measurement model and state which pose-map correlations each option keeps or neglects. Adding the
   pose covariance to the cone update (`integrate(pose_cov=...)`) is a conservative approximation, **not** a
   complete solution to pose-map correlation; a joint formulation is the complete one. Do not present another
   inflation factor as the fix.
3. **Loop closure, in two stages.**
   - *Stage 1 (first milestone):* start/end closure. When the car is back near the start (large orange cones, or the
     map region of the first 20 m), match the recent local map against the early map and correct the map and
     trajectory since the start (rigid or pose-graph over keyframes).
   - *Stage 2:* general revisit detection and validation anywhere on the map. Build stage 1 so stage 2 reuses it.
   - Global corrections must not jump the local pose that controls read: apply them to the map / map-to-odom
     transform, or blend them in, and measure the step seen on `/slam/odom`.
4. **Real inputs.** `esekf_node.py` assumes `/imu/data` (rad/s, z up, yaw CCW) and `/ros_can/wheel_speeds` (rpm,
   radius 0.26 m). Check signs, units and timestamps on a recorded bag before tuning anything else.
5. **Evidence on FSDS.** Online with `noise=1` over two laps (the second lap is where loop closure must show).

## Mandatory: find where the remaining error comes from

Even with perfect ranking the online error is 0.61 m median, so ranking is not the only cause. On every frame,
report the **error of the best candidate before scoring** (the oracle-best candidate; `make_inloop_bench.py`
already records each candidate's true error). This separates hypothesis generation from the ranker. Then say which
of these drives the residual, with numbers: hypothesis resolution, propagation, resampling, covariance, or map
distortion.

## Mandatory: measure the async loop

Run with artificially delayed scoring (e.g. sleep 50, 100, 200 ms in the slow loop) and report:
`/slam/odom` publication jitter, the longest gap in prediction, and the longest time `predict()` waits on the lock.

## Mandatory: map quality, not cone count

Against simulator ground truth: map precision and recall, duplicate landmarks, wrong colour or wrong associations,
and landmark position error (mean, p95).

## Experimental: the multi-hypothesis design

Separate work package; report each as an experiment with the current behaviour as baseline:

- covariance-aware hypothesis generation;
- hypothesis diversity over time, premature convergence, resampling quality;
- recovery when all five candidates are poor, and adaptive expansion of the search region;
- winner selection (current baseline) vs mode-aware weighted consensus. Note: plain weighted consensus lagged the
  best candidate by about 0.45 m in earlier runs, which is why winner selection is the baseline.

## Pass / fail targets

| Test | Today | Target |
| --- | --- | --- |
| Headless online, colour-NN, 4 tracks (gentle/technical × 2 seeds) | 1.3–8.6 m | median < 1.0 m, worst < 2.0 m |
| Oracle ranking, NEES with `r_scale = 1` | 10.8 known map, 12–15 online | 2–5 |
| FSDS online, `noise=1`, 2 laps, mean / max | 9.55 m / — | < 1.0 m / < 2.0 m |
| FSDS known map | 0.20 m | no worse |
| Filter alone, held-out | 0.034–0.038 m, NEES 2.9–3.3 | no worse |
| Oracle-best candidate error, online | not measured | reported per frame, with the cause of the residual |
| Map precision / recall vs ground truth | not measured | reported; > 95% / > 90% online |
| Step on `/slam/odom` at a loop closure | — | < 0.1 m |
| `predict()` lock wait with 200 ms scoring delay | not measured | reported; max < 5 ms |

Every number in a PR: the command, the config, the seeds, raw metrics, the dead-reckoning number on the same run, and
the failure cases. Do not relax a target to make a test pass.

## How to run

```bash
# headless loop (no ROS): the core is sgmh_core.SgmhLocaliser + async_esekf.AsyncEsekf;
# tools/gnn_bench/make_inloop_bench.py shows the full loop in ~60 lines (record() function)

# FSDS (start FSDS 2.2.0 on TrainingMap first; settings: tools/fsds/settings_lowload.json -> ~/Formula-Student-Driverless-Simulator/settings.json)
python tools/fsds/run_fsds.py map=online noise=1 seconds=180 v_target=3 planner=lapline
python tools/fsds/debug_view.py tools/fsds/runs/<run> live=1     # cones seen, map, corrections, path, controls
python tools/fsds/summarize.py tools/fsds/runs/<run>
# any core parameter from the command line: core.r_scale=5 core.ranking_margin_gain=10

# without FSDS
python tools/fsds/run_fsds.py fake=1 map=online planner=midline seconds=60
```

`planner=lapline` needs tel_soum_integration's `src/pathplanning` (the `sgmh-fsds-integration` branch, or set
`RMS_INTEGRATION=<checkout>`).
