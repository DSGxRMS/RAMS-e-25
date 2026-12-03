# Path planning changes and next objectives

Branch `tel_soum_integration` · Ground-truth EUFS Small Track, comp_2021, garden_light and skidpad · Updated 4 December 2026

The branch has four planners, all publishing the same `/path_points` message, so the controller needs no change. **`pp_tls`** (v1) is the team planner `pp_node_skidpad` with **Predictive Corridor Delaunay (PCD)** tried first on every tick. **`pp_tels_new`** (v2, `stack_tels_new.launch.py`) adds route memory, hairpin-tip following, a curvature-limited line and the orange-gate fix; on Small Track (run `20261125-233516`) every message was a full PCD path, with no path jump over 1 m and no contact, lap 20.6 s at the 6 m/s cap (v1: 20.3 s at 6.5 m/s). **`pp_skidpad_tels`** (`stack_skidpad.launch.py`) fits the rule skidpad layout to the cones and drives the figure of eight on an inner line (1.0 m from the mapped inner cones, compensated for the controller's outward drift), then brakes on the exit and stops in the stop area. Since 3 Dec it uses the untimed first lap of each circle to map the real cones and drives the timed lap on a line built from them (teach & repeat), with a clearance guard against displaced cones; last Gazebo runs (27 Nov): no or 2 cone contacts, stop 18.7–19.3 m after the crossing (stop area 16–21 m), timed laps 12.1–12.5 s / 12.9–13.1 s. **`pp_lapline`** (`stack_lapline.launch.py`, 4 Dec, offline-tested only) merges the `pp_tls` corridor with `pp_shadow_only` (branch `abhi_pp`): FOV 3 m ahead of the car (11 m, 60°) running along the centreline, widened on a side with too few cones, and a remembered weighted centreline ("lapline") that continues the path beyond what is seen. `pp_node_skidpad` itself is unchanged and still launched by `stack.launch.py`. The bird view shows a steering-direction indicator. The hairpin failures on comp_2021 and garden_light are mainly controller limits (20° steering cap, corner speed, a 0.45–0.5 m steady offset on constant-radius turns), handed to controls with the racing-line study.

## How the planner works

### What it is for

The team Delaunay planner connects blue and yellow cones it can currently see. In a bend, one wall often leaves the camera sector before the other: the inside cones are hidden, the Delaunay triangles collapse, and the path is short, kinked or missing. PCD keeps the Delaunay idea and adds four things to it: a memory of cones already seen, walls traced as ordered chains, a prediction of where a wall continues into the blind part of a bend, and virtual partner cones where one wall is missing. Any scene PCD cannot handle well is handed back to the original team logic.

### Files

| File | Role |
| --- | --- |
| [pp_tls.py](src/pathplanning/pathplanning/pp_tls.py) | The node. Lines up to the `PCD PLANNER` banner are the embedded PCD planner (pure NumPy/SciPy, no ROS). The rest is `pp_node_skidpad` unchanged, plus `_try_pcd`, `_update_color_side`, `_cut_at_walls`, `_set_pcd_plot` and `_publish_debug`. |
| [pp_tels_new.py](src/pathplanning/pathplanning/pp_tels_new.py) | Version 2 of `pp_tls` as its own node `pp_tels_new`. The "v2" items in this section apply only to it. |
| [stack_tels_new.launch.py](bringup/launch/stack_tels_new.launch.py) | `stack_tls.launch.py` with `pp_tels_new` in place of `pp_tls`. |
| [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py) | Skidpad-only planner `pp_skidpad_tels`: fits the rule layout (two circles) to the cones and publishes the exact reference. Same topics as `pp_tls`. |
| [stack_skidpad.launch.py](bringup/launch/stack_skidpad.launch.py) | `stack_tls.launch.py` with `pp_skidpad_tels` in place of `pp_tls`. |
| [pp_lapline.py](src/pathplanning/pathplanning/pp_lapline.py), [lapline_core.py](src/pathplanning/pathplanning/lapline_core.py), [pcd_base.py](src/pathplanning/pathplanning/pcd_base.py), [stack_lapline.launch.py](bringup/launch/stack_lapline.launch.py) | Merged planner `pp_lapline`: ROS node, planner (no ROS), the PCD planner of `pp_tls` copied unchanged as its base class, and the stack launch file. |
| [birdview_lapline.py](tools/birdview_lapline.py) | Bird view for `pp_lapline`: the planner's real FOV (3 m ahead, along the centreline) and shadow sectors, shadow cones, remembered wall cones, midpoints and lapline coloured by weight, this tick's centreline, LAPLINE panel block. |
| [make_skidpad_perturbed.py](tools/make_skidpad_perturbed.py) | Builds an EUFS track `skidpad_p<seed>`: the EUFS skidpad with a few cones moved by a Gaussian offset (optionally one whole circle shifted), to test the skidpad planner against an imperfect layout. |
| [pp_node_skidpad.py](src/pathplanning/pathplanning/pp_node_skidpad.py) | Team planner. Not edited. Its NORMAL/FALLBACK/big-orange logic is copied into `pp_tls` and used as the fallback. |
| [setup.py](src/pathplanning/setup.py) | Entry point `pp_tls = pathplanning.pp_tls:main`. |
| [stack_tls.launch.py](bringup/launch/stack_tls.launch.py) | `stack.launch.py` with `pp_tls` (node name `pp_tls`) in place of `pp_node_skidpad`. Same parameters, including `topics.odom_in: /slam/odom_raw`. |
| [birdview_skidpad.py](tools/birdview_skidpad.py) | The bird view plus a skidpad scoreboard: time of each circle in both tries, current lap, cones hit (Gazebo contacts) and the estimated result. |
| [birdview.py](tools/birdview.py) | Read-only bird's-eye viewer. Draws cones, car trail, `/path_points`, the controller's tracked path and rollouts, and the PCD internals from `/pp/debug_markers` and `/pp/mode`. A steering gauge shows commanded and applied front-wheel angle against the 20° controller cap and 29.8° EUFS lock; the car is drawn with its front wheels turned and the arc it would drive at the commanded steering. |

Dependencies: `rclpy`, `nav_msgs`, `geometry_msgs`, `eufs_msgs`, `std_msgs`, `visualization_msgs` (optional, debug topics are skipped without it), NumPy, SciPy (`Delaunay`, `cKDTree`, `splprep`), Matplotlib (optional live plot).

### Inputs and outputs

| Topic | Type | Direction | Use |
| --- | --- | --- | --- |
| `/slam/odom_raw` (param `topics.odom_in`) | `nav_msgs/Odometry` | in | Car position and heading in `map` |
| `/slam/map_cones` (param `topics.map_in`) | `eufs_msgs/ConeArrayWithCovariance` | in | Blue, yellow, orange, big orange and (v2) unknown-colour cones. The SLAM node publishes only cones near the car. On comp_2021 colours arrive only within about 15 m; farther cones are `unknown_color` |
| `/path_points` (param `topics.path_out`) | `nav_msgs/Path` | out | Frame `map`, car pose first, then the path at 0.5 m spacing. BEST_EFFORT. Timer at `publish.rate_hz` (20 Hz) |
| `/pp/mode` | `std_msgs/String` | out | JSON `{mode, reason, width, left, route, route_jump_m, confirmed_m, kappa_max, r_min_m, tight_for_20deg, tight_for_full_lock, unknown_used, min_curvature}` |
| `/pp/debug_markers` | `visualization_msgs/MarkerArray` | out | Walls, predicted cones, virtual cones, unknown-colour cones used (grey), midpoints (PCD) or Delaunay edges (fallback). Also works in RViz |

All `pp_node_skidpad` parameters are kept. New parameters:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `pcd.enable` | `True` | `False` gives exactly the `pp_node_skidpad` behaviour |
| `pcd.color_mode` | `auto` | `auto` decides which colour is the left wall; `blue_left` / `blue_right` force it |
| `pcd.track_width_m` | 3.0 | Start value, or the fixed width when `measure_width` is off |
| `pcd.measure_width` | `True` | Measure the width from blue–yellow pairs (clipped to 2.5–6 m). Small Track measures 4.1–4.6 m |
| `pcd.use_memory` / `use_prediction` / `use_completion` | `True` | Switch the three PCD additions on or off |
| `pcd.smoothing` | 0.4 | Spline smoothing factor per point |
| `pcd.wall_margin_m` | 0.75 | Internal wall-clearance check on the smoothed path |
| `pcd.min_path_points` / `pcd.min_path_length_m` | 5 / 3.0 m | Shorter PCD paths go to the fallback |
| `pcd.cone_clearance_m` | 0.5 | Final cut against every real cone and wall segment (0 = off) |
| `pcd.defer_orange_count` | 4 | Orange-scene threshold (0 = never hand over) |
| `pcd.orange_policy` | `validate` | v2. `validate`: with ≥ `defer_orange_count` orange cones, hand over only if fewer than 2 blue/yellow cones are in the sector. `defer`: v1 behaviour (always hand over) |
| `pcd.use_unknown` | `True` | v2. Unknown-colour cones may extend a wall (see step 4) |
| `pcd.min_curvature` | `True` | v2. Curvature-limited line inside the corridor (step 8) |
| `pcd.fit_through_car` | `False` | v2. `False`: the spline is fitted through the midpoints only and joined to the car by a straight piece. `True`: v1 behaviour |
| `route.enable` | `True` | v2. Route memory on every published path (step 11) |
| `route.max_jump_m` / `route.hold_ticks` / `route.switch_ticks` / `route.reset_jump_m` | 1.0 m / 10 / 3 / 5.0 m | Route memory limits |
| `gate.min_width_m` / `gate.max_width_m` | 2.5 / 6.5 m | v2. Big-orange gate: the two side centroids must be this far apart |
| `debug.publish` | `True` | Publish `/pp/mode` and `/pp/debug_markers` |

### What happens on every tick

1. **Fallback gate.** Before the colour side is known, the original NORMAL/FALLBACK logic runs. With 4 or more orange or big orange cones in the camera sector (start line, skidpad lanes) it also runs, but (v2, `orange_policy: validate`) only when fewer than 2 blue/yellow cones are in view; otherwise PCD plans through the gate. The colour side is updated before this check (v1 skipped the update on orange ticks). In the team logic, a big-orange gate is used only when big cones are present on both sides of the car, 2.5–6.5 m apart; its point is the midpoint of the two side centroids.
2. **Colour side.** The SLAM map in this stack has blue on the car's right. With `pcd.color_mode: auto`, the mean lateral offset of blue and yellow cones 0–15 m ahead decides the left wall. The decision latches after 5 agreeing ticks and flips only after 40 disagreeing ticks, which also resets PCD memory.
3. **Sector and memory.** Cones inside the planner sector (vertex 5 m behind the car, 30 m radius, 60°) are merged into a memory (0.6 m merge radius, forgotten after 40 m of driving without a sighting). Planning uses remembered cones from 4 m behind to 25 m ahead, so a cone that has left the sector still shapes the corridor.
4. **Walls.** Each colour is chained into an ordered wall by walking same-colour Delaunay edges forward from the car: an edge must be at most 6.5 m long and turn at most 70°. Where Delaunay offers nothing, a shorter (5.5 m) and straighter (40°) nearest-neighbour step is allowed. The chain stops when the turn changes by more than 45° from the previous step. v2: when both rules fail, a short step (≤ 2 m) may turn up to 110° in the direction the wall is already turning, if the cone is not back near the earlier part of the wall. This follows the inner tip of a hairpin (comp_2021: R ≈ 1.3 m, cones ≈ 1 m apart). v2: after the width is measured, each wall may be extended with unknown-colour cones (wider sector: 26 m, 170°): a step of 0.5–5.5 m, turn ≤ 40°, turn change ≤ 45°, 0.6–1.6 w from the other wall, at most 6 per wall, cheapest step first. Their midpoints weigh 0.8 with a real cone, 0.7 with another unknown cone.
5. **Prediction.** If a wall leaves the sector in a bend, its last cones give a curvature and a curvature trend. One cone is placed along a clothoid continuation, with the bend capped at 60° and the radius limited to 2.8–40 m (v1: 45°, 3.5 m). v2: a wall that already turns tighter than 1.25 / 2.8 m⁻¹ is not continued, because the capped, wider arc bulged into the lane at the comp_2021 hairpin tip. The guess is rejected if it would come within 0.6 w of the other wall, or if both walls are guessed to bend in opposite directions.
6. **Corridor completion.** Where a cone has no partner within 1.35 w on the other wall, a virtual cone is placed one track width away along the wall's inward normal. It is skipped in tight bends (|κ|·w ≥ 0.9), where the offset would land past the centre.
7. **Midpoints.** Real, predicted and virtual cones are triangulated again. Only blue–yellow edges between 0.55 w and 1.75 w long are kept. Each midpoint carries a weight: 1.0 for real–real, 0.6 for real–virtual, 0.3 when a predicted cone is involved.
8. **Ordering and smoothing.** Midpoints are ordered greedily from the car with a 7 m maximum hop and a 60° maximum turn per step. A weighted smoothing spline (factor 0.4 × points) is fitted through the midpoints (v2: not through the car) and resampled at 0.5 m; a straight piece joins the car to it. v2: if the path bends more than 0.12 m⁻¹ anywhere, lateral offsets along the normals are chosen by bounded least squares to minimise the second differences (≈ curvature), staying 1.0 m inside the walls and at most 2 m from the original line, with the car point fixed (after KA-RaceIng's online minimum-curvature line). If the line comes within 0.75 m of a traced wall or virtual cone in the first 15 m, the original fit is tried, then the unsmoothed chain, or the path is cut before the problem. v2: when the car itself is closer than 0.75 m to a wall, the required clearance starts at the car's own clearance and grows 0.5 m per metre, so a path leading away from the wall is allowed.
9. **Final wall cut.** The path is cut at the first point closer than 0.5 m to any real cone or any same-colour Delaunay edge under 6.5 m, whether or not PCD traced that wall. v2: the same ramp from the car's own clearance applies.
10. **Publish or hand over.** Paths with at least 5 points and 3 m are published. Otherwise the original logic runs for that tick. `/pp/mode` records which mode was used and why.
11. **Route memory (v2).** Every outgoing path (PCD or team logic) passes a filter. Team-logic paths are first resampled at 0.25 m and cut at real cones and wall segments, because their points are 2–6 m apart and a segment could jump a cone row. The new path replaces the previous route when it has ≥ 4 points and ≥ 3 m and its point 4 m ahead moved ≤ 1.0 m. Otherwise the previous route, trimmed to the car and re-cut against the cones, is kept for up to 10 ticks (0.5 s at 20 Hz). A different route is taken once it has persisted for 3 ticks, or when the hold runs out. A car jump > 5 m (simulator reset) clears the route and PCD's memory. `/pp/mode` reports the state (`new`, `follow`, `hold n/10`, `switch`, `no route`), the jump, the confirmed distance (path length backed by perceived cones), the published route's peak curvature and whether it is tighter than R 4.34 m (controller's 20° cap) or R 2.76 m (EUFS full lock).

### Which problems each part addresses

| Problem | Seen as | Part that handles it |
| --- | --- | --- |
| Inside wall hidden in a bend | Short or kinked path at turn-in | Memory (3), prediction (5), virtual cones (6) |
| Only one wall visible | No blue–yellow edges at all | Virtual cones (6) |
| Delaunay edges across the track or to a far part of the track | Path jumping sideways | Wall chaining rules (4), edge length window (7), turn limit (8) |
| Smoothing cutting a corner into a wall | Path through cones | Spline wall check (8), final wall cut (9) |
| Map colours swapped relative to the car | Mirrored corridor | Colour latch (2) |
| Start line, skidpad lanes, orange-only scenes | PCD has no blue/yellow structure | Fallback gate (1) |
| Hairpin inner tip tighter than the chaining limits | Wall stops at the tip, guessed arc bulges into the lane, path cut at the apex | Tip steps (4), no capped prediction (5) |
| Path changes shape between ticks, or the fallback jumps a cone row | Jump of the look-ahead point | Route memory (11) |
| Path bends through an off-line car or is tighter than needed | Curvature spikes at the start or apex | Fit without the car, curvature-limited line (8) |
| Wrong 3 m width assumption on a 4.8 m track | Virtual cones inside the track | Width measurement (`pcd.measure_width`) |

### Run and compare

```bash
rams_abh && MPLBACKEND=Agg ros2 launch bringup stack_tls.launch.py   # PCD planner v1
rams_abh && MPLBACKEND=Agg ros2 launch bringup stack_tels_new.launch.py   # PCD planner v2 (pp_tels_new)
rams_abh && ros2 launch bringup stack_skidpad.launch.py              # skidpad map only (pp_skidpad_tels)
rams_abh && python3 tools/birdview_skidpad.py                        # skidpad viewer with circle times and cones hit
rams_abh && MPLBACKEND=Agg ros2 launch bringup stack.launch.py       # team planner
rams_abh && python3 tools/birdview.py                                # viewer
```

`MPLBACKEND=Agg` turns off the planner's own Matplotlib window. That window costs about 50 ms per tick and held the planner to 7.5–10 Hz. Run one planner at a time.

## Next objectives

| Order | Objective | What to build or test | Evidence to collect |
| --- | --- | --- | --- |
| 1 | **Matched comparison with the team planner** · PP-01 | Run `stack.launch.py` and `stack_tls.launch.py` from fresh worlds with the same `V_MAX`, seed and GUI settings. Keep RViz and the planner plot closed. | Lap time, cross-track p95 and max, closest cone, contact count or unknown coverage, planner dropouts, pseudo-path feeds, recovery time. |
| 2 | **Reduce the turn-in cross-track spike** · PP-02 | Inspect `/pp/debug_markers` at the three Small Track bends where the spike repeats. Measure how far the published path moves between consecutive ticks at turn-in. Test a cap on path change per tick or a longer prediction once the inside wall is confirmed. | Path jump between ticks, cross-track error at turn-in, heading error, controller horizon in use. |
| 3 | **Planner rate** · PP-03 | Confirm 20 Hz with `MPLBACKEND=Agg`. Profile `_try_pcd` and `_cut_at_walls` on the laptop. | `/path_points` rate, tick time p50/p95 in wall and simulation time. |
| 4 | **Short and invalid messages** · PP-04 | Fixed in v2 and confirmed in Gazebo on Small Track (`20261125-233516`: 730/730 full PCD paths, no jump > 1 m). Still to do: log `/pp/mode` in the run recorder. | Jumps > 1 m of the 4 m look-ahead point, short messages with mode and reason. |
| 4a | **Verify v2 in Gazebo** | Small Track done (no regression, see the v2 entry). Still to run: comp_2021 and boa_constrictor with `stack_tels_new.launch.py`, same controller build as v1. Watch `route` and `tight_for_20deg` in `/pp/mode`. | Lap time, cross-track to the true centreline, contacts, `/pp/mode` states, hold/switch counts. |
| 4b | **Planning when the car is off the corridor** | comp_2021 replay and garden_light run (`20261125-234324`): once the car left the corridor, PCD found no path and the team logic aimed at other lanes; route memory switched to it after 3 ticks. Hold a PCD route against team paths until the hold expires, measure the hold in time instead of ticks, plan from the car's projection onto the last route, allow a larger first turn inside a U-turn. | Frames with no or cut paths after an excursion. |
| 5 | **Skidpad mode** | `pp_skidpad_tels` runs clean in Gazebo (inner line, drift compensation, stop in the stop area). Teach & repeat (3 Dec) to confirm in Gazebo on `skidpad_p<seed>` tracks: `/pp/mode` `learned` and `guard_max_m`, contacts per phase, timed laps vs 4fecf87. Then: the car still drives R 8.8–9.0 m on a published 7.9–8.1 m; the remaining lap-time gain needs the controller's steady offset < 0.25 m (controller requirement R1). | Fit RMS and lock time from `/pp/mode`, cross-track on the circles, phase sequence, contacts. |
| 5a | **Merged planner `pp_lapline`** · PP-06 | First Gazebo runs on Small Track, boa_constrictor, comp_2021 with `stack_lapline.launch.py`; compare with `stack_tls.launch.py` on the same controller build. Watch `/pp/mode` (`fov_left/right`, `shadow_bands`, `lapline_w`) and `/pp/debug_markers`. Open: hairpins (offline: fails like `pp_tls` on hairpins_increasing_difficulty and garden_light), and whether the 3 m / 11 m FOV is worth its cost (offline it costs `pp_tls` 3-4 of 10 tracks). | Lap 1 / lap 2 time, contacts, frames without a path, lapline weight counts, path length. |
| 6 | **Racing line** | Global minimum-curvature line (TUM QP) for mapped laps and the skidpad, same `/path_points` format plus curvature and planned speed (`/pp/path_info`, to agree with controls). Modelled gain at today's limits: 9.4% Small Track, 15.8% boa_constrictor, 2.7% skidpad. Needs map closure first for trackdrive, and controller requirements R1–R4 (handoff package `racing_line_controls_handoff`). | Lap time vs the centreline on the same controller build, closest cone, contacts. |
| Later | **Robustness** | Test with simulated perception (noise, missed cones, colour errors) instead of ground truth. Repeat the matched comparison. | Off-track frames, dropouts, closest cone under each noise level. |

## Implemented changes

The seven 4 December 2026 entries arrive in seven commits on top of the five 3 December 2026 commits, which sit on top of `4fecf87`. The skidpad entries dated 27 November 2026 arrive in one commit, the first after `c253aba`. All entries below them, down to `2efe7c6`, arrive in `c253aba`, the first commit after `6c9b47a` (26 November 2026). They are kept as separate entries because each solved a different problem.

### 4 Dec 2026 · `pp_lapline`: only cones seen inside the FOV are remembered and used

**Why.** User: restrict the planner to the cones in its FOV; do not use the rest of the SLAM map.

**What changed.**
- New `fov_only` (default True): of each map message only the cones inside the FOV or its shadow extension are merged into the planner's memory; nothing else of the SLAM map is used. The FOV and shadow then select from this memory (so a cone seen in the FOV and dropped by perception a moment later is kept).
- `memory_window` default back to "prev": the walls use the FOV and shadow cones plus the 2 remembered cones before the nearest visible one per wall (the original request). "all" stays as an option.
- The FOV origin / axis is computed once per tick and used for both selections.
- Bird view: the node publishes the remembered cones (`mem_blue`, `mem_yellow`); `birdview_lapline.py` puts a white dot on every cone the planner remembers, so cones in the SLAM map that the planner does not use are visible as cones without a dot.
- Launch file: `fov_only` True, `memory_window` "prev".

**Files.** [lapline_core.py](src/pathplanning/pathplanning/lapline_core.py), [pp_lapline.py](src/pathplanning/pathplanning/pp_lapline.py), [stack_lapline.launch.py](bringup/launch/stack_lapline.launch.py), [birdview_lapline.py](tools/birdview_lapline.py).

**Verification.** Replay of run `20261204-005207`: sideways path jumps p95 0.15 m (unchanged) but 34 jumps > 0.3 m (was 23 with the whole map and "all"); path offset from the track centre 3-10 m ahead lap 1 0.15 m, lap 2 0.18 m (was 0.18 / 0.24); mean path weight lap 2 0.99. Offline closed loop, 10 tracks: 5 clean + rand (was 6 + rand); its_a_mess now has 4 contacts on lap 2. Cost of the restriction, accepted by request; `fov_only` False with `memory_window` "all" gives the previous behaviour.

### 4 Dec 2026 · `pp_lapline`: lap 2 follows the higher-weight lapline

**Why.** User, from the bird view of run `20261204-005207`, lap 2: one wall was connected through ~5 remembered yellow cones outside the FOV while the blue side had virtual ("ghost") cones. The planner can only remember cones the SLAM map has published; where perception never saw a wall on lap 1 the corridor completion puts virtual cones there again on lap 2, and the published path was this frame's centreline (with the 0.6 weight of virtual midpoints) even where the lapline of lap 1 had weight 1.0 points. The lapline was only used beyond the end of the centreline.

**What changed.** `prefer_lapline` (default True): where the lapline has a higher weight than this frame's centreline within `replace_m` (more than 1 m ahead of the car), the published path takes the lapline points there, then one weighted smoothing spline (knots every ~1 m) through the result, then the extension along the lapline as before. `/pp/mode`-side debug value `from_lapline` = samples taken from the lapline.

**Files.** [lapline_core.py](src/pathplanning/pathplanning/lapline_core.py), [pp_lapline.py](src/pathplanning/pathplanning/pp_lapline.py), [stack_lapline.launch.py](bringup/launch/stack_lapline.launch.py).

**Verification.** Replay of run `20261204-005207` (lap 2 from frame 945): mean weight of the published path on lap 2 0.877 -> 0.994 (lap 1 unchanged 0.92); path offset from the track centre 3-10 m ahead 0.20 -> 0.24 m on lap 2; sideways path jumps unchanged (p95 0.15 m). Offline closed loop: the same 6 tracks clean as before (+ rand), comp_2021 still failing.

### 4 Dec 2026 · `pp_lapline`: option to start the path on the centreline (`anchor_car`)

**Why.** Gazebo runs `20261204-000617` (Small Track) and `20261204-005207` (larger track, 29 contacts), both with the controller build that has corner braking + preview: every contact was a yellow cone. In both, the published path 5-8 m ahead was centred (mean offset 0.00 / +0.02 m towards yellow), but the car sat on average +0.66 / +0.41 m towards yellow (p90 +1.26 / +1.16 m), cross-track to the path mean -0.13 m (car right of its path). The path starts at the car, so near the car it follows the car's offset (+0.43 / +0.26 m at 1 m ahead) and pulls back only slowly. The 25 Nov Small Track runs (older controller build, `pp_tels_new`) had the car at -0.32 m (towards blue) without contacts. The bias comes from the car / controller; the planner can at most stop re-anchoring the path to it.

**What changed.** New parameter `anchor_car` (default True = unchanged, as `pp_tls`). False: the centreline spline runs through the midpoints only (extended back level with the car along its first segment, samples behind the car dropped), so a car that drifted off the centre gets a path along the centre; the node still puts the car pose first. In the launch file, set to True.

**Files.** [lapline_core.py](src/pathplanning/pathplanning/lapline_core.py), [pp_lapline.py](src/pathplanning/pathplanning/pp_lapline.py), [stack_lapline.launch.py](bringup/launch/stack_lapline.launch.py).

**Verification.** Offline closed loop (pure pursuit, with and without a 1.5° steering bias), small_track, boa_constrictor, fsd_1, peanut: clean either way; pure pursuit already returns to the path, so the offline model cannot show the MPPI offset or whether `anchor_car` False helps. To test in Gazebo, next to a `stack_tls.launch.py` run on the same controller build.

### 4 Dec 2026 · `pp_lapline`: shadow extension back to 40° at most

**Why.** User, from the bird view of the next Gazebo run: the shadow sector reached almost 180° on one side; it should be at most 40°. The whole-side extension of `0716e29` was my reading of "full when none".

**What changed.** `shadow_full_when_none` default False: a side with <= 1 cone in the FOV gets +40° (both sides when neither has a cone), never more. The whole-side mode stays as an option. Launch file sets it explicitly.

**Files.** [lapline_core.py](src/pathplanning/pathplanning/lapline_core.py), [stack_lapline.launch.py](bringup/launch/stack_lapline.launch.py).

**Verification.** Offline closed loop: small_track, boa_constrictor, fsd_1, fsd_3, peanut, its_a_mess all clean, same lap times as with the whole side; replay of run `20261204-000617`: path jumps unchanged (p95 0.15 m, 8 > 0.3 m).

### 4 Dec 2026 · `pp_lapline`: FOV on the cone memory, steadier path (first Gazebo run)

**Why.** First Gazebo run of `c20f2ef` (Small Track, run `20261204-000617`): 19 cone contacts, all yellow, all on the outside of left bends (x 16-20 m, y -2..7 m; and further round the lap). Findings from the recorded data and a replay of it through the planner:
- The SLAM map in the stack carries only the cones perception sees at the moment (0 blue cones in the message at frame 130). `pp_lapline` applied its FOV to that message, so the inner wall vanished in bends; the FOV and shadow must work on the planner's cone memory.
- The published path was centred where the contacts happened (3-8 m ahead: 1.7-2.0 m from yellow, 1.9-2.2 m from blue), but the car sat 0.6-1.0 m from the yellow cones with the steering command at 0.33 rad (the controller's 20° cap) for ~3 s: the car could not follow the bend at that speed. Controller-side issue, same as the earlier hairpin notes.
- The path moved sideways between ticks twice as often as `pp_tls` (look-ahead point at 4 m vs the previous path: p95 0.27 m, 19 moves > 0.3 m; `pp_tls` replay 0.13 m, 9). Causes, from replays: walls from only 2 remembered cones per wall (`remember_prev` alone: p95 0.84 m) and the FOV following the last path (feedback: path change -> FOV moves -> other cones -> path change).

**What changed.**
- Every cone of the map message goes into memory first; the FOV and the shadow select from the memory.
- `memory_window` default "all": the walls use the FOV and shadow cones plus the remembered cones 4 m behind to 25 m ahead (pp_tls window), which contains the cones before the first visible one. "prev" (2 per wall, as first asked) stays as an option.
- FOV origin and axis low-pass filtered in the car frame (`axis_smoothing` 0.8).
- Shadow: a side with NO cone in the FOV gets its whole side (up to 150° from the axis, cones ahead of 1 m behind the car), "full when none"; a side with 1 cone still gets +40°.
- New parameters in the node: `axis_smoothing`, `shadow_full_when_none`, `shadow_full_deg`; launch file sets `memory_window` "all".

**Files.** [lapline_core.py](src/pathplanning/pathplanning/lapline_core.py), [pp_lapline.py](src/pathplanning/pathplanning/pp_lapline.py), [stack_lapline.launch.py](bringup/launch/stack_lapline.launch.py).

**Verification.** Replay of run `20261204-000617` (recorded map messages and poses): sideways move of the 4 m point p95 0.27 -> 0.15 m, moves > 0.3 m 19 -> 8 (`pp_tls` 0.13 m, 9); path beyond 2.5 m closer than 0.75 m to a cone in 12 of 497 frames (`pp_tls` 27 of 506). Offline closed loop, 10 tracks: 6 clean + rand clean (was 5 + rand with "prev"), path 22-28 m instead of 17-19 m; also with a map that carries only the cones in view (as in Gazebo). The contacts in this run came mostly from the car running wide at the steering cap, so a planner change alone may not remove them; Gazebo to confirm.

### 4 Dec 2026 · Tool: bird view for `pp_lapline`

**Why.** User request: a bird view that shows what `pp_lapline` changed. `birdview.py` draws a fixed FOV wedge (5 m behind the car, 30 m) and knows only the `pp_tls` debug data.

**What changed.**
- New `tools/birdview_lapline.py` (subclass of `birdview.py`, which is unchanged): the planner's real FOV from `/pp/mode` (origin 3 m ahead along the centreline, 11 m, 60°, white) and the shadow extension (magenta, dashed); shadow cones (magenta rings); the remembered cones added to each wall (white x); midpoints and the lapline coloured by weight (green 1.0, yellow 0.8, orange 0.6, red 0.3); this tick's centreline (green dashes); walls, predicted and virtual cones as in `birdview.py`. Panel: FOV axis source and cones per side, track width, shadow side and cones, safety check, lapline points by weight, points added / replaced, cones remembered. Key `l` hides the lapline.
- `pp_lapline.py` debug output for it: `/pp/mode` gains `mode` LAPLINE, `left` BLUE/YELLOW and `fov` (origin, axis, radius, angle, bands); `/pp/debug_markers` uses one namespace per layer (`lapline_10/08/06/03`, `mid_10/08/06/03`, `left_wall`, `right_wall`, `prev_cones`, `shadow_cones`, `predicted`, `virtual`, `midpoints`, `centreline`), the names `birdview.py` already reads for walls / predicted / virtual cones.

**Files.** [birdview_lapline.py](tools/birdview_lapline.py), [pp_lapline.py](src/pathplanning/pathplanning/pp_lapline.py), [lapline_core.py](src/pathplanning/pathplanning/lapline_core.py) (shadow cones in the debug data).

**Verification.** Rendered offline from the node's own `/pp/mode` and marker output (stub ROS, fsd_1 after 23 m and Small Track): all layers drawn, panel block in place above the steering dial. Not run against Gazebo yet.

### 4 Dec 2026 · New planner `pp_lapline`: pp_tls corridor + pp_shadow_only lapline

**Why.** User request: a new planner merged from `pp_tls` and `pp_shadow_only` (Abhi, branch `abhi_pp`, `1eb1a55`). FOV origin 3 m in front of the car, radius 11 m, angle unchanged (60°). From `pp_tls`: curvature prediction with the last 1-2 remembered cones before the nearest visible one, the virtual cones unchanged, walls from Delaunay, Delaunay midpoints, weighted spline sampled into many points. From `pp_shadow_only`: FOV extended on the side with <= 1 cone (both when none), FOV tangent to the centreline, remembered centreline ("lapline") with overlap filtering, shadow points added to it, all centreline points and cones remembered. Weights: real-real 1.0, one predicted 0.8, one virtual 0.6, predicted-virtual 0.6, the same for the spline samples; lower-weight remembered points near the new line replaced by higher-weight ones.

**What changed.** New files only; `pp_tls` and every other planner are untouched.
- `pcd_base.py`: the PCD planner of `pp_tls` (`PCDPlanner`, `PCDConfig`, helpers) copied unchanged, so it can be a base class without importing the `pp_tls` node.
- `lapline_core.py` (no ROS): `LaplinePlanner(PCDPlanner)`. Per tick: FOV + shadow bands (cones there treated as real) -> memory merge (every cone kept for the run) -> walls from the FOV / shadow cones plus 2 remembered cones before the first visible one per wall -> pp_tls width, clothoid prediction, virtual cones, Delaunay midpoints (unchanged) with the new weights -> pp_tls greedy order + weighted spline, sampled every 0.2 m, each sample with the weight of its stretch -> pp_tls wall check -> lapline merge -> published path = this frame's centreline continued along the lapline up to 20 m -> pp_tls cut at real cones / walls (0.5 m).
- Lapline rule: a new sample within `overlap_m` (1.0) of a remembered point is the same stretch and is dropped; remembered points with a lower weight within `replace_m` (1.0) of the new line are moved onto it and take its weight; the rest is added; remembered points within 0.6 m of a mapped cone are deleted.
- `pp_lapline.py`: ROS node, same topics as `pp_tls` (`/slam/map_cones`, odometry, `/path_points`, first pose = car), pp_tls colour-side latch, all settings as `lapline.*` parameters, `/pp/mode` (planner LAPLINE, FOV counts, shadow bands, lapline size and weights) and `/pp/debug_markers` (lapline by weight, FOV, predicted / virtual cones, midpoints). Entry point `pp_lapline` in `setup.py`, `stack_lapline.launch.py` = `stack_tls.launch.py` with `pp_lapline`.
- Choices that differ from the request, from the offline tests: overlap and replace radius 1.0 m instead of 0.1 m (0.1 m leaves parallel strands and twice the points, half of them low-weight, same driving result); the published path is the current centreline extended by the lapline (publishing the lapline alone drops the clean tracks from 6 to 3, because the lapline has gaps where a frame had no centreline). Both are parameters (`replace_m`, `overlap_m`, `publish`).

**Files.** [pcd_base.py](src/pathplanning/pathplanning/pcd_base.py), [lapline_core.py](src/pathplanning/pathplanning/lapline_core.py), [pp_lapline.py](src/pathplanning/pathplanning/pp_lapline.py), [setup.py](src/pathplanning/setup.py), [stack_lapline.launch.py](bringup/launch/stack_lapline.launch.py).

**Verification.** Offline closed loop (kinematic bicycle, pure pursuit, 25° steering, perception 15 m / ±80°, 2 laps; "clean" = 2 laps without a cone within 0.75 m of the car centre), 10 tracks (small_track, peanut, garden_light, boa_constrictor, rand, comp_2021, hairpins_increasing_difficulty, its_a_mess, fsd_1, fsd_3):

| Variant | Clean |
| --- | --- |
| `pp_tls` PCD, its FOV (5 m behind, 30 m) | 8 |
| `pp_tls` PCD, FOV 3 m ahead / 11 m | 5 (4 in the subclass) |
| + walls only from the FOV + 2 remembered cones | 0 |
| + shadow extension | 5 |
| + new weights | 5 |
| + lapline, path from the lapline alone | 3 |
| + lapline, centreline extended by the lapline (`pp_lapline` default) | 6, + rand clean but 1 lap in the time limit |

Failing in every variant: hairpins_increasing_difficulty, garden_light (also `pp_tls` with its own FOV), comp_2021 (contacts; `pp_tls` too). Lap 2 path length 17-19 m vs 14-15 m without the lapline. Planner time 4.3 ms median, 7.7 ms max per tick (fsd_1, 900 lapline points). ROS node smoke-tested with stub messages (path, `/pp/mode`, markers). Not run in Gazebo yet.

### 3 Dec 2026 · Skidpad: stop point moved back to the middle of the stop area

**Why.** Gazebo runs 3 Dec on `skidpad_p3` and `skidpad_p7` (`aac8fb9`): the car stopped 16.3 and 16.5 m after the crossing, inside the stop area (16–21 m) but only 0.3–0.5 m from its front edge; the target is 18.5 m. On 27 Nov the same setting stopped at 18.7–19.3 m; the controller now brakes earlier (controls commit `f927ef3`, corner braking + preview), so the car rolls ~2 m less after the path ends.

**What changed.** `skidpad.overrun_m` 4.0 → 2.5 in `stack_skidpad.launch.py` (the published path now ends 2.5 m before the target instead of 4.0 m).

**Files.** [stack_skidpad.launch.py](bringup/launch/stack_skidpad.launch.py).

**Verification.** Expected stop ~18 m after the crossing (the stop moved 1:1 with this setting in the 27 Nov calibration). Same 3 Dec runs: 0 contacts, closest cone 1.00 / 1.04 m, timed laps 12.78 / 13.18 s and 12.77 / 13.17 s; on the circles the car drives R 9.0 / 9.2 m on a published 8.5 / 8.2 m (controller drift 0.5–1.0 m), ~4.2 m/s. Gazebo to confirm the stop.

### 3 Dec 2026 · Tool: perturbed skidpad moves cones on both circles

**Why.** User: the test track should have only a few cones moved, on both sides. With a random pick from all cones the moved ones could all land on one circle.

**What changed.** `tools/make_skidpad_perturbed.py` splits the `--n` moved cones between the two circles (half each, inner or outer boundary) and prints which circle each one is on. The whole-circle shift stays off unless `--shift` is given.

**Files.** [make_skidpad_perturbed.py](tools/make_skidpad_perturbed.py).

**Verification.** `--seed 7 --n 6 --sigma 0.2`: 3 cones moved on the right circle, 3 on the left (0.07–0.30 m), XML of world and model parses. Gazebo result of `aac8fb9` on `skidpad_p3` (6 cones moved, no circle shift): 0 contacts, closest cone 1.00 m, timed laps 12.78 / 13.18 s (try 1: 13.48 / 13.57 s), stop 16.3 m after the crossing (stop area 16–21 m).

### 3 Dec 2026 · Skidpad: guard cannot zig-zag the path any more; it no longer fights the drift compensation

**Why.** Gazebo run `20261203-121930` (b715edb, `skidpad_p3`): on the first right lap the published path turned into a zig-zag (recorded path 41 points but 45–70 m long instead of 20 m, radius jumping between 8.6 and 12.7 m), the car left the circle and the run was stopped. Cause: the drift compensation moves the published circle up to 0.7 m inward on purpose (the car drives that far outside it), the guard saw the inner cones closer than its 1.1 m first-lap clearance and pushed back; its second pass took the directions from its own pushed path and summed the pushes of several cones, so the pushes fed back on themselves.

**What changed.**
- Order: line (learned / mapped / rule) → guard → drift compensation added on top. The guard keeps the clearance of the line; the compensation stays bounded by `min_plan_clearance_m` as before.
- Guard pushes along the directions of the unguarded line (fixed for both passes), takes the largest need per side instead of the sum, cancels opposite pushes, and the total push is capped at the clearance.
- If a guarded path would still turn by more than 30° between two segments, the unguarded line is published instead (`guard_max_m` reported negative).

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py).

**Verification.** Replay of the recorded run (its cones and odometry fed to the planner, 4 ticks per recorded frame): b715edb pushes 0.80 m from the first right lap on; this change 0.10 m (the first-lap margin only), path length 18–20 m throughout. Offline closed loop unchanged: displaced cones worst 0.87 m / 11.09 s timed, shifted circle 0.86 m / 11.17 s, heavy noise 0.87 m / 11.21 s. With a controller model that drives outside the line (steering gain 0.8, drift compensation active): closest 0.89 m, no timed-lap contact. Gazebo to confirm.

### 3 Dec 2026 · Skidpad: line from the mapped cones already on the first lap; false cones ignored; guard fix

**Why.** First Gazebo test of `220a4eb` on `skidpad_p3`: the path zig-zagged in the entry lane. `/pp/mode` showed 377 cones in memory with the car still at the start (the track has 82): the SLAM map carries ~300 false or doubled cones, and the clearance guard pushed the path away from them (`guard_max_m` 1.3). User's aim, in his words: the algorithm must work on any skidpad with slight deviations (cones a little inside the track, a narrower track in places), handle them already on the first circle, save the path on the second and plan the speed run from it.

**What changed.**
- First lap of each circle: the line is rebuilt every 5 ticks from the cones mapped so far (same polar construction as the timed-lap line: bent outward around inner cones that sit further in, capped 1.0 m inside outer cones that sit further in, the middle where both cannot hold). Until the circle is seen over 270° its base circle is the rule circle of the fitted layout, then the robust fit of the mapped cones. Timed lap: built once from everything mapped on lap 1 and kept (falls back to the lap-1 line if the circle is not mapped well enough).
- New `skidpad.confirm_obs` (3): only cones seen at least 3 times are used, in the layout fit, the line, the guard, learning and the stop-row detection.
- Guard: only confirmed cones within `guard_boundary_tol_m` (0.6) of a boundary of the fitted layout push the path.
- Guard crash fixed: with a path shorter than its smoothing kernel (the exit) and a cone close to it, `np.convolve(..., "same")` returned the kernel length and the planner raised ValueError.

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py).

**Verification.** Offline closed loop, EUFS skidpad, 6 cones moved by N(0, 0.2²); "noise" = every observation jittered and false cones added at random in the view (heavy: 0.1 m and 10 false cones per second, ~590 cones in memory, comparable to the Gazebo map):

| Map | 4fecf87: worst / median closest cone on timed laps, timed lap | This change |
| --- | --- | --- |
| displaced cones (20 seeds) | 0.61 / 1.01 m, 11.24 s | 0.87 / 0.99 m, 11.09 s |
| + right circle 0.3 m off (12) | 0.62 / 0.93 m, 11.29 s, contacts in 12/12 | 0.86 / 0.95 m, 11.17 s |
| + light noise (0.05 m, 2 false cones/s) (12) | 0.82 m, 11.52 s | 0.87 / 0.97 m, 11.12 s |
| + heavy noise (12) | 0.01 / 0.11 m, 12.79 s, contacts in 12/12 | 0.87 / 0.97 m, 11.22 s |
| + heavy noise + shifted circle (8) | 0.05 / 0.11 m, 12.75 s | 0.87 / 0.94 m, 11.18 s |

Closest pass over the whole run 0.85 m (car centre to cone centre; the model's pure pursuit cuts 0.1–0.2 m inside the path at the crossing). Gazebo to confirm.

### 3 Dec 2026 · Skidpad: teach & repeat (map the cones on the untimed lap, drive a learned line on the timed lap) and a clearance guard

**Why.** User request (senior's test plan): the planner assumed every cone sits exactly on the rule circles; real skidpads have cones a little out of place. Teams use the untimed first lap of each circle to map the track and drive the timed second lap on that map. Test on the EUFS skidpad with a few cones moved by a Gaussian offset.

**What changed.**
- Cone memory is the running mean of all observations of each cone (was an EMA), so the first lap gives a precise map.
- `skidpad.learn` (on): when the car enters lap 2 of a circle, the circle is learned once from the mapped cones (needs >= 8 inner cones over >= 270°, else the lap-1 line is kept): robust circle fits (soft L1) of the inner and outer cones give the real centre and radii; the timed line r(θ) about the fitted inner centre is the fitted inner radius + `lap2_clearance_m` (1.0), bent outward around any inner cone that sits further in (parabolic shoulder, `bulge_curv` 0.05 1/m) and capped `outer_clearance_m` (1.0) inside the outer cones. Drift compensation works against this line. `/pp/mode` `learned`: radii, centre shift, cones used, displaced cones, largest bulge.
- `skidpad.guard` (on, every phase): any mapped cone closer than `guard_clearance_m` (0.95) to the published path pushes the points sideways, with a ±`guard_spread_m` (1.5 m) raised-cosine shoulder. On the entry and the untimed first laps the clearance is `guard_lap1_margin_m` (0.15) larger. `/pp/mode` `guard_max_m`.
- All new settings are ROS parameters (`skidpad.learn`, `lap2_clearance_m`, `outer_clearance_m`, `bulge_curv`, `learn_min_cones`, `learn_min_arc_deg`, `guard`, `guard_clearance_m`, `guard_lap1_margin_m`, `guard_spread_m`); the main ones are in `stack_skidpad.launch.py`.
- New `tools/make_skidpad_perturbed.py`: copies the installed EUFS skidpad to a track `skidpad_p<seed>` with `--n` (6) random blue/yellow cones moved by N(0, `--sigma`²) per axis (0.15 m, clipped to 0.5 m), optional `--shift` of one whole circle; drops the duplicate blue and yellow cone of the EUFS skidpad model; writes the moved cones to `csv/skidpad_p<seed>_moved.txt`.

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py), [stack_skidpad.launch.py](bringup/launch/stack_skidpad.launch.py), [make_skidpad_perturbed.py](tools/make_skidpad_perturbed.py).

**Verification.** Offline closed loop (pure pursuit + the controller's path-end rules), EUFS skidpad, 6 random cones moved by N(0, 0.2²) per axis, 20 seeds:

| Version | Closest cone to the car on the timed laps (worst / median) | Mean timed lap | Published path to the nearest real cone |
| --- | --- | --- | --- |
| 4fecf87 | 0.61 / 1.01 m | 11.24 s | not guarded |
| learning off, guard on | 0.76 / 1.01 m | 11.27 s | >= 0.95 m |
| this change | 0.87 / 1.00 m | 11.09 s | >= 0.95 m (1.10 m on first laps) |

Same test with the whole right circle laid out 0.3 m off (x and y) plus the 6 moved cones, 12 seeds: 4fecf87 touched cones in all 12 runs (15 cones on the first right lap in total), worst 0.62 m, timed 11.29 s; this change: 3 runs with one close pass (>= 0.86 m), timed 11.16 s; learning off: worst 0.78 m, 11.36 s.
The published path keeps its clearance in every seed; the remaining close passes (0.76–0.89 m, car centre to cone centre) are the pure-pursuit model cutting 0.1–0.2 m inside the path where the curvature changes at the crossing; MPPI in Gazebo drifts outward instead, so they need checking there. Found on the way: the EUFS skidpad lists one blue and one yellow cone twice at the same pose; with one copy moved the planner merged the two into one cone halfway between (fixed in the test and in the track tool by dropping the duplicate). Gazebo to confirm.

### 27 Nov 2026 · Tool: skidpad bird view with circle times and cones hit

**Why.** User request: a bird view for the skidpad that shows the time of each circle in both tries and the number of cones hit.

**What changed.** New `tools/birdview_skidpad.py`: the normal bird view plus a scoreboard on the map. Circle times = time between passes through the timing line at the crossing (simulation time; the line comes from the planner's fitted layout in `/pp/mode`), each lap named by the planner's phase (right 1/2, left 1/2), the current lap running live. Cones hit = Gazebo contacts between the car and any cone (`gz topic -e …/physics/contacts`, the run recorder's source), counted once per cone and booked to the phase. Result = mean of the two timed laps + 0.2 s per cone (FS skidpad penalty; an estimate, the sim counts touches, not cones down/out). Key `k` resets the scoreboard. Named `birdview_skidpad.py` so it does not overwrite a local `tools/birdview_skid.py`.

**Files.** [birdview_skidpad.py](tools/birdview_skidpad.py).

**Verification.** Fed the recorded odometry of the 22:51 Gazebo run: circle times 13.33 / 12.14 / 13.34 / 12.91 s, identical to the analysis of the report; two injected contacts booked to "right 2" and "exit"; scoreboard rendered. The live Gazebo contact stream was not available here.

### 27 Nov 2026 · Skidpad: line keeps clearance to the real inner cones; exit straightened after the crossing

**Why.** Gazebo run 27 Nov 22:51 (previous version, controller now up to 6 m/s): stop 18.7 m after the crossing (target 18.5 m), timed laps 12.14 / 12.91 s, but 2 contacts: yellow cone 45 at the bottom of the right circle by the right rear wheel (car at R 8.73 m: that inner cone sits further out than the nominal 7.625 m; the EUFS skidpad's inner cones scatter between R 7.49 and 7.74 m) and yellow cone 38, the right gate cone at the crossing, on the exit (also touched in the 21:10 run): coming off the left circle the car drifts to its right while the line was already straightening.

**What changed.**
- `skidpad.cone_aware` (on): on each circle the line radius at each angle is max(nominal, radius of the mapped inner cones within ±15° + `inner_clearance_m`), and the drift compensation measures against that local radius. The line moves out by up to 0.1 m where a cone sits further out.
- `skidpad.exit_blend_shift_m` 4.0: the last circle → exit blend is centred 4 m after the crossing, so the line stays 0.5 m to the circle's side through the crossing (1.14 m from the opposite gate cone).

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py).

**Verification.** Offline closed loop: closest cone 0.90–0.95 m (was 0.89), timed laps 11.05 / 11.0 s, stop 17.2 m in the model (model stops ~0.6–0.8 m earlier than Gazebo). Gazebo to confirm.

### 27 Nov 2026 · Skidpad: stop point and drift target tuned from the Gazebo run

**Why.** Gazebo run with the previous version (report 27 Nov, 21:10): the car came to rest 19.3 m after the crossing, inside the stop area (16–21 m), no end-row contact (before: 24.0 m, through the row). Contacts 10 → 2: yellow cone 33 on the second right lap (car at R 8.46 m while the published circle was R 7.8 m: the integral overshot inward; that cone sits at R 7.49 m) and yellow cone 38 at the left-to-exit crossing. Timed laps 12.46 / 13.07 s; car radius median 8.82 / 9.07 m.

**What changed.** `skidpad.overrun_m` 3.2 → 4.0 (stop 0.8 m earlier, the middle of the area). Drift compensation aims at line radius + `drift_target_margin` 0.15 m, so the car settles near R 8.78 m instead of overshooting below 8.625 m.

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py), [stack_skidpad.launch.py](bringup/launch/stack_skidpad.launch.py).

**Verification.** Gazebo run 27 Nov 21:16 (EUFS skidpad, Exp13 MPPI): **no cone contacts**, stopped 19.0 m after the crossing (stop area 16–21 m), timed laps 12.36 s (right) / 12.94 s (left), car radius median 8.81 / 9.03 m on a published 8.06 / 7.92 m, closest cone centre 1.01 m.

### 27 Nov 2026 · Skidpad: braking profile on the exit so the car stops in the stop area; stronger drift compensation

**Why.** Gazebo run with the previous version (report 27 Nov, 20:37): timed laps 12.47 s (right) / 13.1 s (left), 10 contact episodes on 5 cones. (1) The car stopped 24.0 m after the crossing, 3 m through the stop-area end row at 21 m (orange cones 78/79). Timeline: the path ended at 19.5 m, but the controller held ~5 m/s until 4 m of path were left, braked only to ~4.4 m/s (rate-limited target), dropped the path when less than 3 m was ahead (`path_reference.py`, `min_ahead=3.0`) and then coasted at 1.2 m/s² (0.4 × ACCEL_MAX) for 8 m. (2) The drift compensation hit its 0.5 m cap: published circle R 8.2 / 8.1 m, car at R 8.94 / 9.18 m (0.8–1.0 m outside). (3) Yellow cone 48 touched on the first left lap at R 9.7 m (the left circle's compensation started from zero) and yellow cones 36/37 at the right-to-left crossing by the right rear wheel (car still inside when the shift faded).

**What changed.**
- Stop: on the exit the published path is shortened along a braking profile: wanted speed v(d) = √(2.8² + 2 · `stop_decel` (0.8 m/s²) · (d − overrun)) at distance d to the target, turned into a path length through the controller's own cap √(5 · path_ahead) (length = 4 + v²/5, or 0.4 v² when short). The path ends `skidpad.overrun_m` (3.2 m) before the target (middle of the stop area, `stop_target_back_m` 2.5 m before the end row), the distance the car rolls after the controller drops the path. Replaces `stop_gap_m`.
- Drift compensation: cap 0.7 m (`drift_comp_max_m`), line never closer than 0.3 m to inner cone centres (`min_plan_clearance_m`); a circle starts from the other circle's shift; measured only > 1.5 × blend (12 m) from a crossing; faded out between 12 m and 6 m before each crossing (was 8–4 m).

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py), [stack_skidpad.launch.py](bringup/launch/stack_skidpad.launch.py).

**Verification.** Offline closed loop with the controller's rules modelled (speed cap from path length, rate limit 0.15 / 0.6 per cycle, path dropped below 3 m ahead, coast 1.2 m/s²). Calibration: the model with the previous version stops at 23.73 m (Gazebo 24.0 m). New: stop 18.4 m (target 18.5 m, stop area 16–21 m); 17.5–19.7 m for controller cycles of 0.05–0.3 s (previous version: 22.0–26.1 m), 18.1–18.8 m with a_lat 4, drifting car, centre line. Timed laps 11.15 / 11.1 s, closest cone 0.89 m. Gazebo still to confirm; if the car stops too close to the end row, raise `skidpad.overrun_m`.

### 27 Nov 2026 · Skidpad: drift compensation keeps the car on the inner line

**Why.** First Gazebo run with the inner line (bird view, 27 Nov): the line was right (R 8.625 m) and the car stopped, but it drove 0.5–1 m outside the published circle, as in the first skidpad run (0.46 m), and touched a few cones. User: the line should be closer to the inner curve.

**What changed.** `skidpad.drift_comp` (on): on each circle the car's radial offset from the line is averaged (EMA 0.03 per tick, only > 8 m away from a crossing) and the published circle is moved inward by an integrated shift (+0.02 × offset per tick), capped at `skidpad.drift_comp_max_m` 0.5 m and at `skidpad.min_plan_clearance_m` 0.5 m from the inner cone centres; the shift fades out over 4 m before each crossing. Net effect: the car, not the published path, ends up on R 8.625 m. `/pp/mode`: `drift_m`, `comp_m` per circle. `inner_clearance_m` stays 1.0 m: the EUFS skidpad's inner cones sit at R 7.49–7.74 m, so a 0.9 m clearance (R 8.525 m) came 0.79 m from one cone offline. The launch file now sets all of these.

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py), [stack_skidpad.launch.py](bringup/launch/stack_skidpad.launch.py).

**Verification.** Offline closed loop as before, with the steering scaled by 0.85 to make the test car drift outward: mean radius on the timed laps 8.85 m → 8.69 m (target 8.625 m, shift 0.25 m), closest cone 0.84 m; without drift 8.71 → 8.66 m, laps 11.2 / 11.1 s → 11.25 / 11.1 s, stop at 18.5 m unchanged. The real controller's drift and how it reacts to the shift still need a Gazebo run.

### 27 Nov 2026 · Skidpad: stop inside the stop area; inner driving line

**Why.** The DV skidpad ends with a full stop in the stop area: max 5 m long, ending at a row of orange cones across the exit lane (FS Driverless Specification 2026 v1.1, Figure 3 / FS Rules D 4.2.5). The planner's path ran 25 m past the crossing, but on the EUFS skidpad the end row is at 21 m: the controller stopped about 1 m before the path end, past the cones (offline: stopped 23.85 m after the crossing, 0.55 m from an end cone). The user also asked for the faster line close to the inner cones instead of the track middle.

**What changed.**
- Stop: the path ends `skidpad.stop_gap_m` (1.5 m) before the stop-area end row, found in the cone map (orange, > 8 m after the crossing, inside the lane; fallback `skidpad.stop_end_m` 25 m). The controller's existing path-end rules (speed ≤ √(2 · 2.5 · path left), zero below ~3 m of path) then stop the car in the middle of the 5 m area. `/pp/mode`: `stop_end_m`, `stop_end_seen`, `path_end_m`, `speed_mps`, `stopped_at_m`, `stopped_in_area`; phase `stopped`; one log line when the end row is found and one with the stop position.
- Line: `skidpad.line` "inner" (default) drives the circles at R = inner radius + `skidpad.inner_clearance_m` = 7.625 + 1.0 = 8.625 m instead of 9.125 m (lap time ∝ √R when grip-limited: −2.7%); the lateral offset (∓0.5 m) is blended with a cosine over `skidpad.blend_length_m` 8 m around each crossing. "centre" keeps the old line.
- Reference continues 40 m after the crossing (`skidpad.exit_length_m`), cut at the stop point.
- `stack_skidpad.launch.py` sets `skidpad.line`, `skidpad.inner_clearance_m` and `skidpad.stop_gap_m` explicitly, so they can be changed there (follow-up commit).

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py).

**Verification.** Offline closed loop on the EUFS skidpad (layout fit from simulated cones within 20 m / ±60°, pure pursuit 4 m with 20° cap, speed with the controller's path-end rules and rate limit, a_lat 2.5): timed laps (2nd lap per side) 11.45 / 11.45 s centre line → 11.2 / 11.1 s inner line; closest cone on the circles 1.29 → 0.94 m; stop 18.5 m after the crossing (stop area 16–21 m) for inner and centre line, a_lat 2.5 or 4 and look-ahead 3 or 4 m; before: 23.85 m (past the end row). Not yet run in Gazebo; the real controller's lag may move the stop point by ~1 m (`stop_gap_m` to tune).

### 26 Nov 2026 · Skidpad planner: lock only when the layout is determined; soft colour term

**Why.** Review of `pp_skidpad_tels`: (1) the orange lane half width (1.6 m) did not match the 3 m track of the circles; (2) 12 inliers with low RMS can all sit on one arc, so the lock did not prove the pose was determined; (3) colour was thrown away; (4) observability of the three fitted numbers was not checked.

**What changed.**
- `lane_half_width` 1.5 m (rule lane width 3 m; EUFS puts its orange cones at 1.64 m, which the robust loss absorbs); the timing-line offset 1.78 m is now a parameter.
- Lock requires all of: ≥ 12 inliers, RMS ≤ 0.25 m, ≥ 4 inliers on each circle, ≥ 60° angular coverage on each circle, 1-sigma pose uncertainty from rms² (JᵀJ)⁻¹ (numerical Jacobian of the inlier residuals) ≤ 0.05 m and ≤ 0.3°, and 3 consecutive fits agreeing within 0.05 m / 0.3°. `/pp/mode` lists the checks still failing, the uncertainty and the coverage.
- Before locking, a fit that agrees with the car and has ≤ 0.15 m / 1° uncertainty is used provisionally (refitted every tick, search centred on it); with no such fit the path is straight along the car's heading.
- Colour: memory keeps blue/yellow votes per cone. Once the orientation is fixed by the car, the colour convention is read off the fit (normal, or swapped as in some SLAM maps, ≥ 80% agreement) and used as a soft term: a boundary of the wrong colour costs 0.6 m. `skidpad.colour_mode` auto / normal / swapped / off.
- The car-agreement test, before any progress, needs the car in the entry lane; afterwards it needs the car within 3 m of the reference near its arc length and heading along it.

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py), [birdview.py](tools/birdview.py) (shows layout state, uncertainty, coverage, colour).

**Verification.** Offline.
- Earlier simulated cases unchanged (layout exact or within 0.09 m, all six phases); the recorded run `20261126-010253` replay and the wrong-first-heading cases lock the correct layout after the 3-fit stability window.
- Cones from the first circle only (30 cones): old rule would lock with a 1.23 m error; now not locked (one circle, rotation unobservable, σ infinite). Both circles but only ±35° far-side arcs (12 cones): old rule would lock; now waits for coverage.
- Short view (10 m / ±30°, 8 m / ±25°, 12 m / ±40° with noise): provisional layout used on the entry, locked at 3.9 s, 10.0 s and 8.8 s, all six phases, car within 0.32 m of the true reference. Before the provisional fix the 10 m case drove straight past the crossing.
- Swapped colours: detected as swapped, layout exact.
- Basin of the local fit from random starts (±6 m, ±90°): 186/200 without colour, 191/200 with the soft colour term. Colour does not resolve the 180° copy in a local fit (92 vs 96 of 200 at ±180°); the car-agreement test does that.

### 26 Nov 2026 · Skidpad planner: fix the rotated layout lock

**Why.** First Gazebo run on the EUFS skidpad (`20261126-010253`) went badly: from the first tick the published path ran from the car at (0, 0) straight to (15.2, 4.9) and then round a circle centred near (25, 5.5), so the car swerved right in the entry lane, hit orange cones 62 and 63, blue 28 and big orange 81 (25 contact episodes), and then circled one wrong circle. Replaying the recorded cones offline gives the correct layout (crossing at (14.41, 0.00), 0.00°, RMS 0.095 m), so the cones were fine. The layout had locked rotated. The figure of eight looks the same after a 180° turn, and the start-pose prior was taken from the very first odometry message only; with a wrong first heading (reproduced offline with 90° and 180°) the fit locks onto a rotated copy with exactly the same RMS.

**What changed.** The prior now follows the car until the layout locks. Both the fitted orientation and the 180° copy are checked, and the fit is accepted only if the car is in the entry lane (behind the crossing, within 3 m of the line) and heading along the entry direction within 35°; otherwise the planner keeps waiting. Until the layout locks it publishes a straight path along the car's heading (the entry lane), and `/pp/mode` says why it is waiting. The arc-length search starts only after the lock.

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py).

**Verification.** Offline replay of the run's recorded map messages, with the first odometry message forced to headings 0°, 90°, 180° and other wrong poses: correct layout every time (crossing at (14.41, 0.00), 0.00°), path starting along the entry line. The simulated runs of the first version give the same results as before. In the bad run the car also sat a steady 0.46 m outside the circle with constant steering (−0.13 rad); that offset on a constant radius is on the controller side.

### 26 Nov 2026 · Skidpad template planner `pp_skidpad_tels`

**Why.** The skidpad layout is fixed by the rules, so planning it cone by cone (and resolving the crossing where both circles overlap) is unnecessary work and a source of error. Objective 5.

**What changed.** New node `pp_skidpad_tels`, used instead of `pp_tls` / `pp_tels_new` on the skidpad. It keeps every cone seen, fits three numbers (layout position and rotation) so that blue, yellow and unknown cones lie on the four rule circles (inner R 7.625 m, outer R 10.625 m, centres 18.25 m apart) and orange cones on the lane lines, with a robust (soft L1) least-squares fit started from a grid around a prior (crossing 15 m ahead of the start pose, searched ±6 m, ±2 m, ±12°). The fit locks at ≥ 12 cones on the circles and RMS ≤ 0.25 m; afterwards only consistent refinements are blended in. The reference is the exact rule geometry: entry line, two laps of the right circle (clockwise), two of the left (counter-clockwise), exit line, all R 9.125 m and tangent at the crossing. The car's progress along it only moves forward and is searched in a −1 / +6 m window, so the five passes through the crossing cannot be confused. Output is the usual `/path_points` (car pose, then 20 m at 0.5 m); `/pp/mode` gives phase, lap, fit RMS, cones used and lock state; the fitted circles are drawn in the bird view. Colour is not used, so swapped colours in the SLAM map do not matter. All rule dimensions, the lap count and the first side are parameters. `birdview.py` shows the skidpad fields in its panel.

**Files.** [pp_skidpad_tels.py](src/pathplanning/pathplanning/pp_skidpad_tels.py), [setup.py](src/pathplanning/setup.py), [stack_skidpad.launch.py](bringup/launch/stack_skidpad.launch.py), [birdview.py](tools/birdview.py).

**Verification.** Offline only, on the EUFS `skidpad.csv` layout with simulated perception (cones within 20 m and ±60°) and a pure-pursuit car at 5 m/s with a 20° steering cap:
- clean cones: layout found exactly (EUFS cones sit about 0.1 m outside the rule radii, RMS 0.085 m), locked on the first tick, phases entry → right 1 → right 2 → left 1 → left 2 → exit, car within 0.12 m (p95) of the true reference;
- 0.1 m cone noise and 20% of cones missing: layout error 6 mm and 0.08°;
- 0.15 m noise, 30% missing, 30 false cones: layout error 0.08 m and 0.03°, reference within 0.09 m of the truth;
- start pose 5 m short or long, 1.5 m to the side or 10° off: layout still found exactly.
- The ROS node was run with stub messages (path, `/pp/mode`, markers published). Not yet run in Gazebo. After the exit the path shortens to nothing; how the car stops there is not handled by the planner.

### 26 Nov 2026 · Steering indicator in the bird view

**Why.** Requested by a senior: see the steering direction and angle while watching the bird view, to judge corners such as the garden_light and comp_2021 hairpins where the controller sat at its 20° cap.

**What changed.** `tools/birdview.py` subscribes to `/ground_truth/wheel_speeds` (applied wheel angle) in addition to `/cmd`. Under the status panel a dial shows the commanded angle (orange needle) and the applied angle (white needle), with zones for inside the controller cap (green), cap to EUFS lock (amber) and beyond the lock (red), and a large LEFT/RIGHT readout with the angle and the turning radius R = L / tan(δ). On the map the car's front wheels are drawn at the applied angle and a dashed orange arc shows the 8 m the car would drive at the commanded steering (key `w` toggles it). The viewer still only subscribes.

**Files.** [birdview.py](tools/birdview.py).

**Verification.** Rendered offline with a stubbed node and data from run `20261125-234324` for left (18.4°) and right (−6°) steering; needles, readout, wheels and arc point the right way. Not yet opened live in WSL.

### 26 Nov 2026 · New node `pp_tels_new` (v2): route memory, hairpin tips, curvature-limited line, orange-gate fix (PP-04 to PP-13)

**Why.** Two sources. (1) Soumil's PP-04 review of Small Track run `20261125-203828`: four jumps of more than 1 m at the orange gate. At frame 2929 the team logic took the midpoint of two big orange cones on the same side while the colour side was still unknown; at frames 3334–3336 the orange-count rule handed over to the team FALLBACK with 4 blue and 0 yellow cones in view. (2) The comp_2021 hairpin run `20261125-203532` (PP-05 to PP-13 in the comp_2021 issue package): no route memory, fallback at the apex, a hook where the spline bent through an off-line car, prediction that could not describe a hairpin, and no record of the planner mode. Ideas taken from KA-RaceIng 2022 (online minimum-curvature line, arXiv 2210.10933), AMZ 2020 (keep uncertain cones, arXiv 2003.05266), StarkStrom 2024 (warm start from the previous lane) and Soumil's advice to fix lane continuity before extending prediction.

**What changed.** The PCD pipeline is the same; v2 adds to it. Orange scenes hand over only without blue/yellow structure, and the colour side updates first. Big-orange gates need cones on both sides. Walls follow hairpin tips with short sharp steps and may be extended by unknown-colour cones. Prediction allows R 2.8 m and 60° but skips walls already tighter than that. The spline is fitted without the car point, then a bounded least-squares curvature-limited line is applied and kept only if it passes the wall check. The wall checks allow a car close to a wall to steer away. A route-memory filter sits in front of the publisher for both PCD and team paths. `/pp/mode` carries the route state, confirmed distance, curvature and feasibility flags; unknown cones used are drawn grey. Every addition has a parameter to switch it off (see the parameter table).

**Files.** [pp_tels_new.py](src/pathplanning/pathplanning/pp_tels_new.py) (copy of `pp_tls.py` with the v2 changes; `pp_tls.py` unchanged), [setup.py](src/pathplanning/setup.py) adds the entry point `pp_tels_new`, [stack_tels_new.launch.py](bringup/launch/stack_tels_new.launch.py) launches it.

**Verification.** First Gazebo run: Small Track, run `20261125-233516` (V_MAX 6.0, Exp13 seed 42). All 730 planner messages were full PCD paths (minimum 18 points), including the orange start gate; no jump > 1 m of the 4 m look-ahead point; largest gap in simulation time 0.13 s. Lap 20.6 s, mean 5.17 m/s, peak 6.26 m/s, controller cross-track p95 0.33 m and max 0.60 m, no cone contact, closest cone centre 1.17 m. The nearest v1 run (`20261125-193810`, 6.5 m/s cap) gave lap 20.3 s, cross-track p95 0.35 m and max 0.58 m, closest cone 0.96 m (same measure). The turn-in cross-track spike (PP-02) is still there at the same bends (13 of 229 cycles above 0.3 m vs 20 of 315). comp_2021 not yet run with v2.

Offline:
- Soumil's replay harness on run `20261125-203828` (478 moving frames): jumps > 1 m 4 → 0, usable paths 477 → 478, PCD on all 478 frames (v1: 433 PCD, 43 NORMAL, 2 FALLBACK). The path crosses the orange gate near its centre on both passes. Peak path curvature p95 0.97 → 0.27 m⁻¹. Against v1 the path moved by a median of 0.20 m (2–10 m ahead); the larger differences are the frames where v1 used the team logic.
- comp_2021 open-loop replay of all 3,631 recorded map messages (with unknown-colour cones), same car poses: before 255 s (car in the corridor) mean offset to the true centreline 0.30 → 0.27 m, peak curvature p95 1.54 → 0.62 m⁻¹, PCD share 99% in both. Approaching the left hairpin (225–256 s) the path went all the way round into lane E in 242 of 278 frames (v1: 165), first at 229.0 s (v1: 231.3 s). v1 was cutting the path at the apex because its guessed inner-wall arc bulged into the lane. After the car reached the inner cone row (≥ 256 s, open loop, so the car keeps its recorded wrong course) team-logic paths that crossed cone rows towards lane D are now cut at the first row.
- 9 real tracks of the StarkStrom dataset (about 4,200 frames): off-track frames 27 → 26 on track 4 and 24 → 22 on track 9, 0 elsewhere as before; no short paths.
- Unknown-colour cones were used little on comp_2021 (0.4 cones per frame on average): colours were already available for the hairpin when it mattered. Their benefit on a sparser colour range is untested.
- Not covered: skidpad or other orange-heavy layouts, perception noise, closed-loop behaviour of the route hold.

### `2efe7c6` · Add the PCD planner as its own node `pp_tls`

**Why.** The team planner joins only the cones it can currently see. In bends where the inside wall leaves the camera sector, its Delaunay triangles collapse and the path becomes short, kinked or missing. The aim was a planner that fills in the hidden part of the corridor, can be swapped in without touching controls, and falls back to the proven logic when unsure.

**What changed.** `pp_tls` runs PCD first on every tick and publishes its path when it is long enough and clear of the walls. Otherwise the original NORMAL/FALLBACK logic runs unchanged for that tick. The colour side is detected automatically, the track width is measured, and a final cut keeps the path 0.5 m from every real cone and wall segment. The node publishes `/pp/mode` and `/pp/debug_markers`. `stack_tls.launch.py` launches the full stack with `pp_tls`, and `tools/birdview.py` shows everything in one bird's-eye window. `pp_node_skidpad` is not modified.

**Files.** [pp_tls.py](src/pathplanning/pathplanning/pp_tls.py) holds the node and the embedded planner. [setup.py](src/pathplanning/setup.py) adds the entry point. [stack_tls.launch.py](bringup/launch/stack_tls.launch.py) launches it. [birdview.py](tools/birdview.py) is the viewer.

**Verification.** Offline, the node ran with stub ROS messages over the 9 real tracks of the StarkStrom FSD racetrack dataset (about 4,200 frames, blue on the right as in this stack). PCD planned about 99% of frames, with no path under 5 points (team planner: 77) and no frame where the path entered a wall with clean cones (team planner: 27). On Small Track in Gazebo, run `20261125-193037` used PCD in every controller cycle at a 5 m/s cap. Mean speed was 4.71 m/s, peak 5.10 m/s, lap time 23.4 s. Cross-track error had a median of 2.4 cm, p95 0.35 m and max 0.60 m. No cone contact was recorded, the closest cone centre was 1.24 m, and there were no pseudo-path feeds. Run `20261125-193810` at a 6.5 m/s cap gave mean 5.37 m/s, peak 6.60 m/s, lap time 20.8 s, the same cross-track error and a closest cone of 1.28 m; contact coverage was unknown in that run. The matched comparison with the team planner (PP-01) and the turn-in spike (PP-02) remain open.

### `41218b1` · Raise the Exp13 target-speed cap to 6.0 m/s (controls setting, recorded here for context)

**Why.** The planner tests are run above the team's 3 m/s baseline to see how the PCD path holds at speed.

**What changed.** `V_MAX` in `mppi_controller.py` is 6.0 m/s on this branch. No planner code changed.

**Files.** [mppi_controller.py](src/controls/controls/mppi_controller.py).

**Verification.** Not yet run at exactly 6.0 m/s. At 6.5 m/s the planner held the same cross-track error and cone distance as at 5 m/s. The controller overshot its own corner speed by up to 1.2 m/s, which is a controls item. Results at this cap are not comparable with the team's 3 m/s runs.

## Updating this file

For each planner change, add an entry under **Implemented changes**, newest first, with the commit, the run or problem that motivated it, the behaviour change, the affected files and the tests performed. Use the same four headings: **Why**, **What changed**, **Files**, **Verification**. Include what still needs a replay, GUI run or teammate check. If the change alters the algorithm, inputs, outputs or parameters, update **How the planner works** to match. Update the matching objective in **Next objectives** when its status changes, and update the date and summary at the top.
