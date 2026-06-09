# Week 1 + 2 Work

## Aim

This work builds a rolling-window sampling and connector pipeline for cone-based SLAM experiments. The goal is to create stable, reproducible connector constellations between locally visible cones. These connector constellations act like signatures: once a cone pair receives a connector shape, that shape is preserved and reused across later frames instead of being randomly regenerated.

The pipeline is split across three independent processes so sampling, connection planning, and visualization can run in parallel and share CPU load.

## High-Level Algorithm

1. Load the cone map from `track.csv`.
2. Maintain a vehicle pose and transform global cone positions into the vehicle-local frame.
3. Detect cones inside the rolling forward bounding box.
4. Generate two classes of temporary sample points:
   - A rolling Poisson-disk sample grid around the vehicle.
   - Lower-density magnetic-field-style samples around visible cones.
5. Build local cone-pair candidates with KD-tree nearest-neighbor lookup instead of the previous O(n^3) relative-neighborhood graph.
6. Connect cone pairs:
   - Use RRT* when both endpoints are inside the dense cone-circle region.
   - Use greedy nearest-neighbor routing through the sample space outside those circles.
7. Store the first successful connector for each cone-pair as a persistent signature in `runtime/signatures.json`.
8. Reuse stored signatures in later frames by transforming the normalized connector shape onto the current local positions of the same cone IDs.
9. Drop temporary samples around already-signed connector corridors internally, while still displaying a capped subset of samples for debugging and visualization.

## Process Split

### `sampler_worker.py`

Reads the latest vehicle state from `runtime/state.json`, computes local visible cones, generates rolling-window samples, prunes samples near already-stable signatures, and writes the current sample set to `runtime/samples.npz`.

### `connector_worker.py`

Reads `runtime/samples.npz`, builds local cone-pair candidates, and creates connector routes. If a cone pair already has a signature, it reuses that signature immediately. Otherwise it computes a new route and saves the normalized connector shape to `runtime/signatures.json`.

### `visualizer.py`

Runs the vehicle update loop, publishes state, waits for matching-frame samples and routes, and displays the global track view plus the local rolling-window view.

## Connector Procedure

For every visible cone pair selected by nearest-neighbor lookup:

1. Check whether the pair already exists in `runtime/signatures.json`.
2. If it exists, decode the stored normalized connector into the current local frame.
3. If it does not exist:
   - Try RRT* for dense cone-circle connections.
   - Fall back to greedy nearest-neighbor routing through the local sample space.
   - Store the resulting route as a normalized signature relative to the cone-pair axis.
4. Draw the route and intermediate connector points in the local view.

## Running

From PowerShell:

```powershell
cd D:\Coding\SGMH_SLAM
.\run_pipeline.ps1
```

This opens three terminals:

- `sampler_worker.py`
- `connector_worker.py`
- `visualizer.py`

The launcher clears transient runtime state before starting, but keeps `runtime/signatures.json` so learned connector signatures persist between runs.

## Important Files

- `track.csv`: Cone map input.
- `slam_core.py`: Shared loading, transforms, sampling, state, and geometry utilities.
- `connector_algorithms.py`: RRT* and greedy nearest-neighbor routing.
- `sampler_worker.py`: Parallel sample generation.
- `connector_worker.py`: Parallel connector computation and signature caching.
- `visualizer.py`: Simulation and plotting.
- `run_pipeline.ps1`: Collective launcher for the three-process setup.
