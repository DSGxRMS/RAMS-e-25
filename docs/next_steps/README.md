# SGMH-SLAM: next steps

| Who | Brief | One line |
| --- | --- | --- |
| Daksh | [DAKSH.md](DAKSH.md) | Estimation and mapping: where the residual error comes from, derived R without double counting, loop closure, map quality, real sensors |
| Sakshi | [SAKSHI.md](SAKSHI.md) | Representation and learning: test the stochastic constellation method with executed ablations; beat colour-NN and say when it cannot tell |

Rules for both:

- Work independently: Daksh uses colour-NN while the GNN is built; Sakshi uses known-map data while the online map is
  fixed.
- Keep the scoring contract (`ScoringRequest` -> `ScoringResult`) and the common simulator; change them only by
  agreement, with tests.
- Each brief separates **mandatory** requirements from **experimental** investigations.
- Every claimed improvement comes with executed results: commands, configs, raw metrics, the baseline on the same data,
  and failure analysis. Targets are not relaxed to get a pass.
- PR #5 (integration with tel_soum_integration) stays a draft until ROS launch integration and unknown-map
  localisation are validated.

Tools both briefs use:

- `tools/sgmh_sim`: headless simulator (tracks, bicycle driver, IMU/wheel and cone sensor models).
- `tools/gnn_bench`: records the slow loop's ranking problems and scores any ranker on them.
- `tools/fsds`: FSDS 2.2.0 harness (localhost RPC), live debug viewer, run summaries.
