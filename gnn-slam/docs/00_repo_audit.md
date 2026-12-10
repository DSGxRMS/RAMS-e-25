# Repository audit

## Module map

- `src/fsmatch/data`: tracks, perception, hypotheses, splits, and datasets.
- `src/fsmatch/sampling`: shared frozen spatial fields and density evaluation.
- `src/fsmatch/graph`: k-NN/geodesic construction and primary paths.
- `src/fsmatch/features`: node, edge, normalization, and path features.
- `src/fsmatch/models`: GINE-style encoder, pooling, and Siamese ranker.
- `src/fsmatch/training`: batching, losses, checkpoints, and trainer.
- `src/fsmatch/inference`: ranking, ambiguity, and CLI.
- `src/fsmatch/validation`: controlled sensitivity and experiment gates.
- `src/fsmatch/evaluation`: metrics, leakage checks, latency, reports, and ablations.

## Execution boundaries

The scripts are thin orchestration wrappers. Reusable behavior belongs in
`fsmatch` modules, while scripts handle argument parsing, paths, output, and
configuration hashes.