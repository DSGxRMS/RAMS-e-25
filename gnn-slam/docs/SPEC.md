# Specification

This repository implements the specification in the project prompt:

- Vehicle-relative synthetic Formula Student constellations.
- Five controlled pose hypotheses with independent sensor nuisance variations.
- One frozen Poisson-like spatial field reused across a reference and its hypotheses.
- Cone, vehicle, auxiliary, and primary-path graph representations.
- Edge-aware hierarchical GINE-style encoding and Siamese ranking.
- Noise-consistency and within-scene pose-ranking objectives.
- Baselines and the listed ablation arms.
- Controlled pre-training validation, split leakage checks, metrics, and reports.

The implementation intentionally distinguishes the artificial pose error used
for self-supervised objectives and evaluation from model inputs. Hypothesis
metadata and pose errors are never added to graph node features.