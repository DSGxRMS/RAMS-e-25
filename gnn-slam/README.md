# GNN-Based Constellation Matching

This repository implements a modular, self-supervised framework for ranking
vehicle-pose hypotheses from sparse Formula Student cone constellations.

## Install

```powershell
python -m pip install -e ".[train,test]"
```

## Workflow

1. Generate synthetic scenes:
   ```powershell
   python scripts/01_generate_data.py
   ```
2. Construct graphs:
   ```powershell
   python scripts/02_build_graphs.py
   ```
3. Run pre-training sensitivity experiments:
   ```powershell
   python scripts/03_validate_representation.py
   ```
4. Train the Siamese ranker:
   ```powershell
   python scripts/04_train.py
   ```
5. Evaluate:
   ```powershell
   python scripts/05_evaluate.py --ckpt runs/model.pt
   ```
6. Run all ablation arms:
   ```powershell
   python scripts/06_run_ablations.py
   ```
7. Rank an example:
   ```powershell
   python scripts/07_rank_example.py --ckpt runs/model.pt
   ```

Run tests with:

```powershell
python -m pytest
```

## Reproducibility

Base and arm configurations live in `configs/`. Scripts merge YAML in order,
apply typed validation, and print a deterministic configuration SHA-256 hash.
The shared-sampling and split implementations are seeded independently; all
arms receive identical scenes for each seed.