"""Positive control for score_gnn.py: the same safe loader + HypothesisRanker.rank() on fsmatch's own
regenerated test split must reproduce the reported single-field top-1 (~0.88 for sampling seed 42). If it does not,
the 'near chance on realistic data' result could be a harness bug rather than a model property."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

torch.set_num_threads(1)
from score_gnn import FS, load_ranker  # noqa: E402  (also puts fsmatch/src on sys.path)
from fsmatch.config import load_config  # noqa: E402
from fsmatch.data.hypothesis import HypothesisGenerator  # noqa: E402
from fsmatch.data.track_generator import TrackGenerator  # noqa: E402

cfg = load_config([os.path.join(FS, "configs", "data", "default.yaml")])
ranker = load_ranker()
hits, n = 0, 100
for i in range(n):
    seed = int(cfg.track.seed + 100_000 + i)
    rng = np.random.default_rng(seed)
    track = TrackGenerator(cfg.track, rng).generate()
    s = HypothesisGenerator(cfg, rng).generate(track, (0.0, 0.0, 0.0))
    res = ranker.rank(s.reference, list(s.hypotheses))
    best_model = max(res.records, key=lambda r: r.score).hypothesis_id
    hits += int(best_model == int(np.argmin(s.meta["error_scalars"])))
print(f"positive control: top-1 on fsmatch's own test split = {hits}/{n} (reported seed-42 single-field ~0.88; 3-seed ensemble 0.89)")
