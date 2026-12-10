"""Score the fsmatch checkpoint ($SGMH_GNN_CHECKPOINT) on tools/gnn_bench/data. INFERENCE ONLY.

Needs torch + torch_geometric (CPU is fine) and FSMATCH_ROOT pointing at fs-constellation-match:
  OMP_NUM_THREADS=1 python tools/gnn_bench/score_gnn.py [sampling_seed=42] [levels=hard,moderate,easy]
The checkpoint is loaded with weights_only=True plus an allowlist of the fsmatch.config dataclasses (the
only non-tensor globals in its pickle, audit G7), then handed to HypothesisRanker.load as a Mapping.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FS = os.environ.get("FSMATCH_ROOT", os.path.join(REPO, "..", "fs-constellation-match"))  # Sakshi's fs-constellation-match checkout
sys.path.insert(0, os.path.join(FS, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

torch.set_num_threads(1)
import fsmatch.config as fc  # noqa: E402
from fsmatch.data.perception import Frame  # noqa: E402
from fsmatch.inference.ranker import HypothesisRanker  # noqa: E402
from score_bench import evaluate, rejection_auc  # noqa: E402

CKPT = os.environ.get("SGMH_GNN_CHECKPOINT", os.path.join(FS, "runs", "model.pt"))


def load_ranker():
    allow = [getattr(fc, n) for n in dir(fc) if n.endswith("Config") and isinstance(getattr(fc, n), type)]
    torch.serialization.add_safe_globals(allow)
    payload = torch.load(CKPT, map_location="cpu", weights_only=True)
    return HypothesisRanker.load(payload)


def to_frame(d):
    xy = np.asarray(d["xy"], float).reshape(-1, 2)
    cls = np.asarray(d["cls"], int)
    return Frame(xy, cls, np.full(len(xy), -1, dtype=np.int64))


def main():
    seed = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("sampling_seed=")), 42))
    levels = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("levels=")), "hard,moderate,easy,novalid,periodic").split(",")
    ranker = load_ranker()
    data = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("data=")), os.path.join(HERE, "data"))
    rows, per_level = [], {}
    for fn in sorted(os.listdir(data)):
        view, level = fn[:-5].split("_", 1)
        if level not in levels:
            continue
        scenes = json.load(open(os.path.join(data, fn)))
        for sem in ("pred", "reobs"):
            scores, t0 = [], time.perf_counter()
            for sc in scenes:
                ref = to_frame(sc["ref"])
                hyps = [to_frame(f) for f in sc[sem]]
                res = ranker.rank(ref, hyps)
                by_id = {int(r.hypothesis_id): float(r.score) for r in res.records}
                scores.append([-by_id[i] for i in range(5)])        # higher GNN score = better -> negate
            r = {"view": view, "level": level, "sem": sem, "scorer": f"gnn_seed{seed}", **evaluate(scenes, scores),
                 "wall_s_per_scene_not_a_benchmark": (time.perf_counter() - t0) / len(scenes)}
            rows.append(r); per_level[(view, level, sem)] = scores
            print(f"{view:8s} {level:9s} {sem:5s} gnn top1={r['top1']*100:5.1f}% top2={r['top2']*100:5.1f}% rank={r['mean_rank']:.2f} "
                  f"rho={r['spearman']:.2f} regret med/p95={r['regret_median']:.3f}/{r['regret_p95']:.3f} m "
                  f"catastrophic={r['catastrophic_rate']*100:.1f}%", flush=True)
    for view in ("rect", "ring360"):
        for sem in ("pred", "reobs"):
            if (view, "moderate", sem) in per_level and (view, "novalid", sem) in per_level:
                print(f"{view} {sem} rejection AUC moderate-vs-novalid: "
                      f"{rejection_auc(per_level[(view, 'moderate', sem)], per_level[(view, 'novalid', sem)]):.3f}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(rows, open(os.path.join(HERE, "results", f"gnn_seed{seed}_{os.path.basename(data)}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
