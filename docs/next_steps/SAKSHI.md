# Next steps for Sakshi: a hypothesis ranker that earns its place in the loop

**Your job in one line:** show whether the **stochastic constellation representation** lets a GNN pick the
candidate pose nearest the truth **better than a 10-line colour nearest-neighbour scorer**, and say "I don't know"
when it cannot tell.

You own representation and learning: reference + hypotheses, shared sampling, enriched constellations, GNN training,
ranking and confidence. You do not need Daksh's online-map work: train and test on known-map data. Daksh keeps using
colour-NN until your ranker beats it.

## Where the GNN sits

```mermaid
flowchart LR
  OBS["Observed cones<br/>(car frame, colour)"] --> REQ
  MAP["Cone map"] --> PRED["predict_candidates()<br/>map cones seen from each candidate pose"]
  HYP["5 candidate poses<br/>(HypothesisManager)"] --> PRED
  PRED --> REQ["ScoringRequest<br/>reference + 5 CandidateConstellation"]
  REQ --> GNN["YOUR RANKER<br/>GnnScoringBackend.score()"]
  GNN --> RES["ScoringResult<br/>similarity per candidate,<br/>accepted, ambiguous"]
  RES --> BEST["best accepted candidate<br/>= pose measurement z"]
  BEST --> EKF["ESEKF correction"]
  style GNN fill:#dbeafe,stroke:#2563eb,stroke-width:2px
```

The slow loop does **no scan registration** (decision D1: ICP removed). Your ranker is the only thing that decides
which pose correction the filter receives. A wrong pick pulls the car's pose to the wrong place, and on an unknown
track that error is then written into the map.

## The contract (`src/sgmh_slam/sgmh_slam/hypothesis_scoring.py`)

| Input | Meaning |
| --- | --- |
| `request.reference.points` (N, 2), `.colours` (N,) | What perception sees now, car frame (x forward, y left). Colours: 0 yellow, 1 blue, 2 orange, 3 large orange, -1 unknown |
| `request.candidates[i].pose` (3,) | Candidate pose (x, y, yaw), map frame |
| `request.candidates[i].predicted_points` (M, 2), `.predicted_colours` (M,) | Map cones that **should** be visible from that pose, in that pose's car frame |

| Output (`ScoringResult`) | Meaning |
| --- | --- |
| `scores[i].similarity` | Higher = better. Only the ranking is used today |
| `scores[i].quality.accepted` | Is this candidate good enough to correct with at all |
| `ambiguous`, `ambiguity_margin` | Top two too close to call: the loop inflates R or skips the correction |

**Important difference from your training setup:** the candidates are *the map predicted at a pose*, not the
observation re-projected. A good candidate's predicted cones overlap the observation; a bad one's are shifted. Today
`GnnScoringBackend` wraps your `HypothesisRanker` and keeps acceptance from the colour-NN check, because the
checkpoint has no calibrated reject signal.

## Where the current checkpoint stands

Measured with the safe loader (`torch.load(weights_only=True)` + `fsmatch.config` allowlist), inference only.
The harness is verified: the same loader scores **88/100 on your own test split**, matching what you reported.

| Set | Your GNN top-1 | colour-NN top-1 | Your regret p95 | colour-NN regret p95 |
| --- | --- | --- | --- | --- |
| In-loop, known map (what the car actually sees) | 26% | 70% | 0.66 m | 0.16 m |
| Synthetic, moderate spread | 34% | 90% | 0.79 m | 0.03 m |
| Synthetic, ring360 re-observed (closest to your training) | 22% | — | 0.85 m | — |
| Random guess | ~20% | | | |

Rejection AUC (can it tell "all candidates bad" scenes apart): 0.70–0.75 vs colour-NN 0.95–0.98.
On periodic straights it picks confidently and is catastrophically wrong (8–16 m) in 70–82% of scenes.

**Why:** the training data is far easier than deployment. Each training scene has one candidate per error
magnitude bin from 0.05 to 5 m, so the right answer is "the one that barely moved", which a 10-line nearest-neighbour
ranker solves 100%. Every scene starts on the start line. Features are not normalised. In the loop, all 5 candidates
are within ~0.1–0.8 m of each other and the differences are subtle: the model never saw that.

## The correct direction

```mermaid
flowchart TD
  A["1. Generate training data from the LOOP,<br/>not from synthetic magnitude bins"] --> B["2. Train with the in-loop contract:<br/>observation vs map-predicted cones"]
  B --> C["3. Add an explicit reject / ambiguity head<br/>(calibrated, not min-max per frame)"]
  C --> D["4. Score on the held-out in-loop set<br/>with tools/gnn_bench"]
  D -->|"beats colour-NN on every target"| E["5. Run in the loop:<br/>scorer=gnn in the simulator, then FSDS"]
  D -->|"does not"| A
```

1. **Data from the loop.** `python tools/gnn_bench/make_inloop_bench.py` runs the shipped SLAM in the headless
   simulator and records every ranking problem it solves, with the true error of each candidate. Change the seeds
   and track families (`make_track(family, seed)`; families: gentle, technical, periodic, adjacent, repetitive) to
   generate training data. Keep tracks with seeds 0–1 for test only. `tools/gnn_bench/make_bench.py` makes harder
   synthetic sets (periodic straights, ambiguity cases).
2. **Same contract in training and serving.** Train on (observation, predicted map cones per candidate) exactly as
   `ScoringRequest` delivers them. Normalise features and save the normaliser in the checkpoint.
3. **Say when you don't know.** Train a calibrated score so that "every candidate is bad" and "two candidates tie"
   are visible. A confident wrong pick is far worse than no pick: the loop can skip a frame safely.
4. **Measure against the baseline, every time.** Report every number next to colour-NN on the same frames.
5. **Then the loop.** `scoring_backend: gnn` in `sgmh_core.DEFAULTS` (or `scorer=gnn` in `tools/fsds/run_fsds.py`).

## Mandatory: the constellation method is what is being tested

The research question is whether **the constellation construction** helps, not whether some GNN can rank poses.
A generic point-cloud GNN that ranks well does not answer it. Keep every part of the method in the model, inside
the `ScoringRequest` contract (observation vs map-predicted cones per candidate):

| Component | What must be in the implementation |
| --- | --- |
| Shared stochastic sampling | One sampling distribution shared by the reference and all candidates of a frame |
| Cone-centric density | Higher sampling density around cones |
| Auxiliary nodes | Intermediate sampled nodes between cones |
| Zigzag connections | Edges routed through intermediate nodes |
| Enriched statistics | Node, edge and path statistics |
| Vehicle reference node | A node at the car origin, with heading-sensitive (vehicle-relative directional) features |

**Validate the representation before long retraining.** Build constellations for a few in-loop frames, plot them,
and check they behave as intended: the true candidate's constellation should match the reference better than a
shifted one, before any learning. Cone-only statistics are not a substitute for this check (the earlier
representation check never built a constellation).

## Mandatory: ablations, all executed

Every row is a trained and scored model on the same held-out frames, not a plan:

| Experiment | What it establishes |
| --- | --- |
| Colour-NN | Conventional baseline |
| Cone-only GNN | Whether learning helps at all |
| Cone + vehicle node | Whether vehicle anchoring helps |
| Shared-sampling constellation GNN | Whether stochastic construction helps |
| Enriched constellation GNN | Whether edge and path statistics help |
| Independently sampled constellation GNN | Whether sharing one distribution helps |

If the full model wins, the table must show which component earns the credit. If it does not, that is a result too:
report it.

## Mandatory: supervision, no manual labels

Run both and compare; do not assume either is better:

1. **Self-supervised:** targets from known programmatic geometric perturbations of a frame.
2. **Automatically labelled in-loop:** realistic candidates from `make_inloop_bench.py`, labelled with their simulator
   pose error. (This is supervised learning on simulator labels, not unsupervised.)

## Mandatory: rejection that cannot inflate accuracy

A model that rejects 80% of hard frames and is right on the rest is not useful. Report:

- a **risk-coverage curve**: top-1, regret and catastrophic-pick rate as the share of accepted frames falls from 100%;
- at the **operating threshold you choose**: acceptance rate, false-acceptance rate (accepted but > 0.5 m off),
  false-rejection rate, and catastrophic picks.

Rejection AUC > 0.95 alone is not enough.

## Mandatory: end-to-end latency

The budget covers the whole scoring backend for one frame: sampling, constellation construction, feature extraction,
tensor preparation, forward pass, ranking and rejection. Report p50, p95 and p99 on CPU. The earlier feature
preparation alone took about 87.5 ms, so a fast forward pass is not the measure.

## Mandatory: statistics

- At least 3 training seeds; held-out tracks (seeds 0–1 and a family not used in training).
- Paired comparison with colour-NN on the same frames, with confidence intervals.
- Yaw error of the picked candidate alongside translational regret.

## Pass / fail targets (held-out in-loop set, known map)

Two in-loop sets exist. The GNN numbers above are on the earlier 671-frame set, where colour-NN scores 69.6% /
0.158 m (re-checked). The set re-recorded with the shipped code (`make_inloop_bench.py`, 648 frames) is easier
for colour-NN; the GNN has not been scored on it yet. **The bar is always colour-NN on the same frames:**

| Metric | colour-NN, earlier set | colour-NN, re-recorded set | Your target |
| --- | --- | --- | --- |
| Top-1 | 69.6% | 89.4% | above colour-NN on the same set |
| Regret p95 | 0.158 m | 0.024 m | at or below colour-NN on the same set |
| Yaw error of the pick, p95 | not yet reported | | at or below colour-NN on the same set |
| Rejection AUC | 0.95–0.98 (synthetic) | | > 0.95, plus a risk-coverage curve |
| At your operating threshold | | | false acceptance < 2%, catastrophic picks < 1%, coverage stated |
| Periodic straights | flags a near-tie in 67–92% | | flags near-ties at least as often, catastrophic picks < 5% |
| Latency, full scoring backend, CPU | not measured | | p95 < 50 ms end to end; forward pass < 20 ms |

All six ablations must be in the PR. A pass needs the confidence interval against colour-NN to exclude zero, over 3
seeds.

On the **online** set every scorer is at chance against the true pose (15–20%): once the map has drifted, the
candidate that best fits the map is not the one nearest the truth. Do not chase that number; it is a map problem
(Daksh's loop closure). Train and judge on the known-map set first.

## How to run

```bash
python tools/gnn_bench/make_inloop_bench.py                  # records tools/gnn_bench/data_inloop/*.json
python tools/gnn_bench/score_bench.py tools/gnn_bench/data_inloop   # baselines: random, prior-closest, colour-NN, chamfer
FSMATCH_ROOT=<path>/fs-constellation-match SGMH_GNN_CHECKPOINT=<path>/model.pt \
  python tools/gnn_bench/score_gnn.py data=tools/gnn_bench/data_inloop   # your model, same metrics
python tools/gnn_bench/positive_control.py                    # sanity: your loader on your own test split
```

Everything runs on CPU. Numbers in a PR need: the command, the config, the data file, the seeds, the raw metrics,
the colour-NN number on the same frames, and the frames where the model fails (with plots). Do not relax a target to
make a test pass.
