# SGMH-SLAM: next steps

| Who | Brief | One line |
| --- | --- | --- |
| Daksh | [DAKSH.md](DAKSH.md) | Make the online map trustworthy: derived R, no double counting, loop closure, real sensors |
| Sakshi | [SAKSHI.md](SAKSHI.md) | Train a ranker on in-loop data that beats colour-NN and says when it cannot tell |

Tools both briefs use:

- `tools/sgmh_sim`: headless simulator (tracks, bicycle driver, IMU/wheel and cone sensor models).
- `tools/gnn_bench`: records the slow loop's ranking problems and scores any ranker on them.
- `tools/fsds`: FSDS 2.2.0 harness (localhost RPC), live debug viewer, run summaries.
