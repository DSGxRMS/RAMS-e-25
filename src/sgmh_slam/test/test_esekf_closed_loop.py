"""ESEKF maths + closed-loop regressions (numpy only).

Thresholds come from measured behaviour on the legacy oval (audit R1): known map 0.062 m mean / 0.134 m
max; map built from ground-truth poses 0.060 / 0.171. They guard the localisation front end. The
online-map case is deliberately not asserted here: it currently drifts (no loop closure, audit R3).
"""
from sgmh_slam.test_esekf_sim import run_closed_loop, test_icp, test_jacobians, test_replay_equivalence  # noqa: F401


def test_known_map_localisation():
    ek, dr, kf = run_closed_loop(use_icp=True, oracle_map=True, verbose=False)
    assert ek.mean() < 0.15 and ek.max() < 0.3
    assert kf.stats["accepted"] > 250


def test_mapping_with_true_poses():
    ek, dr, kf = run_closed_loop(use_icp=True, map_pose="gt", verbose=False)
    assert ek.mean() < 0.15 and ek.max() < 0.35
