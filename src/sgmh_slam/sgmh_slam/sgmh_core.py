"""ROS-free core of SGMH-SLAM's slow loop (no registration).

Per perception frame:
  1. take the ESEKF prior and covariance at the cone stamp
  2. HypothesisManager plans the persistent hypotheses (+ recovery scouts)
  3. each candidate is scored at its FIXED pose against the map landmarks predicted from that pose
     (colour-NN now, GNN later; hypothesis_scoring.py)
  4. HypothesisManager.evaluate updates weights / replacements / recovery
  5. one spatially consistent mode is fused (consistent_hypothesis_cluster + fuse_hypotheses) into a pose
     measurement z with covariance R, submitted to the async ESEKF
  6. the landmark map is updated only from the ESEKF posterior of an accepted correction

hypothesis_node.py is a thin ROS wrapper around this class, and the tests drive it directly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from sgmh_slam.hypothesis_manager import HypothesisManager, RecoveryConfig
from sgmh_slam.hypothesis_scoring import (ColourNNScoringBackend, GnnScoringBackend, ReferenceConstellation,
                                          ScoringRequest, predict_candidates)
from sgmh_slam.mapping import LandmarkMap, consistent_hypothesis_cluster, fuse_hypotheses, transform

# Defaults. The scoring / gate / R values are the ones measured best in the SGMH audit (no-ICP, decision D1).
DEFAULTS: dict[str, Any] = {
    "n_hypotheses": 5,
    "seed": 0,                          # < 0 = unseeded
    # hypothesis generation / recovery (HypothesisManager)
    "seed_inflation": 1.5, "seed_floor_xy": 0.10, "seed_floor_theta": 0.02, "seed_max_xy": 1.0,
    "diffusion_xy": 0.05, "diffusion_theta": 0.01, "min_spread_xy": 0.15, "min_spread_theta": 0.03,
    "weight_temperature": 0.3, "weight_forgetting": 0.05, "replace_cost_margin": 25.0,
    "replace_noise_xy": 0.2, "replace_noise_theta": 0.04, "outlier_cost": 4.0,
    "rec_poor_quality": 0.35, "rec_good_quality": 0.55, "rec_max_level": 3, "rec_search_max_xy": 3.0,
    "rec_search_max_theta": 0.35, "rec_max_scouts": 5, "rec_scouts_per_level": 2, "rec_poor_frames": 2,
    "rec_reject_frames": 3, "rec_unc_growth_ratio": 2.0, "rec_unc_abs_xy": 0.30, "rec_exit_good_frames": 3,
    "rec_elite_count": 2, "rec_novelty_floor": 0.5, "rec_min_separation": 0.5,
    # scoring (no registration)
    "scoring_backend": "colour_nn",     # "colour_nn" | "gnn"
    "gnn_checkpoint": "",
    "gnn_src": "",
    "scoring_sigma": 0.12,              # [m] observation noise, widened by the hypothesis spread at run time
    "scoring_q_min": 0.3,
    "scoring_min_matches": 4,
    "scoring_pred_recall_min": 0.6,     # accept if >= 2 matches and >= 60 % of PREDICTED cones are seen (audit L2)
    "sensor_x_min": 0.2, "sensor_x_max": 15.0, "sensor_y_abs_max": 8.0,   # sensor box for map predictions
    # consensus and measurement covariance
    "consensus": "best",                # "best": this frame's lowest-cost accepted candidate is the measurement;
                                        # "weighted": manager's recursive weights fused over one mode (ICP-era rule)
    "consensus_cluster_xy": 0.75, "consensus_cluster_yaw": 0.20, "consensus_ambiguity_ratio": 0.60,
    "ambiguity_reject_xy": 1.0,
    "r_scale": 1.0,                     # R = r_scale * (kernel cov + within-mode spread) + floors
    "meas_floor_xy": 0.05, "meas_floor_theta": 0.01,
    "provisional_meas_cov_scale": 4.0,
    "ranking_margin_gain": 10.0,        # R *= 1 + gain * max(0, (ref - margin) / ref)  (audit L)
    "ranking_margin_ref": 0.1,
    # map
    "landmark_merge_radius": 0.45, "landmark_confirm_count": 2,
    "extend_tentative_from_prior": False,
    "freeze_map": False,                # localisation only (known / completed map, e.g. trackdrive lap 2+): never edit it
    "max_awaiting": 12,
}


def build_manager(p: dict, rng: np.random.Generator) -> HypothesisManager:
    cfg = RecoveryConfig(
        n_persistent=int(p["n_hypotheses"]),
        seed_floor_xy=p["seed_floor_xy"], seed_floor_theta=p["seed_floor_theta"], seed_inflation=p["seed_inflation"],
        diffusion_xy=p["diffusion_xy"], diffusion_theta=p["diffusion_theta"],
        min_spread_xy=p["min_spread_xy"], min_spread_theta=p["min_spread_theta"], seed_max_xy=p["seed_max_xy"],
        outlier_cost=p["outlier_cost"], icp_pull=0.0,          # no registration: hypotheses are not pulled anywhere
        weight_temperature=p["weight_temperature"], weight_forgetting=p["weight_forgetting"],
        replace_cost_margin=p["replace_cost_margin"],
        replace_noise_xy=p["replace_noise_xy"], replace_noise_theta=p["replace_noise_theta"],
        poor_quality=p["rec_poor_quality"], good_quality=p["rec_good_quality"],
        max_level=int(p["rec_max_level"]), search_max_xy=p["rec_search_max_xy"],
        search_max_theta=p["rec_search_max_theta"], max_scouts=int(p["rec_max_scouts"]),
        scouts_per_level=int(p["rec_scouts_per_level"]), poor_frames_to_expand=int(p["rec_poor_frames"]),
        reject_to_expand=int(p["rec_reject_frames"]), unc_growth_ratio=p["rec_unc_growth_ratio"],
        unc_abs_xy=p["rec_unc_abs_xy"], exit_good_frames=int(p["rec_exit_good_frames"]),
        elite_count=int(p["rec_elite_count"]), novelty_floor=p["rec_novelty_floor"],
        min_sep=p["rec_min_separation"],
    )
    return HypothesisManager(cfg, rng)


def build_scorer(p: dict):
    kw = dict(sigma=float(p["scoring_sigma"]), outlier_cost=float(p["outlier_cost"]), q_min=float(p["scoring_q_min"]),
              min_matches=int(p["scoring_min_matches"]), pred_recall_min=float(p["scoring_pred_recall_min"]))
    if p["scoring_backend"] == "gnn":
        import sys
        if p["gnn_src"]:
            sys.path.insert(0, str(p["gnn_src"]))
        import torch
        import fsmatch.config as fc
        from fsmatch.inference.ranker import HypothesisRanker
        # the checkpoint pickle only references fsmatch.config dataclasses and tensors: load it without executing code
        torch.serialization.add_safe_globals(
            [getattr(fc, n) for n in dir(fc) if n.endswith("Config") and isinstance(getattr(fc, n), type)])
        payload = torch.load(str(p["gnn_checkpoint"]), map_location="cpu", weights_only=True)
        return GnnScoringBackend(HypothesisRanker.load(payload), **kw)
    if p["scoring_backend"] != "colour_nn":
        raise ValueError(f"unknown scoring_backend {p['scoring_backend']!r}")
    return ColourNNScoringBackend(**kw)


@dataclass
class FrameResult:
    """Outcome of one perception frame. When `z` is set, submit (z, R) to the ESEKF at time `t` and later call
    on_posterior / on_rejected with `ctx`."""
    reason: str
    t: float
    z: Optional[np.ndarray] = None
    R: Optional[np.ndarray] = None
    ctx: dict = field(default_factory=dict)


class SgmhLocaliser:
    def __init__(self, params: Optional[dict] = None, scorer=None, rng: Optional[np.random.Generator] = None):
        self.p = dict(DEFAULTS)
        if params:
            unknown = set(params) - set(DEFAULTS)
            if unknown:
                raise ValueError(f"unknown SGMH parameters: {sorted(unknown)}")
            self.p.update(params)
        seed = int(self.p["seed"])
        self.rng = rng if rng is not None else np.random.default_rng(None if seed < 0 else seed)
        self.mgr = build_manager(self.p, self.rng)
        self.map = LandmarkMap(merge_radius=float(self.p["landmark_merge_radius"]),
                               confirm_count=int(self.p["landmark_confirm_count"]))
        self.scorer = scorer if scorer is not None else build_scorer(self.p)
        self.frame = 0
        self.map_tick = 0
        self.counters = {"frames": 0, "map_init": 0, "no_map_support": 0, "no_valid": 0, "ambiguous": 0,
                         "spread": 0, "submitted": 0, "provisional": 0, "accepted": 0, "rejected": 0}

    # ------------------------------------------------------------------------------------------ frame
    def process(self, t: float, obs: np.ndarray, colours: np.ndarray, prior: np.ndarray, P3: np.ndarray) -> FrameResult:
        p = self.p
        obs = np.asarray(obs, float).reshape(-1, 2)
        colours = np.asarray(colours, np.int64).reshape(-1)
        prior = np.asarray(prior, float).reshape(3)
        P3 = np.asarray(P3, float).reshape(3, 3)
        self.frame += 1
        self.counters["frames"] += 1
        ctx = {"frame": self.frame, "t": float(t), "obs": obs, "colours": colours, "prior": prior, "P": P3}
        if len(obs) == 0:
            return FrameResult("empty", t, ctx=ctx)
        if self.map.size == 0:
            # bootstrap landmarks stay tentative until re-observed from an independent viewpoint
            self.map.add(transform(obs, prior), self.map_tick, confirmed=False, vehicle_xy=prior[:2], colours=colours)
            self.counters["map_init"] += 1
            return FrameResult("map_init", t, ctx=ctx)
        if not self.mgr.claim_frame(self.frame):
            return FrameResult("duplicate", t, ctx=ctx)

        plan = self.mgr.plan(prior, P3)
        poses = np.asarray(plan.poses, float).reshape(-1, 3)
        fxy, fth = self.mgr._sigmas(P3)
        box = dict(x_min=p["sensor_x_min"], x_max=p["sensor_x_max"], y_abs_max=p["sensor_y_abs_max"])
        min_m = int(p["scoring_min_matches"])

        def run(mxy, mcl):
            cands = predict_candidates(mxy, mcl, poses, t, self.frame, **box)
            req = ScoringRequest(ReferenceConstellation(obs, t, self.frame, colours), cands,
                                 frame_info={"kernel_xy": fxy, "kernel_theta": fth, "backend_inputs": "map_prediction"})
            return self.scorer.score(req)

        ids, map_xy = self.map.confirmed()
        map_cls = self.map.colour[ids]
        mode, res, support = "confirmed", None, 0
        if len(map_xy) >= min_m:
            res = run(map_xy, map_cls)
            support = max(sc.quality.matches for sc in res.scores)
        if support < min_m:                 # too little confirmed geometry in view: add tentative landmarks
            t_ids, t_xy = self.map.tentative()
            if len(t_xy) and len(map_xy) + len(t_xy) >= min_m:
                res = run(np.vstack([map_xy, t_xy]) if len(map_xy) else t_xy,
                          np.concatenate([map_cls, self.map.colour[t_ids]]))
                mode = "provisional"
                self.counters["provisional"] += 1
            elif res is None:
                self.mgr.note_correction_outcome(False)
                self.counters["no_map_support"] += 1
                self.extend_from_prior(ctx)
                return FrameResult("no_map_support", t, ctx=ctx)
        ctx["mode"] = mode
        by_id = {sc.hypothesis_id: sc for sc in res.scores}
        cost = np.array([by_id[i].backend_data["cost"] for i in range(len(poses))], dtype=float)
        ok = np.array([by_id[i].quality.accepted for i in range(len(poses))], dtype=bool)
        kcov = np.tile(np.diag([fxy ** 2, fxy ** 2, fth ** 2])[None], (len(poses), 1, 1))
        ev = self.mgr.evaluate(prior=prior, P3=P3, seed_poses=poses, refined=poses, ok=ok, seed_cost=cost,
                               refined_cost=cost, n_obs=len(obs), covs=kcov, matched_ids=[set() for _ in poses],
                               allow_low_quality=mode == "provisional")
        ctx["level"] = ev.level
        if not ev.use_any:
            self.mgr.note_correction_outcome(False)
            self.counters["no_valid"] += 1
            self.extend_from_prior(ctx)
            return FrameResult("no_valid_hypothesis", t, ctx=ctx)
        if p["consensus"] == "best":
            # The manager's weights are recursive and its cloud is re-centred on the prior every frame; averaging it
            # shrinks every correction toward the prior (steady lag against a wheel-scale bias). Without registration
            # the measurement is this frame's best accepted candidate; ambiguity is handled by the margin-aware R.
            okc = np.flatnonzero(ok)
            if len(okc) == 0:
                self.mgr.note_correction_outcome(False)
                self.counters["no_valid"] += 1
                self.extend_from_prior(ctx)
                return FrameResult("no_valid_hypothesis", t, ctx=ctx)
            b = int(okc[np.argmin(cost[okc])])
            z = poses[b].copy()
            R = kcov[b].copy()
            R = float(p["r_scale"]) * R + np.diag([float(p["meas_floor_xy"]) ** 2] * 2 + [float(p["meas_floor_theta"]) ** 2])
            return self._finish(ctx, t, z, R, cost, len(obs), mode)
        est = ev.fuse_refined
        cluster, modes = consistent_hypothesis_cluster(
            est, ev.fuse_w, ev.fuse_cov, xy_gate=float(p["consensus_cluster_xy"]),
            yaw_gate=float(p["consensus_cluster_yaw"]), ambiguity_ratio=float(p["consensus_ambiguity_ratio"]))
        if modes["ambiguous"] or len(cluster) == 0:
            self.mgr.note_correction_outcome(False)     # ambiguity must not create map content
            self.counters["ambiguous"] += 1
            return FrameResult("ambiguous_modes", t, ctx=ctx)
        z, R, spread = fuse_hypotheses(est[cluster], ev.fuse_w[cluster], ev.fuse_cov[cluster])
        if math.sqrt(max(spread[0, 0], spread[1, 1])) > float(p["ambiguity_reject_xy"]):
            self.mgr.note_correction_outcome(False)
            self.counters["spread"] += 1
            self.extend_from_prior(ctx)
            return FrameResult("hypotheses_disagree", t, ctx=ctx)
        R = float(p["r_scale"]) * R + np.diag([float(p["meas_floor_xy"]) ** 2] * 2 + [float(p["meas_floor_theta"]) ** 2])
        return self._finish(ctx, t, z, R, cost, len(obs), mode)

    def _finish(self, ctx, t, z, R, cost, n_obs, mode):
        p = self.p
        if mode == "provisional":
            R = R * float(p["provisional_meas_cov_scale"])
        gain = float(p["ranking_margin_gain"])
        if gain > 0 and len(cost) > 1:
            c = np.sort(cost)
            margin = (c[1] - c[0]) / (max(n_obs, 1) * float(p["outlier_cost"]))
            ref = float(p["ranking_margin_ref"])
            R = R * (1.0 + gain * max(0.0, (ref - margin) / ref))
            ctx["ranking_margin"] = float(margin)
        self.counters["submitted"] += 1
        return FrameResult("measurement", t, z=np.asarray(z, float), R=0.5 * (R + R.T), ctx=ctx)

    # ------------------------------------------------------------------------- ESEKF verdicts
    def on_posterior(self, ctx: dict, pose, P3=None, soft: bool = False) -> dict:
        """The ESEKF accepted the correction: integrate the frame's cones at the corrected pose."""
        self.counters["accepted"] += 1
        self.mgr.note_correction_outcome(True, soft=soft)
        if self.p["freeze_map"]:
            return {"matched": 0, "added": 0, "quarantined": 0}
        self.map_tick += 1
        pose = np.asarray(pose, float).reshape(3)
        stats = self.map.integrate(transform(ctx["obs"], pose), self.map_tick, vehicle_pose=pose, pose_cov=P3,
                                   colours=ctx["colours"], localisation_confident=True)
        self.map.prune(self.map_tick)
        return stats

    def on_rejected(self, ctx: dict, soft: bool = False) -> None:
        """The ESEKF gated / dropped the correction (or it never arrived)."""
        self.counters["rejected"] += 1
        self.mgr.note_correction_outcome(False, soft=soft)
        self.extend_from_prior(ctx)

    def extend_from_prior(self, ctx: dict) -> None:
        """Uncertain frames never confirm or move landmarks. Optionally they add TENTATIVE ones at the prior."""
        if self.p["freeze_map"]:
            return
        self.map_tick += 1
        if self.p["extend_tentative_from_prior"] and len(ctx.get("obs", ())):
            self.map.integrate(transform(ctx["obs"], ctx["prior"]), self.map_tick, update_existing=False,
                               vehicle_pose=ctx["prior"], pose_cov=ctx.get("P"), colours=ctx.get("colours"),
                               allow_new=True, confirm=False)
        self.map.prune(self.map_tick)

    # --------------------------------------------------------------------------------- outputs
    def confirmed_landmarks(self):
        """(xy (N,2), colours (N,), cov (N,2,2)) of confirmed landmarks."""
        ids, xy = self.map.confirmed()
        return xy, self.map.colour[ids], self.map.cov[ids]
