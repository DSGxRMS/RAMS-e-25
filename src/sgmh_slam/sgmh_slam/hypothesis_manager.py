"""
hypothesis_manager.py — adaptive hypothesis generation / replacement / recovery (no ROS dependency)

Owns everything about the *persistent* pose hypotheses that used to live inline in hypothesis_node.py
(`_seed_hypotheses`, `_enforce_spread`, weights, replacement). The node keeps doing the ICP; this module
decides WHERE to start it and WHAT to keep afterwards.

Design rules (match the existing stack)
  * five persistent hypotheses in normal operation; they are multi-start ICP seeds around the ESEKF pose,
    NOT a second filter. Offsets are relative to the ESEKF pose and re-centred every frame.
  * recovery only ever ADDS transient "scouts" (ICP-evaluated, never written to the connector) and widens
    the seed distribution. After recovery the cloud contracts back to the normal distribution.
  * one evidence update per perception frame (claim_frame), however many candidates were evaluated on it.

Public flow per frame
    plan   = mgr.plan(esekf_pose, esekf_P3)                         # seeds: n persistent + k scouts
    ...node runs ICP on every seed, scores them...
    ev     = mgr.evaluate(...)                                      # weights, replacement, fusion set, state machine
    mgr.note_correction_outcome(accepted, soft)                     # from ESEKF status (async, later)
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def wrap_angle(a):
    return (np.asarray(a, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class RecoveryConfig:
    n_persistent: int = 5
    # ---- normal search distribution (defaults = current hypothesis_node parameters) -------------------
    seed_floor_xy: float = 0.10
    seed_floor_theta: float = 0.02
    seed_inflation: float = 1.5
    diffusion_xy: float = 0.05
    diffusion_theta: float = 0.01
    min_spread_xy: float = 0.15
    min_spread_theta: float = 0.03
    seed_max_xy: float = 1.0
    p_fraction: float = 0.5            # spread floor = p_fraction * ESEKF sigma (existing 0.5)
    mahalanobis_reach: float = 2.0     # in recovery the search must cover >= this many ESEKF sigmas
    # ---- diversity ------------------------------------------------------------------------------------
    min_sep: float = 0.5               # min distance between persistent hypotheses, in spread-sigma units
    elite_count: int = 2               # best good hypotheses are never replaced / pushed around
    # ---- scoring / replacement ------------------------------------------------------------------------
    outlier_cost: float = 4.0          # must equal the ICP outlier_cost (used to normalise cost to 0..1)
    icp_pull: float = 0.3
    weight_temperature: float = 0.3
    weight_forgetting: float = 0.05
    replace_cost_margin: float = 25.0  # relative test, kept from the old node
    replace_noise_xy: float = 0.2
    replace_noise_theta: float = 0.04
    replace_cov_gain: float = 2.0      # replacement noise >= gain * source ICP sigma
    replace_prior_frac: float = 0.25   # share of replacements drawn around the ESEKF pose (not ICP consensus)
    promote_margin: float = 0.10       # scout must beat the slot it takes by this much quality
    # ---- absolute quality (0 = nothing matches, 1 = every observation matches tightly) -----------------
    poor_quality: float = 0.35
    good_quality: float = 0.55
    # ---- recovery state machine -----------------------------------------------------------------------
    max_level: int = 3
    expansion: tuple = (1.0, 1.8, 3.0, 5.0)     # search multiplier per level
    search_max_xy: float = 3.0
    search_max_theta: float = 0.35
    scouts_per_level: int = 2
    max_scouts: int = 5
    poor_frames_to_expand: int = 2
    reject_to_expand: int = 3
    unc_growth_ratio: float = 2.0
    unc_abs_xy: float = 0.30
    unc_base_floor: float = 0.05
    escalation_cooldown: int = 2
    exit_good_frames: int = 3
    reinit_frames: int = 8             # failing at max level this long => wide re-seed
    contract_frames: int = 8           # frames of cloud contraction after returning to level 0
    contract_rate: float = 0.7
    contract_slack: float = 2.0
    tabu_frames: int = 6
    tabu_radius: float = 0.30
    # ---- evidence independence ------------------------------------------------------------------------
    evidence_window: int = 3           # frames of matched-landmark history
    novelty_floor: float = 0.5         # 1.0 disables novelty tempering


@dataclass
class Plan:
    poses: np.ndarray                  # (n + k, 3) world poses; first n are the persistent hypotheses
    n_persistent: int
    weights: np.ndarray                # (n,)
    level: int
    sigma_xy: float
    sigma_theta: float


@dataclass
class Evaluation:
    particles: np.ndarray              # (n,3) new persistent poses
    w: np.ndarray                      # (n,) new persistent weights
    replaced: np.ndarray               # (n,) bool: slot was re-drawn or taken by a scout
    promoted: list                     # [(scout_index, slot)]
    fuse_refined: np.ndarray           # (m,3) poses contributing to the ESEKF measurement (ICP results)
    fuse_particle: np.ndarray          # (m,3) same set, hypothesis-particle poses
    fuse_w: np.ndarray                 # (m,)
    fuse_cov: np.ndarray               # (m,3,3)
    frame_poor: bool
    frame_good: bool
    quality: float
    evidence_factor: float
    level: int
    mode: str
    neff: float
    events: list = field(default_factory=list)

    @property
    def promoted_scouts(self) -> set:
        return {s for s, _ in self.promoted}

    @property
    def use_any(self) -> bool:
        return len(self.fuse_w) > 0


class HypothesisManager:
    def __init__(self, cfg: Optional[RecoveryConfig] = None, rng: Optional[np.random.Generator] = None):
        self.cfg = cfg or RecoveryConfig()
        self.n = int(self.cfg.n_persistent)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.offsets: Optional[np.ndarray] = None       # (n,3) persistent offsets from the ESEKF pose
        self.w = np.full(self.n, 1.0 / self.n)
        self.level = 0
        self.poor_streak = 0
        self.good_streak = 0
        self.reject_streak = 0
        self._cooldown = 0
        self._max_fail = 0
        self._contract_left = 0
        self._unc = 0.0
        self._unc_base: Optional[float] = None
        self._tabu: list = []                           # [(offset_xy, expires_at_plan_frame)]
        self._plausible: Optional[np.ndarray] = None    # best non-failed candidate offset (x, y, theta)
        self._plan_frame = 0
        self._claimed: deque = deque(maxlen=64)
        self._ids_hist: deque = deque(maxlen=max(int(self.cfg.evidence_window), 1))

    # ------------------------------------------------------------------ status
    @property
    def mode(self) -> str:
        return "recovery" if self.level > 0 else "normal"

    @property
    def multiplier(self) -> float:
        e = self.cfg.expansion
        return float(e[min(self.level, len(e) - 1)])

    @property
    def uncertainty_rising(self) -> bool:
        c = self.cfg
        base = max(self._unc_base if self._unc_base is not None else 0.0, c.unc_base_floor)
        return self._unc > c.unc_abs_xy and self._unc > c.unc_growth_ratio * base

    def note_uncertainty(self, P3) -> None:
        self._unc = math.sqrt(max(float(P3[0][0]), float(P3[1][1]), 0.0))
        if self._unc_base is None:
            self._unc_base = self._unc

    def note_correction_outcome(self, accepted: bool, soft: bool = False) -> None:
        """ESEKF verdict (or a withheld / unconfirmed correction). Clean acceptance is the only reset."""
        if accepted and not soft:
            self.reject_streak = 0
            self._unc_base = self._unc
            self._tabu.clear()
        else:
            self.reject_streak += 1

    def claim_frame(self, frame: int) -> bool:
        """True exactly once per perception frame: the guard against counting one frame as two measurements."""
        if frame in self._claimed:
            return False
        self._claimed.append(frame)
        return True

    # ----------------------------------------------------------------- search
    def _sigmas(self, P3):
        c, m = self.cfg, self.multiplier
        sx = math.sqrt(max(float(P3[0][0]), float(P3[1][1]), 0.0))
        st = math.sqrt(max(float(P3[2][2]), 0.0))
        fxy = max(c.min_spread_xy, c.p_fraction * sx) * m
        fth = max(c.min_spread_theta, c.p_fraction * st) * m
        if self.level > 0:
            fxy = max(fxy, c.mahalanobis_reach * sx)
            fth = max(fth, c.mahalanobis_reach * st)
        return min(fxy, c.search_max_xy), min(fth, c.search_max_theta)

    def _tabu_radius(self, fxy):
        return max(self.cfg.tabu_radius, 0.25 * fxy)

    def _tabu_hit(self, xy, fxy) -> bool:
        r = self._tabu_radius(fxy)
        return any(e >= self._plan_frame and float(np.hypot(*(np.asarray(xy) - t))) < r for t, e in self._tabu)

    def _recenter(self, off):
        return off - self.w @ off

    def _enforce_spread(self, off, fxy, fth):
        w = self.w
        dev = off - w @ off
        sx = math.sqrt(max(float(w @ (dev[:, 0] ** 2 + dev[:, 1] ** 2)) / 2.0, 0.0))
        st = math.sqrt(max(float(w @ dev[:, 2] ** 2), 0.0))
        if sx < fxy:
            dev[:, :2] += self.rng.normal(size=(len(dev), 2)) * math.sqrt(fxy ** 2 - sx ** 2)
        if st < fth:
            dev[:, 2] += self.rng.normal(size=len(dev)) * math.sqrt(fth ** 2 - st ** 2)
        return dev - w @ dev

    def _enforce_separation(self, off, fxy, fth):
        """Push non-elite hypotheses apart if closer than min_sep (in spread-sigma units)."""
        c, n = self.cfg, len(off)
        scale = np.array([fxy, fxy, max(fth, 1e-3)])
        z = off / scale
        elite = set(np.argsort(-self.w)[: c.elite_count].tolist())
        for _ in range(3):
            moved = False
            for i in range(n):
                if i in elite:
                    continue
                for j in range(n):
                    if i == j:
                        continue
                    d = z[i] - z[j]
                    dist = float(np.linalg.norm(d))
                    if dist < c.min_sep:
                        if dist < 1e-9:
                            d = self.rng.normal(size=3)
                            dist = float(np.linalg.norm(d))
                        z[i] += d / dist * (c.min_sep - dist)
                        moved = True
            if not moved:
                break
        return z * scale

    def _sep_ok(self, cand, others, fxy, fth) -> bool:
        if len(others) == 0:
            return True
        scale = np.array([fxy, fxy, max(fth, 1e-3)])
        d = np.asarray(others, float) - cand
        d[:, 2] = wrap_angle(d[:, 2])
        return bool(np.all(np.linalg.norm(d / scale, axis=1) >= self.cfg.min_sep))

    def _draw_scouts(self, k, fxy, fth):
        """Transient search candidates (offsets from the ESEKF pose): prior-centred, plausible-centred, ring."""
        if k <= 0:
            return np.empty((0, 3))
        sig = np.array([fxy, fxy, fth])
        phase = self.rng.uniform(0.0, 2.0 * math.pi)
        out = []
        for j in range(k):
            o = None
            for _ in range(12):
                kind = j % 3
                if kind == 1 and self._plausible is not None:
                    o = self._plausible + self.rng.normal(size=3) * sig * 0.5
                elif kind == 0:
                    o = self.rng.normal(size=3) * sig
                else:
                    ang = phase + 2.0 * math.pi * (j + self.rng.uniform(-0.25, 0.25)) / max(k, 1)
                    r = fxy * self.rng.uniform(0.6, 1.4)
                    o = np.array([r * math.cos(ang), r * math.sin(ang), self.rng.normal() * fth])
                if not self._tabu_hit(o[:2], fxy):
                    break
            out.append(o)
        return np.asarray(out)

    # ------------------------------------------------------------------- plan
    def plan(self, pose, P3) -> Plan:
        c, n = self.cfg, self.n
        pose = np.asarray(pose, float).reshape(3)
        self._plan_frame += 1
        self.note_uncertainty(P3)
        self._tabu = [(t, e) for t, e in self._tabu if e >= self._plan_frame]
        fxy, fth = self._sigmas(P3)
        m = self.multiplier
        if self.offsets is None:
            s = np.array([c.seed_floor_xy, c.seed_floor_xy, c.seed_floor_theta]) * c.seed_inflation
            self.offsets = self.rng.normal(size=(n, 3)) * s
            self.offsets -= self.w @ self.offsets
        diff = np.array([c.diffusion_xy, c.diffusion_xy, c.diffusion_theta]) * m
        off = self.offsets + self.rng.normal(size=(n, 3)) * diff
        off = self._enforce_spread(off, fxy, fth)
        off = self._enforce_separation(off, fxy, fth)
        off = self._recenter(off)
        cap = min(c.seed_max_xy * m, c.search_max_xy)
        norms = np.hypot(off[:, 0], off[:, 1])
        off[:, :2] *= np.where(norms > cap, cap / np.maximum(norms, 1e-9), 1.0)[:, None]

        k = min(c.max_scouts, c.scouts_per_level * self.level)
        scouts = self._draw_scouts(k, fxy, fth)
        offsets = np.vstack([off, scouts]) if k else off
        poses = pose + offsets
        poses[:, 2] = wrap_angle(poses[:, 2])
        return Plan(poses=poses, n_persistent=n, weights=self.w.copy(), level=self.level,
                    sigma_xy=fxy, sigma_theta=fth)

    # ------------------------------------------------------------- evaluation
    def _evidence_factor(self, ids) -> float:
        """<1 when this frame mostly re-observes landmarks seen in the last few frames."""
        c = self.cfg
        ids = set(ids)
        if not ids:
            return 1.0
        seen = set().union(*self._ids_hist) if self._ids_hist else set()
        novelty = len(ids - seen) / len(ids)
        self._ids_hist.append(ids)
        return float(np.clip(c.novelty_floor + (1.0 - c.novelty_floor) * novelty, c.novelty_floor, 1.0))

    def _draw_replacement(self, src_pose, src_w, src_cov, prior, fxy, fth, taken):
        c, m = self.cfg, self.multiplier
        p_prior = c.replace_prior_frac if self.level == 0 else 0.5
        cand = prior.copy()
        for _ in range(12):
            if len(src_pose) and self.rng.random() >= p_prior:
                pr = np.asarray(src_w, float)
                k = int(self.rng.choice(len(src_pose), p=pr / pr.sum()))
                cx = math.sqrt(max(float(src_cov[k][0][0]), float(src_cov[k][1][1]), 0.0))
                ct = math.sqrt(max(float(src_cov[k][2][2]), 0.0))
                sxy = min(max(c.replace_noise_xy, c.replace_cov_gain * cx) * m, c.search_max_xy)
                sth = min(max(c.replace_noise_theta, c.replace_cov_gain * ct) * m, c.search_max_theta)
                cand = src_pose[k] + self.rng.normal(size=3) * np.array([sxy, sxy, sth])
            else:
                cand = prior + self.rng.normal(size=3) * np.array([fxy, fxy, fth])
            cand = cand.copy()
            cand[2] = float(wrap_angle(cand[2]))
            if self._tabu_hit(cand[:2] - prior[:2], fxy):
                continue
            if self._sep_ok(cand, taken, fxy, fth):
                break
        return cand

    def _contract(self, off, w, P3):
        c = self.cfg
        dev = off - w @ off
        sx = math.sqrt(max(float(w @ (dev[:, 0] ** 2 + dev[:, 1] ** 2)) / 2.0, 0.0))
        st = math.sqrt(max(float(w @ dev[:, 2] ** 2), 0.0))
        px = math.sqrt(max(float(P3[0][0]), float(P3[1][1]), 0.0))
        pt = math.sqrt(max(float(P3[2][2]), 0.0))
        tx = max(c.min_spread_xy, c.p_fraction * px) * c.contract_slack
        tt = max(c.min_spread_theta, c.p_fraction * pt) * c.contract_slack
        fx = 1.0 if sx <= tx else max(c.contract_rate, tx / sx)
        ft = 1.0 if st <= tt else max(c.contract_rate, tt / st)
        dev[:, :2] *= fx
        dev[:, 2] *= ft
        return dev

    def evaluate(self, prior, P3, seed_poses, refined, ok, seed_cost, refined_cost, n_obs, covs, matched_ids,
                 allow_low_quality: bool = False) -> Evaluation:
        """
        One evidence update for one perception frame. Candidates 0..n-1 are the persistent hypotheses,
        n.. are scouts. seed_cost = truncated-Gaussian cost at the candidate's OWN seed pose,
        refined_cost = cost at its ICP result, matched_ids = landmark ids each candidate matched.
        """
        c, n = self.cfg, self.n
        prior = np.asarray(prior, float).reshape(3)
        seed_poses = np.asarray(seed_poses, float).reshape(-1, 3)
        refined = np.asarray(refined, float).reshape(-1, 3)
        ok = np.asarray(ok, bool).reshape(-1)
        seed_cost = np.asarray(seed_cost, float).reshape(-1)
        refined_cost = np.asarray(refined_cost, float).reshape(-1)
        covs = np.asarray(covs, float).reshape(-1, 3, 3)
        total = len(seed_poses)
        events: list = []
        fxy, fth = self._sigmas(P3)

        # ---- absolute quality in [0,1]: the signal the old relative-cost test could not provide ------
        norm = max(int(n_obs), 1) * c.outlier_cost
        q_seed = np.clip(1.0 - seed_cost / norm, 0.0, 1.0)
        q_ref = np.where(np.isfinite(refined_cost), np.clip(1.0 - refined_cost / norm, 0.0, 1.0), 0.0)
        q_best = np.maximum(q_seed, q_ref)
        okp = ok[:n]
        any_ok, any_okp = bool(ok.any()), bool(okp.any())
        best_c = int(np.argmax(np.where(ok, q_ref, -1.0))) if any_ok else None

        # ---- 1. recursive weights (ONE update for this frame, tempered by landmark novelty) ----------
        f = self._evidence_factor(matched_ids[best_c]) if best_c is not None else 1.0
        cost = np.where(okp, seed_cost[:n], np.inf)
        if any_okp:
            cmin = float(cost.min())
            lik = np.where(okp, np.exp(-0.5 * c.weight_temperature * f * (cost - cmin)), 0.0)
            w = self.w * lik
            w = lik.copy() if w.sum() <= 0 else w
            w = w / w.sum()
            w = (1.0 - c.weight_forgetting) * w + c.weight_forgetting / n
        else:
            cmin = math.inf
            w = self.w.copy()

        # ---- 2. frame-level health -------------------------------------------------------------------
        q_pers = float(np.max(np.where(okp, q_best[:n], 0.0))) if n else 0.0
        q_all = float(np.max(np.where(ok, q_best, 0.0))) if any_ok else 0.0
        frame_poor = (not any_ok) or q_all < c.poor_quality
        frame_good = any_okp and q_pers >= c.good_quality

        # ---- 3. remember where the consensus was: tabu if wrong, plausible if not --------------------
        if best_c is not None:
            cons = refined[best_c] - prior
            cons[2] = float(wrap_angle(cons[2]))
            if frame_poor:
                if float(np.hypot(cons[0], cons[1])) > self._tabu_radius(fxy):
                    self._tabu.append((cons[:2].copy(), self._plan_frame + c.tabu_frames))
                self._plausible = None
            else:
                self._plausible = cons
        else:
            self._plausible = None

        # ---- 4. who is replaceable ------------------------------------------------------------------
        # Normal matching retains the existing absolute-quality survivor rule.
        # In provisional mode, ``ok`` has already applied the complete ICP
        # acceptance contract (matches, fitness, RMSE and association gates), so
        # do not add a stricter cost-derived rejection barrier here.
        good_slot = okp if allow_low_quality else okp & (q_seed[:n] >= c.poor_quality)
        order = np.argsort(-np.where(good_slot, w, -1.0))
        elite = [int(i) for i in order[: c.elite_count] if good_slot[i]]
        if any_okp:
            bad = (~okp) | ((cost - cmin) > c.replace_cost_margin)
        else:
            bad = np.ones(n, dtype=bool)
        if frame_poor:                       # relative margins are blind when everyone is wrong
            bad = bad | ~good_slot
        bad[elite] = False
        surv0 = okp & ~bad

        # ---- 5. scouts that found a better basin take over the worst non-elite slots ----------------
        taken = np.zeros(n, dtype=bool)
        promoted: list = []
        slots = sorted([i for i in range(n) if i not in elite], key=lambda i: (not bad[i], w[i]))
        for s in sorted([i for i in range(n, total) if ok[i]], key=lambda i: -q_ref[i]):
            if not slots or (not allow_low_quality and q_ref[s] < c.poor_quality):
                break
            slot = slots[0]
            if not (bad[slot] or q_ref[s] > q_seed[slot] + c.promote_margin):
                continue
            if any(float(np.hypot(*(refined[s][:2] - refined[p][:2]))) < 0.15 for p, _ in promoted):
                continue
            slots.pop(0)
            taken[slot] = True
            promoted.append((s, slot))
        if promoted:
            events.append(f"scout promoted x{len(promoted)}")
        surv = surv0 & ~taken
        rep = (bad & ~taken)

        # ---- 6. new persistent poses ----------------------------------------------------------------
        d = refined[:n] - seed_poses[:n]
        d[:, 2] = wrap_angle(d[:, 2])
        particles = seed_poses[:n].copy()
        particles[surv] += c.icp_pull * d[surv]
        for s, slot in promoted:
            particles[slot] = refined[s]
        src_pose = [refined[i] for i in np.flatnonzero(surv)] + [refined[s] for s, _ in promoted]
        src_w = [w[i] for i in np.flatnonzero(surv)] + [1.0 / n] * len(promoted)
        src_cov = [covs[i] for i in np.flatnonzero(surv)] + [covs[s] for s, _ in promoted]
        placed = [particles[j] for j in range(n) if surv[j] or taken[j]]
        for i in np.flatnonzero(rep):
            particles[i] = self._draw_replacement(src_pose, src_w, src_cov, prior, fxy, fth, placed)
            placed.append(particles[i])
        particles[:, 2] = wrap_angle(particles[:, 2])

        # ---- 7. measurement set: surviving persistent + promoted scouts ------------------------------
        fr, fp, fw, fc = [], [], [], []
        for i in np.flatnonzero(surv):
            fr.append(refined[i]); fp.append(particles[i]); fw.append(w[i]); fc.append(covs[i])
        for s, _ in promoted:
            fr.append(refined[s]); fp.append(refined[s]); fw.append(1.0 / n); fc.append(covs[s])

        # ---- 8. persist (replaced / taken slots restart at the mean weight; re-centre on the prior) --
        w_new = w.copy()
        w_new[rep | taken] = 1.0 / n
        w_new /= w_new.sum()
        off = particles - prior
        off[:, 2] = wrap_angle(off[:, 2])
        off -= w_new @ off
        if self.level == 0 and self._contract_left > 0:
            off = self._contract(off, w_new, P3)
            self._contract_left -= 1
        self.offsets, self.w = off, w_new

        self._advance(frame_poor, frame_good, events)
        neff = float(1.0 / np.sum(w_new ** 2))
        return Evaluation(
            particles=particles, w=w_new, replaced=(rep | taken), promoted=promoted,
            fuse_refined=np.asarray(fr).reshape(-1, 3), fuse_particle=np.asarray(fp).reshape(-1, 3),
            fuse_w=np.asarray(fw, float), fuse_cov=np.asarray(fc).reshape(-1, 3, 3),
            frame_poor=frame_poor, frame_good=frame_good, quality=q_all, evidence_factor=f,
            level=self.level, mode=self.mode, neff=neff, events=events)

    # ---------------------------------------------------------- state machine
    def note_no_valid_hypothesis(self) -> list:
        """ICP produced nothing usable for a frame: that is an all-poor frame."""
        events: list = []
        self._advance(True, False, events)
        return events

    def _advance(self, frame_poor: bool, frame_good: bool, events: list) -> None:
        c = self.cfg
        if frame_poor:
            self.poor_streak += 1
            self.good_streak = 0
        elif frame_good:
            self.good_streak += 1
            self.poor_streak = 0
        else:
            self.poor_streak = 0
        why = []
        if self.poor_streak >= c.poor_frames_to_expand:
            why.append("poor_fit")
        if self.reject_streak >= c.reject_to_expand:
            why.append("rejected_corrections")
        if self.uncertainty_rising:
            why.append("uncertainty")
        if self._cooldown > 0:
            self._cooldown -= 1
        if why:
            self.good_streak = 0
            if self.level < c.max_level:
                if self._cooldown == 0:
                    self.level += 1
                    self._cooldown = c.escalation_cooldown
                    self._max_fail = 0
                    events.append(f"search expanded -> level {self.level} ({', '.join(why)})")
            else:
                self._max_fail += 1
                if self._max_fail >= c.reinit_frames:
                    self._reinit()
                    self._max_fail = 0
                    events.append("max level exhausted: wide re-seed around the ESEKF pose")
        else:
            self._max_fail = 0
            if self.level > 0 and self.good_streak >= c.exit_good_frames:
                self.level -= 1
                self.good_streak = 0
                events.append(f"recovery succeeded -> level {self.level}")
                if self.level == 0:
                    self._contract_left = c.contract_frames
                    self._tabu.clear()

    def _reinit(self) -> None:
        c = self.cfg
        self.w = np.full(self.n, 1.0 / self.n)
        sig = np.array([c.search_max_xy / 2, c.search_max_xy / 2, c.search_max_theta / 2])
        off = self.rng.normal(size=(self.n, 3)) * sig
        self.offsets = off - self.w @ off
        self._tabu.clear()
