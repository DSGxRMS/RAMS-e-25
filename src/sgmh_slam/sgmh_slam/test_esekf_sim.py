import math
import sys
import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from sgmh_slam.esekf_core import Esekf, EsekfConfig, NoisyOdometrySim, propagate_nominal, error_jacobians, wrap_angle
from sgmh_slam.scan_matching import gated_icp, fuse_hypotheses, LandmarkMap, transform, rot
from scipy.spatial import cKDTree


# ---------------------------------------------------------------- 1. Jacobians
def test_jacobians():
    rng = np.random.default_rng(0)
    x = np.array([3.0, -2.0, 0.7, 0.01, 0.02])
    dt, v, w = 0.02, 8.0, 0.4
    F, G = error_jacobians(x, dt, v, w)
    eps = 1e-6
    Fn = np.zeros((5, 5))
    base = propagate_nominal(x, dt, v, w)
    for k in range(5):
        xp = x.copy(); xp[k] += eps
        d = propagate_nominal(xp, dt, v, w) - base
        d[2] = wrap_angle(d[2])
        Fn[:, k] = d / eps
    # noise columns: n_v, n_w, n_lat, n_bw, n_s
    Gn = np.zeros((5, 5))
    for k, (dv, dw) in enumerate([(eps, 0), (0, eps)]):
        d = propagate_nominal(x, dt, v + dv, w + dw) - base
        d[2] = wrap_angle(d[2])
        Gn[:, k] = d / eps
    print("F max err", np.abs(F - Fn).max(), " G(v,w) max err", np.abs(G[:, :2] - Gn[:, :2]).max())
    assert np.abs(F - Fn).max() < 1e-5
    assert np.abs(G[:, :2] - Gn[:, :2]).max() < 1e-5


# ------------------------------------------------ 2. delayed update == in-line update
def test_replay_equivalence():
    cfg = EsekfConfig()
    rng = np.random.default_rng(1)
    dt = 0.01
    inputs = [(7.0 + 0.3 * rng.standard_normal(), 0.3 + 0.05 * rng.standard_normal()) for _ in range(100)]
    z = np.array([5.0, 0.2, 0.15]); R = np.diag([0.1 ** 2, 0.1 ** 2, 0.03 ** 2])
    t_meas = 0.4 + 0.004  # falls between nodes -> exercises the split

    # B: predict everything, then apply the update late
    fb = Esekf(cfg); fb.initialize(0.0, [0, 0, 0])
    for k, (v, w) in enumerate(inputs):
        fb.predict((k + 1) * dt, v, w)
    info = fb.update_pose(t_meas, z, R, gate=False)
    assert info["accepted"], info

    # A: oracle that handles the measurement on time (splits the interval itself)
    fa = Esekf(cfg); fa.initialize(0.0, [0, 0, 0])
    for k, (v, w) in enumerate(inputs):
        t1 = (k + 1) * dt
        if k * dt < t_meas < t1:
            fa.predict(t_meas, v, w)
            fa.update_pose(t_meas, z, R, gate=False)
        fa.predict(t1, v, w)
    dx = np.abs(fa.x - fb.x).max(); dP = np.abs(fa.P - fb.P).max()
    print("replay vs in-line: max |dx| =", dx, " max |dP| =", dP)
    assert dx < 1e-9 and dP < 1e-12


# ------------------------------------------------ 3. ICP unit check
def test_icp():
    rng = np.random.default_rng(2)
    landmarks = np.column_stack([np.repeat(np.arange(0, 60, 4.0), 2), np.tile([-2.0, 2.0], 15)])
    true_pose = np.array([20.3, 0.15, 0.04])
    obs = (landmarks - true_pose[:2]) @ rot(true_pose[2])        # world -> body
    obs = obs[(obs[:, 0] > 0.2) & (obs[:, 0] < 15)] + rng.normal(0, 0.03, (np.sum((obs[:, 0] > 0.2) & (obs[:, 0] < 15)), 2))
    init = true_pose + np.array([0.4, -0.3, 0.05])
    r = gated_icp(obs, landmarks, init, sigma=0.1)
    err = np.linalg.norm(r.pose[:2] - true_pose[:2])
    print(f"ICP: pos err {err:.3f} m  yaw err {abs(wrap_angle(r.pose[2]-true_pose[2])):.4f}  matches {r.matches}  rmse {r.rmse:.3f}")
    print("ICP cov diag (x,y,th):", np.diag(r.cov))
    assert err < 0.1 and r.ok


# ----------------------------------------------- 4. closed loop on a synthetic oval
def run_closed_loop(use_icp=True, outlier_every=0, seed=5, verbose=True, dbg=None, oracle_map=False, map_pose='z', odo=None, r_scale=2.0, max_range=15.0, confirm=2):
    rng = np.random.default_rng(seed)
    a, b = 40.0, 25.0
    T_total, dt_gt, speed = 75.0, 0.01, 8.0
    # arc-length parametrised oval
    th = np.linspace(0, 2 * np.pi, 4000)
    cx, cy = a * np.cos(th), b * np.sin(th)
    seg = np.hypot(np.diff(cx), np.diff(cy)); s = np.concatenate([[0], np.cumsum(seg)]); L = s[-1]
    def centre(sd):
        sd = sd % L
        return np.array([np.interp(sd, s, cx), np.interp(sd, s, cy)])
    def pose_at(t):
        sd = speed * t
        p, q = centre(sd), centre(sd + 0.5)
        return np.array([p[0], p[1], math.atan2(q[1] - p[1], q[0] - p[0])])
    # cones every ~3 m on both sides
    cones = []
    for sd in np.arange(0, L, 3.0):
        p, q = centre(sd), centre(sd + 0.3)
        tvec = (q - p) / np.linalg.norm(q - p); nvec = np.array([-tvec[1], tvec[0]])
        cones += [p + 1.7 * nvec, p - 1.7 * nvec]
    cones = np.array(cones)

    def observe(pose):
        loc = (cones - pose[:2]) @ rot(pose[2])
        m = (loc[:, 0] > 0.2) & (loc[:, 0] < 15) & (np.abs(loc[:, 1]) < 8)
        loc = loc[m]
        loc = loc[rng.random(len(loc)) > 0.1]                      # 10 % missed
        loc = loc + rng.normal(0, 0.05, loc.shape)
        if rng.random() < 0.3:                                      # a false positive
            loc = np.vstack([loc, [rng.uniform(3, 12), rng.uniform(-6, 6)]])
        return loc

    cfg = EsekfConfig()
    kf = Esekf(cfg)
    odo = odo or dict(sigma_v=0.05, sigma_omega=0.01, v_scale_error=0.02, gyro_bias=0.01, bias_walk=0.001)
    sim = NoisyOdometrySim(seed=seed, **odo)
    cmap = LandmarkMap(confirm_count=confirm)
    p0 = pose_at(0.0)
    if oracle_map:
        cmap.add(cones, 0, confirmed=True)
    kf.initialize(0.0, p0)
    dr = np.array([p0[0], p0[1], p0[2], 0, 0.0])

    slow_period, delay = 0.25, 0.15
    next_slow = 0.5
    pending = []                      # (arrival_time, t_k, z, R)
    frame = 0
    errs_kf, errs_dr = [], []
    prev = p0
    rejected = 0
    for k in range(1, int(T_total / dt_gt) + 1):
        t = k * dt_gt
        gt = pose_at(t)
        v_m, w_m = sim.measure(prev, gt, dt_gt)
        kf.predict(t, v_m, w_m)
        dr = propagate_nominal(dr, dt_gt, v_m, w_m)
        prev = gt

        # slow loop: capture scan now, result arrives `delay` later
        if use_icp and t >= next_slow:
            next_slow += slow_period
            frame += 1
            obs = observe(gt)                                       # body-frame cones at t
            obs = obs[obs[:, 0] < max_range]
            prior, P3 = kf.state_at(t)
            if cmap.size == 0:
                cmap.add(transform(obs, gt if map_pose == 'gt' else prior), frame, confirmed=True)
            else:
                ids, tgt = cmap.confirmed()
                tree = cKDTree(tgt)
                Lc = np.linalg.cholesky(1.5 * P3 + np.diag([0.1 ** 2, 0.1 ** 2, 0.02 ** 2]))
                seeds = [prior] + [prior + Lc @ rng.standard_normal(3) for _ in range(4)]
                res = [gated_icp(obs, tgt, sd, tree=tree, sigma=0.15, min_matches=4) for sd in seeds]
                good = [r for r in res if r.ok and r.fitness >= 0.3 and r.rmse < 0.5]
                if good:
                    wts = np.exp(-0.5 * (np.array([r.cost for r in good]) - min(r.cost for r in good)))
                    z, R, _ = fuse_hypotheses(np.array([r.pose for r in good]), wts, np.array([r.cov for r in good]))
                    R = r_scale * R + np.diag([0.05 ** 2, 0.05 ** 2, 0.01 ** 2])
                    if outlier_every and frame % outlier_every == 0:
                        z = z + np.array([3.0, -2.0, 0.3])          # injected gross error with a confident R
                    if dbg is not None:
                        dbg.append((t, np.linalg.norm(z[:2]-gt[:2]), np.linalg.norm(prior[:2]-gt[:2]), z[:2]-gt[:2], max(r.matches for r in good), len(good)))
                    pending.append((t + delay, t, z, R, obs, frame))
                    if not oracle_map and map_pose != 'post':
                        cmap.integrate(transform(obs, gt if map_pose == 'gt' else z), frame, vehicle_pose=(gt if map_pose == 'gt' else z))
                        cmap.prune(frame)
        while pending and pending[0][0] <= t:
            _, tk, z, R, obs_k, fr_k = pending.pop(0)
            info = kf.update_pose(tk, z, R)
            if not info["accepted"]:
                rejected += 1
            elif map_pose == 'post' and not oracle_map:
                cmap.integrate(transform(obs_k, info["pose_post"]), fr_k, vehicle_pose=info["pose_post"])
                cmap.prune(fr_k)

        if k % 10 == 0:
            errs_kf.append(np.linalg.norm(kf.x[:2] - gt[:2]))
            errs_dr.append(np.linalg.norm(dr[:2] - gt[:2]))
    errs_kf, errs_dr = np.array(errs_kf), np.array(errs_dr)
    if verbose:
        print(f"  ESEKF  pos err: mean {errs_kf.mean():.3f}  max {errs_kf.max():.3f}  final {errs_kf[-1]:.3f} m")
        print(f"  DR     pos err: mean {errs_dr.mean():.3f}  max {errs_dr.max():.3f}  final {errs_dr[-1]:.3f} m")
        print(f"  updates: {kf.stats}  gt-lap-count={speed*T_total/L:.1f} landmarks={cmap.size}/{len(cones)}")
        print(f"  estimated gyro bias {kf.x[3]:.4f} (true ~0.01), scale err {kf.x[4]:.4f} (true 0.02)")
    return errs_kf, errs_dr, kf


if __name__ == "__main__":
    test_jacobians()
    test_replay_equivalence()
    test_icp()
    print("closed loop, ESEKF predict only (no ICP corrections):")
    run_closed_loop(use_icp=False)
    print("closed loop, ESEKF + slow ICP corrections (delayed 0.15 s):")
    ek, dr, kf = run_closed_loop(use_icp=True)
    assert ek.max() < 0.5 and ek.mean() < dr.mean() * 0.2
    print("closed loop with a gross wrong measurement injected every 6th frame:")
    ek2, _, kf2 = run_closed_loop(use_icp=True, outlier_every=6)
    assert ek2.max() < 1.0
    print("ALL OK")
