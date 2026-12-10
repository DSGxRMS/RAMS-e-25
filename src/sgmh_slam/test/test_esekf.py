"""ESEKF maths: Jacobians against numerical differentiation, delayed update == in-line update (numpy only)."""
import numpy as np

from sgmh_slam.async_esekf import AsyncEsekf, Measurement
from sgmh_slam.esekf_core import Esekf, EsekfConfig, error_jacobians, propagate_nominal, wrap_angle


def test_jacobians_match_numerical():
    x = np.array([3.0, -2.0, 0.7, 0.01, 0.02])
    dt, v, w = 0.02, 8.0, 0.4
    F, G = error_jacobians(x, dt, v, w)
    eps = 1e-6
    base = propagate_nominal(x, dt, v, w)
    Fn = np.zeros((5, 5))
    for k in range(5):
        xp = x.copy(); xp[k] += eps
        d = propagate_nominal(xp, dt, v, w) - base
        d[2] = wrap_angle(d[2])
        Fn[:, k] = d / eps
    Gn = np.zeros((5, 2))
    for k, (dv, dw) in enumerate([(eps, 0.0), (0.0, eps)]):
        d = propagate_nominal(x, dt, v + dv, w + dw) - base
        d[2] = wrap_angle(d[2])
        Gn[:, k] = d / eps
    assert np.abs(F - Fn).max() < 1e-5
    assert np.abs(G[:, :2] - Gn).max() < 1e-5


def _inputs(n=100, seed=1):
    rng = np.random.default_rng(seed)
    return [(7.0 + 0.3 * rng.standard_normal(), 0.3 + 0.05 * rng.standard_normal()) for _ in range(n)]


def test_delayed_update_equals_inline():
    cfg, dt = EsekfConfig(), 0.01
    z, R = np.array([5.0, 0.2, 0.15]), np.diag([0.1 ** 2, 0.1 ** 2, 0.03 ** 2])
    t_meas = 0.404                                   # between nodes: exercises the split
    late = Esekf(cfg); late.initialize(0.0, [0, 0, 0])
    for k, (v, w) in enumerate(_inputs()):
        late.predict((k + 1) * dt, v, w)
    assert late.update_pose(t_meas, z, R, gate=False)["accepted"]
    inline = Esekf(cfg); inline.initialize(0.0, [0, 0, 0])
    for k, (v, w) in enumerate(_inputs()):
        t1 = (k + 1) * dt
        if k * dt < t_meas < t1:
            inline.predict(t_meas, v, w)
            inline.update_pose(t_meas, z, R, gate=False)
        inline.predict(t1, v, w)
    assert np.abs(inline.x - late.x).max() < 1e-9
    assert np.abs(inline.P - late.P).max() < 1e-12


def test_async_out_of_order_equals_in_order():
    """Two corrections applied in reverse arrival order give the same state as in time order."""
    cfg, dt = EsekfConfig(), 0.01
    meas = [(0.205, np.array([1.6, 0.25, 0.08])), (0.505, np.array([3.9, 0.7, 0.16]))]
    R = np.diag([0.2 ** 2, 0.2 ** 2, 0.05 ** 2])
    runs = []
    for order in (meas, meas[::-1]):
        f = AsyncEsekf(cfg); f.initialize(0.0, [0, 0, 0])
        for k, (v, w) in enumerate(_inputs(80)):
            f.predict((k + 1) * dt, v, w)
        for t, z in order:
            assert f.process(Measurement(t, z, R)).accepted
        runs.append(f.latest())
    assert np.abs(runs[0].x - runs[1].x).max() < 1e-9
    assert np.abs(runs[0].P - runs[1].P).max() < 1e-12
