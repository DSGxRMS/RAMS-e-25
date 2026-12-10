"""LandmarkMap life-cycle tests (numpy only, no ROS)."""
import numpy as np
import pytest

from sgmh_slam.mapping import LandmarkMap


def _straight_cones():
    return np.array([[x, s * 2.0] for x in np.arange(2.0, 30.0, 4.0) for s in (-1, 1)])


def test_integrate_requires_viewpoint():
    m = LandmarkMap()
    m.integrate(_straight_cones(), 0, vehicle_pose=np.zeros(3))
    with pytest.raises(ValueError):
        m.integrate(_straight_cones(), 1)          # silently disabling confirmation is no longer possible


def test_tentative_confirmed_only_from_independent_viewpoint():
    m = LandmarkMap(confirm_count=2, min_baseline=0.75)
    cones = _straight_cones()
    m.integrate(cones, 0, vehicle_pose=np.array([0.0, 0.0, 0.0]))
    assert len(m.confirmed()[1]) == 0
    m.integrate(cones, 1, vehicle_pose=np.array([0.3, 0.0, 0.0]))   # 0.3 m: not independent
    assert len(m.confirmed()[1]) == 0
    m.integrate(cones, 2, vehicle_pose=np.array([1.5, 0.0, 0.0]))   # 1.5 m: independent
    assert len(m.confirmed()[1]) == len(cones)


def test_prior_only_frames_never_confirm_or_move():
    m = LandmarkMap(confirm_count=2, min_baseline=0.75)
    cones = _straight_cones()
    m.integrate(cones, 0, vehicle_pose=np.zeros(3))
    before = m.pos.copy()
    shifted = cones + np.array([0.2, 0.0])
    m.integrate(shifted, 1, vehicle_pose=np.array([5.0, 0.0, 0.0]), update_existing=False, confirm=False)
    assert len(m.confirmed()[1]) == 0              # far viewpoint, but confirm=False
    np.testing.assert_allclose(m.pos[: len(cones)], before)
    m.integrate(np.array([[100.0, 0.0]]), 2, vehicle_pose=np.zeros(3), update_existing=False, confirm=False)
    assert m.size == len(cones) + 1                # new evidence still enters as tentative
    assert m.count[-1] == 1


def test_slow_approach_still_confirms():
    """0.3 m between frames (3 m/s at 10 Hz): the baseline must accumulate from the last COUNTED view."""
    m = LandmarkMap(confirm_count=2, min_baseline=0.75)
    cones = _straight_cones()
    for k in range(6):
        m.integrate(cones, k, vehicle_pose=np.array([0.3 * k, 0.0, 0.0]))
    assert len(m.confirmed()[1]) == len(cones)
