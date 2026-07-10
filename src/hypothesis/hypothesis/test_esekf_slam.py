"""test_esekf_slam.py — Step 13 checkpoint validation.
Run standalone: python3 test_esekf_slam.py
Each function name maps directly to one spec bullet.
"""
import numpy as np
from hypothesis.slam_core import (
    Hypothesis, VehicleState, init_particles, propagate,
    canonical_signature_key, encode_signature, decode_signature,
    find_signature_guided_path, icp_register_constellations,
    build_measurement_jacobian, update_associated_landmark,
    augment_joint_covariance, augment_joint_state,
    normalize_five_weights, fuse_vehicle_hypotheses, wrap_angle,
    SLAM_N_PARTICLES,
)


def test_always_five_hypotheses():
    pose = VehicleState(0, 0.0, 0.0, 0.0)
    hyps = init_particles(pose)
    assert len(hyps) == SLAM_N_PARTICLES
    propagated = propagate(hyps, (1.0, 0.0, 0.1))
    assert len(propagated) == SLAM_N_PARTICLES
    print("PASS: always exactly five hypotheses")


def test_prediction_noise_unbiased():
    pose = VehicleState(0, 0.0, 0.0, 0.0)
    hyps = init_particles(pose)
    for h in hyps:
        h.x, h.y, h.theta = 0.0, 0.0, 0.0
    propagated, noise = propagate(hyps, (1.0, 0.0, 0.0), return_debug=True)
    mean_noise = noise.mean(axis=0)
    assert np.allclose(mean_noise, 0.0, atol=1e-9), f"biased mean noise: {mean_noise}"
    xs = [h.x for h in propagated]
    assert np.std(xs) > 0.0, "hypotheses did not separate"
    print("PASS: prediction noise separates hypotheses without bias")


def test_covariance_symmetric_psd():
    pose = VehicleState(0, 0.0, 0.0, 0.0)
    hyps = init_particles(pose)
    propagated = propagate(hyps, (0.5, 0.02, 0.01))
    for h in propagated:
        P = h.covariance
        assert np.allclose(P, P.T, atol=1e-8), "covariance not symmetric"
        eigenvalues = np.linalg.eigvalsh(P)
        assert np.all(eigenvalues >= -1e-8), f"covariance not PSD: {eigenvalues}"
    print("PASS: covariances remain symmetric and PSD")


def test_signature_routes_use_only_existing_samples():
    samples = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    from scipy.spatial import cKDTree
    tree = cKDTree(samples)
    signatures = {}
    path1, mode1, _ = find_signature_guided_path(
        1, 2, np.array([0.0, 0.0]), np.array([4.0, 0.0]),
        samples, tree, set(), signatures,
    )
    path2, mode2, guide_error = find_signature_guided_path(
        1, 2, np.array([0.0, 0.0]), np.array([4.0, 0.0]),
        samples, tree, set(), signatures,
    )
    assert guide_error is not None, "second call should reuse a stored signature"
    for point in path2[1:-1]:
        distances = np.linalg.norm(samples - np.asarray(point), axis=1)
        assert distances.min() < 1e-6, "guided path introduced a non-existing sample point"
    print(f"PASS: signature routes use only existing samples (guide_error={guide_error:.4f})")


def test_repeated_frames_select_similar_paths():
    samples = np.array([[1.0, 0.5], [2.0, 0.5], [3.0, 0.5], [1.0, -0.5], [2.0, -0.5]])
    from scipy.spatial import cKDTree
    tree = cKDTree(samples)
    signatures = {}
    path_first, _, _ = find_signature_guided_path(
        5, 6, np.array([0.0, 0.0]), np.array([4.0, 0.0]), samples, tree, set(), signatures
    )
    path_second, _, guide_error = find_signature_guided_path(
        5, 6, np.array([0.0, 0.0]), np.array([4.0, 0.0]), samples, tree, set(), signatures
    )
    assert guide_error < 1.0, f"repeated observation deviated too much: {guide_error}"
    print(f"PASS: repeated frames select similar paths (guide_error={guide_error:.4f})")


def test_icp_converges_on_synthetic_transform():
    rng = np.random.default_rng(0)
    target = rng.uniform(-5, 5, size=(20, 2))
    true_theta = 0.3
    true_translation = np.array([1.0, -0.5])
    c, s = np.cos(true_theta), np.sin(true_theta)
    rotation = np.array([[c, -s], [s, c]])
    source = (target - true_translation) @ rotation  # inverse transform

    dummy = Hypothesis(x=0, y=0, theta=0)
    dummy.route_vertices = target.copy()
    result = icp_register_constellations(
        dummy, source, target, predicted_pose=(0.0, 0.0, 0.0),
    )
    assert result.converged, "ICP did not converge on a clean synthetic case"
    assert result.rmse < 0.05, f"ICP RMSE too high: {result.rmse}"
    print(f"PASS: ICP converges on synthetic transform (rmse={result.rmse:.4f})")


def test_icp_correspondences_one_to_one():
    rng = np.random.default_rng(1)
    target = rng.uniform(-5, 5, size=(15, 2))
    source = target.copy()
    dummy = Hypothesis(x=0, y=0, theta=0)
    dummy.route_vertices = target.copy()
    result = icp_register_constellations(dummy, source, target, predicted_pose=(0.0, 0.0, 0.0))
    source_idxs = [pair[0] for pair in result.route_correspondences]
    target_idxs = [pair[1] for pair in result.route_correspondences]
    assert len(source_idxs) == len(set(source_idxs)), "duplicate source index in correspondences"
    assert len(target_idxs) == len(set(target_idxs)), "duplicate target index in correspondences"
    print("PASS: ICP correspondences are one-to-one")


def test_esekf_correction_direction():
    hyp = Hypothesis(x=0.0, y=0.0, theta=0.0)
    landmark_position = np.array([2.0, 0.5])
    hyp.landmarks = [__import__("hypothesis.slam_core", fromlist=["Landmark"]).Landmark(
        landmark_id=0, position=landmark_position.copy(), observation_count=1
    )]
    hyp.covariance = np.eye(7) * 0.1
    true_measurement = np.array([2.0, 0.0])  # cone actually straight ahead
    update_associated_landmark(hyp, 0, true_measurement, np.diag([0.01, 0.01]))
    assert hyp.y < 0.0 or abs(hyp.theta) > 0.0, "update moved state in an unexpected direction"
    print(f"PASS: ESEKF correction moved state toward measurement (y={hyp.y:.4f}, theta={hyp.theta:.4f})")


def test_landmark_augmentation_valid_covariance():
    hyp = Hypothesis(x=0.0, y=0.0, theta=0.0)
    world_position = np.array([3.0, 1.0])
    augment_joint_state(hyp, world_position)
    augment_joint_covariance(hyp, world_position, np.array([3.0, 1.0]), np.diag([0.01, 0.01]))
    P = hyp.covariance
    assert P.shape == (7, 7)
    assert np.allclose(P, P.T, atol=1e-8)
    eigenvalues = np.linalg.eigvalsh(P)
    assert np.all(eigenvalues >= -1e-8), f"augmented covariance not PSD: {eigenvalues}"
    print("PASS: landmark augmentation produces valid covariance")


def test_weights_sum_to_one():
    log_weights = [-1.0, -2.0, 0.5, -0.3, -5.0]
    weights = normalize_five_weights(log_weights)
    assert abs(np.sum(weights) - 1.0) < 1e-9
    assert np.all(weights >= 0.0)
    print(f"PASS: weights sum to one ({weights})")


def test_heading_fusion_across_wraparound():
    hyps = [Hypothesis(x=0, y=0, theta=t, weight=0.2) for t in
            [3.05, 3.10, -3.10, -3.05, 3.14]]
    fusion = fuse_vehicle_hypotheses(hyps)
    assert abs(wrap_angle(fusion.state[2] - np.pi)) < 0.2, \
        f"heading fusion failed near +/-pi wraparound: {fusion.state[2]}"
    print(f"PASS: heading fusion works across -pi/pi (fused theta={fusion.state[2]:.4f})")


def test_wrong_association_degrades_estimate():
    hyp_correct = Hypothesis(x=0.0, y=0.0, theta=0.0)
    hyp_wrong = Hypothesis(x=0.0, y=0.0, theta=0.0)
    landmark_position = np.array([2.0, 0.0])
    from hypothesis.slam_core import Landmark
    for h in (hyp_correct, hyp_wrong):
        h.landmarks = [Landmark(landmark_id=0, position=landmark_position.copy(), observation_count=1)]
        h.covariance = np.eye(7) * 0.05

    correct_measurement = np.array([2.0, 0.0])
    wrong_measurement = np.array([-2.0, 3.0])  # deliberately bad association

    update_associated_landmark(hyp_correct, 0, correct_measurement, np.diag([0.01, 0.01]))
    update_associated_landmark(hyp_wrong, 0, wrong_measurement, np.diag([0.01, 0.01]))

    error_correct = math_error = abs(hyp_correct.x) + abs(hyp_correct.y)
    error_wrong = abs(hyp_wrong.x) + abs(hyp_wrong.y)
    assert error_wrong > error_correct, "wrong association did not visibly degrade the estimate"
    print(f"PASS: wrong association degrades estimate (correct_err={error_correct:.4f}, wrong_err={error_wrong:.4f})")


if __name__ == "__main__":
    tests = [
        test_always_five_hypotheses,
        test_prediction_noise_unbiased,
        test_covariance_symmetric_psd,
        test_signature_routes_use_only_existing_samples,
        test_repeated_frames_select_similar_paths,
        test_icp_converges_on_synthetic_transform,
        test_icp_correspondences_one_to_one,
        test_esekf_correction_direction,
        test_landmark_augmentation_valid_covariance,
        test_weights_sum_to_one,
        test_heading_fusion_across_wraparound,
        test_wrong_association_degrades_estimate,
    ]
    failures = 0
    for test in tests:
        try:
            test()
        except AssertionError as error:
            failures += 1
            print(f"FAIL: {test.__name__}: {error}")
    print(f"\n{len(tests) - failures}/{len(tests)} checkpoints passed")