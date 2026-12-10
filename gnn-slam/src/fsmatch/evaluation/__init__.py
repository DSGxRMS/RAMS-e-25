from fsmatch.evaluation.embedding_diagnostics import (
    between_scene_distances,
    effective_rank,
    noise_distances,
    pooling_group_contribution,
    within_scene_distances,
)
from fsmatch.evaluation.metrics import (
    bootstrap_ci,
    bootstrap_confidence_interval,
    mean_rank,
    oracle_gap,
    selected_translation_error,
    selected_yaw_error,
    spearman_per_scene,
    top_k_accuracy,
)
from fsmatch.evaluation.leakage_audit import (
    audit_meta_independence,
    audit_permutation_chance,
    audit_pose_error_import_paths,
    audit_position_label_uniformity,
    audit_split_overlap,
    run_leakage_audit,
    write_audit_report,
)
from fsmatch.evaluation.ablation_runner import run_ablations
from fsmatch.evaluation.latency import benchmark_latency
from fsmatch.evaluation.report import generate_report


__all__ = [
    "top_k_accuracy",
    "mean_rank",
    "spearman_per_scene",
    "selected_translation_error",
    "selected_yaw_error",
    "oracle_gap",
    "bootstrap_confidence_interval",
    "bootstrap_ci",
    "within_scene_distances",
    "between_scene_distances",
    "noise_distances",
    "effective_rank",
    "pooling_group_contribution",
    "audit_meta_independence",
    "audit_permutation_chance",
    "audit_position_label_uniformity",
    "audit_split_overlap",
    "audit_pose_error_import_paths",
    "write_audit_report",
    "run_leakage_audit",
    "benchmark_latency",
    "run_ablations",
    "generate_report",
]