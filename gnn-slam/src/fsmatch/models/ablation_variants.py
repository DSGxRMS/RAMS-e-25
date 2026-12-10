"""Factories for named model and pooling ablations."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from fsmatch.config import Config, ModelConfig
from fsmatch.models.encoder import ConstellationEncoder
from fsmatch.models.siamese import SiameseRanker


VARIANT_NAMES = (
    "b1_colour_icp",
    "b2_feature_stats",
    "m3_cone_only",
    "m4_cone_vehicle",
    "m5_full_shared",
    "m6_full_enriched",
    "a_indep_sampling",
    "a_no_aux",
    "a_no_edge_enrich",
    "a_no_path_enrich",
    "a_no_rank_loss",
    "a_no_noise_loss",
    "a_flat_pool",
    "cone_only",
    "cone_vehicle",
    "full",
    "full_no_edge_attrs",
    "full_no_path_attrs",
    "flat_pool",
)


def _cfg_value(cfg: Any, name: str, default: Any) -> Any:
    if isinstance(cfg, Mapping):
        model = cfg.get("model", cfg)
        if isinstance(model, Mapping) and name in model:
            return model[name]
        if name in cfg:
            return cfg[name]
        return default
    value = getattr(cfg, name, None)
    if value is None:
        model = getattr(cfg, "model", None)
        value = getattr(model, name, None) if model is not None else None
    return default if value is None else value


def _copy_model_config(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, Config):
        source = cfg.model
    elif isinstance(cfg, ModelConfig):
        source = cfg
    elif isinstance(cfg, Mapping):
        source = cfg.get("model", cfg)
    else:
        source = cfg

    if isinstance(source, Mapping):
        return deepcopy(dict(source))
    if source is None:
        return {}
    try:
        from dataclasses import asdict

        if hasattr(source, "__dataclass_fields__"):
            return asdict(source)
    except (ImportError, TypeError):
        pass
    names = (
        "name",
        "hidden_dim",
        "embedding_dim",
        "num_layers",
        "dropout",
        "node_channels",
        "edge_channels",
        "cone_pool",
        "aux_pool",
        "aux_weight",
        "density_weighted_aux",
        "similarity",
        "score_head",
    )
    return {
        name: getattr(source, name)
        for name in names
        if hasattr(source, name)
    }


def resolve_variant(cfg: Any) -> str:
    """Resolve one variant name from config flags without ambiguous aliases."""

    variant = str(
        _cfg_value(cfg, "variant", _cfg_value(cfg, "name", "full"))
    ).lower()
    variants = {
        "cone-only": "cone_only",
        "cone_+_vehicle": "cone_vehicle",
        "cone_plus_vehicle": "cone_vehicle",
        "cone_vehicle": "cone_vehicle",
        "full": "full",
        "full_no_edges": "full_no_edge_attrs",
        "full-no-edge-attrs": "full_no_edge_attrs",
        "no_edge_attrs": "full_no_edge_attrs",
        "full_no_paths": "full_no_path_attrs",
        "full-no-path-attrs": "full_no_path_attrs",
        "no_path_attrs": "full_no_path_attrs",
        "flat": "flat_pool",
        "flat_pool": "flat_pool",
        "flat_mean_max": "flat_pool",
    }
    variant = variants.get(variant, variant)
    if variant not in VARIANT_NAMES:
        raise ValueError(
            f"unknown model variant {variant!r}; "
            f"expected one of {', '.join(VARIANT_NAMES)}"
        )
    return variant


def build_model(cfg: Any = None) -> Any:
    """Build a Siamese ranker configured for one representation ablation."""

    model_cfg = _copy_model_config(cfg)
    variant = resolve_variant(cfg)

    hidden_dim = int(model_cfg.get("hidden_dim", 128))
    embedding_dim = int(model_cfg.get("embedding_dim", 128))
    num_layers = int(model_cfg.get("num_layers", 4))
    dropout = float(model_cfg.get("dropout", 0.1))
    node_channels = int(model_cfg.get("node_channels", 20))
    edge_channels = int(model_cfg.get("edge_channels", 10))

    normalized_cfg = dict(model_cfg)
    normalized_cfg.update({
        "hidden_dim": hidden_dim,
        "embedding_dim": embedding_dim,
        "num_layers": num_layers,
        "dropout": dropout,
    })

    if variant in {"cone_only", "m3_cone_only", "b1_colour_icp", "b2_feature_stats"}:
        normalized_cfg.update({
            "cone_pool": "attention",
            "aux_pool": "mean",
            "aux_weight": 0.0,
        })
    elif variant in {"cone_vehicle", "m4_cone_vehicle"}:
        normalized_cfg.update({
            "cone_pool": "attention",
            "aux_pool": "mean",
            "aux_weight": 0.0,
        })
    elif variant in {"flat_pool", "a_flat_pool"}:
        normalized_cfg["pool"] = "flat_mean_max"
        normalized_cfg["cone_pool"] = "attention"
        normalized_cfg["aux_pool"] = "mean"
        normalized_cfg["aux_weight"] = 1.0
    elif variant in {"full_no_edge_attrs", "a_no_edge_enrich"}:
        normalized_cfg["edge_channels"] = 1
        normalized_cfg["disable_edge_attrs"] = True
    elif variant in {"full_no_path_attrs", "a_no_path_enrich"}:
        normalized_cfg["disable_path_attrs"] = True
    elif variant == "a_no_aux":
        normalized_cfg["aux_weight"] = 0.0
        normalized_cfg["aux_pool"] = "mean"

    encoder = ConstellationEncoder(
        normalized_cfg,
        node_channels=node_channels,
        edge_channels=edge_channels,
    )

    score_head = None
    similarity = str(model_cfg.get("similarity", "cosine")).lower()
    if isinstance(model_cfg.get("score_head"), Mapping):
        score_head_cfg = model_cfg["score_head"]
        score_head = bool(
            score_head_cfg.get("enabled", score_head_cfg.get("use_mlp", False))
        )
        if score_head:
            similarity = "mlp"
    elif bool(model_cfg.get("score_head", False)):
        similarity = "mlp"

    ranker = SiameseRanker(
        encoder=encoder,
        score_head=None,
        num_hypotheses=int(model_cfg.get("num_hypotheses", 5)),
        embedding_dim=embedding_dim,
        mlp_hidden_dim=(
            int(model_cfg.get("mlp_hidden_dim"))
            if model_cfg.get("mlp_hidden_dim") is not None
            else None
        ),
        dropout=dropout,
        similarity=similarity,
    )

    ranker.variant = variant
    ranker.variant_config = normalized_cfg
    return ranker


build_variant = build_model


__all__ = [
    "VARIANT_NAMES",
    "resolve_variant",
    "build_model",
    "build_variant",
]