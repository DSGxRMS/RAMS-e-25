"""Constellation graph encoder for reference and candidate graphs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

try:
    import torch
    from torch import Tensor, nn
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    nn = None  # type: ignore[assignment]

from fsmatch.config import Config, ModelConfig
from fsmatch.models.layers import EdgeGINELayer
from fsmatch.models.pooling import FlatMeanMaxPool, HierarchicalPool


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


class ConstellationEncoder:
    """Fallback encoder requiring PyTorch."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise ImportError("PyTorch is required for ConstellationEncoder")


if torch is not None and nn is not None:

    class ConstellationEncoder(nn.Module):
        """L-layer GINE encoder with hierarchical readout and projection head."""

        def __init__(
            self,
            cfg: Any = None,
            *,
            node_channels: int | None = None,
            edge_channels: int | None = None,
        ) -> None:
            super().__init__()
            if isinstance(cfg, Config):
                model_cfg = cfg.model
            elif isinstance(cfg, ModelConfig):
                model_cfg = cfg
            else:
                model_cfg = cfg

            hidden_dim = int(_cfg_value(model_cfg, "hidden_dim", 128))
            embedding_dim = int(_cfg_value(model_cfg, "embedding_dim", 128))
            num_layers = int(_cfg_value(model_cfg, "num_layers", 4))
            dropout = float(_cfg_value(model_cfg, "dropout", 0.1))
            disable_edge_attrs = bool(
                _cfg_value(model_cfg, "disable_edge_attrs", False)
            )
            disable_path_attrs = bool(
                _cfg_value(model_cfg, "disable_path_attrs", False)
            )

            node_width = int(
                node_channels
                if node_channels is not None
                else _cfg_value(model_cfg, "node_channels", 20)
            )
            edge_width = int(
                edge_channels
                if edge_channels is not None
                else _cfg_value(model_cfg, "edge_channels", 10)
            )
            if disable_edge_attrs:
                edge_width = 1

            if hidden_dim < 1 or embedding_dim < 1 or num_layers < 1:
                raise ValueError("hidden_dim, embedding_dim, and num_layers must be positive")
            if node_width < 1 or edge_width < 1:
                raise ValueError("node_channels and edge_channels must be positive")
            if dropout < 0 or dropout > 1:
                raise ValueError("dropout must be between 0 and 1")

            self.hidden_dim = hidden_dim
            self.embedding_dim = embedding_dim
            self.num_layers = num_layers
            self.node_channels = node_width
            self.edge_channels = edge_width
            self.disable_edge_attrs = disable_edge_attrs
            self.disable_path_attrs = disable_path_attrs

            self.node_input = nn.Sequential(
                nn.Linear(node_width, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
            )
            self.edge_input = nn.Sequential(
                nn.Linear(edge_width, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
            )

            cone_mode = str(_cfg_value(model_cfg, "cone_pool", "attention"))
            aux_mode = str(_cfg_value(model_cfg, "aux_pool", "mean_max"))
            aux_weight = float(_cfg_value(model_cfg, "aux_weight", 1.0))
            use_density_weights = bool(
                _cfg_value(model_cfg, "density_weighted_aux", False)
            )
            pool_variant = str(_cfg_value(model_cfg, "pool", "hierarchical")).lower()
            disable_edge_attrs = bool(
                _cfg_value(model_cfg, "disable_edge_attrs", False)
            )
            disable_path_attrs = bool(
                _cfg_value(model_cfg, "disable_path_attrs", False)
            )
            if cone_mode not in {"attention", "sorted_range", "sorted"}:
                cone_mode = "attention"
            if aux_mode not in {"mean", "max", "mean_max"}:
                aux_mode = "mean_max"

            self.layers = nn.ModuleList([
                EdgeGINELayer(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    edge_channels=hidden_dim,
                    hidden_channels=hidden_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ])
            if pool_variant in {"flat", "flat_mean_max"}:
                self.pool = FlatMeanMaxPool(
                    in_channels=hidden_dim,
                    out_channels=embedding_dim,
                    projection=True,
                )
            else:
                self.pool = HierarchicalPool(
                    in_channels=hidden_dim,
                    out_channels=embedding_dim,
                    cone_mode=cone_mode,
                    aux_mode=aux_mode,
                    aux_weight=aux_weight,
                    use_density_weights=use_density_weights,
                    dropout=dropout,
                )
            self.projection = nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim),
                nn.ReLU(),
                nn.LayerNorm(embedding_dim),
            )

        def _get(
            self,
            graph: Any,
            name: str,
            default: Any = None,
        ) -> Any:
            if isinstance(graph, Mapping):
                return graph.get(name, default)
            return getattr(graph, name, default)

        def forward(
            self,
            graph: Any,
        ) -> Tensor:
            node_features = self._get(graph, "x")
            if node_features is None:
                node_features = self._get(graph, "node_features")
            edge_features = self._get(graph, "edge_attr")
            if edge_features is None:
                edge_features = self._get(graph, "edge_features")
            edge_index = self._get(graph, "edge_index")

            if node_features is None:
                raise ValueError("graph must contain node features")
            node_features = torch.as_tensor(
                node_features,
                dtype=torch.float32,
                device=next(self.parameters()).device,
            )
            if node_features.ndim != 2:
                raise ValueError("node features must have shape (num_nodes, node_channels)")
            if node_features.shape[1] != self.node_channels:
                raise ValueError(
                    f"node feature width must be {self.node_channels}, "
                    f"got {node_features.shape[1]}"
                )

            if edge_index is None:
                edge_index = torch.empty(
                    (2, 0),
                    dtype=torch.long,
                    device=node_features.device,
                )
            else:
                edge_index = torch.as_tensor(
                    edge_index,
                    dtype=torch.long,
                    device=node_features.device,
                )
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise ValueError("edge_index must have shape (2, num_edges)")

            if edge_features is None:
                edge_features = torch.empty(
                    (edge_index.shape[1], self.edge_channels),
                    dtype=node_features.dtype,
                    device=node_features.device,
                )
            else:
                edge_features = torch.as_tensor(
                    edge_features,
                    dtype=torch.float32,
                    device=node_features.device,
                )
                if self.disable_edge_attrs:
                    edge_features = torch.zeros(
                        (edge_index.shape[1], 1),
                        dtype=node_features.dtype,
                        device=node_features.device,
                    )
                if edge_features.ndim != 2:
                    raise ValueError("edge features must have shape (num_edges, edge_channels)")
                if edge_features.shape[1] != self.edge_channels:
                    raise ValueError(
                        f"edge feature width must be {self.edge_channels}, "
                        f"got {edge_features.shape[1]}"
                    )

            if len(edge_features) != edge_index.shape[1]:
                raise ValueError("edge_index and edge features must have matching edge counts")

            batch = self._get(graph, "batch")
            if batch is None:
                batch = torch.zeros(
                    len(node_features),
                    dtype=torch.long,
                    device=node_features.device,
                )
            else:
                batch = torch.as_tensor(
                    batch,
                    dtype=torch.long,
                    device=node_features.device,
                )

            kind = self._get(graph, "kind")
            cone_type = self._get(graph, "cone_type")
            position = self._get(graph, "pos")
            if position is None:
                position = self._get(graph, "positions")
            if position is not None:
                position = torch.as_tensor(
                    position,
                    dtype=torch.float32,
                    device=node_features.device,
                )

            if kind is None:
                kind = torch.zeros(
                    len(node_features),
                    dtype=torch.long,
                    device=node_features.device,
                )
                if position is not None and len(position):
                    origin = (position - position.mean(dim=0)).abs().amax(dim=1)
                    cone_mask = origin > 1e-8
                    kind[cone_mask] = 1
            else:
                kind = torch.as_tensor(
                    kind,
                    dtype=torch.long,
                    device=node_features.device,
                )

            if cone_type is None:
                cone_type = torch.full(
                    (len(node_features),),
                    -1,
                    dtype=torch.long,
                    device=node_features.device,
                )
            else:
                cone_type = torch.as_tensor(
                    cone_type,
                    dtype=torch.long,
                    device=node_features.device,
                )

            node_embedding = self.node_input(node_features)
            edge_embedding = self.edge_input(edge_features)
            primary_edge_ids = self._get(graph, "primary_edge_ids")
            if primary_edge_ids is None:
                primary_edge_ids = self._get(graph, "primary_edge_attributes")
            if self.disable_path_attrs:
                primary_edge_ids = None

            edge_type = self._get(graph, "edge_type")
            if edge_type is not None:
                edge_type = torch.as_tensor(edge_type, device=node_features.device)

            density = self._get(graph, "density")
            if density is None:
                density = self._get(graph, "aux_density")
            if density is not None:
                density = torch.as_tensor(
                    density,
                    dtype=torch.float32,
                    device=node_features.device,
                )

            for layer in self.layers:
                node_embedding = layer(
                    node_embedding,
                    edge_index,
                    edge_embedding,
                )

            if isinstance(self.pool, FlatMeanMaxPool):
                pooled = self.pool(node_embedding, batch=batch)
            else:
                pooled = self.pool(
                    node_embedding,
                    batch=batch,
                    kind=kind,
                    cone_type=cone_type,
                    position=position,
                    density=density,
                    edge_embedding=edge_embedding,
                    edge_index=edge_index,
                    primary_edge_ids=primary_edge_ids,
                    edge_attr=edge_features,
                    edge_type=edge_type,
                )
            projected = self.projection(pooled)
            return torch.nn.functional.normalize(projected, p=2, dim=-1)

        @property
        def contribution_norms(self) -> dict[str, Any]:
            return self.pool.contribution_norms

        @property
        def contribution_ratios(self) -> dict[str, Any]:
            return self.pool.contribution_ratios()


__all__ = ["ConstellationEncoder"]