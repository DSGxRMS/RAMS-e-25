"""Graph pooling and readout layers for constellation embeddings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

try:
    import torch
    from torch import Tensor, nn
except (ImportError, OSError, RuntimeError, SyntaxError):
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    nn = None  # type: ignore[assignment]

try:
    if torch is not None:
        from torch_geometric.utils import softmax
    else:
        softmax = None
except (ImportError, OSError, RuntimeError, SyntaxError):
    softmax = None


class FlatMeanMaxPool:
    """Fallback pool implementation; requires PyTorch."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise ImportError("PyTorch is required for FlatMeanMaxPool")


class HierarchicalPool:
    """Fallback hierarchical pool implementation; requires PyTorch."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise ImportError("PyTorch is required for HierarchicalPool")


if torch is not None and nn is not None:

    class FlatMeanMaxPool(nn.Module):
        """Pool all node embeddings with concatenated mean and max readouts."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int | None = None,
            *,
            projection: bool = True,
        ) -> None:
            super().__init__()
            if in_channels < 1:
                raise ValueError("in_channels must be positive")
            self.in_channels = int(in_channels)
            self.projection = bool(projection)
            projected = out_channels or (2 * in_channels)
            if projected < 1:
                raise ValueError("out_channels must be positive")
            self.project = (
                nn.Linear(2 * in_channels, projected)
                if projection
                else nn.Identity()
            )
            self.out_channels = (
                projected if projection else 2 * in_channels
            )
            self.contribution_norms_: dict[str, Tensor] | None = None

        def forward(
            self,
            node_embedding: Tensor,
            batch: Tensor | None = None,
        ) -> Tensor:
            if node_embedding.ndim != 2:
                raise ValueError("node_embedding must have shape (num_nodes, channels)")
            if batch is None:
                batch = node_embedding.new_zeros(
                    len(node_embedding),
                    dtype=torch.long,
                )
            if len(batch) != len(node_embedding):
                raise ValueError("batch must contain one id per node")

            batch_size = int(batch.max().item()) + 1 if len(batch) else 1
            mean_chunks = []
            max_chunks = []
            norms = []
            for batch_id in range(batch_size):
                selected = node_embedding[batch == batch_id]
                if len(selected):
                    mean = selected.mean(dim=0)
                    maximum = selected.max(dim=0).values
                else:
                    mean = node_embedding.new_zeros(node_embedding.shape[1])
                    maximum = mean
                mean_chunks.append(mean)
                max_chunks.append(maximum)
                norms.append(float(torch.linalg.vector_norm(mean).item()))

            mean_readout = torch.stack(mean_chunks)
            max_readout = torch.stack(max_chunks)
            concatenated = torch.cat((mean_readout, max_readout), dim=-1)
            self.contribution_norms_ = {
                "flat_mean": mean_readout.detach(),
                "flat_max": max_readout.detach(),
            }
            return self.project(concatenated)

        @property
        def contribution_norms(self) -> dict[str, Tensor]:
            if self.contribution_norms_ is None:
                return {}
            return {
                name: torch.linalg.vector_norm(value, dim=-1)
                for name, value in self.contribution_norms_.items()
            }


    class HierarchicalPool(nn.Module):
        """Separate vehicle, cone, AUX, and primary-path readouts."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            *,
            cone_mode: str = "attention",
            aux_mode: str = "mean_max",
            aux_weight: float = 1.0,
            use_density_weights: bool = False,
            projection_hidden: int | None = None,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if in_channels < 1 or out_channels < 1:
                raise ValueError("channel counts must be positive")
            if cone_mode not in {"attention", "sorted_range", "sorted"}:
                raise ValueError("cone_mode must be attention or sorted_range")
            if aux_mode not in {"mean", "max", "mean_max"}:
                raise ValueError("aux_mode must be mean, max, or mean_max")
            if aux_weight < 0:
                raise ValueError("aux_weight must be non-negative")
            if dropout < 0 or dropout > 1:
                raise ValueError("dropout must be between 0 and 1")

            self.in_channels = int(in_channels)
            self.out_channels = int(out_channels)
            self.cone_mode = cone_mode
            self.aux_mode = aux_mode
            self.aux_weight = float(aux_weight)
            self.use_density_weights = bool(use_density_weights)

            if cone_mode == "attention":
                self.cone_attention = nn.Sequential(
                    nn.Linear(in_channels, in_channels),
                    nn.Tanh(),
                    nn.Linear(in_channels, 1, bias=False),
                )
            else:
                self.cone_attention = None

            aux_width = in_channels if aux_mode == "max" or aux_mode == "mean" else 2 * in_channels
            cone_width = in_channels
            path_width = in_channels
            combined_width = (
                in_channels
                + cone_width
                + aux_width
                + path_width
            )
            hidden = projection_hidden or out_channels
            self.project = nn.Sequential(
                nn.Linear(combined_width, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, out_channels),
            )
            self.contribution_norms_: dict[str, Tensor] | None = None

        @staticmethod
        def _select_batch_mask(
            batch: Tensor,
            batch_size: int,
            batch_id: int,
        ) -> Tensor:
            if batch is None:
                return batch.new_ones(batch_size, dtype=torch.bool)
            return batch == batch_id

        def _mean_max(
            self,
            embeddings: Tensor,
            weights: Tensor | None = None,
        ) -> Tensor:
            if len(embeddings) == 0:
                return embeddings.new_zeros(self.in_channels)
            if weights is None:
                mean = embeddings.mean(dim=0)
            else:
                weights = torch.as_tensor(weights, dtype=embeddings.dtype, device=embeddings.device)
                weights = weights.reshape(-1)
                if len(weights) != len(embeddings):
                    raise ValueError("density weights must match embeddings")
                weight_sum = weights.sum()
                if weight_sum <= 0:
                    mean = embeddings.mean(dim=0)
                else:
                    mean = (embeddings * weights[:, None]).sum(dim=0) / weight_sum
            return mean

        def _aux_readout(
            self,
            embeddings: Tensor,
            weights: Tensor | None = None,
        ) -> Tensor:
            if len(embeddings) == 0:
                if self.aux_mode == "mean_max":
                    return embeddings.new_zeros(2 * self.in_channels)
                return embeddings.new_zeros(self.in_channels)

            mean = self._mean_max(embeddings, weights)
            if self.aux_mode == "mean":
                result = mean
            elif self.aux_mode == "max":
                result = embeddings.max(dim=0).values
            else:
                result = torch.cat((mean, embeddings.max(dim=0).values), dim=-1)
            return result * self.aux_weight

        def _cone_readout(
            self,
            embeddings: Tensor,
            position: Tensor | None,
            batch_mask: Tensor,
            cone_mask: Tensor,
            cone_colour: Tensor | None,
        ) -> Tensor:
            del batch_mask, cone_colour
            if len(embeddings) == 0:
                return embeddings.new_zeros(self.in_channels)
            if self.cone_mode == "attention":
                scores = self.cone_attention(embeddings).squeeze(-1)
                weights = torch.softmax(scores, dim=0)
                return (embeddings * weights[:, None]).sum(dim=0)
            if position is None:
                indices = torch.arange(len(embeddings), device=embeddings.device)
            else:
                selected_position = position[cone_mask]
                indices = torch.argsort(
                    torch.linalg.vector_norm(selected_position, dim=-1)
                )
            return embeddings[indices].mean(dim=0)

        def forward(
            self,
            node_embedding: Tensor,
            *,
            batch: Tensor | None = None,
            kind: Tensor | None = None,
            cone_type: Tensor | None = None,
            position: Tensor | None = None,
            density: Tensor | None = None,
            edge_embedding: Tensor | None = None,
            edge_index: Tensor | None = None,
            primary_edge_ids: Tensor | Sequence[int] | Mapping[str, Any] | None = None,
            edge_attr: Tensor | None = None,
            edge_type: Tensor | None = None,
        ) -> Tensor:
            del edge_attr
            if node_embedding.ndim != 2:
                raise ValueError("node_embedding must have shape (num_nodes, channels)")
            node_count = len(node_embedding)
            if batch is None:
                batch = node_embedding.new_zeros(node_count, dtype=torch.long)
            if len(batch) != node_count:
                raise ValueError("batch must contain one id per node")
            if kind is not None and len(kind) != node_count:
                raise ValueError("kind must contain one value per node")
            if position is not None and len(position) != node_count:
                raise ValueError("position must contain one value per node")
            if cone_type is not None and len(cone_type) != node_count:
                raise ValueError("cone_type must contain one value per node")
            if density is not None and len(density) != node_count:
                raise ValueError("density must contain one value per node")
            if edge_embedding is not None and edge_index is None:
                raise ValueError("edge_index is required when edge_embedding is provided")

            batch_size = int(batch.max().item()) + 1 if node_count else 1
            outputs = []
            contribution_norms: dict[str, Tensor] = {
                "vehicle": [],
                "cone": [],
                "aux": [],
                "path": [],
            }

            for batch_id in range(batch_size):
                batch_mask = batch == batch_id
                batch_embedding = node_embedding[batch_mask]

                if kind is None:
                    kind_batch = torch.full(
                        (node_count,),
                        0,
                        dtype=torch.long,
                        device=node_embedding.device,
                    )[batch_mask]
                else:
                    kind_batch = kind[batch_mask]

                vehicle_mask = kind_batch == 0
                cone_mask = kind_batch == 1
                aux_mask = kind_batch == 2

                vehicle_indices = torch.nonzero(vehicle_mask, as_tuple=False).flatten()
                if len(vehicle_indices):
                    vehicle = batch_embedding[vehicle_indices[0]]
                else:
                    vehicle = batch_embedding.mean(dim=0) if len(batch_embedding) else node_embedding.new_zeros(self.in_channels)

                batch_cone_embedding = batch_embedding[cone_mask]
                batch_position = position[batch_mask] if position is not None else None
                cone_colours = cone_type[batch_mask] if cone_type is not None else None
                cone = self._cone_readout(
                    batch_cone_embedding,
                    batch_position,
                    batch_mask,
                    cone_mask,
                    cone_colours,
                )

                aux_embeddings = batch_embedding[aux_mask]
                if self.use_density_weights and density is not None:
                    aux_weights = density[batch_mask][aux_mask]
                else:
                    aux_weights = None
                aux = self._aux_readout(aux_embeddings, aux_weights)

                path = node_embedding.new_zeros(self.in_channels)
                if edge_embedding is not None and edge_index is not None:
                    selected_ids: Any = None
                    if isinstance(primary_edge_ids, Tensor):
                        selected_ids = primary_edge_ids
                    elif isinstance(primary_edge_ids, Mapping):
                        selected_ids = primary_edge_ids.get("ids")
                        if selected_ids is not None:
                            selected_ids = torch.as_tensor(
                                selected_ids,
                                dtype=torch.long,
                                device=edge_embedding.device,
                            )
                    elif isinstance(primary_edge_ids, Sequence) and not isinstance(
                        primary_edge_ids, (str, bytes)
                    ):
                        selected_ids = torch.as_tensor(
                            primary_edge_ids,
                            dtype=torch.long,
                            device=edge_embedding.device,
                        )

                    if selected_ids is not None:
                        valid = (selected_ids >= 0) & (selected_ids < len(edge_embedding))
                        if torch.any(valid):
                            path_embeddings = edge_embedding[selected_ids[valid]]
                            path = path_embeddings.mean(dim=0)
                    elif edge_type is not None:
                        pass

                concatenated = torch.cat((vehicle, cone, aux, path), dim=-1)
                outputs.append(self.project(concatenated))

                contribution_norms["vehicle"].append(torch.linalg.vector_norm(vehicle).detach())
                contribution_norms["cone"].append(torch.linalg.vector_norm(cone).detach())
                contribution_norms["aux"].append(torch.linalg.vector_norm(aux).detach())
                contribution_norms["path"].append(torch.linalg.vector_norm(path).detach())

            stacked = torch.stack(outputs) if outputs else node_embedding.new_zeros((1, self.out_channels))
            self.contribution_norms_ = {
                name: torch.stack([value for value in values])
                for name, values in contribution_norms.items()
            }
            return stacked

        @property
        def contribution_norms(self) -> dict[str, Tensor]:
            if self.contribution_norms_ is None:
                return {}
            return dict(self.contribution_norms_)

        def contribution_ratios(self) -> dict[str, Tensor]:
            norms = self.contribution_norms
            if not norms:
                return {}
            totals = sum(
                torch.as_tensor(value, dtype=torch.float32)
                for value in norms.values()
            )
            epsilon = torch.as_tensor(1e-12, dtype=totals.dtype)
            return {
                name: value / torch.clamp(totals, min=epsilon)
                for name, value in norms.items()
            }