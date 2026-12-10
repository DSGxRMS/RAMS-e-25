"""Graph message-passing layers used by constellation encoders."""

from __future__ import annotations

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
        from torch_geometric.nn import GINEConv, MessagePassing
    else:
        GINEConv = None
        MessagePassing = object
except (ImportError, OSError, RuntimeError, SyntaxError):
    GINEConv = None
    MessagePassing = object


def _xavier_linear(module: Any) -> None:
    if nn is not None and isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class EdgeGINELayer:
    """GINE fallback; concrete implementation requires PyTorch and PyG."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise ImportError("PyTorch and torch_geometric are required for EdgeGINELayer")


if torch is not None and GINEConv is not None:

    class EdgeGINELayer(nn.Module):
        """GINE convolution with edge projection, MLP, residual, and LayerNorm."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            edge_channels: int | None = None,
            *,
            edge_dim: int | None = None,
            hidden_channels: int | None = None,
            edge_projection_channels: int | None = None,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if edge_channels is None:
                edge_channels = edge_dim
            if edge_channels is None:
                raise ValueError("edge_channels or edge_dim must be provided")
            if in_channels < 1 or out_channels < 1 or edge_channels < 1:
                raise ValueError("channel counts must be positive")
            if dropout < 0 or dropout > 1:
                raise ValueError("dropout must be between 0 and 1")

            hidden = hidden_channels or out_channels
            projected_edges = edge_projection_channels or edge_channels
            if hidden < 1 or projected_edges < 1:
                raise ValueError("hidden and projected edge channel counts must be positive")

            self.edge_projection = nn.Sequential(
                nn.Linear(edge_channels, projected_edges),
                nn.ReLU(),
            )
            self.gine = GINEConv(
                nn.Sequential(
                    nn.Linear(in_channels, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, out_channels),
                ),
                edge_dim=projected_edges,
            )
            self.update = nn.Sequential(
                nn.Linear(out_channels, out_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(out_channels, out_channels),
            )
            self.residual = (
                nn.Identity()
                if in_channels == out_channels
                else nn.Linear(in_channels, out_channels)
            )
            self.norm = nn.LayerNorm(out_channels)

        def reset_parameters(self) -> None:
            self.edge_projection.apply(_xavier_linear)
            self.gine.reset_parameters()
            self.update_mlp.apply(_xavier_linear)
            self.residual.apply(_xavier_linear)
            self.norm.reset_parameters()

        def forward(
            self,
            x: Tensor,
            edge_index: Tensor,
            edge_attr: Tensor,
        ) -> Tensor:
            if x.ndim != 2:
                raise ValueError("x must have shape (num_nodes, in_channels)")
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise ValueError("edge_index must have shape (2, num_edges)")
            if edge_attr.ndim != 2 or len(edge_attr) != edge_index.shape[1]:
                raise ValueError("edge_attr must have shape (num_edges, edge_channels)")

            projected_edges = self.edge_projection(edge_attr)
            aggregated = self.gine(x, edge_index, projected_edges)
            updated = self.update(aggregated)
            return self.norm(updated + self.residual(x))


class GeometricMessageLayer:
    """Custom message-passing fallback; concrete implementation requires PyG."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise ImportError("PyTorch and torch_geometric are required for GeometricMessageLayer")


if torch is not None and MessagePassing is not object:

    class GeometricMessageLayer(MessagePassing):
        """φ(h_i, h_j, e_ij, Δx_ij, Δy_ij) using absolute node coordinates."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            edge_channels: int | None = None,
            *,
            edge_dim: int | None = None,
            hidden_channels: int | None = None,
            include_absolute_position: bool = True,
            dropout: float = 0.0,
        ) -> None:
            super().__init__(aggr="add")
            if edge_channels is None:
                edge_channels = edge_dim
            if edge_channels is None:
                raise ValueError("edge_channels or edge_dim must be provided")
            if in_channels < 1 or out_channels < 1 or edge_channels < 1:
                raise ValueError("channel counts must be positive")
            if dropout < 0 or dropout > 1:
                raise ValueError("dropout must be between 0 and 1")

            hidden = hidden_channels or out_channels
            self.include_absolute_position = bool(include_absolute_position)
            position_channels = 4 if self.include_absolute_position else 2
            message_input = 2 * in_channels + edge_channels + position_channels
            self.message_mlp = nn.Sequential(
                nn.Linear(message_input, hidden),
                nn.ReLU(),
                nn.Linear(hidden, out_channels),
            )
            self.update_mlp = nn.Sequential(
                nn.Linear(in_channels + out_channels, out_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(out_channels, out_channels),
            )
            self.norm = nn.LayerNorm(out_channels)
            self.residual = (
                nn.Identity()
                if in_channels == out_channels
                else nn.Linear(in_channels, out_channels)
            )
            self.reset_parameters()

        def reset_parameters(self) -> None:
            super().reset_parameters()
            self.message_mlp.apply(_xavier_linear)
            self.update_mlp.apply(_xavier_linear)
            self.residual.apply(_xavier_linear)
            self.norm.reset_parameters()

        def forward(
            self,
            x: Tensor,
            edge_index: Tensor,
            edge_attr: Tensor,
            position: Tensor | None = None,
            pos: Tensor | None = None,
        ) -> Tensor:
            if position is None:
                position = pos
            if position is None:
                raise ValueError("position or pos must be provided")
            if x.ndim != 2:
                raise ValueError("x must have shape (num_nodes, in_channels)")
            if position.ndim != 2 or position.shape[0] != len(x) or position.shape[1] < 2:
                raise ValueError("position must have shape (num_nodes, 2)")
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise ValueError("edge_index must have shape (2, num_edges)")
            if edge_attr.ndim != 2 or len(edge_attr) != edge_index.shape[1]:
                raise ValueError("edge_attr must have shape (num_edges, edge_channels)")

            messages = self.propagate(
                edge_index,
                x=x,
                edge_attr=edge_attr,
                position=position,
            )
            updated = self.update_mlp(torch.cat((x, messages), dim=-1))
            return self.norm(updated + self.residual(x))

        def message(
            self,
            x_i: Tensor,
            x_j: Tensor,
            edge_attr: Tensor,
            position_i: Tensor,
            position_j: Tensor,
        ) -> Tensor:
            delta = position_j - position_i
            if self.include_absolute_position:
                features = torch.cat(
                    (
                        x_i,
                        x_j,
                        edge_attr,
                        position_i,
                        position_j,
                        delta,
                    ),
                    dim=-1,
                )
            else:
                features = torch.cat(
                    (x_i, x_j, edge_attr, delta),
                    dim=-1,
                )
            return self.message_mlp(features)


__all__ = ["EdgeGINELayer", "GeometricMessageLayer"]