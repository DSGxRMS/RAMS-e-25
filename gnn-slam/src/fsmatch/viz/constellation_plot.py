"""Static and interactive constellation scene visualisations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


CONE_COLOURS = {
    0: "#1976d2",
    1: "#fbc02d",
    2: "#fb8c00",
    3: "#ef6c00",
}
CONE_LABELS = {
    0: "Blue",
    1: "Yellow",
    2: "Small orange",
    3: "Large orange",
}
VEHICLE_COLOUR = "#111111"
AUX_COLOUR = "#8e24aa"
PATH_COLOUR = "#d32f2f"


def _as_position_array(graph: Any) -> NDArray[np.float64]:
    positions = getattr(graph, "positions", None)
    if positions is None:
        positions = getattr(graph, "pos", None)
    if positions is None:
        positions = getattr(graph, "xy", None)
    if positions is None:
        positions = getattr(graph, "position", None)
    if positions is None:
        raise ValueError("graph must contain positions, pos, xy, or position")
    result = np.asarray(positions, dtype=np.float64)
    if result.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    return result.reshape(-1, 2)


def _extract_graph(graph: Any) -> dict[str, Any]:
    positions = _as_position_array(graph)
    count = len(positions)

    kinds = getattr(graph, "kind", None)
    cone_types = getattr(graph, "cone_type", None)
    if kinds is None:
        kinds = np.full(count, 1, dtype=np.int64)
        if count and np.allclose(positions[0], np.zeros(2)):
            kinds[0] = 0
    else:
        kinds = np.asarray(kinds, dtype=np.int64).reshape(-1)

    if cone_types is None:
        cone_types = getattr(graph, "cone_type", None)
    if cone_types is None:
        features = getattr(graph, "x", None)
        if features is not None:
            features = np.asarray(features, dtype=np.float64)
            if features.ndim == 2 and features.shape[1] >= 6:
                cone_types = np.argmax(features[:, 2:6], axis=1)
    if cone_types is None:
        cone_types = getattr(graph, "ids", None)
    if cone_types is None:
        cone_types = np.full(count, -1, dtype=np.int64)
    cone_types = np.asarray(cone_types, dtype=np.int64).reshape(-1)

    if len(kinds) != count:
        kinds = np.full(count, 1, dtype=np.int64)
    if len(cone_types) != count:
        cone_types = np.full(count, -1, dtype=np.int64)

    primary_paths = getattr(graph, "primary_paths", None)
    if primary_paths is None:
        primary_paths = getattr(graph, "primary_path", [])
    if not isinstance(primary_paths, (list, tuple)):
        primary_paths = []

    return {
        "positions": positions,
        "kind": kinds,
        "cone_type": cone_types,
        "primary_paths": list(primary_paths),
    }


def _axes_limits(graphs: Sequence[Any], padding: float = 0.05) -> tuple[float, float, float, float]:
    points = [np.asarray([[0.0, 0.0]], dtype=np.float64)]
    for graph in graphs:
        positions = _extract_graph(graph)["positions"]
        if len(positions):
            points.append(positions)
    combined = np.concatenate(points, axis=0)
    if len(combined) == 0:
        return -1.0, 1.0, -1.0, 1.0

    xmin, ymin = np.min(combined, axis=0)
    xmax, ymax = np.max(combined, axis=0)
    if xmax == xmin:
        xmax += 1.0
        xmin -= 1.0
    if ymax == ymin:
        ymax += 1.0
        ymin -= 1.0
    xpad = (xmax - xmin) * padding
    ypad = (ymax - ymin) * padding
    return xmin - xpad, xmax + xpad, ymin - ypad, ymax + ypad


def _aux_density(
    positions: NDArray[np.float64],
    aux_positions: NDArray[np.float64],
    cone_positions: NDArray[np.float64],
) -> NDArray[np.float64]:
    del positions
    if len(aux_positions) == 0:
        return np.empty(0, dtype=np.float64)
    try:
        from fsmatch.sampling.density import density_fn

        density = density_fn(aux_positions, cone_positions)
        return np.asarray(density, dtype=np.float64)
    except (ImportError, TypeError, ValueError):
        if len(cone_positions) == 0:
            return np.ones(len(aux_positions), dtype=np.float64)
        differences = aux_positions[:, None, :] - cone_positions[None, :, :]
        return np.mean(np.linalg.norm(differences, axis=2) ** -1, axis=1)


def plot_constellation(
    graph: Any,
    ax: Any,
    show_aux: bool = True,
    show_paths: bool = True,
) -> Any:
    """Plot one constellation, including cones, vehicle, AUX points, and paths."""

    import matplotlib.pyplot as plt

    del plt
    extracted = _extract_graph(graph)
    positions = extracted["positions"]
    kinds = extracted["kind"]
    cone_types = extracted["cone_type"]
    primary_paths = extracted["primary_paths"]

    vehicle_mask = kinds == 0
    cone_mask = kinds == 1
    aux_mask = kinds == 2

    if np.any(vehicle_mask):
        vehicle = positions[vehicle_mask][0]
    else:
        vehicle = np.array([0.0, 0.0], dtype=np.float64)
    ax.annotate(
        "",
        xy=(vehicle[0] + 0.35, vehicle[1]),
        xytext=(vehicle[0], vehicle[1]),
        arrowprops={"arrowstyle": "-|>", "color": VEHICLE_COLOUR, "lw": 1.5},
        zorder=6,
    )
    ax.scatter(
        [vehicle[0]],
        [vehicle[1]],
        marker="s",
        s=90,
        color=VEHICLE_COLOUR,
        label="Vehicle",
        zorder=5,
    )

    cone_positions = positions[cone_mask]
    cone_classes = cone_types[cone_mask]
    for cone_class in range(4):
        selected = cone_classes == cone_class
        if np.any(selected):
            marker = "^" if cone_class in (2, 3) else "o"
            size = 90 if cone_class == 3 else (75 if cone_class == 2 else 62)
            ax.scatter(
                cone_positions[selected, 0],
                cone_positions[selected, 1],
                marker=marker,
                s=size,
                color=CONE_COLOURS[cone_class],
                edgecolors="black",
                linewidths=0.6,
                label=CONE_LABELS[cone_class],
                zorder=4,
            )

    if show_aux and np.any(aux_mask):
        aux_positions = positions[aux_mask]
        density = _aux_density(positions, aux_positions, cone_positions)
        if len(density):
            finite = np.nan_to_num(density, nan=0.0, posinf=0.0, neginf=0.0)
            low, high = float(np.min(finite)), float(np.max(finite))
            if high > low:
                normalized = (finite - low) / (high - low)
            else:
                normalized = np.ones_like(finite)
            sizes = 18.0 + 62.0 * normalized
        else:
            sizes = 18.0
        ax.scatter(
            aux_positions[:, 0],
            aux_positions[:, 1],
            s=sizes,
            color=AUX_COLOUR,
            alpha=0.55,
            label="AUX",
            zorder=2,
        )

    if show_paths:
        for path in primary_paths:
            node_ids = getattr(path, "node_ids", None)
            if node_ids is None and isinstance(path, Mapping):
                node_ids = path.get("node_ids")
            if node_ids is None:
                continue
            ids = [int(node_id) for node_id in node_ids]
            if any(node_id < 0 or node_id >= len(positions) for node_id in ids):
                continue
            path_positions = positions[ids]
            ax.plot(
                path_positions[:, 0],
                path_positions[:, 1],
                color=PATH_COLOUR,
                linewidth=2.0,
                linestyle="-",
                alpha=0.9,
                zorder=3,
            )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="best", fontsize=8)
    return ax


def plot_scene(
    sample_graphs: Any,
    show_aux: bool = True,
    show_paths: bool = True,
    figsize: tuple[float, float] = (14.0, 8.0),
) -> Any:
    """Plot a reference and up to five hypotheses on a shared-axis grid."""

    import matplotlib.pyplot as plt

    if isinstance(sample_graphs, Mapping):
        reference = sample_graphs.get("reference")
        hypotheses = list(sample_graphs.get("hypotheses", sample_graphs.get("hypothesis", [])))
        meta = sample_graphs.get("meta", {})
    else:
        reference = getattr(sample_graphs, "reference", None)
        hypotheses = list(getattr(sample_graphs, "hypotheses", []) or [])
        meta = getattr(sample_graphs, "meta", {}) or {}

    if reference is None:
        raise ValueError("sample_graphs must contain a reference graph")
    hypotheses = hypotheses[:5]
    graphs = [reference, *hypotheses]
    xmin, xmax, ymin, ymax = _axes_limits(graphs)

    fig, axes = plt.subplots(2, 3, figsize=figsize, constrained_layout=True)
    axes_array = np.asarray(axes).reshape(-1)
    titles = ["Reference", *[f"Hypothesis {index + 1}" for index in range(len(hypotheses))]]

    for index, (axis, graph, title) in enumerate(zip(axes_array, graphs, titles)):
        plot_constellation(graph, axis, show_aux=show_aux, show_paths=show_paths)
        axis.set_xlim(xmin, xmax)
        axis.set_ylim(ymin, ymax)
        axis.set_title(title)
        if index >= len(graphs):
            axis.axis("off")

    for axis in axes_array[len(graphs):]:
        axis.axis("off")

    if isinstance(meta, Mapping):
        error_scalars = meta.get("error_scalars")
        if isinstance(error_scalars, Sequence) and not isinstance(error_scalars, (str, bytes)):
            for index, error in enumerate(error_scalars[: len(hypotheses)], start=1):
                axes_array[index].set_title(
                    f"Hypothesis {index}\npose error: {float(error):.3g}"
                )
    return fig


def plot_constellation_plotly(
    graph: Any,
    show_aux: bool = True,
    show_paths: bool = True,
) -> Any:
    """Optional Plotly version of ``plot_constellation``."""

    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError("Plotly is required for interactive constellation plots") from exc

    extracted = _extract_graph(graph)
    positions = extracted["positions"]
    kinds = extracted["kind"]
    cone_types = extracted["cone_type"]
    vehicle_mask = kinds == 0
    cone_mask = kinds == 1
    aux_mask = kinds == 2

    vehicle = (
        positions[vehicle_mask][0]
        if np.any(vehicle_mask)
        else np.array([0.0, 0.0], dtype=np.float64)
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[vehicle[0]],
        y=[vehicle[1]],
        mode="markers",
        marker={"symbol": "square", "size": 12, "color": VEHICLE_COLOUR},
        name="Vehicle",
    ))
    fig.add_annotation(
        x=vehicle[0] + 0.35,
        y=vehicle[1],
        ax=vehicle[0],
        ay=vehicle[1],
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=2,
        arrowcolor=VEHICLE_COLOUR,
    )

    cone_positions = positions[cone_mask]
    cone_classes = cone_types[cone_mask]
    for cone_class in range(4):
        selected = cone_classes == cone_class
        if np.any(selected):
            fig.add_trace(go.Scatter(
                x=cone_positions[selected, 0],
                y=cone_positions[selected, 1],
                mode="markers",
                marker={
                    "symbol": "triangle-up" if cone_class in (2, 3) else "circle",
                    "size": 12,
                    "color": CONE_COLOURS[cone_class],
                    "line": {"width": 1, "color": "black"},
                },
                name=CONE_LABELS[cone_class],
            ))

    if show_aux and np.any(aux_mask):
        aux_positions = positions[aux_mask]
        density = _aux_density(positions, aux_positions, cone_positions)
        sizes = np.clip(8 + 18 * density / max(float(np.max(density)), 1e-12), 8, 26)
        fig.add_trace(go.Scatter(
            x=aux_positions[:, 0],
            y=aux_positions[:, 1],
            mode="markers",
            marker={"size": sizes, "color": AUX_COLOUR, "opacity": 0.55},
            name="AUX",
        ))

    if show_paths:
        for path in extracted["primary_paths"]:
            node_ids = getattr(path, "node_ids", None)
            if node_ids is None:
                continue
            ids = [int(node_id) for node_id in node_ids]
            if any(node_id < 0 or node_id >= len(positions) for node_id in ids):
                continue
            path_positions = positions[ids]
            fig.add_trace(go.Scatter(
                x=path_positions[:, 0],
                y=path_positions[:, 1],
                mode="lines",
                line={"color": PATH_COLOUR, "width": 3},
                showlegend=False,
                hoverinfo="skip",
            ))

    fig.update_layout(
        xaxis_title="x (m)",
        yaxis_title="y (m)",
        yaxis={"scaleanchor": "x", "scaleratio": 1},
        template="plotly_white",
    )
    xmin, xmax, ymin, ymax = _axes_limits([graph])
    fig.update_xaxes(range=[xmin, xmax])
    fig.update_yaxes(range=[ymin, ymax])
    return fig


def plot_scene_plotly(
    sample_graphs: Any,
    show_aux: bool = True,
    show_paths: bool = True,
) -> Any:
    """Optional Plotly reference-and-hypotheses grid."""

    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError("Plotly is required for interactive constellation plots") from exc

    if isinstance(sample_graphs, Mapping):
        reference = sample_graphs.get("reference")
        hypotheses = list(sample_graphs.get("hypotheses", []))[:5]
    else:
        reference = getattr(sample_graphs, "reference", None)
        hypotheses = list(getattr(sample_graphs, "hypotheses", []) or [])[:5]
    if reference is None:
        raise ValueError("sample_graphs must contain a reference graph")

    graphs = [reference, *hypotheses]
    xmin, xmax, ymin, ymax = _axes_limits(graphs)
    fig = make_subplots(rows=2, cols=3, subplot_titles=[
        "Reference",
        *[f"Hypothesis {index + 1}" for index in range(len(hypotheses))],
    ])

    for index, graph in enumerate(graphs):
        row = index // 3 + 1
        col = index % 3 + 1
        panel = plot_constellation_plotly(graph, show_aux, show_paths)
        for trace in panel.data:
            fig.add_trace(trace, row=row, col=col)
        for annotation in panel.layout.annotations:
            fig.add_annotation(
                dict(
                    annotation,
                    xref=f"x{index + 1}" if index else "x",
                    yref=f"y{index + 1}" if index else "y",
                )
            )
        fig.update_xaxes(range=[xmin, xmax], row=row, col=col)
        fig.update_yaxes(range=[ymin, ymax], row=row, col=col, scaleanchor=f"x{index + 1}")

    fig.update_layout(template="plotly_white", height=700)
    return fig


__all__ = [
    "plot_constellation",
    "plot_scene",
    "plot_constellation_plotly",
    "plot_scene_plotly",
]