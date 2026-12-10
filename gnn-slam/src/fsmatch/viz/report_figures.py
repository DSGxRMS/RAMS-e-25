"""Shared Matplotlib helpers for validation and evaluation reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _get_ax(ax: Any = None, figsize: tuple[float, float] | None = None) -> Any:
    import matplotlib.pyplot as plt

    if ax is not None:
        return ax
    _, axis = plt.subplots(figsize=figsize)
    return axis


def _to_finite_matrix(values: Any, name: str = "values") -> NDArray[np.float64]:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def plot_sensitivity_curve(
    x: Any,
    mean: Any,
    std: Any = None,
    *,
    lower: Any = None,
    upper: Any = None,
    yerr: Any = None,
    ci: Any = None,
    ax: Any = None,
    label: str | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    color: str | None = None,
    alpha: float = 0.25,
    **kwargs: Any,
) -> Any:
    """Plot a sensitivity curve with a standard-deviation or explicit error band."""

    if std is None:
        std = yerr
    if ci is not None:
        ci_array = np.asarray(ci, dtype=np.float64)
        if ci_array.shape == (len(np.asarray(mean).reshape(-1)), 2):
            lower = ci_array[:, 0]
            upper = ci_array[:, 1]
        elif ci_array.shape == (2, len(np.asarray(mean).reshape(-1))):
            lower = ci_array[0]
            upper = ci_array[1]
        else:
            raise ValueError("ci must have shape (n_samples, 2) or (2, n_samples)")

    x_values = np.asarray(x, dtype=np.float64).reshape(-1)
    mean_values = np.asarray(mean, dtype=np.float64).reshape(-1)
    if len(x_values) != len(mean_values):
        raise ValueError("x and mean must contain the same number of values")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(mean_values)):
        raise ValueError("x and mean must contain only finite values")

    axis = _get_ax(ax)
    line = axis.plot(
        x_values,
        mean_values,
        label=label,
        color=color,
        **kwargs,
    )[0]

    if lower is not None or upper is not None:
        if lower is None:
            lower_values = mean_values
        else:
            lower_values = np.asarray(lower, dtype=np.float64).reshape(-1)
        if upper is None:
            upper_values = mean_values
        else:
            upper_values = np.asarray(upper, dtype=np.float64).reshape(-1)
        if len(lower_values) != len(mean_values) or len(upper_values) != len(mean_values):
            raise ValueError("lower and upper must match mean")
        if not np.all(np.isfinite(lower_values)) or not np.all(np.isfinite(upper_values)):
            raise ValueError("lower and upper must contain only finite values")
    elif std is not None:
        std_values = np.asarray(std, dtype=np.float64).reshape(-1)
        if len(std_values) != len(mean_values):
            raise ValueError("std must match mean")
        if not np.all(np.isfinite(std_values)) or np.any(std_values < 0):
            raise ValueError("std must contain finite, non-negative values")
        lower_values = mean_values - std_values
        upper_values = mean_values + std_values
    else:
        lower_values = upper_values = None

    if lower_values is not None and upper_values is not None:
        axis.fill_between(
            x_values,
            lower_values,
            upper_values,
            alpha=alpha,
            color=line.get_color(),
            linewidth=0,
        )

    if title is not None:
        axis.set_title(title)
    if xlabel is not None:
        axis.set_xlabel(xlabel)
    if ylabel is not None:
        axis.set_ylabel(ylabel)
    if label is not None:
        axis.legend()
    axis.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)
    return axis


def plot_sensitivity(
    x: Any,
    mean: Any,
    std: Any = None,
    **kwargs: Any,
) -> Any:
    """Alias for plot_sensitivity_curve."""

    return plot_sensitivity_curve(x, mean, std, **kwargs)


def plot_heatmap(
    values: Any,
    *,
    row_labels: Sequence[str] | None = None,
    column_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
    x_labels: Sequence[str] | None = None,
    y_labels: Sequence[str] | None = None,
    ax: Any = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    cmap: str = "viridis",
    annotate: bool = True,
    colorbar: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    fmt: str = ".2f",
) -> Any:
    """Plot a labelled 2D heatmap."""

    if column_labels is None:
        column_labels = col_labels

    if isinstance(values, Mapping):
        row_names = list(row_labels or values.keys())
        column_names = list(column_labels or ())
        if not column_names:
            first = next(iter(values.values()))
            if isinstance(first, Mapping):
                column_names = list(first.keys())
            else:
                column_names = [str(index) for index in range(len(values))]
        matrix = np.asarray(
            [
                [values[row].get(column, np.nan) if isinstance(values[row], Mapping)
                 else values[row][column_index]
                 for column_index, column in enumerate(column_names)]
                for row in row_names
            ],
            dtype=np.float64,
        )
        row_labels = row_names
        column_labels = column_names
    else:
        matrix = _to_finite_matrix(values)
        if len(row_labels or []) not in (0, matrix.shape[0]):
            raise ValueError("row_labels must match the heatmap row count")
        if len(column_labels or x_labels or []) not in (0, matrix.shape[1]):
            raise ValueError("column_labels must match the heatmap column count")

    axis = _get_ax(ax)
    image = axis.imshow(
        matrix,
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    if colorbar:
        image.figure.colorbar(image, ax=axis)

    if row_labels is None:
        row_labels = y_labels
    if column_labels is None:
        column_labels = x_labels
    if row_labels is not None:
        axis.set_yticks(np.arange(len(row_labels)), labels=[str(label) for label in row_labels])
    if column_labels is not None:
        axis.set_xticks(
            np.arange(len(column_labels)),
            labels=[str(label) for label in column_labels],
            rotation=45,
            ha="right",
        )

    if annotate:
        minimum = np.nanmin(matrix)
        maximum = np.nanmax(matrix)
        span = maximum - minimum
        threshold = minimum + 0.5 * span if span > 0 else minimum
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                if np.isfinite(value):
                    axis.text(
                        column,
                        row,
                        format(value, fmt),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if value >= threshold else "black",
                    )
    if title is not None:
        axis.set_title(title)
    if xlabel is not None:
        axis.set_xlabel(xlabel)
    if ylabel is not None:
        axis.set_ylabel(ylabel)
    axis.set_xlim(-0.5, matrix.shape[1] - 0.5)
    axis.set_ylim(matrix.shape[0] - 0.5, -0.5)
    return axis


def plot_embedding_scatter(
    embeddings: Any,
    labels: Any = None,
    *,
    ax: Any = None,
    title: str | None = None,
    xlabel: str = "Embedding 1",
    ylabel: str = "Embedding 2",
    cmap: str = "tab20",
    alpha: float = 0.75,
    s: float = 22.0,
    label_names: Mapping[Any, str] | Sequence[str] | None = None,
) -> Any:
    """Scatter a two-dimensional embedding with optional class labels."""

    points = np.asarray(embeddings, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("embeddings must have shape (n_samples, 2)")
    if not np.all(np.isfinite(points)):
        raise ValueError("embeddings must contain only finite values")

    axis = _get_ax(ax)
    if labels is None:
        axis.scatter(points[:, 0], points[:, 1], s=s, alpha=alpha, cmap=cmap)
    else:
        label_values = np.asarray(labels).reshape(-1)
        if len(label_values) != len(points):
            raise ValueError("labels must contain one value per embedding")
        unique = list(dict.fromkeys(label_values.tolist()))
        for index, label in enumerate(unique):
            selected = label_values == label
            name = str(label)
            if isinstance(label_names, Mapping) and label in label_names:
                name = str(label_names[label])
            elif isinstance(label_names, Sequence) and not isinstance(label_names, (str, bytes)):
                try:
                    name = str(label_names[int(label)])
                except (IndexError, TypeError, ValueError):
                    pass
            axis.scatter(
                points[selected, 0],
                points[selected, 1],
                s=s,
                alpha=alpha,
                color=(
                    None
                    if len(unique) > 20
                    else plt_tab20(index, len(unique), cmap)
                ),
                label=name,
            )
        axis.legend(fontsize=8)

    if title is not None:
        axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)
    return axis


def plt_tab20(index: int, count: int, cmap_name: str) -> Any:
    """Resolve a categorical Matplotlib colour from a colormap name."""

    import matplotlib.pyplot as plt

    cmap = plt.get_cmap(cmap_name)
    if count == 1:
        return cmap(0.0)
    return cmap(index / max(count - 1, 1))


def plot_embedding(
    embeddings: Any,
    labels: Any = None,
    **kwargs: Any,
) -> Any:
    """Alias for plot_embedding_scatter."""

    return plot_embedding_scatter(embeddings, labels, **kwargs)


def save_figure(
    fig: Any,
    path: str | Path,
    *,
    dpi: int = 200,
    bbox_inches: str = "tight",
) -> Path:
    """Save a Matplotlib figure and create parent directories."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches=bbox_inches)
    return output


__all__ = [
    "plot_sensitivity_curve",
    "plot_sensitivity",
    "plot_heatmap",
    "plot_embedding_scatter",
    "plot_embedding",
    "save_figure",
]