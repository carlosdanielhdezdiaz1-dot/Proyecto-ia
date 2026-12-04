"""Gráficas del experimento.

Todas las funciones guardan un PNG y cierran la figura para que un experimento
completo no acumule memoria. El backend ``Agg`` permite ejecutar sin pantalla
(por ejemplo, desde VS Code o CI).
"""

# El backend debe fijarse antes de importar pyplot; por eso se permite E402.
# ruff: noqa: E402

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

from segmentacion.config import FIGURE_RC

plt.rcParams.update(FIGURE_RC)

NOISE_COLOR = "#bdbdbd"


def _save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_RC["savefig.dpi"], bbox_inches="tight")
    plt.close(fig)
    return path


def _color_for(cluster_id: int) -> str:
    return NOISE_COLOR if cluster_id == -1 else f"C{cluster_id % 10}"


def _legend_handles(labels: Sequence[int], names: Mapping[int, str] | None = None):
    handles, texts = [], []
    for cluster_id in sorted(set(int(label) for label in labels)):
        label = (
            "Ruido"
            if cluster_id == -1
            else (
                names.get(cluster_id, f"Cluster {cluster_id}") if names else f"Cluster {cluster_id}"
            )
        )
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markersize=6,
                color=_color_for(cluster_id),
                label=label,
            )
        )
        texts.append(label)
    return handles, texts


def plot_k_selection(
    evaluation: pd.DataFrame,
    label: str,
    target_k: int,
    path: str | Path,
) -> Path:
    """Codo, Silhouette y Davies-Bouldin en una sola figura."""

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    panels = (
        ("wcss", "Método del codo (WCSS)", "Inercia", "C0"),
        ("silhouette", "Silhouette (más alto, mejor)", "Silhouette", "C1"),
        ("davies_bouldin", "Davies-Bouldin (más bajo, mejor)", "Índice", "C2"),
    )

    for ax, (column, title, ylabel, color) in zip(axes, panels, strict=True):
        ax.plot(evaluation["k"], evaluation[column], marker="o", color=color)
        ax.set_title(title)
        ax.set_xlabel("Número de clusters (k)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(evaluation["k"])

    if target_k in set(evaluation["k"]):
        for ax in axes:
            ax.axvline(target_k, linestyle="--", color="gray", alpha=0.6)

    best = evaluation.loc[evaluation["silhouette"].idxmax()]
    axes[1].scatter(
        best["k"],
        best["silhouette"],
        s=90,
        facecolors="none",
        edgecolors="black",
        linewidths=1.2,
        zorder=5,
    )
    axes[1].annotate(
        f"mejor k={int(best['k'])}",
        xy=(best["k"], best["silhouette"]),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=8,
    )

    fig.suptitle(f"Selección de k · {label}", fontsize=12, fontweight="bold")
    return _save(fig, path)


def plot_pca_projection(
    X: np.ndarray,
    labels_by_model: Mapping[str, np.ndarray],
    label: str,
    path: str | Path,
    *,
    seed: int = 42,
) -> Path:
    """Proyecta los clientes en dos componentes principales por algoritmo."""

    pca = PCA(n_components=2, random_state=seed)
    projected = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_ * 100

    n_models = len(labels_by_model)
    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(4.5 * n_models, 4.0),
        squeeze=False,
        constrained_layout=True,
    )

    for ax, (model_name, labels) in zip(axes[0], labels_by_model.items(), strict=True):
        labels = np.asarray(labels)
        for cluster_id in sorted(set(int(value) for value in labels)):
            mask = labels == cluster_id
            ax.scatter(
                projected[mask, 0],
                projected[mask, 1],
                s=20,
                alpha=0.85,
                color=_color_for(cluster_id),
                label="Ruido" if cluster_id == -1 else f"Cluster {cluster_id}",
            )
        ax.set_title(model_name)
        ax.set_xlabel(f"PC1 ({explained[0]:.1f} % de varianza)")
        ax.set_ylabel(f"PC2 ({explained[1]:.1f} % de varianza)")
        ax.legend(fontsize=7, frameon=False, loc="best")

    fig.suptitle(f"Proyección PCA · {label}", fontsize=12, fontweight="bold")
    return _save(fig, path)


def plot_mall_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    segment_names: Mapping[int, str],
    k: int,
    path: str | Path,
) -> Path:
    """Vista 2D (ingreso-gasto) y 3D (edad-ingreso-gasto) del mall."""

    labels = np.asarray(labels)
    data = df.assign(cluster=labels)
    fig = plt.figure(figsize=(12, 4.8))
    ax_2d = fig.add_subplot(1, 2, 1)
    ax_3d = fig.add_subplot(1, 2, 2, projection="3d")

    for cluster_id in sorted(set(int(value) for value in labels)):
        subset = data[data["cluster"] == cluster_id]
        color = _color_for(cluster_id)
        name = segment_names.get(cluster_id, f"Cluster {cluster_id}")
        ax_2d.scatter(
            subset["Annual Income (k$)"],
            subset["Spending Score (1-100)"],
            s=26,
            color=color,
            alpha=0.85,
            label=name,
        )
        ax_3d.scatter(
            subset["Age"],
            subset["Annual Income (k$)"],
            subset["Spending Score (1-100)"],
            s=20,
            color=color,
            alpha=0.85,
        )

    ax_2d.set_title(f"K-Means (k={k}): ingreso vs. gasto")
    ax_2d.set_xlabel("Ingreso anual (k$)")
    ax_2d.set_ylabel("Score de gasto")
    ax_2d.legend(fontsize=7, frameon=False, title="Segmento")

    ax_3d.set_title("Vista 3D por edad, ingreso y gasto")
    ax_3d.set_xlabel("Edad")
    ax_3d.set_ylabel("Ingreso (k$)")
    ax_3d.set_zlabel("Gasto")
    ax_3d.view_init(elev=20, azim=135)

    fig.suptitle("Segmentos del centro comercial", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_rfm_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    segment_names: Mapping[int, str],
    path: str | Path,
) -> Path:
    """Tres vistas 2D de RFM para interpretar los segmentos."""

    labels = np.asarray(labels)
    data = df.assign(cluster=labels)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    panels = (
        ("Recency", "Frequency", "Recencia (días)", "Frecuencia", False),
        ("Recency", "Monetary", "Recencia (días)", "Monetario (CUP)", True),
        ("Frequency", "Monetary", "Frecuencia", "Monetario (CUP)", True),
    )

    for ax, (x_col, y_col, x_label, y_label, log_y) in zip(axes, panels, strict=True):
        for cluster_id in sorted(set(int(value) for value in labels)):
            subset = data[data["cluster"] == cluster_id]
            ax.scatter(
                subset[x_col],
                subset[y_col],
                s=18,
                alpha=0.75,
                color=_color_for(cluster_id),
            )
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        if log_y:
            ax.set_yscale("log")
        ax.set_title(f"{x_label} vs. {y_label}")

    handles, texts = _legend_handles(labels, segment_names)
    fig.legend(
        handles,
        texts,
        loc="lower center",
        ncol=min(4, len(handles)),
        fontsize=8,
        frameon=False,
    )
    fig.suptitle("Segmentos RFM del negocio local", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    return _save(fig, path)


def plot_metric_comparison(
    comparison: pd.DataFrame,
    label: str,
    path: str | Path,
) -> Path:
    """Barras horizontales con las métricas principales por algoritmo."""

    panels = [
        ("silhouette", "Silhouette (más alto, mejor)"),
        ("davies_bouldin", "Davies-Bouldin (más bajo, mejor)"),
    ]
    if comparison["ARI_vs_real"].notna().any():
        panels.append(("ARI_vs_real", "ARI vs. segmentos reales"))

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(4.7 * len(panels), 3.9),
        squeeze=False,
        constrained_layout=True,
    )

    colors = [
        "C3" if name == "K-Means" else ("C0" if name != "DBSCAN" else "C2")
        for name in comparison["algoritmo"]
    ]
    positions = np.arange(len(comparison))

    for ax, (column, title) in zip(axes[0], panels, strict=True):
        values = comparison[column].to_numpy(dtype=float)
        ax.barh(positions, values, color=colors, alpha=0.85)
        ax.set_yticks(positions, comparison["algoritmo"])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.margins(x=0.18)
        for position, value in zip(positions, values, strict=True):
            if np.isfinite(value):
                ax.text(
                    value,
                    position,
                    f" {value:.2f}",
                    va="center",
                    fontsize=8,
                )

    fig.suptitle(f"Comparación de algoritmos · {label}", fontsize=12, fontweight="bold")
    return _save(fig, path)
