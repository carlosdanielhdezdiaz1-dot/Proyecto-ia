"""Selección de k y comparación de algoritmos de agrupamiento."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from segmentacion.config import (
    DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES,
    K_RANGE,
    MAX_DBSCAN_NOISE,
    N_REPEATS,
    SEED,
)
from segmentacion.metrics import (
    internal_metrics,
    mean_pairwise_ari,
    noise_fraction,
    safe_adjusted_rand,
)

logger = logging.getLogger("segmentacion")

DETERMINISTIC_MODELS = ("Jerárquico (Ward)",)


def _make_estimator(name: str, k: int, seed: int):
    """Crea un modelo nuevo para que cada repetición sea independiente."""

    if name == "K-Means":
        return KMeans(n_clusters=k, n_init=10, random_state=seed)
    if name == "Jerárquico (Ward)":
        return AgglomerativeClustering(n_clusters=k, linkage="ward")
    if name == "GMM":
        return GaussianMixture(n_components=k, n_init=3, random_state=seed)
    raise ValueError(f"Modelo desconocido: {name}")


def _fit_predict(estimator, X: np.ndarray) -> np.ndarray:
    """Ajusta un modelo silenciando solo los avisos de convergencia esperables."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return np.asarray(estimator.fit_predict(X))


def evaluate_k(
    X: np.ndarray,
    k_values: Sequence[int] = K_RANGE,
    *,
    seed: int = SEED,
    n_init: int = 10,
) -> pd.DataFrame:
    """Evalúa K-Means para cada k: inercia, Silhouette y métricas internas."""

    n_samples = len(X)
    valid_k = [int(k) for k in k_values if 2 <= int(k) < n_samples]
    if not valid_k:
        raise ValueError("No hay valores de k válidos: deben estar entre 2 y n_muestras - 1.")

    rows = []
    for k in valid_k:
        model = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
        labels = _fit_predict(model, X)
        metrics = internal_metrics(X, labels)
        rows.append({"k": k, "wcss": float(model.inertia_), **metrics})
        logger.info(
            "  k=%2d · silhouette=%.3f · davies_bouldin=%.3f",
            k,
            metrics["silhouette"],
            metrics["davies_bouldin"],
        )

    return pd.DataFrame(rows)


def _best_dbscan(
    X: np.ndarray,
    eps_values: Sequence[float],
    min_samples_values: Sequence[int],
    max_noise_fraction: float,
) -> dict | None:
    """Busca la configuración de DBSCAN con mejor Silhouette.

    Se descartan soluciones con menos de dos clusters o con demasiado ruido;
    de lo contrario DBSCAN podría "ganar" simplemente dejando fuera a la mitad
    de los clientes.
    """

    best: dict | None = None
    for eps in eps_values:
        for min_samples in min_samples_values:
            labels = np.asarray(DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit_predict(X))
            noise = noise_fraction(labels)
            n_clusters = len(set(labels.tolist()) - {-1})
            if n_clusters < 2 or noise > max_noise_fraction:
                continue

            metrics = internal_metrics(X, labels)
            if np.isnan(metrics["silhouette"]):
                continue
            if best is None or metrics["silhouette"] > best["silhouette"]:
                best = {
                    "labels": labels,
                    "eps": float(eps),
                    "min_samples": int(min_samples),
                    "n_clusters": n_clusters,
                    "noise": noise,
                    **metrics,
                }
    return best


def compare_algorithms(
    X: np.ndarray,
    k: int,
    y_true: np.ndarray | None = None,
    *,
    seed: int = SEED,
    repeats: int = N_REPEATS,
    include_dbscan: bool = True,
    dbscan_eps: Sequence[float] = DBSCAN_EPS,
    dbscan_min_samples: Sequence[int] = DBSCAN_MIN_SAMPLES,
    max_noise_fraction: float = MAX_DBSCAN_NOISE,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compara K-Means, Ward, GMM y (opcionalmente) DBSCAN.

    Devuelve una tabla con una fila por algoritmo y un diccionario con las
    etiquetas de cada modelo, que luego se usan para las proyecciones.
    """

    if k < 2:
        raise ValueError("k debe ser al menos 2.")
    if repeats < 1:
        raise ValueError("repeats debe ser al menos 1.")

    rows: list[dict] = []
    labels_by_model: dict[str, np.ndarray] = {}

    for name in ("K-Means", "Jerárquico (Ward)", "GMM"):
        labels = _fit_predict(_make_estimator(name, k, seed), X)
        labels_by_model[name] = labels

        if name in DETERMINISTIC_MODELS:
            stability = 1.0
        else:
            runs = [
                _fit_predict(_make_estimator(name, k, seed + offset), X)
                for offset in range(repeats)
            ]
            stability = mean_pairwise_ari(runs)

        rows.append(
            {
                "algoritmo": name,
                "k": k,
                **internal_metrics(X, labels),
                "ARI_vs_real": safe_adjusted_rand(y_true, labels),
                "estabilidad_ARI": stability,
                "ruido_%": 0.0,
                "detalle": "",
            }
        )

    if include_dbscan:
        best = _best_dbscan(X, dbscan_eps, dbscan_min_samples, max_noise_fraction)
        if best is not None:
            labels = best["labels"]
            labels_by_model["DBSCAN"] = labels
            rows.append(
                {
                    "algoritmo": "DBSCAN",
                    "k": best["n_clusters"],
                    "silhouette": best["silhouette"],
                    "davies_bouldin": best["davies_bouldin"],
                    "calinski_harabasz": best["calinski_harabasz"],
                    "ARI_vs_real": safe_adjusted_rand(y_true, labels),
                    "estabilidad_ARI": 1.0,
                    "ruido_%": 100 * best["noise"],
                    "detalle": (f"eps={best['eps']:.2f}, min_samples={best['min_samples']}"),
                }
            )

    return pd.DataFrame(rows), labels_by_model


def best_k_by_silhouette(evaluation: pd.DataFrame) -> int | None:
    """Devuelve el k con mayor Silhouette, o ``None`` si no hay datos."""

    if evaluation.empty or evaluation["silhouette"].isna().all():
        return None
    return int(evaluation.loc[evaluation["silhouette"].idxmax(), "k"])
