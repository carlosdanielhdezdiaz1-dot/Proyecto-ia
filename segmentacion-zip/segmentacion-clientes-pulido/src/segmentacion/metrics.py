"""Métricas de calidad y estabilidad del agrupamiento."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

_NAN_METRICS = {
    "silhouette": float("nan"),
    "davies_bouldin": float("nan"),
    "calinski_harabasz": float("nan"),
}


def noise_fraction(labels: np.ndarray) -> float:
    """Proporción de puntos etiquetados como ruido (-1), típico de DBSCAN."""

    labels = np.asarray(labels)
    if labels.size == 0:
        return float("nan")
    return float(np.mean(labels == -1))


def internal_metrics(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Calcula Silhouette, Davies-Bouldin y Calinski-Harabasz.

    DBSCAN marca ruido con ``-1``; esas filas se excluyen para no castigar
    injustamente la geometría de los clusters encontrados. Si hay menos de dos
    grupos válidos se devuelven ``NaN`` en lugar de lanzar una excepción.
    """

    X = np.asarray(X)
    labels = np.asarray(labels)
    if len(X) != len(labels):
        raise ValueError("X y labels deben tener el mismo número de filas.")

    mask = labels != -1
    valid_labels = labels[mask]
    clusters = np.unique(valid_labels)
    if len(clusters) < 2 or mask.sum() <= len(clusters):
        return dict(_NAN_METRICS)

    try:
        return {
            "silhouette": float(silhouette_score(X[mask], valid_labels)),
            "davies_bouldin": float(davies_bouldin_score(X[mask], valid_labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X[mask], valid_labels)),
        }
    except ValueError:
        # Puede ocurrir con particiones degeneradas (por ejemplo, un grupo de
        # un solo punto). En ese caso la métrica no está definida.
        return dict(_NAN_METRICS)


def mean_pairwise_ari(runs: list[np.ndarray]) -> float:
    """Estabilidad media entre ejecuciones, comparando todos los pares.

    Comparar cada ejecución contra la primera infravaloraba la estabilidad si
    la primera corrida era atípica. El ARI es invariante a la permutación de
    etiquetas, así que promediar todos los pares es más justo.
    """

    if len(runs) < 2:
        return float("nan")
    scores = [adjusted_rand_score(left, right) for left, right in combinations(runs, 2)]
    return float(np.mean(scores))


def safe_adjusted_rand(y_true: np.ndarray | None, labels: np.ndarray) -> float:
    """ARI frente a etiquetas reales; ``NaN`` si no hay etiquetas disponibles."""

    if y_true is None:
        return float("nan")
    y_true = np.asarray(y_true)
    labels = np.asarray(labels)
    if len(y_true) != len(labels):
        raise ValueError("Las etiquetas reales y las predichas no coinciden.")
    return float(adjusted_rand_score(y_true, labels))
