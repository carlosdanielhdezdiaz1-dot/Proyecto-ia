"""Pruebas de las métricas internas y de estabilidad."""

import numpy as np

from segmentacion.metrics import (
    internal_metrics,
    mean_pairwise_ari,
    noise_fraction,
    safe_adjusted_rand,
)


def test_internal_metrics_detect_well_separated_blobs():
    X = np.array([[0, 0], [0, 1], [10, 10], [10, 11]], dtype=float)
    labels = np.array([0, 0, 1, 1])
    metrics = internal_metrics(X, labels)
    assert metrics["silhouette"] > 0.9
    assert metrics["davies_bouldin"] >= 0
    assert metrics["calinski_harabasz"] > 0


def test_internal_metrics_ignores_dbscan_noise():
    X = np.array([[0, 0], [0, 1], [10, 10], [10, 11], [50, 50]], dtype=float)
    labels = np.array([0, 0, 1, 1, -1])
    metrics = internal_metrics(X, labels)
    assert np.isfinite(metrics["silhouette"])
    assert noise_fraction(labels) == 0.2


def test_internal_metrics_returns_nan_with_one_cluster():
    X = np.array([[0, 0], [1, 1], [2, 2]], dtype=float)
    metrics = internal_metrics(X, np.array([0, 0, 0]))
    assert all(np.isnan(value) for value in metrics.values())


def test_pairwise_ari_is_one_for_identical_and_permuted_labels():
    labels = np.array([0, 0, 1, 1, 2])
    permuted = np.array([2, 2, 0, 0, 1])
    assert mean_pairwise_ari([labels, labels.copy()]) == 1.0
    assert mean_pairwise_ari([labels, permuted]) == 1.0


def test_pairwise_ari_is_nan_with_one_run():
    assert np.isnan(mean_pairwise_ari([np.array([0, 1])]))


def test_safe_adjusted_rand_without_truth():
    labels = np.array([0, 0, 1])
    assert np.isnan(safe_adjusted_rand(None, labels))
