"""Pruebas de selección de k y comparación de algoritmos."""

import numpy as np
import pandas as pd

from segmentacion.clustering import (
    best_k_by_silhouette,
    compare_algorithms,
    evaluate_k,
)
from segmentacion.config import FEATURES_MALL
from segmentacion.data import generate_mall
from segmentacion.preprocessing import preprocess


def _mall_matrix(n=120, seed=1):
    df = generate_mall(n=n, seed=seed)
    return df, preprocess(df, FEATURES_MALL)


def test_evaluate_k_returns_expected_columns():
    _, X = _mall_matrix()
    table = evaluate_k(X, (2, 3, 4), seed=1)
    assert isinstance(table, pd.DataFrame)
    assert table["k"].tolist() == [2, 3, 4]
    assert {
        "wcss",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
    }.issubset(table.columns)
    assert np.isfinite(table["wcss"]).all()
    assert np.isfinite(table["silhouette"]).all()


def test_compare_algorithms_returns_labels_and_metrics():
    df, X = _mall_matrix()
    comparison, labels = compare_algorithms(
        X,
        k=4,
        y_true=df["true_segment"].to_numpy(),
        seed=1,
        repeats=3,
        include_dbscan=False,
    )
    assert set(comparison["algoritmo"]) == {
        "K-Means",
        "Jerárquico (Ward)",
        "GMM",
    }
    assert set(labels) == set(comparison["algoritmo"])
    assert comparison["ARI_vs_real"].between(0, 1).all()
    assert comparison["estabilidad_ARI"].between(0, 1).all()
    for model_labels in labels.values():
        assert len(model_labels) == len(df)


def test_compare_algorithms_without_truth_reports_nan():
    _, X = _mall_matrix(n=80, seed=2)
    comparison, _ = compare_algorithms(X, k=3, y_true=None, seed=2, repeats=2, include_dbscan=False)
    assert comparison["ARI_vs_real"].isna().all()


def test_best_k_by_silhouette():
    table = pd.DataFrame({"k": [2, 3, 4], "silhouette": [0.2, 0.6, 0.4]})
    assert best_k_by_silhouette(table) == 3
    assert best_k_by_silhouette(pd.DataFrame({"k": [], "silhouette": []})) is None
