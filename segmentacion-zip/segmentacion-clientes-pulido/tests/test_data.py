"""Pruebas de generación, reproducibilidad y carga de datos."""

import pandas as pd
import pytest

from segmentacion.config import FEATURES_MALL
from segmentacion.data import (
    ensure_datasets,
    generate_mall,
    generate_rfm,
    load_mall_real,
)


def test_mall_shape_ranges_and_labels(mall_df):
    assert len(mall_df) == 200
    assert set(FEATURES_MALL).issubset(mall_df.columns)
    assert {"CustomerID", "Gender", "true_segment"}.issubset(mall_df.columns)
    assert mall_df["Age"].between(18, 70).all()
    assert mall_df["Annual Income (k$)"].between(15, 137).all()
    assert mall_df["Spending Score (1-100)"].between(1, 99).all()
    assert mall_df["Gender"].isin({"Female", "Male"}).all()
    assert mall_df["true_segment"].between(0, 4).all()
    assert mall_df["CustomerID"].is_unique


def test_mall_segment_proportions_sum_to_n():
    small = generate_mall(n=37, seed=7)
    assert len(small) == 37
    assert small["true_segment"].value_counts().sum() == 37


def test_rfm_ranges_and_reproducibility(rfm_df):
    assert len(rfm_df) == 400
    assert (rfm_df[["Recency", "Frequency", "Monetary"]] > 0).all().all()
    assert rfm_df["true_segment"].between(0, 3).all()
    pd.testing.assert_frame_equal(generate_rfm(n=400, seed=42), rfm_df)


def test_mall_is_reproducible(mall_df):
    pd.testing.assert_frame_equal(generate_mall(n=200, seed=42), mall_df)


def test_load_mall_real_normalizes_kaggle_columns(tmp_path):
    path = tmp_path / "Mall_Customers.csv"
    pd.DataFrame(
        {
            "CustomerID": [1, 2],
            "Genre": ["Male", "Female"],
            "Age": [30, 40],
            "Annual Income": [20, 60],
            "Spending Score": [50, 70],
        }
    ).to_csv(path, index=False)

    loaded = load_mall_real(path)
    assert "Gender" in loaded.columns
    assert "Annual Income (k$)" in loaded.columns
    assert "Spending Score (1-100)" in loaded.columns
    assert loaded["Age"].tolist() == [30, 40]


def test_load_mall_real_rejects_missing_columns(tmp_path):
    path = tmp_path / "incompleto.csv"
    pd.DataFrame({"Age": [20, 30]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="no contiene"):
        load_mall_real(path)


def test_ensure_datasets_creates_both_files(tmp_path):
    mall_path, rfm_path = ensure_datasets(tmp_path, seed=11)
    assert mall_path.exists() and rfm_path.exists()
    assert len(pd.read_csv(mall_path)) == 200
    assert len(pd.read_csv(rfm_path)) == 400
