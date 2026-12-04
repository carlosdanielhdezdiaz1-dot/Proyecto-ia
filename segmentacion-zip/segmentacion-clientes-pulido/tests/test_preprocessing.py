"""Pruebas del preprocesado."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from segmentacion.config import FEATURES_MALL
from segmentacion.data import generate_mall
from segmentacion.preprocessing import preprocess


def test_preprocess_standardizes(mall_df):
    X = preprocess(mall_df, FEATURES_MALL)
    assert X.shape == (len(mall_df), len(FEATURES_MALL))
    assert np.allclose(X.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(X.std(axis=0), 1, atol=1e-8)


def test_preprocess_applies_log1p():
    df = generate_mall(n=80, seed=3)
    features = ("Age", "Annual Income (k$)")
    X = preprocess(df, features, log_columns=("Age",))
    expected = StandardScaler().fit_transform(
        np.column_stack([np.log1p(df["Age"]), df["Annual Income (k$)"]])
    )
    assert np.allclose(X, expected)


def test_preprocess_rejects_missing_columns(mall_df):
    with pytest.raises(ValueError, match="Faltan columnas"):
        preprocess(mall_df, ("Age", "No existe"))


def test_preprocess_rejects_negative_log_values():
    df = pd.DataFrame({"Age": [-1, 20], "Ingreso": [10, 20]})
    with pytest.raises(ValueError, match="negativos"):
        preprocess(df, ("Age", "Ingreso"), log_columns=("Age",))


def test_preprocess_encodes_gender_when_requested():
    df = pd.DataFrame(
        {
            "Age": [20, 30, 40, 50],
            "Gender": ["Female", "FEMALE", "Male", "Male"],
        }
    )
    X = preprocess(df, ("Age", "Gender"))
    assert X.shape == (4, 2)
    female = df["Gender"].str.lower().str.startswith("f").to_numpy()
    male = df["Gender"].str.lower().str.startswith("m").to_numpy()
    assert X[female, 1].mean() > X[male, 1].mean()
