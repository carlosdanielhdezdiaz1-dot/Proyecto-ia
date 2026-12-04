"""Preprocesado común para los dos casos de estudio."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _encode_gender(values: pd.Series) -> pd.Series:
    """Convierte género a 0/1 sin depender de mayúsculas ni acentos.

    Se codifica como 1 cualquier variante de "femenino" y como 0 el resto.
    En el experimento principal ``Gender`` no forma parte de las variables de
    agrupamiento, pero la utilidad queda disponible para análisis posteriores.
    """

    normalized = values.astype("string").str.strip().str.lower()
    return normalized.isin({"female", "f", "woman", "mujer"}).astype(float)


def preprocess(
    df: pd.DataFrame,
    features: Sequence[str],
    log_columns: Iterable[str] = (),
    *,
    dataset_name: str = "dataset",
) -> np.ndarray:
    """Prepara la matriz numérica que consumen los algoritmos.

    Pasos: validar columnas, codificar género si se pidió, aplicar ``log1p`` a
    las columnas indicadas y estandarizar con ``StandardScaler``. El resultado
    es un ``ndarray`` con media cero y desviación uno por columna.
    """

    features = list(features)
    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(
            f"Faltan columnas en {dataset_name}: {', '.join(missing)}. "
            "Revisa el formato del archivo de entrada."
        )

    log_columns = list(log_columns)
    unknown_log = [column for column in log_columns if column not in features]
    if unknown_log:
        raise ValueError(
            "Las columnas logarítmicas deben formar parte de las variables: "
            + ", ".join(unknown_log)
        )

    frame = df.loc[:, features].copy()
    if "Gender" in frame.columns:
        frame["Gender"] = _encode_gender(df["Gender"])

    frame = frame.astype(float)
    for column in log_columns:
        if (frame[column] < 0).any():
            raise ValueError(f"La columna {column} tiene valores negativos; log1p no es aplicable.")
        frame[column] = np.log1p(frame[column])

    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{dataset_name} contiene valores no finitos después del preprocesado.")

    return StandardScaler().fit_transform(values)
