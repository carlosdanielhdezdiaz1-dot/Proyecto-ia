"""Generación y carga de los conjuntos de datos.

El proyecto usa dos casos:

* ``mall_synthetic.csv``: 200 clientes de un centro comercial con cinco
  segmentos latentes conocidos. Como las etiquetas reales son sintéticas,
  podemos medir la calidad del agrupamiento con el índice ARI.
* ``rfm_local.csv``: 400 clientes de un negocio local descritos por Recencia,
  Frecuencia y Monetario (RFM), con cuatro perfiles de comportamiento.

También se incluye un cargador para el CSV público de Kaggle, de modo que el
mismo experimento pueda ejecutarse con datos reales sin tocar el código.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from segmentacion.config import (
    DATA_DIR,
    FEATURES_MALL,
    N_CUSTOMERS_MALL,
    N_CUSTOMERS_RFM,
    SEED,
)


@dataclass(frozen=True)
class MallSegment:
    """Centro y dispersión de uno de los segmentos sintéticos del mall."""

    name: str
    weight: float
    age_mean: float
    age_sd: float
    income_mean: float
    income_sd: float
    spending_mean: float
    spending_sd: float
    female_probability: float


MALL_SEGMENTS: tuple[MallSegment, ...] = (
    MallSegment("Conservadores", 0.18, 45, 9, 26, 6, 20, 6, 0.55),
    MallSegment("Jóvenes gastadores", 0.18, 25, 5, 26, 6, 79, 8, 0.60),
    MallSegment("Promedio", 0.30, 43, 11, 55, 8, 50, 6, 0.58),
    MallSegment("Ahorradores de alto ingreso", 0.17, 41, 8, 87, 9, 18, 7, 0.45),
    MallSegment("VIP", 0.17, 32, 6, 87, 9, 82, 7, 0.52),
)


@dataclass(frozen=True)
class RFMProfile:
    """Parámetros de un perfil RFM del negocio local."""

    name: str
    weight: float
    recency_mean: float
    frequency_mean: float
    ticket_mean: float


RFM_PROFILES: tuple[RFMProfile, ...] = (
    RFMProfile("Fieles", 0.15, 7, 14, 900),
    RFMProfile("Ocasionales", 0.35, 45, 4, 450),
    RFMProfile("En riesgo", 0.30, 120, 3, 600),
    RFMProfile("Perdidos", 0.20, 250, 1, 250),
)


def _allocate_counts(weights: Sequence[float], n: int) -> np.ndarray:
    """Reparte ``n`` clientes entre segmentos sin perder ni inventar filas.

    Se usa el método del resto mayor: primero la parte entera y después se
    asignan las unidades que sobran a los segmentos con mayor fracción.
    """

    weights_array = np.asarray(weights, dtype=float)
    if n < 0:
        raise ValueError("El número de clientes no puede ser negativo.")
    raw = weights_array / weights_array.sum() * n
    counts = np.floor(raw).astype(int)
    remainder = n - int(counts.sum())
    if remainder:
        order = np.argsort(-(raw - counts), kind="stable")
        counts[order[:remainder]] += 1
    return counts


def generate_mall(n: int = N_CUSTOMERS_MALL, seed: int = SEED) -> pd.DataFrame:
    """Genera el dataset sintético del centro comercial.

    Las variables se recortan a los rangos del dataset original para que las
    tablas y las figuras sean comparables con el caso de Kaggle.
    """

    if n <= 0:
        raise ValueError("El número de clientes debe ser mayor que cero.")

    rng = np.random.default_rng(seed)
    counts = _allocate_counts([segment.weight for segment in MALL_SEGMENTS], n)
    frames: list[pd.DataFrame] = []

    for segment_id, (segment, count) in enumerate(zip(MALL_SEGMENTS, counts, strict=True)):
        if count == 0:
            continue
        age = np.clip(np.rint(rng.normal(segment.age_mean, segment.age_sd, count)), 18, 70).astype(
            int
        )
        income = np.clip(
            np.rint(rng.normal(segment.income_mean, segment.income_sd, count)), 15, 137
        ).astype(int)
        spending = np.clip(
            np.rint(rng.normal(segment.spending_mean, segment.spending_sd, count)), 1, 99
        ).astype(int)
        gender = np.where(rng.random(count) < segment.female_probability, "Female", "Male")
        frames.append(
            pd.DataFrame(
                {
                    "Gender": gender,
                    "Age": age,
                    "Annual Income (k$)": income,
                    "Spending Score (1-100)": spending,
                    "true_segment": segment_id,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "CustomerID", np.arange(1, len(df) + 1))
    return df


def generate_rfm(n: int = N_CUSTOMERS_RFM, seed: int = SEED) -> pd.DataFrame:
    """Genera clientes RFM con transacciones simuladas.

    La frecuencia sigue una Poisson y el gasto una gamma; el monetario es el
    resultado de multiplicar la frecuencia por un ticket medio variable. Así
    las tres variables quedan correlacionadas de forma realista.
    """

    if n <= 0:
        raise ValueError("El número de clientes debe ser mayor que cero.")

    rng = np.random.default_rng(seed)
    weights = np.asarray([profile.weight for profile in RFM_PROFILES], dtype=float)
    profile_index = rng.choice(len(RFM_PROFILES), size=n, p=weights / weights.sum())

    recency_mean = np.asarray([p.recency_mean for p in RFM_PROFILES])[profile_index]
    frequency_mean = np.asarray([p.frequency_mean for p in RFM_PROFILES])[profile_index]
    ticket_mean = np.asarray([p.ticket_mean for p in RFM_PROFILES])[profile_index]

    recency = np.maximum(1, np.rint(rng.gamma(shape=4.0, scale=recency_mean / 4.0)).astype(int))
    frequency = np.maximum(1, rng.poisson(frequency_mean).astype(int))
    monetary = np.round(frequency * rng.gamma(shape=8.0, scale=ticket_mean / 8.0), 2)

    return pd.DataFrame(
        {
            "CustomerID": np.arange(1, n + 1),
            "Recency": recency,
            "Frequency": frequency,
            "Monetary": monetary,
            "true_segment": profile_index,
        }
    )


def load_mall_real(path: str | Path = DATA_DIR / "Mall_Customers.csv") -> pd.DataFrame:
    """Carga el CSV público de Kaggle y normaliza los nombres de columna.

    El archivo original usa ``Genre`` y nombres sin sufijo. Se aceptan ambas
    variantes para no obligar a editar el CSV a mano.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset real en {path}. "
            "Descárgalo de Kaggle como data/Mall_Customers.csv."
        )

    df = pd.read_csv(path)
    aliases = {
        "Genre": "Gender",
        "Annual Income": "Annual Income (k$)",
        "Spending Score": "Spending Score (1-100)",
    }
    for old, new in aliases.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    missing = [column for column in FEATURES_MALL if column not in df.columns]
    if missing:
        raise ValueError(
            "El CSV real no contiene las columnas esperadas: "
            + ", ".join(missing)
            + ". Consulta el README para el formato de Kaggle."
        )

    for column in FEATURES_MALL:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[list(FEATURES_MALL)].isna().any().any():
        raise ValueError("El CSV real contiene valores no numéricos o vacíos.")

    if "CustomerID" not in df.columns:
        df.insert(0, "CustomerID", np.arange(1, len(df) + 1))

    return df


def save_datasets(
    data_dir: str | Path = DATA_DIR,
    *,
    seed: int = SEED,
    n_mall: int = N_CUSTOMERS_MALL,
    n_rfm: int = N_CUSTOMERS_RFM,
) -> tuple[Path, Path]:
    """Genera y guarda ambos CSV. Devuelve sus rutas."""

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    mall_path = data_dir / "mall_synthetic.csv"
    rfm_path = data_dir / "rfm_local.csv"

    generate_mall(n=n_mall, seed=seed).to_csv(mall_path, index=False, encoding="utf-8")
    generate_rfm(n=n_rfm, seed=seed).to_csv(rfm_path, index=False, encoding="utf-8")
    return mall_path, rfm_path


def ensure_datasets(
    data_dir: str | Path = DATA_DIR,
    *,
    seed: int = SEED,
    n_mall: int = N_CUSTOMERS_MALL,
    n_rfm: int = N_CUSTOMERS_RFM,
    force: bool = False,
    include_mall: bool = True,
    include_rfm: bool = True,
) -> tuple[Path, Path]:
    """Crea los CSV que falten para que el experimento no falle al arrancar.

    ``include_mall`` e ``include_rfm`` evitan generar un dataset que no se va a
    usar, por ejemplo cuando se ejecuta solo el caso RFM o cuando se pasa un
    CSV real del mall.
    """

    data_dir = Path(data_dir)
    mall_path = data_dir / "mall_synthetic.csv"
    rfm_path = data_dir / "rfm_local.csv"

    missing_mall = include_mall and not mall_path.exists()
    missing_rfm = include_rfm and not rfm_path.exists()
    if force or missing_mall or missing_rfm:
        data_dir.mkdir(parents=True, exist_ok=True)
        if include_mall and (force or missing_mall):
            generate_mall(n=n_mall, seed=seed).to_csv(mall_path, index=False, encoding="utf-8")
        if include_rfm and (force or missing_rfm):
            generate_rfm(n=n_rfm, seed=seed).to_csv(rfm_path, index=False, encoding="utf-8")
    return mall_path, rfm_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI de ``python src/data_gen.py``."""

    parser = argparse.ArgumentParser(description="Genera los datasets sintéticos del proyecto.")
    parser.add_argument("--seed", type=int, default=SEED, help="Semilla aleatoria.")
    parser.add_argument(
        "--mall-clientes",
        type=int,
        default=N_CUSTOMERS_MALL,
        help="Número de clientes del mall.",
    )
    parser.add_argument(
        "--rfm-clientes",
        type=int,
        default=N_CUSTOMERS_RFM,
        help="Número de clientes RFM.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Carpeta de salida para los CSV.",
    )
    args = parser.parse_args(argv)

    mall_path, rfm_path = save_datasets(
        args.data_dir,
        seed=args.seed,
        n_mall=args.mall_clientes,
        n_rfm=args.rfm_clientes,
    )
    print(f"Listo: {mall_path} y {rfm_path}")
    return 0
