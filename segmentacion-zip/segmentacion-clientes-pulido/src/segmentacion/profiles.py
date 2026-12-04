"""Perfiles de negocio y estrategias de marketing por segmento."""

from __future__ import annotations

import numpy as np
import pandas as pd

from segmentacion.config import (
    FEATURES_MALL,
    FEATURES_RFM,
    RFM_AT_RISK_DAYS,
    RFM_LOST_DAYS,
    RFM_LOYAL_FREQUENCY,
    RFM_RECENT_DAYS,
)

MALL_ARCHETYPES = (
    "VIP",
    "Jóvenes gastadores",
    "Ahorradores de alto ingreso",
    "Conservadores",
    "Promedio",
)

MARKETING_MALL = {
    "VIP": (
        "Programa de fidelización premium, acceso anticipado a novedades y atención personalizada."
    ),
    "Jóvenes gastadores": (
        "Promociones de tendencia, contenido en redes sociales, ofertas flash "
        "y cupones por referidos."
    ),
    "Ahorradores de alto ingreso": (
        "Mensajes de calidad y garantía, servicio postventa y reactivación con "
        "ofertas exclusivas de alto valor."
    ),
    "Conservadores": ("Descuentos por volumen, combos básicos y comunicación clara de precio."),
    "Promedio": ("Ofertas generales, ventas cruzadas e incentivos para subir de nivel de compra."),
}

MARKETING_RFM = {
    "Fieles": (
        "Programa de puntos, beneficios exclusivos y venta cruzada de mayor "
        "valor; son el grupo que sostiene la facturación."
    ),
    "Ocasionales": (
        "Campañas de frecuencia, recordatorios personalizados y promociones por segunda compra."
    ),
    "En riesgo": (
        "Reactivación con un incentivo relevante y contacto personalizado "
        "antes de que migren a perdidos."
    ),
    "Perdidos": (
        "Campaña de recuperación de bajo costo y encuesta breve para entender "
        "el motivo de abandono."
    ),
    "Nuevos": ("Onboarding, bienvenida y una oferta de segunda compra para consolidar el hábito."),
}

GENERIC_STRATEGY = "Revisar el perfil del segmento y diseñar una acción piloto medible."


def _zscore(series: pd.Series) -> pd.Series:
    """Estandariza sin fallar cuando todos los valores son iguales."""

    std = series.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def _unique_names(names: dict[int, str]) -> dict[int, str]:
    """Evita que dos clusters terminen con la misma etiqueta."""

    used: set[str] = set()
    result: dict[int, str] = {}
    for cluster_id in sorted(names):
        base = names[cluster_id]
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base} ({suffix})"
            suffix += 1
        result[cluster_id] = candidate
        used.add(candidate)
    return result


def _greedy_assignment(scores: pd.DataFrame) -> dict[int, str]:
    """Asigna arquetipos y clusters uno a uno maximizando la afinidad.

    Es una asignación codiciosa y determinista: en cada paso se elige la
    combinación arquetipo-cluster con mayor puntuación. Con cinco arquetipos y
    cinco clusters produce exactamente un nombre por grupo.
    """

    remaining_names = list(scores.index)
    remaining_clusters = list(scores.columns)
    assigned: dict[int, str] = {}

    while remaining_names and remaining_clusters:
        block = scores.loc[remaining_names, remaining_clusters].to_numpy(dtype=float)
        block = np.nan_to_num(block, nan=-np.inf)
        row_index, column_index = np.unravel_index(int(np.argmax(block)), block.shape)
        cluster_id = int(remaining_clusters[column_index])
        assigned[cluster_id] = str(remaining_names[row_index])
        remaining_names.pop(row_index)
        remaining_clusters.pop(column_index)

    for cluster_id in remaining_clusters:
        assigned[int(cluster_id)] = f"Segmento {int(cluster_id)}"

    return _unique_names(assigned)


def name_mall_clusters(profile: pd.DataFrame) -> dict[int, str]:
    """Pone nombre a los clusters del mall según ingreso, gasto y edad."""

    income_z = _zscore(profile["Annual Income (k$)"])
    spending_z = _zscore(profile["Spending Score (1-100)"])
    age_z = _zscore(profile["Age"])

    scores = pd.DataFrame(
        {
            "VIP": income_z + spending_z,
            "Jóvenes gastadores": spending_z - 0.35 * income_z - 0.25 * age_z,
            "Ahorradores de alto ingreso": income_z - spending_z,
            "Conservadores": -income_z - spending_z + 0.15 * age_z,
            "Promedio": -(income_z.abs() + spending_z.abs()),
        }
    ).T
    return _greedy_assignment(scores)


def build_mall_profiles(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Resume cada cluster del mall y añade nombre y estrategia."""

    labels = np.asarray(labels, dtype=int)
    if len(labels) != len(df):
        raise ValueError("El número de etiquetas no coincide con el de clientes.")

    work = df.copy()
    work["cluster"] = labels
    profile = work.groupby("cluster", sort=True)[list(FEATURES_MALL)].mean().round(1)
    profile.index.name = "cluster"
    profile["clientes"] = work.groupby("cluster").size()

    if "Gender" in work.columns:
        female = work.assign(female=work["Gender"] == "Female")
        profile["% mujeres"] = (female.groupby("cluster")["female"].mean() * 100).round(0)

    segment_names = name_mall_clusters(profile)
    profile["segmento"] = profile.index.map(segment_names)
    profile["estrategia"] = profile["segmento"].map(
        lambda name: MARKETING_MALL.get(name, GENERIC_STRATEGY)
    )

    profile = profile.rename(
        columns={
            "Age": "Edad",
            "Annual Income (k$)": "Ingreso anual (k$)",
            "Spending Score (1-100)": "Score de gasto",
        }
    )
    columns = [
        "clientes",
        "Edad",
        "Ingreso anual (k$)",
        "Score de gasto",
        "% mujeres",
        "segmento",
        "estrategia",
    ]
    return profile[[column for column in columns if column in profile.columns]]


def _rfm_segment_name(recency: float, frequency: float) -> str:
    """Regla de negocio simple y explicable para nombrar un cluster RFM."""

    if recency >= RFM_LOST_DAYS:
        return "Perdidos"
    if recency >= RFM_AT_RISK_DAYS:
        return "En riesgo"
    if recency <= RFM_RECENT_DAYS and frequency >= RFM_LOYAL_FREQUENCY:
        return "Fieles"
    if recency <= RFM_RECENT_DAYS:
        return "Nuevos"
    return "Ocasionales"


def name_rfm_clusters(profile: pd.DataFrame) -> dict[int, str]:
    """Asigna nombres RFM a partir de la mediana de cada cluster."""

    names = {
        int(cluster_id): _rfm_segment_name(row["Recency"], row["Frequency"])
        for cluster_id, row in profile.iterrows()
    }
    return _unique_names(names)


def build_rfm_profiles(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Resume cada cluster RFM con medianas, nombre y estrategia."""

    labels = np.asarray(labels, dtype=int)
    if len(labels) != len(df):
        raise ValueError("El número de etiquetas no coincide con el de clientes.")

    work = df.copy()
    work["cluster"] = labels
    profile = work.groupby("cluster", sort=True)[list(FEATURES_RFM)].median().round(1)
    profile.index.name = "cluster"
    profile["clientes"] = work.groupby("cluster").size()

    segment_names = name_rfm_clusters(profile)
    profile["segmento"] = profile.index.map(segment_names)
    profile["estrategia"] = profile["segmento"].map(
        lambda name: MARKETING_RFM.get(name, GENERIC_STRATEGY)
    )

    profile = profile.rename(
        columns={
            "Recency": "Recencia (días)",
            "Frequency": "Frecuencia",
            "Monetary": "Monetario (CUP)",
        }
    )
    columns = [
        "clientes",
        "Recencia (días)",
        "Frecuencia",
        "Monetario (CUP)",
        "segmento",
        "estrategia",
    ]
    return profile[columns]
