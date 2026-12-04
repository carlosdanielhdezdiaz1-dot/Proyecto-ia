"""Pruebas de perfiles, nombres y estrategias de marketing."""

from segmentacion.data import generate_mall, generate_rfm
from segmentacion.profiles import (
    MALL_ARCHETYPES,
    MARKETING_MALL,
    MARKETING_RFM,
    build_mall_profiles,
    build_rfm_profiles,
)


def test_mall_profiles_cover_all_archetypes():
    df = generate_mall(n=200, seed=42)
    profiles = build_mall_profiles(df, df["true_segment"].to_numpy())

    assert len(profiles) == 5
    assert set(profiles["segmento"]) == set(MALL_ARCHETYPES)
    assert profiles["segmento"].is_unique
    assert profiles["clientes"].sum() == len(df)
    assert profiles["estrategia"].map(len).min() > 10
    assert set(profiles["segmento"]).issubset(MARKETING_MALL)


def test_mall_profiles_include_female_share():
    df = generate_mall(n=120, seed=9)
    profiles = build_mall_profiles(df, df["true_segment"].to_numpy())
    assert "% mujeres" in profiles.columns
    assert profiles["% mujeres"].between(0, 100).all()


def test_rfm_profiles_are_named_by_business_rules():
    df = generate_rfm(n=400, seed=42)
    profiles = build_rfm_profiles(df, df["true_segment"].to_numpy())

    assert len(profiles) == 4
    assert profiles["segmento"].is_unique
    assert set(profiles["segmento"]) == {
        "Fieles",
        "Ocasionales",
        "En riesgo",
        "Perdidos",
    }
    assert set(profiles["segmento"]).issubset(MARKETING_RFM)
    assert profiles["clientes"].sum() == len(df)
    assert profiles["estrategia"].map(len).min() > 10


def test_rfm_lost_segment_has_high_recency():
    df = generate_rfm(n=400, seed=42)
    profiles = build_rfm_profiles(df, df["true_segment"].to_numpy())
    lost = profiles.loc[profiles["segmento"] == "Perdidos"].iloc[0]
    assert lost["Recencia (días)"] >= 180
