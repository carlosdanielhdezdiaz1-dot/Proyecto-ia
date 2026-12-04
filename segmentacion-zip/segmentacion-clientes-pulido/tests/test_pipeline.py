"""Prueba de humo del pipeline completo."""

import pandas as pd

from segmentacion.data import generate_mall
from segmentacion.pipeline import run_experiment


def test_pipeline_generates_tables_and_summary(tmp_path):
    data_dir = tmp_path / "datos"
    output_dir = tmp_path / "salida"

    results = run_experiment(
        datasets="both",
        seed=7,
        k_mall=4,
        k_rfm=3,
        repeats=3,
        output_dir=output_dir,
        data_dir=data_dir,
        save_figures=False,
    )

    tables = output_dir / "tables"
    expected = {
        "mall_eda.csv",
        "mall_seleccion_k.csv",
        "mall_comparacion.csv",
        "mall_perfiles_kmeans.csv",
        "mall_asignaciones.csv",
        "rfm_eda.csv",
        "rfm_seleccion_k.csv",
        "rfm_comparacion.csv",
        "rfm_perfiles_kmeans.csv",
        "rfm_asignaciones.csv",
    }
    assert expected.issubset({path.name for path in tables.iterdir()})
    assert (output_dir / "resumen.md").exists()
    assert set(results) == {"mall", "rfm"}
    assert len(results["mall"].assignments) == 200
    assert len(results["rfm"].assignments) == 400
    assert not list((output_dir / "figures").glob("*.png"))


def test_pipeline_can_generate_figures(tmp_path):
    output_dir = tmp_path / "salida"
    run_experiment(
        datasets="mall",
        seed=3,
        k_mall=5,
        repeats=2,
        output_dir=output_dir,
        data_dir=tmp_path / "datos",
        save_figures=True,
    )

    figures = sorted(path.name for path in (output_dir / "figures").iterdir())
    assert figures == [
        "mall_comparacion.png",
        "mall_kmeans_2d_3d.png",
        "mall_proyeccion_pca.png",
        "mall_seleccion_k.png",
    ]


def test_assignments_have_one_row_per_client(tmp_path):
    output_dir = tmp_path / "salida"
    results = run_experiment(
        datasets="rfm",
        seed=5,
        k_rfm=4,
        repeats=2,
        output_dir=output_dir,
        data_dir=tmp_path / "datos",
        save_figures=False,
    )
    assignments = results["rfm"].assignments
    assert len(assignments) == 400
    assert assignments["cluster"].notna().all()
    assert assignments["segmento"].notna().all()
    saved = pd.read_csv(output_dir / "tables" / "rfm_asignaciones.csv")
    assert len(saved) == 400


def test_pipeline_accepts_real_mall_without_labels(tmp_path):
    source = tmp_path / "Mall_Customers.csv"
    generate_mall(n=120, seed=8).drop(columns="true_segment").to_csv(source, index=False)

    output_dir = tmp_path / "salida_real"
    results = run_experiment(
        datasets="mall",
        mall_csv=source,
        seed=4,
        k_mall=4,
        repeats=2,
        output_dir=output_dir,
        data_dir=tmp_path / "datos",
        save_figures=False,
    )

    comparison = results["mall"].comparison
    assert comparison["ARI_vs_real"].isna().all()
    summary = (output_dir / "resumen.md").read_text(encoding="utf-8")
    assert "No disponible" in summary
