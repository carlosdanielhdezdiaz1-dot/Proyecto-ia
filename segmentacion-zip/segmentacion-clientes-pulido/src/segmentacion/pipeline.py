"""Orquestación del experimento y línea de comandos."""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from segmentacion.clustering import (
    best_k_by_silhouette,
    compare_algorithms,
    evaluate_k,
)
from segmentacion.config import (
    DATA_DIR,
    FEATURES_MALL,
    FEATURES_RFM,
    FIGURES_DIR,
    K_RANGE,
    K_TARGET_MALL,
    K_TARGET_RFM,
    LOG_RFM,
    N_REPEATS,
    RESULTS_DIR,
    SEED,
    TABLES_DIR,
)
from segmentacion.data import ensure_datasets, load_mall_real
from segmentacion.plots import (
    plot_k_selection,
    plot_mall_clusters,
    plot_metric_comparison,
    plot_pca_projection,
    plot_rfm_clusters,
)
from segmentacion.preprocessing import preprocess
from segmentacion.profiles import build_mall_profiles, build_rfm_profiles

logger = logging.getLogger("segmentacion")


@dataclass(frozen=True)
class OutputPaths:
    tables: Path
    figures: Path
    summary: Path


@dataclass
class DatasetResult:
    label: str
    k: int
    n_clients: int
    selection: pd.DataFrame
    comparison: pd.DataFrame
    profiles: pd.DataFrame
    assignments: pd.DataFrame
    best_k: int | None
    figures: list[Path] = field(default_factory=list)


def _prepare_outputs(output_dir: str | Path | None) -> OutputPaths:
    if output_dir is None:
        tables = TABLES_DIR
        figures = FIGURES_DIR
        summary = RESULTS_DIR / "resumen.md"
    else:
        base = Path(output_dir)
        tables = base / "tables"
        figures = base / "figures"
        summary = base / "resumen.md"

    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return OutputPaths(tables=tables, figures=figures, summary=summary)


def _save_table(frame: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.round(4).to_csv(path, index=index, encoding="utf-8")


def _eda_table(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Resumen descriptivo en español, incluyendo valores faltantes."""

    features = list(features)
    table = df[features].describe().T
    table = table.rename(
        columns={
            "count": "n",
            "mean": "media",
            "std": "desv._est.",
            "min": "mín.",
            "25%": "p25",
            "50%": "mediana",
            "75%": "p75",
            "max": "máx.",
        }
    )
    table["n"] = df[features].count().astype(int)
    table["faltantes"] = df[features].isna().sum().astype(int)
    return table.round(2)


def _markdown_table(frame: pd.DataFrame) -> str:
    """Tabla Markdown sin depender de ``tabulate``."""

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)) and np.isnan(value):
                text = "—"
            elif isinstance(value, (float, np.floating)):
                text = f"{float(value):.3f}".rstrip("0").rstrip(".")
            else:
                text = str(value)
            cells.append(text.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _log_comparison(label: str, comparison: pd.DataFrame) -> None:
    """Muestra en consola la comparación de algoritmos del dataset."""

    logger.info("%s: comparación de algoritmos", label)
    for _, row in comparison.iterrows():
        ari = "n/d" if np.isnan(row["ARI_vs_real"]) else f"{row['ARI_vs_real']:.3f}"
        logger.info(
            "  %-18s k=%d · silhouette=%.3f · DB=%.3f · ARI=%s · estabilidad=%.3f · ruido=%.1f%%",
            row["algoritmo"],
            int(row["k"]),
            row["silhouette"],
            row["davies_bouldin"],
            ari,
            row["estabilidad_ARI"],
            row["ruido_%"],
        )


def _summary_for(result: DatasetResult, seed: int, repeats: int) -> list[str]:
    kmeans_row = result.comparison.set_index("algoritmo").loc["K-Means"]
    ari = kmeans_row["ARI_vs_real"]
    ari_text = "No disponible (dataset sin etiquetas reales)" if np.isnan(ari) else f"{ari:.3f}"
    profile_view = result.profiles.reset_index()
    profile_columns = [
        column
        for column in (
            "cluster",
            "clientes",
            "Edad",
            "Ingreso anual (k$)",
            "Score de gasto",
            "% mujeres",
            "Recencia (días)",
            "Frecuencia",
            "Monetario (CUP)",
            "segmento",
        )
        if column in profile_view.columns
    ]

    lines = [
        f"## {result.label}",
        "",
        f"- Clientes analizados: **{result.n_clients}**",
        f"- Segmentos usados (k): **{result.k}**",
        f"- Mejor k por Silhouette: **{result.best_k}**",
        f"- Silhouette de K-Means: **{kmeans_row['silhouette']:.3f}**",
        f"- ARI frente a los segmentos reales: **{ari_text}**",
        f"- Semilla: `{seed}` · repeticiones de estabilidad: `{repeats}`",
        "",
        "### Comparación de algoritmos",
        "",
        _markdown_table(
            result.comparison[
                [
                    "algoritmo",
                    "k",
                    "silhouette",
                    "davies_bouldin",
                    "ARI_vs_real",
                    "estabilidad_ARI",
                    "ruido_%",
                ]
            ].round(3)
        ),
        "",
        "### Perfiles encontrados",
        "",
        _markdown_table(profile_view[profile_columns]),
        "",
        "### Estrategias sugeridas",
        "",
    ]

    for segment, strategy in zip(
        result.profiles["segmento"], result.profiles["estrategia"], strict=True
    ):
        lines.append(f"- **{segment}**: {strategy}")

    lines.append("")
    return lines


def write_summary(
    results: dict[str, DatasetResult],
    outputs: OutputPaths,
    *,
    seed: int,
    repeats: int,
) -> Path:
    """Genera un resumen legible en Markdown con los hallazgos principales."""

    lines = [
        "# Resumen del experimento de segmentación",
        "",
        f"Generado: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        (
            "El ARI solo se calcula cuando el dataset incluye la columna "
            "`true_segment`; en datos reales se muestra como no disponible."
        ),
        "",
    ]
    for result in results.values():
        lines.extend(_summary_for(result, seed, repeats))

    outputs.summary.parent.mkdir(parents=True, exist_ok=True)
    outputs.summary.write_text("\n".join(lines), encoding="utf-8")
    return outputs.summary


def _run_mall(
    df: pd.DataFrame,
    *,
    k: int,
    seed: int,
    repeats: int,
    outputs: OutputPaths,
    save_figures: bool,
) -> DatasetResult:
    label = "Mall Customers"
    started = time.perf_counter()
    logger.info("%s: %d clientes, k=%d", label, len(df), k)

    features = list(FEATURES_MALL)
    logger.info("%s: preprocesando %d variables...", label, len(features))
    X = preprocess(df, features, dataset_name=label)
    _save_table(_eda_table(df, features), outputs.tables / "mall_eda.csv", index=True)

    logger.info("%s: evaluando k de %d a %d...", label, K_RANGE[0], K_RANGE[-1])
    selection = evaluate_k(X, K_RANGE, seed=seed)
    _save_table(selection, outputs.tables / "mall_seleccion_k.csv")
    best_k = best_k_by_silhouette(selection)
    logger.info("%s: mejor k por Silhouette=%s", label, best_k)

    y_true = df["true_segment"].to_numpy() if "true_segment" in df.columns else None
    logger.info(
        "%s: comparando K-Means, Ward, GMM y DBSCAN (%d repeticiones)...",
        label,
        repeats,
    )
    comparison, labels_by_model = compare_algorithms(X, k, y_true, seed=seed, repeats=repeats)
    _save_table(comparison, outputs.tables / "mall_comparacion.csv")
    _log_comparison(label, comparison)

    kmeans_labels = labels_by_model["K-Means"]
    logger.info("%s: construyendo perfiles y asignaciones...", label)
    profiles = build_mall_profiles(df, kmeans_labels)
    _save_table(
        profiles,
        outputs.tables / "mall_perfiles_kmeans.csv",
        index=True,
    )

    segment_by_cluster = {
        int(cluster_id): name for cluster_id, name in profiles["segmento"].items()
    }
    assignments = df.copy()
    assignments["cluster"] = kmeans_labels
    assignments["segmento"] = pd.Series(kmeans_labels, index=df.index).map(segment_by_cluster)
    _save_table(assignments, outputs.tables / "mall_asignaciones.csv")

    figures: list[Path] = []
    if save_figures:
        logger.info("%s: generando figuras...", label)
        figures = [
            plot_k_selection(selection, label, k, outputs.figures / "mall_seleccion_k.png"),
            plot_metric_comparison(comparison, label, outputs.figures / "mall_comparacion.png"),
            plot_pca_projection(
                X,
                labels_by_model,
                label,
                outputs.figures / "mall_proyeccion_pca.png",
                seed=seed,
            ),
            plot_mall_clusters(
                df,
                kmeans_labels,
                segment_by_cluster,
                k,
                outputs.figures / "mall_kmeans_2d_3d.png",
            ),
        ]

    logger.info(
        "%s: listo en %.1f s · K-Means Silhouette=%.3f",
        label,
        time.perf_counter() - started,
        comparison.set_index("algoritmo").loc["K-Means", "silhouette"],
    )
    return DatasetResult(
        label=label,
        k=k,
        n_clients=len(df),
        selection=selection,
        comparison=comparison,
        profiles=profiles,
        assignments=assignments,
        best_k=best_k,
        figures=figures,
    )


def _run_rfm(
    df: pd.DataFrame,
    *,
    k: int,
    seed: int,
    repeats: int,
    outputs: OutputPaths,
    save_figures: bool,
) -> DatasetResult:
    label = "RFM negocio local"
    started = time.perf_counter()
    logger.info("%s: %d clientes, k=%d", label, len(df), k)

    features = list(FEATURES_RFM)
    logger.info("%s: preprocesando %d variables...", label, len(features))
    X = preprocess(df, features, log_columns=LOG_RFM, dataset_name=label)
    _save_table(_eda_table(df, features), outputs.tables / "rfm_eda.csv", index=True)

    logger.info("%s: evaluando k de %d a %d...", label, K_RANGE[0], K_RANGE[-1])
    selection = evaluate_k(X, K_RANGE, seed=seed)
    _save_table(selection, outputs.tables / "rfm_seleccion_k.csv")
    best_k = best_k_by_silhouette(selection)
    logger.info("%s: mejor k por Silhouette=%s", label, best_k)

    y_true = df["true_segment"].to_numpy() if "true_segment" in df.columns else None
    logger.info(
        "%s: comparando K-Means, Ward, GMM y DBSCAN (%d repeticiones)...",
        label,
        repeats,
    )
    comparison, labels_by_model = compare_algorithms(X, k, y_true, seed=seed, repeats=repeats)
    _save_table(comparison, outputs.tables / "rfm_comparacion.csv")
    _log_comparison(label, comparison)

    kmeans_labels = labels_by_model["K-Means"]
    logger.info("%s: construyendo perfiles y asignaciones...", label)
    profiles = build_rfm_profiles(df, kmeans_labels)
    _save_table(
        profiles,
        outputs.tables / "rfm_perfiles_kmeans.csv",
        index=True,
    )

    segment_by_cluster = {
        int(cluster_id): name for cluster_id, name in profiles["segmento"].items()
    }
    assignments = df.copy()
    assignments["cluster"] = kmeans_labels
    assignments["segmento"] = pd.Series(kmeans_labels, index=df.index).map(segment_by_cluster)
    _save_table(assignments, outputs.tables / "rfm_asignaciones.csv")

    figures: list[Path] = []
    if save_figures:
        logger.info("%s: generando figuras...", label)
        figures = [
            plot_k_selection(selection, label, k, outputs.figures / "rfm_seleccion_k.png"),
            plot_metric_comparison(comparison, label, outputs.figures / "rfm_comparacion.png"),
            plot_pca_projection(
                X,
                labels_by_model,
                label,
                outputs.figures / "rfm_proyeccion_pca.png",
                seed=seed,
            ),
            plot_rfm_clusters(
                df,
                kmeans_labels,
                segment_by_cluster,
                outputs.figures / "rfm_kmeans.png",
            ),
        ]

    logger.info(
        "%s: listo en %.1f s · K-Means Silhouette=%.3f",
        label,
        time.perf_counter() - started,
        comparison.set_index("algoritmo").loc["K-Means", "silhouette"],
    )
    return DatasetResult(
        label=label,
        k=k,
        n_clients=len(df),
        selection=selection,
        comparison=comparison,
        profiles=profiles,
        assignments=assignments,
        best_k=best_k,
        figures=figures,
    )


def run_experiment(
    *,
    datasets: str = "both",
    mall_csv: str | Path | None = None,
    seed: int = SEED,
    k_mall: int = K_TARGET_MALL,
    k_rfm: int = K_TARGET_RFM,
    repeats: int = N_REPEATS,
    output_dir: str | Path | None = None,
    data_dir: str | Path = DATA_DIR,
    save_figures: bool = True,
    generate_missing: bool = True,
) -> dict[str, DatasetResult]:
    """Ejecuta uno o ambos casos y devuelve los resultados en memoria."""

    if datasets not in {"both", "mall", "rfm"}:
        raise ValueError("datasets debe ser 'both', 'mall' o 'rfm'.")
    if k_mall < 2 or k_rfm < 2:
        raise ValueError("Los valores de k deben ser al menos 2.")
    if repeats < 2:
        raise ValueError("repeats debe ser al menos 2 para medir estabilidad.")

    started = time.perf_counter()
    logger.info(
        "Experimento: datasets=%s · semilla=%d · k_mall=%d · k_rfm=%d · repeticiones=%d",
        datasets,
        seed,
        k_mall,
        k_rfm,
        repeats,
    )

    outputs = _prepare_outputs(output_dir)
    data_path = Path(data_dir)
    needs_rfm = datasets in {"both", "rfm"}
    needs_synthetic_mall = datasets in {"both", "mall"} and mall_csv is None

    if generate_missing and (needs_rfm or needs_synthetic_mall):
        logger.info("Datos: comprobando los CSV de entrada...")
        ensure_datasets(
            data_path,
            seed=seed,
            include_mall=needs_synthetic_mall,
            include_rfm=needs_rfm,
        )

    results: dict[str, DatasetResult] = {}

    if datasets in {"both", "mall"}:
        if mall_csv is not None:
            mall_df = load_mall_real(mall_csv)
            logger.info("Mall: usando dataset real %s", mall_csv)
        else:
            mall_path = data_path / "mall_synthetic.csv"
            if not mall_path.exists():
                raise FileNotFoundError(
                    f"No existe {mall_path}. Ejecuta data_gen.py o usa --mall-csv."
                )
            mall_df = pd.read_csv(mall_path, encoding="utf-8")
        results["mall"] = _run_mall(
            mall_df,
            k=k_mall,
            seed=seed,
            repeats=repeats,
            outputs=outputs,
            save_figures=save_figures,
        )

    if needs_rfm:
        rfm_path = data_path / "rfm_local.csv"
        if not rfm_path.exists():
            raise FileNotFoundError(
                f"No existe {rfm_path}. Ejecuta data_gen.py o permite la generación automática."
            )
        rfm_df = pd.read_csv(rfm_path, encoding="utf-8")
        results["rfm"] = _run_rfm(
            rfm_df,
            k=k_rfm,
            seed=seed,
            repeats=repeats,
            outputs=outputs,
            save_figures=save_figures,
        )

    logger.info("Resumen: escribiendo informe Markdown...")
    summary = write_summary(results, outputs, seed=seed, repeats=repeats)
    logger.info(
        "Experimento completado en %.1f s. Resumen: %s",
        time.perf_counter() - started,
        summary,
    )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segmentación de clientes con K-Means y comparación de algoritmos.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--datasets",
        choices=("both", "mall", "rfm"),
        default="both",
        help="Caso(s) de estudio a ejecutar.",
    )
    parser.add_argument(
        "--mall-csv",
        type=Path,
        default=None,
        help="CSV real de Kaggle; si se indica, sustituye al mall sintético.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Semilla aleatoria.")
    parser.add_argument(
        "--k-mall",
        type=int,
        default=K_TARGET_MALL,
        help="Número de segmentos para el mall.",
    )
    parser.add_argument(
        "--k-rfm",
        type=int,
        default=K_TARGET_RFM,
        help="Número de segmentos para RFM.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=N_REPEATS,
        help="Ejecuciones por algoritmo para medir estabilidad.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Carpeta de salida; por defecto results/.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Genera solo tablas, sin PNG.",
    )
    parser.add_argument(
        "--no-generar",
        action="store_true",
        help="No crea datasets que falten; falla si no existen.",
    )
    parser.add_argument("--quiet", action="store_true", help="Muestra solo errores.")
    parser.add_argument("--version", action="version", version="segmentacion-clientes 1.0.0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.ERROR if args.quiet else logging.INFO,
        format="%(message)s",
        force=True,
    )

    try:
        run_experiment(
            datasets=args.datasets,
            mall_csv=args.mall_csv,
            seed=args.seed,
            k_mall=args.k_mall,
            k_rfm=args.k_rfm,
            repeats=args.repeats,
            output_dir=args.output_dir,
            save_figures=not args.no_figures,
            generate_missing=not args.no_generar,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Error: %s", exc)
        return 2

    return 0
