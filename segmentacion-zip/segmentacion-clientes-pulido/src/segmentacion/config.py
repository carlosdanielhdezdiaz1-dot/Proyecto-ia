"""Parámetros compartidos por todo el proyecto.

Concentrar aquí las rutas, la semilla y los umbrales evita que cada script
tenga "números mágicos" distintos. Si quieres reproducir otro escenario,
cambia estos valores (o usa las opciones de línea de comandos).
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Rutas
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# --------------------------------------------------------------------------- #
# Reproducibilidad y tamaño de los experimentos
# --------------------------------------------------------------------------- #
SEED = 42
N_CUSTOMERS_MALL = 200
N_CUSTOMERS_RFM = 400
K_RANGE = tuple(range(2, 11))
K_TARGET_MALL = 5
K_TARGET_RFM = 4
N_REPEATS = 20

# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
FEATURES_MALL = ("Age", "Annual Income (k$)", "Spending Score (1-100)")
FEATURES_RFM = ("Recency", "Frequency", "Monetary")
LOG_RFM = ("Recency", "Frequency", "Monetary")

# Umbrales de negocio para poner nombre a los segmentos RFM. Están en días y
# en número de compras; son deliberadamente simples para que se puedan explicar.
RFM_RECENT_DAYS = 30
RFM_AT_RISK_DAYS = 60
RFM_LOST_DAYS = 180
RFM_LOYAL_FREQUENCY = 8

# --------------------------------------------------------------------------- #
# Búsqueda de DBSCAN
# --------------------------------------------------------------------------- #
DBSCAN_EPS = tuple(round(0.20 + 0.05 * i, 2) for i in range(21))
DBSCAN_MIN_SAMPLES = (3, 5, 8)
MAX_DBSCAN_NOISE = 0.25

# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #
FIGURE_DPI = 150
FIGURE_RC = {
    "figure.dpi": 120,
    "savefig.dpi": FIGURE_DPI,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
}
