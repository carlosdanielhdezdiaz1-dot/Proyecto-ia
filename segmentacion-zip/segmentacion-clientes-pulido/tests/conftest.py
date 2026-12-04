"""Configuración común de las pruebas."""

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from segmentacion.data import generate_mall, generate_rfm  # noqa: E402


@pytest.fixture(scope="session")
def mall_df():
    return generate_mall(n=200, seed=42)


@pytest.fixture(scope="session")
def rfm_df():
    return generate_rfm(n=400, seed=42)
