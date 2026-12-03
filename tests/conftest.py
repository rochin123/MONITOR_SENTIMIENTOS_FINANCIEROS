"""Configuración compartida por las pruebas.

Las pruebas están diseñadas para ejecutarse SIN internet:

* El RSS se simula con un XML local (``tests/fixtures/sample_rss.xml``).
* Los precios se simulan con un ``downloader`` falso.
* El sentimiento usa el motor de léxico, que no descarga modelos.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def sample_rss_xml() -> bytes:
    """XML de ejemplo con tres noticias (una repetida con parámetros utm)."""
    return (FIXTURES_DIR / "sample_rss.xml").read_bytes()


@pytest.fixture()
def sample_news_frame():
    """DataFrame mínimo con noticias ya etiquetadas para probar agregaciones."""
    import pandas as pd

    return pd.DataFrame(
        {
            "news_id": ["a", "b", "c", "d", "e"],
            "title": [
                "La bolsa sube con fuerza",
                "Inflación preocupa a los mercados",
                "El peso se mantiene estable",
                "Crisis en el sector energético",
                "Nuevas inversiones llegan al país",
            ],
            "published_at": pd.to_datetime(
                [
                    "2026-11-02T15:00:00Z",
                    "2026-11-02T18:30:00Z",
                    "2026-11-03T14:00:00Z",
                    "2026-11-04T23:00:00Z",
                    "2026-11-05T16:00:00Z",
                ],
                utc=True,
            ),
            "label": ["positive", "negative", "neutral", "negative", "positive"],
            "confidence": [0.9, 0.8, 0.6, 0.85, 0.7],
            "prob_positive": [0.9, 0.1, 0.2, 0.05, 0.7],
            "prob_negative": [0.05, 0.8, 0.2, 0.85, 0.1],
            "prob_neutral": [0.05, 0.1, 0.6, 0.1, 0.2],
            "categories": ["Mercados", "Economía", "Mercados", "Economía", "Empresas"],
        }
    )
