"""Pruebas de configuración: rutas, fuentes y tickers verificados."""

from __future__ import annotations

from pathlib import Path

from config import settings


def test_fuente_rss_es_la_verificada():
    assert settings.RSS_FEEDS["Expansión México"] == "https://expansion.mx/rss"


def test_indices_verificados():
    assert settings.MARKET_INDICES["S&P 500"] == "^GSPC"
    assert settings.MARKET_INDICES["IPC México"] == "^MXX"


def test_rutas_de_salida_por_ticker():
    assert settings.analysis_dataset_path("^MXX").name == "analysis_dataset_MXX.csv"
    assert settings.daily_sentiment_path("^GSPC").name == "daily_sentiment_GSPC.csv"
    assert settings.market_prices_path("^GSPC").name == "market_prices_GSPC.csv"


def test_directorios_se_crean():
    assert settings.DATA_DIR.exists()
    assert settings.RAW_DIR.exists()
    assert settings.PROCESSED_DIR.exists()


def test_modelo_por_defecto_es_espanol():
    model = settings.SENTIMENT_MODELS[settings.DEFAULT_SENTIMENT_MODEL]
    assert model["language"] == "es"
    assert model["id"] == "bardsai/finance-sentiment-es-base"


def test_labels():
    assert set(settings.SENTIMENT_LABELS) == {"positive", "neutral", "negative"}
    assert settings.SENTIMENT_LABELS_ES["positive"] == "Positiva"
