"""Pruebas de datos bursátiles con un descargador falso (sin internet)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.market_data import (
    MarketDataError,
    MarketDataProvider,
    compute_returns,
    market_summary,
    max_drawdown_pct,
)


def make_prices(start: str = "2026-10-01", periods: int = 30) -> pd.DataFrame:
    """Serie de precios sintética con fechas hábiles."""
    dates = pd.bdate_range(start, periods=periods)
    close = np.linspace(100, 120, periods) + np.sin(np.arange(periods)) * 2
    return pd.DataFrame(
        {
            "date": dates,
            "open": close - 1,
            "high": close + 1,
            "low": close - 2,
            "close": close,
            "adj_close": close,
            "volume": np.full(periods, 1_000_000),
        }
    )


class FakeDownloader:
    def __init__(self, frame: pd.DataFrame | None = None):
        self.frame = frame if frame is not None else make_prices()
        self.calls = 0

    def __call__(self, ticker: str, period: str) -> pd.DataFrame:
        self.calls += 1
        return self.frame.copy()


def test_fetch_descarga_y_guarda_cache(tmp_path):
    downloader = FakeDownloader()
    provider = MarketDataProvider(cache_dir=tmp_path, downloader=downloader)

    first = provider.fetch("IPC México", period="1y")
    assert len(first) == 30
    assert downloader.calls == 1
    assert provider.last_source == "descarga"
    csv_path, meta_path = provider.cache_paths("^MXX", "1y")
    assert csv_path.exists() and meta_path.exists()

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["ticker"] == "^MXX"
    assert metadata["rows"] == 30

    second = provider.fetch("IPC México", period="1y")
    assert downloader.calls == 1  # usó caché
    assert provider.last_source == "caché"
    assert len(second) == 30


def test_fetch_force_refresh_ignora_cache(tmp_path):
    downloader = FakeDownloader()
    provider = MarketDataProvider(cache_dir=tmp_path, downloader=downloader)
    provider.fetch("S&P 500", period="1y")
    provider.fetch("S&P 500", period="1y", force_refresh=True)
    assert downloader.calls == 2


def test_fetch_usa_cache_si_falla_la_descarga(tmp_path):
    provider = MarketDataProvider(cache_dir=tmp_path, downloader=FakeDownloader(), ttl_hours=0)
    provider.fetch("IPC México", period="1y")

    def broken(_ticker, _period):
        raise MarketDataError("sin conexión")

    provider._downloader = broken
    result = provider.fetch("IPC México", period="1y")
    assert len(result) == 30
    assert "caché" in provider.last_source


def test_fetch_sin_cache_ni_red_lanza_error(tmp_path):
    def broken(_ticker, _period):
        raise MarketDataError("sin conexión")

    provider = MarketDataProvider(cache_dir=tmp_path, downloader=broken)
    with pytest.raises(MarketDataError):
        provider.fetch("IPC México", period="1y")


def test_compute_returns_calcula_porcentajes():
    prices = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04"]),
            "close": [100.0, 110.0, 99.0],
        }
    )
    result = compute_returns(prices)
    assert np.isnan(result.loc[0, "daily_return_pct"])
    assert result.loc[1, "daily_return_pct"] == pytest.approx(10.0)
    assert result.loc[2, "daily_return_pct"] == pytest.approx(-10.0)
    assert result.loc[2, "cumulative_return_pct"] == pytest.approx(-1.0)


def test_compute_returns_valida_precios():
    prices = pd.DataFrame({"date": ["2026-11-02"], "close": [0.0]})
    with pytest.raises(ValueError):
        compute_returns(prices)
    with pytest.raises(KeyError):
        compute_returns(pd.DataFrame({"date": ["2026-11-02"], "precio": [10]}))


def test_market_summary_y_drawdown():
    prices = compute_returns(make_prices(periods=60))
    summary = market_summary(prices)
    assert summary is not None
    assert summary.observations == 60
    assert summary.last_close > 0
    assert summary.max_drawdown_pct <= 0
    assert max_drawdown_pct(prices) == summary.max_drawdown_pct


def test_fetch_indice_desconocido(tmp_path):
    provider = MarketDataProvider(cache_dir=tmp_path, downloader=FakeDownloader())
    with pytest.raises(ValueError):
        provider.fetch("Nasdaq", period="1y")
