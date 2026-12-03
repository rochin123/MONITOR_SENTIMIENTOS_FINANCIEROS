"""Pruebas del cruce temporal entre noticias y mercado."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_processor import (
    DataProcessingError,
    assign_trading_days,
    build_analysis_dataset,
    coverage_report,
    filter_by_date,
)
from src.market_data import compute_returns


def make_market(periods: int = 20) -> pd.DataFrame:
    dates = pd.bdate_range("2026-11-02", periods=periods)
    close = np.linspace(100, 120, periods)
    prices = pd.DataFrame(
        {
            "date": dates,
            "close": close,
            "ticker": "^MXX",
            "index_name": "IPC México",
        }
    )
    return compute_returns(prices)


def make_news(dates: list[str], labels: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "news_id": [f"id-{i}" for i in range(len(dates))],
            "title": [f"Noticia {i}" for i in range(len(dates))],
            "description": "",
            "url": [f"https://expansion.mx/nota/{i}" for i in range(len(dates))],
            "canonical_url": [f"https://expansion.mx/nota/{i}" for i in range(len(dates))],
            "published_at": pd.to_datetime(dates, utc=True),
            "feed": "Expansión México",
            "categories": "Economía",
            "label": labels,
            "confidence": [0.8] * len(dates),
            "prob_positive": [0.7] * len(dates),
            "prob_negative": [0.2] * len(dates),
            "prob_neutral": [0.1] * len(dates),
        }
    )


def test_assign_trading_days_antes_y_despues_del_cierre():
    market = make_market(10)
    news = make_news(
        [
            "2026-11-02T15:00:00Z",  # 09:00 en CDMX: antes del cierre
            "2026-11-02T23:00:00Z",  # 17:00 en CDMX: después del cierre
            "2026-11-07T15:00:00Z",  # sábado
        ],
        ["positive", "negative", "neutral"],
    )
    result = assign_trading_days(news, market["date"], "^MXX")

    assert result.loc[0, "trading_date"] == pd.Timestamp("2026-11-02")
    assert result.loc[1, "trading_date"] == pd.Timestamp("2026-11-03")
    assert result.loc[2, "trading_date"] == pd.Timestamp("2026-11-09")
    assert result.loc[0, "publication_hour"] == 9


def test_assign_trading_days_fuera_del_rango():
    market = make_market(3)
    news = make_news(["2026-12-31T15:00:00Z"], ["neutral"])
    result = assign_trading_days(news, market["date"], "^MXX")
    assert pd.isna(result.iloc[0]["trading_date"])


def test_build_analysis_dataset_une_por_dia():
    market = make_market(20)
    dates = [day.strftime("%Y-%m-%dT15:00:00Z") for day in market["date"]]
    labels = ["positive", "negative", "neutral", "positive"] * 5
    news = make_news(dates, labels)

    dataset, daily = build_analysis_dataset(news, market, ticker="^MXX")

    assert len(daily) == 20
    # El primer día no tiene rendimiento (no hay cierre anterior), así que el
    # dataset de análisis conserva 19 observaciones.
    assert len(dataset) == 19
    assert {"date", "sentiment_index", "daily_return_pct", "n_news"}.issubset(dataset.columns)
    assert dataset["daily_return_pct"].notna().all()
    assert dataset["sentiment_index"].between(-1, 1).all()
    # El orden debe ser cronológico
    assert dataset["date"].is_monotonic_increasing


def test_build_dataset_sin_noticias_falla():
    market = make_market(5)
    with pytest.raises(DataProcessingError):
        build_analysis_dataset(pd.DataFrame(), market)


def test_build_dataset_requiere_rendimientos():
    market = make_market(5).drop(columns=["daily_return_pct"])
    news = make_news(["2026-11-02T15:00:00Z"], ["positive"])
    with pytest.raises(DataProcessingError):
        build_analysis_dataset(news, market)


def test_coverage_report():
    market = make_market(10)
    dates = [day.strftime("%Y-%m-%dT15:00:00Z") for day in market["date"]]
    news = make_news(dates, ["positive"] * 10)
    dataset, daily = build_analysis_dataset(news, market, ticker="^MXX")
    news_with_days = assign_trading_days(news, market["date"], "^MXX")

    report = coverage_report(news_with_days, daily, dataset, market)
    assert report["n_news"] == 10
    assert report["n_news_assigned"] == 10
    assert report["n_days_matched"] == 9
    assert report["match_rate_pct"] == 90.0


def test_filter_by_date():
    frame = pd.DataFrame({"date": pd.to_datetime(["2026-11-01", "2026-11-10", "2026-11-20"])})
    filtered = filter_by_date(frame, "2026-11-05", "2026-11-15")
    assert len(filtered) == 1
    assert filtered.iloc[0]["date"] == pd.Timestamp("2026-11-10")
