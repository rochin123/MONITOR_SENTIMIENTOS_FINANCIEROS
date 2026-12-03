"""Pruebas de las gráficas: siempre deben devolver una figura válida."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from src import visualizations as viz
from src.economic_analysis import lagged_correlations


@pytest.fixture()
def market_data():
    dates = pd.bdate_range("2026-10-01", periods=30)
    return pd.DataFrame(
        {
            "date": dates,
            "close": range(100, 130),
            "daily_return_pct": [0.5] * 30,
            "rolling_volatility_pct": [12.0] * 30,
        }
    )


@pytest.fixture()
def daily_data():
    dates = pd.bdate_range("2026-10-01", periods=10)
    return pd.DataFrame(
        {
            "date": dates,
            "n_news": [3] * 10,
            "n_positive": [1] * 10,
            "n_negative": [1] * 10,
            "n_neutral": [1] * 10,
            "sentiment_index": [0.2] * 10,
            "mean_confidence": [0.8] * 10,
        }
    )


def test_figuras_con_datos(sample_news_frame, daily_data, market_data):
    dataset = daily_data.merge(market_data, on="date")
    figures = [
        viz.sentiment_distribution_figure(sample_news_frame),
        viz.sentiment_evolution_figure(daily_data),
        viz.market_performance_figure(market_data, "IPC México"),
        viz.sentiment_vs_market_figure(dataset, "IPC México"),
        viz.scatter_regression_figure(dataset),
        viz.confidence_histogram_figure(sample_news_frame),
        viz.category_sentiment_figure(sample_news_frame),
        viz.rolling_volatility_figure(market_data),
    ]
    for figure in figures:
        assert isinstance(figure, go.Figure)
        assert len(figure.data) >= 1


def test_figuras_con_datos_vacios():
    empty_news = pd.DataFrame(columns=["label", "confidence", "categories"])
    empty_market = pd.DataFrame(columns=["date", "close"])
    figures = [
        viz.sentiment_distribution_figure(empty_news),
        viz.sentiment_evolution_figure(pd.DataFrame()),
        viz.market_performance_figure(empty_market),
        viz.sentiment_vs_market_figure(pd.DataFrame()),
        viz.scatter_regression_figure(pd.DataFrame()),
        viz.confidence_histogram_figure(empty_news),
        viz.category_sentiment_figure(empty_news),
        viz.lag_correlation_figure([]),
    ]
    for figure in figures:
        assert isinstance(figure, go.Figure)
        assert len(figure.layout.annotations) == 1


def test_lag_figure_con_resultados():
    data = pd.DataFrame(
        {
            "sentiment_index": [0.1, -0.2, 0.3, 0.4, -0.5, 0.2, 0.1, 0.0, 0.3, -0.1],
            "daily_return_pct": [1.0, -2.0, 0.5, 1.2, -0.8, 0.3, 0.0, -0.4, 1.1, -0.2],
        }
    )
    lags = lagged_correlations(data, max_lag=2, min_observations=5)
    figure = viz.lag_correlation_figure(lags)
    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 1
