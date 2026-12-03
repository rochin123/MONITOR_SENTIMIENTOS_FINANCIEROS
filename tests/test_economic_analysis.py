"""Pruebas del análisis estadístico (correlaciones, regresión y rezagos)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.economic_analysis import (
    AnalysisError,
    lagged_correlations,
    linear_regression,
    pearson_correlation,
    run_full_analysis,
    spearman_correlation,
)


def test_pearson_correlacion_perfecta():
    x = np.arange(20, dtype=float)
    y = 2 * x + 1
    result = pearson_correlation(x, y, min_observations=10)
    assert result.valid
    assert result.coefficient == pytest.approx(1.0, abs=1e-9)
    assert result.significant
    assert result.ci_low <= 1.0 <= result.ci_high
    assert "positiva" in result.interpretation


def test_pearson_correlacion_negativa():
    x = np.arange(20, dtype=float)
    y = -3 * x + 5
    result = pearson_correlation(x, y, min_observations=10)
    assert result.coefficient == pytest.approx(-1.0, abs=1e-9)
    assert "negativa" in result.interpretation


def test_correlacion_insuficientes_observaciones():
    result = pearson_correlation([1, 2, 3], [2, 4, 6], min_observations=10)
    assert not result.valid
    assert np.isnan(result.coefficient)
    assert "Insuficientes" in result.interpretation


def test_correlacion_serie_constante():
    result = spearman_correlation([1] * 15, list(range(15)), min_observations=10)
    assert not result.valid
    assert "constante" in result.interpretation


def test_spearman_detecta_relacion_monotona_no_lineal():
    x = np.arange(1, 31, dtype=float)
    y = x ** 3  # monótona pero no lineal
    result = spearman_correlation(x, y)
    assert result.valid
    assert result.coefficient == pytest.approx(1.0, abs=1e-9)


def test_regresion_lineal_recupera_pendiente():
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, 100)
    y = 3.5 * x + 10 + rng.normal(0, 0.01, 100)
    data = pd.DataFrame({"sentiment_index": x, "daily_return_pct": y})

    result = linear_regression(data)
    assert result.valid
    assert result.slope == pytest.approx(3.5, abs=0.01)
    assert result.intercept == pytest.approx(10, abs=0.01)
    assert result.r_squared > 0.99
    assert result.slope_p_value < 0.05
    assert "R²" in result.interpretation


def test_regresion_pocos_datos():
    data = pd.DataFrame({"sentiment_index": [0.1, -0.2], "daily_return_pct": [1.0, -1.0]})
    result = linear_regression(data)
    assert not result.valid
    assert "suficientes observaciones" in result.interpretation


def test_regresion_columnas_faltantes():
    with pytest.raises(AnalysisError):
        linear_regression(pd.DataFrame({"otra": [1, 2, 3]}))


def test_regresion_con_errores_robustos():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 50)
    y = 0.5 * x + rng.normal(0, 1, 50)
    data = pd.DataFrame({"sentiment_index": x, "daily_return_pct": y})
    result = linear_regression(data, robust_hac=True)
    assert result.valid
    assert result.slope == pytest.approx(0.5, abs=0.5)


def test_rezagos_detectan_relacion_desplazada():
    sentiment = np.array([1, 1, 1, -1, -1, -1] * 6, dtype=float)
    # El rendimiento de hoy copia el sentimiento de ayer; por lo tanto, el
    # sentimiento de hoy debería correlacionar perfectamente con el
    # rendimiento de mañana (rezago 1).
    future_return = pd.Series(sentiment).shift(1) * 5
    data = pd.DataFrame({"sentiment_index": sentiment, "daily_return_pct": future_return})

    lags = lagged_correlations(data, max_lag=3, min_observations=10, method="spearman")
    assert len(lags) == 4
    lag0 = lags[0]
    lag1 = lags[1]
    assert lag1.coefficient == pytest.approx(1.0, abs=1e-9)
    assert abs(lag0.coefficient) < abs(lag1.coefficient)


def test_rezagos_pocos_datos():
    data = pd.DataFrame(
        {"sentiment_index": [0.1, 0.2, 0.3], "daily_return_pct": [1.0, 2.0, 3.0]}
    )
    lags = lagged_correlations(data, max_lag=2, min_observations=10)
    assert all(not lag.significant for lag in lags)
    assert all(lag.n <= 3 for lag in lags)


def test_rezago_invalido():
    data = pd.DataFrame({"sentiment_index": [0.1], "daily_return_pct": [1.0]})
    with pytest.raises(ValueError):
        lagged_correlations(data, method="kendall")


def test_run_full_analysis_genera_reporte():
    rng = np.random.default_rng(11)
    n = 40
    sentiment = rng.uniform(-1, 1, n)
    returns = 0.4 * sentiment + rng.normal(0, 1, n)
    data = pd.DataFrame(
        {
            "date": pd.bdate_range("2026-09-01", periods=n),
            "sentiment_index": sentiment,
            "daily_return_pct": returns,
        }
    )
    report = run_full_analysis(data, max_lag=3)

    assert report.valid
    assert report.n_observations == n
    assert report.pearson.valid and report.spearman.valid
    assert report.regression.valid
    assert len(report.lags) == 4
    assert any("causalidad" in note for note in report.notes)
    assert report.start_date == data["date"].min()


def test_run_full_analysis_dataset_vacio():
    with pytest.raises(AnalysisError):
        run_full_analysis(pd.DataFrame())
