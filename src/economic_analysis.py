"""Análisis estadístico de la relación entre sentimiento y mercado.

Se calculan:

* Correlación de Pearson (relación lineal).
* Correlación de Spearman (relación monótona, más robusta a valores extremos).
* Regresión lineal simple: rendimiento ~ sentimiento.
* Correlaciones con rezagos (0 a N días) para explorar si el sentimiento
  antecede al movimiento del índice.

**Advertencia metodológica:** una correlación (aunque sea significativa) NO
demuestra causalidad. Puede haber variables omitidas, coincidencia temporal
o causalidad inversa (el mercado también genera noticias). El código incluye
esta advertencia en cada interpretación para que no se pierda en el camino.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from config import settings

logger = logging.getLogger(__name__)


class AnalysisError(RuntimeError):
    """Error controlado del análisis estadístico."""


# ---------------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------------
def _clean_pair(x: Iterable[float], y: Iterable[float]) -> pd.DataFrame:
    """Convierte dos series en un DataFrame sin NaN ni infinitos."""
    pair = pd.DataFrame({"x": pd.Series(x).astype(float), "y": pd.Series(y).astype(float)})
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    return pair.reset_index(drop=True)


def _strength_label(coefficient: float) -> str:
    """Traduce la magnitud de |r| a una etiqueta en español."""
    magnitude = abs(coefficient)
    if magnitude < 0.1:
        return "prácticamente nula"
    if magnitude < 0.3:
        return "débil"
    if magnitude < 0.5:
        return "moderada"
    if magnitude < 0.7:
        return "fuerte"
    return "muy fuerte"


def _direction_label(coefficient: float) -> str:
    if coefficient > 0:
        return "positiva"
    if coefficient < 0:
        return "negativa"
    return "nula"


def _fisher_ci(r: float, n: int, alpha: float = settings.ALPHA) -> tuple[float, float]:
    """Intervalo de confianza aproximado para Pearson (transformación z de Fisher)."""
    if n <= 3:
        return float("nan"), float("nan")
    if abs(r) >= 1:
        # La transformación z no está definida en ±1: el intervalo colapsa.
        return r, r
    z = math.atanh(r)
    standard_error = 1 / math.sqrt(n - 3)
    critical = stats.norm.ppf(1 - alpha / 2)
    return math.tanh(z - critical * standard_error), math.tanh(z + critical * standard_error)


@dataclass
class CorrelationResult:
    """Resultado de una correlación (Pearson o Spearman)."""

    method: str
    n: int = 0
    coefficient: float = float("nan")
    p_value: float = float("nan")
    ci_low: float | None = None
    ci_high: float | None = None
    significant: bool = False
    interpretation: str = ""

    @property
    def valid(self) -> bool:
        return self.n > 0 and not math.isnan(self.coefficient)

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "n": self.n,
            "coefficient": self.coefficient,
            "p_value": self.p_value,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "significant": self.significant,
        }


@dataclass
class RegressionResult:
    """Resultado de la regresión lineal simple."""

    dependent: str
    independent: str
    n: int = 0
    slope: float = float("nan")
    intercept: float = float("nan")
    std_error: float = float("nan")
    slope_p_value: float = float("nan")
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    r_squared: float = float("nan")
    adj_r_squared: float = float("nan")
    f_p_value: float = float("nan")
    durbin_watson: float = float("nan")
    interpretation: str = ""
    valid: bool = False

    def as_dict(self) -> dict:
        return {
            "dependent": self.dependent,
            "independent": self.independent,
            "n": self.n,
            "slope": self.slope,
            "intercept": self.intercept,
            "std_error": self.std_error,
            "slope_p_value": self.slope_p_value,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "r_squared": self.r_squared,
            "adj_r_squared": self.adj_r_squared,
            "f_p_value": self.f_p_value,
            "durbin_watson": self.durbin_watson,
        }


@dataclass
class LagCorrelation:
    """Correlación entre el sentimiento de hoy y el rendimiento de t+k."""

    lag: int
    method: str
    n: int
    coefficient: float = float("nan")
    p_value: float = float("nan")
    significant: bool = False
    interpretation: str = ""

    def as_dict(self) -> dict:
        return {
            "lag": self.lag,
            "method": self.method,
            "n": self.n,
            "coefficient": self.coefficient,
            "p_value": self.p_value,
            "significant": self.significant,
        }


@dataclass
class AnalysisReport:
    """Conjunto completo de resultados para el dashboard."""

    n_observations: int
    start_date: pd.Timestamp | None
    end_date: pd.Timestamp | None
    pearson: CorrelationResult
    spearman: CorrelationResult
    regression: RegressionResult
    lags: list[LagCorrelation] = field(default_factory=list)
    sentiment_mean: float = float("nan")
    sentiment_std: float = float("nan")
    return_mean: float = float("nan")
    return_std: float = float("nan")
    notes: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.n_observations >= settings.MIN_OBSERVATIONS

    def as_dict(self) -> dict:
        return {
            "n_observations": self.n_observations,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "sentiment_mean": self.sentiment_mean,
            "sentiment_std": self.sentiment_std,
            "return_mean": self.return_mean,
            "return_std": self.return_std,
            "pearson": self.pearson.as_dict(),
            "spearman": self.spearman.as_dict(),
            "regression": self.regression.as_dict(),
            "lags": [lag.as_dict() for lag in self.lags],
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Correlaciones
# ---------------------------------------------------------------------------
def pearson_correlation(
    x: Iterable[float],
    y: Iterable[float],
    min_observations: int = settings.MIN_OBSERVATIONS,
    alpha: float = settings.ALPHA,
) -> CorrelationResult:
    """Correlación de Pearson con p-value e intervalo de confianza.

    Mide el grado de relación **lineal** entre dos variables. El coeficiente
    va de -1 a +1.
    """
    pair = _clean_pair(x, y)
    n = len(pair)
    if n < min_observations:
        return CorrelationResult(
            method="Pearson",
            n=n,
            interpretation=(
                f"Insuficientes observaciones para Pearson (n={n}; "
                f"mínimo={min_observations})."
            ),
        )
    if pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return CorrelationResult(
            method="Pearson",
            n=n,
            interpretation="Alguna de las series es constante: la correlación no está definida.",
        )

    coefficient, p_value = stats.pearsonr(pair["x"], pair["y"])
    ci_low, ci_high = _fisher_ci(float(coefficient), n, alpha)
    significant = bool(p_value < alpha)
    interpretation = (
        f"Correlación de Pearson {_direction_label(coefficient)} "
        f"{_strength_label(coefficient)} (r={coefficient:.3f}; p={p_value:.3f}; n={n}). "
        + ("Es estadísticamente significativa al 5%." if significant
           else "No es estadísticamente significativa al 5%.")
    )
    return CorrelationResult(
        method="Pearson",
        n=n,
        coefficient=round(float(coefficient), 4),
        p_value=round(float(p_value), 4),
        ci_low=round(float(ci_low), 4) if not math.isnan(ci_low) else None,
        ci_high=round(float(ci_high), 4) if not math.isnan(ci_high) else None,
        significant=significant,
        interpretation=interpretation,
    )


def spearman_correlation(
    x: Iterable[float],
    y: Iterable[float],
    min_observations: int = settings.MIN_OBSERVATIONS,
    alpha: float = settings.ALPHA,
) -> CorrelationResult:
    """Correlación de Spearman (basada en rangos).

    No supone linealidad y es menos sensible a valores atípicos. Es la
    alternativa recomendada cuando el sentimiento tiene muchos días en 0 o ±1.
    """
    pair = _clean_pair(x, y)
    n = len(pair)
    if n < min_observations:
        return CorrelationResult(
            method="Spearman",
            n=n,
            interpretation=(
                f"Insuficientes observaciones para Spearman (n={n}; "
                f"mínimo={min_observations})."
            ),
        )
    if pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return CorrelationResult(
            method="Spearman",
            n=n,
            interpretation="Alguna de las series es constante: la correlación no está definida.",
        )

    coefficient, p_value = stats.spearmanr(pair["x"], pair["y"])
    significant = bool(p_value < alpha)
    interpretation = (
        f"Correlación de Spearman {_direction_label(coefficient)} "
        f"{_strength_label(coefficient)} (ρ={coefficient:.3f}; p={p_value:.3f}; n={n}). "
        + ("Es estadísticamente significativa al 5%." if significant
           else "No es estadísticamente significativa al 5%.")
    )
    return CorrelationResult(
        method="Spearman",
        n=n,
        coefficient=round(float(coefficient), 4),
        p_value=round(float(p_value), 4),
        significant=significant,
        interpretation=interpretation,
    )


# ---------------------------------------------------------------------------
# Regresión lineal
# ---------------------------------------------------------------------------
def linear_regression(
    data: pd.DataFrame,
    dependent: str = "daily_return_pct",
    independent: str = "sentiment_index",
    min_observations: int = settings.MIN_OBSERVATIONS,
    robust_hac: bool = False,
) -> RegressionResult:
    """Regresión lineal simple por mínimos cuadrados ordinarios (OLS).

    Modelo estimado:

        rendimiento_diario = a + b * sentimiento + error

    ``b`` (pendiente) indica cuántos puntos porcentuales cambia el rendimiento
    en promedio cuando el sentimiento sube un punto. Con ``robust_hac=True``
    se usan errores estándar robustos a heterocedasticidad y autocorrelación
    (Newey-West), apropiados para series de tiempo.
    """
    if dependent not in data.columns or independent not in data.columns:
        raise AnalysisError(
            f"Faltan columnas para la regresión: '{dependent}' y/o '{independent}'."
        )

    pair = data[[independent, dependent]].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(pair)
    base = RegressionResult(dependent=dependent, independent=independent, n=n)

    if n < max(min_observations, 3):
        base.interpretation = (
            f"No hay suficientes observaciones para estimar la regresión "
            f"(n={n}; mínimo={max(min_observations, 3)})."
        )
        return base
    if pair[independent].nunique() < 2:
        base.interpretation = "El sentimiento es constante: no se puede estimar una pendiente."
        return base
    if pair[dependent].nunique() < 2:
        base.interpretation = "El rendimiento es constante: no se puede estimar una pendiente."
        return base

    try:
        import statsmodels.api as sm
        from statsmodels.stats.stattools import durbin_watson
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise AnalysisError(
            "statsmodels no está instalado. Ejecuta: pip install -r requirements.txt"
        ) from exc

    x = pair[independent].astype(float)
    y = pair[dependent].astype(float)
    design = sm.add_constant(x.rename(independent), has_constant="add")

    try:
        model = sm.OLS(y, design, missing="drop").fit()
        results = (
            model.get_robustcov_results(cov_type="HAC", maxlags=max(1, int(n ** (1 / 3))))
            if robust_hac
            else model
        )
    except Exception as exc:  # pragma: no cover - casos numéricos extremos
        base.interpretation = f"No se pudo estimar la regresión: {exc}"
        return base

    # ``get_robustcov_results`` puede devolver arrays sin etiquetas; usamos
    # posiciones: 0 = constante, 1 = pendiente (orden de ``design``).
    params = np.asarray(results.params, dtype=float)
    standard_errors = np.asarray(results.bse, dtype=float)
    p_values = np.asarray(results.pvalues, dtype=float)
    confidence = np.asarray(results.conf_int(), dtype=float)

    slope = float(params[1])
    intercept = float(params[0])
    r_squared = float(results.rsquared)
    base = RegressionResult(
        dependent=dependent,
        independent=independent,
        n=n,
        slope=round(slope, 6),
        intercept=round(intercept, 6),
        std_error=round(float(standard_errors[1]), 6),
        slope_p_value=round(float(p_values[1]), 4),
        ci_low=round(float(confidence[1, 0]), 6),
        ci_high=round(float(confidence[1, 1]), 6),
        r_squared=round(r_squared, 4),
        adj_r_squared=round(float(results.rsquared_adj), 4),
        f_p_value=round(float(results.f_pvalue), 4),
        durbin_watson=round(float(durbin_watson(results.resid)), 3),
        valid=True,
    )

    base.interpretation = (
        f"Pendiente = {slope:.4f}: cada punto adicional de sentimiento se asocia "
        f"con {slope:.4f} puntos porcentuales de rendimiento diario. "
        f"R² = {r_squared:.3f}, es decir, el sentimiento explica "
        f"{r_squared * 100:.1f}% de la variación observada. "
        + (
            "El coeficiente es significativo al 5%, pero esto NO implica causalidad."
            if base.slope_p_value < settings.ALPHA
            else "El coeficiente no es significativo al 5%; no hay evidencia suficiente."
        )
    )
    return base


# ---------------------------------------------------------------------------
# Rezagos
# ---------------------------------------------------------------------------
def lagged_correlations(
    data: pd.DataFrame,
    sentiment_column: str = "sentiment_index",
    return_column: str = "daily_return_pct",
    max_lag: int = settings.DEFAULT_MAX_LAG,
    method: str = "spearman",
    min_observations: int = settings.MIN_OBSERVATIONS,
) -> list[LagCorrelation]:
    """Correlaciona el sentimiento de hoy con el rendimiento de t+lag.

    Un valor positivo de ``lag`` responde a la pregunta: "¿el sentimiento de
    hoy se relaciona con el rendimiento de dentro de k días?". No prueba
    predicción ni causalidad; solo describe asociación temporal.

    Nota: al usar ventanas traslapadas, los p-values deben interpretarse con
    cautela (las observaciones no son independientes).
    """
    if sentiment_column not in data.columns or return_column not in data.columns:
        raise AnalysisError(
            f"Faltan columnas para los rezagos: '{sentiment_column}' y/o '{return_column}'."
        )
    if method not in {"pearson", "spearman"}:
        raise ValueError("method debe ser 'pearson' o 'spearman'.")
    if max_lag < 0:
        raise ValueError("max_lag debe ser mayor o igual a cero.")

    results: list[LagCorrelation] = []
    for lag in range(0, max_lag + 1):
        pair = pd.DataFrame(
            {
                "sentiment": pd.to_numeric(data[sentiment_column], errors="coerce"),
                "future_return": pd.to_numeric(data[return_column], errors="coerce").shift(-lag),
            }
        ).dropna()
        n = len(pair)
        if n < min_observations or pair["sentiment"].nunique() < 2 or pair["future_return"].nunique() < 2:
            results.append(
                LagCorrelation(
                    lag=lag,
                    method=method,
                    n=n,
                    interpretation=(
                        f"Rezago {lag}: insuficientes datos o series constantes (n={n})."
                    ),
                )
            )
            continue

        if method == "pearson":
            coefficient, p_value = stats.pearsonr(pair["sentiment"], pair["future_return"])
        else:
            coefficient, p_value = stats.spearmanr(pair["sentiment"], pair["future_return"])

        significant = bool(p_value < settings.ALPHA)
        results.append(
            LagCorrelation(
                lag=lag,
                method=method,
                n=n,
                coefficient=round(float(coefficient), 4),
                p_value=round(float(p_value), 4),
                significant=significant,
                interpretation=(
                    f"Rezago {lag}: correlación {_direction_label(coefficient)} "
                    f"{_strength_label(coefficient)} "
                    f"({coefficient:.3f}; p={p_value:.3f}; n={n}). "
                    + ("Significativa al 5%." if significant else "No significativa al 5%.")
                ),
            )
        )
    return results


# ---------------------------------------------------------------------------
# Reporte completo
# ---------------------------------------------------------------------------
def run_full_analysis(
    data: pd.DataFrame,
    sentiment_column: str = "sentiment_index",
    return_column: str = "daily_return_pct",
    max_lag: int = settings.DEFAULT_MAX_LAG,
    min_observations: int = settings.MIN_OBSERVATIONS,
    lag_method: str = "spearman",
    robust_hac: bool = False,
) -> AnalysisReport:
    """Ejecuta correlaciones, regresión y rezagos sobre el dataset unido."""
    if data.empty:
        raise AnalysisError("El dataset está vacío: no hay nada que analizar.")
    for column in (sentiment_column, return_column):
        if column not in data.columns:
            raise AnalysisError(f"Falta la columna requerida '{column}'.")

    clean = data[[sentiment_column, return_column]].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(clean)

    pearson = pearson_correlation(
        clean[sentiment_column], clean[return_column], min_observations=min_observations
    )
    spearman = spearman_correlation(
        clean[sentiment_column], clean[return_column], min_observations=min_observations
    )
    regression = linear_regression(
        data,
        dependent=return_column,
        independent=sentiment_column,
        min_observations=min_observations,
        robust_hac=robust_hac,
    )
    lags = lagged_correlations(
        data,
        sentiment_column=sentiment_column,
        return_column=return_column,
        max_lag=max_lag,
        method=lag_method,
        min_observations=min_observations,
    )

    notes = [
        "La correlación mide asociación, no causalidad.",
        "Los rezagos usan ventanas traslapadas y los p-values son aproximados.",
        "Solo se analizan días con noticias y cotización; los días sin noticias no se rellenan con cero.",
        "Las noticias posteriores al cierre se asignan al siguiente día de cotización.",
    ]
    if n < min_observations:
        notes.append(
            f"Hay {n} observaciones; se recomiendan al menos {min_observations} "
            "para que los resultados sean informativos."
        )

    return AnalysisReport(
        n_observations=n,
        start_date=pd.Timestamp(data["date"].min()) if "date" in data.columns else None,
        end_date=pd.Timestamp(data["date"].max()) if "date" in data.columns else None,
        pearson=pearson,
        spearman=spearman,
        regression=regression,
        lags=lags,
        sentiment_mean=round(float(clean[sentiment_column].mean()), 4) if n else float("nan"),
        sentiment_std=round(float(clean[sentiment_column].std()), 4) if n > 1 else float("nan"),
        return_mean=round(float(clean[return_column].mean()), 4) if n else float("nan"),
        return_std=round(float(clean[return_column].std()), 4) if n > 1 else float("nan"),
        notes=notes,
    )


def lags_to_dataframe(lags: list[LagCorrelation]) -> pd.DataFrame:
    """Convierte la lista de rezagos en tabla para graficar o exportar."""
    return pd.DataFrame([lag.as_dict() for lag in lags])


def report_summary_lines(report: AnalysisReport) -> list[str]:
    """Frases listas para mostrar en el dashboard."""
    lines = [
        f"Observaciones analizadas: {report.n_observations}.",
        report.pearson.interpretation,
        report.spearman.interpretation,
        report.regression.interpretation,
    ]
    if report.notes:
        lines.extend(f"Nota: {note}" for note in report.notes)
    return [line for line in lines if line]
