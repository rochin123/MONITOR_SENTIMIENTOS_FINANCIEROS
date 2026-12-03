"""Unión de noticias y mercado: la parte que "cuadra" las fechas.

Una noticia publicada a las 22:00 no puede explicar el rendimiento de la
bolsa de ese mismo día: el mercado ya cerró. Por eso este módulo asigna a
cada noticia un **día de cotización**:

* Si se publicó antes del cierre, corresponde a ese mismo día.
* Si se publicó después del cierre (o en fin de semana), corresponde al
  siguiente día hábil con cotización.

Ese detalle evita "mirar el futuro" y es una de las limitaciones que se
explican en el README.
"""

from __future__ import annotations

import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import settings
from src.sentiment_analyzer import compute_daily_sentiment

logger = logging.getLogger(__name__)


class DataProcessingError(RuntimeError):
    """Error controlado al unir o transformar los datos."""


# ---------------------------------------------------------------------------
# Lectura de archivos
# ---------------------------------------------------------------------------
def load_news(path: Path | str = settings.NEWS_SENTIMENT_PATH) -> pd.DataFrame:
    """Lee el CSV de noticias ya clasificadas."""
    file_path = Path(path)
    if not file_path.exists():
        raise DataProcessingError(
            f"No existe {file_path}. Ejecuta primero la recolección y el análisis."
        )
    news = pd.read_csv(file_path)
    if news.empty:
        raise DataProcessingError(f"El archivo {file_path} está vacío.")
    news["published_at"] = pd.to_datetime(news["published_at"], errors="coerce", utc=True)
    return news


def load_market_prices(path: Path | str = settings.MARKET_PRICES_PATH) -> pd.DataFrame:
    """Lee el CSV de precios y rendimientos del índice."""
    file_path = Path(path)
    if not file_path.exists():
        raise DataProcessingError(f"No existe {file_path}. Descarga primero los precios.")
    prices = pd.read_csv(file_path)
    if prices.empty:
        raise DataProcessingError(f"El archivo {file_path} está vacío.")
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    return prices.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Asignación de día de cotización
# ---------------------------------------------------------------------------
def assign_trading_days(
    news: pd.DataFrame,
    trading_dates: pd.DatetimeIndex | pd.Series,
    ticker: str,
    close_hour: int | None = None,
) -> pd.DataFrame:
    """Agrega la columna ``trading_date`` a las noticias.

    Parámetros
    ----------
    news:
        Debe tener ``published_at`` en UTC.
    trading_dates:
        Fechas en las que el índice tuvo cotización (una por día hábil).
    ticker:
        Sirve para elegir la zona horaria del mercado.
    close_hour:
        Hora local de cierre. Si no se indica, se toma de la configuración.
    """
    if news.empty:
        result = news.copy()
        result["trading_date"] = pd.NaT
        return result
    if "published_at" not in news.columns:
        raise DataProcessingError("Las noticias deben tener la columna 'published_at'.")

    timezone_name = settings.MARKET_TIMEZONES.get(ticker, "America/Mexico_City")
    market_tz = ZoneInfo(timezone_name)
    if close_hour is None:
        close_hour = settings.MARKET_CLOSE_HOUR.get(ticker, 15)

    dates = pd.DatetimeIndex(pd.to_datetime(list(trading_dates))).normalize().unique()
    dates = dates.sort_values()
    if len(dates) == 0:
        raise DataProcessingError("No hay fechas de cotización para asignar noticias.")

    result = news.copy()
    published_utc = pd.to_datetime(result["published_at"], errors="coerce", utc=True)
    local_time = published_utc.dt.tz_convert(market_tz)
    local_day = local_time.dt.tz_localize(None).dt.normalize()

    # ¿Se publicó después del cierre? Entonces cuenta para el día siguiente.
    after_close = local_time.dt.hour >= close_hour
    effective_day = local_day + pd.to_timedelta(after_close.fillna(False).astype(int), unit="D")

    # searchsorted encuentra la primera fecha de cotización >= día efectivo.
    positions = dates.searchsorted(effective_day.values, side="left")
    # Si la noticia es posterior a la última fecha disponible, searchsorted
    # devuelve len(dates). Se recorta para poder indexar y luego se marca NaT.
    safe_positions = np.clip(positions, 0, len(dates) - 1)
    mapped = np.where(
        positions < len(dates),
        dates.values[safe_positions],
        np.datetime64("NaT"),
    )

    result["published_local"] = local_time
    result["publication_hour"] = local_time.dt.hour
    result["trading_date"] = pd.to_datetime(mapped)
    return result


# ---------------------------------------------------------------------------
# Construcción del dataset de análisis
# ---------------------------------------------------------------------------
def aggregate_sentiment_by_trading_day(news_with_days: pd.DataFrame) -> pd.DataFrame:
    """Agrupa las noticias por día de cotización y calcula el indicador."""
    if news_with_days.empty:
        return compute_daily_sentiment(pd.DataFrame(columns=["trading_date", "label"]),
                                       date_column="trading_date")
    usable = news_with_days.dropna(subset=["trading_date"]).copy()
    if usable.empty:
        return compute_daily_sentiment(pd.DataFrame(columns=["trading_date", "label"]),
                                       date_column="trading_date")
    return compute_daily_sentiment(usable, date_column="trading_date")


def build_analysis_dataset(
    news: pd.DataFrame,
    prices: pd.DataFrame,
    ticker: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Une sentimiento diario y rendimientos del mercado.

    Devuelve una tupla ``(dataset, daily_sentiment)``:

    * ``daily_sentiment``: una fila por día de cotización con noticias.
    * ``dataset``: solo los días en los que hay sentimiento **y** rendimiento,
      que son los que se usan en las correlaciones y la regresión.

    La unión es ``inner``: no rellenamos con ceros los días sin noticias
    porque un día sin periódico no significa "sentimiento neutral".
    """
    if news.empty:
        raise DataProcessingError("No hay noticias para analizar.")
    if prices.empty:
        raise DataProcessingError("No hay precios para analizar.")

    if "daily_return_pct" not in prices.columns:
        raise DataProcessingError(
            "Los precios deben incluir 'daily_return_pct' (usa compute_returns)."
        )
    if ticker is None:
        ticker = str(prices["ticker"].iloc[0]) if "ticker" in prices.columns else "^MXX"

    trading_dates = pd.DatetimeIndex(prices["date"]).normalize().unique()
    news_days = assign_trading_days(news, trading_dates, ticker)
    daily = aggregate_sentiment_by_trading_day(news_days)

    market = prices.copy()
    market["date"] = pd.to_datetime(market["date"]).dt.normalize()
    columns = ["date", "close", "daily_return_pct"]
    for optional in ("log_return", "cumulative_return_pct", "rolling_volatility_pct", "ticker"):
        if optional in market.columns:
            columns.append(optional)
    market = market[columns].drop_duplicates(subset=["date"], keep="last")

    dataset = daily.merge(market, on="date", how="inner", validate="one_to_one")
    dataset = dataset.dropna(subset=["sentiment_index", "daily_return_pct"])
    dataset = dataset.sort_values("date").reset_index(drop=True)
    return dataset, daily


# ---------------------------------------------------------------------------
# Calidad de datos y guardado
# ---------------------------------------------------------------------------
def coverage_report(
    news: pd.DataFrame,
    daily: pd.DataFrame,
    dataset: pd.DataFrame,
    prices: pd.DataFrame,
) -> dict:
    """Resume cuánta información se pudo cruzar (para la pestaña Metodología)."""
    news_with_date = int(news["published_at"].notna().sum()) if not news.empty else 0
    news_assigned = (
        int(news["trading_date"].notna().sum()) if "trading_date" in news.columns else 0
    )
    return {
        "n_news": int(len(news)),
        "n_news_with_date": news_with_date,
        "n_news_assigned": news_assigned,
        "n_days_with_news": int(len(daily)),
        "n_days_matched": int(len(dataset)),
        "match_rate_pct": round(100 * len(dataset) / len(daily), 1) if len(daily) else 0.0,
        "market_observations": int(len(prices)),
        "first_news_date": (
            news["published_at"].min().date().isoformat()
            if not news.empty and news["published_at"].notna().any()
            else None
        ),
        "last_news_date": (
            news["published_at"].max().date().isoformat()
            if not news.empty and news["published_at"].notna().any()
            else None
        ),
        "first_trading_date": (
            pd.to_datetime(prices["date"]).min().date().isoformat() if len(prices) else None
        ),
        "last_trading_date": (
            pd.to_datetime(prices["date"]).max().date().isoformat() if len(prices) else None
        ),
    }


def save_dataframe(data: pd.DataFrame, path: Path | str) -> Path:
    """Guarda un DataFrame en CSV de forma atómica."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = file_path.with_suffix(file_path.suffix + ".tmp")
    data.to_csv(temp_path, index=False, encoding="utf-8-sig")
    temp_path.replace(file_path)
    return file_path


def save_analysis_outputs(
    news_with_days: pd.DataFrame,
    daily: pd.DataFrame,
    dataset: pd.DataFrame,
    sentiment_path: Path | str = settings.NEWS_SENTIMENT_PATH,
    daily_path: Path | str = settings.DAILY_SENTIMENT_PATH,
    dataset_path: Path | str = settings.ANALYSIS_DATASET_PATH,
) -> tuple[Path, Path, Path]:
    """Guarda las tres tablas procesadas que consume el dashboard."""
    saved_news = save_dataframe(news_with_days, sentiment_path)
    saved_daily = save_dataframe(daily, daily_path)
    saved_dataset = save_dataframe(dataset, dataset_path)
    return saved_news, saved_daily, saved_dataset


def filter_by_date(
    data: pd.DataFrame, start: pd.Timestamp | None, end: pd.Timestamp | None,
    date_column: str = "date",
) -> pd.DataFrame:
    """Filtra un DataFrame por rango de fechas (útil para el dashboard)."""
    if data.empty or date_column not in data.columns:
        return data
    result = data.copy()
    dates = pd.to_datetime(result[date_column], errors="coerce")
    if start is not None:
        result = result[dates >= pd.Timestamp(start)]
    if end is not None:
        dates = pd.to_datetime(result[date_column], errors="coerce")
        result = result[dates <= pd.Timestamp(end)]
    return result.reset_index(drop=True)
