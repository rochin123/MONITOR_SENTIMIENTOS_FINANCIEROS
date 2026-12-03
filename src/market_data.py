"""Descarga y procesamiento de datos bursátiles con yfinance.

Se obtienen precios históricos diarios de dos índices:

* S&P 500 (``^GSPC``)
* IPC México (``^MXX``)

y se calculan rendimientos porcentuales diarios. Los precios se guardan en
CSV con una fecha de descarga para no golpear la API en cada ejecución
(caché con vigencia configurable).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from config import settings

logger = logging.getLogger(__name__)

PRICE_COLUMNS = ["date", "open", "high", "low", "close", "adj_close", "volume"]


class MarketDataError(RuntimeError):
    """Error controlado al descargar o leer datos de mercado."""


@dataclass
class MarketSnapshot:
    """Resumen del comportamiento de un índice en el periodo consultado."""

    ticker: str
    index_name: str
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    observations: int
    last_close: float
    period_return_pct: float
    annualized_volatility_pct: float
    max_drawdown_pct: float


def _normalise_dates(frame: pd.DataFrame, date_column: str = "date") -> pd.DataFrame:
    """Convierte la fecha a ``datetime64`` sin zona horaria y sin horas."""
    result = frame.copy()
    dates = pd.to_datetime(result[date_column], errors="coerce")
    if getattr(dates.dt, "tz", None) is not None:
        # Los índices diarios de Yahoo vienen en la zona del mercado.
        dates = dates.dt.tz_localize(None)
    result[date_column] = dates.dt.normalize()
    return result.dropna(subset=[date_column])


class MarketDataProvider:
    """Proveedor de precios con caché en disco.

    El parámetro ``downloader`` permite inyectar una función falsa en las
    pruebas y así evitar cualquier conexión a internet.
    """

    def __init__(
        self,
        cache_dir: Path | str = settings.MARKET_CACHE_DIR,
        ttl_hours: int = settings.MARKET_CACHE_TTL_HOURS,
        downloader: Callable[[str, str], pd.DataFrame] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.ttl_hours = ttl_hours
        self._downloader = downloader or yfinance_download
        self.last_source = "descarga"
        self.last_downloaded_at: str | None = None

    # ------------------------------------------------------------------
    # Rutas de caché
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_ticker(ticker: str) -> str:
        return ticker.replace("^", "").replace(".", "_").upper()

    def cache_paths(self, ticker: str, period: str) -> tuple[Path, Path]:
        """Devuelve (csv, json) del caché para ticker+periodo."""
        base = self.cache_dir / f"market_{self._safe_ticker(ticker)}_{period}"
        return base.with_suffix(".csv"), base.with_suffix(".json")

    # ------------------------------------------------------------------
    # Lectura / escritura de caché
    # ------------------------------------------------------------------
    def _read_cache(self, ticker: str, period: str) -> pd.DataFrame | None:
        csv_path, _ = self.cache_paths(ticker, period)
        if not csv_path.exists():
            return None
        try:
            data = pd.read_csv(csv_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            logger.warning("Caché ilegible %s: %s", csv_path, exc)
            return None
        if data.empty:
            return None
        data = _normalise_dates(data)
        return data.sort_values("date").reset_index(drop=True)

    def _cache_age_hours(self, ticker: str, period: str) -> float | None:
        """Edad del caché en horas, o ``None`` si no existe."""
        _, meta_path = self.cache_paths(ticker, period)
        if not meta_path.exists():
            csv_path, _ = self.cache_paths(ticker, period)
            if not csv_path.exists():
                return None
            return float("inf")
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            downloaded = datetime.fromisoformat(metadata["downloaded_at"])
        except (OSError, ValueError, KeyError):
            return float("inf")
        if downloaded.tzinfo is None:
            downloaded = downloaded.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - downloaded).total_seconds() / 3600

    def _write_cache(self, data: pd.DataFrame, ticker: str, period: str) -> None:
        csv_path, meta_path = self.cache_paths(ticker, period)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        temp_csv = csv_path.with_suffix(".csv.tmp")
        data.to_csv(temp_csv, index=False, encoding="utf-8")
        temp_csv.replace(csv_path)

        metadata = {
            "ticker": ticker,
            "period": period,
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows": int(len(data)),
        }
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def fetch(
        self,
        index_name: str = settings.DEFAULT_INDEX,
        period: str = settings.DEFAULT_PERIOD,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Devuelve precios diarios del índice solicitado.

        Estrategia:
        1. Si el caché existe y es reciente, se usa (rápido y sin internet).
        2. Si no, se descarga con yfinance.
        3. Si la descarga falla pero hay caché viejo, se usa el caché y se
           avisa por el log (modo "offline tolerante").

        Levanta ``MarketDataError`` si no hay datos ni caché disponible.
        """
        if index_name not in settings.MARKET_INDICES:
            raise ValueError(
                f"Índice desconocido: {index_name}. "
                f"Opciones: {sorted(settings.MARKET_INDICES)}"
            )
        ticker = settings.MARKET_INDICES[index_name]
        cache = self._read_cache(ticker, period)
        age = self._cache_age_hours(ticker, period)

        if cache is not None and not force_refresh and age is not None and age <= self.ttl_hours:
            self.last_source = "caché"
            logger.info("Precios de %s leídos de caché (%.1f h).", ticker, age)
            return cache

        try:
            downloaded = self._downloader(ticker, period)
            data = self._prepare_prices(downloaded, index_name)
        except MarketDataError:
            if cache is not None:
                self.last_source = "caché (la descarga falló)"
                logger.warning(
                    "No se pudo actualizar %s; se usa el caché de %.1f h.", ticker, age or 0
                )
                return cache
            raise

        self._write_cache(data, ticker, period)
        self.last_source = "descarga"
        self.last_downloaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return data

    def _prepare_prices(self, raw: pd.DataFrame, index_name: str) -> pd.DataFrame:
        """Valida y estandariza el DataFrame que devuelve yfinance."""
        if raw is None or raw.empty:
            raise MarketDataError(
                "yfinance no devolvió precios. Revisa tu conexión o el ticker."
            )

        data = raw.copy()
        # yfinance puede devolver columnas en dos niveles (campo, ticker).
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data.columns = [str(column).strip().lower() for column in data.columns]

        if "date" not in data.columns:
            # Si la fecha está en el índice, la pasamos a columna.
            data = data.reset_index()
            data.columns = [str(column).strip().lower() for column in data.columns]
        date_column = "date" if "date" in data.columns else "datetime"
        if date_column not in data.columns:
            raise MarketDataError("No se encontró la columna de fecha en los precios.")
        if date_column != "date":
            data = data.rename(columns={date_column: "date"})
        if "close" not in data.columns:
            raise MarketDataError("No se encontró la columna 'close' en los precios.")

        for column in PRICE_COLUMNS:
            if column not in data.columns:
                data[column] = np.nan
        data = _normalise_dates(data)
        data = data[PRICE_COLUMNS]
        data["close"] = pd.to_numeric(data["close"], errors="coerce")
        data = data.dropna(subset=["close"])
        if data.empty:
            raise MarketDataError("Los precios descargados no contienen valores válidos.")

        data["ticker"] = settings.MARKET_INDICES[index_name]
        data["index_name"] = index_name
        return data.sort_values("date").reset_index(drop=True)

    def fetch_with_returns(
        self,
        index_name: str = settings.DEFAULT_INDEX,
        period: str = settings.DEFAULT_PERIOD,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Precios + rendimientos diarios porcentuales."""
        prices = self.fetch(index_name=index_name, period=period, force_refresh=force_refresh)
        return compute_returns(prices)


# ---------------------------------------------------------------------------
# Descarga real con yfinance
# ---------------------------------------------------------------------------
def yfinance_download(ticker: str, period: str) -> pd.DataFrame:
    """Descarga precios diarios con yfinance.

    La importación se hace dentro de la función para que el resto del
    proyecto (y las pruebas) funcione aunque yfinance no esté instalado.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise MarketDataError(
            "yfinance no está instalado. Ejecuta: pip install -r requirements.txt"
        ) from exc

    try:
        raw = yf.download(
            tickers=ticker,
            period=period,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception as exc:  # yfinance lanza distintos tipos de error
        raise MarketDataError(f"Error al descargar {ticker}: {exc}") from exc

    if raw is None or getattr(raw, "empty", True):
        raise MarketDataError(
            f"Yahoo Finance no devolvió datos para {ticker} en el periodo {period}."
        )
    return raw.reset_index()


# ---------------------------------------------------------------------------
# Cálculos sobre precios
# ---------------------------------------------------------------------------
def compute_returns(
    prices: pd.DataFrame, price_column: str = "close"
) -> pd.DataFrame:
    """Calcula rendimientos diarios porcentuales y otras métricas.

    - ``daily_return_pct``: variación porcentual respecto al día anterior.
    - ``log_return``: logaritmo natural del cociente de precios.
    - ``cumulative_return_pct``: rendimiento acumulado desde el inicio.
    - ``rolling_volatility_pct``: volatilidad anualizada de 21 días.
    """
    if prices.empty:
        return prices.copy()
    if price_column not in prices.columns:
        raise KeyError(f"La columna '{price_column}' no existe en los precios.")

    data = prices.copy().sort_values("date").reset_index(drop=True)
    close = pd.to_numeric(data[price_column], errors="coerce")
    if (close <= 0).any():
        raise ValueError("Los precios deben ser positivos para calcular rendimientos.")

    data["daily_return_pct"] = (close.pct_change() * 100).round(4)
    data["log_return"] = np.log(close / close.shift(1)).round(6)
    data["cumulative_return_pct"] = ((close / close.iloc[0]) - 1).mul(100).round(4)
    data["rolling_volatility_pct"] = (
        data["daily_return_pct"].rolling(window=21, min_periods=5).std() * np.sqrt(252)
    ).round(4)
    return data


def market_summary(prices: pd.DataFrame) -> MarketSnapshot | None:
    """Resume el comportamiento del índice para las tarjetas del dashboard."""
    if prices.empty or "close" not in prices.columns:
        return None
    data = prices.sort_values("date")
    close = pd.to_numeric(data["close"], errors="coerce").dropna()
    if close.empty:
        return None

    returns = close.pct_change().dropna()
    period_return = (close.iloc[-1] / close.iloc[0] - 1) * 100
    volatility = returns.std() * np.sqrt(252) * 100 if len(returns) > 1 else float("nan")
    running_max = close.cummax()
    drawdown = ((close / running_max) - 1) * 100

    return MarketSnapshot(
        ticker=str(data["ticker"].iloc[0]) if "ticker" in data.columns else "",
        index_name=str(data["index_name"].iloc[0]) if "index_name" in data.columns else "",
        start_date=pd.Timestamp(data["date"].min()),
        end_date=pd.Timestamp(data["date"].max()),
        observations=int(len(close)),
        last_close=round(float(close.iloc[-1]), 2),
        period_return_pct=round(float(period_return), 2),
        annualized_volatility_pct=round(float(volatility), 2),
        max_drawdown_pct=round(float(drawdown.min()), 2),
    )


def max_drawdown_pct(prices: pd.DataFrame, price_column: str = "close") -> float:
    """Máxima caída desde un máximo previo, en porcentaje (valor negativo)."""
    if prices.empty:
        return 0.0
    close = pd.to_numeric(prices[price_column], errors="coerce").dropna()
    if close.empty:
        return 0.0
    drawdown = close / close.cummax() - 1
    return round(float(drawdown.min() * 100), 2)
