"""Orquestador del proyecto: recolecta, clasifica, une y guarda resultados.

Se puede usar desde Python:

    from src.pipeline import run_pipeline
    result = run_pipeline(index_names=["IPC México"], period="1y")

o desde la terminal:

    python -m src.pipeline --period 1y --refresh

El dashboard también llama a ``run_pipeline`` cuando el usuario pulsa
"Actualizar datos", de modo que toda la lógica vive aquí y no en ``app.py``.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from config import settings
from src.data_processor import (
    assign_trading_days,
    build_analysis_dataset,
    coverage_report,
    save_dataframe,
)
from src.economic_analysis import AnalysisError, AnalysisReport, run_full_analysis
from src.historical_news import BackfillError, WaybackRssCollector
from src.market_data import MarketDataError, MarketDataProvider
from src.news_collector import FeedReport, NewsCollectionError, NewsCollector
from src.sentiment_analyzer import (
    SentimentAnalyzer,
    SentimentModelError,
    sentiment_summary,
)

logger = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    """Error controlado cuando el flujo completo no puede continuar."""


@dataclass
class PipelineResult:
    """Todo lo que produce una ejecución del pipeline."""

    news: pd.DataFrame
    analyzed_news: pd.DataFrame
    datasets: dict[str, pd.DataFrame] = field(default_factory=dict)
    dailies: dict[str, pd.DataFrame] = field(default_factory=dict)
    reports: dict[str, AnalysisReport] = field(default_factory=dict)
    coverage: dict[str, dict] = field(default_factory=dict)
    feeds: list[FeedReport] = field(default_factory=list)
    backend_used: str = ""
    model_key: str = ""
    fallback_reason: str | None = None
    generated_at: str = ""
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        """Resumen corto para imprimir en consola."""
        return {
            "noticias": int(len(self.analyzed_news)),
            "motor": self.backend_used,
            "modelo": settings.SENTIMENT_MODELS.get(self.model_key, {}).get("id", ""),
            "indices": {
                name: {
                    "observaciones": int(len(dataset)),
                    "pearson": report.pearson.coefficient if report else None,
                    "spearman": report.spearman.coefficient if report else None,
                }
                for name, dataset in self.datasets.items()
                for report in [self.reports.get(name)]
            },
            "generado": self.generated_at,
        }


def _noop(message: str) -> None:  # pragma: no cover - solo para tipado
    logger.info(message)


def collect_news(
    refresh: bool = True,
    collector: NewsCollector | None = None,
    backfill_days: int = 0,
    progress: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, list[FeedReport]]:
    """Recolecta noticias nuevas y las mezcla con el histórico.

    ``backfill_days`` > 0 activa el histórico opcional de Internet Archive
    (ver ``src/historical_news.py``). Es útil la primera vez, porque el RSS
    solo trae las noticias más recientes.
    """
    collector = collector or NewsCollector()
    progress = progress or _noop

    if backfill_days > 0:
        try:
            WaybackRssCollector().backfill(
                days=backfill_days, collector=collector, progress=progress
            )
        except BackfillError as exc:
            logger.warning("El histórico opcional falló: %s", exc)
            progress(f"Aviso: no se pudo descargar el histórico ({exc}).")

    if refresh:
        try:
            news = collector.collect_and_save()
        except NewsCollectionError as exc:
            raise PipelineError(f"No se pudieron recolectar noticias: {exc}") from exc
    else:
        news = collector.load_history()

    if news.empty:
        raise PipelineError(
            "No hay noticias disponibles. Revisa tu conexión a internet o "
            "ejecuta la recolección cuando el feed esté disponible."
        )
    return news, collector.last_reports


def analyze_news(
    news: pd.DataFrame,
    model_key: str = settings.DEFAULT_SENTIMENT_MODEL,
    backend: str = "auto",
    max_news: int | None = None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, SentimentAnalyzer]:
    """Clasifica los titulares y guarda el resultado con sentimiento."""
    if news.empty:
        raise PipelineError("No hay noticias para clasificar.")

    work = news.copy()
    work["published_at"] = pd.to_datetime(work["published_at"], errors="coerce", utc=True)
    work = work.sort_values("published_at", ascending=False)

    if max_news is not None and max_news > 0:
        work = work.head(max_news)

    analyzer = SentimentAnalyzer(
        model_key=model_key, backend=backend, use_cache=use_cache
    )
    analyzed = analyzer.analyze_dataframe(work, text_column="title")
    analyzed["analyzed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    analyzed = analyzed.sort_values("published_at", ascending=False).reset_index(drop=True)

    save_dataframe(analyzed, settings.NEWS_SENTIMENT_PATH)
    return analyzed, analyzer


def load_analyzed_news(path: Path | str = settings.NEWS_SENTIMENT_PATH) -> pd.DataFrame:
    """Carga noticias ya clasificadas (si existen)."""
    file_path = Path(path)
    if not file_path.exists():
        return pd.DataFrame()
    news = pd.read_csv(file_path)
    if "published_at" in news.columns:
        news["published_at"] = pd.to_datetime(news["published_at"], errors="coerce", utc=True)
    return news


def run_pipeline(
    index_names: list[str] | None = None,
    period: str = settings.DEFAULT_PERIOD,
    model_key: str = settings.DEFAULT_SENTIMENT_MODEL,
    backend: str = "auto",
    refresh_news: bool = True,
    force_market_refresh: bool = False,
    max_news: int | None = None,
    use_cache: bool = True,
    backfill_days: int = 0,
    provider: MarketDataProvider | None = None,
    collector: NewsCollector | None = None,
    analyzer: SentimentAnalyzer | None = None,
    progress: Callable[[str], None] | None = None,
) -> PipelineResult:
    """Ejecuta el flujo completo y guarda todos los archivos.

    Pasos:
    1. Noticias: descarga RSS + histórico (o solo histórico si
       ``refresh_news=False``). ``backfill_days`` activa el archivo web una vez.
    2. Sentimiento: clasifica con el modelo elegido.
    3. Mercado: descarga precios de cada índice.
    4. Unión: asigna días de cotización y calcula correlaciones.
    5. Guardado: CSV en ``data/processed``.
    """
    progress = progress or _noop
    index_names = index_names or [settings.DEFAULT_INDEX]
    for name in index_names:
        if name not in settings.MARKET_INDICES:
            raise ValueError(f"Índice desconocido: {name}")

    progress("Recolectando noticias de Expansión México…")
    news, feed_reports = collect_news(
        refresh=refresh_news,
        collector=collector,
        backfill_days=backfill_days,
        progress=progress,
    )

    progress(f"Analizando sentimiento ({len(news)} noticias)…")
    try:
        if analyzer is None:
            analyzed_news, used_analyzer = analyze_news(
                news,
                model_key=model_key,
                backend=backend,
                max_news=max_news,
                use_cache=use_cache,
            )
        else:
            analyzed_news = _run_existing_analyzer(news, analyzer, max_news)
            used_analyzer = analyzer
    except SentimentModelError as exc:
        raise PipelineError(f"El análisis de sentimiento falló: {exc}") from exc

    result = PipelineResult(
        news=news,
        analyzed_news=analyzed_news,
        feeds=feed_reports,
        backend_used=used_analyzer.backend_used,
        model_key=model_key,
        fallback_reason=used_analyzer.fallback_reason,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    provider = provider or MarketDataProvider()

    for index_name in index_names:
        ticker = settings.MARKET_INDICES[index_name]
        progress(f"Descargando precios de {index_name} ({ticker})…")
        try:
            prices = provider.fetch_with_returns(
                index_name=index_name, period=period, force_refresh=force_market_refresh
            )
        except MarketDataError as exc:
            result.warnings.append(f"{index_name}: {exc}")
            logger.warning("Sin datos de mercado para %s: %s", index_name, exc)
            continue

        save_dataframe(prices, settings.market_prices_path(ticker))
        progress(f"Cruzando noticias y mercado para {index_name}…")
        try:
            dataset, daily = build_analysis_dataset(analyzed_news, prices, ticker=ticker)
        except Exception as exc:  # noqa: BLE001 - queremos seguir con otros índices
            result.warnings.append(f"{index_name}: no se pudo cruzar la información ({exc}).")
            logger.exception("Error al construir el dataset de %s", index_name)
            continue

        save_dataframe(daily, settings.daily_sentiment_path(ticker))
        save_dataframe(dataset, settings.analysis_dataset_path(ticker))

        result.datasets[index_name] = dataset
        result.dailies[index_name] = daily
        news_with_days = assign_trading_days(analyzed_news, prices["date"], ticker)
        result.coverage[index_name] = coverage_report(
            news_with_days, daily, dataset, prices
        )

        try:
            result.reports[index_name] = run_full_analysis(dataset)
        except AnalysisError as exc:
            result.warnings.append(f"{index_name}: {exc}")
            logger.warning("Análisis estadístico no disponible para %s: %s", index_name, exc)

    if not result.datasets:
        raise PipelineError(
            "No se pudo construir ningún dataset. Detalles: " + " | ".join(result.warnings)
        )

    progress("Listo.")
    return result


def _run_existing_analyzer(
    news: pd.DataFrame, analyzer: SentimentAnalyzer, max_news: int | None
) -> pd.DataFrame:
    """Reutiliza un analizador ya cargado (útil para no recargar el modelo)."""
    work = news.copy()
    work["published_at"] = pd.to_datetime(work["published_at"], errors="coerce", utc=True)
    work = work.sort_values("published_at", ascending=False)
    if max_news:
        work = work.head(max_news)
    analyzed = analyzer.analyze_dataframe(work, text_column="title")
    analyzed["analyzed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save_dataframe(analyzed, settings.NEWS_SENTIMENT_PATH)
    return analyzed.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Interfaz de línea de comandos
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Financial News Sentiment Monitor: recolecta noticias, calcula "
            "sentimiento y lo compara con el mercado."
        )
    )
    parser.add_argument(
        "--index",
        default=None,
        choices=list(settings.MARKET_INDICES),
        help=(
            "Índice bursátil a analizar. Si se omite, analiza los dos "
            "(IPC México y S&P 500)."
        ),
    )
    parser.add_argument(
        "--period",
        default=settings.DEFAULT_PERIOD,
        choices=list(settings.PERIOD_OPTIONS.values()),
        help="Periodo de precios (1mo, 3mo, 6mo, 1y, 2y, 5y).",
    )
    parser.add_argument(
        "--model",
        default=settings.DEFAULT_SENTIMENT_MODEL,
        choices=list(settings.SENTIMENT_MODELS),
        help="Modelo de sentimiento.",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "transformers", "lexicon"],
        help="Motor: auto (modelo si está disponible), transformers o lexicon.",
    )
    parser.add_argument(
        "--max-news",
        type=int,
        default=None,
        help="Analiza solo las N noticias más recientes (útil para pruebas rápidas).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Fuerza la descarga de noticias y precios ignorando la caché.",
    )
    parser.add_argument(
        "--no-news-refresh",
        action="store_true",
        help="No descarga noticias nuevas; usa el histórico existente.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Desactiva la caché de sentimiento.",
    )
    parser.add_argument(
        "--backfill-days",
        type=int,
        default=0,
        help=(
            "Histórico opcional: recupera copias antiguas del RSS oficial desde "
            "Internet Archive (Wayback Machine). 0 = desactivado."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada de ``python -m src.pipeline``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    args = _build_parser().parse_args(argv)

    try:
        result = run_pipeline(
            index_names=[args.index] if args.index else list(settings.MARKET_INDICES),
            period=args.period,
            model_key=args.model,
            backend=args.backend,
            refresh_news=not args.no_news_refresh,
            force_market_refresh=args.refresh,
            max_news=args.max_news,
            use_cache=not args.no_cache,
            backfill_days=args.backfill_days,
            progress=lambda message: logger.info(message),
        )
    except (PipelineError, ValueError) as exc:
        logger.error("El proceso falló: %s", exc)
        return 1

    summary = sentiment_summary(result.analyzed_news)
    print("\n" + "=" * 70)
    print("FINANCIAL NEWS SENTIMENT MONITOR — RESUMEN")
    print("=" * 70)
    print(f"Noticias analizadas : {summary['n_news']}")
    print(f"  Positivas         : {summary['positive']}")
    print(f"  Neutrales         : {summary['neutral']}")
    print(f"  Negativas         : {summary['negative']}")
    print(f"  Índice global     : {summary['sentiment_index']:+.3f}")
    print(f"Motor de sentimiento: {result.backend_used} ({result.model_key})")
    if result.fallback_reason:
        print(f"Aviso              : {result.fallback_reason}")

    for index_name, dataset in result.datasets.items():
        report = result.reports.get(index_name)
        print("-" * 70)
        print(f"Índice: {index_name}  |  días comparables: {len(dataset)}")
        if report and report.pearson.valid:
            print(f"  Pearson  r = {report.pearson.coefficient:+.3f} (p={report.pearson.p_value:.3f})")
            print(f"  Spearman ρ = {report.spearman.coefficient:+.3f} (p={report.spearman.p_value:.3f})")
            print(f"  Regresión b = {report.regression.slope:+.4f}, R² = {report.regression.r_squared:.3f}")
        else:
            print("  Aún no hay suficientes observaciones para estadísticos.")

    for warning in result.warnings:
        print(f"ADVERTENCIA: {warning}")
    print("=" * 70)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
