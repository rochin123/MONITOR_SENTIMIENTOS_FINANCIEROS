"""Histórico opcional del RSS oficial usando Internet Archive (Wayback Machine).

¿Por qué existe este módulo?
---------------------------
Un feed RSS solo muestra las noticias más recientes: Expansión entrega ~35
artículos, equivalentes a unos pocos días. Para estimar correlaciones hacen
falta más observaciones.

Internet Archive guarda copias periódicas de ``https://expansion.mx/rss``.
Este módulo consulta esas copias, las interpreta con el **mismo** parser del
RSS y las mezcla con el histórico. No es una fuente distinta: es el mismo
feed oficial, archivado en el tiempo.

* La recolección diaria sigue siendo el RSS en vivo.
* El backfill se usa una vez para arrancar el histórico y se marca con
  ``feed = "Expansión México (RSS archivo web)"``.
* Es opcional: si Internet Archive no responde, el pipeline continúa con el
  RSS normal y avisa por el log.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Callable

import pandas as pd
import requests

from config import settings
from src.news_collector import NEWS_COLUMNS, NewsCollector, deduplicate_news

logger = logging.getLogger(__name__)

WAYBACK_CDX_ENDPOINT = "https://web.archive.org/cdx/search/cdx"
WAYBACK_WEB_TEMPLATE = "https://web.archive.org/web/{timestamp}id_/{url}"
ARCHIVE_FEED_NAME = "Expansión México (RSS archivo web)"


class BackfillError(RuntimeError):
    """Error controlado al consultar el archivo histórico."""


class WaybackRssCollector:
    """Recupera copias históricas del RSS desde Internet Archive."""

    def __init__(
        self,
        rss_url: str = settings.EXPANSION_RSS_URL,
        timeout: int = 60,
        delay_seconds: float = 1.0,
        session: requests.Session | None = None,
    ) -> None:
        self.rss_url = rss_url
        self.timeout = timeout
        self.delay_seconds = delay_seconds
        self.session = session or requests.Session()

    # ------------------------------------------------------------------
    # Listado de copias
    # ------------------------------------------------------------------
    def list_snapshots(self, days: int = 180, max_snapshots: int = 60) -> list[str]:
        """Devuelve los timestamps de las copias disponibles (una por día)."""
        if days <= 0:
            return []
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)
        params = {
            "url": self.rss_url.replace("https://", "").replace("http://", ""),
            "output": "json",
            "from": start.strftime("%Y%m%d"),
            "to": end.strftime("%Y%m%d"),
            "filter": "statuscode:200",
            "collapse": "timestamp:8",  # una copia por día
            "fl": "timestamp,original",
            "limit": int(max_snapshots),
        }
        try:
            response = self.session.get(
                WAYBACK_CDX_ENDPOINT,
                params=params,
                timeout=self.timeout,
                headers={"User-Agent": settings.USER_AGENT},
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise BackfillError(f"No se pudo consultar Internet Archive: {exc}") from exc

        if not isinstance(payload, list) or len(payload) <= 1:
            logger.warning("Internet Archive no tiene copias del RSS en ese periodo.")
            return []

        timestamps = [
            str(row[0]) for row in payload[1:] if isinstance(row, list) and row
        ]
        # Orden cronológico ascendente para que el progreso sea natural.
        return sorted(dict.fromkeys(timestamps))

    # ------------------------------------------------------------------
    # Descarga de una copia
    # ------------------------------------------------------------------
    def fetch_snapshot(self, timestamp: str) -> bytes:
        """Descarga el XML crudo de una copia del feed."""
        url = WAYBACK_WEB_TEMPLATE.format(timestamp=timestamp, url=self.rss_url)
        last_error: Exception | None = None
        for attempt in range(1, 3):
            try:
                response = self.session.get(
                    url,
                    timeout=self.timeout,
                    headers={"User-Agent": settings.USER_AGENT},
                )
                response.raise_for_status()
                content = response.content
                if not content or b"<rss" not in content[:2000]:
                    raise BackfillError(
                        f"La copia {timestamp} no parece un feed RSS válido."
                    )
                return content
            except (requests.RequestException, BackfillError) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(2 * attempt)
        raise BackfillError(f"No se pudo descargar la copia {timestamp}: {last_error}")

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def fetch(
        self,
        days: int = 180,
        max_snapshots: int = 60,
        progress: Callable[[str], None] | None = None,
    ) -> pd.DataFrame:
        """Descarga todas las copias y devuelve un DataFrame deduplicado."""
        progress = progress or (lambda message: logger.info(message))
        timestamps = self.list_snapshots(days=days, max_snapshots=max_snapshots)
        if not timestamps:
            return pd.DataFrame(columns=NEWS_COLUMNS)

        parser = NewsCollector()  # se reutiliza el mismo parseo que el RSS en vivo
        frames: list[pd.DataFrame] = []
        for index, timestamp in enumerate(timestamps, start=1):
            progress(f"Leyendo copia {index}/{len(timestamps)} del RSS ({timestamp})…")
            try:
                content = self.fetch_snapshot(timestamp)
                rows = parser._parse_feed(content, ARCHIVE_FEED_NAME)
            except BackfillError as exc:
                logger.warning("Se omite la copia %s: %s", timestamp, exc)
                continue
            if rows:
                frames.append(pd.DataFrame(rows, columns=NEWS_COLUMNS))
            time.sleep(self.delay_seconds)

        if not frames:
            return pd.DataFrame(columns=NEWS_COLUMNS)

        historical = deduplicate_news(pd.concat(frames, ignore_index=True))
        historical = historical.sort_values("published_at", ascending=False)
        logger.info(
            "Archivo web: %s copias, %s noticias únicas.", len(timestamps), len(historical)
        )
        return historical.reset_index(drop=True)

    def backfill(
        self,
        days: int = 180,
        max_snapshots: int = 60,
        collector: NewsCollector | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> pd.DataFrame:
        """Descarga el histórico y lo mezcla con el archivo de noticias crudas."""
        historical = self.fetch(days=days, max_snapshots=max_snapshots, progress=progress)
        if historical.empty:
            return historical

        collector = collector or NewsCollector()
        merged = collector.save_raw(historical)
        if progress:
            progress(f"Histórico combinado: {len(merged)} noticias en total.")
        return historical
