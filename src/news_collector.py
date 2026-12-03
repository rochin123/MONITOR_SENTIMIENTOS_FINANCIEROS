"""Recolección de noticias financieras desde feeds RSS.

El módulo hace cuatro cosas:

1. Descarga el XML del feed con ``requests`` (con tiempo de espera y User-Agent).
2. Lo interpreta con ``feedparser``.
3. Limpia los campos (HTML, espacios, URLs de rastreo).
4. Guarda un histórico en CSV sin duplicados.

La descarga y el parseo están separados a propósito: así las pruebas pueden
usar un XML local sin conectarse a internet.
"""

from __future__ import annotations

import calendar
import hashlib
import html
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterable, Sequence
from urllib.parse import urlsplit, urlunsplit

import feedparser
import pandas as pd
import requests

from config import settings

logger = logging.getLogger(__name__)

# Columnas estándar de la tabla de noticias. Mantener el mismo orden en todo
# el proyecto evita errores al concatenar archivos históricos.
NEWS_COLUMNS: list[str] = [
    "news_id",
    "title",
    "description",
    "url",
    "canonical_url",
    "published_at",
    "feed",
    "categories",
    "collected_at",
]

# Etiquetas HTML y bloques CDATA que suelen venir dentro de <description>.
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CDATA_RE = re.compile(r"<!\[CDATA\[(.*?)\]\]>", flags=re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")

# Parámetros de campaña que no cambian el contenido de la nota.
_TRACKING_PREFIXES = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "ref")


class NewsCollectionError(RuntimeError):
    """Error controlado cuando un feed no se puede descargar o interpretar."""


@dataclass
class FeedReport:
    """Resultado de intentar leer un feed (se muestra en la interfaz)."""

    feed: str
    url: str
    status: str  # "ok", "empty" o "error"
    entries: int = 0
    message: str = ""


def clean_html(raw_text: str | None) -> str:
    """Quita etiquetas HTML, decodifica entidades y normaliza espacios.

    Sirve tanto para los resúmenes de RSS como para cualquier texto que
    llegue con formato. Si el valor es nulo devuelve una cadena vacía.
    """
    if raw_text is None or (isinstance(raw_text, float) and pd.isna(raw_text)):
        return ""
    text = str(raw_text)
    # Algunos feeds entregan el contenido dentro de CDATA.
    text = _CDATA_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def canonicalize_url(url: str | None) -> str:
    """Devuelve una versión "limpia" de la URL para detectar duplicados.

    - Pasa el dominio a minúsculas.
    - Elimina parámetros de rastreo (utm_*, fbclid, etc.).
    - Quita la barra final y el fragmento (#seccion).

    No descarga nada: solo manipula texto.
    """
    if not url:
        return ""
    url = str(url).strip()
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        return url.lower()

    # Filtramos los parámetros de tracking conservando el resto.
    kept_params = []
    for chunk in parts.query.split("&"):
        if not chunk:
            continue
        key = chunk.split("=", 1)[0].lower()
        if any(key.startswith(prefix) for prefix in _TRACKING_PREFIXES):
            continue
        kept_params.append(chunk)

    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/")
    scheme = parts.scheme.lower()
    return urlunsplit((scheme, netloc, path, "&".join(kept_params), ""))


def make_news_id(url: str | None, title: str) -> str:
    """Genera un identificador estable a partir de la URL (o del titular).

    Se usa SHA-1 truncado a 16 caracteres: es corto, legible y suficiente
    para deduplicar unas cuantas decenas de miles de noticias.
    """
    base = canonicalize_url(url) or _WHITESPACE_RE.sub(" ", title or "").strip().lower()
    return hashlib.sha1(base.encode("utf-8", errors="ignore")).hexdigest()[:16]


def parse_entry_date(entry: dict) -> datetime | None:
    """Obtiene la fecha de publicación de una entrada RSS en UTC.

    ``feedparser`` normalmente entrega ``published_parsed`` (un
    ``struct_time`` ya en UTC). Si no existe, se intenta con el texto
    original usando ``email.utils.parsedate_to_datetime``.
    """
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc)
            except (OverflowError, ValueError, TypeError):
                continue

    raw = entry.get("published") or entry.get("updated") or entry.get("created")
    if raw:
        try:
            parsed_dt = parsedate_to_datetime(str(raw))
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
            return parsed_dt.astimezone(timezone.utc)
        except (TypeError, ValueError):
            return None
    return None


def extract_categories(entry: dict) -> str:
    """Une las categorías de la entrada con ``|`` (formato fácil de filtrar)."""
    tags = entry.get("tags") or []
    names: list[str] = []
    for tag in tags:
        term = tag.get("term") if isinstance(tag, dict) else str(tag)
        if term:
            term = clean_html(term)
            if term and term not in names:
                names.append(term)
    return "|".join(names)


class NewsCollector:
    """Descarga, limpia y almacena noticias de uno o varios feeds RSS."""

    def __init__(
        self,
        feeds: dict[str, str] | None = None,
        timeout: int = settings.DEFAULT_FEED_TIMEOUT,
        user_agent: str = settings.USER_AGENT,
        raw_path: Path | str = settings.NEWS_RAW_PATH,
        session: requests.Session | None = None,
    ) -> None:
        self.feeds = dict(feeds or settings.RSS_FEEDS)
        self.timeout = timeout
        self.user_agent = user_agent
        self.raw_path = Path(raw_path)
        self.session = session or requests.Session()
        self.last_reports: list[FeedReport] = []

    # ------------------------------------------------------------------
    # Descarga y parseo
    # ------------------------------------------------------------------
    def _fetch_bytes(self, url: str) -> bytes:
        """Descarga el XML del feed y devuelve los bytes.

        Se controla el tiempo de espera para que la app no se quede colgada
        si el sitio no responde.
        """
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.8",
        }
        try:
            response = self.session.get(url, headers=headers, timeout=self.timeout)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise NewsCollectionError(
                f"No fue posible descargar el feed {url}: {exc}"
            ) from exc

        if not response.content:
            raise NewsCollectionError(f"El feed {url} respondió vacío.")
        return response.content

    def _parse_feed(self, content: bytes, feed_name: str) -> list[dict]:
        """Convierte el XML en una lista de diccionarios con columnas estándar."""
        parsed = feedparser.parse(content)
        entries = parsed.get("entries", [])

        # feedparser no lanza excepciones: avisa con ``bozo``. Si además no
        # hay entradas, consideramos que el feed está roto.
        if parsed.get("bozo") and not entries:
            raise NewsCollectionError(
                f"El feed {feed_name} no tiene un XML válido: "
                f"{parsed.get('bozo_exception')}"
            )

        collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows: list[dict] = []
        for entry in entries:
            title = clean_html(entry.get("title"))
            if not title:
                continue  # sin titular no hay nada que analizar
            link = (entry.get("link") or "").strip()
            published = parse_entry_date(entry)
            rows.append(
                {
                    "news_id": make_news_id(link, title),
                    "title": title,
                    "description": clean_html(
                        entry.get("summary") or entry.get("description")
                    )[:600],
                    "url": link,
                    "canonical_url": canonicalize_url(link),
                    "published_at": published,
                    "feed": feed_name,
                    "categories": extract_categories(entry),
                    "collected_at": collected_at,
                }
            )
        return rows

    # ------------------------------------------------------------------
    # Recolección completa
    # ------------------------------------------------------------------
    def collect(self) -> pd.DataFrame:
        """Recorre todos los feeds configurados y devuelve un DataFrame.

        Los errores de un feed no interrumpen a los demás: se guardan en
        ``self.last_reports`` para mostrarlos en el dashboard.
        """
        frames: list[pd.DataFrame] = []
        self.last_reports = []

        for feed_name, url in self.feeds.items():
            try:
                content = self._fetch_bytes(url)
                rows = self._parse_feed(content, feed_name)
            except NewsCollectionError as exc:
                logger.warning("Feed %s falló: %s", feed_name, exc)
                self.last_reports.append(
                    FeedReport(feed=feed_name, url=url, status="error", message=str(exc))
                )
                continue

            status = "ok" if rows else "empty"
            self.last_reports.append(
                FeedReport(feed=feed_name, url=url, status=status, entries=len(rows))
            )
            if rows:
                frames.append(pd.DataFrame(rows, columns=NEWS_COLUMNS))

        if not frames:
            return pd.DataFrame(columns=NEWS_COLUMNS)

        news = pd.concat(frames, ignore_index=True)
        news = deduplicate_news(news)
        return news.sort_values("published_at", ascending=False).reset_index(drop=True)

    def collect_and_save(self) -> pd.DataFrame:
        """Recolecta y mezcla el resultado con el histórico en disco."""
        fresh = self.collect()
        if fresh.empty:
            logger.warning("No se obtuvieron noticias nuevas; se conserva el histórico.")
            return self.load_history()
        return self.save_raw(fresh)

    # ------------------------------------------------------------------
    # Persistencia
    # ------------------------------------------------------------------
    def load_history(self, path: Path | str | None = None) -> pd.DataFrame:
        """Lee el histórico de noticias y normaliza los tipos de datos."""
        file_path = Path(path or self.raw_path)
        if not file_path.exists():
            return pd.DataFrame(columns=NEWS_COLUMNS)

        try:
            history = pd.read_csv(file_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            logger.warning("No se pudo leer %s: %s", file_path, exc)
            return pd.DataFrame(columns=NEWS_COLUMNS)

        for column in NEWS_COLUMNS:
            if column not in history.columns:
                history[column] = ""
        history["published_at"] = pd.to_datetime(
            history["published_at"], errors="coerce", utc=True
        )
        return history[NEWS_COLUMNS]

    def save_raw(
        self, news: pd.DataFrame, path: Path | str | None = None
    ) -> pd.DataFrame:
        """Guarda las noticias sin duplicados, conservando el histórico previo.

        El archivo se escribe primero en un temporal y luego se reemplaza:
        así una interrupción no deja el CSV a medias.
        """
        file_path = Path(path or self.raw_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        history = self.load_history(file_path)
        combined = pd.concat([history, news], ignore_index=True)
        combined = deduplicate_news(combined)
        combined = combined.sort_values("published_at", ascending=False)

        # Las fechas se guardan en formato ISO 8601 (UTC) para que el CSV sea
        # legible y sin ambigüedades.
        to_save = combined.copy()
        to_save["published_at"] = pd.to_datetime(
            to_save["published_at"], errors="coerce", utc=True
        ).dt.strftime("%Y-%m-%dT%H:%M:%S%z")
        for column in ("categories", "description", "title", "feed", "url", "canonical_url"):
            to_save[column] = to_save[column].fillna("")

        temp_path = file_path.with_suffix(file_path.suffix + ".tmp")
        to_save[NEWS_COLUMNS].to_csv(temp_path, index=False, encoding="utf-8-sig")
        temp_path.replace(file_path)
        logger.info("Guardadas %s noticias en %s", len(to_save), file_path)
        return combined.reset_index(drop=True)


def deduplicate_news(news: pd.DataFrame) -> pd.DataFrame:
    """Elimina noticias repetidas por identificador y por titular.

    Un mismo artículo puede aparecer con pequeñas variantes de URL; por eso
    se comparan dos claves: ``news_id`` y el titular en minúsculas.
    """
    if news.empty:
        return news

    work = news.copy()
    work["title"] = work["title"].fillna("").astype(str).str.strip()
    work["news_id"] = work["news_id"].fillna("").astype(str)
    work["_title_key"] = work["title"].str.lower().str.replace(r"\s+", " ", regex=True)

    # Conservamos la fila más reciente (por collected_at) de cada duplicado.
    if "collected_at" in work.columns:
        work = work.sort_values("collected_at", ascending=False)

    work = work.drop_duplicates(subset=["news_id"], keep="first")
    work = work.drop_duplicates(subset=["_title_key"], keep="first")
    work = work.drop(columns=["_title_key"])
    return work.reset_index(drop=True)


def filter_news(
    news: pd.DataFrame,
    categories: Sequence[str] | None = None,
    keywords: Iterable[str] | None = None,
    search: str | None = None,
) -> pd.DataFrame:
    """Filtra noticias por categoría, palabras clave o texto libre.

    Es una función auxiliar pensada para el dashboard y el cuaderno de
    análisis; no modifica el archivo original.
    """
    if news.empty:
        return news

    result = news.copy()
    mask = pd.Series(True, index=result.index)

    if categories:
        category_text = result.get("categories", pd.Series("", index=result.index)).fillna("")
        mask &= category_text.apply(
            lambda value: any(cat.lower() in str(value).lower() for cat in categories)
        )

    if keywords:
        haystack = (
            result.get("title", "").fillna("")
            + " "
            + result.get("description", "").fillna("")
        ).str.lower()
        mask &= haystack.apply(lambda text: any(word.lower() in text for word in keywords))

    if search:
        needle = search.lower().strip()
        haystack = (
            result.get("title", "").fillna("")
            + " "
            + result.get("description", "").fillna("")
        ).str.lower()
        mask &= haystack.str.contains(re.escape(needle), na=False)

    return result[mask].reset_index(drop=True)
