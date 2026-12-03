"""Pruebas del recolector de noticias (sin conexión a internet)."""

from __future__ import annotations

import pandas as pd
import pytest
import requests

from src.news_collector import (
    NewsCollector,
    NewsCollectionError,
    canonicalize_url,
    clean_html,
    deduplicate_news,
    filter_news,
    make_news_id,
    parse_entry_date,
)


class FakeResponse:
    """Respuesta HTTP mínima para simular requests."""

    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    """Sesión falsa: devuelve el XML del fixture."""

    def __init__(self, content: bytes):
        self.content = content
        self.calls = 0

    def get(self, *_args, **_kwargs):
        self.calls += 1
        return FakeResponse(self.content)


class BrokenSession:
    """Sesión que simula un fallo de red."""

    def get(self, *_args, **_kwargs):
        raise requests.ConnectionError("sin conexión")


def test_clean_html_quita_etiquetas_y_entidades():
    raw = "<![CDATA[<p>El <b>IPC</b> subió&nbsp;1.2% &amp; algo más</p>]]>"
    cleaned = clean_html(raw)
    assert "<" not in cleaned
    assert "IPC" in cleaned
    assert "&amp;" not in cleaned
    assert "1.2%" in cleaned
    assert clean_html(None) == ""


def test_canonicalize_url_elimina_tracking():
    url = "HTTPS://Expansion.mx/mercados/nota/?utm_source=x&id=7#top"
    assert canonicalize_url(url) == "https://expansion.mx/mercados/nota?id=7"
    assert canonicalize_url("") == ""


def test_make_news_id_es_estable():
    a = make_news_id("https://expansion.mx/a", "Titular")
    b = make_news_id("https://expansion.mx/a?utm_source=x", "Otro titular")
    assert a == b
    assert len(a) == 16


def test_parse_entry_date_utc():
    entry = {"published_parsed": (2026, 11, 2, 15, 0, 0, 0, 0, 0)}
    parsed = parse_entry_date(entry)
    assert parsed is not None
    assert parsed.year == 2026
    assert parsed.tzinfo is not None
    assert parse_entry_date({"published": "fecha inválida"}) is None


def test_parse_feed_deduplica_y_limpia(sample_rss_xml):
    collector = NewsCollector(feeds={"Expansión México": "https://example.test/rss"})
    rows = collector._parse_feed(sample_rss_xml, "Expansión México")
    assert len(rows) == 4
    frame = deduplicate_news(pd.DataFrame(rows))
    # El duplicado por URL con utm y por titular debe quedar en una fila.
    assert len(frame) == 3
    assert frame["published_at"].notna().sum() == 2  # una noticia no trae fecha
    assert frame["categories"].str.contains("Banxico").any()
    assert frame["description"].str.contains("IPC").any()


def test_collect_maneja_error_de_red():
    collector = NewsCollector(
        feeds={"Caído": "https://example.test/rss"}, session=BrokenSession()
    )
    result = collector.collect()
    assert result.empty
    assert len(collector.last_reports) == 1
    assert collector.last_reports[0].status == "error"
    assert "No fue posible" in collector.last_reports[0].message


def test_collect_ok_y_reporte(sample_rss_xml):
    session = FakeSession(sample_rss_xml)
    collector = NewsCollector(
        feeds={"Expansión México": "https://example.test/rss"}, session=session
    )
    result = collector.collect()
    assert len(result) == 3
    assert session.calls == 1
    assert collector.last_reports[0].status == "ok"
    assert collector.last_reports[0].entries == 4


def test_save_raw_conserva_historico_y_no_duplica(sample_rss_xml, tmp_path):
    path = tmp_path / "news.csv"
    collector = NewsCollector(
        feeds={"Expansión México": "https://example.test/rss"},
        session=FakeSession(sample_rss_xml),
        raw_path=path,
    )
    first = collector.collect_and_save()
    assert len(first) == 3
    assert path.exists()

    second = collector.collect_and_save()
    assert len(second) == 3  # mismas noticias, sin duplicados

    loaded = collector.load_history()
    assert len(loaded) == 3
    assert str(loaded["published_at"].dtype).startswith("datetime64")


def test_filter_news_por_categoria_y_texto(sample_rss_xml):
    collector = NewsCollector()
    frame = deduplicate_news(pd.DataFrame(collector._parse_feed(sample_rss_xml, "Expansión")))
    markets = filter_news(frame, categories=["Mercados"])
    assert len(markets) == 1
    search = filter_news(frame, search="inflación")
    assert len(search) == 1
    assert "Inflación" in search.iloc[0]["title"]


def test_feed_sin_entradas_no_rompe():
    collector = NewsCollector(
        feeds={"Vacío": "https://example.test/rss"},
        session=FakeSession(b"<?xml version='1.0'?><rss><channel></channel></rss>"),
    )
    result = collector.collect()
    assert result.empty
    assert collector.last_reports[0].status == "empty"
