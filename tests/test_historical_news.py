"""Pruebas del backfill histórico del RSS vía Internet Archive (simulado)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.historical_news import (
    ARCHIVE_FEED_NAME,
    WaybackRssCollector,
)
from src.news_collector import NewsCollector


class FakeResponse:
    def __init__(self, payload=None, content: bytes = b"", status_code: int = 200):
        self._payload = payload
        self.content = content
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class FakeSession:
    def __init__(self, snapshots: list[str], rss_content: bytes):
        self.snapshots = snapshots
        self.rss_content = rss_content
        self.cdx_calls = 0
        self.snapshot_calls: list[str] = []

    def get(self, url, params=None, **_kwargs):
        if "cdx" in url:
            self.cdx_calls += 1
            return FakeResponse(
                payload=[["timestamp", "original"]]
                + [[timestamp, "expansion.mx/rss"] for timestamp in self.snapshots]
            )
        self.snapshot_calls.append(url)
        return FakeResponse(content=self.rss_content)


def test_list_snapshots(sample_rss_xml):
    session = FakeSession(["20260901000000", "20261001000000"], sample_rss_xml)
    collector = WaybackRssCollector(session=session)
    snapshots = collector.list_snapshots(days=180)
    assert snapshots == ["20260901000000", "20261001000000"]
    assert session.cdx_calls == 1


def test_fetch_deduplica_copias(sample_rss_xml):
    session = FakeSession(["20260901000000", "20261001000000"], sample_rss_xml)
    collector = WaybackRssCollector(session=session, delay_seconds=0)
    frame = collector.fetch(days=180)

    # El fixture tiene 4 entradas y 3 noticias únicas; al repetir la misma
    # copia dos veces la deduplicación debe dejar 3.
    assert len(frame) == 3
    assert set(frame["feed"]) == {ARCHIVE_FEED_NAME}
    assert frame["published_at"].notna().sum() == 2
    assert len(session.snapshot_calls) == 2


def test_fetch_sin_copias():
    session = FakeSession([], b"")
    collector = WaybackRssCollector(session=session)
    frame = collector.fetch(days=30)
    assert frame.empty
    assert "title" in frame.columns


def test_backfill_mezcla_con_historico(tmp_path, sample_rss_xml):
    session = FakeSession(["20260901000000"], sample_rss_xml)
    collector = WaybackRssCollector(session=session, delay_seconds=0)
    news_path = tmp_path / "news.csv"
    news_collector = NewsCollector(raw_path=news_path)

    historical = collector.backfill(days=90, collector=news_collector)
    assert len(historical) == 3
    assert news_path.exists()

    saved = pd.read_csv(news_path)
    assert len(saved) == 3
    assert set(saved["feed"]) == {ARCHIVE_FEED_NAME}


def test_snapshot_invalido_se_omite(sample_rss_xml):
    class MixedSession(FakeSession):
        def get(self, url, params=None, **kwargs):
            if "cdx" in url:
                return super().get(url, params, **kwargs)
            self.snapshot_calls.append(url)
            if len(self.snapshot_calls) == 1:
                return FakeResponse(content=b"<html>no es un feed</html>")
            return FakeResponse(content=sample_rss_xml)

    session = MixedSession(["20260901000000", "20260902000000"], sample_rss_xml)
    collector = WaybackRssCollector(session=session, delay_seconds=0)
    frame = collector.fetch(days=90)
    assert len(frame) == 3
    # La copia inválida se intenta dos veces y luego se pasa a la siguiente.
    assert len(session.snapshot_calls) == 3
