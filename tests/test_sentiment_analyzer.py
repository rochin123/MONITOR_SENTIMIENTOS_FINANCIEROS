"""Pruebas del análisis de sentimiento (léxico, caché e indicador diario)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import sentiment_analyzer as sa


def test_lexico_positivo_negativo_neutral():
    positive = sa.classify_with_lexicon("La bolsa sube con fuerza y las ganancias son récord")
    negative = sa.classify_with_lexicon("Crisis y desplome: pérdidas récord en el mercado")
    neutral = sa.classify_with_lexicon("La empresa presentó su informe trimestral")

    assert positive.label == "positive"
    assert negative.label == "negative"
    assert neutral.label == "neutral"
    assert positive.prob_positive > positive.prob_negative
    assert negative.prob_negative > negative.prob_positive
    assert neutral.prob_neutral > 0.5


def test_negacion_invierte_el_sentimiento():
    """'no crece' no debería clasificarse como positivo."""
    normal = sa.classify_with_lexicon("La economía crece y genera empleo")
    negated = sa.classify_with_lexicon("La economía no crece y no genera empleo")
    assert normal.label == "positive"
    assert negated.label == "negative"


def test_probabilidades_suman_uno():
    prediction = sa.classify_with_lexicon("El peso cae por la incertidumbre")
    total = prediction.prob_positive + prediction.prob_negative + prediction.prob_neutral
    assert total == pytest.approx(1.0, abs=1e-6)
    assert 0 <= prediction.confidence <= 1


def test_analyze_respeta_orden_y_columnas():
    analyzer = sa.SentimentAnalyzer(backend="lexicon", use_cache=False)
    texts = ["Ganancias récord", "", "Desplome y crisis"]
    result = analyzer.analyze(texts)

    assert list(result.columns) == [
        "label", "confidence", "prob_positive", "prob_negative", "prob_neutral",
    ]
    assert len(result) == 3
    assert result.loc[0, "label"] == "positive"
    assert result.loc[1, "label"] == "neutral"
    assert result.loc[2, "label"] == "negative"
    assert result["prob_positive"].between(0, 1).all()


def test_cache_evita_recalcular(tmp_path, monkeypatch):
    cache_path = tmp_path / "cache.csv"
    analyzer = sa.SentimentAnalyzer(
        backend="lexicon", cache_path=cache_path, use_cache=True
    )
    first = analyzer.analyze(["La bolsa sube", "La bolsa sube"])
    assert cache_path.exists()
    assert len(first) == 2
    assert first.iloc[0]["label"] == first.iloc[1]["label"]

    calls = {"count": 0}

    def fake_classifier(_text):
        calls["count"] += 1
        raise AssertionError("No debería llamarse: el resultado está en caché")

    monkeypatch.setattr(sa, "classify_with_lexicon", fake_classifier)
    second_analyzer = sa.SentimentAnalyzer(
        backend="lexicon", cache_path=cache_path, use_cache=True
    )
    second = second_analyzer.analyze(["La bolsa sube"])
    assert calls["count"] == 0
    assert second.iloc[0]["label"] == first.iloc[0]["label"]


def test_analyze_dataframe_usa_descripcion_si_falta_titular():
    analyzer = sa.SentimentAnalyzer(backend="lexicon", use_cache=False)
    news = pd.DataFrame(
        {
            "title": ["", "Nota normal"],
            "description": ["Crisis y pérdidas en el mercado", "Sin señales claras"],
        }
    )
    result = analyzer.analyze_dataframe(news)
    assert "label" in result.columns
    assert result.loc[0, "label"] == "negative"
    assert len(result) == 2


def test_daily_sentiment_formula(sample_news_frame):
    daily = sa.compute_daily_sentiment(sample_news_frame)
    # 2026-11-02: 1 positiva y 1 negativa => 0.0
    first = daily[daily["date"] == pd.Timestamp("2026-11-02")].iloc[0]
    assert first["n_news"] == 2
    assert first["sentiment_index"] == pytest.approx(0.0)

    # 2026-11-04: 1 negativa => -1
    fourth = daily[daily["date"] == pd.Timestamp("2026-11-04")].iloc[0]
    assert fourth["sentiment_index"] == pytest.approx(-1.0)
    assert daily["sentiment_index"].between(-1, 1).all()
    assert daily["n_news"].sum() == 5


def test_daily_sentiment_vacio():
    empty = pd.DataFrame(columns=["published_at", "label"])
    result = sa.compute_daily_sentiment(empty)
    assert result.empty
    assert "sentiment_index" in result.columns


def test_daily_sentiment_con_zona_horaria():
    news = pd.DataFrame(
        {
            "published_at": pd.to_datetime(["2026-11-05T23:30:00Z"], utc=True),
            "label": ["positive"],
            "confidence": [0.9],
        }
    )
    daily = sa.compute_daily_sentiment(news)
    assert len(daily) == 1
    assert daily.iloc[0]["sentiment_index"] == 1.0


def test_summary_y_rolling(sample_news_frame):
    summary = sa.sentiment_summary(sample_news_frame)
    assert summary["n_news"] == 5
    assert summary["positive"] == 2
    assert summary["negative"] == 2
    assert summary["sentiment_index"] == pytest.approx(0.0)

    daily = sa.compute_daily_sentiment(sample_news_frame)
    rolling = sa.add_rolling_sentiment(daily, window=2)
    assert "sentiment_rolling" in rolling.columns
    assert rolling["sentiment_rolling"].notna().all()


def test_summary_vacio():
    summary = sa.sentiment_summary(pd.DataFrame())
    assert summary["n_news"] == 0
    assert summary["sentiment_index"] == 0.0
