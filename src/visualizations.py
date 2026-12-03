"""Gráficas de Plotly usadas por el dashboard.

Todas las funciones reciben DataFrames y devuelven un ``plotly.graph_objects.Figure``.
Si no hay datos, devuelven una figura con un mensaje en lugar de fallar.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import settings


def _empty_figure(message: str = "Sin datos disponibles") -> go.Figure:
    """Figura "vacía" pero presentable, con un mensaje explicativo."""
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=14, color="#64748b"),
    )
    figure.update_layout(
        template="plotly_white",
        height=320,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return figure


def _base_layout(figure: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Aplica el estilo común: fondo blanco, tipografía y márgenes."""
    figure.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(size=15, color=settings.COLORS["text"])),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        font=dict(family="Inter, Segoe UI, Arial", color=settings.COLORS["text"], size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="white", font_size=12),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    figure.update_xaxes(showgrid=False, linecolor=settings.COLORS["grid"])
    figure.update_yaxes(gridcolor=settings.COLORS["grid"], zeroline=False)
    return figure


# ---------------------------------------------------------------------------
# Distribución y evolución del sentimiento
# ---------------------------------------------------------------------------
def sentiment_distribution_figure(news: pd.DataFrame) -> go.Figure:
    """Dona con la proporción de noticias positivas, neutrales y negativas."""
    if news.empty or "label" not in news.columns:
        return _empty_figure("Aún no hay noticias clasificadas")

    counts = news["label"].astype(str).str.lower().value_counts()
    labels = ["Positivas", "Neutrales", "Negativas"]
    values = [int(counts.get("positive", 0)), int(counts.get("neutral", 0)), int(counts.get("negative", 0))]
    colors = [settings.COLORS["positive"], settings.COLORS["neutral"], settings.COLORS["negative"]]
    total = sum(values)

    figure = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.58,
            marker=dict(colors=colors, line=dict(color="white", width=2)),
            textinfo="percent",
            hovertemplate="%{label}: %{value} noticias (%{percent})<extra></extra>",
            sort=False,
        )
    )
    figure.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:11px'>noticias</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=18, color=settings.COLORS["text"]),
    )
    _base_layout(figure, "Distribución del sentimiento", height=340)
    figure.update_layout(showlegend=True, legend=dict(orientation="v", x=1.02, y=0.5))
    return figure


def sentiment_evolution_figure(
    daily: pd.DataFrame, rolling_window: int = settings.DEFAULT_ROLLING_WINDOW
) -> go.Figure:
    """Evolución diaria del indicador, con media móvil y conteos."""
    if daily.empty or "sentiment_index" not in daily.columns:
        return _empty_figure("Aún no hay indicador diario de sentimiento")

    data = daily.copy().sort_values("date")
    data["date"] = pd.to_datetime(data["date"])

    figure = make_subplots(specs=[[{"secondary_y": True}]])
    if "n_positive" in data.columns:
        figure.add_trace(
            go.Bar(
                x=data["date"],
                y=data["n_positive"],
                name="Noticias positivas",
                marker_color=settings.COLORS["positive"],
                opacity=0.75,
                hovertemplate="%{x|%d %b %Y}<br>Positivas: %{y}<extra></extra>",
            ),
            secondary_y=True,
        )
        figure.add_trace(
            go.Bar(
                x=data["date"],
                y=-data["n_negative"],
                name="Noticias negativas",
                marker_color=settings.COLORS["negative"],
                opacity=0.75,
                hovertemplate="%{x|%d %b %Y}<br>Negativas: %{customdata}<extra></extra>",
                customdata=data["n_negative"],
            ),
            secondary_y=True,
        )

    figure.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["sentiment_index"],
            name="Índice diario",
            mode="lines+markers",
            line=dict(color=settings.COLORS["sentiment"], width=1.5),
            marker=dict(size=5),
            hovertemplate="%{x|%d %b %Y}<br>Sentimiento: %{y:+.2f}<extra></extra>",
        ),
        secondary_y=False,
    )

    rolling = data["sentiment_index"].rolling(rolling_window, min_periods=1).mean()
    figure.add_trace(
        go.Scatter(
            x=data["date"],
            y=rolling,
            name=f"Media móvil ({rolling_window} días)",
            mode="lines",
            line=dict(color=settings.COLORS["accent"], width=3, dash="dot"),
            hovertemplate="%{x|%d %b %Y}<br>Media: %{y:+.2f}<extra></extra>",
        ),
        secondary_y=False,
    )

    _base_layout(figure, "Evolución del sentimiento", height=400)
    figure.update_yaxes(
        title_text="Índice de sentimiento (-1 a +1)", range=[-1.05, 1.05], secondary_y=False
    )
    figure.update_yaxes(title_text="Número de noticias", showgrid=False, secondary_y=True)
    figure.add_hline(y=0, line_color="#cbd5e1", line_width=1, secondary_y=False)
    return figure


# ---------------------------------------------------------------------------
# Mercado
# ---------------------------------------------------------------------------
def market_performance_figure(prices: pd.DataFrame, index_name: str = "") -> go.Figure:
    """Evolución del índice normalizada a 100 al inicio del periodo."""
    if prices.empty or "close" not in prices.columns:
        return _empty_figure("Aún no hay precios descargados")

    data = prices.copy().sort_values("date")
    data["date"] = pd.to_datetime(data["date"])
    base = float(data["close"].iloc[0])
    normalized = data["close"] / base * 100

    figure = go.Figure(
        go.Scatter(
            x=data["date"],
            y=normalized,
            mode="lines",
            name=index_name or "Índice",
            line=dict(color=settings.COLORS["market"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(29, 78, 216, 0.08)",
            hovertemplate="%{x|%d %b %Y}<br>Nivel: %{customdata:,.2f}<extra></extra>",
            customdata=data["close"],
        )
    )
    _base_layout(figure, f"Rendimiento del índice {index_name}".strip(), height=360)
    figure.update_yaxes(title_text="Base 100 = inicio del periodo")
    return figure


def sentiment_vs_market_figure(data: pd.DataFrame, index_name: str = "") -> go.Figure:
    """Compara el sentimiento diario con el rendimiento porcentual del índice."""
    if data.empty or "sentiment_index" not in data.columns or "daily_return_pct" not in data.columns:
        return _empty_figure("Se necesitan sentimiento y rendimientos para comparar")

    dataset = data.copy().sort_values("date")
    dataset["date"] = pd.to_datetime(dataset["date"])

    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Bar(
            x=dataset["date"],
            y=dataset["sentiment_index"],
            name="Sentimiento",
            marker_color=np.where(
                dataset["sentiment_index"] >= 0,
                settings.COLORS["positive"],
                settings.COLORS["negative"],
            ),
            opacity=0.55,
            hovertemplate="%{x|%d %b %Y}<br>Sentimiento: %{y:+.2f}<extra></extra>",
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=dataset["date"],
            y=dataset["daily_return_pct"],
            name=f"Rendimiento {index_name}".strip(),
            mode="lines+markers",
            line=dict(color=settings.COLORS["market"], width=2),
            marker=dict(size=4),
            hovertemplate="%{x|%d %b %Y}<br>Rendimiento: %{y:+.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )

    _base_layout(figure, "Sentimiento vs. mercado", height=400)
    figure.update_yaxes(title_text="Índice de sentimiento", range=[-1.05, 1.05], secondary_y=False)
    figure.update_yaxes(title_text="Rendimiento diario (%)", showgrid=False, secondary_y=True)
    figure.add_hline(y=0, line_color="#cbd5e1", line_width=1, secondary_y=False)
    return figure


# ---------------------------------------------------------------------------
# Estadística
# ---------------------------------------------------------------------------
def scatter_regression_figure(
    data: pd.DataFrame,
    sentiment_column: str = "sentiment_index",
    return_column: str = "daily_return_pct",
    slope: float | None = None,
    intercept: float | None = None,
    index_name: str = "",
) -> go.Figure:
    """Diagrama de dispersión con la recta estimada por la regresión."""
    if data.empty or sentiment_column not in data.columns or return_column not in data.columns:
        return _empty_figure("No hay datos suficientes para la dispersión")

    dataset = data[[sentiment_column, return_column]].dropna()
    if dataset.empty:
        return _empty_figure("No hay datos suficientes para la dispersión")

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=dataset[sentiment_column],
            y=dataset[return_column],
            mode="markers",
            name="Días observados",
            marker=dict(
                size=8,
                color=settings.COLORS["market"],
                opacity=0.55,
                line=dict(width=1, color="white"),
            ),
            hovertemplate=(
                "Sentimiento: %{x:+.2f}<br>Rendimiento: %{y:+.2f}%<extra></extra>"
            ),
        )
    )

    if slope is not None and intercept is not None and np.isfinite(slope):
        x_values = np.linspace(dataset[sentiment_column].min(), dataset[sentiment_column].max(), 50)
        y_values = intercept + slope * x_values
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                name="Recta estimada",
                line=dict(color=settings.COLORS["negative"], width=2.5),
                hoverinfo="skip",
            )
        )

    _base_layout(figure, "Dispersión: sentimiento y rendimiento", height=380)
    figure.update_xaxes(title_text="Índice de sentimiento")
    figure.update_yaxes(title_text=f"Rendimiento diario {index_name} (%)".strip())
    return figure


def lag_correlation_figure(lags: list | pd.DataFrame) -> go.Figure:
    """Barras de correlación por rezago (0 = mismo día)."""
    if isinstance(lags, pd.DataFrame):
        table = lags.copy()
    else:
        table = pd.DataFrame([lag.as_dict() for lag in lags])
    if table.empty:
        return _empty_figure("No hay rezagos calculados")

    table = table.dropna(subset=["coefficient"])
    if table.empty:
        return _empty_figure("No hay rezagos con suficientes observaciones")

    colors = np.where(
        table["coefficient"] >= 0, settings.COLORS["positive"], settings.COLORS["negative"]
    )
    opacities = [
        0.95 if bool(sig) else 0.45 for sig in table.get("significant", [False] * len(table))
    ]
    figure = go.Figure(
        go.Bar(
            x=table["lag"],
            y=table["coefficient"],
            marker=dict(color=colors, opacity=opacities),
            text=[f"p={p:.2f}" for p in table["p_value"]],
            textposition="outside",
            hovertemplate=(
                "Rezago %{x} días<br>Correlación: %{y:+.3f}<br>%{text}<extra></extra>"
            ),
        )
    )
    _base_layout(figure, "Correlación por rezago", height=360)
    figure.update_xaxes(title_text="Días de rezago (0 = mismo día)", dtick=1)
    figure.update_yaxes(title_text="Coeficiente de correlación", range=[-1.05, 1.05])
    figure.add_hline(y=0, line_color="#cbd5e1", line_width=1)
    return figure


def confidence_histogram_figure(news: pd.DataFrame) -> go.Figure:
    """Histograma de la confianza del modelo de sentimiento."""
    if news.empty or "confidence" not in news.columns:
        return _empty_figure("No hay confianza calculada")

    figure = go.Figure(
        go.Histogram(
            x=news["confidence"].dropna(),
            nbinsx=20,
            marker_color=settings.COLORS["sentiment"],
            opacity=0.75,
            hovertemplate="Confianza %{x:.2f}<br>Noticias: %{y}<extra></extra>",
        )
    )
    _base_layout(figure, "Confianza del modelo", height=320)
    figure.update_xaxes(title_text="Probabilidad de la clase elegida", range=[0, 1])
    figure.update_yaxes(title_text="Número de noticias")
    return figure


def category_sentiment_figure(news: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Sentimiento promedio por categoría (solo categorías con datos)."""
    if news.empty or "categories" not in news.columns or "label" not in news.columns:
        return _empty_figure("No hay categorías para analizar")

    exploded = news.assign(
        category=news["categories"].fillna("").astype(str).str.split("|")
    ).explode("category")
    exploded = exploded[exploded["category"].str.strip() != ""]
    if exploded.empty:
        return _empty_figure("No hay categorías para analizar")

    exploded["score"] = exploded["label"].map({"positive": 1, "neutral": 0, "negative": -1})
    summary = (
        exploded.groupby("category")
        .agg(score=("score", "mean"), n=("score", "size"))
        .query("n >= 2")
        .sort_values("score")
        .tail(top_n)
        .reset_index()
    )
    if summary.empty:
        return _empty_figure("Aún no hay suficientes noticias por categoría")

    colors = np.where(
        summary["score"] >= 0, settings.COLORS["positive"], settings.COLORS["negative"]
    )
    figure = go.Figure(
        go.Bar(
            x=summary["score"],
            y=summary["category"],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}<br>Sentimiento medio: %{x:+.2f}<extra></extra>",
        )
    )
    _base_layout(figure, "Sentimiento medio por categoría", height=max(320, 28 * len(summary)))
    figure.update_xaxes(title_text="Sentimiento medio (-1 a +1)", range=[-1, 1])
    figure.update_yaxes(title_text="")
    return figure


def rolling_volatility_figure(prices: pd.DataFrame, index_name: str = "") -> go.Figure:
    """Volatilidad anualizada de 21 días (para contextualizar el riesgo)."""
    if prices.empty or "rolling_volatility_pct" not in prices.columns:
        return _empty_figure("No hay volatilidad calculada")

    data = prices.copy().sort_values("date")
    figure = go.Figure(
        go.Scatter(
            x=pd.to_datetime(data["date"]),
            y=data["rolling_volatility_pct"],
            mode="lines",
            line=dict(color=settings.COLORS["accent"], width=2),
            fill="tozeroy",
            fillcolor="rgba(245, 158, 11, 0.12)",
            hovertemplate="%{x|%d %b %Y}<br>Volatilidad: %{y:.2f}%<extra></extra>",
            name="Volatilidad anualizada",
        )
    )
    _base_layout(figure, f"Volatilidad de {index_name}".strip(), height=300)
    figure.update_yaxes(title_text="% anualizado")
    return figure
