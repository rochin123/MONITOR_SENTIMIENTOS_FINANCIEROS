"""Dashboard interactivo de Financial News Sentiment Monitor.

Ejecutar con:

    streamlit run app.py

La app NO contiene la lógica de negocio: solo lee los CSV generados por
``src.pipeline`` y los presenta. Así el análisis se puede reproducir desde
la terminal y el dashboard queda como capa de visualización.
"""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import streamlit as st

from config import settings
from src.data_processor import DataProcessingError, filter_by_date
from src.economic_analysis import AnalysisError, lags_to_dataframe, run_full_analysis
from src.market_data import market_summary
from src.pipeline import PipelineError, run_pipeline
from src.sentiment_analyzer import SentimentAnalyzer, sentiment_summary
from src.visualizations import (
    category_sentiment_figure,
    confidence_histogram_figure,
    lag_correlation_figure,
    market_performance_figure,
    rolling_volatility_figure,
    scatter_regression_figure,
    sentiment_distribution_figure,
    sentiment_evolution_figure,
    sentiment_vs_market_figure,
)

# ---------------------------------------------------------------------------
# Configuración de la página y estilos
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=settings.APP_TITLE,
    page_icon=settings.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
    .block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1400px; }
    #MainMenu, footer { visibility: hidden; }

    .hero {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #4c1d95 100%);
        border-radius: 18px; padding: 26px 32px; color: white; margin-bottom: 22px;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.18);
    }
    .hero h1 { font-size: 1.9rem; margin: 0 0 6px 0; font-weight: 800; letter-spacing: -0.02em; }
    .hero p { margin: 0; opacity: 0.86; font-size: 0.98rem; }
    .hero .pill {
        display: inline-block; margin-top: 12px; margin-right: 8px; padding: 4px 10px;
        border-radius: 999px; background: rgba(255,255,255,0.14); font-size: 0.75rem;
        letter-spacing: 0.02em;
    }

    .kpi-card {
        background: white; border: 1px solid #e2e8f0; border-radius: 14px;
        padding: 16px 18px; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .kpi-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;
                 color: #64748b; font-weight: 600; margin-bottom: 4px; }
    .kpi-value { font-size: 1.55rem; font-weight: 700; color: #0f172a; line-height: 1.15; }
    .kpi-delta { font-size: 0.78rem; color: #64748b; margin-top: 4px; }
    .kpi-positive { color: #16a34a; }
    .kpi-negative { color: #dc2626; }

    .insight {
        border-left: 4px solid #7c3aed; background: #faf5ff; border-radius: 10px;
        padding: 14px 18px; font-size: 0.92rem; color: #3b0764; margin: 10px 0 4px 0;
    }
    .section-title { font-size: 1.05rem; font-weight: 700; color: #0f172a; margin: 18px 0 8px 0; }
    .muted { color: #64748b; font-size: 0.82rem; }

    .badge { padding: 3px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }
    .badge-positive { background: #dcfce7; color: #166534; }
    .badge-negative { background: #fee2e2; color: #991b1b; }
    .badge-neutral { background: #f1f5f9; color: #475569; }

    .news-card {
        border: 1px solid #e2e8f0; border-radius: 12px; padding: 12px 16px;
        margin-bottom: 8px; background: white;
    }
    .news-title { font-weight: 600; color: #0f172a; font-size: 0.95rem; }
    .news-meta { color: #64748b; font-size: 0.78rem; margin-top: 4px; }

    div[data-testid="stSidebar"] { background: #f8fafc; }
    div[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
    .stButton>button { border-radius: 9px; font-weight: 600; }
    .stDownloadButton>button { border-radius: 9px; }
    div[data-testid="stMetric"] { background: white; border: 1px solid #e2e8f0;
                                 border-radius: 12px; padding: 10px 14px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Carga de datos (con caché por fecha de modificación)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_csv(path: str, modified_at: float) -> pd.DataFrame:
    """Lee un CSV. ``modified_at`` solo sirve para invalidar la caché."""
    del modified_at
    return pd.read_csv(path)


def _load_news() -> pd.DataFrame:
    path = settings.NEWS_SENTIMENT_PATH
    if not path.exists():
        return pd.DataFrame()
    data = _read_csv(str(path), path.stat().st_mtime)
    if "published_at" in data.columns:
        data["published_at"] = pd.to_datetime(data["published_at"], errors="coerce", utc=True)
    return data


def _load_dataset(index_name: str) -> pd.DataFrame:
    ticker = settings.MARKET_INDICES[index_name]
    path = settings.analysis_dataset_path(ticker)
    if not path.exists():
        return pd.DataFrame()
    data = _read_csv(str(path), path.stat().st_mtime)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    return data.dropna(subset=["date"]).sort_values("date")


def _load_daily(index_name: str) -> pd.DataFrame:
    ticker = settings.MARKET_INDICES[index_name]
    path = settings.daily_sentiment_path(ticker)
    if not path.exists():
        return pd.DataFrame()
    data = _read_csv(str(path), path.stat().st_mtime)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    return data.dropna(subset=["date"]).sort_values("date")


def _load_prices(index_name: str) -> pd.DataFrame:
    ticker = settings.MARKET_INDICES[index_name]
    path = settings.market_prices_path(ticker)
    if not path.exists():
        return pd.DataFrame()
    data = _read_csv(str(path), path.stat().st_mtime)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    return data.dropna(subset=["date"]).sort_values("date")


@st.cache_resource(show_spinner=False)
def _get_analyzer(model_key: str, backend: str) -> SentimentAnalyzer:
    """Mantiene el modelo en memoria entre reruns de Streamlit."""
    return SentimentAnalyzer(model_key=model_key, backend=backend)


_PERIOD_DAYS = {
    "1mo": 31,
    "3mo": 92,
    "6mo": 183,
    "1y": 365,
    "2y": 730,
    "5y": 1826,
}


def _restrict_to_period(
    news: pd.DataFrame,
    daily: pd.DataFrame,
    dataset: pd.DataFrame,
    prices: pd.DataFrame,
    period: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Recorta las tablas al periodo elegido en la barra lateral.

    Los archivos pueden haberse generado con un periodo más largo; aquí solo
    se muestra la ventana seleccionada para que las gráficas sean coherentes.
    """
    days = _PERIOD_DAYS.get(period)
    if days is None or dataset.empty:
        return news, daily, dataset, prices

    end_date = max(dataset["date"].max(), prices["date"].max() if not prices.empty else dataset["date"].max())
    start_date = end_date - pd.Timedelta(days=days)

    filtered_dataset = filter_by_date(dataset, start_date, end_date)
    if len(filtered_dataset) < settings.MIN_OBSERVATIONS:
        # Si la ventana es demasiado corta, mostramos todo y avisamos.
        return news, daily, dataset, prices

    filtered_daily = filter_by_date(daily, start_date, end_date)
    filtered_prices = filter_by_date(prices, start_date, end_date)
    if "published_at" in news.columns:
        filtered_news = news[news["published_at"] >= pd.Timestamp(start_date, tz="UTC")]
        if filtered_news.empty:
            filtered_news = news
    else:
        filtered_news = news
    return filtered_news, filtered_daily, filtered_dataset, filtered_prices


# ---------------------------------------------------------------------------
# Utilidades de presentación
# ---------------------------------------------------------------------------
def kpi_card(label: str, value: str, delta: str = "", delta_class: str = "") -> str:
    """HTML de una tarjeta de indicador."""
    delta_html = f"<div class='kpi-delta {delta_class}'>{delta}</div>" if delta else ""
    return (
        f"<div class='kpi-card'><div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-value'>{value}</div>{delta_html}</div>"
    )


def plot(figure, key: str) -> None:
    """Muestra una figura de Plotly con una clave única.

    Streamlit genera un ID interno por elemento; si la misma figura se
    muestra en dos pestañas necesita ``key`` para no duplicar el ID.
    """
    st.plotly_chart(figure, width="stretch", key=key)


def sentiment_badge(label: str) -> str:
    mapping = {
        "positive": ("badge-positive", "Positiva"),
        "negative": ("badge-negative", "Negativa"),
        "neutral": ("badge-neutral", "Neutral"),
    }
    css_class, text = mapping.get(str(label).lower(), ("badge-neutral", "Neutral"))
    return f"<span class='badge {css_class}'>{text}</span>"


def format_pct(value: float, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:+.{decimals}f}%"


def format_number(value: float, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:,.{decimals}f}"


def render_hero(index_name: str, period_label: str) -> None:
    safe_index = html.escape(index_name)
    safe_period = html.escape(period_label)
    st.markdown(
        f"""
        <div class="hero">
            <h1>{settings.APP_ICON} {settings.APP_TITLE}</h1>
            <p>{settings.APP_SUBTITLE}: noticias de Expansión México, modelos de
            lenguaje y rendimientos del {safe_index}.</p>
            <span class="pill">📰 Expansión México RSS</span>
            <span class="pill">📈 {safe_index}</span>
            <span class="pill">⏱ {safe_period}</span>
            <span class="pill">🧠 NLP · Economía conductual</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_text(report) -> str:
    """Genera una conclusión prudente a partir del reporte estadístico."""
    if report is None or not report.pearson.valid:
        return (
            "Todavía no hay suficientes días con noticias y cotización para calcular "
            "correlaciones. Aumenta el periodo o espera a recolectar más noticias."
        )
    spear = report.spearman
    direction = "positiva" if spear.coefficient > 0 else "negativa"
    significance = (
        "estadísticamente significativa al 5%"
        if spear.significant
        else "no significativa al 5%"
    )
    return (
        f"En {report.n_observations} días comparables, la asociación entre el sentimiento "
        f"y el rendimiento del índice es {direction} y {significance} "
        f"(Spearman ρ = {spear.coefficient:+.2f}; p = {spear.p_value:.3f}). "
        "Esto describe una coincidencia estadística, no una relación causal: "
        "el mercado también produce noticias y hay muchos factores omitidos."
    )


# ---------------------------------------------------------------------------
# Estado vacío: no hay datos todavía
# ---------------------------------------------------------------------------
def render_empty_state(period_label: str) -> None:
    st.markdown(
        "### 👋 Bienvenido al monitor\n"
        "Aún no existen datos procesados. El proyecto no incluye datos inventados: "
        "todo se genera al ejecutar el pipeline."
    )
    col_a, col_b = st.columns([1.1, 1])
    with col_a:
        st.markdown(
            """
            **Qué hará el botón**
            1. Descargar los titulares del RSS de Expansión México.
            2. Clasificar cada titular con un modelo de sentimiento en español.
            3. Descargar los precios del índice desde Yahoo Finance (yfinance).
            4. Cruzar ambas fuentes por día de cotización y calcular estadísticos.
            """
        )
        st.info(
            "La primera ejecución puede tardar varios minutos si debe descargar el "
            "modelo (~400 MB). Si no tienes internet, elige el motor **Léxico** en la "
            "barra lateral: funciona sin descargas.",
            icon="⏳",
        )
    with col_b:
        st.markdown("**Alternativa por terminal**")
        st.code(
            "python -m venv venv\n"
            ".\\venv\\Scripts\\Activate.ps1\n"
            "pip install -r requirements.txt\n"
            "python -m src.pipeline --period 1y --refresh\n"
            "streamlit run app.py",
            language="powershell",
        )
        st.caption(
            f"Periodo seleccionado: {period_label}. Puedes cambiarlo en la barra lateral."
        )

    if st.button("🚀 Descargar datos y ejecutar análisis", type="primary", width="stretch"):
        with st.status("Ejecutando pipeline…", expanded=True) as status:
            try:
                analyzer = _get_analyzer(
                    st.session_state.get("model_key", settings.DEFAULT_SENTIMENT_MODEL),
                    st.session_state.get("backend", "auto"),
                )
                run_pipeline(
                    index_names=list(settings.MARKET_INDICES),
                    period=st.session_state.get("period", settings.DEFAULT_PERIOD),
                    model_key=st.session_state.get("model_key", settings.DEFAULT_SENTIMENT_MODEL),
                    backend=st.session_state.get("backend", "auto"),
                    refresh_news=True,
                    force_market_refresh=True,
                    analyzer=analyzer,
                    progress=status.write,
                )
                status.update(label="Datos listos", state="complete")
                st.cache_data.clear()
                st.rerun()
            except (PipelineError, AnalysisError, DataProcessingError, ValueError) as exc:
                status.update(label="No se pudo completar", state="error")
                st.error(f"Ocurrió un error: {exc}")
                st.caption(
                    "Revisa tu conexión, vuelve a intentarlo o usa el motor Léxico. "
                    "También puedes ejecutar `python -m src.pipeline` para ver el detalle."
                )


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
def render_sidebar() -> tuple[str, str, str, str, str, tuple[bool, bool]]:
    with st.sidebar:
        st.markdown(f"## {settings.APP_ICON} Sentiment Monitor")
        st.caption("Noticias · NLP · Mercados")
        st.markdown("---")

        index_name = st.selectbox(
            "Índice bursátil",
            options=list(settings.MARKET_INDICES),
            index=list(settings.MARKET_INDICES).index(settings.DEFAULT_INDEX),
            help="Selecciona el índice con el que quieres comparar el sentimiento.",
        )
        period_label = st.selectbox(
            "Periodo de análisis",
            options=list(settings.PERIOD_OPTIONS),
            index=list(settings.PERIOD_OPTIONS).index("1 año"),
        )
        period = settings.PERIOD_OPTIONS[period_label]

        st.markdown("**Modelo de sentimiento**")
        model_labels = {
            "es_finance": "Español financiero (recomendado)",
            "finbert": "FinBERT (inglés)",
            "multilingual": "Multilingüe (1-5 estrellas)",
        }
        model_key = st.selectbox(
            "Modelo",
            options=list(settings.SENTIMENT_MODELS),
            format_func=lambda key: model_labels.get(key, key),
            index=list(settings.SENTIMENT_MODELS).index(settings.DEFAULT_SENTIMENT_MODEL),
            label_visibility="collapsed",
        )
        st.caption(settings.SENTIMENT_MODELS[model_key]["description"])

        backend_label = st.radio(
            "Motor",
            options=["Automático", "Modelo Transformer", "Léxico (sin descargas)"],
            index=0,
            help=(
                "Automático usa el transformer si está instalado y, si falla, "
                "cambia al léxico. El léxico es un respaldo explicable."
            ),
        )
        backend = {
            "Automático": "auto",
            "Modelo Transformer": "transformers",
            "Léxico (sin descargas)": "lexicon",
        }[backend_label]

        st.markdown("---")
        st.markdown("**Actualizar datos**")
        force_refresh = st.checkbox(
            "Forzar descarga de precios", value=False,
            help="Ignora la caché de 12 horas de yfinance.",
        )
        update = st.button("🔄 Recolectar y analizar", type="primary", width="stretch")
        st.caption(
            "Descarga noticias nuevas, clasifica solo las que faltan y recalcula "
            "los estadísticos para los dos índices."
        )
        st.markdown("---")
        st.caption(
            "**Fuentes**: Expansión México (RSS) y Yahoo Finance vía yfinance. "
            "Proyecto académico; no es asesoría financiera."
        )

        st.session_state["model_key"] = model_key
        st.session_state["backend"] = backend
        st.session_state["period"] = period
        st.session_state["index_name"] = index_name

    return index_name, period, period_label, model_key, backend, (update, force_refresh)


# ---------------------------------------------------------------------------
# Pestañas
# ---------------------------------------------------------------------------
def render_summary_tab(
    news: pd.DataFrame,
    daily: pd.DataFrame,
    prices: pd.DataFrame,
    dataset: pd.DataFrame,
    report,
    index_name: str,
    period_label: str,
) -> None:
    summary = sentiment_summary(news)
    market = market_summary(prices)

    cols = st.columns(4)
    cards = [
        ("Noticias analizadas", f"{summary['n_news']:,}", f"Sentimiento {summary['sentiment_index']:+.2f}"),
        (
            "Sentimiento promedio",
            f"{report.sentiment_mean:+.2f}" if report and not pd.isna(report.sentiment_mean) else "—",
            f"Desv. estándar {report.sentiment_std:.2f}" if report else "",
        ),
        (
            "Confianza media",
            f"{summary['mean_confidence']:.0%}",
            "Probabilidad de la clase elegida",
        ),
        (
            "Días comparables",
            f"{len(dataset):,}",
            f"de {len(daily):,} días con noticias",
        ),
    ]
    for column, (label, value, delta) in zip(cols, cards):
        column.markdown(kpi_card(label, value, delta), unsafe_allow_html=True)

    if market is not None:
        st.markdown("<div class='section-title'>Mercado</div>", unsafe_allow_html=True)
        market_cols = st.columns(4)
        delta_class = "kpi-positive" if market.period_return_pct >= 0 else "kpi-negative"
        market_cards = [
            (f"Último cierre · {index_name}", format_number(market.last_close), str(market.end_date.date()), ""),
            ("Rendimiento del periodo", format_pct(market.period_return_pct), period_label, delta_class),
            ("Volatilidad anualizada", format_pct(market.annualized_volatility_pct), "21 días móviles", ""),
            ("Máxima caída", format_pct(market.max_drawdown_pct), "Drawdown del periodo", "kpi-negative"),
        ]
        for column, (label, value, delta, css) in zip(market_cols, market_cards):
            column.markdown(kpi_card(label, value, delta, css), unsafe_allow_html=True)

    st.markdown("<div class='section-title'>Lectura económica</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='insight'>{html.escape(insight_text(report))}</div>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        plot(sentiment_evolution_figure(daily), "summary_sentiment")
    with right:
        plot(market_performance_figure(prices, index_name=index_name), "summary_market")

    st.markdown("<div class='section-title'>Últimas noticias clasificadas</div>", unsafe_allow_html=True)
    recent = news.sort_values("published_at", ascending=False).head(5)
    for row in recent.itertuples():
        local_date = row.published_at.tz_convert("America/Mexico_City") if pd.notna(row.published_at) else None
        date_text = local_date.strftime("%d/%m/%Y %H:%M") if local_date is not None else "Sin fecha"
        title = html.escape(str(row.title))
        url = html.escape(str(row.url)) if isinstance(row.url, str) else ""
        categories = html.escape(str(getattr(row, "categories", "")).replace("|", " · "))
        link = f"<a href='{url}' target='_blank'>{title}</a>" if url else title
        st.markdown(
            f"""
            <div class="news-card">
                <div class="news-title">{link}</div>
                <div class="news-meta">{date_text} &nbsp;·&nbsp; {categories}
                &nbsp;·&nbsp; {sentiment_badge(getattr(row, 'label', 'neutral'))}
                &nbsp;·&nbsp; confianza {float(getattr(row, 'confidence', 0)):.0%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_news_tab(news: pd.DataFrame) -> None:
    st.markdown("### Noticias clasificadas")
    st.caption(
        "El sentimiento se asigna al titular. Si el titular viene vacío, se usa la descripción. "
        "Las probabilidades permiten ver casos ambiguos."
    )

    filters = st.columns([2, 2, 1])
    with filters[0]:
        sentiment_filter = st.multiselect(
            "Filtrar por sentimiento",
            options=["positive", "neutral", "negative"],
            default=["positive", "neutral", "negative"],
            format_func=lambda value: settings.SENTIMENT_LABELS_ES[value],
        )
    with filters[1]:
        available_categories: list[str] = []
        for value in news.get("categories", pd.Series(dtype=str)).dropna().astype(str):
            for category in value.split("|"):
                if category and category not in available_categories:
                    available_categories.append(category)
        category_filter = st.multiselect("Filtrar por categoría", options=sorted(available_categories))
    with filters[2]:
        search = st.text_input("Buscar", placeholder="ej. inflación")

    filtered = news.copy()
    if sentiment_filter:
        filtered = filtered[filtered["label"].isin(sentiment_filter)]
    if category_filter:
        filtered = filtered[
            filtered["categories"].fillna("").apply(
                lambda value: any(cat in str(value) for cat in category_filter)
            )
        ]
    if search:
        needle = search.lower()
        filtered = filtered[
            filtered["title"].fillna("").str.lower().str.contains(needle, regex=False)
            | filtered["description"].fillna("").str.lower().str.contains(needle, regex=False)
        ]

    filtered = filtered.sort_values("published_at", ascending=False)
    st.markdown(
        f"**{len(filtered):,} noticias** mostradas de {len(news):,}. "
        f"Sentimiento del subconjunto: {sentiment_summary(filtered)['sentiment_index']:+.2f}."
    )

    table = filtered.copy()
    table["Fecha"] = pd.to_datetime(table["published_at"], errors="coerce", utc=True).dt.tz_convert(
        "America/Mexico_City"
    ).dt.strftime("%Y-%m-%d %H:%M")
    table["Noticia"] = table["title"]
    table["Categorías"] = table["categories"].fillna("").astype(str).str.replace("|", " · ", regex=False)
    table["Sentimiento"] = table["label"].map(settings.SENTIMENT_LABELS_ES)
    table["Confianza"] = pd.to_numeric(table["confidence"], errors="coerce").mul(100)
    table["P(+)"] = pd.to_numeric(table.get("prob_positive"), errors="coerce")
    table["P(−)"] = pd.to_numeric(table.get("prob_negative"), errors="coerce")

    st.dataframe(
        table[["Fecha", "Noticia", "Categorías", "Sentimiento", "Confianza", "P(+)", "P(−)", "url"]],
        column_config={
            "Noticia": st.column_config.TextColumn("Noticia", width="large"),
            "Categorías": st.column_config.TextColumn("Categorías", width="medium"),
            "Confianza": st.column_config.NumberColumn("Confianza", format="%.0f%%"),
            "P(+)": st.column_config.NumberColumn("P(+)", format="%.2f"),
            "P(−)": st.column_config.NumberColumn("P(−)", format="%.2f"),
            "url": st.column_config.LinkColumn("Enlace", display_text="Abrir"),
        },
        hide_index=True,
        width="stretch",
        height=520,
    )

    csv_bytes = table.drop(columns=["url"]).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Descargar noticias filtradas (CSV)",
        data=csv_bytes,
        file_name="noticias_clasificadas.csv",
        mime="text/csv",
    )


def render_sentiment_tab(news: pd.DataFrame, daily: pd.DataFrame, index_name: str) -> None:
    st.markdown("### Análisis de sentimiento")
    summary = sentiment_summary(news)
    cols = st.columns(4)
    cols[0].markdown(kpi_card("Positivas", f"{summary['positive']:,}", f"{summary['positive_share']:.0%} del total"), unsafe_allow_html=True)
    cols[1].markdown(kpi_card("Neutrales", f"{summary['neutral']:,}", "Sin carga emocional clara"), unsafe_allow_html=True)
    cols[2].markdown(kpi_card("Negativas", f"{summary['negative']:,}", f"{summary['negative_share']:.0%} del total"), unsafe_allow_html=True)
    cols[3].markdown(kpi_card("Índice global", f"{summary['sentiment_index']:+.2f}", "Fórmula (P−N)/Total"), unsafe_allow_html=True)

    left, right = st.columns([1, 1.4])
    with left:
        plot(sentiment_distribution_figure(news), "sent_distribution")
        plot(confidence_histogram_figure(news), "sent_confidence")
    with right:
        plot(sentiment_evolution_figure(daily), "sent_evolution")
        plot(category_sentiment_figure(news), "sent_categories")

    st.info(
        "El indicador diario es (noticias positivas − noticias negativas) / total de noticias. "
        "Va de −1 (todas negativas) a +1 (todas positivas). Un día con una sola noticia puede "
        "marcar ±1 y no representa una tendencia: por eso se muestra también la media móvil.",
        icon="📐",
    )


def render_market_tab(prices: pd.DataFrame, dataset: pd.DataFrame, index_name: str, period_label: str) -> None:
    st.markdown(f"### Mercado: {index_name}")
    market = market_summary(prices)
    if market is None:
        st.warning("No hay precios disponibles para este índice.")
        return

    cols = st.columns(4)
    cols[0].markdown(kpi_card("Último cierre", format_number(market.last_close), str(market.end_date.date())), unsafe_allow_html=True)
    cols[1].markdown(kpi_card("Rendimiento", format_pct(market.period_return_pct), period_label), unsafe_allow_html=True)
    cols[2].markdown(kpi_card("Volatilidad anualizada", format_pct(market.annualized_volatility_pct), "21 días"), unsafe_allow_html=True)
    cols[3].markdown(kpi_card("Máxima caída", format_pct(market.max_drawdown_pct), "Drawdown"), unsafe_allow_html=True)

    plot(market_performance_figure(prices, index_name=index_name), "market_performance")
    plot(rolling_volatility_figure(prices, index_name=index_name), "market_volatility")

    if not dataset.empty:
        st.markdown("#### Rendimientos diarios y sentimiento")
        plot(sentiment_vs_market_figure(dataset, index_name=index_name), "market_vs_sentiment")

    st.caption(
        "Precios de cierre diarios de Yahoo Finance (yfinance). Los rendimientos son "
        "porcentuales y no incluyen dividendos. Los días sin cotización se excluyen."
    )


def render_statistics_tab(dataset: pd.DataFrame, report, index_name: str, news: pd.DataFrame) -> None:
    st.markdown("### Resultados estadísticos")
    if dataset.empty or report is None:
        st.warning("No hay suficientes datos para el análisis estadístico.")
        return

    if not report.valid:
        st.warning(
            f"Solo hay {report.n_observations} observaciones comparables. "
            f"Se recomiendan al menos {settings.MIN_OBSERVATIONS} para interpretar "
            "correlaciones con cierta estabilidad."
        )

    cols = st.columns(4)
    pearson = report.pearson
    spearman = report.spearman
    regression = report.regression
    cols[0].markdown(
        kpi_card(
            "Pearson (r)",
            f"{pearson.coefficient:+.3f}" if pearson.valid else "—",
            f"p = {pearson.p_value:.3f} · n = {pearson.n}" if pearson.valid else pearson.interpretation,
        ),
        unsafe_allow_html=True,
    )
    cols[1].markdown(
        kpi_card(
            "Spearman (ρ)",
            f"{spearman.coefficient:+.3f}" if spearman.valid else "—",
            f"p = {spearman.p_value:.3f} · n = {spearman.n}" if spearman.valid else spearman.interpretation,
        ),
        unsafe_allow_html=True,
    )
    cols[2].markdown(
        kpi_card(
            "Regresión (b)",
            f"{regression.slope:+.4f}" if regression.valid else "—",
            f"R² = {regression.r_squared:.3f}" if regression.valid else "Sin estimación",
        ),
        unsafe_allow_html=True,
    )
    cols[3].markdown(
        kpi_card(
            "Observaciones",
            f"{len(dataset):,}",
            f"{dataset['date'].min().date()} → {dataset['date'].max().date()}",
        ),
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        plot(
            scatter_regression_figure(
                dataset,
                slope=regression.slope if regression.valid else None,
                intercept=regression.intercept if regression.valid else None,
                index_name=index_name,
            ),
            "stats_scatter",
        )
    with right:
        plot(lag_correlation_figure(report.lags), "stats_lags")

    st.markdown("#### Interpretación")
    for line in [
        f"**Pearson**: {pearson.interpretation}",
        f"**Spearman**: {spearman.interpretation}",
        f"**Regresión**: {regression.interpretation}",
    ]:
        st.markdown(line)

    with st.expander("Ver tabla de rezagos"):
        lag_table = lags_to_dataframe(report.lags)
        st.dataframe(
            lag_table,
            column_config={
                "lag": st.column_config.NumberColumn("Rezago (días)", format="%d"),
                "coefficient": st.column_config.NumberColumn("Correlación", format="%+.3f"),
                "p_value": st.column_config.NumberColumn("p-value", format="%.3f"),
                "significant": st.column_config.CheckboxColumn("Significativa 5%"),
            },
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Rezago 0 = mismo día. Rezago k = sentimiento de hoy contra rendimiento de t+k. "
            "Las ventanas se traslapan, así que los p-values son orientativos."
        )

    st.warning(
        "**Correlación ≠ causalidad.** Una asociación estadística puede deberse a una "
        "tercera variable (por ejemplo, política monetaria), a causalidad inversa "
        "(el mercado genera noticias) o al azar. Este proyecto es descriptivo y "
        "no permite afirmar que una noticia provoque un movimiento del índice.",
        icon="⚠️",
    )

    st.download_button(
        "⬇️ Descargar dataset de análisis (CSV)",
        data=dataset.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"analysis_dataset_{settings.MARKET_INDICES[index_name].replace('^', '')}.csv",
        mime="text/csv",
    )


def render_methodology_tab(
    news: pd.DataFrame, daily: pd.DataFrame, dataset: pd.DataFrame, index_name: str
) -> None:
    st.markdown("### Metodología y limitaciones")

    st.markdown(
        """
#### 1. Objetivo económico
El proyecto estudia si el **tono de las noticias financieras** se relaciona con el
**comportamiento de los índices accionarios**. Se apoya en economía conductual:
las expectativas y el sentimiento de los inversionistas pueden mover precios más
allá de los fundamentales (Keynes, Shiller, Tetlock). El objetivo es **describir
asociaciones**, no predecir ni recomendar inversiones.
"""
    )

    st.markdown(
        """
#### 2. Flujo de datos
1. **Recolección**: se lee el RSS de Expansión México (`https://expansion.mx/rss`) con
   `feedparser`. Se limpian HTML, se normalizan URLs y se eliminan duplicados por
   identificador y por titular.
2. **Sentimiento**: cada titular se clasifica en positivo, neutral o negativo. El
   modelo recomendado es `bardsai/finance-sentiment-es-base` (BERT en español
   entrenado con noticias financieras). FinBERT se incluye como comparación, pero
   está entrenado en inglés. Existe un motor de léxico como respaldo sin descargas.
3. **Mercado**: precios diarios de `^GSPC` (S&P 500) y `^MXX` (IPC México) con
   `yfinance`; rendimiento diario = (cierre_t / cierre_t−1 − 1) × 100.
4. **Cruce temporal**: cada noticia se asigna a un día de cotización. Si se publicó
   después del cierre, cuenta para el siguiente día hábil. Así se evita usar
   información que el mercado aún no conocía.
5. **Estadística**: Pearson, Spearman, regresión OLS y correlaciones con rezagos
   de 0 a 5 días.
"""
    )

    st.latex(r"\text{Sentimiento}_t = \frac{N^{\text{positivas}}_t - N^{\text{negativas}}_t}{N^{\text{total}}_t} \in [-1, +1]")
    st.latex(r"\text{Rendimiento}_t = \left(\frac{P_t}{P_{t-1}} - 1\right) \times 100")
    st.latex(r"\text{Rendimiento}_t = \alpha + \beta \, \text{Sentimiento}_t + \varepsilon_t")

    st.markdown(
        """
#### 3. Cobertura de los datos
| Métrica | Valor |
|---|---|
| Noticias analizadas | {n_news} |
| Rango de noticias | {first_news} → {last_news} |
| Días con noticias | {n_daily} |
| Días con noticias y cotización | {n_dataset} |
| Periodo del mercado | {first_market} → {last_market} |
| Índice | {index_name} |
""".format(
            n_news=f"{len(news):,}",
            first_news=(
                news["published_at"].min().strftime("%Y-%m-%d")
                if not news.empty and news["published_at"].notna().any() else "—"
            ),
            last_news=(
                news["published_at"].max().strftime("%Y-%m-%d")
                if not news.empty and news["published_at"].notna().any() else "—"
            ),
            n_daily=len(daily),
            n_dataset=len(dataset),
            first_market=(
                dataset["date"].min().strftime("%Y-%m-%d") if not dataset.empty else "—"
            ),
            last_market=(
                dataset["date"].max().strftime("%Y-%m-%d") if not dataset.empty else "—"
            ),
            index_name=index_name,
        )
    )

    st.markdown(
        """
#### 4. Limitaciones (para defender el proyecto)
- **Correlación ≠ causalidad.** No se puede afirmar que una noticia cause un
  movimiento; pueden existir variables omitidas y causalidad inversa.
- **Cobertura parcial de noticias.** Un solo medio (Expansión) no representa todo
  el flujo informativo; el RSS muestra los artículos más recientes, no un archivo
  histórico completo. El histórico se construye con el tiempo.
- **Titulares, no artículos.** El sentimiento se calcula sobre el titular (o la
  descripción si falta); el cuerpo de la nota puede matizar el tono.
- **Clasificación imperfecta.** Los modelos de lenguaje se equivocan, especialmente
  con ironía, negaciones y contexto. La confianza reportada ayuda a detectarlo.
- **Días sin noticias.** No se rellenan con cero: un día sin publicaciones no es
  un día neutral. Esto reduce el número de observaciones.
- **Horarios y zonas horarias.** Las noticias se publican en horarios distintos a
  la apertura/cierre; se hace una asignación por hora de cierre, pero es una
  aproximación. Los precios de cierre tampoco capturan movimientos intradía.
- **Datos de Yahoo Finance.** Pueden tener retardos, errores o cambios de
  metodología; no son datos de alta frecuencia ni de nivel institucional.
- **Muestra pequeña.** Con pocas semanas, las correlaciones son inestables y
  sensibles a observaciones extremas. Los p-values no corrigen por comparaciones
  múltiples ni por autocorrelación (salvo la opción HAC en la regresión).
- **No es asesoría financiera.** Es un ejercicio académico y de portafolio.

#### 5. Reproducibilidad
```powershell
python -m venv venv
.\\venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
python -m src.pipeline --period 1y --refresh
streamlit run app.py
```

#### 6. Decisiones de diseño
- Los datos crudos y procesados se guardan en CSV para poder auditarlos en Excel.
- La caché de sentimiento evita recalcular titulares ya vistos.
- La caché de mercado dura 12 horas para no saturar Yahoo Finance.
- Las pruebas no usan internet: los feeds y precios se simulan con datos locales.
"""
    )

    st.caption(
        "Este dashboard se actualiza con el botón «Recolectar y analizar» de la barra "
        "lateral o ejecutando `python -m src.pipeline`."
    )


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main() -> None:
    index_name, period, period_label, model_key, backend, actions = render_sidebar()
    update, force_refresh = actions

    render_hero(index_name, period_label)

    if update:
        with st.status("Actualizando datos…", expanded=True) as status:
            try:
                analyzer = _get_analyzer(model_key, backend)
                result = run_pipeline(
                    index_names=list(settings.MARKET_INDICES),
                    period=period,
                    model_key=model_key,
                    backend=backend,
                    refresh_news=True,
                    force_market_refresh=force_refresh,
                    analyzer=analyzer,
                    progress=status.write,
                )
                status.update(label="Datos actualizados", state="complete")
                st.cache_data.clear()
                if result.fallback_reason:
                    st.warning(result.fallback_reason)
                st.rerun()
            except (PipelineError, AnalysisError, DataProcessingError, ValueError) as exc:
                status.update(label="Error al actualizar", state="error")
                st.error(str(exc))
                st.stop()
            except Exception as exc:  # noqa: BLE001 - mostrar cualquier fallo al usuario
                status.update(label="Error inesperado", state="error")
                st.exception(exc)
                st.stop()

    news = _load_news()
    if news.empty:
        render_empty_state(period_label)
        return

    dataset = _load_dataset(index_name)
    daily = _load_daily(index_name)
    prices = _load_prices(index_name)

    if dataset.empty:
        st.warning(
            f"No hay análisis para {index_name}. Pulsa **Recolectar y analizar** "
            "en la barra lateral (se calculan ambos índices a la vez)."
        )
        if not daily.empty:
            plot(sentiment_evolution_figure(daily), "fallback_evolution")
        return

    news, daily, dataset, prices = _restrict_to_period(news, daily, dataset, prices, period)

    # El reporte se calcula al vuelo: es barato y siempre refleja el dataset actual.
    try:
        report = run_full_analysis(dataset)
    except AnalysisError as exc:
        st.error(f"No se pudo calcular el análisis estadístico: {exc}")
        report = None

    tabs = st.tabs(
        ["📊 Resumen", "📰 Noticias", "🧠 Sentimiento", "📈 Mercado", "🔬 Estadística", "📚 Metodología"]
    )
    with tabs[0]:
        render_summary_tab(news, daily, prices, dataset, report, index_name, period_label)
    with tabs[1]:
        render_news_tab(news)
    with tabs[2]:
        render_sentiment_tab(news, daily, index_name)
    with tabs[3]:
        render_market_tab(prices, dataset, index_name, period_label)
    with tabs[4]:
        render_statistics_tab(dataset, report, index_name, news)
    with tabs[5]:
        render_methodology_tab(news, daily, dataset, index_name)

    # Estado de los datos en la barra lateral (después de cargar).
    with st.sidebar:
        st.markdown("---")
        st.markdown("**Estado de los datos**")
        st.caption(
            f"Noticias: {len(news):,}  \n"
            f"Última noticia: {news['published_at'].max().strftime('%Y-%m-%d')}  \n"
            f"Días comparables: {len(dataset):,}  \n"
            f"Consultado: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        )
        backend_used = (
            str(news["sentiment_backend"].dropna().iloc[0])
            if "sentiment_backend" in news.columns and news["sentiment_backend"].notna().any()
            else "no registrado"
        )
        st.caption(f"Motor de la última clasificación: **{backend_used}**.")


if __name__ == "__main__":
    main()
