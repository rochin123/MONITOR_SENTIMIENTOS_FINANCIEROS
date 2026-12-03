# 📈 Financial News Sentiment Monitor

**Sentimiento de noticias financieras vs. comportamiento del mercado**

Proyecto de análisis económico y *NLP* que recolecta titulares de **Expansión México**, los clasifica con modelos de lenguaje y compara el sentimiento resultante con el rendimiento de los índices **S&P 500 (`^GSPC`)** e **IPC México (`^MXX`)**.

El objetivo académico es estudiar —desde la economía conductual— si el tono de las noticias se asocia con el comportamiento de los mercados, **sin confundir correlación con causalidad**.

> ⚠️ Proyecto académico y de portafolio. No es asesoría financiera ni una señal de inversión.

---

## 🎯 Objetivo económico

La hipótesis de trabajo es que las **expectativas** y el **sentimiento de los inversionistas** pueden influir en los precios más allá de los fundamentales. La literatura de finanzas conductuales (Keynes, Shiller, Tetlock) documenta que el tono de las noticias puede relacionarse con el volumen y la volatilidad del mercado.

El proyecto:

1. Construye un **indicador diario de sentimiento** a partir de noticias.
2. Lo compara con el **rendimiento porcentual diario** de un índice.
3. Estima **correlaciones, una regresión y correlaciones con rezagos**.
4. Presenta los resultados en un dashboard reproducible.

Preguntas que ayuda a responder:

- ¿Los días con noticias más positivas coinciden con rendimientos más altos?
- ¿La asociación es lineal o solo monótona?
- ¿El sentimiento de hoy se relaciona con el rendimiento de los próximos días?
- ¿Qué tan grande es la asociación y cuánta variación explica?

---

## 🧰 Tecnologías

| Área | Herramienta |
|---|---|
| Lenguaje | Python 3.11+ |
| Noticias RSS | `feedparser` + `requests` |
| Mercado | `yfinance` |
| Datos | `pandas`, `numpy` |
| NLP | Hugging Face `transformers` + `torch` |
| Modelos | BETO financiero en español, FinBERT, multilingüe |
| Estadística | `scipy`, `statsmodels` |
| Dashboard | `streamlit`, `plotly` |
| Pruebas | `pytest` |

**Modelo recomendado:** [`bardsai/finance-sentiment-es-base`](https://huggingface.co/bardsai/finance-sentiment-es-base), un BERT en español (BETO) ajustado con noticias financieras. Se eligió porque los titulares de Expansión están en español; **FinBERT (`ProsusAI/finbert`) solo entiende inglés**, por lo que se incluye como comparación y no como opción principal.

---

## 🏗️ Arquitectura

```text
                ┌─────────────────────────────┐
                │  Expansión México (RSS)     │
                │  https://expansion.mx/rss   │
                └──────────────┬──────────────┘
                               │ feedparser + requests
                               ▼
┌──────────────────────────────────────────────────────────┐
│ src/news_collector.py                                    │
│ limpieza · deduplicación · histórico CSV                 │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│ src/sentiment_analyzer.py                                │
│ BETO financiero ES · FinBERT · multilingüe · léxico      │
│ salida: label + probabilidades + confianza                │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│ src/data_processor.py                                    │
│ día de cotización · indicador diario · merge con mercado │
└───────────────┬──────────────────────────────┬───────────┘
                │                              │
                ▼                              ▼
┌───────────────────────────────┐  ┌───────────────────────────┐
│ Yahoo Finance (yfinance)      │  │ src/economic_analysis.py  │
│ ^GSPC · ^MXX                  │  │ Pearson · Spearman · OLS  │
│ src/market_data.py            │  │ rezagos 0..5              │
└───────────────┬───────────────┘  └───────────────┬───────────┘
                └───────────────┬──────────────────┘
                                ▼
                ┌───────────────────────────────────┐
                │ app.py (Streamlit + Plotly)       │
                │ dashboard · noticias · estadística│
                └───────────────────────────────────┘
```

La lógica vive en `src/`; `app.py` solo presenta los resultados. Así el análisis se puede reproducir desde la terminal y probar sin interfaz.

---

## 📁 Estructura del repositorio

```text
financial-news-sentiment-monitor/
├── app.py                       # Dashboard Streamlit
├── requirements.txt
├── README.md
├── .gitignore
├── pytest.ini
├── .streamlit/
│   └── config.toml              # Tema visual
├── config/
│   ├── __init__.py
│   └── settings.py              # Rutas, feeds, tickers, modelos
├── data/
│   ├── raw/                     # Noticias y precios descargados
│   └── processed/               # Noticias clasificadas y datasets
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── news_collector.py        # RSS, limpieza y deduplicación
│   ├── sentiment_analyzer.py    # Modelos y caché de sentimiento
│   ├── market_data.py           # yfinance, caché y rendimientos
│   ├── data_processor.py        # Cruce temporal y dataset
│   ├── economic_analysis.py     # Pearson, Spearman, OLS, rezagos
│   ├── historical_news.py       # Backfill opcional: RSS archivado (Wayback)
│   ├── visualizations.py        # Gráficas Plotly
│   └── pipeline.py              # Orquestador + CLI
└── tests/
    ├── conftest.py
    ├── fixtures/sample_rss.xml
    └── test_*.py
```

---

## ⚙️ Instalación (Windows PowerShell)

Requisitos: **Python 3.11 o superior** y conexión a internet para la primera ejecución (descarga del modelo y de precios).

```powershell
# 1. Entrar a la carpeta del proyecto
cd financial-news-sentiment-monitor

# 2. Crear y activar el entorno virtual
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Instalar dependencias
pip install -r requirements.txt
```

Si PowerShell bloquea la activación:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

En macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Nota sobre `torch`:** en Windows se instala la versión CPU, suficiente para este proyecto. La primera vez que se usa un transformer se descargan ~400 MB desde Hugging Face. Si no quieres descargar nada, usa el motor **Léxico**.

---

## ▶️ Ejecución

### 1. Recolectar, analizar y guardar

```powershell
python -m src.pipeline --period 1y --refresh
```

La primera ejecución puede tardar varios minutos. Genera:

- `data/raw/news_raw.csv`: noticias crudas (histórico acumulado).
- `data/processed/news_sentiment.csv`: noticias con etiqueta y probabilidades.
- `data/processed/daily_sentiment_MXX.csv`: indicador diario del IPC.
- `data/processed/analysis_dataset_MXX.csv`: sentimiento + rendimientos.
- `data/processed/market_prices_MXX.csv`: precios y rendimientos.
- Equivalentes para `GSPC` (S&P 500).

### 2. Abrir el dashboard

```powershell
streamlit run app.py
```

Se abre en `http://localhost:8501`.

### 3. Opciones útiles del pipeline

```powershell
# Usar el léxico (sin descargar modelos)
python -m src.pipeline --period 1y --backend lexicon --refresh

# Analizar solo las 50 noticias más recientes (prueba rápida)
python -m src.pipeline --period 6mo --max-news 50 --refresh

# Descargar histórico inicial (opcional, ver más abajo)
python -m src.pipeline --period 1y --backfill-days 120 --refresh

# Ver todas las opciones
python -m src.pipeline --help
```

### 4. Pruebas

```powershell
pytest
```

Las pruebas **no usan internet**: simulan el RSS con un XML local y los precios con un descargador falso.

---

## 🧪 Funcionalidades

### A. Recolección de noticias
- Feed oficial verificado: `https://expansion.mx/rss` (HTTP 200, RSS 2.0, `es-mx`).
- Extracción de título, descripción, enlace, fecha y categorías.
- Limpieza de HTML/CDATA y normalización de URLs.
- **Deduplicación** por URL canónica y por titular.
- Histórico persistente en CSV, escritura atómica.
- Manejo de errores de conexión por feed (no detiene el resto).

### B. Datos bursátiles
- `^GSPC` (S&P 500) y `^MXX` (IPC México), seleccionables.
- Precios históricos diarios y rendimiento porcentual:
  `r_t = (P_t / P_{t-1} - 1) × 100`.
- Volatilidad anualizada de 21 días y *drawdown*.
- Caché en disco con vigencia de 12 horas; si falla la red, usa el último caché disponible.

### C. Análisis de sentimiento
- Tres clases: **positiva, neutral y negativa**.
- Probabilidades por clase y confianza de la predicción.
- Indicador diario:
  `Sentimiento = (positivas − negativas) / total`, en `[-1, +1]`.
- Caché de resultados por texto para no repetir inferencias.
- Motor de respaldo por léxico financiero (explicable, sin descargas).

### D. Análisis económico
- Pearson y Spearman con `p-value` e intervalo de confianza (Pearson).
- Regresión OLS: `rendimiento = α + β·sentimiento + ε`.
- Opción de errores robustos **HAC (Newey-West)**.
- Correlaciones con rezagos de 0 a 5 días.
- Interpretaciones automáticas en español, siempre con la advertencia de causalidad.

### E. Dashboard
- Indicadores generales y de mercado.
- Noticias filtrables por sentimiento, categoría y texto.
- Distribución y evolución del sentimiento.
- Rendimiento del índice y volatilidad.
- Dispersión con recta de regresión y barras de rezagos.
- Metodología, cobertura y limitaciones.

---

## 🔬 Metodología

### 1. Indicador de sentimiento

\[
S_t = \frac{N^{pos}_t - N^{neg}_t}{N^{total}_t} \in [-1, 1]
\]

- `+1`: todas las noticias del día fueron positivas.
- `−1`: todas fueron negativas.
- `0`: mismas positivas y negativas, o todas neutrales.

Los días **sin noticias no se rellenan con cero**: un día sin publicaciones no es un día neutral. Por eso el número de observaciones del análisis es menor que el número de días del periodo.

### 2. Cruce temporal (evitar mirar el futuro)

Cada noticia se asigna a un **día de cotización**:

- Publicada **antes del cierre** del mercado → ese mismo día.
- Publicada **después del cierre** o en fin de semana → **siguiente día hábil** con cotización.

Zonas horarias usadas:

| Índice | Zona | Cierre |
|---|---|---|
| `^GSPC` | `America/New_York` | 16:00 |
| `^MXX` | `America/Mexico_City` | 15:00 |

Esta asignación es una aproximación: no modela el efecto intradía ni el momento exacto de la reacción.

### 3. Estadística

- **Pearson (`r`)**: relación lineal entre sentimiento y rendimiento.
- **Spearman (`ρ`)**: relación monótona por rangos; más robusta a valores extremos y adecuada cuando el indicador toma muchos valores en ±1.
- **Regresión OLS**: pendiente `β` = puntos porcentuales de rendimiento asociados a un punto más de sentimiento. `R²` = proporción de varianza explicada.
- **Rezagos**: correlación entre `S_t` y `r_{t+k}`. Un rezago positivo explora si el sentimiento de hoy se asocia con el rendimiento de los próximos `k` días. Las ventanas se traslapan, así que los `p-values` son orientativos.
- **Significancia**: `p < 0.05`. Con muestras pequeñas, un resultado significativo puede ser inestable.

### 4. Lectura correcta

Una correlación positiva no significa que “las noticias buenas suban la bolsa”. Puede haber:

- **Variables omitidas**: tasas, inflación, política fiscal, contexto global.
- **Causalidad inversa**: el mercado genera noticias.
- **Coincidencia temporal**: ambas series responden a un mismo choque.
- **Sesgo de selección**: el RSS no contiene todo el flujo informativo.

---

## 📊 Datos y cobertura

### Fuente de noticias
- Endpoint verificado el **1 de diciembre de 2026**: `https://expansion.mx/rss`.
- El feed entrega ~35 artículos recientes (unos pocos días). **El histórico se construye ejecutando el pipeline periódicamente.**

### Backfill histórico opcional (Internet Archive)
El RSS no ofrece un archivo histórico. Para arrancar el análisis con más observaciones existe un complemento **opcional**:

```powershell
python -m src.pipeline --backfill-days 150 --refresh
```

Consulta el [Internet Archive](https://web.archive.org/) y recupera copias antiguas de **`https://expansion.mx/rss`** (el mismo feed oficial), las interpreta con `feedparser` y las mezcla con el histórico. Es la forma más fiel de reconstruir el pasado: no cambia la fuente, solo viaja en el tiempo.

Las noticias recuperadas se marcan con `feed = "Expansión México (RSS archivo web)"`. **La recolección diaria sigue siendo el RSS en vivo**; este módulo es solo una ayuda para la primera ejecución. Si Internet Archive no responde, el pipeline avisa y continúa con el RSS normal.

### Muestra incluida en el repositorio
La carpeta `data/` contiene una muestra real generada con este pipeline (noticias de julio a diciembre de 2026). Con ella el dashboard abre con datos sin necesidad de descargar nada:

| Métrica de la muestra | Valor aproximado |
|---|---|
| Noticias clasificadas | 805 |
| Rango de publicación | jul 2026 → dic 2026 |
| Días con noticias y cotización (IPC) | 41 |
| Pearson (IPC) | −0.014 (p = 0.931) |
| Spearman (IPC) | −0.055 (p = 0.732) |
| Regresión (IPC) | β = −0.080; R² = 0.000 |

El resultado **no significativo** es parte del aprendizaje: con 41 observaciones no hay evidencia de una relación estable, y eso es exactamente lo que el proyecto debe reportar con honestidad. Los valores exactos cambian cuando se actualizan los precios o se agregan noticias.

### Índices
Tickers verificados en Yahoo Finance: `^GSPC` y `^MXX`.

### Diccionario de datos

`news_sentiment.csv`:

| Columna | Descripción |
|---|---|
| `news_id` | SHA-1 corto de la URL canónica |
| `title`, `description` | Titular y resumen limpios |
| `published_at` | Fecha UTC de publicación |
| `feed` | Fuente (RSS en vivo o RSS archivado) |
| `categories` | Categorías separadas por `|` |
| `label` | `positive`, `neutral` o `negative` |
| `confidence` | Probabilidad de la clase elegida |
| `prob_positive`, `prob_negative`, `prob_neutral` | Probabilidades del modelo |

`analysis_dataset_*.csv`:

| Columna | Descripción |
|---|---|
| `date` | Día de cotización |
| `n_news`, `n_positive`, `n_negative`, `n_neutral` | Conteos del día |
| `sentiment_index` | Indicador en `[-1, 1]` |
| `mean_confidence` | Confianza promedio |
| `close` | Cierre del índice |
| `daily_return_pct` | Rendimiento diario (%) |
| `rolling_volatility_pct` | Volatilidad anualizada de 21 días |

---

## 🖥️ El dashboard

Seis pestañas:

1. **Resumen**: tarjetas de indicadores, lectura económica y últimas noticias.
2. **Noticias**: filtros por sentimiento, categoría y búsqueda; descarga CSV.
3. **Sentimiento**: dona de distribución, evolución, confianza y categorías.
4. **Mercado**: rendimiento del índice, volatilidad y comparación con sentimiento.
5. **Estadística**: correlaciones, regresión, dispersión, rezagos y descarga.
6. **Metodología**: fórmulas, cobertura, limitaciones y reproducibilidad.

Desde la barra lateral se elige índice, periodo, modelo y motor; el botón **“Recolectar y analizar”** ejecuta todo el pipeline.

---

## 🧠 Decisiones de diseño

- **Un modelo en español, no FinBERT.** FinBERT está entrenado en inglés; usarlo con titulares en español degradaría el análisis. Se deja disponible para comparar y se documenta la limitación.
- **CSV en lugar de una base de datos.** Es auditable, portable y suficiente para el volumen del proyecto.
- **Caché doble.** Sentimiento (por texto) y mercado (12 h) para evitar descargas e inferencias repetidas.
- **Sepración de responsabilidades.** `app.py` no calcula nada: lee los CSV del pipeline. Así las pruebas y el cuaderno pueden reproducir el análisis sin Streamlit.
- **Día de cotización.** Evita usar noticias posteriores al cierre para explicar el rendimiento del mismo día.
- **Sin credenciales.** Todo usa fuentes públicas y gratuitas.

---

## ⚠️ Limitaciones

1. **Correlación ≠ causalidad**: el diseño es descriptivo, no experimental.
2. **Cobertura parcial**: un solo medio no representa todo el flujo de noticias; el RSS es una ventana reciente.
3. **Titulares, no artículos completos**: el cuerpo de la nota puede matizar el tono.
4. **Modelos imperfectos**: ironía, negaciones y contexto pueden confundir al clasificador. La confianza ayuda a detectarlo.
5. **Días sin noticias**: no se imputan con cero; se excluyen.
6. **Horarios**: la asignación por cierre es una aproximación; no hay datos intradía.
7. **Muestra pequeña**: con pocas semanas los coeficientes son inestables; los `p-values` no corrigen comparaciones múltiples.
8. **Datos de Yahoo Finance**: pueden tener retardos o errores y no son de nivel institucional.
9. **Internet Archive (opcional)**: las copias del RSS no son diarias ni perfectas; puede haber huecos o capturas fallidas.

---

## ✅ Pruebas

```powershell
pytest -q
```

Cobertura de pruebas:

- Parseo y deduplicación de RSS con un XML local.
- Manejo de errores de red.
- Persistencia del histórico sin duplicados.
- Léxico, negaciones, caché y probabilidades.
- Fórmula del indicador diario.
- Caché de mercado, rendimientos y *drawdown*.
- Asignación de día de cotización y cruce con el mercado.
- Pearson, Spearman, OLS, HAC y rezagos.
- Figuras de Plotly con y sin datos.
- Backfill del RSS archivado simulado.
- Configuración y tickers.

Todas las pruebas se ejecutan **sin internet**.

---

## 🎓 Guía para defender el proyecto

Preguntas frecuentes del jurado y respuestas sugeridas:

**¿Por qué no usaste FinBERT?**
Porque los titulares están en español y FinBERT se entrenó con noticias en inglés. Un modelo multilingüe o un BERT financiero en español (BETO) es más adecuado. FinBERT queda como comparación.

**¿Por qué el indicador es (P−N)/Total y no un promedio de probabilidades?**
Porque es transparente, acotado en `[-1, 1]` y fácil de explicar. Las probabilidades se conservan para analizar la confianza y los casos ambiguos.

**¿Por qué no rellenaste los días sin noticias con cero?**
Porque cero significa “equilibrio entre positivas y negativas”, no “no hubo información”. Imputar cero sesgaría las correlaciones.

**¿Cómo evitaste el look-ahead bias?**
Asignando cada noticia al día de cotización correspondiente según la hora de cierre y moviendo las noticias posteriores al cierre al siguiente día hábil.

**¿La regresión demuestra causalidad?**
No. Solo cuantifica una asociación lineal condicional. Faltan controles, identificación causal y datos de alta frecuencia.

**¿Qué harías con más tiempo?**
Más fuentes y meses de histórico, un modelo por sección, controles macroeconómicos (tasas, inflación, tipo de cambio), errores estándar robustos por defecto, validación temporal y análisis de eventos.

---

## 📚 Referencias

- Tetlock, P. C. (2007). *Giving Content to Investor Sentiment: The Role of Media in the Stock Market*. Journal of Finance.
- Shiller, R. J. (2015). *Irrational Exuberance*.
- Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.
- Cañete et al. (2020). *BETO: Spanish BERT*.
- [bards.ai — Finance Sentiment ES](https://huggingface.co/bardsai/finance-sentiment-es-base) (CC BY 4.0).
- [Internet Archive — Wayback Machine](https://web.archive.org/).
- [yfinance](https://github.com/ranaroussi/yfinance).

---

## 👤 Autor

Proyecto de portafolio para un estudiante de **Economía** interesado en ciencia de datos, NLP y mercados financieros.

> Reemplaza esta sección con tu nombre, tu perfil de GitHub y tu correo si lo deseas.

---

## 📄 Licencia

Código liberado con fines educativos. Los datos pertenecen a sus fuentes (Expansión México, Yahoo Finance e Internet Archive). Revisa las licencias de los modelos de Hugging Face antes de un uso comercial.
