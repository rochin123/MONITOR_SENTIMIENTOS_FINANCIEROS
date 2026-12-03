"""Análisis de sentimiento de titulares financieros.

El proyecto ofrece tres "motores" de sentimiento:

* ``es_finance``: modelo BETO entrenado con noticias financieras en español
  (bardsai/finance-sentiment-es-base). Es el motor recomendado.
* ``finbert``: FinBERT (ProsusAI/finbert), entrenado en inglés. Se incluye
  para comparar, pero con titulares en español suele equivocarse.
* ``multilingual``: modelo multilingüe de 1 a 5 estrellas, que agrupamos en
  tres clases.

Si ``transformers``/``torch`` no están instalados (o no hay internet para
descargar el modelo), el analizador puede usar un motor de respaldo basado en
un léxico financiero en español. Ese respaldo es transparente: la interfaz
siempre muestra qué motor se utilizó.

La salida de todos los motores es la misma tabla:
    label, confidence, prob_positive, prob_negative, prob_neutral
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from config import settings

logger = logging.getLogger(__name__)


class SentimentModelError(RuntimeError):
    """Error controlado al cargar o ejecutar un modelo de sentimiento."""


# ---------------------------------------------------------------------------
# Léxico financiero en español (motor de respaldo)
# ---------------------------------------------------------------------------
# Pesos sencillos: 1.0 = palabra claramente positiva/negativa.
# El léxico NO sustituye al modelo de IA; sirve para que el proyecto funcione
# sin descargas y para explicar en clase cómo se construye un indicador.
POSITIVE_LEXICON: dict[str, float] = {
    "sube": 1.0, "suben": 1.0, "subio": 1.1, "aumenta": 1.0, "aumento": 1.0,
    "crece": 1.0, "crecimiento": 1.0, "alza": 1.1,
    "alzas": 1.0, "ganancia": 1.2, "ganancias": 1.2, "utilidad": 1.0,
    "utilidades": 1.1, "beneficio": 1.0, "beneficios": 1.0, "record": 1.2,
    "maximo": 0.8, "maximos": 0.8, "repunta": 1.1, "repunte": 1.0,
    "recupera": 1.0, "recuperacion": 1.1, "mejora": 1.0, "mejoran": 1.0,
    "optimista": 1.0, "optimismo": 1.0, "confianza": 0.8, "solido": 0.9,
    "solida": 0.9, "fortaleza": 1.0, "fortalece": 1.0, "impulso": 0.8,
    "impulsa": 0.9, "favorable": 0.9, "positivo": 1.0, "positiva": 1.0,
    "superavit": 1.1, "inversion": 0.7, "inversiones": 0.8, "empleo": 0.6,
    "empleos": 0.6, "contrata": 0.8, "contratacion": 0.8, "expansion": 0.9,
    "expande": 0.9, "avance": 0.8, "avanza": 0.8, "progreso": 0.8,
    "exito": 1.0, "exitoso": 1.0, "acuerdo": 0.7, "acuerdos": 0.7,
    "estabilidad": 0.8, "estable": 0.7, "rentabilidad": 0.9, "eficiencia": 0.7,
    "reactivacion": 1.0, "reactiva": 0.9, "auge": 1.0, "bonanza": 1.1,
    "apoyo": 0.6, "estimulo": 0.7, "estimulos": 0.7, "subsidio": 0.4,
    "cumple": 0.8, "supera": 1.0, "superan": 1.0, "lider": 0.7,
}

NEGATIVE_LEXICON: dict[str, float] = {
    "cae": 1.0, "caen": 1.0, "cayo": 1.1, "caida": 1.1, "caidas": 1.1,
    "baja": 0.9, "bajan": 0.9, "bajo": 0.6, "desplome": 1.4, "desploma": 1.4,
    "perdida": 1.2, "perdidas": 1.2, "pierde": 1.1, "pierden": 1.1,
    "crisis": 1.3, "recesion": 1.3, "contraccion": 1.2, "estancamiento": 1.2,
    "desaceleracion": 1.1, "deterioro": 1.1, "debilidad": 1.0, "debil": 0.9,
    "desempleo": 1.1, "despido": 1.0, "despidos": 1.0, "deuda": 0.5,
    "deficit": 1.0, "inflacion": 0.9, "inflacionaria": 1.0, "carestia": 1.0,
    "incertidumbre": 1.0, "riesgo": 0.9, "riesgos": 0.9, "volatilidad": 1.0,
    "tension": 1.0, "tensiones": 1.0, "conflicto": 1.1, "guerra": 1.3,
    "arancel": 1.0, "aranceles": 1.0, "sancion": 1.0, "sanciones": 1.0,
    "multa": 0.9, "fraude": 1.3, "corrupcion": 1.2, "quiebra": 1.4,
    "huelga": 1.0, "recorte": 1.0, "recortes": 1.0, "desfavorable": 1.0,
    "negativo": 1.0, "negativa": 1.0, "minimo": 0.6, "minimos": 0.6,
    "temor": 1.0, "preocupacion": 1.0, "alerta": 1.0, "advertencia": 1.0,
    "incumple": 1.1, "demanda judicial": 1.1, "judicial": 0.6, "investigacion": 0.7,
    "paraliza": 1.1, "frena": 1.0, "frenan": 1.0, "retroceso": 1.1,
    "retrocede": 1.0, "derrumbe": 1.4, "colapso": 1.4, "impago": 1.4,
    "rechazo": 0.9, "rechaza": 0.8, "protesta": 0.9,
    "escasez": 1.0, "encarece": 1.0, "encarecimiento": 1.0, "golpea": 1.0,
    "afecta": 0.8, "afectacion": 0.9, "cierre": 0.6, "cierra": 0.6,
}

# Palabras que invierten el sentido de la palabra siguiente ("no crece").
NEGATION_WORDS = {"no", "sin", "nunca", "tampoco", "ni", "niega", "descarta"}
# Palabras que intensifican el sentimiento ("fuerte caída").
INTENSIFIER_WORDS = {"muy": 1.5, "fuerte": 1.5, "significativo": 1.4,
                     "significativa": 1.4, "record": 1.4, "drasticamente": 1.6,
                     "fuertemente": 1.5, "ligero": 0.6, "ligera": 0.6, "leve": 0.6}

_WORD_RE = re.compile(r"[a-záéíóúñü]+", flags=re.IGNORECASE)


def _strip_accents(text: str) -> str:
    """Convierte 'pérdida' en 'perdida' para comparar contra el léxico."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _tokenize(text: str) -> list[str]:
    """Separa el texto en palabras en minúsculas y sin acentos."""
    return [_strip_accents(token.lower()) for token in _WORD_RE.findall(str(text))]


def _softmax(values: Sequence[float]) -> np.ndarray:
    """Softmax numéricamente estable (evita desbordamientos con exp)."""
    array = np.asarray(values, dtype=float)
    array = array - np.max(array)
    exponentials = np.exp(array)
    return exponentials / exponentials.sum()


@dataclass
class SentimentPrediction:
    """Resultado del análisis de un solo texto."""

    label: str
    confidence: float
    prob_positive: float
    prob_negative: float
    prob_neutral: float

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "prob_positive": self.prob_positive,
            "prob_negative": self.prob_negative,
            "prob_neutral": self.prob_neutral,
        }


def classify_with_lexicon(text: str) -> SentimentPrediction:
    """Clasifica un titular con el léxico financiero en español.

    Es un motor simple y explicable: cuenta palabras positivas y negativas,
    aplica negaciones ("no crece") e intensificadores ("fuerte caída") y
    convierte los conteos en probabilidades con una función softmax.
    """
    tokens = _tokenize(text)
    positive_score = 0.0
    negative_score = 0.0

    for index, token in enumerate(tokens):
        weight = POSITIVE_LEXICON.get(token)
        sign = 1.0
        if weight is None:
            weight = NEGATIVE_LEXICON.get(token)
            sign = -1.0
        if weight is None:
            continue

        # Miramos hasta tres palabras atrás para detectar una negación.
        window = tokens[max(0, index - 3):index]
        if any(word in NEGATION_WORDS for word in window):
            sign *= -1.0

        # El intensificador puede estar justo antes de la palabra.
        if index > 0 and tokens[index - 1] in INTENSIFIER_WORDS:
            weight *= INTENSIFIER_WORDS[tokens[index - 1]]

        if sign > 0:
            positive_score += weight
        else:
            negative_score += weight

    total = positive_score + negative_score
    if total == 0:
        # Sin señales: el modelo debe ser honesto y decir "neutral".
        logits = (0.2, 2.5, 0.2)
    else:
        # Cuanta más evidencia, menos peso tiene la clase neutral.
        neutral_prior = max(0.15, 1.1 - 0.35 * total)
        logits = (positive_score, neutral_prior, negative_score)

    probabilities = _softmax(logits)  # orden: positivo, neutral, negativo
    labels = ("positive", "neutral", "negative")
    best = int(np.argmax(probabilities))
    return SentimentPrediction(
        label=labels[best],
        confidence=float(probabilities[best]),
        prob_positive=float(probabilities[0]),
        prob_neutral=float(probabilities[1]),
        prob_negative=float(probabilities[2]),
    )


# ---------------------------------------------------------------------------
# Caché de sentimiento
# ---------------------------------------------------------------------------
class SentimentCache:
    """Guarda resultados ya calculados para no repetir el modelo.

    La clave es un hash de (modelo + texto). Analizar 1,000 noticias con un
    transformer puede tardar minutos; con caché, la segunda ejecución es casi
    instantánea.
    """

    COLUMNS = [
        "key",
        "model",
        "label",
        "confidence",
        "prob_positive",
        "prob_negative",
        "prob_neutral",
    ]

    def __init__(self, path: Path | str = settings.SENTIMENT_CACHE_PATH, enabled: bool = True):
        self.path = Path(path)
        self.enabled = enabled
        self._data: pd.DataFrame = pd.DataFrame(columns=self.COLUMNS)
        if enabled:
            self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = pd.read_csv(self.path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return
        if "key" in data.columns:
            self._data = data.drop_duplicates(subset=["key"], keep="last")

    @staticmethod
    def make_key(model_label: str, text: str) -> str:
        raw = f"{model_label}::{text.strip().lower()}"
        return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()

    def get_many(self, keys: Iterable[str]) -> dict[str, SentimentPrediction]:
        if not self.enabled or self._data.empty:
            return {}
        key_set = set(keys)
        found = self._data[self._data["key"].isin(key_set)]
        result: dict[str, SentimentPrediction] = {}
        for row in found.itertuples(index=False):
            result[row.key] = SentimentPrediction(
                label=row.label,
                confidence=float(row.confidence),
                prob_positive=float(row.prob_positive),
                prob_negative=float(row.prob_negative),
                prob_neutral=float(row.prob_neutral),
            )
        return result

    def put_many(self, values: dict[str, SentimentPrediction], model_label: str) -> None:
        if not self.enabled or not values:
            return
        new_rows = pd.DataFrame(
            [
                {
                    "key": key,
                    "model": model_label,
                    **prediction.as_dict(),
                }
                for key, prediction in values.items()
            ]
        )
        self._data = pd.concat([self._data, new_rows], ignore_index=True)
        self._data = self._data.drop_duplicates(subset=["key"], keep="last")

    def save(self) -> None:
        if not self.enabled:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            self._data[self.COLUMNS].to_csv(temp_path, index=False, encoding="utf-8")
            temp_path.replace(self.path)
        except OSError as exc:  # la caché nunca debe romper la app
            logger.warning("No se pudo guardar la caché de sentimiento: %s", exc)


# ---------------------------------------------------------------------------
# Analizador principal
# ---------------------------------------------------------------------------
class SentimentAnalyzer:
    """Analiza textos con un transformer de Hugging Face o con el léxico.

    Parámetros
    ----------
    model_key:
        Clave de ``settings.SENTIMENT_MODELS`` ("es_finance", "finbert",
        "multilingual").
    backend:
        "auto" (modelo si está disponible, si no léxico), "transformers"
        (exige el modelo) o "lexicon" (siempre el respaldo).
    """

    def __init__(
        self,
        model_key: str = settings.DEFAULT_SENTIMENT_MODEL,
        backend: str = "auto",
        cache_path: Path | str = settings.SENTIMENT_CACHE_PATH,
        device: int | None = None,
        batch_size: int = 16,
        use_cache: bool = True,
    ) -> None:
        if model_key not in settings.SENTIMENT_MODELS:
            raise ValueError(
                f"Modelo desconocido: {model_key}. "
                f"Opciones: {sorted(settings.SENTIMENT_MODELS)}"
            )
        if backend not in {"auto", "transformers", "lexicon"}:
            raise ValueError("backend debe ser 'auto', 'transformers' o 'lexicon'.")

        self.model_key = model_key
        self.model_id = settings.SENTIMENT_MODELS[model_key]["id"]
        self.language = settings.SENTIMENT_MODELS[model_key]["language"]
        self.requested_backend = backend
        self.device = device
        self.batch_size = batch_size

        self._pipeline = None
        self._backend_used: str | None = None
        self._force_lexicon = False
        self.fallback_reason: str | None = None
        self._cache = SentimentCache(path=cache_path, enabled=use_cache and settings.USE_CACHE)

    # ------------------------------------------------------------------
    # Gestión del modelo
    # ------------------------------------------------------------------
    @property
    def cache_label(self) -> str:
        """Etiqueta que identifica al motor en la caché."""
        if self.backend_used == "lexicon":
            return "lexicon-es-v1"
        return self.model_id

    @property
    def backend_used(self) -> str:
        """Motor realmente utilizado (se resuelve en el primer análisis)."""
        return self._backend_used or self._resolve_backend()

    def _transformers_available(self) -> bool:
        """Comprueba si transformers y torch están instalados sin importarlos."""
        import importlib.util

        return (
            importlib.util.find_spec("transformers") is not None
            and importlib.util.find_spec("torch") is not None
        )

    def _resolve_backend(self) -> str:
        if self._force_lexicon:
            self._backend_used = "lexicon"
            return "lexicon"
        if self.requested_backend == "lexicon":
            self._backend_used = "lexicon"
            return "lexicon"
        if not self._transformers_available():
            if self.requested_backend == "transformers":
                raise SentimentModelError(
                    "Se pidió el backend 'transformers' pero faltan las librerías "
                    "transformers/torch. Instálalas con: pip install -r requirements.txt"
                )
            self._backend_used = "lexicon"
            self.fallback_reason = "transformers/torch no están instalados"
            logger.warning("Usando léxico: %s", self.fallback_reason)
            return "lexicon"
        self._backend_used = "transformers"
        return "transformers"

    def _load_pipeline(self):
        """Carga el pipeline de Hugging Face (solo la primera vez)."""
        if self._pipeline is not None:
            return self._pipeline

        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:  # pragma: no cover - depende del entorno
            raise SentimentModelError(
                "No se pudo importar transformers/torch. "
                "Instala las dependencias o usa backend='lexicon'."
            ) from exc

        if self.device is None:
            device = 0 if torch.cuda.is_available() else -1
        else:
            device = self.device

        logger.info("Cargando modelo %s (device=%s)", self.model_id, device)
        try:
            self._pipeline = pipeline(
                task="text-classification",
                model=self.model_id,
                tokenizer=self.model_id,
                top_k=None,  # devuelve las probabilidades de todas las clases
                device=device,
                truncation=True,
                max_length=512,
            )
        except Exception as exc:  # red, disco, modelo incompatible...
            raise SentimentModelError(
                f"No se pudo cargar el modelo '{self.model_id}'. "
                f"Verifica tu conexión a Hugging Face. Detalle: {exc}"
            ) from exc
        return self._pipeline

    # ------------------------------------------------------------------
    # Normalización de etiquetas
    # ------------------------------------------------------------------
    def _normalise_label(self, raw_label: str) -> str:
        """Traduce etiquetas de distintos modelos a positive/neutral/negative."""
        label = str(raw_label).strip().lower()
        label = _strip_accents(label)

        direct = {
            "positive": "positive", "positivo": "positive", "positiva": "positive",
            "negative": "negative", "negativo": "negative", "negativa": "negative",
            "neutral": "neutral", "neutro": "neutral", "neutra": "neutral",
            "pos": "positive", "neg": "negative", "neu": "neutral",
        }
        if label in direct:
            return direct[label]

        # Modelos de 1 a 5 estrellas (nlptown).
        stars = re.search(r"([1-5])\s*star", label)
        if stars:
            value = int(stars.group(1))
            if value <= 2:
                return "negative"
            if value == 3:
                return "neutral"
            return "positive"

        # Algunos modelos devuelven LABEL_0, LABEL_1... Usamos la configuración
        # del modelo para saber qué clase representa cada índice.
        label_index = re.fullmatch(r"label_(\d+)", label)
        if label_index and self._pipeline is not None:
            try:
                id2label = self._pipeline.model.config.id2label
                return self._normalise_label(id2label[int(label_index.group(1))])
            except (AttributeError, KeyError, ValueError) as exc:
                raise SentimentModelError(
                    f"No se pudo interpretar la etiqueta '{raw_label}'."
                ) from exc

        raise SentimentModelError(f"Etiqueta de sentimiento desconocida: '{raw_label}'.")

    # ------------------------------------------------------------------
    # Motores
    # ------------------------------------------------------------------
    def _analyze_with_lexicon(self, texts: list[str]) -> list[SentimentPrediction]:
        return [classify_with_lexicon(text) for text in texts]

    def _analyze_with_transformers(self, texts: list[str]) -> list[SentimentPrediction]:
        model = self._load_pipeline()
        try:
            outputs = model(
                texts,
                batch_size=self.batch_size,
                truncation=True,
                max_length=512,
            )
        except Exception as exc:
            raise SentimentModelError(f"El modelo falló al analizar los textos: {exc}") from exc

        predictions: list[SentimentPrediction] = []
        for item in outputs:
            # ``top_k=None`` devuelve una lista de dicts por texto.
            scores = {self._normalise_label(part["label"]): float(part["score"]) for part in item}
            probs = {
                "positive": scores.get("positive", 0.0),
                "neutral": scores.get("neutral", 0.0),
                "negative": scores.get("negative", 0.0),
            }
            total = sum(probs.values()) or 1.0
            probs = {key: value / total for key, value in probs.items()}
            best_label = max(probs, key=probs.get)
            predictions.append(
                SentimentPrediction(
                    label=best_label,
                    confidence=probs[best_label],
                    prob_positive=probs["positive"],
                    prob_neutral=probs["neutral"],
                    prob_negative=probs["negative"],
                )
            )
        return predictions

    def _run_backend(self, texts: list[str], namespace: str) -> list[SentimentPrediction]:
        """Ejecuta el motor indicado por ``namespace``."""
        if namespace == "lexicon-es-v1":
            return self._analyze_with_lexicon(texts)
        return self._analyze_with_transformers(texts)

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def analyze(self, texts: Sequence[str]) -> pd.DataFrame:
        """Analiza una lista de textos y devuelve una fila por texto.

        Se respeta el orden de entrada. Los textos repetidos se calculan una
        sola vez y, si ya están en la caché, ni siquiera pasan por el modelo.
        """
        clean_texts = [str(text) if text is not None else "" for text in texts]
        if not clean_texts:
            return pd.DataFrame(
                columns=[
                    "label", "confidence", "prob_positive",
                    "prob_negative", "prob_neutral",
                ]
            )

        try:
            return self._analyze_cached(clean_texts)
        except SentimentModelError:
            # En modo "auto" degradamos el motor antes que romper la app:
            # se reintenta con el léxico y se avisa al usuario.
            if self.requested_backend != "auto":
                raise
            self.fallback_reason = "no se pudo cargar o ejecutar el modelo; se usó el léxico"
            self._force_lexicon = True
            self._backend_used = "lexicon"
            self._pipeline = None
            logger.warning("Fallo el transformer; se usará el léxico.", exc_info=True)
            return self._analyze_cached(clean_texts)

    def _analyze_cached(self, clean_texts: list[str]) -> pd.DataFrame:
        """Aplica la caché y calcula solo los textos que faltan."""
        namespace = self.cache_label  # también resuelve el backend
        keys = [SentimentCache.make_key(namespace, text) for text in clean_texts]

        cached = self._cache.get_many(keys)
        unique_pending: dict[str, str] = {}
        for text, key in zip(clean_texts, keys):
            if key not in cached and key not in unique_pending and text.strip():
                unique_pending[key] = text

        if unique_pending:
            predictions = self._run_backend(list(unique_pending.values()), namespace)
            fresh = dict(zip(unique_pending.keys(), predictions))
            cached.update(fresh)
            self._cache.put_many(fresh, namespace)
            self._cache.save()

        rows = []
        for _text, key in zip(clean_texts, keys):
            prediction = cached.get(key)
            if prediction is None:
                # Texto vacío: neutral con confianza baja (no hay información).
                prediction = SentimentPrediction("neutral", 0.5, 0.25, 0.25, 0.5)
            rows.append(prediction.as_dict())
        return pd.DataFrame(rows)

    def analyze_dataframe(
        self,
        news: pd.DataFrame,
        text_column: str = "title",
        keep_text: bool = False,
    ) -> pd.DataFrame:
        """Agrega las columnas de sentimiento a un DataFrame de noticias.

        Si el titular está vacío se usa la descripción como respaldo.
        """
        if news.empty:
            result = news.copy()
            for column in ("label", "confidence", "prob_positive", "prob_negative", "prob_neutral"):
                result[column] = pd.Series(dtype="float64" if column != "label" else "object")
            return result

        if text_column not in news.columns:
            raise KeyError(f"La columna '{text_column}' no existe en el DataFrame.")

        texts = news[text_column].fillna("").astype(str)
        if "description" in news.columns:
            fallback = news["description"].fillna("").astype(str)
            texts = texts.where(texts.str.strip() != "", fallback)

        predictions = self.analyze(texts.tolist())
        result = pd.concat([news.reset_index(drop=True), predictions], axis=1)
        # Guardamos con qué motor se clasificó: transparencia para el usuario
        # y para poder auditar el archivo meses después.
        result["sentiment_backend"] = self.backend_used
        result["sentiment_model"] = self.cache_label
        if keep_text:
            result["analyzed_text"] = texts.values
        return result


# ---------------------------------------------------------------------------
# Indicador diario de sentimiento
# ---------------------------------------------------------------------------
def compute_daily_sentiment(
    news: pd.DataFrame,
    date_column: str = "published_at",
    label_column: str = "label",
    confidence_column: str = "confidence",
) -> pd.DataFrame:
    """Calcula el indicador diario de sentimiento.

    Fórmula del proyecto:

        Sentimiento = (noticias positivas - noticias negativas) / total

    El resultado vive en [-1, +1]: -1 significa que todas las noticias del
    día fueron negativas y +1 que todas fueron positivas. Los días sin
    noticias no se inventan: simplemente no aparecen en la tabla.

    Parámetros
    ----------
    news:
        DataFrame con una fila por noticia y columnas de fecha y etiqueta.
    date_column:
        Columna de fecha. Puede ser la fecha de publicación o el "día de
        cotización" asignado en ``data_processor``.
    """
    if news.empty:
        return pd.DataFrame(
            columns=[
                "date", "n_news", "n_positive", "n_negative", "n_neutral",
                "sentiment_index", "mean_confidence",
            ]
        )
    if date_column not in news.columns or label_column not in news.columns:
        raise KeyError(
            f"Se requieren las columnas '{date_column}' y '{label_column}'."
        )

    work = news.copy()
    work["_date"] = pd.to_datetime(work[date_column], errors="coerce")
    # Si la fecha tiene zona horaria, la pasamos a UTC y quitamos la zona
    # para poder unirla con los días de cotización.
    if getattr(work["_date"].dt, "tz", None) is not None:
        work["_date"] = work["_date"].dt.tz_convert("UTC").dt.tz_localize(None)
    work = work.dropna(subset=["_date"])
    if work.empty:
        return pd.DataFrame(
            columns=[
                "date", "n_news", "n_positive", "n_negative", "n_neutral",
                "sentiment_index", "mean_confidence",
            ]
        )

    work["_date"] = work["_date"].dt.normalize()
    work[label_column] = work[label_column].fillna("neutral").astype(str).str.lower()

    # Tabla de conteos por día y etiqueta.
    counts = (
        work.groupby(["_date", label_column]).size().unstack(fill_value=0)
    )
    for label in settings.SENTIMENT_LABELS:
        if label not in counts.columns:
            counts[label] = 0
    counts = counts[list(settings.SENTIMENT_LABELS)]

    daily = pd.DataFrame(
        {
            "date": counts.index,
            "n_news": counts.sum(axis=1).astype(int),
            "n_positive": counts["positive"].astype(int),
            "n_negative": counts["negative"].astype(int),
            "n_neutral": counts["neutral"].astype(int),
        }
    )
    daily["sentiment_index"] = (
        (daily["n_positive"] - daily["n_negative"]) / daily["n_news"]
    ).round(4)

    if confidence_column in work.columns:
        mean_conf = work.groupby("_date")[confidence_column].mean()
        daily["mean_confidence"] = daily["date"].map(mean_conf).astype(float).round(4)
    else:
        daily["mean_confidence"] = np.nan

    return daily.sort_values("date").reset_index(drop=True)


def add_rolling_sentiment(
    daily: pd.DataFrame, window: int = settings.DEFAULT_ROLLING_WINDOW
) -> pd.DataFrame:
    """Agrega una media móvil del indicador (suaviza el ruido diario)."""
    if daily.empty:
        return daily.copy()
    result = daily.copy()
    result["sentiment_rolling"] = (
        result["sentiment_index"].rolling(window=window, min_periods=1).mean().round(4)
    )
    return result


def sentiment_summary(news: pd.DataFrame) -> dict:
    """Resumen descriptivo del sentimiento de un conjunto de noticias."""
    if news.empty or "label" not in news.columns:
        return {
            "n_news": 0, "positive": 0, "negative": 0, "neutral": 0,
            "positive_share": 0.0, "negative_share": 0.0,
            "mean_confidence": 0.0, "sentiment_index": 0.0,
        }

    counts = news["label"].astype(str).str.lower().value_counts()
    total = int(counts.sum())
    positive = int(counts.get("positive", 0))
    negative = int(counts.get("negative", 0))
    neutral = int(counts.get("neutral", 0))
    mean_conf = float(news["confidence"].mean()) if "confidence" in news.columns else 0.0
    return {
        "n_news": total,
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "positive_share": round(positive / total, 4) if total else 0.0,
        "negative_share": round(negative / total, 4) if total else 0.0,
        "mean_confidence": round(mean_conf, 4),
        "sentiment_index": round((positive - negative) / total, 4) if total else 0.0,
    }


def batch_analyze_news_file(
    input_path: Path | str = settings.NEWS_RAW_PATH,
    output_path: Path | str = settings.NEWS_SENTIMENT_PATH,
    analyzer: SentimentAnalyzer | None = None,
    model_key: str = settings.DEFAULT_SENTIMENT_MODEL,
    backend: str = "auto",
) -> pd.DataFrame:
    """Lee el histórico de noticias, lo clasifica y guarda el resultado.

    Devuelve el DataFrame con las columnas de sentimiento agregadas.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.exists():
        raise FileNotFoundError(
            f"No existe {input_path}. Ejecuta primero la recolección de noticias."
        )

    news = pd.read_csv(input_path)
    news["published_at"] = pd.to_datetime(news["published_at"], errors="coerce", utc=True)
    analyzer = analyzer or SentimentAnalyzer(model_key=model_key, backend=backend)

    analyzed = analyzer.analyze_dataframe(news, text_column="title")
    analyzed["analyzed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    analyzed.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Sentimiento guardado en %s (%s filas)", output_path, len(analyzed))
    return analyzed
