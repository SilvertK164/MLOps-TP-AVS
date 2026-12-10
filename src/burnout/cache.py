"""Predicciones del lote diario precalculadas en Valkey (clase 5: servir predicciones por lotes).

El DAG ``batch_predict_burnout`` guarda acá la predicción de cada estudiante del lote, y la API
la devuelve en ``GET /batch/{student_id}`` sin leer el CSV de MinIO ni correr el modelo: es una
consulta por clave que tarda milisegundos.

Cada estudiante es una clave ``burnout:pred:<Student_ID>`` con un JSON::

    {"ds": "2026-12-10", "burnout_risk": "High",
     "probabilities": {"Low": 0.0169, "Medium": 0.2241, "High": 0.7589}}

Las claves vencen a los ``PREDICTION_TTL_DAYS`` días: si un estudiante deja de aparecer en los
lotes, su predicción vieja se borra sola. Si aparece en un lote nuevo, se pisa con la nueva.

Las funciones reciben el cliente por parámetro, así los tests usan uno falso sin Valkey.
"""

import json
import os
from datetime import timedelta
from typing import Any

import pandas as pd

from burnout.config import ID_COL, LABELS, PREDICTION_TTL_DAYS, VALKEY_KEY, VALKEY_URL_DEFAULT

# Columnas de batch.predict_batch que se guardan en Valkey.
PRED_COL = "Burnout_Risk_Pred"
PROBA_COLS = {label: f"proba_{label}" for label in LABELS}


def get_client(url: str | None = None):
    """Cliente de Valkey. Por defecto usa la variable de entorno ``VALKEY_URL``.

    Se usa el cliente ``redis`` de Python: Valkey habla el mismo protocolo que Redis.
    """
    import redis

    url = url or os.getenv("VALKEY_URL", VALKEY_URL_DEFAULT)
    # Timeouts cortos: si Valkey no responde, la API contesta 503 enseguida en vez de colgarse.
    return redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=2, socket_timeout=2)


def prediction_key(student_id: Any) -> str:
    """Clave de Valkey de un estudiante, p. ej. ``burnout:pred:145181``."""
    return VALKEY_KEY.format(student_id=student_id)


def save_predictions(client, predictions: pd.DataFrame, ds: str, ttl_days: int = PREDICTION_TTL_DAYS) -> int:
    """Guarda la predicción de cada estudiante del lote del día ``ds``.

    Todas las escrituras van en un solo ``pipeline()``: un viaje de red en lugar de uno por
    estudiante. Por defecto el pipeline es una transacción (MULTI/EXEC), así que se guarda el
    lote entero o nada.

    :param client: cliente de Valkey (``get_client()`` o uno falso en los tests).
    :param predictions: la salida de ``burnout.batch.predict_batch``.
    :param ds: fecha del lote (``AAAA-MM-DD``), queda guardada junto a cada predicción.
    :param ttl_days: días hasta que vence cada clave.
    :return: cuántas claves escribió.
    :raises ValueError: si a ``predictions`` le faltan columnas.
    """
    required = [ID_COL, PRED_COL, *PROBA_COLS.values()]
    missing = [c for c in required if c not in predictions.columns]
    if missing:
        raise ValueError(f"A las predicciones les faltan columnas: {missing}")

    ttl_seconds = int(timedelta(days=ttl_days).total_seconds())
    pipe = client.pipeline()
    for row in predictions[required].to_dict("records"):
        value = {
            "ds": ds,
            "burnout_risk": row[PRED_COL],
            "probabilities": {label: float(row[col]) for label, col in PROBA_COLS.items()},
        }
        pipe.set(prediction_key(row[ID_COL]), json.dumps(value), ex=ttl_seconds)
    pipe.execute()
    return len(predictions)


def get_prediction(client, student_id: Any) -> dict | None:
    """Predicción precalculada de un estudiante, o ``None`` si no está (o ya venció).

    Si Valkey no responde, el cliente levanta su excepción de conexión: quien llama decide qué
    hacer (la API responde 503).
    """
    raw = client.get(prediction_key(student_id))
    return json.loads(raw) if raw is not None else None
