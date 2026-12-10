"""Predicción por lotes diaria. El DAG ``batch_predict_burnout`` usa estas funciones.

**De dónde sale el lote de cada día.** Suponemos que la facultad junta todos los días las
respuestas de una encuesta sobre uso de IA y deja el archivo en
``s3://data/burnout/batch/incoming/AAAA-MM-DD.csv`` (una fila por estudiante, con
``Student_ID`` y las 12 features). El DAG predice el archivo de su fecha lógica.

Como en el TP no hay un sistema de origen real, si ese archivo no existe el lote se **simula**:
una muestra del dataset sin las variables de fin de semestre, con una semilla que depende de la
fecha. Así cada día predice estudiantes distintos y re-ejecutar un día da el mismo lote.

Todo queda particionado por fecha: ``batch/AAAA-MM-DD/input.csv`` y
``batch/AAAA-MM-DD/predictions.csv``, y una copia de lo último en ``batch/latest/``.
"""

import pandas as pd
from botocore.exceptions import ClientError

from burnout import storage
from burnout.config import FEATURE_COLUMNS, ID_COL, LABELS, NOMINAL, ORDINAL, OUTCOMES, S3_KEYS, batch_keys
from burnout.data import decode_target, select_features


def validate_batch(batch: pd.DataFrame) -> None:
    """Chequea que el lote tenga ``Student_ID``, las features y categorías conocidas.

    :raises ValueError: con las columnas faltantes o las categorías desconocidas.
    """
    missing = [c for c in [ID_COL, *FEATURE_COLUMNS] if c not in batch.columns]
    if missing:
        raise ValueError(f"Al lote le faltan columnas: {missing}")
    for col in FEATURE_COLUMNS:
        categories = ORDINAL.get(col) or NOMINAL.get(col)
        if categories:
            unknown = set(batch[col].dropna().unique()) - set(categories)
            if unknown:
                raise ValueError(f"Categorías desconocidas en {col}: {sorted(unknown)}")
    if batch[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("El lote tiene valores nulos en las features")


def simulate_batch(ds: str, size: int) -> pd.DataFrame:
    """Lote simulado del día ``ds``: muestra del crudo sin variables de resultado."""
    seed = int(ds.replace("-", ""))
    raw = storage.read_csv(S3_KEYS["raw"])
    return raw.sample(size, random_state=seed).drop(columns=OUTCOMES).reset_index(drop=True)


def build_daily_batch(ds: str, size: int = 500) -> tuple[pd.DataFrame, str]:
    """Arma el lote del día ``ds`` y lo guarda en ``batch/ds/input.csv``.

    :return: el lote y su origen (``"incoming"`` o ``"simulated"``).
    """
    keys = batch_keys(ds)
    try:
        batch, source = storage.read_csv(keys["incoming"]), "incoming"
    except ClientError as e:
        if e.response["Error"]["Code"] not in {"NoSuchKey", "404"}:
            raise
        batch, source = simulate_batch(ds, size), "simulated"
    validate_batch(batch)
    storage.write_csv(batch, keys["input"])
    return batch, source


def predict_batch(model, batch: pd.DataFrame) -> pd.DataFrame:
    """Aplica el modelo a un lote de estudiantes.

    :param model: pipeline entrenado (preprocesador + XGBoost), p. ej. el champion de MLflow.
    :param batch: una fila por estudiante, con ``Student_ID`` y las features (las columnas que
        sobren se ignoran).
    :return: ``Student_ID``, la probabilidad de cada clase y la clase predicha.
    """
    X = select_features(batch)
    proba = pd.DataFrame(model.predict_proba(X), columns=[f"proba_{label}" for label in LABELS]).round(4)
    out = pd.concat([batch[[ID_COL]].reset_index(drop=True), proba], axis=1)
    out["Burnout_Risk_Pred"] = decode_target(model.predict(X))
    return out


def save_predictions(predictions: pd.DataFrame, ds: str) -> str:
    """Guarda las predicciones en ``batch/ds/predictions.csv`` y en ``batch/latest/``."""
    storage.write_csv(predictions, S3_KEYS["batch_latest"])
    return storage.write_csv(predictions, batch_keys(ds)["predictions"])
