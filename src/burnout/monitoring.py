"""Monitoreo de drift de las features y las predicciones del lote."""

import numpy as np
import pandas as pd

from burnout.config import BOOLEAN, FEATURE_COLUMNS, LABELS, NOMINAL, ORDINAL, PSI_DRIFT


def _categorical_counts(expected: pd.Series, actual: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Calcula proporciones por categoría usando el mismo conjunto de categorías."""
    categories = list(dict.fromkeys([*expected.dropna().tolist(), *actual.dropna().tolist()]))
    expected_counts = expected.value_counts(normalize=True, dropna=False)
    actual_counts = actual.value_counts(normalize=True, dropna=False)
    expected_props = np.array([expected_counts.get(category, 0.0) for category in categories])
    actual_props = np.array([actual_counts.get(category, 0.0) for category in categories])
    return expected_props, actual_props


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Calcula el Population Stability Index entre dos series.

    Las series numéricas se dividen con cuantiles calculados sobre ``expected``. Las
    categóricas y booleanas se comparan por proporción de cada categoría.

    :param bins: cantidad máxima de tramos para una variable numérica.
    :return: PSI entre las dos distribuciones.
    """
    categorical = (
        isinstance(expected.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(expected.dtype)
        or pd.api.types.is_object_dtype(expected.dtype)
        or expected.name in BOOLEAN
        or expected.name in ORDINAL
        or expected.name in NOMINAL
    )

    if categorical:
        expected_props, actual_props = _categorical_counts(expected, actual)
    else:
        expected_values = expected.dropna().to_numpy(dtype=float)
        actual_values = actual.dropna().to_numpy(dtype=float)
        if len(expected_values) == 0:
            raise ValueError("La serie de referencia no puede estar vacía")

        quantiles = np.linspace(0, 1, bins + 1)
        edges = np.unique(np.quantile(expected_values, quantiles))
        edges = np.r_[[-np.inf], edges[1:-1], [np.inf]]
        expected_props = np.histogram(expected_values, bins=edges)[0] / len(expected_values)
        actual_props = (
            np.histogram(actual_values, bins=edges)[0] / len(actual_values)
            if len(actual_values)
            else np.zeros(len(edges) - 1)
        )

    epsilon = 1e-4
    expected_props = np.clip(expected_props, epsilon, None)
    actual_props = np.clip(actual_props, epsilon, None)
    expected_props = expected_props / expected_props.sum()
    actual_props = actual_props / actual_props.sum()
    return float(np.sum((actual_props - expected_props) * np.log(actual_props / expected_props)))


def drift_report(reference: pd.DataFrame, batch: pd.DataFrame) -> dict[str, float]:
    """Devuelve el PSI de cada feature del batch respecto del conjunto de referencia."""
    missing = [column for column in FEATURE_COLUMNS if column not in batch.columns]
    missing_reference = [column for column in FEATURE_COLUMNS if column not in reference.columns]
    if missing or missing_reference:
        raise ValueError(f"Faltan columnas para calcular drift: {sorted(set(missing + missing_reference))}")
    return {column: psi(reference[column], batch[column]) for column in FEATURE_COLUMNS}


def class_shares(predictions: pd.DataFrame) -> dict[str, float]:
    """Calcula la proporción de predicciones para cada clase esperada."""
    if "Burnout_Risk_Pred" not in predictions.columns:
        raise ValueError("Las predicciones no tienen la columna Burnout_Risk_Pred")
    if len(predictions) == 0:
        return {label: 0.0 for label in LABELS}
    counts = predictions["Burnout_Risk_Pred"].value_counts(normalize=True)
    return {label: float(counts.get(label, 0.0)) for label in LABELS}


def should_retrain(report: dict[str, float], threshold: float = PSI_DRIFT) -> bool:
    """Indica si alguna feature supera el umbral de PSI para activar un reentrenamiento."""
    return any(value > threshold for value in report.values())
