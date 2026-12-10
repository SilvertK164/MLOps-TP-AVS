"""Tests de burnout.cache con el Valkey falso de conftest.py (sin Docker)."""

import pandas as pd
import pytest

from burnout import cache
from burnout.config import PREDICTION_TTL_DAYS


@pytest.fixture
def predictions():
    """Dos estudiantes con la forma de la salida de batch.predict_batch."""
    return pd.DataFrame(
        {
            "Student_ID": [145181, 200001],
            "proba_Low": [0.0169, 0.7],
            "proba_Medium": [0.2241, 0.2],
            "proba_High": [0.7589, 0.1],
            "Burnout_Risk_Pred": ["High", "Low"],
        }
    )


def test_guarda_y_lee_la_prediccion(valkey, predictions):
    assert cache.save_predictions(valkey, predictions, ds="2026-12-10") == 2

    pred = cache.get_prediction(valkey, 145181)
    assert pred == {
        "ds": "2026-12-10",
        "burnout_risk": "High",
        "probabilities": {"Low": 0.0169, "Medium": 0.2241, "High": 0.7589},
    }
    # La API recibe el id como texto desde la URL: tiene que encontrar la misma clave.
    assert cache.get_prediction(valkey, "200001")["burnout_risk"] == "Low"


def test_estudiante_que_no_esta_devuelve_none(valkey, predictions):
    cache.save_predictions(valkey, predictions, ds="2026-12-10")
    assert cache.get_prediction(valkey, 999999) is None


def test_las_claves_vencen(valkey, predictions):
    cache.save_predictions(valkey, predictions, ds="2026-12-10")
    assert valkey.ttl(cache.prediction_key(145181)) == PREDICTION_TTL_DAYS * 24 * 3600

    cache.save_predictions(valkey, predictions, ds="2026-12-10", ttl_days=1)
    assert valkey.ttl(cache.prediction_key(145181)) == 24 * 3600


def test_un_solo_viaje_a_valkey_por_lote(valkey, predictions):
    cache.save_predictions(valkey, predictions, ds="2026-12-10")
    assert valkey.executes == 1


def test_un_lote_nuevo_pisa_la_prediccion_vieja(valkey, predictions):
    cache.save_predictions(valkey, predictions, ds="2026-12-10")
    nuevas = predictions.assign(Burnout_Risk_Pred=["Medium", "Low"])
    cache.save_predictions(valkey, nuevas, ds="2026-12-11")

    pred = cache.get_prediction(valkey, 145181)
    assert pred["ds"] == "2026-12-11"
    assert pred["burnout_risk"] == "Medium"


def test_faltan_columnas_no_guarda_nada(valkey, predictions):
    with pytest.raises(ValueError, match="proba_High"):
        cache.save_predictions(valkey, predictions.drop(columns="proba_High"), ds="2026-12-10")
    assert valkey.data == {}
