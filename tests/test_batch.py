"""Lote diario: rutas por fecha, archivo del sistema de origen o simulación reproducible."""

import pandas as pd
import pytest

from burnout import etl, storage
from burnout.batch import build_daily_batch, predict_batch, save_predictions, validate_batch
from burnout.config import DATA_RAW, ID_COL, OUTCOMES, S3_KEYS, batch_keys


class ConstantModel:
    """Modelo falso: siempre predice Medium con probabilidades fijas."""

    def predict_proba(self, X):
        return [[0.2, 0.5, 0.3]] * len(X)

    def predict(self, X):
        return [1] * len(X)


@pytest.fixture
def raw_in_s3(fake_s3):
    etl.extract()
    return fake_s3


def test_sin_archivo_del_dia_simula_un_lote_distinto_por_fecha(raw_in_s3):
    lunes, source = build_daily_batch("2026-12-07", size=50)
    martes, _ = build_daily_batch("2026-12-08", size=50)
    assert source == "simulated"
    assert len(lunes) == 50
    assert not set(OUTCOMES) & set(lunes.columns)
    assert set(lunes[ID_COL]) != set(martes[ID_COL])
    # Queda guardado en la partición de su fecha.
    guardado = storage.read_csv(batch_keys("2026-12-07")["input"])
    assert guardado[ID_COL].tolist() == lunes[ID_COL].tolist()


def test_reejecutar_un_dia_reproduce_el_lote(raw_in_s3):
    a, _ = build_daily_batch("2026-12-07", size=50)
    b, _ = build_daily_batch("2026-12-07", size=50)
    pd.testing.assert_frame_equal(a, b)


def test_usa_el_archivo_del_sistema_de_origen(raw_in_s3):
    llegada = storage.read_csv(S3_KEYS["raw"]).head(7).drop(columns=OUTCOMES)
    storage.write_csv(llegada, batch_keys("2026-12-09")["incoming"])
    batch, source = build_daily_batch("2026-12-09", size=500)
    assert source == "incoming"
    assert batch[ID_COL].tolist() == llegada[ID_COL].tolist()


def test_archivo_de_origen_invalido_corta(raw_in_s3):
    llegada = storage.read_csv(S3_KEYS["raw"]).head(5).drop(columns=["Tool_Diversity"])
    storage.write_csv(llegada, batch_keys("2026-12-09")["incoming"])
    with pytest.raises(ValueError, match="Tool_Diversity"):
        build_daily_batch("2026-12-09")


def test_categoria_desconocida():
    batch = pd.read_csv(DATA_RAW).head(3)
    batch.loc[1, "Major_Category"] = "Law"
    with pytest.raises(ValueError, match="Major_Category"):
        validate_batch(batch)


def test_predicciones_por_fecha_y_latest(raw_in_s3):
    batch, _ = build_daily_batch("2026-12-07", size=10)
    out = predict_batch(ConstantModel(), batch)
    uri = save_predictions(out, "2026-12-07")
    assert uri.endswith("batch/2026-12-07/predictions.csv")
    latest = storage.read_csv(S3_KEYS["batch_latest"])
    assert (latest["Burnout_Risk_Pred"] == "Medium").all()
    assert latest[ID_COL].tolist() == batch[ID_COL].tolist()
