"""Tests de la API con TestClient y modelos falsos (sin MLflow ni Docker)."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from burnout import cache
from burnout.api import EXAMPLE, ModelService, create_app


class FixedModel:
    """Modelo falso que devuelve siempre las mismas probabilidades."""

    def __init__(self, proba):
        self.proba = np.array(proba)
        self.seen = None

    def predict_proba(self, X):
        self.seen = X
        return np.tile(self.proba, (len(X), 1))


class FakeRegistry:
    """Simula el alias champion de MLflow: se puede cambiar de versión o romper."""

    def __init__(self):
        self.models = {"1": FixedModel([0.7, 0.2, 0.1]), "2": FixedModel([0.1, 0.2, 0.7])}
        self.champion = "1"
        self.down = False
        self.loads = 0

    def resolve(self):
        if self.down:
            raise ConnectionError("MLflow no responde")
        return self.champion

    def load(self, version):
        self.loads += 1
        return self.models[version]


@pytest.fixture
def registry():
    return FakeRegistry()


@pytest.fixture
def client(registry, valkey):
    service = ModelService(registry.resolve, registry.load, refresh_seconds=0)
    with TestClient(create_app(service, cache_client=valkey)) as c:
        yield c


def test_health_informa_la_version(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_version"] == "1"


def test_predict_devuelve_clase_y_probabilidades(client, registry):
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "burnout_risk": "Low",
        "probabilities": {"Low": 0.7, "Medium": 0.2, "High": 0.1},
        "model_version": "1",
    }
    # El modelo recibe las 12 features en el orden del entrenamiento, con la booleana como 0/1.
    seen = registry.models["1"].seen
    assert seen.shape == (1, 12)
    assert seen["Paid_Subscription"].tolist() == [1]


@pytest.mark.parametrize(
    "campo, valor",
    [
        ("Major_Category", "Law"),  # categoría desconocida
        ("Year_of_Study", "freshman"),  # mayúsculas
        ("Pre_Semester_GPA", 4.5),  # fuera de rango
        ("Anxiety_Level_During_Exams", 0),
        ("Weekly_GenAI_Hours", -1),
        ("Tool_Diversity", "muchas"),  # tipo incorrecto
    ],
)
def test_entradas_invalidas_dan_422(client, campo, valor):
    response = client.post("/predict", json={**EXAMPLE, campo: valor})
    assert response.status_code == 422
    assert campo in str(response.json()["detail"])


def test_feature_faltante_o_sobrante(client):
    sin_gpa = {k: v for k, v in EXAMPLE.items() if k != "Pre_Semester_GPA"}
    assert client.post("/predict", json=sin_gpa).status_code == 422
    con_fuga = {**EXAMPLE, "Post_Semester_GPA": 3.0}  # variable de resultado: no se acepta
    assert client.post("/predict", json=con_fuga).status_code == 422


def test_predict_batch(client):
    response = client.post("/predict/batch", json={"students": [EXAMPLE] * 3})
    assert response.status_code == 200
    assert [p["burnout_risk"] for p in response.json()["predictions"]] == ["Low"] * 3
    assert client.post("/predict/batch", json={"students": []}).status_code == 422


def test_recarga_cuando_cambia_el_champion(client, registry):
    assert client.post("/predict", json=EXAMPLE).json()["model_version"] == "1"
    registry.champion = "2"  # train_burnout promovió un challenger
    body = client.post("/predict", json=EXAMPLE).json()
    assert body["model_version"] == "2"
    assert body["burnout_risk"] == "High"


def test_no_recarga_si_no_cambio(client, registry):
    for _ in range(3):
        client.post("/predict", json=EXAMPLE)
    assert registry.loads == 1


def test_mlflow_caido_sigue_sirviendo_el_modelo_cargado(client, registry):
    registry.down = True
    assert client.post("/predict", json=EXAMPLE).status_code == 200
    assert "MLflow no responde" in client.get("/health").json()["error"]


def test_sin_champion_responde_503(registry):
    registry.down = True
    service = ModelService(registry.resolve, registry.load, refresh_seconds=0)
    with TestClient(create_app(service)) as c:
        assert c.get("/health").json()["status"] == "sin_modelo"
        assert c.post("/predict", json=EXAMPLE).status_code == 503
        registry.down = False
        assert c.post("/model/reload").json()["model_version"] == "1"
        assert c.post("/predict", json=EXAMPLE).status_code == 200


def test_consulta_el_alias_como_mucho_cada_refresh_seconds(registry):
    service = ModelService(registry.resolve, registry.load, refresh_seconds=3600)
    with TestClient(create_app(service)) as c:
        registry.champion = "2"
        assert c.post("/predict", json=EXAMPLE).json()["model_version"] == "1"
        assert c.post("/model/reload").json()["model_version"] == "2"


# --- GET /batch/{student_id}: predicciones del lote en Valkey --------------------


@pytest.fixture
def lote(valkey):
    """Lo que deja el DAG batch_predict_burnout en Valkey: un estudiante del lote del día."""
    predictions = pd.DataFrame(
        {
            "Student_ID": [145181],
            "proba_Low": [0.0169],
            "proba_Medium": [0.2241],
            "proba_High": [0.7589],
            "Burnout_Risk_Pred": ["High"],
        }
    )
    cache.save_predictions(valkey, predictions, ds="2026-12-10")


def test_batch_devuelve_la_prediccion_del_lote(client, lote):
    response = client.get("/batch/145181")
    assert response.status_code == 200
    assert response.json() == {
        "student_id": 145181,
        "ds": "2026-12-10",
        "burnout_risk": "High",
        "probabilities": {"Low": 0.0169, "Medium": 0.2241, "High": 0.7589},
    }


def test_batch_estudiante_que_no_esta_da_404(client, lote):
    response = client.get("/batch/999999")
    assert response.status_code == 404
    assert "999999" in response.json()["detail"]


def test_batch_id_invalido_da_422(client):
    assert client.get("/batch/abc").status_code == 422


def test_batch_valkey_caido_da_503(client, lote, valkey):
    valkey.down = True
    response = client.get("/batch/145181")
    assert response.status_code == 503
    assert "Valkey" in response.json()["detail"]
    # El resto de la API sigue funcionando.
    assert client.post("/predict", json=EXAMPLE).status_code == 200


def test_batch_no_necesita_el_modelo(registry, valkey, lote):
    """Sin champion en MLflow, /predict da 503 pero /batch sigue respondiendo desde Valkey."""
    registry.down = True
    service = ModelService(registry.resolve, registry.load, refresh_seconds=0)
    with TestClient(create_app(service, cache_client=valkey)) as c:
        assert c.post("/predict", json=EXAMPLE).status_code == 503
        assert c.get("/batch/145181").status_code == 200


def test_integracion_con_mlflow_real(tmp_path, monkeypatch):
    """Con un MLflow local (SQLite): la API carga el champion registrado y predice."""
    import mlflow

    from burnout.config import BEST_PARAMS_AMQ1, CHAMPION_ALIAS, EXPERIMENT_NAME, REGISTERED_MODEL
    from burnout.data import load_raw, make_split
    from burnout.train import log_and_register, train_and_evaluate

    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(tmp_path / "artifacts").as_uri())
    X_train, X_test, y_train, y_test = make_split(load_raw())
    sample = X_train.sample(3000, random_state=0).index
    pipeline, metrics = train_and_evaluate(
        X_train.loc[sample], y_train.loc[sample], X_test, y_test, BEST_PARAMS_AMQ1
    )
    version = log_and_register(pipeline, metrics, BEST_PARAMS_AMQ1, X_train, uri)
    mlflow.MlflowClient().set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, version)
    try:
        with TestClient(create_app(ModelService(refresh_seconds=0))) as c:
            assert c.get("/health").json()["model_version"] == "1"
            body = c.post("/predict", json=EXAMPLE).json()
            assert body["burnout_risk"] in {"Low", "Medium", "High"}
            assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-3)
    finally:
        mlflow.set_tracking_uri(None)
