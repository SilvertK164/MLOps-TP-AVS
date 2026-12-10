"""Champion/challenger: un entrenamiento nuevo solo reemplaza al champion si lo mejora.

Usa un MLflow local (SQLite en una carpeta temporal), así corre sin Docker.
"""

import mlflow
import pytest

from burnout.config import (
    BEST_PARAMS_AMQ1,
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    EXPERIMENT_NAME,
    REGISTERED_MODEL,
)
from burnout.data import load_raw, make_split
from burnout.train import log_and_register, promote_if_better, train_and_evaluate

# Un modelo deliberadamente malo: un solo árbol de profundidad 1.
WEAK_PARAMS = {**BEST_PARAMS_AMQ1, "n_estimators": 1, "max_depth": 1}


@pytest.fixture(scope="module")
def data():
    X_train, X_test, y_train, y_test = make_split(load_raw())
    # Una muestra alcanza para que el modelo bueno le gane al malo y el test sea rápido.
    sample = X_train.sample(8000, random_state=0).index
    return X_train.loc[sample], X_test, y_train.loc[sample], y_test


@pytest.fixture()
def tracking_uri(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(tmp_path / "artifacts").as_uri())
    yield uri
    mlflow.set_tracking_uri(None)


def _register(params, data, uri) -> str:
    X_train, X_test, y_train, y_test = data
    pipeline, metrics = train_and_evaluate(X_train, y_train, X_test, y_test, params)
    return log_and_register(pipeline, metrics, params, X_train, uri)


def _alias(alias: str) -> str:
    return str(mlflow.MlflowClient().get_model_version_by_alias(REGISTERED_MODEL, alias).version)


def test_registrar_no_mueve_el_champion(data, tracking_uri):
    version = _register(BEST_PARAMS_AMQ1, data, tracking_uri)
    assert _alias(CHALLENGER_ALIAS) == version
    with pytest.raises(mlflow.exceptions.MlflowException):
        _alias(CHAMPION_ALIAS)


def test_flujo_champion_challenger(data, tracking_uri):
    _, X_test, _, y_test = data

    # 1. Sin champion: el primer modelo se promueve directo.
    v1 = _register(BEST_PARAMS_AMQ1, data, tracking_uri)
    first = promote_if_better(X_test, y_test, tracking_uri)
    assert first["promoted"] and first["champion_version"] is None
    assert _alias(CHAMPION_ALIAS) == v1

    # 2. Un challenger peor queda registrado pero no toca al champion.
    v2 = _register(WEAK_PARAMS, data, tracking_uri)
    second = promote_if_better(X_test, y_test, tracking_uri)
    assert not second["promoted"]
    assert second["challenger_f1"] < second["champion_f1"]
    assert _alias(CHAMPION_ALIAS) == v1
    client = mlflow.MlflowClient()
    assert client.get_model_version(REGISTERED_MODEL, v2).tags["decision"] == "rejected"
    with pytest.raises(mlflow.exceptions.MlflowException):
        _alias(CHALLENGER_ALIAS)

    # 3. Un empate tampoco promueve: hay que mejorar estrictamente.
    _register(BEST_PARAMS_AMQ1, data, tracking_uri)
    third = promote_if_better(X_test, y_test, tracking_uri)
    assert third["challenger_f1"] == pytest.approx(third["champion_f1"])
    assert not third["promoted"]
    assert _alias(CHAMPION_ALIAS) == v1


def test_sin_challenger_falla(data, tracking_uri):
    _, X_test, _, y_test = data
    with pytest.raises(ValueError, match="challenger"):
        promote_if_better(X_test, y_test, tracking_uri)
