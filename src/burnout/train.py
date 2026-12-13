"""Entrenamiento, registro en MLflow y promoción champion/challenger.

Flujo de un reentrenamiento (lo usan el DAG ``train_burnout``, el notebook de Optuna y la CLI):

1. :func:`train_and_evaluate` ajusta el pipeline y lo evalúa en test.
2. :func:`log_and_register` lo registra en el Model Registry con alias ``challenger``.
3. :func:`promote_if_better` evalúa champion y challenger sobre **el mismo test** y mueve el alias
   ``champion`` solo si el challenger tiene mejor F1 macro. Si no hay champion, promueve directo.

Uso desde la terminal (en la raíz del repo, con el entorno activado)::

    python -m burnout.train                                   # solo entrena y evalúa
    python -m burnout.train --mlflow-uri http://localhost:5001  # además registra y compara
    python -m burnout.train --mlflow-uri http://mlflow:5000 --promote-only  # solo el duelo

``--promote-only`` compara el challenger ya registrado (por ejemplo, el de la notebook) con el
champion. La notebook en modo Docker lo corre dentro del contenedor de Airflow: XGBoost guarda en
el modelo el estado de su generador aleatorio con el formato de la librería de C++ del sistema, y
un modelo entrenado en Linux no se puede cargar en Windows.
"""

import argparse

import pandas as pd
from sklearn.pipeline import Pipeline

from burnout.config import (
    BEST_PARAMS_AMQ1,
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    EXPERIMENT_NAME,
    REGISTERED_MODEL,
    SKOPS_TRUSTED_TYPES,
)
from burnout.data import load_raw, make_split
from burnout.model import make_pipeline, test_metrics


def train_and_evaluate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: dict | None = None,
) -> tuple[Pipeline, dict[str, float]]:
    """Ajusta el pipeline con ``params`` (por defecto, los de AMq1) y lo evalúa en test."""
    pipeline = make_pipeline(**(params or BEST_PARAMS_AMQ1)).fit(X_train, y_train)
    return pipeline, test_metrics(y_test, pipeline.predict(X_test))


def log_and_register(
    pipeline: Pipeline,
    metrics: dict[str, float],
    params: dict,
    X_example: pd.DataFrame,
    tracking_uri: str,
    run_name: str = "final_model",
) -> str:
    """Registra el modelo en MLflow como nueva versión con alias ``challenger``.

    No toca el alias ``champion``: eso lo decide :func:`promote_if_better`.

    :return: número de versión registrada.
    """
    import mlflow
    from mlflow.models import infer_signature

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=run_name, tags={"stage": "final"}):
        mlflow.log_params(params)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        signature = infer_signature(X_example, pipeline.predict(X_example))
        info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=signature,
            input_example=X_example.head(3),
            registered_model_name=REGISTERED_MODEL,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    version = str(info.registered_model_version)
    mlflow.MlflowClient().set_registered_model_alias(REGISTERED_MODEL, CHALLENGER_ALIAS, version)
    return version


def _alias_version(client, alias: str) -> str | None:
    """Versión a la que apunta ``alias``, o ``None`` si el alias no existe."""
    from mlflow.exceptions import MlflowException

    try:
        return str(client.get_model_version_by_alias(REGISTERED_MODEL, alias).version)
    except MlflowException:
        return None


def promote_if_better(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    tracking_uri: str,
    min_improvement: float = 0.0,
) -> dict:
    """Compara challenger contra champion y mueve el alias ``champion`` solo si mejora.

    Los dos modelos se evalúan sobre el mismo ``X_test``/``y_test``, así la comparación es justa
    aunque el ETL haya generado datos nuevos desde que se entrenó el champion.

    - Sin champion (primer entrenamiento): el challenger se promueve directo.
    - Challenger con F1 macro > champion + ``min_improvement``: pasa a champion.
    - Si no: el champion sigue igual y el challenger queda registrado, sin alias.

    En los dos casos se quita el alias ``challenger`` y la versión evaluada queda con los tags
    ``decision`` (``promoted`` / ``rejected``) y ``test_f1_macro``, y el champion vigente con
    ``champion_f1_macro`` del último duelo.

    :return: resumen con versiones, F1 de cada uno y la decisión.
    """
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()

    challenger = _alias_version(client, CHALLENGER_ALIAS)
    if challenger is None:
        raise ValueError(f"No hay ninguna versión con alias '{CHALLENGER_ALIAS}' para evaluar")
    champion = _alias_version(client, CHAMPION_ALIAS)

    def f1(version: str) -> float:
        model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}/{version}")
        return test_metrics(y_test, model.predict(X_test))["f1_macro"]

    challenger_f1 = f1(challenger)
    champion_f1 = f1(champion) if champion is not None else None
    promote = champion_f1 is None or challenger_f1 > champion_f1 + min_improvement

    if promote:
        client.set_registered_model_alias(REGISTERED_MODEL, CHAMPION_ALIAS, challenger)
    client.delete_registered_model_alias(REGISTERED_MODEL, CHALLENGER_ALIAS)
    decision = "promoted" if promote else "rejected"
    client.set_model_version_tag(REGISTERED_MODEL, challenger, "decision", decision)
    client.set_model_version_tag(REGISTERED_MODEL, challenger, "test_f1_macro", f"{challenger_f1:.4f}")
    if champion is not None:
        client.set_model_version_tag(REGISTERED_MODEL, champion, "champion_f1_macro", f"{champion_f1:.4f}")

    return {
        "challenger_version": challenger,
        "challenger_f1": challenger_f1,
        "champion_version": champion,
        "champion_f1": champion_f1,
        "promoted": promote,
        "champion_now": challenger if promote else champion,
    }


def describe(result: dict) -> str:
    """Una línea legible con el resultado de :func:`promote_if_better`."""
    ch = f"challenger v{result['challenger_version']} (F1 {result['challenger_f1']:.4f})"
    if result["champion_version"] is None:
        return f"No había champion: {ch} pasa a champion"
    cp = f"champion v{result['champion_version']} (F1 {result['champion_f1']:.4f})"
    if result["promoted"]:
        return f"{ch} supera al {cp}: pasa a champion"
    return f"{ch} no supera al {cp}: el champion no cambia"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mlflow-uri", help="URI del servidor de MLflow (opcional)")
    parser.add_argument(
        "--promote-only",
        action="store_true",
        help="no entrena: solo compara el challenger registrado con el champion",
    )
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = make_split(load_raw())
    if args.promote_only:
        if not args.mlflow_uri:
            parser.error("--promote-only necesita --mlflow-uri")
        print(describe(promote_if_better(X_test, y_test, args.mlflow_uri)))
        return

    pipeline, metrics = train_and_evaluate(X_train, y_train, X_test, y_test)
    for name, value in metrics.items():
        print(f"{name:>18}: {value:.4f}")

    if args.mlflow_uri:
        version = log_and_register(pipeline, metrics, BEST_PARAMS_AMQ1, X_train, args.mlflow_uri)
        print(f"Registrado {REGISTERED_MODEL} v{version} como '{CHALLENGER_ALIAS}'")
        print(describe(promote_if_better(X_test, y_test, args.mlflow_uri)))


if __name__ == "__main__":
    main()
