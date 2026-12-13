"""DAG de predicción por lotes (clase 5): aplica el champion al lote de estudiantes del día."""

from datetime import datetime, timedelta

from airflow.sdk import Asset, Variable, dag, get_current_context, task

DRIFT_ALERT = Asset("s3://data/burnout/monitoring/drift")

DOC_MD = """
### Predicción por lotes diaria del riesgo de burnout

Todos los días precalculamos el riesgo de burnout de los estudiantes que respondieron la
encuesta de uso de IA, para que otros sistemas lo consulten sin esperar al modelo.

**De dónde sale el lote.** El sistema de origen deja el archivo del día en
`s3://data/burnout/batch/incoming/AAAA-MM-DD.csv` (una fila por estudiante, con `Student_ID` y
las 12 features). Si para la fecha lógica de la corrida no hay archivo, el lote se **simula**
con una muestra del dataset (tamaño en la variable de Airflow `burnout_batch_size`) y una
semilla que depende de la fecha: cada día son estudiantes distintos y re-ejecutar un día
reproduce el mismo lote.

1. `build_batch`: arma y valida el lote y lo guarda en `batch/AAAA-MM-DD/input.csv`.
2. `predict`: carga `models:/burnout_model_prod@champion` y guarda clase y probabilidades en
   `batch/AAAA-MM-DD/predictions.csv` (y una copia en `batch/latest/predictions.csv`).
3. `cache_predictions`: copia esas predicciones a Valkey (una clave por estudiante, vencen a
   los 7 días) para que la API las devuelva en `GET /batch/{student_id}` sin leer MinIO.
4. `monitor`: compara las features del lote con `X_train`, registra los PSI y las proporciones
   de las clases predichas en el experimento `Burnout Monitoring` de MLflow.
5. Si alguna feature supera PSI 0,25, `alert_drift` publica el Asset
   `s3://data/burnout/monitoring/drift`, que también dispara `train_burnout`.

Requiere haber corrido antes `etl_burnout` y `train_burnout`.
"""

default_args = {
    "owner": "Grupo AVS",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


def _run_date() -> str:
    """Fecha lógica de la corrida (``AAAA-MM-DD``); en una corrida manual sin fecha, hoy."""
    context = get_current_context()
    return context.get("ds") or datetime.now().date().isoformat()


@dag(
    dag_id="batch_predict_burnout",
    description="Predicción diaria por lotes con el modelo champion",
    doc_md=DOC_MD,
    schedule="@daily",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    dagrun_timeout=timedelta(minutes=15),
    default_args=default_args,
    tags=["Batch", "Burnout"],
)
def batch_predict_burnout():
    @task
    def build_batch() -> dict:
        """Arma el lote del día (real o simulado) y lo guarda particionado por fecha."""
        from burnout.batch import build_daily_batch

        ds = _run_date()
        size = int(Variable.get("burnout_batch_size", default=500))
        batch, source = build_daily_batch(ds, size)
        print(f"Lote {ds}: {len(batch)} estudiantes ({source})")
        return {"ds": ds, "rows": len(batch), "source": source}

    @task
    def predict(info: dict) -> str:
        """Predice con el champion y guarda clase y probabilidades por estudiante."""
        import mlflow

        from burnout import storage
        from burnout.batch import predict_batch, save_predictions
        from burnout.config import CHAMPION_ALIAS, REGISTERED_MODEL, batch_keys

        batch = storage.read_csv(batch_keys(info["ds"])["input"])
        model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}@{CHAMPION_ALIAS}")
        out = predict_batch(model, batch)
        print(f"{info['rows']} estudiantes:\n{out['Burnout_Risk_Pred'].value_counts()}")
        return save_predictions(out, info["ds"])

    @task
    def cache_predictions(info: dict) -> int:
        """Copia las predicciones del día a Valkey para servirlas desde la API."""
        from burnout import cache, storage
        from burnout.config import batch_keys

        predictions = storage.read_csv(batch_keys(info["ds"])["predictions"])
        saved = cache.save_predictions(cache.get_client(), predictions, info["ds"])
        print(f"{saved} predicciones guardadas en Valkey")
        return saved

    @task
    def monitor(info: dict) -> dict:
        """Compara el lote con el entrenamiento y registra el drift en MLflow."""
        import mlflow

        from burnout import storage
        from burnout.config import MONITORING_EXPERIMENT_NAME, PSI_DRIFT, S3_KEYS, batch_keys, monitoring_key
        from burnout.monitoring import class_shares, drift_report, should_retrain

        ds = info["ds"]
        reference = storage.read_csv(S3_KEYS["X_train"])
        batch = storage.read_csv(batch_keys(ds)["input"])
        predictions = storage.read_csv(batch_keys(ds)["predictions"])

        report = drift_report(reference, batch)
        shares = class_shares(predictions)
        drift = should_retrain(report)
        drift_features = [feature for feature, value in report.items() if value > PSI_DRIFT]

        mlflow.set_experiment(MONITORING_EXPERIMENT_NAME)
        with mlflow.start_run(run_name=f"batch_{ds}") as run:
            metrics = {f"psi_{feature}": value for feature, value in report.items()}
            metrics["psi_max"] = max(report.values(), default=0.0)
            metrics.update(
                {
                    "share_low": shares["Low"],
                    "share_medium": shares["Medium"],
                    "share_high": shares["High"],
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.set_tag("drift", "true" if drift else "false")
            run_id = run.info.run_id

        storage.write_json(
            {"ds": ds, "psi": report, "class_shares": shares, "drift": drift},
            monitoring_key(ds),
        )
        if drift_features:
            print(f"Drift detectado en {ds}: {', '.join(drift_features)}")
        else:
            print(f"Sin drift por encima de PSI > {PSI_DRIFT} en {ds}")
        return {"ds": ds, "drift": drift, "run_id": run_id, "report": report}

    @task.short_circuit
    def drift_detected(result: dict) -> bool:
        """Continúa el DAG solo si alguna feature supera el umbral de PSI."""
        from burnout.monitoring import should_retrain

        return should_retrain(result["report"])

    @task(outlets=[DRIFT_ALERT])
    def alert_drift() -> None:
        """Publica el Asset de alerta para disparar el DAG de entrenamiento."""
        print("Asset de drift publicado: s3://data/burnout/monitoring/drift")

    info = build_batch()
    predictions_ready = predict(info)
    # Valkey y el monitoreo leen las predicciones del día: corren cuando ya están en MinIO.
    predictions_ready >> cache_predictions(info)
    monitoring_result = monitor(info)
    predictions_ready >> monitoring_result
    drift_detected(monitoring_result) >> alert_drift()


batch_predict_burnout()
