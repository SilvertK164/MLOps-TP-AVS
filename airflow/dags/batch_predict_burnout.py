"""DAG de predicción por lotes (clase 5): aplica el champion al lote de estudiantes del día."""

from datetime import datetime, timedelta

from airflow.sdk import Variable, dag, get_current_context, task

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

    info = build_batch()
    # Se guardan en Valkey recién cuando las predicciones ya están en MinIO.
    predict(info) >> cache_predictions(info)


batch_predict_burnout()
