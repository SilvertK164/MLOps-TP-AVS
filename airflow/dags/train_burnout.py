"""DAG de entrenamiento: entrena un challenger y lo promueve a champion solo si mejora."""

from datetime import timedelta

from airflow.sdk import Asset, dag, task

# Lo publica etl_burnout al dejar el split en MinIO (mismo URI que en ese DAG).
TRAIN_DATA = Asset("s3://data/burnout/final")
DRIFT_ALERT = Asset("s3://data/burnout/monitoring/drift")

DOC_MD = """
### Reentrenamiento champion/challenger

1. **Hiperparámetros.** Busca en MLflow la mejor prueba de la búsqueda de Optuna (runs con
   `tags.stage = 'optuna'`). Esa búsqueda **no la hace este DAG**: vive en
   `notebooks/experimento_mlflow_optuna.ipynb` y hay que correrla a mano. Si nunca se corrió,
   el DAG usa los hiperparámetros que encontramos en AMq1 (`BEST_PARAMS_AMQ1`) y lo deja
   indicado en el log.
2. **Challenger.** Entrena el pipeline (preprocesador + XGBoost) con `s3://data/burnout/final/train/`
   y lo registra como nueva versión de `burnout_model_prod` con alias `challenger`.
3. **Duelo.** Evalúa champion y challenger sobre el mismo `final/test`. El challenger pasa a
   `champion` solo si tiene mejor F1 macro; si no, queda registrado sin alias y con el tag
   `decision = rejected`. Si todavía no hay champion, se promueve directo.

   Se dispara cuando `etl_burnout` actualiza el *Asset* `s3://data/burnout/final` o cuando el
   monitoreo publica `s3://data/burnout/monitoring/drift` por drift en un lote.

   **Limitación del TP:** el reentrenamiento vuelve a usar el split existente en `final/`; no entrena
   con el lote que disparó la alerta, porque todavía no tiene etiquetas. En un sistema real se
   incorporarían datos nuevos ya etiquetados antes de reentrenar.
"""

default_args = {
    "owner": "Grupo AVS",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


@dag(
    dag_id="train_burnout",
    description="Entrena un challenger y lo promueve a champion solo si mejora el F1 macro",
    doc_md=DOC_MD,
    schedule=TRAIN_DATA | DRIFT_ALERT,
    catchup=False,
    dagrun_timeout=timedelta(minutes=30),
    default_args=default_args,
    tags=["Train", "Burnout"],
)
def train_burnout():
    @task
    def best_params() -> dict:
        """Hiperparámetros de la mejor prueba de Optuna en MLflow (o los de AMq1)."""
        import mlflow

        from burnout.config import BEST_PARAMS_AMQ1, EXPERIMENT_NAME

        experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            print("No hay experimento en MLflow: uso los hiperparámetros de AMq1")
            return {"params": BEST_PARAMS_AMQ1, "source": "amq1"}
        runs = mlflow.search_runs(
            [experiment.experiment_id],
            filter_string="tags.stage = 'optuna'",
            order_by=["metrics.cv_f1_macro DESC"],
            max_results=1,
        )
        if runs.empty:
            print("No se corrió la búsqueda de Optuna (notebook): uso los hiperparámetros de AMq1")
            return {"params": BEST_PARAMS_AMQ1, "source": "amq1"}
        # MLflow guarda los parámetros como texto: se recuperan con el tipo de AMq1.
        best = runs.iloc[0]
        params = {k: type(v)(best[f"params.{k}"]) for k, v in BEST_PARAMS_AMQ1.items()}
        return {"params": params, "source": f"run {best['run_id']}"}

    @task
    def train_challenger(choice: dict) -> str:
        """Entrena, evalúa en test y registra la nueva versión con alias ``challenger``."""
        import os

        from burnout import storage
        from burnout.config import S3_KEYS
        from burnout.train import log_and_register, train_and_evaluate

        X_train = storage.read_csv(S3_KEYS["X_train"])
        y_train = storage.read_csv(S3_KEYS["y_train"]).squeeze("columns")
        X_test = storage.read_csv(S3_KEYS["X_test"])
        y_test = storage.read_csv(S3_KEYS["y_test"]).squeeze("columns")

        pipeline, metrics = train_and_evaluate(X_train, y_train, X_test, y_test, choice["params"])
        print(f"Hiperparámetros: {choice['source']} → F1 macro test = {metrics['f1_macro']:.4f}")
        return log_and_register(
            pipeline,
            metrics,
            choice["params"],
            X_train,
            tracking_uri=os.environ["MLFLOW_TRACKING_URI"],
            run_name="train_dag",
        )

    @task
    def champion_vs_challenger(challenger_version: str) -> str:
        """Compara los dos modelos sobre el mismo test y mueve ``champion`` solo si mejora.

        Devuelve el resumen como texto: Airflow 3.0.2 rechaza guardar en XCom un diccionario con
        valores ``None`` (los hay cuando todavía no existe un champion).
        """
        import os

        from burnout import storage
        from burnout.config import S3_KEYS
        from burnout.train import describe, promote_if_better

        X_test = storage.read_csv(S3_KEYS["X_test"])
        y_test = storage.read_csv(S3_KEYS["y_test"]).squeeze("columns")
        result = promote_if_better(X_test, y_test, tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
        summary = describe(result)
        print(summary)
        return summary

    champion_vs_challenger(train_challenger(best_params()))


train_burnout()
