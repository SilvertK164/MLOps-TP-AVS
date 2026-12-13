# Riesgo de burnout en producción: TP de MLOps

Trabajo práctico de **Operaciones de Aprendizaje Automático I** (CEIA, FIUBA). Llevamos a un entorno
productivo el modelo de nuestro TP de Aprendizaje de Máquina I
([AM-TP-SVA](https://github.com/SilvertK164/AM-TP-SVA)): un **XGBoost que predice el riesgo de burnout**
(Low / Medium / High) de un estudiante a partir de cómo usa la IA generativa.

Nivel elegido: **en contenedores**. Todo el ambiente productivo corre con Docker Compose.

## Integrantes

| Nombre | Usuario de GitHub |
|---|---|
| Victoria Villalba Tevez | [vivillalbatevez](https://github.com/vivillalbatevez) |
| Silvert Kevin Quispe Pacompia | [SilvertK164](https://github.com/SilvertK164) |
| Hernando Alexis González | [halexisgonzalez](https://github.com/halexisgonzalez) |

## Estado

- **Primera entrega (clase 5):** aprobada. Checklist en [docs/entrega_1.md](docs/entrega_1.md).
- **Entrega final:** checklist y reparto de tareas en [docs/entrega_final.md](docs/entrega_final.md).
  Los cambios desde la primera entrega están en el [CHANGELOG](CHANGELOG.md).

## Arquitectura

```mermaid
flowchart LR
    csv[("CSV del dataset<br/>data/raw")]

    subgraph airflow["Apache Airflow (orquestación)"]
        etl["DAG etl_burnout<br/>validación y split"]
        train["DAG train_burnout<br/>champion / challenger"]
        batch["DAG batch_predict_burnout<br/>@daily"]
        monitor["monitor<br/>PSI del lote"]
        drift["Asset de drift<br/>monitoring/drift"]
    end

    subgraph minio["MinIO: Data Lake s3://data/burnout"]
        rawS3[("raw/")]
        final[("final/ train y test<br/>data_info/")]
        lote[("batch/AAAA-MM-DD/<br/>input y predictions")]
    end

    subgraph mlflow["MLflow (PostgreSQL + MinIO)"]
        exp["Experimento Burnout Risk<br/>runs de Optuna y de entrenamiento"]
        reg["Model Registry<br/>burnout_model_prod@champion"]
    end

    nb["Notebook de Optuna<br/>(se corre a mano)"]
    valkey[("Valkey<br/>una clave por estudiante")]
    api["FastAPI<br/>POST /predict<br/>GET /batch/{id}"]
    user(["Cliente"])

    csv --> etl --> rawS3
    etl --> final
    final -- "Asset s3://data/burnout/final" --> train
    nb -- "40 pruebas" --> exp
    exp -- "mejores hiperparámetros" --> train
    train -- "promueve solo si mejora" --> reg
    reg --> batch
    batch --> lote
    batch -- "predicciones del día" --> valkey
    valkey --> api
    batch --> monitor
    monitor -- "PSI > 0,25" --> drift
    drift -- "dispara reentrenamiento" --> train
    reg --> api
    user <--> api
```

| Servicio | Para qué lo usamos |
|---|---|
| **Airflow** 3 (CeleryExecutor) | Orquesta el ETL, el reentrenamiento y la predicción diaria |
| **MLflow** 3 | Registra experimentos, datasets y modelos. El alias `champion` marca el modelo en producción |
| **MinIO** | Data Lake compatible con S3: datos crudos, split, lotes diarios y artefactos de MLflow |
| **PostgreSQL** | Base de metadatos de Airflow y de MLflow |
| **Valkey** | Broker de Celery para Airflow (base 0) y predicciones del lote diario para la API (base 1) |
| **FastAPI** | API REST de inferencia en línea con el champion |

## El modelo

| | |
|---|---|
| Dataset | [Impact of AI on Students](https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students) (Kaggle, CC0), 50.000 estudiantes. Diccionario en [data/README.md](data/README.md) |
| Objetivo | `Burnout_Risk_Level`: clasificación en 3 clases |
| Features | 12: hábitos de uso de IA y contexto. Excluimos `Post_Semester_GPA` y `Skill_Retention_Score` por fuga de información |
| Modelo | Preprocesador (ordinal + one-hot) + XGBoost |
| Métrica | F1 macro en test: **0,540** con el champion actual (v1, hiperparámetros de AMq1), en el contenedor de Airflow. Con los de Optuna da 0,538 y no lo supera. AMq1 informó 0,5405 (IC 95 % de 0,531 a 0,550) |

## Flujo

1. **ETL** (`etl_burnout`, manual). Sube el CSV a MinIO, valida el esquema y deja el split 80/20 en
   `s3://data/burnout/final/`. Al terminar publica el *Asset* `s3://data/burnout/final`.
2. **Búsqueda de hiperparámetros** (notebook, manual). `notebooks/experimento_mlflow_optuna.ipynb`
   corre 40 pruebas de Optuna y las registra en MLflow como runs anidados. **No la hace ningún DAG**:
   se corre a mano. Si nunca se corrió, el entrenamiento usa los hiperparámetros de AMq1.
3. **Reentrenamiento champion/challenger** (`train_burnout`). Lo dispara el Asset de datos o el de
   drift. Entrena con los mejores hiperparámetros de MLflow y registra la versión nueva como
   `challenger`. Evalúa champion y challenger sobre el mismo test y mueve `champion` **solo si el
   challenger tiene mejor F1 macro**. La notebook usa la misma regla.
4. **Predicción por lotes diaria** (`batch_predict_burnout`, `@daily`). El sistema de origen deja los
   estudiantes del día en `batch/incoming/AAAA-MM-DD.csv`. Si no llega, el DAG simula el lote con una
   semilla que depende de la fecha. Las predicciones quedan en `batch/AAAA-MM-DD/` y en Valkey (una
   clave por estudiante, 7 días) para servirlas en `GET /batch/{student_id}`.
5. **Monitoreo y drift.** Después de predecir, `monitor` calcula el PSI de cada feature del lote contra
   `X_train` (estable < 0,1, moderado hasta 0,25, drift > 0,25) y lo registra en el experimento
   **Burnout Monitoring** de MLflow y en `monitoring/AAAA-MM-DD.json`. Con drift, publica un Asset que
   dispara `train_burnout`. Limitación: reentrena con el split de `final/`, porque el lote no tiene
   etiquetas. En un sistema real se sumarían datos nuevos ya etiquetados.
6. **Inferencia en línea** (FastAPI). `POST /predict` valida las 12 features y responde con la clase
   y las probabilidades del champion. Si `train_burnout` promueve un modelo nuevo, la API lo carga
   sola en menos de un minuto, sin reiniciarse.

## Estructura

```
├── src/burnout/             # el modelo de AMq1 como paquete
│   ├── config.py            #   esquema, features, hiperparámetros, nombres de MLflow y S3
│   ├── data.py              #   carga, validación y split
│   ├── model.py             #   preprocesador, pipeline de XGBoost y métricas
│   ├── train.py             #   entrenamiento, registro y promoción champion/challenger
│   ├── etl.py               #   pasos del DAG de ETL
│   ├── batch.py             #   lote diario y predicción por lotes
│   ├── monitoring.py        #   PSI, reporte de drift y proporción de clases
│   ├── cache.py             #   predicciones del lote en Valkey
│   ├── api.py               #   API REST con FastAPI
│   └── storage.py           #   lectura y escritura en MinIO/S3 con boto3
├── airflow/
│   ├── dags/                # etl_burnout, train_burnout, batch_predict_burnout
│   └── secrets/             # variables y conexiones de Airflow
├── notebooks/
│   └── experimento_mlflow_optuna.ipynb   # búsqueda de hiperparámetros registrada en MLflow
├── tests/                   # pytest: datos, ETL, modelo, lotes, champion/challenger, drift, Valkey y API
├── .github/workflows/       # CI: linter, tests, imágenes de Docker y carga de los DAGs
├── dockerfiles/             # imágenes de Airflow, MLflow, PostgreSQL y FastAPI
├── docker-compose.yaml      # el ambiente productivo (basado en amq2-service-ml)
├── data/raw/                # CSV original (no se edita)
└── docs/                    # entregas e instalación de Docker
```

## Cómo correrlo

### 1. Ambiente productivo (Docker)

Primero hay que instalar Docker Desktop: ver [docs/instalacion_docker_windows.md](docs/instalacion_docker_windows.md).

```bash
docker compose --profile all up -d
```

| Servicio | URL |
|---|---|
| Airflow | http://localhost:8080 (airflow / airflow) |
| MLflow | http://localhost:5001 |
| MinIO | http://localhost:9001 (minio / minio123) |
| API | http://localhost:8800/docs |

Orden de ejecución:

1. Activar `etl_burnout` y `train_burnout` en la UI de Airflow (los DAGs se crean pausados).
2. Disparar `etl_burnout`. Al terminar, Airflow dispara solo `train_burnout`, que deja el primer
   champion (con los hiperparámetros de AMq1).
3. (Opcional) Correr `notebooks/experimento_mlflow_optuna.ipynb` desde el entorno local (punto 2).
   Detecta Docker y registra en el MLflow del compose. Su modelo final compite con el champion.
   Si después se vuelve a disparar `train_burnout`, usa la mejor prueba de Optuna.
4. Activar `batch_predict_burnout`: predice el lote de cada día (al activarlo corre una vez enseguida).
5. Probar la API en http://localhost:8800/docs o desde la terminal:

```bash
curl -X POST http://localhost:8800/predict -H "Content-Type: application/json" -d '{
  "Pre_Semester_GPA": 2.42, "Weekly_GenAI_Hours": 23.3, "Tool_Diversity": 1,
  "Traditional_Study_Hours": 8.1, "Perceived_AI_Dependency": 5, "Anxiety_Level_During_Exams": 6,
  "Paid_Subscription": true, "Year_of_Study": "Senior", "Prompt_Engineering_Skill": "Beginner",
  "Major_Category": "Humanities", "Primary_Use_Case": "Copywriting/Drafting",
  "Institutional_Policy": "Allowed_With_Citation"}'
```

Con el modelo entrenado con los hiperparámetros de AMq1 (la versión y las probabilidades cambian según
qué modelo sea el champion):

```json
{"burnout_risk": "High", "probabilities": {"Low": 0.0169, "Medium": 0.2241, "High": 0.7589}, "model_version": "1"}
```

| Endpoint | Qué hace |
|---|---|
| `GET /health` | Si hay un modelo cargado y qué versión es |
| `POST /predict` | Riesgo de un estudiante. 422 si falta una feature, sobra un campo, la categoría no existe o el valor está fuera de rango |
| `POST /predict/batch` | Lo mismo para hasta 1000 estudiantes |
| `GET /batch/{student_id}` | La predicción del lote diario, leída de Valkey (404 si no está, 503 si Valkey no responde) |
| `POST /model/reload` | Vuelve a leer el champion de MLflow sin esperar el minuto |
| `GET /stats` | Pedidos, predicciones por clase, errores 422 y latencia promedio |

**API key opcional.** Con `API_KEY` vacía en `.env`, la API queda abierta. Si se define una, los `POST`
exigen el header `X-API-Key`. `/`, `/health`, `/stats`, `/batch/{id}` y `/docs` quedan abiertos.

Los mismos pasos desde la terminal:

```bash
docker exec airflow-apiserver airflow dags unpause etl_burnout
docker exec airflow-apiserver airflow dags unpause train_burnout
docker exec airflow-apiserver airflow dags trigger etl_burnout
# cuando train_burnout terminó:
docker exec airflow-apiserver airflow dags unpause batch_predict_burnout
```

### 2. Entorno local (sin Docker)

Requisito: Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt   # incluye el paquete del TP (pip install -e .)
```

```bash
pytest                       # tests (unos 30 segundos)
ruff check .                 # linter
python -m burnout.train      # entrena y evalúa el modelo final
```

En cada push y pull request, GitHub Actions corre `ruff check`, `ruff format --check` y `pytest`, y
además valida el compose, construye las imágenes y carga los DAGs en Airflow 3.0.2
([.github/workflows/ci.yml](.github/workflows/ci.yml)).

Sin Docker, el notebook de Optuna usa un MLflow local con SQLite
(`mlflow ui --backend-store-uri sqlite:///notebooks/_salidas/mlflow.db --port 5001`).

### Diferencias con el repositorio base de la cátedra

Partimos de [amq2-service-ml](https://github.com/facundolucianna/amq2-service-ml) (licencia Apache 2.0,
copia en [LICENSE.amq2-service-ml](LICENSE.amq2-service-ml)). Lo que cambiamos:

- `docker-compose.yaml`: monta `src/` y `data/` en Airflow y `src/` en FastAPI, define `PYTHONPATH`,
  `MLFLOW_TRACKING_URI`, `VALKEY_URL` y `API_KEY`, y desactiva los DAGs de ejemplo.
- `dockerfiles/airflow/requirements.txt` y `dockerfiles/fastapi/requirements.txt`: scikit-learn,
  xgboost y mlflow con **las mismas versiones** que el entorno local, para que un modelo registrado
  en un lado cargue en el otro.
- `dockerfiles/fastapi/`: la API de `src/burnout/api.py`, con `libgomp1` para XGBoost.
- `dockerfiles/mlflow/Dockerfile`: MLflow 3.18.0, la misma versión que usan los clientes.

> **Reproducibilidad.** XGBoost (`hist`) varía levemente con la cantidad de hilos y el sistema
> operativo, por eso fijamos `XGB_N_JOBS = 4`. La métrica oficial es la del DAG en el contenedor.
