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
| Métrica | F1 macro en test: **0,538** en el contenedor de Airflow (AMq1 informó 0,5405, IC 95 % de 0,531 a 0,550) |

## Flujo

1. **ETL** (`etl_burnout`, manual). Sube el CSV a MinIO, valida el esquema y deja el split 80/20 en
   `s3://data/burnout/final/`. Al terminar publica el *Asset* `s3://data/burnout/final`.
2. **Búsqueda de hiperparámetros** (notebook, manual). `notebooks/experimento_mlflow_optuna.ipynb`
   corre 40 pruebas de Optuna y las registra en MLflow como runs anidados. **No la hace ningún DAG**:
   hay que correrla a mano cuando se quiera buscar de nuevo. Si nunca se corrió, el entrenamiento usa
   los hiperparámetros que encontramos en AMq1.
3. **Reentrenamiento champion/challenger** (`train_burnout`, lo dispara el Asset de datos o el Asset
   de drift). Entrena con los mejores hiperparámetros de MLflow y registra la nueva versión como
   `challenger`. Después evalúa
   champion y challenger sobre el mismo test y mueve el alias `champion` **solo si el challenger
   tiene mejor F1 macro**. La notebook usa la misma regla. Si el drift supera PSI 0,25, el lote
   publica un Asset que inicia el DAG. El entrenamiento sigue usando el split ya existente en
   `final/`, no el lote sin etiquetas; en un sistema real se incorporarían datos nuevos ya etiquetados.
4. **Predicción por lotes diaria** (`batch_predict_burnout`, `@daily`). El sistema de origen deja los
   estudiantes del día en `s3://data/burnout/batch/incoming/AAAA-MM-DD.csv`. Si no hay archivo para
   esa fecha, el DAG simula el lote con una muestra del dataset y una semilla que depende de la fecha.
   Las predicciones quedan en `batch/AAAA-MM-DD/predictions.csv` y una copia en `batch/latest/`.
   Además se copian a Valkey (una clave por estudiante, vencen a los 7 días) para que la API las
   devuelva en `GET /batch/{student_id}` sin correr el modelo.
   Después, `monitor` compara las 12 features del lote con `X_train` y registra el resultado en MLflow.
5. **Inferencia en línea** (FastAPI). `POST /predict` valida las 12 features y responde con la clase
   y las probabilidades del champion. Si `train_burnout` promueve un modelo nuevo, la API lo carga
   sola en menos de un minuto, sin reiniciarse.

## Monitoreo

Después de cada predicción por lotes, `batch_predict_burnout` calcula el Population Stability Index
(PSI) de cada feature comparando el lote del día con `X_train`, la muestra usada para entrenar.
Para las variables numéricas usa 10 tramos definidos por cuantiles de `X_train`; las categorías y
la variable booleana se comparan por proporción de cada valor.

| PSI | Interpretación |
|---|---|
| `< 0,1` | Distribución estable |
| `0,1` a `0,25` | Cambio moderado |
| `> 0,25` | Drift |

El resultado queda en el experimento **Burnout Monitoring** de MLflow, con un run llamado
`batch_AAAA-MM-DD`, las métricas `psi_<feature>`, `psi_max`, `share_low`, `share_medium`,
`share_high` y el tag `drift=true/false`. También se guarda en
`s3://data/burnout/monitoring/AAAA-MM-DD.json`. Si alguna feature supera 0,25, el DAG publica un
Asset que dispara `train_burnout`; si no, Airflow omite la tarea que publica ese Asset.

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
│   ├── api.py               #   API REST con FastAPI
│   └── storage.py           #   lectura y escritura en MinIO/S3 con boto3
├── airflow/
│   ├── dags/                # etl_burnout, train_burnout, batch_predict_burnout
│   └── secrets/             # variables y conexiones de Airflow
├── notebooks/
│   └── experimento_mlflow_optuna.ipynb   # búsqueda de hiperparámetros registrada en MLflow
├── tests/                   # pytest: datos, ETL, modelo, lotes, champion/challenger y API
├── .github/workflows/       # CI: linter, formato y tests en cada push y pull request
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

La API key es opcional: deja `API_KEY=` vacío en `.env` para mantener la API abierta. Si configuras
una clave, agrega `-H "X-API-Key: <tu-api-key>"` al `curl`. Protege `POST /predict`,
`POST /predict/batch` y `POST /model/reload`; `/`, `/health`, `/stats` y `/docs` quedan abiertos.

| Endpoint | Qué hace |
|---|---|
| `GET /health` | Si hay un modelo cargado y qué versión es |
| `GET /stats` | Pedidos totales, predicciones por clase, errores 422 y latencia promedio en ms |
| `POST /predict` | Riesgo de un estudiante. Responde 422 si falta una feature, sobra un campo, una categoría no existe o un valor está fuera de rango |
| `POST /predict/batch` | Lo mismo para hasta 1000 estudiantes |
| `POST /model/reload` | Vuelve a leer el champion de MLflow sin esperar el minuto |
| `GET /batch/{student_id}` | Predicción que ya calculó el lote diario, leída de Valkey. 404 si el estudiante no está en los lotes de los últimos 7 días, 503 si Valkey no responde |

Después de que corrió `batch_predict_burnout`, con un `Student_ID` del lote del día:

```bash
curl http://localhost:8800/batch/127150
# {"student_id": 127150, "ds": "2026-12-10", "burnout_risk": "Low",
#  "probabilities": {"Low": 0.6618, "Medium": 0.3014, "High": 0.0368}}
```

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

En cada push y pull request, GitHub Actions corre `ruff check`, `ruff format --check` y `pytest`
([.github/workflows/ci.yml](.github/workflows/ci.yml)).

Sin Docker, el notebook de Optuna usa un MLflow local con SQLite
(`mlflow ui --backend-store-uri sqlite:///notebooks/_salidas/mlflow.db --port 5001`).

### Diferencias con el repositorio base de la cátedra

Partimos de [amq2-service-ml](https://github.com/facundolucianna/amq2-service-ml) (licencia Apache 2.0,
copia en [LICENSE.amq2-service-ml](LICENSE.amq2-service-ml)). Lo que cambiamos:

- `docker-compose.yaml`: monta `src/` y `data/` en Airflow y `src/` en FastAPI, define `PYTHONPATH` y
  `MLFLOW_TRACKING_URI` y desactiva los DAGs de ejemplo.
- `dockerfiles/airflow/requirements.txt` y `dockerfiles/fastapi/requirements.txt`: scikit-learn,
  xgboost y mlflow con **las mismas versiones** que el entorno local, para que un modelo registrado
  en un lado cargue en el otro.
- `dockerfiles/fastapi/`: la API de `src/burnout/api.py`, con `libgomp1` para XGBoost.
- `dockerfiles/mlflow/Dockerfile`: MLflow 3.18.0, la misma versión que usan los clientes.

> **Nota sobre reproducibilidad.** XGBoost (`hist`) da resultados levemente distintos según la
> cantidad de hilos y el sistema operativo, por eso fijamos `XGB_N_JOBS = 4` en `config.py`. Entre
> Windows y Linux queda una diferencia de hasta 0,002 en F1, muy por debajo del IC 95 %. La métrica
> oficial es la que registra el DAG en el contenedor.
