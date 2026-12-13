# Entrega final

**Autores:** Victoria Villalba Tevez, Silvert Kevin Quispe Pacompia y Hernando Alexis González.

Nivel: **en contenedores**. Los cambios desde la primera entrega están en el [CHANGELOG](../CHANGELOG.md).

## Devolución de la primera entrega y qué hicimos

| Observación | Qué hicimos |
|---|---|
| Cada entrenamiento movía el alias `champion` sin compararlo con el vigente | Champion/challenger en el DAG, la notebook y la CLI: se promueve solo si mejora el F1 macro sobre el mismo test |
| `batch_predict_burnout` predecía todos los días el mismo `input.csv` | Lote diario particionado por fecha. El origen es `batch/incoming/AAAA-MM-DD.csv`, con simulación si no llega |
| La búsqueda de hiperparámetros vive solo en la notebook | Lo documentamos en el README, en el `doc_md` del DAG y en el log de `train_burnout` |
| Sobraba espacio a métricas y reproducibilidad, faltaba el diagrama | README más corto, con diagrama de arquitectura |
| `clases/` y `docs/guia_materia.md` no son parte del TP | Los sacamos del repo |
| Faltaba un CHANGELOG | [CHANGELOG.md](../CHANGELOG.md) |
| Participación despareja y commits muy grandes | Una rama y un PR por funcionalidad, con commits chicos. Cada integrante tiene a cargo una pieza de código (ver abajo) |

## Checklist

| # | Ítem | Responsable | Estado | Dónde |
|---|---|---|---|---|
| 1 | Champion/challenger | Silvert | ✅ [#1](https://github.com/SilvertK164/MLOps-TP-AVS/pull/1) | `src/burnout/train.py`, `train_burnout`, notebook |
| 2 | API REST con FastAPI y sus tests | Silvert | ✅ [#3](https://github.com/SilvertK164/MLOps-TP-AVS/pull/3) | `src/burnout/api.py`, `tests/test_api.py` |
| 3 | Lote diario por fecha | Silvert | ✅ [#2](https://github.com/SilvertK164/MLOps-TP-AVS/pull/2) | `src/burnout/batch.py`, `batch_predict_burnout` |
| 4 | README, diagrama, CHANGELOG, limpieza del repo | Silvert | ✅ [#4](https://github.com/SilvertK164/MLOps-TP-AVS/pull/4) | `README.md`, `CHANGELOG.md` |
| 5 | Predicciones del lote en Valkey y `GET /batch/{student_id}` | Alexis | ✅ [#11](https://github.com/SilvertK164/MLOps-TP-AVS/pull/11) | `src/burnout/cache.py`, `batch_predict_burnout`, `api.py` |
| 6 | CI: validar `docker compose`, construir las imágenes y cargar los DAGs en Airflow 3.0.2 | Silvert | ✅ [#15](https://github.com/SilvertK164/MLOps-TP-AVS/pull/15) | `.github/workflows/ci.yml` |
| 7 | Verificación end-to-end en Docker y capturas | Silvert | ✅ [#16](https://github.com/SilvertK164/MLOps-TP-AVS/pull/16) | `docs/` |
| 8 | Monitoreo de drift del lote diario en MLflow | Victoria | ✅ [#12](https://github.com/SilvertK164/MLOps-TP-AVS/pull/12) | `src/burnout/monitoring.py`, `batch_predict_burnout` |
| 9 | Reentrenamiento automático cuando hay drift (Asset) | Victoria | ✅ [#13](https://github.com/SilvertK164/MLOps-TP-AVS/pull/13) | `monitoring.py`, `train_burnout` |
| 10 | API key opcional y métricas de uso (`GET /stats`) | Victoria | ✅ [#14](https://github.com/SilvertK164/MLOps-TP-AVS/pull/14) | `src/burnout/api.py` |

## Verificación

**Tests y CI.** `ruff check .`, `ruff format --check src airflow tests` y `pytest` (67 tests) pasan
en Windows y en GitHub Actions. Lo que cubren: champion/challenger con MLflow en SQLite, lotes con un
S3 falso, drift, Valkey falso y API con `TestClient`. La CI además construye las imágenes y carga los
tres DAGs en Airflow 3.0.2.

### Qué verificamos en Docker

Windows 11, Docker Desktop 4.102 (motor 29.10.1, Compose 5.8.1). Desde volúmenes vacíos
(`docker compose --profile all down -v` y `up -d --build`):

| Paso | Resultado |
|---|---|
| Levantar el stack | 12 servicios: 10 *healthy* y los 2 de inicialización terminados bien. Los 3 DAGs cargan sin errores de importación |
| `etl_burnout` → `train_burnout` (Asset) | El entrenamiento arranca solo. Sin champion previo, *"challenger v1 (F1 0.5401) pasa a champion"* |
| `train_burnout` otra vez | *"challenger v2 (F1 0.5401) no supera al champion v1 (F1 0.5401): el champion no cambia"*. v2 queda sin alias y con `decision = rejected` |
| Notebook de Optuna contra el compose (antes del reinicio desde cero) | 40 runs anidados, mejor F1 macro en CV 0,5382 (`trial_36`). Su modelo (v4, F1 0,5362) compite y no reemplaza al champion. El duelo corre en el contenedor |
| `batch_predict_burnout` (13/12, lote simulado) | `batch/2026-12-13/` y `batch/latest/` en MinIO, 500 claves en Valkey (base 1), run `batch_2026-12-13` en *Burnout Monitoring* con `drift=false` (PSI máx. 0,028). `alert_drift` queda salteada |
| Lote con drift (12/12, desde `batch/incoming/`) | `Weekly_GenAI_Hours` +15 h: PSI 6,81, `drift=true`. `alert_drift` publica el Asset y **`train_burnout` arranca solo**. Con los hiperparámetros de Optuna, el challenger (F1 0,5380) no supera al champion |
| API | `/health` informa el champion. `/predict` responde *High* (73 %), un 422 con una categoría inválida, `/predict/batch`, `/batch/{id}` desde Valkey (404 si no está). Con `API_KEY`: 403 sin key o con key errónea, 200 con la correcta. `/stats` y una línea de log por predicción en `docker logs fastapi` |

### Lo que encontramos al verificar en Docker

| Problema | Arreglo |
|---|---|
| Airflow 3.0.2 rechaza guardar en XCom un diccionario con `None`: el primer `train_burnout` fallaba después de promover, y el reintento no encontraba el challenger | `champion_vs_challenger` devuelve el resumen como texto. Desde cero, el primer champion se promueve en el primer intento |
| XGBoost guarda en el modelo el estado de su generador aleatorio con el formato de la librería de C++ del sistema. Un modelo entrenado en Linux no carga en Windows (*input stream corrupted*), aunque el archivo es idéntico | La notebook, en modo Docker, hace el duelo dentro del contenedor (`python -m burnout.train --promote-only`) y prueba el champion a través de la API. Producción (Airflow y API) es todo Linux |
| `/health` decía `sin_modelo` si la API arrancó antes del primer entrenamiento, hasta que alguien pedía una predicción | `/health` refresca el champion igual que `/predict` |

### Capturas

![Airflow: 6 corridas sin fallas y los dos eventos de Asset que dispararon train_burnout (ETL y drift)](img/airflow_home.png)
![Airflow: los tres DAGs](img/airflow_dags.png)
![MLflow: v1 es champion (decision = promoted); v2 y v3 no lo superaron (decision = rejected)](img/mlflow_modelo.png)
![MLflow: PSI de Weekly_GenAI_Hours, 6,81 en el lote con drift (12/12) contra 0,03 en el normal (13/12)](img/mlflow_monitoreo.png)
![MinIO: lotes por fecha, el origen incoming/ y la copia latest/](img/minio_batch.png)
![API: documentación en /docs](img/api_docs.png)
