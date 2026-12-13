# Changelog

Cambios del TP desde la primera entrega. El formato sigue [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/).

## [Sin publicar]: entrega final

### Agregado

- **Champion/challenger.** Cada entrenamiento se registra como `challenger` y pasa a `champion` solo
  si mejora el F1 macro del champion vigente, medido sobre el mismo test. Lo usan el DAG
  `train_burnout`, la notebook de Optuna y `python -m burnout.train`
  (`burnout.train.promote_if_better`).
- **API REST con FastAPI** (`src/burnout/api.py`): `POST /predict`, `POST /predict/batch`, `GET /health`
  y `POST /model/reload`. Valida rangos y categorías con pydantic y recarga el champion cuando cambia.
- **API key y métricas de uso.** `API_KEY` habilita autenticación opcional; `GET /stats` devuelve
  contadores de uso y latencia promedio.
- **Lote diario por fecha.** `batch_predict_burnout` predice `batch/incoming/AAAA-MM-DD.csv` del
  sistema de origen o, si no existe, un lote simulado con semilla por fecha. Guarda todo en
  `batch/AAAA-MM-DD/` y una copia en `batch/latest/`.
- **Predicciones del lote en Valkey** (`src/burnout/cache.py`). `batch_predict_burnout` tiene una
  tarea más (`cache_predictions`) que guarda la predicción de cada estudiante en Valkey (base 1,
  vence a los 7 días). La API la devuelve en `GET /batch/{student_id}`: 404 si no está y 503 si
  Valkey no responde.
- **Monitoreo de drift.** `batch_predict_burnout` calcula el PSI de cada feature contra `X_train`
  y registra las métricas y proporciones de clases predichas en el experimento MLflow
  `Burnout Monitoring`.
- **Reentrenamiento por drift.** Guarda el reporte diario en MinIO y publica un Asset que dispara
  `train_burnout` cuando alguna feature supera PSI 0,25.
- **CI con Docker.** Un job nuevo valida el compose, construye las imágenes de la API y de Airflow
  y carga los tres DAGs en Airflow 3.0.2.
- Diagrama de arquitectura en el README.
- Tests: champion/challenger con MLflow en SQLite, lote diario con S3 falso, API con `TestClient` y
  predicciones del lote con un Valkey falso en memoria.

### Cambiado

- `log_and_register` ya no mueve el alias `champion`: registra con alias `challenger`.
- `train_burnout` tiene una tarea más (`champion_vs_challenger`) y avisa en el log si usa los
  hiperparámetros de AMq1 porque nunca se corrió la búsqueda de Optuna.
- El contenedor `fastapi` sirve la API del paquete con las mismas versiones de librerías que Airflow.
- README más corto: menos espacio a métricas y a la reproducibilidad de XGBoost, más al flujo.

### Quitado

- `clases/` y `docs/guia_materia.md`: eran material de estudio del equipo, no parte del TP.

### Corregido

- El primer `train_burnout` (sin champion previo) fallaba al guardar el resultado en XCom: Airflow
  3.0.2 rechaza diccionarios con `None`. Ahora devuelve el resumen como texto.
- La notebook no podía cargar en Windows un champion entrenado en Linux (estado del generador
  aleatorio de XGBoost). En modo Docker, el duelo lo hace el contenedor (`--promote-only`).
- `/health` refresca el champion igual que `/predict`.
- `batch_predict_burnout` reutilizaba `batch/input.csv` y predecía todos los días el mismo lote.
- Ningún entrenamiento (DAG o notebook) reemplaza al champion sin compararlo.

## [0.1.0]: primera entrega (clase 5)

ETL, búsqueda de hiperparámetros en MLflow, entrenamiento encadenado por *Assets*, predicción por
lotes, CI y ambiente productivo en Docker. Ver [docs/entrega_1.md](docs/entrega_1.md).
