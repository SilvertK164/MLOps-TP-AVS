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
| 6 | CI: validar `docker compose` y construir la imagen de la API | Alexis | ⏳ [#7](https://github.com/SilvertK164/MLOps-TP-AVS/issues/7) | `.github/workflows/ci.yml` |
| 7 | Verificación end-to-end en Docker y capturas | Silvert | ⏳ [#8](https://github.com/SilvertK164/MLOps-TP-AVS/issues/8) | `docs/` |
| 8 | Monitoreo de drift del lote diario en MLflow | Victoria | ✅ [#5](https://github.com/SilvertK164/MLOps-TP-AVS/issues/5) | `src/burnout/monitoring.py`, `batch_predict_burnout` |
| 9 | Reentrenamiento automático cuando hay drift (Asset) | Victoria | ⏳ [#9](https://github.com/SilvertK164/MLOps-TP-AVS/issues/9) | `monitoring.py`, `train_burnout` |
| 10 | API key opcional y métricas de uso (`GET /stats`) | Victoria | ✅ Validado localmente; PR pendiente ([#10](https://github.com/SilvertK164/MLOps-TP-AVS/issues/10)) | `src/burnout/api.py` |

## Verificación

Local (Windows, Python 3.12): `ruff check .`, `ruff format --check src airflow tests` y `pytest` pasan
(champion/challenger con MLflow en SQLite, lotes con S3 falso, API con `TestClient` y Valkey falso).

Para #9, `ruff check .`, `ruff format --check src airflow tests` y `pytest -q` pasan localmente
(48 tests). Queda pendiente validar el disparo del Asset en Docker.

⏳ Pendiente: correr el flujo completo en Docker desde un clon limpio (ítem 7) y anotar acá los
resultados.
