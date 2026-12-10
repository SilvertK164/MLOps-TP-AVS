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
| 1 | Champion/challenger | Silvert | ✅ PR | `src/burnout/train.py`, `train_burnout`, notebook |
| 2 | API REST con FastAPI y sus tests | Silvert | ✅ PR | `src/burnout/api.py`, `tests/test_api.py` |
| 3 | Lote diario por fecha | Silvert | ✅ PR | `src/burnout/batch.py`, `batch_predict_burnout` |
| 4 | README, diagrama, CHANGELOG, limpieza del repo | Silvert | ✅ PR | `README.md`, `CHANGELOG.md` |
| 5 | Predicciones del lote en Valkey y `GET /batch/{student_id}` | Alexis | ⏳ | issue |
| 6 | CI: validar `docker compose` y construir la imagen de la API | Alexis | ⏳ | issue |
| 7 | Verificación end-to-end en Docker y capturas | Alexis | ⏳ | issue |
| 8 | Monitoreo de drift del lote diario en MLflow | Victoria | ⏳ | issue |

## Verificación

Local (Windows, Python 3.12): `ruff check .`, `ruff format --check src airflow tests` y `pytest` pasan
(champion/challenger con MLflow en SQLite, lotes con S3 falso y API con `TestClient`).

⏳ Pendiente: correr el flujo completo en Docker desde un clon limpio (ítem 7) y anotar acá los
resultados.
