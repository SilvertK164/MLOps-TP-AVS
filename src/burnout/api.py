"""API REST de inferencia en línea (clase 6) con FastAPI.

Sirve el modelo ``burnout_model_prod@champion`` de MLflow:

- ``GET /``: información de la API.
- ``GET /health``: si hay un modelo cargado y qué versión es.
- ``POST /predict``: riesgo de burnout de un estudiante.
- ``POST /predict/batch``: lo mismo para varios estudiantes (hasta 1000).
- ``POST /model/reload``: vuelve a leer el champion de MLflow.
- ``GET /batch/{student_id}``: la predicción que el DAG ``batch_predict_burnout`` ya calculó
  para ese estudiante, leída de Valkey (sin correr el modelo).

Cada pedido de predicción revisa, como mucho una vez cada ``MODEL_REFRESH_SECONDS`` (60 s por
defecto), si el alias ``champion`` cambió de versión. Si cambió, por ejemplo porque
``train_burnout`` promovió un challenger, la API carga el modelo nuevo sin reiniciarse.

En Docker la levanta el servicio ``fastapi`` (``dockerfiles/fastapi/app.py``). En local::

    MLFLOW_TRACKING_URI=http://localhost:5001 uvicorn burnout.api:app --port 8800
"""

import os
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from redis.exceptions import ConnectionError as ValkeyConnectionError
from redis.exceptions import TimeoutError as ValkeyTimeoutError

from burnout import cache
from burnout.config import CHAMPION_ALIAS, LABELS, NOMINAL, ORDINAL, REGISTERED_MODEL
from burnout.data import select_features

# Las categorías válidas salen de config.py, las mismas que valida el ETL.
YearOfStudy = Literal[tuple(ORDINAL["Year_of_Study"])]
PromptSkill = Literal[tuple(ORDINAL["Prompt_Engineering_Skill"])]
MajorCategory = Literal[tuple(NOMINAL["Major_Category"])]
PrimaryUseCase = Literal[tuple(NOMINAL["Primary_Use_Case"])]
InstitutionalPolicy = Literal[tuple(NOMINAL["Institutional_Policy"])]

EXAMPLE = {
    "Pre_Semester_GPA": 2.42,
    "Weekly_GenAI_Hours": 23.3,
    "Tool_Diversity": 1,
    "Traditional_Study_Hours": 8.1,
    "Perceived_AI_Dependency": 5,
    "Anxiety_Level_During_Exams": 6,
    "Paid_Subscription": True,
    "Year_of_Study": "Senior",
    "Prompt_Engineering_Skill": "Beginner",
    "Major_Category": "Humanities",
    "Primary_Use_Case": "Copywriting/Drafting",
    "Institutional_Policy": "Allowed_With_Citation",
}


class StudentFeatures(BaseModel):
    """Las 12 features del modelo para un estudiante. Los rangos son los del dominio."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    Pre_Semester_GPA: float = Field(ge=0, le=4, description="Promedio antes del semestre (0 a 4)")
    Weekly_GenAI_Hours: float = Field(ge=0, le=168, description="Horas por semana usando IA generativa")
    Tool_Diversity: int = Field(ge=0, le=20, description="Cantidad de herramientas de IA distintas que usa")
    Traditional_Study_Hours: float = Field(ge=0, le=168, description="Horas por semana de estudio sin IA")
    Perceived_AI_Dependency: int = Field(ge=1, le=10, description="Dependencia percibida de la IA (1 a 10)")
    Anxiety_Level_During_Exams: int = Field(ge=1, le=10, description="Ansiedad en los exámenes (1 a 10)")
    Paid_Subscription: bool = Field(description="Si paga alguna suscripción de IA")
    Year_of_Study: YearOfStudy
    Prompt_Engineering_Skill: PromptSkill
    Major_Category: MajorCategory
    Primary_Use_Case: PrimaryUseCase
    Institutional_Policy: InstitutionalPolicy


class Prediction(BaseModel):
    burnout_risk: Literal[tuple(LABELS)] = Field(description="Clase con mayor probabilidad")
    probabilities: dict[str, float] = Field(description="Probabilidad de cada clase")
    model_version: str = Field(description="Versión de burnout_model_prod que predijo")

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "examples": [
                {
                    "burnout_risk": "High",
                    "probabilities": {"Low": 0.12, "Medium": 0.31, "High": 0.57},
                    "model_version": "3",
                }
            ]
        },
    )


class BatchRequest(BaseModel):
    students: list[StudentFeatures] = Field(min_length=1, max_length=1000)


class BatchPrediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    predictions: list[Prediction]


class BatchLookup(BaseModel):
    """Predicción precalculada por el lote diario para un estudiante."""

    student_id: int
    ds: str = Field(description="Fecha del lote que hizo la predicción (AAAA-MM-DD)")
    burnout_risk: Literal[tuple(LABELS)] = Field(description="Clase con mayor probabilidad")
    probabilities: dict[str, float] = Field(description="Probabilidad de cada clase")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "student_id": 145181,
                    "ds": "2026-12-10",
                    "burnout_risk": "High",
                    "probabilities": {"Low": 0.0169, "Medium": 0.2241, "High": 0.7589},
                }
            ]
        },
    )


class Health(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "sin_modelo"]
    model_name: str
    model_alias: str
    model_version: str | None
    loaded_at: str | None
    error: str | None = None


# --- Carga del modelo --------------------------------------------------------


def champion_version() -> str:
    """Versión a la que apunta hoy el alias ``champion`` en MLflow."""
    import mlflow

    client = mlflow.MlflowClient()
    return str(client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS).version)


def load_version(version: str):
    """Carga una versión concreta de ``burnout_model_prod`` desde MLflow."""
    import mlflow

    return mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL}/{version}")


class ModelService:
    """Mantiene en memoria el champion y lo recarga cuando cambia de versión.

    :param resolve: devuelve la versión actual del champion (por defecto, consulta MLflow).
    :param load: carga el modelo de una versión (por defecto, desde MLflow).
    :param refresh_seconds: cada cuánto, como mucho, se vuelve a consultar el alias.
    """

    def __init__(
        self,
        resolve: Callable[[], str] = champion_version,
        load: Callable[[str], Any] = load_version,
        refresh_seconds: float = 60,
    ):
        self._resolve = resolve
        self._load = load
        self.refresh_seconds = refresh_seconds
        self.model = None
        self.version: str | None = None
        self.loaded_at: str | None = None
        self.error: str | None = None
        self._checked_at = float("-inf")

    def refresh(self, force: bool = False) -> None:
        """Si pasó ``refresh_seconds`` (o ``force``), carga el champion si cambió de versión.

        Si MLflow no responde, se queda con el modelo que ya tenía y guarda el error.
        """
        now = time.monotonic()
        if not force and now - self._checked_at < self.refresh_seconds:
            return
        self._checked_at = now
        try:
            version = self._resolve()
            if version != self.version:
                self.model = self._load(version)
                self.version = version
                self.loaded_at = datetime.now().isoformat(timespec="seconds")
            self.error = None
        except Exception as e:  # MLflow caído o sin champion: la API sigue viva
            self.error = f"{type(e).__name__}: {e}"

    def predict(self, students: list[StudentFeatures]) -> list[Prediction]:
        if self.model is None:
            raise RuntimeError("No hay modelo cargado")
        X = select_features(pd.DataFrame([s.model_dump() for s in students]))
        proba = self.model.predict_proba(X)
        return [
            Prediction(
                burnout_risk=LABELS[int(row.argmax())],
                probabilities={label: round(float(p), 4) for label, p in zip(LABELS, row, strict=True)},
                model_version=self.version,
            )
            for row in proba
        ]


# --- Aplicación --------------------------------------------------------------


def create_app(service: ModelService | None = None, cache_client=None) -> FastAPI:
    """Arma la aplicación.

    :param service: el modelo a servir. Los tests pasan un ``ModelService`` con un modelo falso.
    :param cache_client: cliente de Valkey con las predicciones del lote. Por defecto
        ``cache.get_client()``; los tests pasan uno falso.
    """
    service = service or ModelService(refresh_seconds=float(os.getenv("MODEL_REFRESH_SECONDS", "60")))
    # No se conecta acá: redis abre la conexión en el primer pedido, así la API arranca aunque
    # Valkey esté caído.
    cache_client = cache_client or cache.get_client()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        service.refresh(force=True)  # si falla, la API arranca igual y /health lo informa
        yield

    app = FastAPI(
        title="API de riesgo de burnout",
        description=(
            "Predice el riesgo de burnout (Low / Medium / High) de un estudiante a partir de cómo "
            "usa la IA generativa. Sirve el modelo `burnout_model_prod@champion` de MLflow. "
            "TP de Operaciones de Aprendizaje Automático I (CEIA, FIUBA), grupo AVS."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.service = service

    def _predict(students: list[StudentFeatures]) -> list[Prediction]:
        service.refresh()
        if service.model is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                f"Todavía no hay un modelo champion para servir ({service.error})",
            )
        return service.predict(students)

    @app.get("/", summary="Información de la API")
    def root() -> dict:
        return {
            "name": app.title,
            "version": app.version,
            "model": f"{REGISTERED_MODEL}@{CHAMPION_ALIAS}",
            "docs": "/docs",
        }

    @app.get("/health", response_model=Health, summary="Estado del modelo cargado")
    def health() -> Health:
        return Health(
            status="ok" if service.model is not None else "sin_modelo",
            model_name=REGISTERED_MODEL,
            model_alias=CHAMPION_ALIAS,
            model_version=service.version,
            loaded_at=service.loaded_at,
            error=service.error,
        )

    @app.post("/predict", response_model=Prediction, summary="Riesgo de burnout de un estudiante")
    def predict(student: StudentFeatures) -> Prediction:
        return _predict([student])[0]

    @app.post("/predict/batch", response_model=BatchPrediction, summary="Riesgo de varios estudiantes")
    def predict_batch(request: BatchRequest) -> BatchPrediction:
        return BatchPrediction(predictions=_predict(request.students))

    @app.post("/model/reload", response_model=Health, summary="Volver a leer el champion de MLflow")
    def reload() -> Health:
        service.refresh(force=True)
        return health()

    @app.get(
        "/batch/{student_id}",
        response_model=BatchLookup,
        summary="Predicción del lote diario para un estudiante",
        responses={
            404: {"description": "El estudiante no está en los lotes de los últimos días"},
            503: {"description": "Valkey no responde"},
        },
    )
    def batch_prediction(student_id: int) -> BatchLookup:
        try:
            pred = cache.get_prediction(cache_client, student_id)
        except (ValkeyConnectionError, ValkeyTimeoutError) as e:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, f"No se pudo consultar Valkey ({type(e).__name__})"
            ) from e
        if pred is None:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND, f"No hay una predicción del lote para el estudiante {student_id}"
            )
        return BatchLookup(student_id=student_id, **pred)

    return app


app = create_app()
