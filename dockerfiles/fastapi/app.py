"""API de predicción de reingreso hospitalario temprano en pacientes diabéticos.

Sirve el modelo registrado en MLflow como `reingreso_diabetes_rf_prod` con el alias
`champion`. El contrato de entrada y salida está en docs/contrato_api.md.

- La entrada se valida con Pydantic: las categorías permitidas y los rangos de las
  numéricas salen del data.json que deja el DAG etl_diabetes en MinIO, así que si
  cambian los datos cambia la validación sin tocar este archivo.
- El umbral de decisión se lee de la etiqueta `umbral` de la versión cargada.
- Si MLflow no responde, la API sigue arriba y /predict devuelve 503 con el motivo.
  Cada minuto vuelve a consultar el alias, así toma un champion nuevo sin reiniciar.
- /predict pide una llave en el encabezado X-API-Key, la que define API_KEY en el .env.
  GET / queda abierto para el chequeo de salud del contenedor.
"""

import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Literal

# Sin reintentos largos: si MLflow no responde, la API tiene que avisarlo enseguida
# y no quedarse esperando minutos. Se define antes de importar mlflow.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

import boto3  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import Depends, FastAPI, HTTPException, Security  # noqa: E402
from fastapi.security import APIKeyHeader  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field, create_model  # noqa: E402

from readmission import config  # noqa: E402
from readmission.preprocess import columnas_entrada  # noqa: E402

log = logging.getLogger("uvicorn.error")

NOMBRE_MODELO = os.getenv("MODEL_NAME", "reingreso_diabetes_rf_prod")
ALIAS = os.getenv("MODEL_ALIAS", "champion")
DATA_INFO_PATH = os.getenv("DATA_INFO_PATH", "s3://data/data_info/data.json")
SEGUNDOS_ENTRE_CONTROLES = 60

FEAT = config.cargar("features")
# Orden de columnas que espera el modelo: las 18 variables y patient_nbr al final.
COLUMNAS_MODELO = columnas_entrada(FEAT)
ID_GRUPO = FEAT["id_grupo"]
VARIABLES = [c for c in COLUMNAS_MODELO if c != ID_GRUPO]

DESCRIPCIONES = {
    "time_in_hospital": "Días de internación",
    "num_lab_procedures": "Cantidad de análisis de laboratorio",
    "num_medications": "Cantidad de medicamentos distintos",
    "number_diagnoses": "Cantidad de diagnósticos cargados",
    "age": "Rango de edad",
    "patient_nbr_ordinal": "Encuentros previos del paciente",
    "number_emergency_disc": "Consultas de emergencia en el año previo",
    "number_inpatient_disc": "Internaciones en el año previo",
    "A1Cresult": "Resultado de HbA1c",
    "familia_insulina": "Cambio en la dosis de insulina",
    "familia_biguanidas": "Cambio en la dosis de biguanidas (metformina)",
    "diag_1": "Grupo del diagnóstico principal",
    "diag_2": "Grupo del diagnóstico secundario",
    "diag_3": "Grupo del diagnóstico adicional",
    "medical_specialty": "Especialidad del médico que admite",
    "payer_code": "Cobertura",
    "discharge_disposition_id": "Destino al alta",
    "admission_source_id": "Origen de la admisión",
}

EJEMPLO = {
    "time_in_hospital": 4,
    "num_lab_procedures": 44,
    "num_medications": 16,
    "number_diagnoses": 9,
    "age": "[70-80)",
    "patient_nbr_ordinal": "1",
    "number_emergency_disc": "0",
    "number_inpatient_disc": "1",
    "A1Cresult": "No medido",
    "familia_insulina": "Steady",
    "familia_biguanidas": "No",
    "diag_1": "Circulatorio",
    "diag_2": "Diabetes",
    "diag_3": "Circulatorio",
    "medical_specialty": "InternalMedicine",
    "payer_code": "MC",
    "discharge_disposition_id": "Discharged to home",
    "admission_source_id": "Emergency Room",
}


def leer_data_info(ruta: str) -> dict | None:
    """Lee de MinIO el data.json con las categorías y los rangos vistos en train.

    Args:
        ruta: dirección `s3://bucket/clave` del data.json.

    Returns:
        El contenido del data.json, o None si no se pudo leer.
    """
    try:
        bucket, clave = ruta.removeprefix("s3://").split("/", 1)
        objeto = boto3.client("s3").get_object(Bucket=bucket, Key=clave)
        return json.loads(objeto["Body"].read())
    except Exception as error:  # MinIO caído o ETL sin correr: se valida con lo de features.yaml
        log.warning("No se pudo leer %s (%s). Se valida con configs/features.yaml.", ruta, error)
        return None


def categorias_de_respaldo(variable: str) -> list | None:
    """Categorías fijas de configs/features.yaml, para cuando no hay data.json.

    Args:
        variable: nombre de la variable.

    Returns:
        La lista de categorías, o None si la variable no tiene una lista fija.
    """
    if variable in FEAT["ordinales"]:
        return list(FEAT["ordinales"][variable])
    if variable in FEAT["one_hot"]["niveles"]:
        return list(FEAT["one_hot"]["niveles"][variable])
    return None


def armar_esquema_paciente(info: dict | None) -> type[BaseModel]:
    """Arma el modelo Pydantic de la entrada con las categorías y los rangos del data.json.

    Args:
        info: contenido del data.json, o None para usar solo configs/features.yaml.

    Returns:
        Clase Pydantic con las 18 variables. Rechaza campos de más.
    """
    info = info or {}
    campos = {}
    for variable in VARIABLES:
        descripcion = DESCRIPCIONES.get(variable, variable)
        if variable in FEAT["numericas"]:
            rango = info.get("rangos", {}).get(variable, {})
            campos[variable] = (int, Field(description=descripcion, ge=rango.get("min", 0),
                                           le=rango.get("max")))
            continue
        categorias = info.get("categorias", {}).get(variable) or categorias_de_respaldo(variable)
        tipo = Literal[tuple(categorias)] if categorias else str
        campos[variable] = (tipo, Field(description=descripcion))

    class Base(BaseModel):
        model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EJEMPLO]})

    return create_model("Paciente", __base__=Base, **campos)


Paciente = armar_esquema_paciente(leer_data_info(DATA_INFO_PATH))


class Prediccion(BaseModel):
    """Respuesta de POST /predict."""

    probabilidad: float = Field(ge=0, le=1, description="Probabilidad de reingreso dentro de los 30 días")
    clase: Literal[0, 1] = Field(description="1 si la probabilidad es mayor o igual que el umbral")
    umbral: float = Field(ge=0, le=1, description="Umbral de decisión de la versión cargada")
    version_modelo: str = Field(description="Nombre y versión del modelo que respondió")


class EstadoServicio(BaseModel):
    """Respuesta de GET /."""

    servicio: str
    modelo_cargado: bool
    version_modelo: str | None
    umbral: float | None


class Champion:
    """Modelo cargado en memoria, con su versión y su umbral."""

    modelo = None
    version: str | None = None
    umbral: float | None = None
    error: str | None = None
    ultimo_control = float("-inf")

    @property
    def nombre_version(self) -> str | None:
        return f"{NOMBRE_MODELO} v{self.version}" if self.version else None


champion = Champion()


def actualizar_champion() -> None:
    """Consulta en MLflow qué versión tiene el alias y la carga si cambió.

    Si MLflow no responde, conserva el modelo que ya estaba cargado y guarda el
    motivo en `champion.error`. Consulta como máximo una vez por minuto.
    """
    ahora = time.monotonic()
    if champion.modelo is not None and ahora - champion.ultimo_control < SEGUNDOS_ENTRE_CONTROLES:
        return
    champion.ultimo_control = ahora
    try:
        version = MlflowClient().get_model_version_by_alias(NOMBRE_MODELO, ALIAS)
        if champion.modelo is not None and version.version == champion.version:
            return
        if "umbral" not in version.tags:
            raise RuntimeError(f"la versión {version.version} no tiene la etiqueta 'umbral'")
        modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE_MODELO}/{version.version}")
        champion.modelo = modelo
        champion.version = version.version
        champion.umbral = float(version.tags["umbral"])
        champion.error = None
        log.info("Modelo cargado: %s, umbral %.4f", champion.nombre_version, champion.umbral)
    except Exception as error:
        champion.error = str(error)
        log.warning("No se pudo cargar %s@%s desde MLflow: %s", NOMBRE_MODELO, ALIAS, error)


ENCABEZADO_LLAVE = APIKeyHeader(name="X-API-Key", auto_error=False,
                                description="Llave de acceso a /predict, definida en API_KEY del .env")


def verificar_llave(llave: str | None = Security(ENCABEZADO_LLAVE)) -> None:
    """Rechaza el pedido si la llave del encabezado X-API-Key no coincide con API_KEY.

    La llave se lee en cada pedido para que los tests puedan cambiarla. Sin API_KEY
    definida no se pide llave: sirve para correr la API fuera de Docker, porque el
    compose exige que esté en el .env.

    Raises:
        HTTPException: 401 si falta la llave o no es válida.
    """
    esperada = os.getenv("API_KEY", "")
    if not esperada:
        return
    # compare_digest tarda lo mismo acierte o no, así no se puede adivinar la llave por el tiempo.
    # Se compara en bytes: con texto, una llave con caracteres no ASCII (ñ, tildes) daría error 500.
    if llave is None or not secrets.compare_digest(llave.encode(), esperada.encode()):
        raise HTTPException(status_code=401, headers={"WWW-Authenticate": "API-Key"}, detail=(
            "Falta la llave de acceso o no es válida. Mandala en el encabezado X-API-Key."))


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Intenta cargar el modelo al arrancar. Si falla, la API arranca igual."""
    if not os.getenv("API_KEY"):
        log.warning("API_KEY no está definida: /predict no pide llave.")
    actualizar_champion()
    yield


app = FastAPI(
    title="Reingreso hospitalario temprano",
    description="Predice si un paciente diabético vuelve a internarse dentro de los 30 días del alta.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_model=EstadoServicio)
def estado() -> EstadoServicio:
    """Estado del servicio y versión del modelo cargado."""
    actualizar_champion()
    return EstadoServicio(
        servicio="Predicción de reingreso hospitalario temprano",
        modelo_cargado=champion.modelo is not None,
        version_modelo=champion.nombre_version,
        umbral=round(champion.umbral, 4) if champion.umbral is not None else None,
    )


@app.post("/predict", response_model=Prediccion, dependencies=[Depends(verificar_llave)],
          responses={401: {"description": "Falta la llave de acceso o no es válida"},
                     503: {"description": "No hay un modelo disponible en MLflow"}})
def predecir(paciente: Paciente) -> Prediccion:
    """Predice el reingreso temprano de un paciente.

    `patient_nbr` no se pide: el modelo lo usa solo para agrupar durante el
    entrenamiento, y al predecir se completa con 0 sin cambiar el resultado.
    """
    actualizar_champion()
    if champion.modelo is None:
        raise HTTPException(status_code=503, detail=(
            f"No hay un modelo disponible: no se pudo cargar {NOMBRE_MODELO}@{ALIAS} desde MLflow. "
            f"Revisá que MLflow esté levantado y que exista un modelo con ese alias. "
            f"Detalle: {champion.error}"))

    fila = paciente.model_dump()
    fila[ID_GRUPO] = 0
    datos = pd.DataFrame([fila])[COLUMNAS_MODELO]
    probabilidad = float(champion.modelo.predict_proba(datos)[0, 1])
    return Prediccion(
        probabilidad=round(probabilidad, 4),
        clase=int(probabilidad >= champion.umbral),
        # La etiqueta guarda el decimal tal cual (0.13999999999999999): se compara con el
        # valor exacto y se informa redondeado.
        umbral=round(champion.umbral, 4),
        version_modelo=champion.nombre_version,
    )
