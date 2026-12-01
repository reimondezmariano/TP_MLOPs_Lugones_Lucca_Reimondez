"""Tests de la API de predicción (dockerfiles/fastapi/app.py).

Usan un modelo falso en lugar del champion de MLflow, así que no necesitan Docker,
MinIO ni MLflow. Sin data.json, la API valida con las categorías fijas de
configs/features.yaml. Desde la raíz del repo:

    pip install -r requirements-tests.txt
    python -m pytest tests/test_api.py -v
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]

# MLflow en un puerto cerrado: falla enseguida, sin esperar a la red.
MLFLOW_CAIDO = "http://127.0.0.1:1"

# Al importarse, la API lee el data.json de MinIO. Se apunta a un puerto cerrado para que
# valide con configs/features.yaml, y después se devuelven las variables como estaban,
# así no afectan a otras pruebas ni dependen de lo que haya exportado quien las corre.
_ENTORNO_DE_PRUEBA = {
    "DATA_INFO_PATH": "s3://data/data_info/data.json",
    "AWS_ENDPOINT_URL_S3": "http://127.0.0.1:1",
    "AWS_ACCESS_KEY_ID": "test",
    "AWS_SECRET_ACCESS_KEY": "test",
}
_ENTORNO_ANTERIOR = {clave: os.environ.get(clave) for clave in _ENTORNO_DE_PRUEBA}
os.environ.update(_ENTORNO_DE_PRUEBA)

sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "dockerfiles" / "fastapi"))

from fastapi.testclient import TestClient  # noqa: E402

import app as api  # noqa: E402

# Solo se devuelven las variables de arriba: las que fija la API al importarse (sin
# reintentos largos contra MLflow) tienen que quedar.
for clave, valor in _ENTORNO_ANTERIOR.items():
    if valor is None:
        os.environ.pop(clave, None)
    else:
        os.environ[clave] = valor


class ModeloFalso:
    """Devuelve siempre la misma probabilidad y guarda lo último que recibió."""

    def __init__(self, probabilidad: float):
        self.probabilidad = probabilidad
        self.recibido = None

    def predict_proba(self, datos):
        self.recibido = datos
        return np.array([[1 - self.probabilidad, self.probabilidad]])


def cargar_champion_falso(probabilidad: float = 0.2, umbral: float = 0.13999999999999999) -> ModeloFalso:
    """Deja cargado un modelo falso, con el umbral tal como lo guarda la etiqueta de MLflow."""
    modelo = ModeloFalso(probabilidad)
    api.champion.modelo = modelo
    api.champion.version = "3"
    api.champion.umbral = umbral
    api.champion.error = None
    return modelo


@pytest.fixture(autouse=True)
def sin_llave(monkeypatch):
    """Sin API_KEY, la API no pide llave: así los tests no dependen de lo exportado en la terminal.

    Los tests de la llave están en test_api_llave.py.
    """
    monkeypatch.delenv("API_KEY", raising=False)


@pytest.fixture
def cliente(monkeypatch):
    """Cliente con un champion falso cargado y sin consultas a MLflow."""
    monkeypatch.setattr(api, "actualizar_champion", lambda: None)
    cargar_champion_falso()
    with TestClient(api.app) as c:
        yield c


@pytest.fixture
def paciente():
    return dict(api.EJEMPLO)


def test_predice_un_paciente_valido(cliente, paciente):
    respuesta = cliente.post("/predict", json=paciente)

    assert respuesta.status_code == 200
    assert respuesta.json() == {
        "probabilidad": 0.2,
        "clase": 1,
        "umbral": 0.14,
        "version_modelo": "reingreso_diabetes_rf_prod v3",
    }


def test_probabilidad_redondeada_a_cuatro_decimales(cliente, paciente):
    cargar_champion_falso(probabilidad=0.123456)

    assert cliente.post("/predict", json=paciente).json()["probabilidad"] == 0.1235


def test_clase_cero_debajo_del_umbral(cliente, paciente):
    cargar_champion_falso(probabilidad=0.05)

    respuesta = cliente.post("/predict", json=paciente)

    assert respuesta.status_code == 200
    assert respuesta.json()["clase"] == 0


def test_probabilidad_igual_al_umbral_es_clase_uno(cliente, paciente):
    cargar_champion_falso(probabilidad=0.25, umbral=0.25)

    assert cliente.post("/predict", json=paciente).json()["clase"] == 1


def test_el_modelo_recibe_las_columnas_en_orden_con_patient_nbr_en_cero(cliente, paciente):
    modelo = cargar_champion_falso()

    cliente.post("/predict", json=paciente)

    assert list(modelo.recibido.columns) == api.COLUMNAS_MODELO
    assert modelo.recibido.columns[-1] == "patient_nbr"
    assert modelo.recibido["patient_nbr"].iloc[0] == 0
    assert modelo.recibido["age"].iloc[0] == paciente["age"]


@pytest.mark.parametrize("campo, valor", [
    ("age", "[100-110)"),
    ("A1Cresult", "Alto"),
    ("number_inpatient_disc", 1),
    ("time_in_hospital", -1),
    ("num_medications", "muchos"),
])
def test_dato_invalido_devuelve_422_con_el_campo(cliente, paciente, campo, valor):
    paciente[campo] = valor

    respuesta = cliente.post("/predict", json=paciente)

    assert respuesta.status_code == 422
    assert [e["loc"][-1] for e in respuesta.json()["detail"]] == [campo]


def test_campo_faltante_devuelve_422(cliente, paciente):
    del paciente["diag_1"]

    respuesta = cliente.post("/predict", json=paciente)

    assert respuesta.status_code == 422
    error = respuesta.json()["detail"][0]
    assert error["type"] == "missing"
    assert error["loc"][-1] == "diag_1"


def test_campo_de_mas_devuelve_422(cliente, paciente):
    paciente["patient_nbr"] = 123

    respuesta = cliente.post("/predict", json=paciente)

    assert respuesta.status_code == 422
    assert respuesta.json()["detail"][0]["type"] == "extra_forbidden"


def test_rangos_del_data_json_se_aplican():
    info = {"rangos": {"time_in_hospital": {"min": 1, "max": 14}},
            "categorias": {"medical_specialty": ["Cardiology", "Faltante"]}}
    Paciente = api.armar_esquema_paciente(info)
    datos = dict(api.EJEMPLO, medical_specialty="Cardiology")

    Paciente(**datos)
    with pytest.raises(ValueError, match="time_in_hospital"):
        Paciente(**dict(datos, time_in_hospital=15))
    with pytest.raises(ValueError, match="medical_specialty"):
        Paciente(**dict(datos, medical_specialty="InternalMedicine"))


def test_estado_con_modelo_cargado(cliente):
    respuesta = cliente.get("/")

    assert respuesta.status_code == 200
    assert respuesta.json() == {
        "servicio": "Predicción de reingreso hospitalario temprano",
        "modelo_cargado": True,
        "version_modelo": "reingreso_diabetes_rf_prod v3",
        "umbral": 0.14,
    }


def test_sin_mlflow_predict_devuelve_503_y_la_api_sigue_arriba(monkeypatch, paciente):
    # Sin modelo cargado y con MLflow en un puerto cerrado: se usa la carga real. La dirección
    # se fija acá y se devuelve al terminar, porque otras pruebas pueden haber dejado otra.
    anterior = api.mlflow.get_tracking_uri()
    api.mlflow.set_tracking_uri(MLFLOW_CAIDO)
    monkeypatch.setattr(api.champion, "modelo", None)
    monkeypatch.setattr(api.champion, "version", None)
    monkeypatch.setattr(api.champion, "umbral", None)
    monkeypatch.setattr(api.champion, "ultimo_control", float("-inf"))

    try:
        with TestClient(api.app) as c:
            respuesta = c.post("/predict", json=paciente)
            estado = c.get("/")
    finally:
        api.mlflow.set_tracking_uri(anterior)

    assert respuesta.status_code == 503
    assert "MLflow" in respuesta.json()["detail"]
    assert estado.status_code == 200
    assert estado.json()["modelo_cargado"] is False
    assert estado.json()["version_modelo"] is None


def test_docs_describe_las_18_variables(cliente):
    esquema = cliente.get("/openapi.json").json()["components"]["schemas"]["Paciente"]

    assert len(esquema["properties"]) == 18
    assert "patient_nbr" not in esquema["properties"]
    assert all("description" in campo for campo in esquema["properties"].values())
