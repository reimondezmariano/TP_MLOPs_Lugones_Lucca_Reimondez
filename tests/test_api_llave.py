"""Tests de la llave de acceso de la API (encabezado X-API-Key).

Usan un modelo falso, sin Docker ni MLflow. Desde la raíz del repo:

    pip install -r requirements-tests.txt
    python -m pytest tests/test_api_llave.py -v
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]

# MinIO y MLflow apuntan a un puerto cerrado: falla enseguida, sin esperar a la red.
os.environ.setdefault("AWS_ENDPOINT_URL_S3", "http://127.0.0.1:1")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "test")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test")
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:1")

sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "dockerfiles" / "fastapi"))

from fastapi.testclient import TestClient  # noqa: E402

import app as api  # noqa: E402

LLAVE = "llave-de-prueba"


class ModeloFalso:
    """Devuelve siempre la misma probabilidad."""

    def predict_proba(self, datos):
        return np.array([[0.8, 0.2]] * len(datos))


@pytest.fixture
def cliente(monkeypatch):
    """Cliente con un champion falso y la llave definida en API_KEY."""
    monkeypatch.setenv("API_KEY", LLAVE)
    monkeypatch.setattr(api, "actualizar_champion", lambda: None)
    monkeypatch.setattr(api.champion, "modelo", ModeloFalso())
    monkeypatch.setattr(api.champion, "version", "3")
    monkeypatch.setattr(api.champion, "umbral", 0.14)
    with TestClient(api.app) as c:
        yield c


def test_predict_con_la_llave_correcta(cliente):
    respuesta = cliente.post("/predict", json=api.EJEMPLO, headers={"X-API-Key": LLAVE})

    assert respuesta.status_code == 200
    assert respuesta.json()["clase"] == 1


@pytest.mark.parametrize("encabezados", [{}, {"X-API-Key": "otra"}, {"X-API-Key": ""},
                                         {"X-API-Key": "ñandú".encode()}])
def test_predict_sin_llave_o_con_una_incorrecta_devuelve_401(cliente, encabezados):
    respuesta = cliente.post("/predict", json=api.EJEMPLO, headers=encabezados)

    assert respuesta.status_code == 401
    assert "X-API-Key" in respuesta.json()["detail"]


def test_la_llave_se_revisa_antes_que_los_datos(cliente):
    respuesta = cliente.post("/predict", json={"age": "dato invalido"})

    assert respuesta.status_code == 401


def test_estado_no_pide_llave(cliente):
    assert cliente.get("/").status_code == 200


def test_sin_api_key_definida_no_se_pide_llave(cliente, monkeypatch):
    monkeypatch.delenv("API_KEY")

    assert cliente.post("/predict", json=api.EJEMPLO).status_code == 200


def test_docs_muestra_la_llave(cliente):
    esquema = cliente.get("/openapi.json").json()

    assert "X-API-Key" in str(esquema["components"]["securitySchemes"])
    assert esquema["paths"]["/predict"]["post"]["security"]
