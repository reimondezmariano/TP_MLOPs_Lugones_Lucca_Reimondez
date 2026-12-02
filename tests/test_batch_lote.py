"""Tests de la lectura del lote y de la clave de Valkey (batch/metaflow/lote.py).

No necesitan MinIO, Valkey ni Metaflow. Desde la raíz del repo:

    python -m pytest tests/test_batch_lote.py -v
"""
# pylint: disable=missing-function-docstring,wrong-import-position
import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "batch" / "metaflow"))

from lote import ETIQUETAS, clave_de_fila, etiqueta_basal, leer_lote, tipos_de_lectura  # noqa: E402
from readmission import config  # noqa: E402
from readmission.baseline import ReglaBasal  # noqa: E402
from readmission.preprocess import columnas_entrada  # noqa: E402


@pytest.fixture(name="feat")
def fixture_feat():
    return config.cargar("features")


def test_las_categoricas_se_leen_como_texto(feat):
    tipos = tipos_de_lectura(feat, columnas_entrada(feat))
    assert all(tipo is str for tipo in tipos.values())
    assert "age" in tipos and "number_inpatient_disc" in tipos
    assert not set(tipos) & set(feat["numericas"])


def test_una_categoria_con_aspecto_de_numero_sigue_siendo_texto(tmp_path, feat):
    """Un lote sin ninguna «3 o mas» deja la columna con solo «0» y «1»: pandas la leería como entero."""
    ruta = tmp_path / "lote.csv"
    pd.DataFrame({"time_in_hospital": [3, 5], "number_inpatient_disc": ["0", "1"]}).to_csv(ruta, index=False)

    lote = leer_lote(ruta, feat, ["time_in_hospital", "number_inpatient_disc"])

    assert list(lote["number_inpatient_disc"]) == ["0", "1"]
    assert lote["time_in_hospital"].dtype.kind == "i"
    assert pd.read_csv(ruta)["number_inpatient_disc"].dtype.kind == "i"  # lo que pasaba sin el tipo


def test_null_es_una_categoria_y_no_un_dato_faltante(tmp_path, feat):
    ruta = tmp_path / "lote.csv"
    pd.DataFrame({"time_in_hospital": [3, 5], "admission_source_id": ["NULL", "7"]}).to_csv(ruta, index=False)

    lote = leer_lote(ruta, feat, ["time_in_hospital", "admission_source_id"])

    assert list(lote["admission_source_id"]) == ["NULL", "7"]
    assert not lote.isna().any().any()
    assert clave_de_fila(lote.iloc[0].tolist()) == clave_de_fila([3, "NULL"])


def test_la_clave_es_el_sha256_de_los_valores():
    esperado = hashlib.sha256("5 49 [30-40) 0".encode()).hexdigest()
    assert clave_de_fila([5, 49, "[30-40)", "0"]) == esperado


def test_la_clave_redondea_solo_los_decimales():
    assert clave_de_fila([1.23456, 7]) == clave_de_fila([1.23, 7])
    assert clave_de_fila([1.23456, 7]) != clave_de_fila([1.23456, 8])


def test_la_clave_es_la_misma_para_el_texto_y_el_entero():
    assert clave_de_fila(["7", "0"]) == clave_de_fila([7, 0])


@pytest.fixture(name="regla")
def fixture_regla():
    """Regla ajustada con datos armados a mano: reingresan los de 2 o más internaciones previas."""
    niveles = ["0", "0", "0", "1", "1", "2", "2", "3 o mas", "3 o mas", "0"]
    entrenamiento = pd.DataFrame({"number_inpatient_disc": niveles})
    return ReglaBasal().fit(entrenamiento, [0, 0, 0, 0, 0, 1, 1, 1, 1, 0])


def test_la_regla_basal_da_las_mismas_etiquetas_que_el_flujo(regla):
    columnas = ["time_in_hospital", "number_inpatient_disc"]

    assert etiqueta_basal(regla, [3, "0"], columnas) == "no reingresa"
    assert etiqueta_basal(regla, [3, "3 o mas"], columnas) == "reingresa en 30 dias"
    assert set(ETIQUETAS.values()) == {"no reingresa", "reingresa en 30 dias"}


def test_la_regla_basal_usa_el_corte_aprendido_en_el_entrenamiento(regla):
    columnas = ["time_in_hospital", "number_inpatient_disc"]

    assert etiqueta_basal(regla, [3, "1"], columnas) == "no reingresa"
    assert etiqueta_basal(regla, [3, "2"], columnas) == "reingresa en 30 dias"
