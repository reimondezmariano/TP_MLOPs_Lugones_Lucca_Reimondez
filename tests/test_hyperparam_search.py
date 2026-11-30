"""Tests de experiments/hyperparam_search.py: la decisión de promover al champion, el submuestreo y los argumentos.

No necesitan MinIO, Docker ni el dataset: los datos son pacientes de juguete armados con las categorías de
configs/features.yaml. Hace falta el entorno de requirements-experimentos.txt. Desde la raíz del repo:

    python -m pytest tests/test_hyperparam_search.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "experiments"))

import hyperparam_search as hs  # noqa: E402  # pylint: disable=wrong-import-position
from readmission import config  # noqa: E402  # pylint: disable=wrong-import-position
from readmission.preprocess import columnas_entrada  # noqa: E402  # pylint: disable=wrong-import-position


def pacientes_de_juguete(n: int = 900, semilla: int = 0) -> pd.DataFrame:
    """Encuentros de juguete con las 18 variables, patient_nbr y el objetivo; varios encuentros por paciente."""
    feat, base = config.cargar("features"), config.cargar("base")
    rng = np.random.default_rng(semilla)
    datos = {c: rng.integers(1, 60, n) for c in feat["numericas"]}
    for c, niveles in feat["ordinales"].items():
        datos[c] = rng.choice(niveles, n)
    for c in feat["target_encoding"]["columnas"]:
        datos[c] = rng.choice([f"{c}_{i}" for i in range(8)], n)
    for c, niveles in feat["one_hot"]["niveles"].items():
        datos[c] = rng.choice(niveles, n)
    datos[feat["id_grupo"]] = rng.integers(0, n // 3, n)
    tabla = pd.DataFrame(datos)[columnas_entrada(feat)]
    tabla[base["objetivo"]["columna"]] = (rng.random(n) < 0.2).astype(int)
    return tabla


# ---------- decidir_promocion: una función pura, se prueba caso por caso ----------

@pytest.mark.parametrize("champion, test_auc, submuestreo, forzar, esperado, motivo", [
    (None, None, 1.0, False, True, "no había champion"),                         # registro vacío: se promueve siempre
    (None, 0.60, 0.3, False, True, "no había champion"),                         # también con submuestreo
    ({"test_roc_auc": "0.6700"}, 0.6774, 1.0, False, True, "supera"),            # mejora
    ({"test_roc_auc": "0.6774"}, 0.6774, 1.0, False, False, "no supera"),        # empate: se queda el champion
    ({"test_roc_auc": "0.6774"}, 0.67741, 1.0, False, False, "no supera"),       # empate al redondear
    ({"test_roc_auc": "0.6774"}, 0.6600, 1.0, False, False, "no supera"),        # peor
    ({"test_roc_auc": "0.6000"}, 0.7000, 0.3, False, False, "submuestreo"),      # submuestreo: nunca
    ({"test_roc_auc": "0.6774"}, None, 1.0, False, False, "no se puede comparar"),  # sin test medido
    ({}, 0.7000, 1.0, False, False, "no se puede comparar"),                     # el champion no tiene la métrica
    ({"test_roc_auc": "0.9000"}, 0.5000, 0.3, True, True, "forzada"),            # --promover pisa todo
])
def test_decidir_promocion(champion, test_auc, submuestreo, forzar, esperado, motivo):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """Cada combinación de champion, métrica y opciones da la decisión y el motivo esperados."""
    promover, texto = hs.decidir_promocion(champion, test_auc, submuestreo, forzar)
    assert promover is esperado
    assert motivo in texto


# ---------- submuestreo por paciente ----------

def test_submuestreo_no_parte_a_los_pacientes():
    """Con submuestreo se conservan pacientes enteros: ninguno queda con una parte de sus encuentros."""
    tabla = pacientes_de_juguete()
    chica = hs.submuestrear_pacientes(tabla, 0.3, semilla=42)
    elegidos = set(chica["patient_nbr"])
    # Cada paciente elegido conserva todos sus encuentros, y ninguno de los otros aparece.
    for paciente in tabla["patient_nbr"].unique():
        en_original = (tabla["patient_nbr"] == paciente).sum()
        en_chica = (chica["patient_nbr"] == paciente).sum()
        assert en_chica == (en_original if paciente in elegidos else 0)
    assert 0 < len(elegidos) < tabla["patient_nbr"].nunique()


def test_submuestreo_es_reproducible_y_con_uno_no_cambia_nada():
    """La misma semilla elige los mismos pacientes y con fracción 1 se devuelve el train tal cual."""
    tabla = pacientes_de_juguete()
    una = hs.submuestrear_pacientes(tabla, 0.5, semilla=42)
    otra = hs.submuestrear_pacientes(tabla, 0.5, semilla=42)
    pd.testing.assert_frame_equal(una, otra)
    assert hs.submuestrear_pacientes(tabla, 1, semilla=42) is tabla


# ---------- argumentos ----------

@pytest.mark.parametrize("argumentos", [["--intentos", "0"], ["--submuestreo", "0"], ["--submuestreo", "1.5"]])
def test_argumentos_invalidos_se_rechazan(argumentos, capsys):
    """Los valores fuera de rango terminan el programa con el código 2 y un mensaje claro."""
    with pytest.raises(SystemExit) as salida:
        hs.leer_argumentos(argumentos)
    assert salida.value.code == 2
    assert "tiene que ser" in capsys.readouterr().err


def test_argumentos_por_defecto():
    """Sin opciones se usan los valores de siempre y --promover viene apagado."""
    args = hs.leer_argumentos([])
    assert (args.intentos, args.submuestreo, args.promover) == (hs.N_INTENTOS, 1.0, False)
    assert hs.leer_argumentos(["--promover"]).promover is True
