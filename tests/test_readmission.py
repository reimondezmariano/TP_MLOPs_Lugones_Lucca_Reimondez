"""Tests del paquete readmission: configuracion, preprocesador y regla basal.

Usan datos sinteticos armados con las categorias de configs/features.yaml, asi
que no necesitan MinIO ni el dataset. Desde la raiz del repo:

    python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from readmission import config  # noqa: E402
from readmission.baseline import ReglaBasal  # noqa: E402
from readmission.preprocess import (  # noqa: E402
    CodificadorObjetivoAgrupado,
    QuitarColumna,
    Winsorizador,
    columnas_entrada,
    construir_preprocesador,
)


@pytest.fixture(scope="module")
def feat():
    return config.cargar("features")


@pytest.fixture(scope="module")
def base():
    return config.cargar("base")


def datos_sinteticos(feat: dict, n: int = 600, semilla: int = 0) -> tuple:
    """Pacientes de juguete con las 18 variables y patient_nbr, mas un objetivo 0/1."""
    rng = np.random.default_rng(semilla)
    datos = {}
    for c in feat["numericas"]:
        datos[c] = rng.integers(1, 60, n)
    for c, niveles in feat["ordinales"].items():
        datos[c] = rng.choice(niveles, n)
    for c in feat["target_encoding"]["columnas"]:
        datos[c] = rng.choice([f"{c}_{i}" for i in range(8)], n)
    for c, niveles in feat["one_hot"]["niveles"].items():
        datos[c] = rng.choice(niveles, n)
    # Varios encuentros por paciente, como en el dataset real.
    datos[feat["id_grupo"]] = rng.integers(0, n // 3, n)
    X = pd.DataFrame(datos)[columnas_entrada(feat)]
    y = pd.Series(rng.random(n) < 0.15).astype(int)
    return X, y


def test_configs_tienen_lo_que_usan_los_scripts(base, feat):
    assert base["seed"] == 42
    assert base["objetivo"]["columna"] == "readmitted_temprano"
    assert "n_bootstrap" in base["evaluacion"]
    columnas = columnas_entrada(feat)
    assert len(columnas) == 19, "Tienen que ser las 18 variables y patient_nbr"
    assert columnas[-1] == feat["id_grupo"] == "patient_nbr"
    assert len(set(columnas)) == len(columnas), "Hay columnas repetidas"


def test_preprocesador_devuelve_26_columnas_sin_faltantes(feat, base):
    X, y = datos_sinteticos(feat)
    pre = construir_preprocesador(feat, base["seed"])
    Xt = pre.fit_transform(X, y)
    assert Xt.shape == (len(X), 26)
    assert not np.isnan(Xt).any()
    # Datos nuevos, con una categoria que no aparecio en el ajuste.
    X_nuevo, _ = datos_sinteticos(feat, n=50, semilla=1)
    X_nuevo.loc[0, "medical_specialty"] = "Especialidad nunca vista"
    Xt_nuevo = pre.transform(X_nuevo)
    assert Xt_nuevo.shape == (50, 26)
    assert not np.isnan(Xt_nuevo).any()


def test_target_encoding_no_usa_el_objetivo_de_la_misma_fila():
    # Cada fila tiene una categoria propia y su objetivo. Si el encoding mirara la
    # misma fila, copiaria el objetivo; out-of-fold solo puede dar la media global.
    n = 100
    X = pd.DataFrame({"categoria": [f"c{i}" for i in range(n)], "patient_nbr": range(n)})
    y = pd.Series([1] * 30 + [0] * 70)
    codificador = CodificadorObjetivoAgrupado(suavizado=0, n_folds=5, semilla=42)
    salida = codificador.fit_transform(X, y)
    assert np.allclose(salida, y.mean())


def test_winsorizador_recorta_con_el_percentil_de_train():
    train = np.arange(1, 101, dtype=float).reshape(-1, 1)
    w = Winsorizador(posiciones=[0], q=0.99).fit(train)
    techo = np.quantile(train[:, 0], 0.99)
    recortado = w.transform(np.array([[50.0], [1000.0]]))
    assert recortado[0, 0] == 50.0
    assert recortado[1, 0] == pytest.approx(techo)


def test_quitar_columna_saca_la_referencia():
    X = np.arange(12, dtype=float).reshape(3, 4)
    salida = QuitarColumna(indice=2).fit_transform(X)
    assert salida.shape == (3, 3)
    assert np.array_equal(salida, X[:, [0, 1, 3]])


def test_regla_basal_elige_k_y_predice(feat):
    niveles = feat["basal"]["niveles"]
    variable = feat["basal"]["variable"]
    # Tasas crecientes por nivel: 5 %, 20 %, 30 % y 40 %, con tasa global cerca de 13 %.
    filas, objetivos = [], []
    for nivel, tasa, cantidad in zip(niveles, [0.05, 0.20, 0.30, 0.40], [600, 200, 100, 100]):
        positivos = int(tasa * cantidad)
        filas += [nivel] * cantidad
        objetivos += [1] * positivos + [0] * (cantidad - positivos)
    X = pd.DataFrame({variable: filas})
    y = pd.Series(objetivos)
    regla = ReglaBasal(variable, niveles).fit(X, y)
    assert regla.k_ == 1
    prueba = pd.DataFrame({variable: ["0", "1", "3 o mas"]})
    assert list(regla.predict(prueba)) == [0, 1, 1]
    proba = regla.predict_proba(prueba)
    assert proba.shape == (3, 2)
    assert np.allclose(proba.sum(axis=1), 1)


def test_regla_basal_rechaza_un_nivel_desconocido(feat):
    variable = feat["basal"]["variable"]
    regla = ReglaBasal(variable, feat["basal"]["niveles"])
    regla.fit(pd.DataFrame({variable: ["0", "1", "2", "3 o mas"]}), pd.Series([0, 1, 1, 1]))
    with pytest.raises(ValueError):
        regla.predict(pd.DataFrame({variable: ["7"]}))
