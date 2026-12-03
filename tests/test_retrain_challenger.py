"""Tests de las etapas de experiments/retrain_challenger.py que usa el DAG `retrain_model`.

Son verificar, comparar y promover.

No necesitan MinIO, Docker ni el dataset: los datos son pacientes de juguete armados con las categorías de
configs/features.yaml y MLflow corre contra una base SQLite en una carpeta temporal. Los "modelos" son regresiones
logísticas de una sola columna: uno que predice bien el objetivo (usa `num_medications`, de la que se arma) y otro
que no (usa `time_in_hospital`, que no tiene relación). Hace falta el entorno de requirements-experimentos.txt.
Desde la raíz:

    python -m pytest tests/test_retrain_challenger.py -v
"""
# pylint: disable=missing-function-docstring,wrong-import-position,redefined-outer-name
import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "experiments"))

import retrain_challenger as rc
from readmission import config
from readmission.preprocess import columnas_entrada

NOMBRE = "reingreso_diabetes_rf"
PROD = f"{NOMBRE}_prod"


def pacientes(n: int, semilla: int) -> pd.DataFrame:
    """Encuentros de juguete con las 18 variables, patient_nbr y el objetivo, que depende de `num_medications`."""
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
    riesgo = tabla["num_medications"] + rng.normal(0, 8, n)
    tabla[base["objetivo"]["columna"]] = (riesgo > riesgo.quantile(0.8)).astype(int)
    return tabla


def modelo_de(columna: str, tabla: pd.DataFrame) -> Pipeline:
    objetivo = config.cargar("base")["objetivo"]["columna"]
    modelo = Pipeline([("prep", ColumnTransformer([("c", StandardScaler(), [columna])])),
                       ("lr", LogisticRegression())])
    return modelo.fit(tabla[columnas_entrada(config.cargar("features"))], tabla[objetivo])


@pytest.fixture(name="entorno")
def fixture_entorno(tmp_path, monkeypatch):
    """Train y test de juguete en Parquet y un registro de MLflow vacío en SQLite, en la carpeta temporal.

    Al terminar devuelve la dirección de MLflow que había antes, para no afectar a las pruebas que corran después.
    """
    monkeypatch.chdir(tmp_path)
    anterior = mlflow.get_tracking_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", anterior)
    train, test = pacientes(900, 0), pacientes(600, 1)
    train.to_parquet(tmp_path / "train.parquet")
    test.to_parquet(tmp_path / "test.parquet")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    yield {"uri": uri, "tmp": tmp_path, "train": train}
    mlflow.set_tracking_uri(anterior)


def registrar(entorno, columna: str, alias: str) -> str:
    """Registra una versión de `_prod` con el modelo de esa columna, su umbral y el alias dado; devuelve la versión."""
    mlflow.set_experiment("juguete")
    with mlflow.start_run():
        mlflow.sklearn.log_model(name="model", sk_model=modelo_de(columna, entorno["train"]),
                                 serialization_format="cloudpickle", registered_model_name=PROD)
    cliente = MlflowClient()
    version = max(int(v.version) for v in cliente.search_model_versions(f"name='{PROD}'"))
    cliente.set_model_version_tag(PROD, str(version), "umbral", "0.2")
    cliente.set_registered_model_alias(PROD, alias, version)
    return str(version)


def argumentos(entorno, *etapa) -> list:
    return [*etapa, "--train", str(entorno["tmp"] / "train.parquet"), "--tracking-uri", entorno["uri"],
            "--nombre-modelo", NOMBRE]


def alias_de(version_alias: str):
    try:
        return str(MlflowClient().get_model_version_by_alias(PROD, version_alias).version)
    except mlflow.exceptions.MlflowException:
        return None


# ---------- verificar ----------

def test_verificar_acepta_un_train_y_un_test_completos(entorno):
    rc.main(argumentos(entorno, "--etapa", "verificar"))  # no tiene que fallar


def test_verificar_rechaza_un_archivo_vacio(entorno):
    pacientes(900, 0).iloc[0:0].to_parquet(entorno["tmp"] / "test.parquet")

    with pytest.raises(SystemExit, match="está vacío"):
        rc.main(argumentos(entorno, "--etapa", "verificar"))


def test_verificar_rechaza_un_archivo_sin_columnas_del_modelo(entorno):
    pacientes(900, 0).drop(columns=["age"]).to_parquet(entorno["tmp"] / "train.parquet")

    with pytest.raises(SystemExit, match="faltan las columnas"):
        rc.main(argumentos(entorno, "--etapa", "verificar"))


def test_verificar_avisa_que_hay_que_correr_el_etl_si_no_existe_el_archivo(entorno):
    (entorno["tmp"] / "test.parquet").unlink()

    with pytest.raises(SystemExit, match="etl_diabetes"):
        rc.main(argumentos(entorno, "--etapa", "verificar"))


# ---------- comparar y promover ----------

def test_un_challenger_mejor_que_el_champion_lo_reemplaza(entorno):
    champion = registrar(entorno, "time_in_hospital", "champion")  # no predice nada
    challenger = registrar(entorno, "num_medications", rc.ALIAS_RF)  # predice bien

    decision = rc.main(argumentos(entorno, "--etapa", "comparar"))

    assert decision["promover"] is True and decision["version"] == challenger
    assert alias_de("champion") == champion  # comparar no cambia ningún alias
    assert alias_de(rc.ALIAS_RF) == challenger
    rc.main(argumentos(entorno, "--etapa", "promover", "--decision", json.dumps(decision)))
    assert alias_de("champion") == challenger
    assert alias_de(rc.ALIAS_RF) is None


def test_un_challenger_peor_deja_al_champion_y_se_quitan_los_alias(entorno):
    champion = registrar(entorno, "num_medications", "champion")
    registrar(entorno, "time_in_hospital", rc.ALIAS_RF)

    decision = rc.main(argumentos(entorno, "--etapa", "comparar"))
    assert decision["promover"] is False and decision["ganador"] == "Champion"
    rc.main(argumentos(entorno, "--etapa", "promover", "--decision", json.dumps(decision)))

    assert alias_de("champion") == champion
    assert alias_de(rc.ALIAS_RF) is None


def test_un_empate_mantiene_al_champion(entorno):
    champion = registrar(entorno, "num_medications", "champion")
    registrar(entorno, "num_medications", rc.ALIAS_RF)  # el mismo modelo: mismo ROC-AUC

    decision = rc.main(argumentos(entorno, "--etapa", "comparar"))

    assert decision["promover"] is False
    assert alias_de("champion") == champion


def test_sin_challengers_no_hay_nada_que_promover(entorno):
    registrar(entorno, "num_medications", "champion")

    decision = rc.main(argumentos(entorno, "--etapa", "comparar"))

    assert decision["promover"] is False and decision["desafiantes"] == []
    rc.main(argumentos(entorno, "--etapa", "promover", "--decision", json.dumps(decision)))  # no hace nada


def test_la_decision_se_puede_pasar_por_json(entorno):
    registrar(entorno, "time_in_hospital", "champion")
    registrar(entorno, "num_medications", rc.ALIAS_RF)

    decision = rc.main(argumentos(entorno, "--etapa", "comparar"))

    assert json.loads(json.dumps(decision)) == decision


def test_promover_no_mueve_el_champion_si_el_alias_cambio_desde_la_comparacion(entorno):
    registrar(entorno, "time_in_hospital", "champion")
    registrar(entorno, "num_medications", rc.ALIAS_RF)
    decision = rc.main(argumentos(entorno, "--etapa", "comparar"))
    otra = registrar(entorno, "time_in_hospital", rc.ALIAS_RF)  # alguien dejó otra versión como challenger
    assert otra != decision["version"]

    with pytest.raises(SystemExit, match="ya no apunta"):
        rc.main(argumentos(entorno, "--etapa", "promover", "--decision", json.dumps(decision)))

    assert alias_de("champion") != otra


def test_comparar_sin_champion_es_un_error(entorno):
    with pytest.raises(SystemExit, match="No hay champion"):
        rc.main(argumentos(entorno, "--etapa", "comparar"))


def test_promover_pide_la_decision(entorno, capsys):
    with pytest.raises(SystemExit) as salida:
        rc.main(argumentos(entorno, "--etapa", "promover"))

    assert salida.value.code == 2
    assert "--decision" in capsys.readouterr().err
