"""Tests de experiments/hyperparam_search.py: la decisión de promover al champion, el submuestreo y los argumentos.

No necesitan MinIO, Docker ni el dataset: los datos son pacientes de juguete armados con las categorías de
configs/features.yaml y MLflow corre contra una base SQLite en una carpeta temporal. Hace falta el entorno de
requirements-experimentos.txt. Desde la raíz del repo:

    python -m pytest tests/test_hyperparam_search.py -v
"""

import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "experiments"))

import hyperparam_search as hs  # noqa: E402  # pylint: disable=wrong-import-position
from readmission import config  # noqa: E402  # pylint: disable=wrong-import-position
from readmission.baseline import ReglaBasal  # noqa: E402  # pylint: disable=wrong-import-position
from readmission.preprocess import columnas_entrada  # noqa: E402  # pylint: disable=wrong-import-position

NOMBRE = "reingreso_diabetes_rf"
PROD = f"{NOMBRE}_prod"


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

@pytest.mark.parametrize("argumentos", [["--intentos", "0"], ["--submuestreo", "0"], ["--submuestreo", "1.5"],
                                        ["--n-jobs", "0"], ["--n-jobs", "-2"]])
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


def test_n_jobs_por_defecto_usa_todos_los_nucleos_y_se_puede_limitar():
    """Sin opciones el Random Forest usa todos los núcleos (-1); --n-jobs fija un tope."""
    assert hs.leer_argumentos([]).n_jobs == -1
    assert hs.leer_argumentos(["--n-jobs", "3"]).n_jobs == 3


def test_evaluar_pasa_n_jobs_al_random_forest(monkeypatch):
    """El tope de núcleos llega al RandomForestClassifier, que es lo que reparte la CPU."""
    usados = []
    original = hs.RandomForestClassifier

    def espia(*args, **kwargs):
        usados.append(kwargs["n_jobs"])
        return original(*args, **kwargs)

    monkeypatch.setattr(hs, "RandomForestClassifier", espia)
    rng = np.random.default_rng(0)
    fold = {"z_tr": rng.random((40, 3)), "ytr": np.tile([0, 1], 20), "z_va": rng.random((10, 3)),
            "yva": np.tile([0, 1], 5), "idx_va": np.arange(10)}
    hs.evaluar({"max_features": 0.5, "min_samples_leaf": 1, "max_depth": 3}, [fold], 5, 42, n_jobs=2)
    assert usados == [2]


# ---------- el recorrido completo contra MLflow (SQLite en una carpeta temporal) ----------

@pytest.fixture(name="entorno")
def fixture_entorno(tmp_path, monkeypatch):
    """Datos de juguete en archivos Parquet y un MLflow local; los artefactos quedan en la carpeta temporal.

    Al terminar devuelve la dirección de MLflow que había antes, para no afectar a las pruebas que corran después.
    """
    monkeypatch.chdir(tmp_path)  # MLflow deja los artefactos en ./mlruns
    # El script fija la dirección de MLflow para todo el proceso (y la variable de entorno). Se guarda la de antes
    # para devolverla al terminar: si no, otras pruebas que corran después (por ejemplo las de la API) encuentran
    # este registro.
    anterior = mlflow.get_tracking_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", anterior)  # monkeypatch restaura la variable original al terminar
    objetivo = config.cargar("base")["objetivo"]["columna"]
    pacientes_de_juguete(900, 0).to_parquet(tmp_path / "train.parquet")
    pacientes_de_juguete(300, 1).to_parquet(tmp_path / "test.parquet")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert objetivo in pd.read_parquet(tmp_path / "train.parquet").columns
    yield {"train": str(tmp_path / "train.parquet"), "uri": uri, "tmp": tmp_path}
    mlflow.set_tracking_uri(anterior)


def correr(entorno, *extra) -> mlflow.MlflowClient:
    """Corre el script con 2 intentos y devuelve un cliente de MLflow apuntando al registro de la prueba."""
    hs.main(["--train", entorno["train"], "--tracking-uri", entorno["uri"], "--intentos", "2", *extra])
    return mlflow.MlflowClient(entorno["uri"], entorno["uri"])


def version_champion(cliente, nombre=PROD) -> str:
    """Número de la versión que hoy tiene el alias champion."""
    return str(cliente.get_model_version_by_alias(nombre, "champion").version)


def test_la_busqueda_registra_la_pr_auc(entorno):
    """La PR-AUC queda en cada intento, en el run padre y en el test, y es un número válido entre 0 y 1."""
    cliente = correr(entorno)
    experimento = cliente.get_experiment_by_name("reingreso_diabetes")
    corridas = cliente.search_runs([experimento.experiment_id])
    padre = [c for c in corridas if c.info.run_name.startswith("best_hyperparam_")][0]
    intentos = [c for c in corridas if c.info.run_name.startswith("Trial:")]
    assert len(intentos) == 2
    for clave in ("best_train_pr_auc", "oof_pr_auc", "test_pr_auc"):
        assert 0 < padre.data.metrics[clave] <= 1
    for intento in intentos:
        assert 0 < intento.data.metrics["pr_auc_media"] <= 1
        assert intento.data.metrics["pr_auc_desvio"] >= 0
    assert cliente.get_model_version(PROD, "1").tags["test_pr_auc"]


def test_el_champion_no_se_pisa_sin_motivo(entorno):
    """Registro vacío, submuestreo, empate y --promover: solo cambia el champion cuando corresponde."""
    # 1) Registro vacío: se promueve y la versión guarda el umbral redondeado.
    cliente = correr(entorno)
    assert version_champion(cliente) == "1"
    etiquetas = cliente.get_model_version(PROD, "1").tags
    assert etiquetas["umbral"] == "0.14"
    assert etiquetas["promovido"] == "True" and etiquetas["test_evaluado"] == "True"

    # 2) Corrida corta con submuestreo: se registra la versión 2, pero el champion sigue siendo la 1.
    cliente = correr(entorno, "--submuestreo", "0.5")
    assert version_champion(cliente) == "1"
    corta = cliente.get_model_version(PROD, "2").tags
    assert corta["promovido"] == "False" and "submuestreo" in corta["motivo_promocion"]
    assert float(corta["submuestreo"]) == 0.5

    # 3) La misma corrida completa otra vez da lo mismo que el champion (empate): tampoco lo reemplaza.
    cliente = correr(entorno)
    assert version_champion(cliente) == "1"
    assert cliente.get_model_version(PROD, "3").tags["promovido"] == "False"

    # 4) Con --promover sí pasa a ser el champion, aunque no sea mejor.
    cliente = correr(entorno, "--submuestreo", "0.5", "--promover")
    assert version_champion(cliente) == "4"


def test_si_el_test_no_se_puede_leer_el_modelo_se_registra_pero_no_pisa_al_champion(entorno):
    """Sin test el modelo se registra con test_evaluado=False y no reemplaza a un champion que ya existe."""
    inexistente = str(entorno["tmp"] / "no_existe.parquet")

    # Con el registro vacío no hay a quién pisar: se promueve, pero la versión avisa que no se midió el test.
    cliente = correr(entorno, "--test", inexistente)
    etiquetas = cliente.get_model_version(PROD, "1").tags
    assert version_champion(cliente) == "1"
    assert etiquetas["test_evaluado"] == "False" and "test_roc_auc" not in etiquetas

    # Con un champion vigente, una versión sin test no lo reemplaza.
    cliente = correr(entorno, "--test", inexistente)
    assert version_champion(cliente) == "1"
    assert cliente.get_model_version(PROD, "2").tags["promovido"] == "False"


def test_con_challenger_el_modelo_nuevo_no_decide_quien_es_el_champion(entorno):
    """Con --challenger, si ya hay champion el modelo nuevo queda con el alias challenger y el champion no se toca."""
    cliente = correr(entorno, "--challenger")  # registro vacío: no hay a quién desafiar, queda como champion
    assert version_champion(cliente) == "1"
    assert "challenger" not in cliente.get_registered_model(PROD).aliases

    cliente = correr(entorno, "--challenger")  # ahora sí: v2 es el challenger y el champion sigue siendo v1
    assert version_champion(cliente) == "1"
    assert str(cliente.get_model_version_by_alias(PROD, "challenger").version) == "2"
    assert "retrain_model" in cliente.get_model_version(PROD, "2").tags["motivo_promocion"]

    cliente = correr(entorno, "--challenger", "--submuestreo", "0.5")  # el alias se mueve a la última versión
    assert str(cliente.get_model_version_by_alias(PROD, "challenger").version) == "3"
    assert version_champion(cliente) == "1"


def test_promover_y_challenger_se_contradicen(capsys):
    """Pedir las dos cosas a la vez es un error de uso."""
    with pytest.raises(SystemExit) as salida:
        hs.leer_argumentos(["--promover", "--challenger"])
    assert salida.value.code == 2
    assert "se contradicen" in capsys.readouterr().err


# ---------- la regla basal contra los datos reales (solo si están en la carpeta del proyecto) ----------

def test_regla_basal_da_lo_mismo_que_la_notebook():
    """La regla basal da el ROC-AUC de la notebook en el test (se salta si no están los datos)."""
    train, test = RAIZ / "data/processed/train.parquet", RAIZ / "data/processed/test.parquet"
    if not (train.exists() and test.exists()):
        pytest.skip("hacen falta data/processed/train.parquet y test.parquet (los deja el DAG etl_diabetes)")
    from sklearn.metrics import roc_auc_score  # pylint: disable=import-outside-toplevel
    feat, base = config.cargar("features"), config.cargar("base")
    objetivo, variable = base["objetivo"]["columna"], feat["basal"]["variable"]
    tr, te = pd.read_parquet(train), pd.read_parquet(test)
    regla = ReglaBasal(variable, feat["basal"]["niveles"]).fit(tr[[variable]], tr[objetivo])
    auc = roc_auc_score(te[objetivo], regla.predict_proba(te[[variable]])[:, 1])
    assert auc == pytest.approx(0.603, abs=0.001)  # el valor de la notebook en el test
