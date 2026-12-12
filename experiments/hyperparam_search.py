"""Búsqueda de hiperparámetros del Random Forest con MLflow (notebook 03, sección M5, pasada a script).

Sigue el esquema del experimento de la cátedra (rama example_implementation): datos desde MinIO con
awswrangler, Optuna con un run padre y un run anidado por intento, modelo registrado en MLflow con
cloudpickle y firma, y un modelo `_prod` cuyo alias `champion` es el que sirve la API.

Qué hace:
    1. Lee el train ya procesado: de MinIO (s3://data/processed/train.parquet, lo deja el DAG de ETL) o de un
       archivo local.
    2. Arma 5 folds agrupados por paciente (StratifiedGroupKFold, semilla 42) y ajusta el preprocesador
       solo con el train de cada fold, como el notebook.
    3. Prueba combinaciones con Optuna (TPE). Cada intento es un run anidado en MLflow con sus parámetros,
       el ROC-AUC medio de los folds y el desvío.
    4. Con la mejor combinación reentrena sobre todo el train y registra el modelo como `<nombre>_dev`.
    5. Mide el modelo en el test (solo se informa; no participa en la elección) y lo registra en `<nombre>_prod`
       con el umbral de decisión como tag y la curva de calibración como artefacto. Le pone el alias `champion`
       solo si no había champion o si lo supera en el ROC-AUC del test (nunca con --submuestreo, salvo --promover);
       si no, la versión queda registrada y el champion vigente no cambia. Con --challenger no decide: deja la
       versión con el alias `challenger` y la compara el DAG `retrain_model` (si no hay champion, queda como champion).

Configuración por defecto: espacio de búsqueda de M5 de la notebook, 300 árboles, todo el train y 5 folds
agrupados por paciente. Las evaluaciones con Optuna (TPE, semilla 42) son 30 y no las 60 del TP, para acortar el tiempo:
el ROC-AUC queda igual, pero los hiperparámetros ganadores pueden diferir. Para acortar todavía más el tiempo (por
ejemplo, en una máquina con pocos núcleos) se pueden cambiar dos cosas desde la línea de comandos:
    --intentos N        cantidad de evaluaciones de Optuna (por defecto 30)
    --submuestreo F     fracción de los pacientes del train que se usa, entre 0 y 1 (por defecto 1, todo el train)
Con el submuestreo la búsqueda y el modelo registrado usan menos datos, así que sus métricas no son comparables
con las de la notebook; el test se mide siempre completo. Con los valores por defecto el resultado es el mismo de
siempre.

Variables de entorno (las mismas que usa el stack de la cátedra; van en el .env, nunca en el código):
    AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY   credenciales de MinIO
    MLFLOW_S3_ENDPOINT_URL                     por ejemplo http://localhost:9000 desde tu máquina
    AWS_ENDPOINT_URL_S3                        si falta, se copia de MLFLOW_S3_ENDPOINT_URL
    MLFLOW_TRACKING_URI                        si falta y no se pasa --tracking-uri, http://localhost:5001

Ejemplos:
    python experiments/hyperparam_search.py --train s3://data/processed/train.parquet

    # sin Docker: base SQLite local y archivos locales
    python experiments/hyperparam_search.py --tracking-uri sqlite:///mlflow_local.db

    # corrida corta: 10 intentos con la mitad de los pacientes del train
    python experiments/hyperparam_search.py --train s3://data/processed/train.parquet --intentos 10 --submuestreo 0.5
"""
import argparse
import datetime
import logging
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import awswrangler as wr
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

plt.switch_backend("Agg")  # sin ventana: tiene que correr dentro de un contenedor

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

# El paquete del repo del grupo es `readmission`; `readmision` es el nombre de la versión previa del paquete.
try:
    from readmission import config  # noqa: E402  # pylint: disable=wrong-import-position
    from readmission.preprocess import columnas_entrada, construir_preprocesador  # noqa: E402  # pylint: disable=wrong-import-position
except ImportError:
    from readmision import config  # noqa: E402  # pylint: disable=wrong-import-position
    from readmision.preprocess import columnas_entrada, construir_preprocesador  # noqa: E402  # pylint: disable=wrong-import-position

log = logging.getLogger("hyperparam_search")

# Servidor de MLflow del stack de la cátedra, visto desde la máquina del usuario.
TRACKING_POR_DEFECTO = "http://localhost:5001"

# Espacio de búsqueda del notebook 03 (M5) para Random Forest.
# n_estimators no se busca: es una perilla de costo y queda fijo en configs/model.yaml (300), igual que en la notebook.
# Configuración del TP (notebook 03, M5).
N_INTENTOS = 30  # evaluaciones de la búsqueda por defecto (el TP usó 60); se cambia con --intentos
N_FOLDS = 5      # folds de la validación cruzada

ESPACIO = {
    "max_features": ("float", 0.1, 0.8),
    "min_samples_leaf": ("logint", 1, 300),
    "max_depth": ("int", 4, 40),
}


def sugerir(trial: optuna.Trial) -> dict:
    """Pide a Optuna una combinación del espacio de búsqueda.

    Args:
        trial: intento en curso del estudio de Optuna.

    Returns:
        Diccionario con `max_features`, `min_samples_leaf` y `max_depth`.
    """
    p = {}
    for nombre, (tipo, bajo, alto) in ESPACIO.items():
        if tipo == "float":
            p[nombre] = trial.suggest_float(nombre, bajo, alto)
        elif tipo == "int":
            p[nombre] = trial.suggest_int(nombre, bajo, alto)
        else:
            p[nombre] = trial.suggest_int(nombre, bajo, alto, log=True)
    return p


def leer_parquet(ruta: str) -> pd.DataFrame:
    """Lee un Parquet desde un archivo local o desde S3 (MinIO) con awswrangler.

    Las credenciales no se pasan por argumento: awswrangler las toma de AWS_ACCESS_KEY_ID y
    AWS_SECRET_ACCESS_KEY, para que no queden escritas en el código ni en el historial de comandos. El servidor
    se toma de AWS_ENDPOINT_URL_S3; si falta se copia de MLFLOW_S3_ENDPOINT_URL, que es la que define el stack.

    Args:
        ruta: ruta local o dirección `s3://bucket/clave.parquet`.

    Returns:
        La tabla leída.
    """
    if not ruta.startswith("s3://"):
        return pd.read_parquet(ruta)
    if "MLFLOW_S3_ENDPOINT_URL" in os.environ:
        os.environ.setdefault("AWS_ENDPOINT_URL_S3", os.environ["MLFLOW_S3_ENDPOINT_URL"])
    return wr.s3.read_parquet(ruta)


def obtener_o_crear_experimento(nombre: str) -> str:
    """Devuelve el id del experimento de MLflow, creándolo si no existe.

    Args:
        nombre: nombre del experimento.

    Returns:
        Id del experimento.
    """
    if experimento := mlflow.get_experiment_by_name(nombre):
        return experimento.experiment_id
    return mlflow.create_experiment(nombre)


def callback_campeon(estudio: optuna.Study, intento: optuna.trial.FrozenTrial) -> None:
    """Avisa por log cada vez que un intento mejora al mejor valor visto hasta el momento.

    Args:
        estudio: estudio de Optuna en curso.
        intento: intento que acaba de terminar.
    """
    anterior = estudio.user_attrs.get("mejor_anterior")
    if estudio.best_value != anterior:
        estudio.set_user_attr("mejor_anterior", estudio.best_value)
        if anterior:
            mejora = abs(anterior - estudio.best_value) / estudio.best_value * 100
            log.info("intento %d: nuevo mejor ROC-AUC %.4f (mejora de %.4f %%)", intento.number + 1,
                     intento.value, mejora)


def submuestrear_pacientes(train: pd.DataFrame, fraccion: float, semilla: int) -> pd.DataFrame:
    """Se queda con una fracción de los pacientes del train, con todos sus encuentros.

    Se submuestrea por paciente y no por fila para que un mismo paciente no quede partido entre las filas que se
    conservan y las que no: los folds de la validación cruzada siguen agrupados por paciente.

    Args:
        train: tabla de train, con la columna `patient_nbr`.
        fraccion: fracción de pacientes a conservar, mayor que 0 y hasta 1. Con 1 devuelve el train sin cambios.
        semilla: semilla del sorteo de pacientes.

    Returns:
        Tabla con los encuentros de los pacientes elegidos, en el orden original.
    """
    if fraccion >= 1:
        return train
    pacientes = train["patient_nbr"].unique()
    # RandomState (y no default_rng) para repetir exactamente el mismo sorteo de pacientes de siempre.
    azar = np.random.RandomState(semilla)  # pylint: disable=no-member
    elegidos = azar.choice(pacientes, size=max(1, int(round(len(pacientes) * fraccion))), replace=False)
    return train[train["patient_nbr"].isin(elegidos)].reset_index(drop=True)


def preparar_folds(train: pd.DataFrame, objetivo: str, feat: dict, semilla: int, n_folds: int) -> list:
    """Devuelve, por fold, las matrices ya preprocesadas. El preprocesador se ajusta solo con el train del fold.

    Se calcula una vez y se reutiliza en todos los intentos: el preprocesamiento no depende de los
    hiperparámetros del modelo, y repetirlo en cada intento sería el grueso del tiempo.

    Args:
        train: tabla de train con las columnas de entrada y el objetivo.
        objetivo: nombre de la columna objetivo (reingreso a 30 días).
        feat: contenido de configs/features.yaml.
        semilla: semilla de los folds y del preprocesador.
        n_folds: cantidad de folds.

    Returns:
        Lista con un diccionario por fold: `z_tr`, `z_va`, `ytr`, `yva` e `idx_va` (posiciones de validación).
    """
    entradas, y = train[columnas_entrada(feat)], train[objetivo].to_numpy()
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=semilla)
    folds = []
    for k, (idx_tr, idx_va) in enumerate(cv.split(entradas, y, groups=train["patient_nbr"])):
        prep = construir_preprocesador(feat, semilla)
        z_tr = prep.fit_transform(entradas.iloc[idx_tr], y[idx_tr])
        z_va = prep.transform(entradas.iloc[idx_va])
        folds.append({"z_tr": z_tr, "z_va": z_va, "ytr": y[idx_tr], "yva": y[idx_va], "idx_va": idx_va})
        log.info("fold %d/%d listo (%d train, %d validación)", k + 1, n_folds, len(idx_tr), len(idx_va))
    return folds


def evaluar(params: dict, folds: list, n_arboles: int, semilla: int,
            n_jobs: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """Evalúa una combinación de hiperparámetros con validación cruzada.

    Args:
        params: `max_features`, `min_samples_leaf` y `max_depth`.
        folds: salida de `preparar_folds`.
        n_arboles: cantidad de árboles del Random Forest.
        semilla: semilla del modelo.
        n_jobs: núcleos que usa el Random Forest (-1: todos los de la máquina).

    Returns:
        ROC-AUC de cada fold y probabilidades fuera de fold, en el orden de las filas del train.
    """
    n = sum(len(f["yva"]) for f in folds)
    oof, aucs = np.zeros(n), []
    for f in folds:
        modelo = RandomForestClassifier(n_estimators=n_arboles, n_jobs=n_jobs, random_state=semilla, **params)
        modelo.fit(f["z_tr"], f["ytr"])
        pv = modelo.predict_proba(f["z_va"])[:, 1]
        oof[f["idx_va"]] = pv
        aucs.append(roc_auc_score(f["yva"], pv))
    return np.array(aucs), oof


def curva_calibracion(y: np.ndarray, probas: np.ndarray, ruta: Path) -> None:
    """Guarda la curva de calibración fuera de fold: probabilidad predicha vs. frecuencia observada.

    Args:
        y: reingreso real (0 o 1) de cada fila del train.
        probas: probabilidad fuera de fold de cada fila.
        ruta: archivo PNG de salida.
    """
    freq, media = calibration_curve(y, probas, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    tope = max(media.max(), freq.max())
    ax.plot([0, tope], [0, tope], "--", color="gray", label="Calibración perfecta")
    ax.plot(media, freq, "o-", label="Random Forest (fuera de fold)")
    ax.set_xlabel("Probabilidad predicha")
    ax.set_ylabel("Frecuencia observada de reingreso")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def promover_a_prod(cliente: MlflowClient, nombre_prod: str, modelo_uri: str, run_id: str, tags: dict,  # pylint: disable=too-many-arguments,too-many-positional-arguments
                    con_alias: bool = True, alias: str = "champion") -> str:
    """Registra una versión en el modelo `_prod` y, si `con_alias`, le pone un alias (`champion`, como hace la cátedra).

    Args:
        cliente: cliente de MLflow.
        nombre_prod: nombre del modelo productivo en el registro; se crea si no existe.
        modelo_uri: dirección `models:/m-...` del modelo ya registrado como `_dev`.
        run_id: run que produjo el modelo.
        tags: etiquetas de la versión (hiperparámetros y métricas), como texto.
        con_alias: si es False la versión queda registrada sin alias y el champion vigente no cambia.
        alias: alias que recibe la versión: `champion` o, para que la compare el DAG de reentrenamiento, `challenger`.

    Returns:
        Número de la versión creada.
    """
    try:
        cliente.create_registered_model(nombre_prod, description="Predice reingreso hospitalario a 30 días")
    except MlflowException:
        pass  # ya existía: solo se agrega una versión nueva
    version = cliente.create_model_version(name=nombre_prod, source=modelo_uri, run_id=run_id, tags=tags)
    if con_alias:
        cliente.set_registered_model_alias(nombre_prod, alias, version.version)
    return version.version


def tags_del_champion(cliente: MlflowClient, nombre_prod: str) -> dict | None:
    """Devuelve las etiquetas de la versión que hoy tiene el alias `champion`, o None si no hay champion.

    Args:
        cliente: cliente de MLflow.
        nombre_prod: nombre del modelo productivo en el registro.

    Returns:
        Etiquetas del champion vigente (texto), o None si el modelo o el alias no existen.
    """
    try:
        return dict(cliente.get_model_version_by_alias(nombre_prod, "champion").tags)
    except MlflowException:
        return None


def decidir_promocion(tags_champion: dict | None, test_auc: float | None, submuestreo: float,
                      forzar: bool) -> tuple[bool, str]:
    """Decide si el modelo nuevo reemplaza al champion vigente.

    Reglas, en orden: con `forzar` siempre se promueve; si no hay champion se promueve; con submuestreo el modelo
    se entrenó con menos datos y no es comparable, así que no se promueve; si falta el ROC-AUC en el test (del nuevo
    o del vigente) no se puede comparar y no se promueve; y si se puede comparar, solo gana el que supera
    estrictamente al vigente (en un empate se queda el champion).

    Args:
        tags_champion: etiquetas del champion vigente, o None si no hay.
        test_auc: ROC-AUC del modelo nuevo en el test, o None si no se pudo medir.
        submuestreo: fracción de pacientes con que se entrenó (1 es todo el train).
        forzar: True si se pidió `--promover`.

    Returns:
        Tupla (promover, motivo), donde el motivo es una frase para el log y para la etiqueta de la versión.
    """
    if forzar:
        return True, "promoción forzada con --promover"
    if tags_champion is None:
        return True, "no había champion"
    if submuestreo < 1:
        return False, "entrenado con submuestreo: no es comparable con el champion (usar --promover para forzar)"
    vigente = tags_champion.get("test_roc_auc")
    if test_auc is None or vigente is None:
        return False, "falta el ROC-AUC en el test del nuevo o del champion: no se puede comparar"
    # La etiqueta del champion se guardó redondeada a 4 decimales: se redondea también el nuevo para comparar lo mismo
    # (sin esto, 0,67631 contra 0,6763 se tomaría como una mejora que en realidad es un empate).
    nuevo, actual = round(test_auc, 4), round(float(vigente), 4)
    if nuevo > actual:
        return True, f"ROC-AUC en el test {nuevo:.4f} supera al champion ({actual:.4f})"
    return False, f"ROC-AUC en el test {nuevo:.4f} no supera al champion ({actual:.4f})"


def leer_argumentos(argv=None) -> argparse.Namespace:
    """Lee y valida los argumentos de la línea de comandos.

    Args:
        argv: argumentos; si es None se toman de `sys.argv`.

    Returns:
        Los argumentos ya validados. Si alguno es inválido, el programa termina con un mensaje de uso.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=None,
                    help="Parquet de train, ruta local o s3://...; por defecto el de configs/base.yaml")
    ap.add_argument("--test", default=None,
                    help="Parquet de test; por defecto el mismo directorio que --train con test.parquet")
    ap.add_argument("--tracking-uri", default=None,
                    help=f"servidor de MLflow (o variable MLFLOW_TRACKING_URI; si no, {TRACKING_POR_DEFECTO})")
    ap.add_argument("--experimento", default="reingreso_diabetes")
    ap.add_argument("--nombre-modelo", default="reingreso_diabetes_rf",
                    help="prefijo del nombre en el Model Registry; se crean <nombre>_dev y <nombre>_prod")
    ap.add_argument("--intentos", type=int, default=N_INTENTOS,
                    help=f"evaluaciones de la búsqueda con Optuna (por defecto {N_INTENTOS}; el TP usó 60)")
    ap.add_argument("--submuestreo", type=float, default=1.0,
                    help="fracción de los pacientes del train que se usa, mayor que 0 y hasta 1 (por defecto 1: todo)")
    ap.add_argument("--promover", action="store_true",
                    help="deja el modelo nuevo como champion aunque no supere al vigente; sin esta opción solo "
                         "reemplaza al champion si lo supera en el test (y nunca con --submuestreo)")
    ap.add_argument("--challenger", action="store_true",
                    help="no decide quién es el champion: si ya hay uno, deja el modelo nuevo con el alias "
                         "`challenger` para que lo compare el DAG retrain_model (si no hay champion, queda como "
                         "champion)")
    ap.add_argument("--n-jobs", type=int, default=-1,
                    help="núcleos que usa el Random Forest (por defecto -1: todos los de la máquina). Dentro de Docker "
                         "los núcleos los comparten todos los contenedores: el DAG deja libres dos para Airflow")
    args = ap.parse_args(argv)
    if args.promover and args.challenger:
        ap.error("--promover y --challenger se contradicen: uno fuerza el champion y el otro lo deja para el DAG")
    if args.n_jobs == 0 or args.n_jobs < -1:
        ap.error("--n-jobs tiene que ser -1 (todos los núcleos) o un número de núcleos desde 1")
    if args.intentos < 1:
        ap.error("--intentos tiene que ser al menos 1")
    if not 0 < args.submuestreo <= 1:
        ap.error("--submuestreo tiene que ser mayor que 0 y no más de 1")
    return args


def cargar_train(ruta: str, submuestreo: float, objetivo: str, semilla: int) -> pd.DataFrame:
    """Lee el train y, si se pidió, se queda con una fracción de los pacientes.

    Args:
        ruta: ruta local o `s3://` del Parquet de train.
        submuestreo: fracción de pacientes a usar (1 es todo el train).
        objetivo: nombre de la columna objetivo, para informar la tasa de reingresos.
        semilla: semilla del sorteo de pacientes.

    Returns:
        Tabla de train lista para usar.
    """
    train = leer_parquet(ruta)
    log.info("train: %d filas, %.2f %% reingresos", len(train), 100 * train[objetivo].mean())
    if submuestreo < 1:
        train = submuestrear_pacientes(train, submuestreo, semilla)
        log.info("submuestreo %.2f de los pacientes: %d filas, %.2f %% reingresos", submuestreo, len(train),
                 100 * train[objetivo].mean())
    return train


def buscar_hiperparametros(folds: list, id_experimento: str, n_intentos: int, n_arboles: int,  # pylint: disable=too-many-arguments,too-many-positional-arguments
                           semilla: int, n_jobs: int = -1) -> tuple[optuna.Study, dict]:
    """Corre la búsqueda con Optuna; cada intento queda como run anidado del run activo de MLflow.

    Args:
        folds: salida de `preparar_folds`.
        id_experimento: id del experimento de MLflow donde se anidan los runs.
        n_intentos: cantidad de evaluaciones.
        n_arboles: árboles del Random Forest.
        semilla: semilla del muestreador de Optuna y de los modelos.
        n_jobs: núcleos que usa el Random Forest (-1: todos los de la máquina).

    Returns:
        El estudio terminado y un diccionario con el mejor `auc`, su `desvio`, el `pr_auc` medio de esa misma
        combinación y las probabilidades fuera de fold (`oof`). La PR-AUC solo se informa: la elección sigue siendo
        por ROC-AUC.
    """
    mejor = {"auc": -1.0}
    estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=semilla))

    def objetivo_optuna(trial: optuna.Trial) -> float:
        """Evalúa con validación cruzada la combinación que propone Optuna y la registra como run anidado.

        Args:
            trial: intento en curso del estudio de Optuna.

        Returns:
            ROC-AUC medio de los folds, que Optuna intenta maximizar.
        """
        params = sugerir(trial)
        with mlflow.start_run(experiment_id=id_experimento, run_name=f"Trial: {trial.number}", nested=True):
            t0 = time.perf_counter()
            aucs, oof = evaluar(params, folds, n_arboles, semilla, n_jobs)
            pr_aucs = np.array([average_precision_score(f["yva"], oof[f["idx_va"]]) for f in folds])
            mlflow.log_params(params)
            mlflow.log_metrics({"auc_media": aucs.mean(), "auc_desvio": aucs.std(ddof=1),
                                "pr_auc_media": pr_aucs.mean(), "pr_auc_desvio": pr_aucs.std(ddof=1),
                                "segundos": time.perf_counter() - t0})
        log.info("intento %d/%d | AUC %.4f ± %.4f | %s", trial.number + 1, n_intentos, aucs.mean(),
                 aucs.std(ddof=1), params)
        if aucs.mean() > mejor["auc"]:
            mejor.update(auc=float(aucs.mean()), desvio=float(aucs.std(ddof=1)), pr_auc=float(pr_aucs.mean()),
                         oof=oof)
        return float(aucs.mean())

    estudio.optimize(objetivo_optuna, n_trials=n_intentos, callbacks=[callback_campeon])
    return estudio, mejor


def registrar_metricas_cv(estudio: optuna.Study, mejor: dict, y: np.ndarray, umbral: float) -> None:
    """Deja en el run activo la mejor combinación, sus métricas fuera de fold y la curva de calibración.

    Args:
        estudio: estudio de Optuna terminado.
        mejor: resultado de `buscar_hiperparametros`.
        y: reingreso real de cada fila del train.
        umbral: umbral de decisión con que se miden recall y precisión.
    """
    mlflow.log_params({f"mejor_{k}": v for k, v in estudio.best_params.items()})
    mlflow.log_metrics({"best_train_auc": estudio.best_value, "mejor_auc_desvio": mejor["desvio"],
                        "best_train_pr_auc": mejor["pr_auc"], "oof_pr_auc": average_precision_score(y, mejor["oof"]),
                        "oof_recall_umbral": recall_score(y, mejor["oof"] >= umbral),
                        "oof_precision_umbral": precision_score(y, mejor["oof"] >= umbral, zero_division=0)})
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "calibracion_oof.png"
        curva_calibracion(y, mejor["oof"], png)
        mlflow.log_artifact(str(png))


def reentrenar(feat: dict, semilla: int, entradas: pd.DataFrame, y: np.ndarray, n_arboles: int,  # pylint: disable=too-many-arguments,too-many-positional-arguments
               params: dict, n_jobs: int = -1) -> Pipeline:
    """Reentrena con todo el train la mejor combinación y devuelve el pipeline completo.

    El Pipeline junta preprocesador y modelo: quien sirva el modelo recibe las 18 variables (más `patient_nbr`, que el
    preprocesador pide al final solo para agrupar) y no tiene que repetir pasos.

    Args:
        feat: contenido de configs/features.yaml.
        semilla: semilla del preprocesador y del modelo.
        entradas: columnas de entrada del train.
        y: reingreso real de cada fila.
        n_arboles: árboles del Random Forest.
        params: mejor combinación de hiperparámetros.
        n_jobs: núcleos que usa el Random Forest (-1: todos los de la máquina).

    Returns:
        Pipeline ajustado con el preprocesador y el Random Forest.
    """
    prep = construir_preprocesador(feat, semilla)
    matriz = prep.fit_transform(entradas, y)
    rf = RandomForestClassifier(n_estimators=n_arboles, n_jobs=n_jobs, random_state=semilla, **params).fit(matriz, y)
    return Pipeline([("prep", prep), ("rf", rf)])


def medir_en_test(modelo: Pipeline, ruta_test: str, feat: dict, objetivo: str, umbral: float) -> dict | None:
    """Mide el modelo en el test y registra las métricas. El test solo se informa: no participa en la elección.

    Args:
        modelo: pipeline ya entrenado.
        ruta_test: ruta local o `s3://` del Parquet de test.
        feat: contenido de configs/features.yaml.
        objetivo: nombre de la columna objetivo.
        umbral: umbral de decisión.

    Returns:
        Las métricas del test, o None si no se pudo leer o medir (el error queda en el log y la versión registrada
        lleva `test_evaluado=False`).
    """
    try:
        test = leer_parquet(ruta_test)
        probas = modelo.predict_proba(test[columnas_entrada(feat)])[:, 1]
        y_test = test[objetivo].to_numpy()
        metricas = {"test_roc_auc": roc_auc_score(y_test, probas),
                    "test_pr_auc": average_precision_score(y_test, probas),
                    "test_f1_umbral": f1_score(y_test, probas >= umbral),
                    "test_recall_umbral": recall_score(y_test, probas >= umbral),
                    "test_precision_umbral": precision_score(y_test, probas >= umbral, zero_division=0)}
    except (OSError, KeyError, ValueError) as error:  # sin test no hay comparación, pero el modelo se registra igual
        log.error("NO se pudo evaluar en el test (%s): %s. El modelo se registra con test_evaluado=False; si ya "
                  "había un champion, no lo reemplaza.", ruta_test, error)
        return None
    mlflow.log_metrics(metricas)
    return metricas


def resultado_del_registro(promover: bool, como_challenger: bool) -> str:
    """Frase para el log: qué alias recibió la versión registrada.

    Args:
        promover: True si quedó como champion.
        como_challenger: True si quedó como challenger.

    Returns:
        Texto breve con el alias o con la aclaración de que el champion no cambió.
    """
    if promover:
        return "con alias champion"
    return "con alias challenger" if como_challenger else "registrado SIN cambiar el champion"


def registrar_modelo(modelo: Pipeline, entradas: pd.DataFrame, estudio: optuna.Study, args: argparse.Namespace,  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
                     umbral: float, metricas_test: dict | None) -> str:
    """Registra el modelo como `<nombre>_dev` y `<nombre>_prod`, y decide si queda como champion.

    Args:
        modelo: pipeline entrenado.
        entradas: columnas de entrada del train (de ahí sale la muestra de la firma).
        estudio: estudio de Optuna terminado.
        args: argumentos de la corrida.
        umbral: umbral de decisión, que queda como etiqueta de la versión.
        metricas_test: métricas del test, o None si no se pudieron medir.

    Returns:
        Un texto con lo que pasó, listo para el log.
    """
    # cloudpickle porque el preprocesador usa clases propias (Winsorizador, etc.) que skops no admite.
    # Cargar el modelo exige tener el paquete del proyecto instalado y confiar en el servidor de MLflow.
    muestra = entradas.head(100)
    info = mlflow.sklearn.log_model(name="model", sk_model=modelo,
                                    signature=infer_signature(muestra, modelo.predict(muestra)),
                                    serialization_format="cloudpickle",
                                    registered_model_name=f"{args.nombre_modelo}_dev")
    metricas_test = metricas_test or {}
    cliente, nombre_prod = MlflowClient(), f"{args.nombre_modelo}_prod"
    tags_champion = tags_del_champion(cliente, nombre_prod)
    como_challenger = args.challenger and tags_champion is not None
    if como_challenger:
        promover, motivo = False, "queda como challenger: lo compara el DAG retrain_model con el champion vigente"
    else:
        promover, motivo = decidir_promocion(tags_champion, metricas_test.get("test_roc_auc"), args.submuestreo,
                                             args.promover)
    tags = {k: str(v) for k, v in {**modelo[-1].get_params(), "model": "RandomForestClassifier",
                                   "umbral": round(umbral, 4), "best_train_auc": round(estudio.best_value, 4),
                                   "submuestreo": args.submuestreo, "test_evaluado": bool(metricas_test),
                                   "promovido": promover, "motivo_promocion": motivo,
                                   **{k: round(v, 4) for k, v in metricas_test.items()}}.items()}
    version = promover_a_prod(cliente, nombre_prod, info.model_uri, info.run_id, tags,
                              con_alias=promover or como_challenger,
                              alias="challenger" if como_challenger else "champion")
    mlflow.set_tags({"promovido": str(promover), "motivo_promocion": motivo, "test_evaluado": str(bool(metricas_test))})
    return f"modelo {nombre_prod} v{version} {resultado_del_registro(promover, como_challenger)} | {motivo}"


def main(argv=None) -> None:  # pylint: disable=too-many-locals
    """Busca los hiperparámetros del Random Forest con Optuna, registra cada intento y deja el mejor modelo registrado.

    Args:
        argv: argumentos de la línea de comandos; si es None se toman de `sys.argv`.
    """
    args = leer_argumentos(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.ERROR)

    base, feat, modelo_cfg = config.cargar("base"), config.cargar("features"), config.cargar("model")
    semilla, objetivo = base["seed"], base["objetivo"]["columna"]
    umbral = float(modelo_cfg["umbrales"]["Random Forest"])
    n_arboles = modelo_cfg["modelos"]["Random Forest"]["n_estimators"]  # 300, como en la notebook

    ruta_train = args.train or str(config.ruta(base, "datos_procesados") / "train.parquet")
    ruta_test = args.test or ruta_train.replace("train.parquet", "test.parquet")
    train = cargar_train(ruta_train, args.submuestreo, objetivo, semilla)

    uri = args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or TRACKING_POR_DEFECTO
    mlflow.set_tracking_uri(uri)
    id_experimento = obtener_o_crear_experimento(args.experimento)
    log.info("MLflow: %s | experimento %s (id %s)", uri, args.experimento, id_experimento)

    folds = preparar_folds(train, objetivo, feat, semilla, N_FOLDS)
    entradas, y = train[columnas_entrada(feat)], train[objetivo].to_numpy()

    nombre_padre = "best_hyperparam_" + datetime.datetime.today().strftime("%Y/%m/%d-%H:%M:%S")
    with mlflow.start_run(experiment_id=id_experimento, run_name=nombre_padre) as padre:
        mlflow.log_params({"n_intentos": args.intentos, "n_arboles": n_arboles, "submuestreo": args.submuestreo,
                           "n_folds": N_FOLDS, "semilla": semilla, "filas_train": len(train), "umbral": umbral,
                           "n_jobs": args.n_jobs})
        mlflow.set_tags({"project": "Readmision Diabetes", "optimizer_engine": "optuna",
                         "model_family": "sklearn", "feature_set_version": 1})

        estudio, mejor = buscar_hiperparametros(folds, id_experimento, args.intentos, n_arboles, semilla,
                                              args.n_jobs)
        registrar_metricas_cv(estudio, mejor, y, umbral)
        modelo = reentrenar(feat, semilla, entradas, y, n_arboles, estudio.best_params, args.n_jobs)
        metricas_test = medir_en_test(modelo, ruta_test, feat, objetivo, umbral)
        resultado = registrar_modelo(modelo, entradas, estudio, args, umbral, metricas_test)
        log.info("%s | AUC fuera de fold %.4f | run %s", resultado, estudio.best_value, padre.info.run_id)


if __name__ == "__main__":
    main()
