"""Reentrenamiento champion/challenger con MLflow (lógica del DAG `retrain_model`).

Sigue el esquema de `retrain_the_model.py` de la cátedra (rama example_implementation). El modelo que se sirve
se entrena y se promueve en Airflow (DAG `retrain_model`), con estos pasos:

    (búsqueda)  `hyperparam_search.py --challenger` busca los hiperparámetros del Random Forest y lo registra con el
                alias `challenger` (si todavía no hay champion, queda como champion).
    entrenar    Entrena la regresión logística con el train, la mide en el test, la registra como `<nombre>_dev` y le
                agrega una versión a `<nombre>_prod` con el alias `challenger_logistica`.
    verificar   Comprueba que el train y el test del ETL existen en MinIO y traen las columnas del modelo.
    comparar    Mide en el mismo test al champion, a los challengers que haya (Random Forest y regresión logística) y
                a la regla basal (la heurística del TP) y decide quién gana, sin cambiar ningún alias. Devuelve la
                decisión.
    promover    Aplica esa decisión: el mejor challenger pasa a `champion` solo si supera al champion vigente **y** a
                la heurística; si no, se le quita el alias. En un empate se mantiene el champion.
    evaluar     Comparar y promover juntas (la usa `--etapa todo`).

Los dos modelos corren contra la heurística: es el piso. Un modelo que no le gana a una regla de una sola variable
no tiene motivo para estar en producción. La regla basal nunca se promueve. Los hiperparámetros y el umbral de la
regresión logística son los del notebook 03 (configs/model.yaml).

El test se usa solo para decidir entre los modelos ya entrenados; ninguno se ajusta con él. Lo medido (también la
regla basal, como `test_roc_auc_heuristica`) queda anotado en el run del mejor challenger.

Una tercera etapa, `semillas`, repite la comparación con las semillas 42 a 45 (como el TP de Aprendizaje de Máquina)
y registra en MLflow la media y el desvío de cada modelo, sin cambiar ningún alias. Sirve para ver si la
diferencia entre champion y challenger es mayor que la variación que cada uno tiene por azar.

Ejemplos:
    python experiments/retrain_challenger.py                      # entrenar y evaluar
    python experiments/retrain_challenger.py --etapa verificar
    python experiments/retrain_challenger.py --etapa comparar     # devuelve la decisión
    python experiments/retrain_challenger.py --etapa promover --decision '...'
    python experiments/retrain_challenger.py --etapa semillas     # comparación con semillas 42 a 45
    python experiments/retrain_challenger.py --etapa entrenar
    python experiments/retrain_challenger.py --etapa evaluar --metrica f1

Variables de entorno: las mismas que `hyperparam_search.py` (credenciales de MinIO y servidor de MLflow).
Requiere que `hyperparam_search.py` haya dejado un `champion` en `<nombre>_prod`.
"""
import argparse
import datetime
import json
import logging
import os
import sys
import warnings
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# pylint: disable=wrong-import-position
from hyperparam_search import TRACKING_POR_DEFECTO, leer_parquet, obtener_o_crear_experimento
from readmission import config
from readmission.baseline import ReglaBasal
from readmission.preprocess import columnas_entrada, construir_preprocesador

log = logging.getLogger("retrain_challenger")

ALIAS_RF = "challenger"  # el Random Forest que deja `hyperparam_search.py --challenger`
ALIAS_LOGISTICA = "challenger_logistica"  # la regresión logística de la etapa `entrenar`
METRICAS = {"roc_auc": "roc_auc", "f1": "f1_umbral"}  # opción de --metrica -> clave en las métricas medidas


def fabricar_challenger(modelo_cfg: dict, feat: dict, semilla: int) -> Pipeline:
    """Arma la regresión logística challenger, con un preprocesador propio sin ajustar.

    Args:
        modelo_cfg: contenido de configs/model.yaml.
        feat: contenido de configs/features.yaml.
        semilla: semilla del preprocesador y de la regresión logística.

    Returns:
        Pipeline (preprocesador + regresión logística) listo para `fit`.
    """
    p = modelo_cfg["modelos"]["Regresión logística"]
    # random_state fijo: el solver saga recorre las filas en orden aleatorio, y sin semilla cada corrida termina en
    # coeficientes apenas distintos (del orden de 1e-5). Con ella el resultado es idéntico en todas las corridas.
    lr = LogisticRegression(C=p["C"], l1_ratio=p["l1_ratio"], solver="saga" if p["l1_ratio"] == 1.0 else "lbfgs",
                            max_iter=3000, random_state=semilla)
    return Pipeline([("prep", construir_preprocesador(feat, semilla)), ("lr", lr)])


def medir(modelo: Pipeline, test: pd.DataFrame, objetivo: str, feat: dict, umbral: float) -> dict:
    """ROC-AUC y F1 (al umbral del modelo) en el test.

    Args:
        modelo: Pipeline que recibe las columnas de entrada y devuelve probabilidades.
        test: tabla de test.
        objetivo: nombre de la columna objetivo.
        feat: contenido de configs/features.yaml.
        umbral: umbral de decisión de ese modelo.

    Returns:
        Diccionario con `roc_auc` y `f1_umbral`.
    """
    prob = modelo.predict_proba(test[columnas_entrada(feat)])[:, 1]
    y = test[objetivo].to_numpy()
    return {"roc_auc": float(roc_auc_score(y, prob)), "f1_umbral": float(f1_score(y, prob >= umbral))}


def medir_basal(train: pd.DataFrame, test: pd.DataFrame, objetivo: str, feat: dict) -> dict | None:
    """Mide la regla basal de una variable en el test, como piso de referencia (no compite por el alias).

    La regla se ajusta con el train. Su ROC-AUC usa el nivel de la variable como puntaje; su F1 usa la predicción
    de la propia regla (no tiene umbral de probabilidad).

    Args:
        train: tabla de train, para ajustar la regla.
        test: tabla de test.
        objetivo: nombre de la columna objetivo.
        feat: contenido de configs/features.yaml; la sección `basal` indica variable y niveles.

    Returns:
        Diccionario con `roc_auc` y `f1_umbral`, o None si la configuración no define la regla basal.
    """
    if "basal" not in feat:
        log.warning("configs/features.yaml no tiene la sección `basal`: no se registra la referencia")
        return None
    regla = ReglaBasal(feat["basal"]["variable"], feat["basal"]["niveles"]).fit(train, train[objetivo].to_numpy())
    y = test[objetivo].to_numpy()
    return {"roc_auc": float(roc_auc_score(y, regla.puntaje(test))),
            "f1_umbral": float(f1_score(y, regla.predict(test)))}


def version_por_alias(cliente: MlflowClient, nombre: str, alias: str):
    """Devuelve la versión del modelo con ese alias, o None si el alias no existe."""
    try:
        return cliente.get_model_version_by_alias(nombre, alias)
    except MlflowException:
        return None


def etapa_verificar(args, base: dict, feat: dict) -> None:
    """Comprueba que el train y el test del ETL existen en MinIO y traen las columnas que usa el modelo.

    Es lo primero que hace el DAG: si faltan los datos, corta con un mensaje claro antes de gastar minutos en entrenar.

    Raises:
        SystemExit: si no se puede leer un archivo, está vacío o le faltan columnas.
    """
    objetivo = base["objetivo"]["columna"]
    esperadas = list(columnas_entrada(feat)) + [objetivo]
    for nombre, ruta in (("train", args.ruta_train), ("test", args.ruta_test)):
        try:
            datos = leer_parquet(ruta)
        except Exception as error:  # pylint: disable=broad-exception-caught  # awswrangler lanza varias clases de error
            raise SystemExit(f"No se pudo leer el {nombre} en {ruta} ({error}): "
                             "correr antes el DAG etl_diabetes") from error
        faltan = [c for c in esperadas if c not in datos.columns]
        if datos.empty or faltan:
            motivo = "está vacío" if datos.empty else f"faltan las columnas {faltan}"
            raise SystemExit(f"El {nombre} en {ruta} no sirve: {motivo}")
        log.info("%s verificado: %d filas, %d columnas | %s", nombre, len(datos), len(datos.columns), ruta)


def etapa_entrenar(args, base: dict, feat: dict, modelo_cfg: dict) -> None:  # pylint: disable=too-many-locals
    """Entrena la regresión logística, la registra en `_dev` y la suma a `_prod` (alias `challenger_logistica`)."""
    semilla, objetivo = base["seed"], base["objetivo"]["columna"]
    umbral = float(modelo_cfg["umbrales"]["Regresión logística"])
    cliente, nombre_prod = MlflowClient(), f"{args.nombre_modelo}_prod"
    if version_por_alias(cliente, nombre_prod, "champion") is None:
        raise SystemExit(f"No hay champion en {nombre_prod}: correr antes experiments/hyperparam_search.py")

    train, test = leer_parquet(args.ruta_train), leer_parquet(args.ruta_test)
    entradas, y = train[columnas_entrada(feat)], train[objetivo].to_numpy()
    challenger = fabricar_challenger(modelo_cfg, feat, semilla).fit(entradas, y)
    metricas = medir(challenger, test, objetivo, feat, umbral)

    id_experimento = obtener_o_crear_experimento(args.experimento)
    nombre_run = "Challenger_run_" + datetime.datetime.today().strftime("%Y/%m/%d-%H:%M:%S")
    with mlflow.start_run(run_name=nombre_run, experiment_id=id_experimento,
                          tags={"experiment": "challenger models", "dataset": "Readmision Diabetes"}):
        params = {k: v for k, v in challenger[-1].get_params().items() if k in ("C", "l1_ratio", "solver", "max_iter")}
        mlflow.log_params({**params, "model": "LogisticRegression", "umbral": umbral, "filas_train": len(train)})
        mlflow.log_metrics({f"test_{k}": v for k, v in metricas.items()})
        muestra = entradas.head(100)
        info = mlflow.sklearn.log_model(name="model", sk_model=challenger,
                                        signature=infer_signature(muestra, challenger.predict(muestra)),
                                        serialization_format="cloudpickle",
                                        registered_model_name=f"{args.nombre_modelo}_dev")

    tags = {k: str(v) for k, v in {**params, "model": "LogisticRegression", "umbral": umbral,
                                   **{f"test_{k}": round(v, 4) for k, v in metricas.items()}}.items()}
    version = cliente.create_model_version(name=nombre_prod, source=info.model_uri, run_id=info.run_id, tags=tags)
    cliente.set_registered_model_alias(nombre_prod, ALIAS_LOGISTICA, version.version)
    log.info("challenger (regresión logística) v%s registrado en %s | ROC-AUC test %.4f | F1 test %.4f",
             version.version, nombre_prod, metricas["roc_auc"], metricas["f1_umbral"])


def etapa_comparar(args, base: dict, feat: dict) -> dict:  # pylint: disable=too-many-locals
    """Mide champion, challengers y heurística en el mismo test y decide quién gana, sin cambiar ningún alias.

    Los challengers son los que estén registrados: el Random Forest (`challenger`) y la regresión logística
    (`challenger_logistica`). El mejor de ellos gana solo si supera al champion vigente **y** a la regla basal (la
    heurística): un modelo que no le gana a la heurística no tiene motivo para estar en producción. Si empata con el
    champion se mantiene el champion. La regla basal nunca se promueve. Lo medido queda anotado en el run del mejor
    challenger.

    Returns:
        La decisión, apta para JSON (la etapa `promover` la recibe tal cual): `ganador` ("Champion" o el alias del
        challenger que gana), `promover`, `version` (del challenger elegido), `desafiantes` (alias registrados),
        `supera_heuristica` y `resumen`.
    """
    objetivo = base["objetivo"]["columna"]
    cliente, nombre_prod = MlflowClient(), f"{args.nombre_modelo}_prod"
    champion = version_por_alias(cliente, nombre_prod, "champion")
    desafiantes = {alias: v for alias in (ALIAS_RF, ALIAS_LOGISTICA)
                   if (v := version_por_alias(cliente, nombre_prod, alias))}
    if champion is None:
        raise SystemExit(f"No hay champion en {nombre_prod}: correr antes experiments/hyperparam_search.py")

    test = leer_parquet(args.ruta_test)
    clave = METRICAS[args.metrica]
    basal = medir_basal(leer_parquet(args.ruta_train), test, objetivo, feat)
    medidas = {}
    for rol, version in {"champion": champion, **desafiantes}.items():
        modelo = mlflow.sklearn.load_model(f"models:/{nombre_prod}/{version.version}")
        medidas[rol] = medir(modelo, test, objetivo, feat, float(version.tags["umbral"]))
    if basal:
        medidas["heuristica"] = basal

    if basal and medidas["champion"][clave] <= basal[clave]:
        log.warning("el champion v%s (%s %.4f) NO supera a la heurística (%.4f): conviene revisarlo", champion.version,
                    args.metrica, medidas["champion"][clave], basal[clave])
    if not desafiantes:
        # Primer entrenamiento: la búsqueda dejó el modelo como champion y no hay contra quién compararlo.
        log.info("%s no tiene challengers: el champion v%s es el primer modelo y no hay nada que comparar", nombre_prod,
                 champion.version)
        return {"ganador": "Champion", "promover": False, "version": None, "desafiantes": [],
                "supera_heuristica": True, "resumen": "sin challengers"}

    mejor = max(desafiantes, key=lambda rol: medidas[rol][clave])
    gana = medidas[mejor][clave] > medidas["champion"][clave]  # empate: se mantiene el champion
    supera_heuristica = basal is None or medidas[mejor][clave] > basal[clave]
    promover = gana and supera_heuristica

    id_experimento = obtener_o_crear_experimento(args.experimento)
    with mlflow.start_run(run_id=desafiantes[mejor].run_id, experiment_id=id_experimento):
        mlflow.log_metrics({f"test_{k}_{rol}": v for rol, m in medidas.items() for k, v in m.items()})
        mlflow.log_param("Winner", mejor if promover else "Champion")
        mlflow.log_param("metrica_decision", args.metrica)
        mlflow.log_param("supera_heuristica", supera_heuristica)

    resumen = " | ".join(f"{rol} {m[clave]:.4f}" for rol, m in medidas.items())
    ganador = mejor if promover else "Champion"
    log.info("%s de decisión | %s | gana %s%s", args.metrica, resumen, ganador,
             "" if supera_heuristica else " (el mejor challenger no supera a la heurística)")
    return {"ganador": ganador, "promover": promover, "version": str(desafiantes[mejor].version),
            "desafiantes": list(desafiantes), "supera_heuristica": bool(supera_heuristica), "resumen": resumen}


def etapa_promover(args, decision: dict) -> str:
    """Aplica la decisión de `etapa_comparar`: si el challenger ganó pasa a `champion`; quita los alias de challenger.

    Antes de mover el alias comprueba que el challenger elegido siga siendo el que tiene ese alias: si alguien lo
    cambió entre la comparación y la promoción, no promueve y falla.

    Args:
        args: argumentos de la línea de comandos (usa `nombre_modelo`).
        decision: diccionario que devolvió `etapa_comparar`.

    Returns:
        Nombre del ganador: el alias del challenger que pasó a champion, o "Champion" si se mantuvo.
    """
    cliente, nombre_prod = MlflowClient(), f"{args.nombre_modelo}_prod"
    if decision["promover"]:
        elegido = version_por_alias(cliente, nombre_prod, decision["ganador"])
        if elegido is None or str(elegido.version) != decision["version"]:
            raise SystemExit(f"El alias {decision['ganador']} ya no apunta a la v{decision['version']}: "
                             "no se promueve; volver a correr la comparación")
        cliente.delete_registered_model_alias(nombre_prod, "champion")
        cliente.set_registered_model_alias(nombre_prod, "champion", decision["version"])
        log.info("%s v%s pasa a champion", decision["ganador"], decision["version"])
    for alias in decision["desafiantes"]:
        cliente.delete_registered_model_alias(nombre_prod, alias)
    if not decision["promover"]:
        log.info("el champion se mantiene (%s)", decision["resumen"])
    return decision["ganador"]


def etapa_evaluar(args, base: dict, feat: dict) -> str:
    """Compara y promueve en un solo paso (lo que hacían juntas las dos etapas del DAG antes de separarlas)."""
    return etapa_promover(args, etapa_comparar(args, base, feat))


def etapa_semillas(args, base: dict, feat: dict, modelo_cfg: dict) -> None:  # pylint: disable=too-many-locals
    """Repite la comparación champion vs challenger con varias semillas y registra la media y el desvío.

    En cada semilla se reentrena cada modelo desde cero con el train completo (la semilla cambia el azar del
    modelo y las particiones internas del target encoding) y se mide en el test. La comparación es de solo
    lectura: no cambia ningún alias. Sirve para saber si la diferencia entre los dos modelos es mayor que lo que
    varía cada uno por azar.

    Los modelos son los del registro: el estimador del `champion` y el del `challenger` (si no hay challenger, la
    regresión logística de configs/model.yaml). Se reconstruyen con la configuración del registro y no con sus
    pesos, porque la semilla obliga a volver a entrenarlos.
    """
    objetivo = base["objetivo"]["columna"]
    cliente, nombre_prod = MlflowClient(), f"{args.nombre_modelo}_prod"
    champion = version_por_alias(cliente, nombre_prod, "champion")
    if champion is None:
        raise SystemExit(f"No hay champion en {nombre_prod}: correr antes experiments/hyperparam_search.py")
    challenger = version_por_alias(cliente, nombre_prod, ALIAS_LOGISTICA)

    estimadores = {"champion": clone(mlflow.sklearn.load_model(f"models:/{nombre_prod}@champion")[-1])}
    umbrales = {"champion": float(champion.tags["umbral"])}
    if challenger is not None:
        estimadores["challenger"] = clone(mlflow.sklearn.load_model(f"models:/{nombre_prod}@{ALIAS_LOGISTICA}")[-1])
        umbrales["challenger"] = float(challenger.tags["umbral"])
    else:
        estimadores["challenger"] = fabricar_challenger(modelo_cfg, feat, args.semillas[0])[-1]
        umbrales["challenger"] = float(modelo_cfg["umbrales"]["Regresión logística"])

    train, test = leer_parquet(args.ruta_train), leer_parquet(args.ruta_test)
    entradas, y = train[columnas_entrada(feat)], train[objetivo].to_numpy()
    medidas = {rol: [] for rol in estimadores}
    for semilla in args.semillas:
        for rol, estimador in estimadores.items():
            est = clone(estimador)
            if "random_state" in est.get_params():
                est.set_params(random_state=semilla)
            modelo = Pipeline([("prep", construir_preprocesador(feat, semilla)), ("modelo", est)]).fit(entradas, y)
            medidas[rol].append(medir(modelo, test, objetivo, feat, umbrales[rol]))
            log.info("semilla %d | %s (%s) | ROC-AUC %.4f | F1 %.4f", semilla, rol, type(est).__name__,
                     medidas[rol][-1]["roc_auc"], medidas[rol][-1]["f1_umbral"])
    basal = medir_basal(train, test, objetivo, feat)  # no tiene azar: se mide una vez

    id_experimento = obtener_o_crear_experimento(args.experimento)
    nombre_run = "Semillas_" + datetime.datetime.today().strftime("%Y/%m/%d-%H:%M:%S")
    with mlflow.start_run(run_name=nombre_run, experiment_id=id_experimento,
                          tags={"experiment": "comparacion por semillas", "dataset": "Readmision Diabetes"}):
        mlflow.log_params({"semillas": ",".join(map(str, args.semillas)),
                           "champion_version": champion.version,
                           "challenger_version": challenger.version if challenger is not None else "config",
                           **{f"modelo_{rol}": type(e).__name__ for rol, e in estimadores.items()}})
        for rol, lista in medidas.items():
            for semilla, m in zip(args.semillas, lista):
                mlflow.log_metrics({f"test_{k}_{rol}_por_semilla": v for k, v in m.items()}, step=semilla)
            for k in ("roc_auc", "f1_umbral"):
                valores = np.array([m[k] for m in lista])
                mlflow.log_metrics({f"semillas_{k}_media_{rol}": valores.mean(),
                                    f"semillas_{k}_desvio_{rol}": valores.std(ddof=1) if len(valores) > 1 else 0.0})
        dif = np.array([c["roc_auc"] - r["roc_auc"] for r, c in zip(medidas["champion"], medidas["challenger"])])
        mlflow.log_metrics({"semillas_roc_auc_dif_media_challenger_menos_champion": dif.mean(),
                            "semillas_challenger_gana_roc_auc": int((dif > 0).sum())})
        if basal:
            mlflow.log_metrics({f"semillas_{k}_basal": v for k, v in basal.items()})

    for rol, lista in medidas.items():
        v = np.array([m["roc_auc"] for m in lista])
        log.info("ROC-AUC %-10s media %.4f ± %.4f (%d semillas)", rol, v.mean(),
                 v.std(ddof=1) if len(v) > 1 else 0.0, len(v))
    log.info("el challenger gana en %d de %d semillas (diferencia media %+.4f)", int((dif > 0).sum()), len(dif),
             dif.mean())
    if basal:
        log.info("referencia (regla basal): ROC-AUC %.4f", basal["roc_auc"])


def main(argv=None) -> dict | None:
    """Ejecuta la etapa pedida del reentrenamiento.

    Etapas: `verificar`, `entrenar`, `comparar`, `promover`, `evaluar` (comparar y promover juntas), `todo` (entrenar y
    evaluar) y `semillas`. El DAG usa las separadas: `comparar` devuelve la decisión y `promover` la recibe con
    `--decision`.

    Args:
        argv: argumentos de la línea de comandos; si es None se toman de `sys.argv`.

    Returns:
        La decisión (diccionario apto para JSON) si la etapa es `comparar`; en las demás, None.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etapa", choices=["verificar", "entrenar", "comparar", "promover", "evaluar", "todo", "semillas"],
                    default="todo",
                    help="`todo` = entrenar + evaluar; `evaluar` = comparar + promover; `semillas` repite la "
                         "comparación con varias semillas")
    ap.add_argument("--decision", default=None,
                    help="decisión en JSON que devolvió la etapa `comparar` (obligatoria con --etapa promover)")
    ap.add_argument("--semillas", type=int, nargs="+", default=[42, 43, 44, 45],
                    help="semillas de la etapa `semillas` (por defecto 42 a 45, como en el TP de Aprendizaje de "
                         "Máquina)")
    ap.add_argument("--metrica", choices=list(METRICAS), default="roc_auc",
                    help="métrica con la que se decide el ganador (F1 al umbral de cada modelo)")
    ap.add_argument("--train", default=None, help="Parquet de train, ruta local o s3://...")
    ap.add_argument("--test", default=None, help="Parquet de test; por defecto el mismo directorio que --train")
    ap.add_argument("--tracking-uri", default=None,
                    help=f"servidor de MLflow (o variable MLFLOW_TRACKING_URI; si no, {TRACKING_POR_DEFECTO})")
    ap.add_argument("--experimento", default="reingreso_diabetes")
    ap.add_argument("--nombre-modelo", default="reingreso_diabetes_rf",
                    help="prefijo del registro; debe ser el mismo que usó hyperparam_search.py")
    args = ap.parse_args(argv)
    if args.etapa == "promover" and not args.decision:
        ap.error("--etapa promover necesita --decision (el JSON que devuelve --etapa comparar)")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    warnings.filterwarnings("ignore")

    base, feat, modelo_cfg = config.cargar("base"), config.cargar("features"), config.cargar("model")
    args.ruta_train = args.train or str(config.ruta(base, "datos_procesados") / "train.parquet")
    args.ruta_test = args.test or args.ruta_train.replace("train.parquet", "test.parquet")

    mlflow.set_tracking_uri(args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or TRACKING_POR_DEFECTO)
    decision = None
    if args.etapa == "verificar":
        etapa_verificar(args, base, feat)
    if args.etapa in ("entrenar", "todo"):
        etapa_entrenar(args, base, feat, modelo_cfg)
    if args.etapa in ("evaluar", "todo"):
        etapa_evaluar(args, base, feat)
    if args.etapa == "comparar":
        decision = etapa_comparar(args, base, feat)
    if args.etapa == "promover":
        etapa_promover(args, json.loads(args.decision))
    if args.etapa == "semillas":
        etapa_semillas(args, base, feat, modelo_cfg)
    return decision


if __name__ == "__main__":
    main()
