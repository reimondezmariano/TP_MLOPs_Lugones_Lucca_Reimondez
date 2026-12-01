"""Prepara los archivos de la predicción por lotes a partir del champion del registro de MLflow.

Genera en `batch/salida/` (no se versiona):

    * `batch_x.csv`: las 18 variables de los encuentros a predecir (el conjunto de prueba del ETL, que baja de
      `s3://data/processed/test.parquet`; con `--datos` se indica un parquet local), sin identificadores ni la variable
      objetivo.
    * `batch_y.csv`: la variable objetivo de esos encuentros (no la usa el flujo).
    * `model.pkl`: el `champion` del registro (`<nombre>_prod@champion`), serializado con cloudpickle, que es como lo
      guarda MLflow.
    * `umbral.txt`: el umbral de decisión de esa versión del champion.

Con `--subir` además sube esos cuatro archivos al bucket `batch` de MinIO (`data/batch_x.csv`,
`data/batch_y.csv`, `artifact/model.pkl` y `artifact/umbral.txt`), que es de donde los lee el flujo de Metaflow.

Ejemplos (con el stack levantado):
    export AWS_ACCESS_KEY_ID=minio AWS_SECRET_ACCESS_KEY=minio123 MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
    python batch/exportar_champion.py            # solo genera los archivos
    python batch/exportar_champion.py --subir    # además los sube al bucket `batch`
"""
import argparse
import io
import os
import sys
from pathlib import Path

import boto3
import cloudpickle
import mlflow
import pandas as pd
from botocore.exceptions import ClientError, NoCredentialsError
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from readmission import config  # noqa: E402  # pylint: disable=wrong-import-position
from readmission.preprocess import columnas_entrada  # noqa: E402  # pylint: disable=wrong-import-position

DESTINO = Path(__file__).resolve().parent / "salida"
OBJETIVO = "readmitted_temprano"
CLAVE_TEST = "processed/test.parquet"


def subir_al_bucket(bucket: str, endpoint: str) -> None:
    """Sube los cuatro archivos de `batch/salida/` al bucket de MinIO, .

    Las credenciales salen de las variables de entorno `AWS_ACCESS_KEY_ID` y `AWS_SECRET_ACCESS_KEY`.

    Args:
        bucket: nombre del bucket (`batch`).
        endpoint: dirección de MinIO, por ejemplo `http://localhost:9000`.
    """
    claves = {"batch_x.csv": "data/batch_x.csv", "batch_y.csv": "data/batch_y.csv",
              "model.pkl": "artifact/model.pkl", "umbral.txt": "artifact/umbral.txt"}
    s3 = boto3.client("s3", endpoint_url=endpoint)
    try:
        for archivo, clave in claves.items():
            s3.upload_file(str(DESTINO / archivo), bucket, clave)
            print(f"subido s3://{bucket}/{clave}")
    except NoCredentialsError as error:
        raise SystemExit("Faltan las credenciales de MinIO: exportar AWS_ACCESS_KEY_ID y "
                         "AWS_SECRET_ACCESS_KEY.") from error


def leer_encuentros(ruta, endpoint: str) -> pd.DataFrame:
    """Lee los encuentros a predecir: del archivo indicado o, por defecto, del test que dejó el ETL en MinIO.

    Args:
        ruta: parquet local, o `None` para bajar `s3://data/processed/test.parquet` (el bucket se cambia con
            `DATA_BUCKET_NAME`).
        endpoint: dirección de MinIO, por ejemplo `http://localhost:9000`.

    Returns:
        DataFrame con el conjunto de prueba del ETL.
    """
    if ruta:
        return pd.read_parquet(ruta)
    bucket = os.environ.get("DATA_BUCKET_NAME", "data")
    try:
        objeto = boto3.client("s3", endpoint_url=endpoint).get_object(Bucket=bucket, Key=CLAVE_TEST)
    except NoCredentialsError as error:
        raise SystemExit("Faltan las credenciales de MinIO: exportar AWS_ACCESS_KEY_ID y "
                         "AWS_SECRET_ACCESS_KEY.") from error
    except ClientError as error:
        raise SystemExit(f"No se pudo leer s3://{bucket}/{CLAVE_TEST} ({error}): correr antes el DAG etl_diabetes "
                         "o indicar un parquet con --datos.") from error
    return pd.read_parquet(io.BytesIO(objeto["Body"].read()))


def main(argv=None) -> None:
    """Escribe en `batch/salida/` los datos, el modelo y el umbral.

    Args:
        argv: argumentos de la línea de comandos (por defecto, `sys.argv`).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datos", default=None,
                        help="Parquet local con los encuentros a predecir. Por defecto se baja el test del ETL desde "
                             "s3://data/processed/test.parquet.")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    parser.add_argument("--nombre-modelo", default="reingreso_diabetes_rf",
                        help="Prefijo del registro: se usa `<nombre>_prod`.")
    parser.add_argument("--subir", action="store_true",
                        help="Además de generar los archivos, subirlos al bucket de MinIO.")
    parser.add_argument("--bucket", default=os.environ.get("BATCH_BUCKET_NAME", "batch"),
                        help="Bucket de MinIO para --subir.")
    parser.add_argument("--endpoint", default=os.environ.get("AWS_ENDPOINT_URL_S3", "http://localhost:9000"),
                        help="Dirección de MinIO para --subir.")
    args = parser.parse_args(argv)

    mlflow.set_tracking_uri(args.tracking_uri)
    nombre_prod = f"{args.nombre_modelo}_prod"
    try:
        version = MlflowClient().get_model_version_by_alias(nombre_prod, "champion")
    except MlflowException as error:
        raise SystemExit(f"No hay champion en {nombre_prod}: correr antes experiments/hyperparam_search.py "
                         "o experiments/compare_models.py --registrar") from error
    modelo = mlflow.sklearn.load_model(f"models:/{nombre_prod}@champion")

    datos = leer_encuentros(args.datos, args.endpoint)
    variables = [c for c in columnas_entrada(config.cargar("features")) if c != "patient_nbr"]
    DESTINO.mkdir(parents=True, exist_ok=True)
    datos[variables].to_csv(DESTINO / "batch_x.csv", index=False)
    datos[[OBJETIVO]].to_csv(DESTINO / "batch_y.csv", index=False)
    with open(DESTINO / "model.pkl", "wb") as archivo:
        cloudpickle.dump(modelo, archivo)
    (DESTINO / "umbral.txt").write_text(version.tags["umbral"])
    print(f"champion {nombre_prod} v{version.version} (umbral {version.tags['umbral']}) y {len(datos)} encuentros "
          f"escritos en {DESTINO}")
    if args.subir:
        subir_al_bucket(args.bucket, args.endpoint)


if __name__ == "__main__":
    main()
