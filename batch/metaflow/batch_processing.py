"""Flujo de Metaflow de la predicción por lotes: lee el lote y el champion del bucket `batch` y guarda en Valkey."""
# pylint: disable=attribute-defined-outside-init,import-outside-toplevel,wrong-import-position,invalid-name
import os
import sys
from pathlib import Path

from metaflow import S3, FlowSpec, step

# Las credenciales de MinIO y de Valkey vienen del entorno (las del .env del stack del grupo), nunca del código.
# Metaflow y boto3 toman solos AWS_ACCESS_KEY_ID y AWS_SECRET_ACCESS_KEY; acá solo se avisa si faltan.
FALTANTES = [v for v in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY") if not os.environ.get(v)]
if FALTANTES:
    sys.exit(f"Faltan variables de entorno de MinIO: {', '.join(FALTANTES)}. Ver batch/README.md.")
# El servidor es la misma dirección que usa MLflow para sus artefactos; si no está, el MinIO local.
os.environ.setdefault("AWS_ENDPOINT_URL_S3", os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000"))

# El modelo guardado es un Pipeline de scikit-learn con transformadores del paquete del proyecto: para cargarlo,
# el paquete tiene que poder importarse. El paquete del proyecto es `readmission`.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lote import clave_de_fila, leer_lote  # noqa: E402


class BatchProcessingModel(FlowSpec):
    """Predice por lotes con el champion y guarda las predicciones en Valkey."""

    @step
    def start(self):
        """
        Step para iniciar el flujo. Imprime un mensaje de inicio y avanza.
        """
        print("Starting Batch Prediction")
        self.next(self.load_data, self.load_model)

    @step
    def load_data(self):
        """
        Paso para cargar los datos de entrada de S3
        """
        # Se utiliza el objeto S3 para acceder a los datos desde el bucket en S3.
        s3 = S3(s3root="s3://batch/")
        data_obj = s3.get("data/batch_x.csv")
        # Las categóricas se leen como texto: con enteros el modelo no las reconoce (ver lote.py).
        from readmission import config  # noqa: PLC0415
        from readmission.preprocess import columnas_entrada  # noqa: PLC0415

        feat = config.cargar("features")
        self.X_batch = leer_lote(data_obj.path, feat, columnas_entrada(feat))
        self.next(self.batch_processing)

    @step
    def load_model(self):
        """
        Paso para cargar el modelo previamente entrenado.
        """
        import cloudpickle  # noqa: PLC0415

        # Se utiliza el objeto S3 para acceder al modelo desde el bucket en S3.
        s3 = S3(s3root="s3://batch/")
        model_param = s3.get("artifact/model.pkl")
        threshold_param = s3.get("artifact/umbral.txt")

        with open(model_param.path, "rb") as model_file:
            loaded_model = cloudpickle.load(model_file)
        with open(threshold_param.path, encoding="utf-8") as threshold_file:
            self.threshold = float(threshold_file.read())

        self.model = loaded_model
        self.next(self.batch_processing)

    @step
    def batch_processing(self, previous_tasks):
        """
        Paso para realizar el procesamiento por lotes y obtener predicciones.
        """
        import numpy as np  # noqa: PLC0415

        print("Obtaining predictions")

        model = None
        data = None
        threshold = None

        # Se recorren las tareas previas para obtener los datos y el modelo.
        for task in previous_tasks:
            if hasattr(task, "X_batch"):
                data = task.X_batch
            if hasattr(task, "model"):
                model = task.model
                threshold = task.threshold

        # Se obtienen las predicciones utilizando el modelo. El modelo pide la columna patient_nbr solo para
        # agrupar a los pacientes cuando se entrena: al predecir no cambia el resultado y se completa con 0.
        out = (model.predict_proba(data.assign(patient_nbr=0))[:, 1] >= threshold).astype(int)

        # Se define un diccionario de mapeo
        label_map = {0: "no reingresa", 1: "reingresa en 30 dias"}

        # Y obtenemos la salida del modelo en modo de string. Esto podríamos
        # haberlo implementado directamente en la lógica del modelo
        labels = np.array([label_map[idx] for idx in out])

        # La clave de cada fila es el hash de sus valores (ver lote.py): el ETL no conserva encounter_id.
        data["hashed"] = [clave_de_fila(fila) for fila in data.itertuples(index=False)]

        # Preparamos los datos para ser enviados a Redis
        dict_redis = {}
        for index, row in data.iterrows():
            dict_redis[row["hashed"]] = labels[index]

        self.redis_data = dict_redis

        self.next(self.ingest_valkey)

    @step
    def ingest_valkey(self):
        """
        Paso para ingestar los resultados en Valkey.
        """
        import redis  # noqa: PLC0415

        print("Ingesting Redis")
        # Se usa la base 1: en el stack del grupo la base 0 la usa Celery (Airflow).
        # El servidor y la contraseña (si tiene) vienen del entorno; el Valkey del stack del grupo no tiene contraseña.
        r = redis.Redis(
            host=os.environ.get("VALKEY_HOST", "localhost"),
            port=int(os.environ.get("VALKEY_PORT", "6379")),
            password=os.environ.get("VALKEY_PASSWORD") or None,
            db=int(os.environ.get("VALKEY_DB", "1")),
            decode_responses=True,
        )

        # Comenzamos un pipeline de Valkey
        pipeline = r.pipeline()

        # Se pre-ingresan los datos en Valkey.
        for key, value in self.redis_data.items():
            pipeline.set(key, value)

        # Ahora ingestamos todos de una y dejamos que Valkey resuelva de la forma
        # más eficiente
        pipeline.execute()

        self.next(self.end)

    @step
    def end(self):
        """
        Paso final del flujo. Imprime un mensaje de finalización.
        """
        print("Finished")


if __name__ == "__main__":
    BatchProcessingModel()
