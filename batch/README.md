# Predicción por lotes (batch processing)

Es el hands-on de la clase 5 de la cátedra con el modelo y los datos de este proyecto: un flujo de Metaflow lee los datos y el
modelo de un bucket S3 (el MinIO del stack del proyecto), predice y guarda las predicciones en Valkey, y una notebook las
consulta. La clave de cada predicción es el hash SHA-256 de los valores de la entrada y el valor es la clase predicha.

## Qué cambia respecto del ejemplo de la cátedra

| En el ejemplo (Iris) | Acá |
|---|---|
| `iris.csv`, `iris_y.csv` | `batch_x.csv` (las 18 variables de los encuentros a predecir), `batch_y.csv` (la variable objetivo) |
| `model.json` (XGBoost) | `model.pkl` (el `champion` del registro de MLflow, con cloudpickle) y `umbral.txt` (su umbral de decisión) |
| `model.predict(data)` | `model.predict_proba(...)` con el umbral del champion; el modelo pide `patient_nbr` solo para agrupar al entrenar y se completa con 0 |
| clases `setosa`, `versicolor`, `virginica` | `no reingresa`, `reingresa en 30 dias` |
| el hash redondea todos los valores | redondea solo los decimales: las variables de este conjunto son enteros y categorías |
| MinIO y Valkey propios en un compose | los del stack del proyecto (bucket `batch`, base 1 de Valkey: la 0 la usa Celery) |

## Cómo correrlo

Con el stack del proyecto levantado (para que MLflow tenga el champion, ver «Entrenar el modelo» del README) y un entorno con
Python 3.12:

```bash
uv venv --python 3.12 .venv-batch && source .venv-batch/bin/activate
uv pip install -r batch/requirements.txt
export AWS_ACCESS_KEY_ID=minio AWS_SECRET_ACCESS_KEY=minio123 MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
python batch/exportar_champion.py --subir          # genera batch/salida/ y la sube al bucket `batch`
cd batch && python ./metaflow/batch_processing.py run
```

`exportar_champion.py` toma el `champion` y baja el conjunto de prueba del ETL de `s3://data/processed/test.parquet`, así que
antes tiene que haber corrido el DAG `etl_diabetes` (con `--datos RUTA` se usa un parquet local). Después de correr el flujo, la notebook
`notebook_redis_out/redis_out.ipynb` consulta las predicciones en Valkey por el hash de la entrada y devuelve un valor por
la predicción de la regla basal si la entrada no está (es peor que el champion, pero siempre contesta: solo mira las
internaciones previas; se ajusta con `s3://data/processed/train.parquet`, así que la notebook también necesita las
variables `AWS_*` y el ETL corrido). Lee `batch_x.csv` de su propia carpeta: `cp batch/salida/batch_x.csv batch/notebook_redis_out/`.

**Credenciales.** El flujo y la notebook no tienen credenciales escritas: las leen del entorno. `AWS_ACCESS_KEY_ID` y
`AWS_SECRET_ACCESS_KEY` son obligatorias (si faltan, el flujo corta con un mensaje). Las demás son opcionales:
`AWS_ENDPOINT_URL_S3` (si falta se toma de `MLFLOW_S3_ENDPOINT_URL`, y si tampoco está, `http://localhost:9000`),
`VALKEY_HOST` (`localhost`), `VALKEY_PORT` (`6379`), `VALKEY_DB` (`1`) y `VALKEY_PASSWORD` (sin contraseña, como el Valkey del
stack).

## Estructura del flujo

- `start`: inicia el flujo y avanza a cargar los datos y el modelo.
- `load_data`: carga los datos del bucket y los lee con las categóricas como texto (`metaflow/lote.py`).
- `load_model`: carga el modelo y su umbral desde el bucket.
- `batch_processing`: predice por lotes; para cada fila genera la clave (hash) y guarda la predicción en un diccionario.
- `ingest_valkey`: ingresa las predicciones en Valkey con `redis-py`.
- `end`: imprime un mensaje de finalización.

`metaflow/lote.py` tiene la lectura del CSV y la clave de cada fila, sin Metaflow, y `tests/test_batch_lote.py` las prueba.
Detalle de la verificación contra la API en [docs/prediccion_por_lotes.md](../docs/prediccion_por_lotes.md).
