"""DAG `retrain_model`: reentrenamiento champion / challenger del modelo de reingreso hospitalario.

Cinco tareas en serie, cada una un `@task.virtualenv` con Python 3.12 (el de la imagen de Airflow y el de la imagen de la API) y
las versiones fijadas, sin `import airflow`: las variables llegan como argumentos con plantillas de Jinja (`var.value`). La misma
versión de Python que usa la API es lo que evita que el modelo, guardado con cloudpickle, no se pueda cargar. La lógica no está
acá sino en `experiments/hyperparam_search.py` (entrenar, con `--challenger`) y en `experiments/retrain_challenger.py`
(verificar, entrenar la regresión logística, comparar y promover); el DAG solo la orquesta. Está inspirado en el DAG
`retrain_the_model` de la cátedra (rama example_implementation).

El champion tiene que entrenarse con los datos que deja el DAG de ETL: uno entrenado con los códigos numéricos de
`discharge_disposition_id` en lugar de sus nombres rindió 0,6412 sobre el test del ETL, y el challenger lo reemplazó.

Qué necesita el stack del grupo para que corra:

1. **Código accesible desde Airflow.** Las carpetas `experiments/`, `src/` y `configs/` del proyecto se montan en los contenedores
   de Airflow, en solo lectura, en `/opt/proyecto/` (volúmenes de `x-airflow-common` en el `docker-compose.yaml`; fuera de `/opt/airflow/`, que
   `airflow-init` recorre con `chown -R`). Están
   fuera de `dags/`, así que el procesador de DAG no intenta importar los scripts. La ruta de `experiments/` va en la variable
   `ruta_experimentos`.
2. **Dependencias:** no hace falta tocar la imagen de Airflow. Cada tarea instala en su virtualenv las versiones de la lista
   `REQUIREMENTS`, que son las del entorno con que se guardó el modelo (la imagen trae pandas 2.1.4 y numpy 1.26.4, con las
   que el modelo guardado no se puede cargar; scikit-learn y MLflow de la imagen ya coinciden, pero así el DAG no depende de ella).
3. **`AIRFLOW_UID=50000` en el `.env` del stack** (el valor de la cátedra). Con `AIRFLOW_UID=501` (el usuario de la Mac) las
   tareas con virtualenv fallan porque `uv` no puede crear su caché en `/tmp/.cache/uv`, que pertenece al usuario `airflow`
   (50000). Pasa también con los DAG de la cátedra.
4. **Variables de Airflow** en `airflow/secrets/variables.yaml`. El DAG usa las del grupo, que ya existen
   (`processed_data_path`, la carpeta que contiene `train.parquet` y `test.parquet`; `model_name`; `mlflow_experiment_name` y
   `mlflow_tracking_uri`) y necesita una más:

       ruta_experimentos: "/opt/proyecto/experiments"

   En el stack del grupo `model_name` ya es el nombre del modelo que se sirve (`reingreso_diabetes_rf_prod`, con los alias
   `champion` y `challenger`), que es el que carga la API. El DAG le quita el sufijo `_prod` para armar el modelo de
   entrenamiento (`reingreso_diabetes_rf_dev`) y vuelve a sumárselo para el modelo que se sirve; si no, buscaría
   `reingreso_diabetes_rf_prod_prod`.

   Las credenciales de MinIO no se pasan: los contenedores de Airflow ya las tienen en el entorno (`AWS_ACCESS_KEY_ID`,
   `AWS_SECRET_ACCESS_KEY` y `MLFLOW_S3_ENDPOINT_URL`).
5. **Un champion ya registrado** en `model_name`, que deja `experiments/hyperparam_search.py` o
   `experiments/compare_models.py --registrar`.

Antes de correr este DAG hay que ejecutar el DAG de ETL, para que los datos sean nuevos. Si no, el challenger se entrena con
los mismos datos que el champion.
"""
import datetime

from airflow.decorators import dag, task

markdown_text = """
### Reentrenamiento champion / challenger del modelo de reingreso hospitalario

Este DAG entrena dentro de Airflow los dos modelos del TP, el Random Forest y la regresión logística, sobre los datos que
dejó el DAG `etl_diabetes`. Los compara en el mismo conjunto de prueba con el modelo en producción (el *champion*) y con la
**heurística** (la regla basal de una variable, que es el piso): el mejor modelo nuevo pasa a champion **solo si supera al
champion vigente y a la heurística**.

1. `verify_data`: comprueba que el `train` y el `test` del ETL existen en MinIO y traen las columnas del modelo. Si faltan,
   corta con un mensaje claro antes de entrenar.
2. `train_the_challenger_model`: corre `experiments/hyperparam_search.py --challenger` (30 intentos, 5 folds agrupados por
   paciente), registra cada intento en MLflow y deja el mejor Random Forest con el alias `challenger`. Si todavía no hay
   champion (primera vez), el modelo queda directamente como `champion`.
3. `train_the_logistic_regression`: entrena la regresión logística con los hiperparámetros de `configs/model.yaml` y la deja
   con el alias `challenger_logistica`.
4. `compare_champion_challenger`: mide champion, challengers y heurística en el mismo test, anota el resultado en el run del
   mejor challenger y decide quién gana, **sin cambiar ningún alias**. Pasa la decisión a la tarea siguiente.
5. `promote_if_wins`: si el mejor challenger supera al champion y a la heurística, pasa a `champion`; si no, se le quitan los
   alias. En un empate se mantiene el champion. La heurística nunca se promueve.

Cada versión guarda su umbral de decisión como etiqueta: la API lo tiene que leer de la versión que sirve. Se puede acortar la
búsqueda con la variable de Airflow `retrain_intentos` (por defecto 30).

Ejecutar antes el DAG de ETL, para que el conjunto de datos sea nuevo.
"""

# Versiones del entorno OAAI (las del lock de la cátedra): el modelo guardado en el registro se serializó con ellas y el
# entorno de la imagen de Airflow trae otras (pandas 2.1.4, numpy 1.26.4). Como en los DAG de la cátedra,
# cada tarea arma su propio virtualenv, con Python 3.12 y sin usar los paquetes del sistema.
VENV_CACHE = "/tmp/venv_cache"  # como en check_virtualenv: el virtualenv se crea una vez y las corridas siguientes lo reusan

REQUIREMENTS = [
    "scikit-learn==1.9.1",
    "mlflow==3.16.1",
    "awswrangler==3.17.1",
    "optuna==5.0.0",
    "matplotlib==3.11.2",
    "pandas==3.0.6",
    "numpy==2.5.3",
    "scipy==1.18.1",
    "pyarrow==25.0.1",
    "cloudpickle==3.1.3",
    "boto3==1.43.103",
    "pyyaml==6.0.4",
]

default_args = {
    "owner": "Carlos Lugones",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": datetime.timedelta(minutes=2),
}


PYTHON = "3.12"  # la misma versión con que se entrena fuera de Airflow y con que corre la API (imagen de FastAPI)


@dag(
    dag_id="retrain_model",
    description="Reentrena el modelo de reingreso hospitalario, lo compara con el champion y se queda con el mejor.",
    doc_md=markdown_text,
    tags=["Re-Train", "Readmision Diabetes"],
    default_args=default_args,
    schedule=None,
    dagrun_timeout=datetime.timedelta(minutes=60),
    max_active_runs=1,  # un solo reentrenamiento a la vez: dos corridas juntas se pisarían los alias champion y challenger
    catchup=False,
)
def retrain_model():
    """Define las tareas del DAG y su orden: se verifican los datos, se entrenan los dos modelos, se comparan con el champion y la heurística y se promueve solo si corresponde."""

    # Cada tarea corre en un virtualenv propio con Python 3.12 (el modelo se guarda con cloudpickle y tiene que entrenarse y
    # cargarse con la misma versión que usa la API). No importan `airflow` y las variables llegan como argumentos, con
    # plantillas de Jinja (`var.value`), que Airflow resuelve antes.

    @task.virtualenv(
        task_id="verify_data",
        requirements=REQUIREMENTS,
        python_version=PYTHON,
        venv_cache_path=VENV_CACHE,
        system_site_packages=False,
    )
    def verify_data(carpeta_scripts, train, tracking_uri, nombre_modelo, experimento):
        """Comprueba que el train y el test del ETL existen y traen las columnas del modelo."""
        import sys

        sys.path.insert(0, carpeta_scripts)
        import retrain_challenger

        try:
            retrain_challenger.main([
                "--etapa", "verificar",
                "--train", train,
                "--tracking-uri", tracking_uri,
                "--nombre-modelo", nombre_modelo,
                "--experimento", experimento,
            ])
        except SystemExit as error:  # faltan los datos del ETL
            raise RuntimeError(str(error)) from error

    @task.virtualenv(
        task_id="train_the_challenger_model",
        requirements=REQUIREMENTS,
        python_version=PYTHON,
        venv_cache_path=VENV_CACHE,
        system_site_packages=False,
    )
    def train_the_challenger_model(carpeta_scripts, train, tracking_uri, nombre_modelo, experimento, intentos):
        """Busca los hiperparámetros del Random Forest y registra el mejor modelo como challenger."""
        import os
        import sys

        sys.path.insert(0, carpeta_scripts)
        import hyperparam_search

        # Todos los núcleos menos dos: dentro de Docker los comparten todos los contenedores y, si el Random Forest se
        # los lleva a todos, Airflow no puede mandar sus latidos y corta la tarea ("Too many failed heartbeats").
        nucleos = str(max(1, (os.cpu_count() or 1) - 2))

        try:
            hyperparam_search.main([
                "--train", train,
                "--tracking-uri", tracking_uri,
                "--nombre-modelo", nombre_modelo,
                "--experimento", experimento,
                "--intentos", intentos,
                "--n-jobs", nucleos,
                "--challenger",
            ])
        except SystemExit as error:  # el script corta con SystemExit y un mensaje claro si un argumento es inválido
            raise RuntimeError(str(error)) from error

    @task.virtualenv(
        task_id="train_the_logistic_regression",
        requirements=REQUIREMENTS,
        python_version=PYTHON,
        venv_cache_path=VENV_CACHE,
        system_site_packages=False,
    )
    def train_the_logistic_regression(carpeta_scripts, train, tracking_uri, nombre_modelo, experimento):
        """Entrena la regresión logística y la registra como `challenger_logistica`."""
        import sys

        sys.path.insert(0, carpeta_scripts)
        import retrain_challenger

        try:
            retrain_challenger.main([
                "--etapa", "entrenar",
                "--train", train,
                "--tracking-uri", tracking_uri,
                "--nombre-modelo", nombre_modelo,
                "--experimento", experimento,
            ])
        except SystemExit as error:  # falta el champion
            raise RuntimeError(str(error)) from error

    @task.virtualenv(
        task_id="compare_champion_challenger",
        requirements=REQUIREMENTS,
        python_version=PYTHON,
        venv_cache_path=VENV_CACHE,
        system_site_packages=False,
    )
    def compare_champion_challenger(carpeta_scripts, train, tracking_uri, nombre_modelo, experimento):
        """Mide champion, challengers y heurística en el mismo test y devuelve la decisión, sin cambiar ningún alias."""
        import sys

        sys.path.insert(0, carpeta_scripts)
        import retrain_challenger

        try:
            return retrain_challenger.main([
                "--etapa", "comparar",
                "--train", train,
                "--tracking-uri", tracking_uri,
                "--nombre-modelo", nombre_modelo,
                "--experimento", experimento,
            ])
        except SystemExit as error:  # falta el champion
            raise RuntimeError(str(error)) from error

    @task.virtualenv(
        task_id="promote_if_wins",
        requirements=REQUIREMENTS,
        python_version=PYTHON,
        venv_cache_path=VENV_CACHE,
        system_site_packages=False,
    )
    def promote_if_wins(carpeta_scripts, train, tracking_uri, nombre_modelo, experimento, decision):
        """Si el mejor challenger ganó, lo pasa a champion; en todo caso quita los alias de challenger."""
        import json
        import sys

        sys.path.insert(0, carpeta_scripts)
        import retrain_challenger

        try:
            retrain_challenger.main([
                "--etapa", "promover",
                "--decision", json.dumps(decision),
                "--train", train,
                "--tracking-uri", tracking_uri,
                "--nombre-modelo", nombre_modelo,
                "--experimento", experimento,
            ])
        except SystemExit as error:  # el alias del challenger cambió desde la comparación
            raise RuntimeError(str(error)) from error

    # Variables de Airflow (airflow/secrets/variables.yaml). `model_name` ya trae el sufijo `_prod`; los scripts arman
    # `<nombre>_dev` y `<nombre>_prod`, así que se lo quita acá. `retrain_intentos` es opcional (por defecto 30).
    comunes = {
        "carpeta_scripts": "{{ var.value.ruta_experimentos }}",
        "train": "{{ var.value.processed_data_path }}/train.parquet",
        "tracking_uri": "{{ var.value.mlflow_tracking_uri }}",
        "nombre_modelo": "{{ var.value.model_name | replace('_prod', '') }}",
        "experimento": "{{ var.value.mlflow_experiment_name }}",
    }
    verificar = verify_data(**comunes)
    entrenar_rf = train_the_challenger_model(**comunes, intentos="{{ var.value.get('retrain_intentos', '30') }}")
    entrenar_lr = train_the_logistic_regression(**comunes)
    comparar = compare_champion_challenger(**comunes)
    promover = promote_if_wins(**comunes, decision=comparar)  # recibe la decisión que devuelve la comparación
    # En serie: si todavía no hay champion, la búsqueda del Random Forest lo deja y recién entonces entrena la logística.
    verificar >> entrenar_rf >> entrenar_lr >> comparar >> promover


my_dag = retrain_model()
