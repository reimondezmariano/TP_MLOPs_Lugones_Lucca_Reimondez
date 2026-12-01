# Reingreso hospitalario de pacientes diabéticos: servicio de ML

Trabajo práctico de Operaciones de Aprendizaje Automático I (CEIA, FIUBA).

Integrantes: Carlos Lugones, Florencia Lucca  y Mariano Reimondez.

Este repositorio parte de [amq2-service-ml](https://github.com/facundolucianna/amq2-service-ml) de Facundo Lucianna, distribuido bajo la licencia incluida en [LICENSE](LICENSE).

## El problema

Un reingreso hospitalario dentro de los 30 días posteriores al alta suele indicar que el tratamiento o el seguimiento no fueron suficientes, y además tiene un costo alto para el sistema de salud. Detectar a tiempo a los pacientes con más riesgo permite reforzar su seguimiento antes del alta.

Usamos el dataset *Diabetes 130-US Hospitals (1999-2008)* de UCI, con unas 100.000 internaciones de pacientes diabéticos. El objetivo es predecir si un paciente vuelve a internarse en menos de 30 días.

El modelo viene del trabajo de Aprendizaje de Máquina I: un Random Forest sobre 18 variables, con un umbral de decisión de 0,14 elegido para priorizar la detección de reingresos. En este trabajo lo llevamos a un servicio que se entrena, se registra y se sirve de forma reproducible.

## Qué hace el servicio

```mermaid
flowchart LR
    CSV[diabetic_data.csv] --> ETL

    subgraph Airflow
        ETL[DAG etl_diabetes]
    end

    subgraph MinIO
        RAW[(s3://data/raw)]
        PROC[(s3://data/processed)]
        INFO[(s3://data/data_info/data.json)]
    end

    subgraph MLflow
        EXP[Experimento de<br/>hiperparámetros]
        REG[(Registro de modelos<br/>alias champion)]
    end

    ETL --> RAW
    ETL --> PROC
    ETL --> INFO
    PROC --> EXP
    EXP --> REG
    REG --> API[API REST<br/>FastAPI]
    INFO --> API
```

1. **Airflow** orquesta el procesamiento. El DAG `etl_diabetes` carga el CSV original, lo limpia, arma las variables finales, separa train y test agrupando por paciente y guarda todo en MinIO.
2. **MinIO** funciona como almacenamiento de objetos compatible con S3. Guarda los datos crudos, los procesados y `data.json`, que describe las columnas, sus tipos y las categorías válidas.
3. **MLflow** registra el experimento de búsqueda de hiperparámetros y guarda el mejor pipeline en el registro de modelos con el alias `champion`.
4. **FastAPI** sirve el modelo `champion` y valida cada pedido según `data.json`, así el entrenamiento y el servicio usan exactamente las mismas columnas.

## Requisitos

- Docker y Docker Compose v2.
- Al menos 4 GB de memoria asignada a Docker, 2 CPUs y 10 GB libres en disco.
- [uv](https://docs.astral.sh/uv/), solo si se quieren correr los scripts fuera de Docker.

## Instalación y ejecución

1. Clonar el repositorio:

   ```bash
   git clone <url-del-repo>
   cd <carpeta-del-repo>
   ```

2. Solo en Linux: poner el UID del usuario en el archivo `.env`, para que los archivos que crea Airflow queden a su nombre.

   ```bash
   id -u
   ```

   Reemplazar el valor de `AIRFLOW_UID` por el número que devuelve. En macOS y Windows se deja `50000`.

   Si después marcás el `.env` con `git update-index --skip-worktree .env` para no subir ese cambio, `git pull` deja de traer las variables nuevas del `.env`, como `API_KEY`, y el compose avisa cuál falta. Para ver las que hay en el repositorio: `git show origin/main:.env`.

3. Levantar todos los servicios:

   ```bash
   docker compose --profile all up -d
   ```

   La primera vez construye las imágenes y tarda varios minutos.

4. Verificar que los servicios estén en estado `healthy`:

   ```bash
   docker ps -a
   ```

5. Entrar a las interfaces:

   | Servicio | Dirección | Usuario | Contraseña |
   |---|---|---|---|
   | Airflow | http://localhost:8080 | `airflow` | `airflow` |
   | MLflow | http://localhost:5001 | | |
   | MinIO | http://localhost:9001 | `minio` | `minio123` |
   | API | http://localhost:8800/docs | | |

   Las credenciales están en el archivo `.env`.

6. Opcional: crear el entorno local para correr los scripts y los tests por fuera de Docker. Usa Python 3.12, la misma versión que Airflow y la API, para que un modelo entrenado afuera de Docker cargue igual adentro.

   ```bash
   uv venv --python 3.12 .venv
   source .venv/bin/activate
   uv pip install -r requirements-experimentos.txt
   ```

   Para los tests del paquete y de la API:

   ```bash
   uv pip install -r requirements-tests.txt
   python -m pytest tests/ -v
   ```

Para detener los servicios:

```bash
docker compose --profile all down
```

Para detenerlos y borrar también los datos (bases de Airflow y MLflow, y el contenido de MinIO):

```bash
docker compose --profile all down -v
```

### Verificar la instalación

El DAG `check_virtualenv` comprueba que todo esté bien configurado antes de correr el pipeline: lee las variables de Airflow, crea entornos virtuales en el worker y escribe y lee un archivo en MinIO.

1. En Airflow, activar `check_virtualenv` con el interruptor de la lista de DAGs.
2. Ejecutarlo con el botón **Trigger**.
3. Si las tres tareas terminan en verde, el entorno está listo.

## Entrenar el modelo

La búsqueda de hiperparámetros del Random Forest es un script, `experiments/hyperparam_search.py`. Parte de los datos que dejó el DAG
`etl_diabetes` en `s3://data/processed/` y necesita el stack levantado.

Entorno local para correrlo (Python 3.12, la misma versión de la imagen de Airflow, con las versiones de la cátedra):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements-experimentos.txt
```

Variables de entorno y ejecución:

```bash
export AWS_ACCESS_KEY_ID=minio AWS_SECRET_ACCESS_KEY=minio123 MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
export MLFLOW_TRACKING_URI=http://localhost:5001

python experiments/hyperparam_search.py --train s3://data/processed/train.parquet                 # unos 4 minutos
python experiments/hyperparam_search.py --train s3://data/processed/train.parquet --intentos 10 --submuestreo 0.5   # corrida corta
```

Hace 30 intentos con Optuna y validación cruzada de 5 folds agrupados por paciente, registra cada intento en MLflow y deja el mejor
modelo en el registro como `reingreso_diabetes_rf_prod`, con el umbral de decisión como etiqueta (`umbral`). Con los datos del TP da
un ROC-AUC de 0,6806 en validación cruzada y de 0,6774 en el test.

El modelo nuevo siempre queda registrado, pero solo recibe el alias `champion` (el que sirve la API) si no había champion o si supera
al vigente en el test. Con `--submuestreo` nunca lo recibe, porque se entrena con menos datos; para forzarlo está `--promover`. Todas las
opciones están en [docs/experimento_hiperparametros.md](docs/experimento_hiperparametros.md).

Las pruebas de la búsqueda se corren con `python -m pytest tests/test_hyperparam_search.py -v`.

## Configuración

### Variables y conexiones de Airflow

Las variables y conexiones se definen en `airflow/secrets/`, no en la interfaz de Airflow, para que el sistema quede configurado al clonar el repo:

- `variables.yaml`: rutas en MinIO, parámetros del ETL (semilla, tamaño del test, columna objetivo) y datos de MLflow.
- `connections.yaml`: conexión a MinIO (`aws_default`) y a MLflow (`mlflow_default`).

Airflow las lee con `LocalFilesystemBackend`, por eso no aparecen en *Admin → Variables* ni en *Admin → Connections*. Para consultarlas:

```bash
docker compose exec airflow-scheduler airflow variables get random_seed
docker compose exec airflow-scheduler airflow connections get aws_default
```

`connections.yaml` no lleva credenciales: las de MinIO llegan a los contenedores como variables de entorno desde el `.env`.

### DAGs

Los DAGs se leen directamente desde `airflow/dags/`, porque el `docker-compose.yaml` monta esa carpeta dentro de los contenedores de Airflow. Un DAG nuevo o modificado aparece solo, sin copiarlo ni reiniciar nada. Puede tardar hasta 5 minutos; para forzarlo:

```bash
docker compose exec airflow-dag-processor airflow dags reserialize
```

### Tareas en entorno virtual

Las tareas de los DAGs usan `@task.virtualenv`: cada una corre en un entorno de Python aislado con sus propias dependencias, separado del de Airflow. Esto evita conflictos de versiones, pero tiene dos consecuencias:

- La primera corrida de cada tarea tarda más, porque crea el entorno e instala las dependencias. Las siguientes reutilizan el entorno guardado en `/tmp/venv_cache` dentro del worker.
- Si se recrea el contenedor del worker, se pierde esa caché y la próxima corrida vuelve a tardar.

Airflow crea estos entornos con `uv`. El `docker-compose.yaml` define `UV_CACHE_DIR=/tmp/uv_cache` porque la carpeta de caché que `uv` usa por defecto no es escribible por el usuario de Airflow dentro de la imagen.

## Estructura del repositorio

```
airflow/dags/               DAGs: check_virtualenv y etl_diabetes
airflow/secrets/            variables.yaml y connections.yaml
configs/                    configuración de los datos, las variables y el modelo
src/readmission/            paquete con el preprocesador y la regla basal
experiments/                búsqueda de hiperparámetros
dockerfiles/                imágenes de Airflow, MLflow, Postgres y FastAPI (la API está en dockerfiles/fastapi/app.py)
frontend/                   app de Streamlit
tests/                      tests del paquete y de la API
docs/                       avance, contrato de la API y guía del experimento
notebook_example/           notebook de ejemplo del repositorio base
```

## Sistemas en los que se probó

- Ubuntu en WSL2 (Windows), Docker Desktop.
- macOS.


## Estado

Esta es la versión de la entrega parcial. El detalle de lo hecho, lo que falta y cómo seguimos está en [docs/avance.md](docs/avance.md).
