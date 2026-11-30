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
    UCI[Dataset de UCI] --> ETL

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
    FRONT[Frontend<br/>Streamlit] --> API
```

1. **Airflow** orquesta el procesamiento. El DAG `etl_diabetes` descarga el dataset de UCI, lo limpia, arma las variables finales, separa train y test agrupando por paciente y guarda todo en MinIO.
2. **MinIO** funciona como almacenamiento de objetos compatible con S3. Guarda los datos crudos, los procesados y `data.json`, que describe las columnas, sus tipos y las categorías válidas.
3. **MLflow** registra el experimento de búsqueda de hiperparámetros y guarda el mejor pipeline en el registro de modelos con el alias `champion`.
4. **FastAPI** sirve el modelo `champion` y valida cada pedido según `data.json`, así el entrenamiento y el servicio usan exactamente las mismas columnas.
5. **Streamlit** es el frontend: un formulario con las 18 variables que consulta la API.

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
   | Streamlit | http://localhost:8501 | | |

   Las credenciales están en el archivo `.env`.

6. Opcional: crear el entorno local para correr los scripts y las pruebas por fuera de Docker (Python 3.13, con las versiones de la
   cátedra):

   ```bash
   uv venv --python 3.13 .venv
   source .venv/bin/activate
   uv pip install -r requirements-experimentos.txt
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

## Entrenar y servir el modelo

Con el stack levantado y `check_virtualenv` en verde, el recorrido completo es este.

### 1. Preparar los datos

En Airflow, activar `etl_diabetes` y ejecutarlo con **Trigger**. Descarga el dataset de UCI, lo limpia, separa train y test sin pacientes
compartidos (71.583 y 30.180 encuentros) y los deja en `s3://data/processed/`, junto con `data.json` y el linaje del dataset en MLflow.
Tarda unos 20 minutos, casi todo en la descarga.

### 2. Entrenar el modelo

La búsqueda de hiperparámetros del Random Forest se corre con un script, desde el entorno local del paso 6 y con el stack levantado:

```bash
export AWS_ACCESS_KEY_ID=minio AWS_SECRET_ACCESS_KEY=minio123 MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
export MLFLOW_TRACKING_URI=http://localhost:5001

python experiments/hyperparam_search.py --train s3://data/processed/train.parquet                 # unos 4 minutos
python experiments/hyperparam_search.py --train s3://data/processed/train.parquet --intentos 10 --submuestreo 0.5   # corrida corta
```

Hace 30 intentos con Optuna y validación cruzada de 5 folds agrupados por paciente, registra cada intento en MLflow y deja el mejor
modelo en el registro como `reingreso_diabetes_rf_prod`, con el umbral de decisión como etiqueta (`umbral`). Con los datos del TP da
un ROC-AUC de 0,6806 en validación cruzada y de 0,6774 en el test, contra 0,603 de la regla basal.

El modelo nuevo siempre queda registrado, pero solo recibe el alias `champion` (el que sirve la API) si no había champion o si supera
al vigente en el test. Con `--submuestreo` nunca lo recibe, porque se entrena con menos datos; para forzarlo está `--promover`. Todas las
opciones están en [docs/experimento_hiperparametros.md](docs/experimento_hiperparametros.md).

### 3. Consultar el modelo

La API toma el `champion` y lo cambia sola, en menos de un minuto, cuando otro modelo pasa a tener el alias. En
http://localhost:8800/docs se prueba el endpoint `POST /predict` (el contrato está en [docs/contrato_api.md](docs/contrato_api.md)) y el
frontend está en http://localhost:8501. El frontend arranca en modo simulado (responde con la regla basal sin llamar a la API); para
que consulte la API, poner `MODO_SIMULADO=0` en el `.env` y recrear el servicio con `docker compose --profile all up -d streamlit`.

### Pruebas

```bash
python -m pytest tests/ -v                   # paquete readmission y búsqueda de hiperparámetros (con el entorno del paso 6)
python tests/verificar_datos_procesados.py   # los datos que dejó el ETL coinciden con data.json
```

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
dockerfiles/                imágenes de Airflow, MLflow, Postgres y FastAPI
docs/                       avance, contrato de la API y guía del experimento de hiperparámetros
experiments/                búsqueda de hiperparámetros
frontend/                   app de Streamlit
src/readmission/            paquete con el preprocesador, la regla basal y la configuración
tests/                      pruebas
```

## Sistemas en los que se probó

- Ubuntu en WSL2 (Windows), Docker Desktop.
- macOS.


## Estado

Los cambios entre entregas están en [CHANGELOG.md](CHANGELOG.md). El detalle de la entrega parcial, lo hecho, lo que faltaba y las decisiones está en [docs/avance.md](docs/avance.md).
