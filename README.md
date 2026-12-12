# Reingreso hospitalario de pacientes diabéticos: servicio de ML

Trabajo práctico de Operaciones de Aprendizaje Automático I (CEIA, FIUBA).

Integrantes: Carlos Lugones, Florencia Lucca  y Mariano Reimondez.

Este repositorio parte de [amq2-service-ml](https://github.com/facundolucianna/amq2-service-ml) de Facundo Lucianna, distribuido bajo la licencia incluida en [LICENSE](LICENSE).

## El problema

Un reingreso hospitalario dentro de los 30 días posteriores al alta suele indicar que el tratamiento o el seguimiento no fueron suficientes, y además tiene un costo alto para el sistema de salud. Detectar a tiempo a los pacientes con más riesgo permite reforzar su seguimiento antes del alta.

Usamos el dataset *Diabetes 130-US Hospitals (1999-2008)* de UCI, con unas 100.000 internaciones de pacientes diabéticos. El objetivo es predecir si un paciente vuelve a internarse en menos de 30 días.

El modelo viene del trabajo de Aprendizaje de Máquina I: un Random Forest sobre 18 variables, con un umbral de decisión de 0,14: el que maximiza el F1 con predicciones fuera de fold sobre todo el train, nunca con el test. Es bajo porque los reingresos tempranos son solo el 11% de los casos. En este trabajo lo llevamos a un servicio que se entrena, se registra y se sirve de forma reproducible.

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
    PROC --> RET[Airflow<br/>DAG retrain_model]
    EXP --> REG
    RET -->|compara y promueve| REG
    REG --> API[API REST<br/>FastAPI]
    INFO --> API
    INFO --> WEB[Frontend<br/>Streamlit]
    WEB -->|X-API-Key| API
    REG -->|exportar_champion.py| BATCH[(MinIO<br/>s3://batch)]
    BATCH --> MF[Flujo de Metaflow<br/>predicción por lotes]
    MF --> VK[(Valkey<br/>base 1)]
```

1. **Airflow** orquesta el procesamiento. El DAG `etl_diabetes` descarga los datos de UCI, los limpia, arma las variables finales, separa train y test agrupando por paciente y guarda todo en MinIO.
2. **MinIO** funciona como almacenamiento de objetos compatible con S3. Guarda los datos crudos, los procesados y `data.json`, que describe las columnas, sus tipos y las categorías válidas.
3. **MLflow** registra el experimento de búsqueda de hiperparámetros y guarda el mejor pipeline en el registro de modelos con el alias `champion`.
4. **FastAPI** sirve el modelo `champion` y valida cada pedido según `data.json`, así el entrenamiento y el servicio usan exactamente las mismas columnas.
5. **Streamlit** ofrece un formulario para cargar un paciente, armado también a partir de `data.json`, que consulta la API y muestra la probabilidad de reingreso y la clase.
6. **El reentrenamiento** es el DAG `retrain_model` de Airflow. Entrena dos challengers, un Random Forest nuevo y una regresión logística, los compara en el mismo test con el champion y con la regla basal, y cambia el alias `champion` solo si alguno los supera. La API toma el modelo nuevo sin reiniciar.
7. **La predicción por lotes** sube el champion y los encuentros a predecir al bucket `batch` de MinIO con `exportar_champion.py`. Un flujo de Metaflow los predice todos y guarda cada resultado en Valkey, en la base 1, con el hash de la entrada como clave.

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
   | Frontend | http://localhost:8501 | | |

   Las credenciales están en el archivo `.env`. Son de desarrollo, igual que la llave de la API (`API_KEY`), como en el repositorio base de la cátedra: en producción se generan otras y el `.env` no se versiona.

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

## Ejecutar el ETL

El DAG `etl_diabetes` prepara los datos que usan el entrenamiento, la API y el frontend.

1. En Airflow (`localhost:8080`), activar `etl_diabetes` y ejecutarlo con **Trigger**.
2. Esperar a que las cinco tareas terminen en verde. Tarda alrededor de un minuto; puede demorar más si la descarga desde UCI está lenta.

Qué deja en MinIO:

| Ruta | Contenido |
|---|---|
| `s3://data/raw/<fecha y hora>/diabetic_data.csv` | Datos originales de UCI, en una carpeta por corrida para no pisar las anteriores |
| `s3://data/processed/train.parquet` y `test.parquet` | Las 18 variables, `patient_nbr` y el objetivo, separados por paciente (70/30) |
| `s3://data/data_info/data.json` | Columnas, tipos, categorías, rangos y valores más frecuentes vistos en train |

Además registra el linaje del dataset en MLflow, en el experimento `reingreso_diabetes`.

El DAG valida los datos antes de guardarlos: que train y test sumen el total, que ningún paciente quede en los dos, que estén las columnas esperadas y las dos clases. Si algo no cuadra, la tarea falla y quedan los datos de la corrida anterior.

Para verificar el resultado desde la máquina local, con el entorno del paso 6 de la instalación:

```bash
python tests/verificar_datos_procesados.py
```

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

## Predicción por lotes

Un flujo de Metaflow predice con el `champion` los 30.180 encuentros del conjunto de prueba y guarda las predicciones en Valkey
(base 1), con el hash de la entrada como clave; una notebook las consulta. Con el stack levantado y un champion en MLflow:

```bash
uv venv --python 3.12 .venv-batch && source .venv-batch/bin/activate
uv pip install -r batch/requirements.txt
python batch/exportar_champion.py --subir
cd batch && python ./metaflow/batch_processing.py run
```

Las variables de entorno y el detalle están en [batch/README.md](batch/README.md) y [docs/prediccion_por_lotes.md](docs/prediccion_por_lotes.md).
Los tests de la lectura del lote se corren con `python -m pytest tests/test_batch_lote.py -v`.

## Reentrenar el modelo

El reentrenamiento es el DAG `retrain_model` de Airflow, con cinco tareas encadenadas:

```
verify_data >> train_the_challenger_model >> train_the_logistic_regression >> compare_champion_challenger >> promote_if_wins
```

1. `verify_data` comprueba que el train y el test del ETL existen en MinIO y traen las columnas del modelo.
2. `train_the_challenger_model` corre la búsqueda de hiperparámetros con `--challenger`: deja el Random Forest nuevo con el alias `challenger`.
3. `train_the_logistic_regression` entrena la regresión logística y la deja con el alias `challenger_logistica`.
4. `compare_champion_challenger` mide en el mismo test al champion, a los challengers y a la regla basal, y devuelve la decisión sin cambiar ningún alias.
5. `promote_if_wins` aplica esa decisión: el mejor challenger pasa a `champion` solo si supera al champion vigente y a la regla basal; en un empate se mantiene el champion.

Necesita el ETL ya corrido y un champion en el registro. El `docker-compose.yaml` monta `experiments/`, `src/` y `configs/` dentro de los
contenedores de Airflow (solo lectura) y la variable `ruta_experimentos` indica dónde. La lógica de las etapas está en
`experiments/retrain_challenger.py`, que también se corre a mano. Más detalle en [docs/reentrenamiento_challenger.md](docs/reentrenamiento_challenger.md).
Las pruebas: `python -m pytest tests/test_retrain_challenger.py -v`.

Si se dispara una segunda corrida mientras la primera está en curso, queda en cola (`max_active_runs=1`) y, cuando arranca, reentrena con los mismos datos. Queda como mejora pendiente una tarea al comienzo del DAG que corte la ejecución si no hay datos nuevos desde el último entrenamiento, para no entrenar dos veces lo mismo.

## Usar el frontend

El frontend en Streamlit está en `localhost:8501`. Arma un formulario con las 18 variables a partir de `data.json`, manda el paciente a la API y muestra la probabilidad de reingreso, la clase y el umbral de decisión.

Necesita que haya corrido el ETL, por `data.json`, y que exista un modelo con el alias `champion` en MLflow. Si la API no tiene modelo, lo avisa en pantalla. Para probar el formulario sin modelo, se puede poner `MODO_SIMULADO=1` en el `.env`: responde con la regla basal de internaciones previas, sin llamar a la API.

Así se ve el formulario, con los valores que toma por defecto de `data.json`:

![Formulario del frontend](docs/img/frontend_formulario.png)

Con esos valores, y el modelo que deja la búsqueda completa de "Entrenar el modelo", la probabilidad es de 7%, por debajo del umbral. Si se cambia solo "Internaciones en el año previo" a "3 o mas", la variable que usa la regla basal, la probabilidad sube a 16% y el paciente pasa a "Reingreso probable". Los porcentajes exactos dependen del champion vigente: con el modelo que promovió el reentrenamiento en nuestra prueba, el segundo caso dio 17%, con la misma clasificación.

![Resultado de dos predicciones](docs/img/frontend_prediccion.png)

## Usar la API

La API está en `localhost:8800` y su documentación interactiva en `localhost:8800/docs`. El detalle de cada campo, sus categorías y rangos está en [docs/contrato_api.md](docs/contrato_api.md).

| Método | Ruta | Qué hace | Llave |
|---|---|---|---|
| `GET` | `/` | Estado del servicio y versión del modelo cargado | No |
| `POST` | `/predict` | Probabilidad de reingreso, clase y umbral de un paciente | Sí |

`POST /predict` pide la llave de acceso en el encabezado `X-API-Key`. Es el valor de `API_KEY` en el `.env`:

```bash
grep "^API_KEY" .env
```

En `/docs`, la llave se carga una sola vez con el botón **Authorize**. Desde la terminal, con el paciente de ejemplo del contrato guardado en `paciente.json`:

```bash
curl -X POST http://localhost:8800/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <valor de API_KEY>" \
  -d @paciente.json
```

Respuesta:

```json
{"probabilidad": 0.1834, "clase": 1, "umbral": 0.14, "version_modelo": "reingreso_diabetes_rf_prod v3"}
```

`clase` es 1 si la probabilidad es mayor o igual que el umbral, que la API lee de la etiqueta `umbral` de la versión del champion. Es el que maximiza el F1 fuera de fold para cada modelo, según `configs/model.yaml`: 0,14 para el Random Forest y 0,13 para la regresión logística. Cuando el reentrenamiento promueve otro modelo, la API lo toma sola en menos de un minuto, sin reiniciarla.

| Código | Cuándo |
|---|---|
| `200` | Predicción correcta |
| `401` | Falta la llave o no es válida |
| `422` | Falta un campo, sobra uno, un número está fuera de rango o una categoría no existe. La respuesta indica cuál |
| `503` | No hay modelo con el alias `champion` en MLflow, o MLflow no responde. La API sigue levantada y lo explica en el mensaje |

Los tests de la API no necesitan Docker ni MLflow: `python -m pytest tests/test_api.py tests/test_api_llave.py -v`.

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
airflow/dags/               DAGs: check_virtualenv, etl_diabetes y retrain_model
airflow/secrets/            variables.yaml y connections.yaml
configs/                    configuración de los datos, las variables y el modelo
src/readmission/            paquete con el preprocesador y la regla basal
experiments/                búsqueda de hiperparámetros y reentrenamiento
batch/                      predicción por lotes (Metaflow, MinIO y Valkey)
dockerfiles/                imágenes de Airflow, MLflow, Postgres y FastAPI (la API está en dockerfiles/fastapi/app.py)
frontend/                   app de Streamlit
tests/                      tests del paquete, la API, los lotes, la búsqueda y el reentrenamiento, y la verificación de los datos
docs/                       avance de la parcial, contrato de la API, guías del experimento, los lotes y el reentrenamiento, y capturas
```

## Sistemas en los que se probó

- Ubuntu en WSL2 (Windows), Docker Desktop.
- macOS 26.6.2 en Apple Silicon (arm64), Docker Desktop 4.93.0 (Engine 29.8.1), con 15 CPU y 7,7 GB asignados a Docker. Probado desde un clon limpio y con las imágenes construidas desde cero.


## Estado

Esta es la versión de la entrega final del 13/12/2026. Lo que cambió desde la entrega parcial del 22/11 está en [CHANGELOG.md](CHANGELOG.md). El documento de aquella entrega, con lo hecho hasta entonces y las decisiones tomadas, está en [docs/avance.md](docs/avance.md).
