# Cambios

Qué cambió entre una entrega y la siguiente. Cada línea indica el pull request. El detalle de la entrega parcial está en
[docs/avance.md](docs/avance.md).

## Entrega final (desde la entrega parcial del 22/11/2026)

### Búsqueda de hiperparámetros y modelo (Carlos)

#### Agregado

- Opción `--promover` en `experiments/hyperparam_search.py` (#17).
- Tests de la búsqueda de hiperparámetros (#17): la decisión de promover, el submuestreo por paciente, los argumentos y el
  recorrido completo contra un MLflow local.
- Sección «Entrenar el modelo» del README, con el entorno local y los comandos de la búsqueda.

- Predicción por lotes (`batch/`): flujo de Metaflow que predice con el champion y guarda en Valkey, `exportar_champion.py` y
  una notebook que consulta las predicciones. Usa el MinIO y el Valkey del stack, con la base 1 de Valkey.
- Tests de la lectura del lote y de la clave de Valkey (`tests/test_batch_lote.py`).
- DAG `retrain_model` con cinco tareas (verificar los datos, entrenar el Random Forest challenger, entrenar la regresión
  logística, comparar y promover), cada una en un entorno virtual de Python 3.12.
- `experiments/retrain_challenger.py`: las etapas `verificar`, `entrenar`, `comparar`, `promover`, `evaluar` y `semillas`. El
  mejor challenger pasa a `champion` solo si supera al champion vigente y a la regla basal; en un empate se mantiene el champion.
- Opción `--challenger` en `experiments/hyperparam_search.py`: deja el modelo nuevo con el alias `challenger` sin decidir quién es
  el champion.
- Tests de las etapas del reentrenamiento y de `--challenger`, y la guía `docs/reentrenamiento_challenger.md`.
- Sección «Reentrenar el modelo» del README.
- La búsqueda registra la PR-AUC en cada intento, en el run padre y en el test, como métrica informativa: la elección y la
  promoción siguen por ROC-AUC (#41).

#### Cambiado

- El DAG `retrain_model` suma `max_active_runs=1`: no corren dos reentrenamientos a la vez, y una segunda corrida espera en cola.
- `hyperparam_search.py` suma `--n-jobs` (por defecto -1, todos los núcleos) y el DAG `retrain_model` lo usa con todos los núcleos menos dos: dentro de Docker el Random Forest se llevaba toda la CPU y Airflow cortaba la tarea por "Too many failed heartbeats".
- `docker-compose.yaml` monta `experiments/`, `src/` y `configs/` en los contenedores de Airflow, y `variables.yaml` suma
  `ruta_experimentos`, para que el DAG de reentrenamiento encuentre el código.
- **La búsqueda ya no pisa al champion** (#17). Antes dejaba siempre el modelo nuevo como `champion`, y una corrida corta
  (`--intentos 3 --submuestreo 0.3`) reemplazaba al champion bueno por uno entrenado con menos datos. Ahora el modelo nuevo se
  registra siempre, pero solo recibe el alias si no había champion o si lo supera en el test (nunca con `--submuestreo`). Cada
  versión guarda `promovido` y `motivo_promocion`.
- Si el test no se puede leer, la búsqueda lo informa como error y la versión queda con `test_evaluado=False`, en lugar de seguir
  con un aviso (#17).
- El umbral de decisión se guarda en la etiqueta de la versión redondeado (`0.14`) (#17).
- `experiments/hyperparam_search.py` se dividió en funciones de una sola tarea y pasó de 3,56 a 10 en pylint, con un `.pylintrc` de
  120 columnas (#17).

#### Quitado

- `notebooks/TP_FINAL_OAA/` (#18): la notebook de casi 4 MB, el CSV completo de 19 MB y los resultados de la carrera de
  hiperparámetros. El pipeline no los usa, y sus resultados quedaron en `configs/model.yaml`.

### Datos y frontend (Florencia)

#### Agregado

- Validaciones dentro del DAG `etl_diabetes` (#11): filas, columnas, objetivo y pacientes compartidos entre train y test. Si algo no
  cuadra, la tarea falla antes de escribir en `s3://data/processed`.
- Los datos originales de UCI se guardan en `s3://data/raw/<fecha y hora>/`, una carpeta por corrida (#11).
- `data.json` suma los rangos de las variables numéricas y la categoría más frecuente de cada categórica (#11).
- Frontend en Streamlit con el formulario de las 18 variables, servicio `streamlit` en el puerto 8501 (#12).
- Tests del paquete `readmission`: configuración, preprocesador, target encoding sin fuga, recorte p99 y regla basal (#13).
- Secciones «Ejecutar el ETL» y «Usar el frontend» del README.

#### Cambiado

- El frontend consulta la API por defecto y explica en pantalla el error 503 cuando no hay champion (#21). La respuesta
  simulada con la regla basal queda disponible con `MODO_SIMULADO=1`.
- La docstring del DAG `etl_diabetes` ya no nombra la notebook que salió del repositorio (#20).
- El README indica que los datos salen de UCI y no de un CSV del repositorio, y suma Streamlit al diagrama.
- El README suma lo que pidió Facundo en la consulta: que las credenciales del `.env` son de desarrollo, el criterio del umbral
  de decisión, la mejora pendiente del reentrenamiento y la llave `X-API-Key` en el diagrama.

### API e infraestructura (Mariano)

#### Agregado

- Contrato de la API en `docs/contrato_api.md` (#14): las 18 variables de entrada con sus categorías y rangos, la salida y los
  errores, con un ejemplo de cada uno.
- API de predicción en `dockerfiles/fastapi/app.py` (#15): `GET /` con el estado y la versión del modelo, y `POST /predict` con
  la probabilidad, la clase, el umbral y la versión. Valida la entrada con Pydantic a partir de `data.json`, carga el champion
  desde MLflow con el umbral de su etiqueta y, si MLflow no responde, devuelve 503 con el motivo en lugar de un 500. Cada
  minuto revisa el alias, así toma un champion nuevo sin reiniciar.
- Llave de acceso a `POST /predict` en el encabezado `X-API-Key`, con el valor de `API_KEY` del `.env` (#24). Sin llave o con
  una incorrecta devuelve 401. El frontend la manda en cada pedido.
- Tests de la API con un modelo falso, sin Docker ni MLflow (#22, #24, #26): respuestas 200, 401, 422 y 503, orden de las
  columnas, redondeo de la probabilidad y documentación en `/docs`. `requirements-tests.txt` reúne lo necesario para correrlos.
- Sección «Usar la API» del README.

#### Cambiado

- La imagen de la API se construye desde la raíz del repositorio para incluir el paquete `readmission` y `configs/` (#15), y usa
  Python 3.12 con las mismas versiones de scikit-learn, MLflow, numpy y pandas que el entrenamiento (#23).
- El README reemplaza `uv sync`, que no funcionaba sin `pyproject.toml`, por un entorno con `uv venv --python 3.12`, y la
  estructura del repositorio muestra solo las carpetas que existen (#23).
