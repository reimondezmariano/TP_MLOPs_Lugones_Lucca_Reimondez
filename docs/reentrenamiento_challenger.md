# Reentrenamiento champion / challenger

El modelo que se sirve se entrena y se promueve **dentro de Airflow**, con el DAG `retrain_model`: entrena los dos modelos del TP (el
Random Forest y la regresión logística) con los datos que dejó el ETL y los compara, en el mismo conjunto de prueba, con el `champion`
vigente y con la **heurística** (la regla basal de una variable, que es el piso). El mejor modelo nuevo pasa a `champion` solo si supera
al champion vigente **y** a la heurística: un modelo que no le gana a una regla de una sola variable no tiene motivo para estar en
producción. La heurística nunca se promueve. Sigue el DAG `retrain_the_model.py` de la cátedra (rama `example_implementation`). La
lógica está en dos scripts, escritos como funciones para poder probarlos sin Airflow:

| Paso | Script | Qué hace |
|---|---|---|
| Verificar los datos | `experiments/retrain_challenger.py --etapa verificar` | Comprueba que el `train` y el `test` del ETL existen en MinIO y traen las columnas del modelo. Si faltan, corta con un mensaje claro antes de entrenar. |
| Entrenar el Random Forest | `experiments/hyperparam_search.py --challenger` | Busca los hiperparámetros con Optuna (30 intentos, 5 folds agrupados por paciente) y registra el mejor modelo en `<nombre>_prod` con el alias `challenger`. Si todavía no hay champion, el modelo queda directamente como `champion`. |
| Entrenar la regresión logística | `experiments/retrain_challenger.py --etapa entrenar` | La entrena con los hiperparámetros de `configs/model.yaml`, la mide en el test y la registra con el alias `challenger_logistica`. |
| Comparar | `experiments/retrain_challenger.py --etapa comparar` | Mide en el mismo test al champion, a los challengers y a la heurística, deja el resultado anotado en el run del mejor challenger y **decide quién gana sin cambiar ningún alias**: devuelve la decisión (un JSON). Si no hay challengers (primera vez) avisa que no hay nada que comparar. Si el propio champion no supera a la heurística, lo avisa con una advertencia. |
| Promover | `experiments/retrain_challenger.py --etapa promover --decision '<JSON>'` | Aplica esa decisión: si el mejor challenger supera al champion y a la heurística pasa a `champion`; si no, se le quitan los alias. En un empate se mantiene el champion. Antes de mover el alias comprueba que el challenger elegido siga siendo el que tiene ese alias: si alguien lo cambió entre la comparación y la promoción, no promueve y falla. |

La etapa `evaluar` hace la comparación y la promoción juntas; la usa `--etapa todo` (entrenar y evaluar).

`retrain_challenger.py` tiene además la etapa `semillas`, que repite la comparación entre el champion y la regresión logística con las
semillas 42 a 45 y registra la media y el desvío de cada modelo, sin cambiar ningún alias.

El Random Forest que se entrena es el mismo algoritmo, con la misma semilla y los mismos datos que el champion: en la práctica casi
siempre empata y el champion se mantiene. El modelo cambia cuando cambian los datos (un ETL nuevo) o los hiperparámetros.

## Cómo correrlo

Requiere un champion en `<nombre>_prod`, que deja `experiments/hyperparam_search.py` o `experiments/compare_models.py
--registrar`.

```bash
python experiments/retrain_challenger.py                    # entrenar y evaluar (comparar y promover)
python experiments/retrain_challenger.py --etapa verificar
python experiments/retrain_challenger.py --etapa entrenar
python experiments/retrain_challenger.py --etapa comparar   # imprime la decisión en el log, sin cambiar alias
python experiments/retrain_challenger.py --etapa semillas   # comparación con las semillas 42 a 45
python experiments/retrain_challenger.py --metrica f1       # decide con F1 en vez de ROC-AUC
```

Variables de entorno, servidor y datos: las mismas que `hyperparam_search.py`. Entrenar y evaluar tardan unos 10
segundos (medido) y la comparación por semillas menos de un minuto, con 14 núcleos.

## Cómo decide

Este script compara champion y challenger **en el test**, igual que el DAG `retrain_the_model` de la cátedra, que evalúa
los dos modelos con los datos de prueba (decisión D14). **Ningún umbral se elige con el test:** el de cada modelo
sale de la etiqueta `umbral` de su versión (que viene de `configs/model.yaml`), y se fijó con predicciones fuera de fold del
train.

La elección del modelo que se sirve la hace otro script, `experiments/compare_models.py`, con el procedimiento del TP de
Aprendizaje de Máquina (validación cruzada sobre el train y test una sola vez). Son dos usos distintos y con estos datos
ganan el mismo modelo.

La etapa `semillas` repite la comparación con las semillas 42 a 45: la semilla cambia el azar del modelo y del preprocesador
y se mide en el test.

## Qué deja en MLflow

- Un run `Challenger_run_<fecha>` con los parámetros y las métricas del challenger en el test.
- En la etapa `comparar` (o `evaluar`), sobre ese mismo run: `test_roc_auc` y `test_f1_umbral` de champion, challenger y regla
  basal, el parámetro `Winner` y la métrica de decisión.
- En la etapa `semillas`, un run `Semillas_<fecha>` con las métricas por semilla y sus medias y desvíos.
- Cada versión de `<nombre>_prod` guarda su umbral como tag: la API tiene que leerlo de ahí, porque el champion puede
  cambiar de modelo y cada uno tiene su umbral (0,14 el Random Forest, 0,13 la regresión logística).

## El DAG de Airflow

El DAG tiene `max_active_runs=1`: no corren dos reentrenamientos a la vez. Si se dispara una segunda corrida mientras la primera está en
curso, queda en cola (estado `queued`) y arranca cuando la primera termina. Así no se pisan los alias `champion` y `challenger`. No se
cancela: un pedido duplicado vuelve a entrenar después, con los mismos datos y para obtener el mismo resultado. Queda como
**mejora pendiente** no reentrenar si no hay datos nuevos desde el último entrenamiento: una tarea al comienzo del DAG que corte la
ejecución en ese caso, que es lo que se habló en la clase 7 sobre no entrenar dos veces lo mismo. Acá se eligió la cola, que es una
línea y alcanza para que no se pisen los alias.

`airflow/dags/retrain_model.py` orquesta los pasos como **cinco tareas en serie**, con los nombres del DAG de la cátedra
(`train_the_challenger_model`) más las que separan la verificación, la comparación y la promoción. Cada tarea es un
`@task.virtualenv` con **Python 3.12** (el de la imagen de Airflow y el de la imagen de la API) y las versiones fijadas, que son
las del entorno con que se guardó el modelo: como el modelo se guarda con cloudpickle, entrenarlo y cargarlo con la misma versión de
Python evita que no se pueda cargar. Las tareas no importan `airflow`: las variables llegan como argumentos con plantillas de
Jinja (`var.value`).

```
verify_data ──► train_the_challenger_model ──► train_the_logistic_regression ──► compare_champion_challenger ──► promote_if_wins
(datos del ETL   (Random Forest: búsqueda de     (regresión logística)             (champion, challengers y        (promueve o descarta
 en MinIO)        hiperparámetros)                                                  heurística; decide)              según la decisión)
```

Las tareas de entrenamiento van en serie: si todavía no hay champion, la búsqueda del Random Forest lo deja y recién entonces se
entrena la regresión logística. La comparación y la promoción están separadas: `compare_champion_challenger` no cambia ningún
alias y le pasa la decisión (un diccionario) a `promote_if_wins` por el XCom de Airflow, así que en la interfaz se ve en qué paso
quedó cada cosa.

Para que corra en el stack del grupo hace falta, y hay que confirmarlo con quien arma la infraestructura:

- Las carpetas `experiments/`, `src/` y `configs/` del proyecto montadas en los contenedores de Airflow, en solo lectura, en
  `/opt/proyecto/` (volúmenes de `x-airflow-common` en el `docker-compose.yaml`), fuera de `/opt/airflow/`, que `airflow-init` recorre
  con `chown -R` y falla en carpetas de solo lectura. Están fuera de `dags/`, así que el
  procesador de DAG no intenta importar los scripts.
- Nada en la imagen: las versiones de la lista `REQUIREMENTS` del DAG se instalan en el virtualenv de cada tarea. Los virtualenvs se guardan en
  `/tmp/venv_cache` (`venv_cache_path`, como en `check_virtualenv`): solo la primera corrida tarda más; las siguientes los reusan.
- `AIRFLOW_UID=50000` en el `.env` del stack, el valor de la cátedra. Con 501 (el usuario de la Mac) las tareas con virtualenv
  fallan: `uv` no puede crear su caché en `/tmp/.cache/uv`. Pasa también con los DAG de la cátedra.
- Las variables del grupo en `airflow/secrets/variables.yaml` (`processed_data_path`, `model_name`, `mlflow_experiment_name` y
  `mlflow_tracking_uri`) y una más, `ruta_experimentos: "/opt/proyecto/experiments"`, con la carpeta de los scripts. `retrain_intentos` es opcional (por defecto
  30). Las credenciales de MinIO ya están en el entorno de los contenedores.
- Correr antes el DAG de ETL para que los datos sean nuevos. No hace falta un champion previo: si no hay, el modelo entrenado
  queda como champion.

**Qué se verificó:**

- **El 1/12/2026**, en el stack del grupo (Airflow, MLflow y MinIO del compose de `main`, con los montajes y la variable
  `ruta_experimentos` de arriba), con el DAG de **cinco tareas en Python 3.12** y el champion v9 (Random Forest, 0,6777 en el
  test): las cinco tareas terminaron en verde en unos 5 minutos y medio (la búsqueda, casi 5). `verify_data` leyó el
  train (71.583 filas) y el test (30.180); la comparación dio `champion 0.6777 | challenger 0.6777 | challenger_logistica 0.6652 |
  heuristica 0.6028 | gana Champion` y `promote_if_wins` mantuvo el champion v9 y quitó los alias de challenger.
- Las etapas `verificar`, `comparar` y `promover` tienen 12 tests (`tests/test_retrain_challenger.py`) con modelos de juguete: un
  challenger mejor, uno peor, un empate, sin challengers, la decisión pasada por JSON y el aviso si el alias cambió. No usan MinIO.
- **El 30/11/2026**, con la versión anterior del DAG (tres tareas, Python 3.13): sin champion (primera vez), el Random Forest quedó
  directamente como champion y la regresión logística se comparó contra él y contra la heurística: `champion 0.6764 |
  challenger_logistica 0.6652 | heuristica 0.6028 | gana Champion` (5 intentos, 1 minuto y medio). En otra corrida el Random Forest
  sacó 0,6777 contra 0,6774 y fue promovido. Esos casos no se repitieron con las cinco tareas.
- La heurística (regla basal) dio 0,6028 en el test, como la notebook.

**Qué no se verificó:** en la Mac del docente. **Importante:** el champion tiene que entrenarse con los datos que deja el DAG de
ETL. Un champion entrenado con otra versión de los datos (códigos en lugar de nombres en `discharge_disposition_id` y
`admission_source_id`) rindió 0,6412 sobre el test del ETL, y el challenger lo reemplazó.

## Cómo mostrar los casos en que gana un challenger y en que la heurística lo frena

Con el champion de verdad el challenger casi siempre empata (es el mismo algoritmo, con la misma semilla y los mismos datos), así
que para la demostración se arma a propósito un champion débil, con un modelo de prueba aparte (`demo_gana`) que no toca el
registro real. La opción `--promover` de `hyperparam_search.py` fuerza que ese modelo débil quede como champion, y `--challenger`
deja al modelo nuevo como challenger, que es lo que hace la tarea `train_the_challenger_model` del DAG:

```bash
python experiments/hyperparam_search.py --train s3://data/processed/train.parquet --intentos 1 --submuestreo 0.05 \
    --promover --nombre-modelo demo_gana
python experiments/hyperparam_search.py --train s3://data/processed/train.parquet --intentos 5 \
    --challenger --nombre-modelo demo_gana
python experiments/retrain_challenger.py --etapa evaluar --train s3://data/processed/train.parquet \
    --test s3://data/processed/test.parquet --nombre-modelo demo_gana
```

Resultado medido el 30/11/2026 en el stack del grupo: `champion 0.6495 | challenger 0.6763 | heuristica 0.6028 | gana challenger`. El alias
`champion` pasó a la versión 2 y se quitaron los alias de challenger.

Para mostrar que la heurística frena la promoción se usa un champion todavía más débil (`--submuestreo 0.01`) y un challenger
mejor que él pero peor que la heurística (`--submuestreo 0.015`). Resultado medido: `champion 0.5604 | challenger 0.5764 | heuristica
0.6028 | gana Champion (el mejor challenger no supera a la heurística)`. El challenger le ganó al champion, pero no se promovió. Los
valores exactos pueden variar un poco con los datos; si el challenger no queda entre el champion y la heurística, se prueba con otro
submuestreo. Para repetir un caso desde cero se borra el modelo de prueba en la interfaz de MLflow.

## Estado

- Probado en el stack del grupo con el DAG de cinco tareas en Python 3.12 y un champion previo (el champion se mantiene), y con
  tests propios de las etapas `verificar`, `comparar` y `promover`.
- Probado en el stack del grupo, con la versión anterior del DAG (tres tareas), sin champion previo, y con la demostración del
  caso en que gana el challenger y del caso en que la heurística frena la promoción.
- Sin probar con las cinco tareas: el caso sin champion previo y la demostración con un champion débil. Sin probar: la Mac del
  docente.
