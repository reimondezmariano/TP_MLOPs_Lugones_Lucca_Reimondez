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

#### Cambiado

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
