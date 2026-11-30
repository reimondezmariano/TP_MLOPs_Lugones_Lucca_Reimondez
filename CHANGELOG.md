# Cambios

Qué cambió entre una entrega y la siguiente. Cada línea indica el pull request. El detalle de la entrega parcial está en
[docs/avance.md](docs/avance.md).

## Entrega final (desde la entrega parcial del 22/11/2026)

Lo que figura acá es lo que ya está en `main`. Lo que falta para la entrega final está al final de este archivo.

### Agregado

- **API de predicción** (#15, #14): `POST /predict` con validación de las 18 variables según `data.json`, carga del `champion` de
  MLflow con su umbral, y recarga automática cuando otro modelo pasa a tener el alias. Contrato en
  [docs/contrato_api.md](docs/contrato_api.md).
- **Frontend en Streamlit** (#12): formulario con las 18 variables, armado a partir de `data.json`, y servicio en el
  `docker-compose.yaml`. Con `MODO_SIMULADO=1` (el valor por defecto) responde con la regla basal sin llamar a la API.
- **Validaciones en el ETL** (#11): el DAG `etl_diabetes` controla filas, columnas y objetivo antes de guardar, y `data.json` suma
  los rangos de las variables numéricas y los valores más frecuentes.
- **Pruebas.** Tests del paquete `readmission` (#13) y de la búsqueda de hiperparámetros (#17): la decisión de promover, el
  submuestreo por paciente, los argumentos y el recorrido completo contra un MLflow local.
- Opción `--promover` en `experiments/hyperparam_search.py` (#17).
- Este CHANGELOG y la sección «Entrenar y servir el modelo» del README.

### Cambiado

- **La búsqueda de hiperparámetros ya no pisa al champion** (#17). Antes dejaba siempre el modelo nuevo como `champion`, y una
  corrida corta (`--intentos 3 --submuestreo 0.3`) reemplazaba al champion bueno por uno entrenado con menos datos. Ahora el modelo
  nuevo se registra siempre, pero solo recibe el alias si no había champion o si lo supera en el test (nunca con `--submuestreo`).
  Cada versión guarda `promovido` y `motivo_promocion`.
- Si el test no se puede leer, la búsqueda lo informa como error y la versión queda con `test_evaluado=False`, en lugar de seguir
  con un aviso (#17).
- El umbral de decisión se guarda en la etiqueta de la versión redondeado (`0.14`) (#17).
- `experiments/hyperparam_search.py` se dividió en funciones de una sola tarea y pasó de 3,56 a 10 en pylint, con un `.pylintrc`
  de 120 columnas (#17).
- Los datos originales del ETL se guardan en una carpeta por corrida y no se pisan las corridas anteriores (#11).
- La imagen de la API usa Python 3.13, la misma versión con que se entrena el modelo (#15).
- README: el entorno local se crea con `uv venv` en lugar de `uv sync` (el repo no tiene `pyproject.toml`), se explica cómo
  ejecutar el ETL y la búsqueda, y Streamlit figura en el diagrama y en la tabla de interfaces.

### Corregido

- El README mencionaba carpetas que no existen (`batch/`, `data/`, `dockerfiles/fastapi/files/`) y un DAG que todavía no está
  (`retrain_model`), y decía que el ETL cargaba un CSV local cuando lo descarga de UCI.

### Quitado

- `notebooks/TP_FINAL_OAA/` (#18): la notebook de casi 4 MB, el CSV completo de 19 MB y los resultados de la carrera de
  hiperparámetros. El pipeline no los usa, y sus resultados quedaron en `configs/model.yaml`.

## Falta para la entrega final

- Entrenar el modelo dentro del flujo orquestado: un DAG `retrain_model` que entrene, compare contra el champion vigente y promueva
  solo si mejora.
- Alinear la versión de Python de las tareas de Airflow con la de la API.
- Predicción por lotes con Metaflow y Valkey, y comparación de modelos.

## Entrega parcial (22/11/2026)

- Infraestructura en contenedores: Airflow 3.0.2 con Celery, MLflow, MinIO, PostgreSQL y Valkey, con las credenciales en el `.env`.
- DAG `etl_diabetes` y paquete `readmission` con el preprocesador de las 18 variables y la regla basal (#5, #6).
- Búsqueda de hiperparámetros del Random Forest con Optuna y MLflow, que registra el modelo `champion`.
- Documento de avance (#7, #8, #9) y README.
