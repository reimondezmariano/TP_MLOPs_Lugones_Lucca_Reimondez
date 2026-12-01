# Predicción por lotes

Carpeta: `batch/`. Es el hands-on de la clase 5 de la cátedra (`aprendizaje_maquina_II-main/clase5/hands_on/`) con el modelo y los
datos de este proyecto. La guía de uso está en `batch/README.md`; acá se explica qué es y qué se verificó.

## Qué problema resuelve

La API contesta de a un paciente, al instante. Cuando hay que procesar muchos pacientes acumulados y la respuesta no hace falta
en el momento (por ejemplo, todos los que recibieron el alta en la semana), conviene predecir todos juntos, guardar las
predicciones y consultarlas después. Es el modo "por lotes" de las diapositivas de la clase 5: se ejecuta periódicamente y está
optimizado para alto rendimiento y no para baja latencia.

## Cómo es el ejemplo de la cátedra

Un flujo de Metaflow (`metaflow/batch_processing.py`) con los pasos `start`, `load_data` y `load_model` en paralelo,
`batch_processing`, `ingest_valkey` y `end`. Los datos y el modelo están en el bucket `batch` de MinIO y las predicciones van a
Valkey, con el hash SHA-256 de la entrada como clave y la clase como valor. Una notebook (`notebook_redis_out/redis_out.ipynb`)
las consulta por el hash y devuelve un valor por defecto si la entrada no está.

Todo eso se conserva. Solo cambia lo que obliga a usar este modelo y estos datos (tabla en `batch/README.md`): el modelo
es el `champion` del registro de MLflow con el umbral de su versión, las etiquetas son `no reingresa` y `reingresa en 30 dias`, y
el hash redondea solo los números decimales porque este conjunto tiene enteros y categorías, y en lugar del compose propio del ejemplo se usan el MinIO y el Valkey del stack del proyecto.

## Flujo

```
exportar_champion.py  ->  batch_x.csv, batch_y.csv, model.pkl, umbral.txt
        │
        ▼   --subir: carga los archivos al bucket `batch` de MinIO (stack del proyecto)
start -> load_data  ─┐
      -> load_model ─┴-> batch_processing -> ingest_valkey (Valkey) -> end
                                                   │
                                  notebook_redis_out/redis_out.ipynb: consulta por hash
```

## Qué se obtiene con los datos del TP

Con el conjunto de prueba de 30.180 encuentros y el champion registrado (Random Forest de 300 árboles, umbral 0,14), el flujo completo tarda
unos 8 segundos. Quedan 30.180 claves en Valkey (no hay hashes repetidos) y la predicción guardada coincide con la
que da la API del grupo (probado con 300 encuentros al azar y con los datos que deja el DAG de ETL: 300 de 300). El 21,8 % de los encuentros queda como `reingresa en 30 dias`. La notebook encontró la clave de las
2.000 filas que se le probaron.

## Cosas que hay que saber

- **Valkey del stack:** las predicciones van a la base 1, porque la 0 la usa Celery (Airflow). El bucket `batch` lo crea el
  stack vacío y `exportar_champion.py --subir` lo llena.
- **El hash de la clave** convierte los valores en texto. Las diapositivas dicen que no es lo más seguro con números decimales y
  recomiendan un id por entrada; el ejemplo y esta versión usan el hash. Con estos datos el riesgo de los decimales no existe: las 18
  variables son enteros o categorías, sin ningún decimal, así que el redondeo del flujo y de la notebook (`round(x, 2)`, que solo
  actúa sobre decimales) no cambia ninguna clave. Usar un id (`encounter_id`) sería más seguro, pero hoy el DAG `etl_diabetes` no lo
  conserva en `train.parquet` ni en `test.parquet`: habría que pedirle a Florencia que lo agregue al test del ETL.
- **Las entradas que no están en Valkey** las responde la regla basal (`readmission.baseline.ReglaBasal`, que solo mira las
  internaciones previas del paciente), ajustada en la notebook con `s3://data/processed/train.parquet`. Es una respuesta peor que
  la del champion (0,603 de ROC-AUC en el test contra 0,677), pero siempre contesta; no hay que presentarla como predicción del
  modelo. Antes la notebook devolvía siempre `no reingresa`. Si la clave de la notebook no coincide con la del flujo, todas las
  consultas caen en la regla basal sin avisar.
- **Las categóricas hay que leerlas como texto.** El modelo se entrenó con las categóricas como texto, pero pandas lee como
  número cualquier columna del CSV cuyos valores parezcan números (por ejemplo `number_emergency_disc` en un lote sin ningún
  «3 o mas»), y con números el modelo no reconoce las categorías: da otras probabilidades y no avisa. Con datos que traían
  los códigos numéricos de `discharge_disposition_id` y `admission_source_id`, la clase cambiaba en 27 de 300 encuentros
  respecto de la API. Con los datos del ETL del grupo (que usa nombres) el problema no aparece hoy, pero `load_data` igual lee
  como número solo las cuatro numéricas del modelo y todo lo demás como texto. Un error de este tipo no da ningún aviso: la
  comparación contra el champion con los mismos datos mal leídos coincide igual, y solo se vio al comparar contra la API.
- **«NULL» es una categoría, no un dato faltante.** `discharge_disposition_id` y `admission_source_id` traen el texto `NULL` del
  dataset de UCI (1.129 y 1.965 de los 30.180 encuentros de prueba). `pd.read_csv` lo convierte por defecto en `NaN`: el modelo
  lo trata distinto que al texto y la clave del hash deja de coincidir con la que arma quien consulta. `leer_lote` usa
  `keep_default_na=False` y la notebook también. Se vio al comparar contra la API con filas que traen `NULL`.
- **No se miden métricas de acierto:** en una predicción por lotes real todavía no se sabe quién reingresó.


## Estado

- **Verificado (1/12/2026, Python 3.12, stack del proyecto con el main de ese día):** `exportar_champion.py --subir` carga los
  cuatro archivos al bucket `batch`; el flujo corre completo en unos 7 segundos y deja 30.180 claves en la base 1 de Valkey (la 0
  queda para Celery); la predicción guardada coincide con la de la API (con su llave `X-API-Key`) en 300 de 300 encuentros al azar,
  50 de ellos con `NULL`; la notebook se ejecutó, consultó 200 entradas y, con una entrada que el lote no cubre, la regla basal respondió «no reingresa» con 0 internaciones previas y «reingresa en 30 dias» con 3 o más. `tests/test_batch_lote.py` (8 tests) y Pylint 10/10.
- **No verificado:** el flujo no se probó con otra versión de Python ni fuera del stack del proyecto.
