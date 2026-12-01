# Contrato de la API

Define qué recibe y qué devuelve la API de predicción. Lo usan el frontend (`frontend/app.py`) y cualquier cliente que consulte el modelo. Los nombres de los campos son los mismos que las columnas de `data.json`, así que un paciente armado a partir de ese archivo se manda tal cual.

- Dirección: `http://localhost:8800` desde la máquina, `http://fastapi:8800` desde otro contenedor.
- Documentación interactiva: `http://localhost:8800/docs`.
- Modelo: `models:/reingreso_diabetes_rf_prod@champion` en MLflow.

## Endpoints

| Método | Ruta | Qué hace |
|---|---|---|
| `GET` | `/` | Estado del servicio y versión del modelo cargado |
| `POST` | `/predict` | Predice el reingreso temprano de un paciente |

## Llave de acceso

`POST /predict` pide una llave en el encabezado `X-API-Key`, la que define `API_KEY` en el `.env`. `GET /` no la pide, para que funcione el chequeo de salud del contenedor. En `/docs`, la llave se carga con el botón **Authorize**.

```bash
curl -X POST http://localhost:8800/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <valor de API_KEY>" \
  -d @paciente.json
```

## Entrada de `POST /predict`

Un objeto JSON con exactamente las 18 variables. No se aceptan campos de más ni faltantes. `patient_nbr` no se pide: la API lo completa con 0, porque el modelo solo lo usa para agrupar durante el entrenamiento y al predecir no cambia el resultado.

### Numéricas

Enteros. Los límites son el mínimo y el máximo vistos en train, que el DAG `etl_diabetes` guarda en `rangos` del `data.json`. La API los lee de ahí al arrancar, así que si cambian los datos cambia la validación sin tocar código. Los valores de la tabla son los del dataset actual.

| Campo | Qué es | Mínimo | Máximo |
|---|---|---|---|
| `time_in_hospital` | Días de internación | 1 | 14 |
| `num_lab_procedures` | Análisis de laboratorio | 1 | 132 |
| `num_medications` | Medicamentos distintos | 1 | 81 |
| `number_diagnoses` | Diagnósticos cargados | 1 | 16 |

### Categóricas con valores fijos

| Campo | Qué es | Valores permitidos |
|---|---|---|
| `age` | Rango de edad | `[0-10)`, `[10-20)`, `[20-30)`, `[30-40)`, `[40-50)`, `[50-60)`, `[60-70)`, `[70-80)`, `[80-90)`, `[90-100)` |
| `patient_nbr_ordinal` | Encuentros previos del paciente | `0`, `1`, `2`, `3`, `4`, `5 o mas` |
| `number_emergency_disc` | Consultas de emergencia en el año previo | `0`, `1`, `2`, `3 o mas` |
| `number_inpatient_disc` | Internaciones en el año previo | `0`, `1`, `2`, `3 o mas` |
| `A1Cresult` | Resultado de HbA1c | `>7`, `>8`, `No medido`, `Norm` |
| `familia_insulina` | Cambio en insulina | `Down`, `No`, `Steady`, `Up` |
| `familia_biguanidas` | Cambio en biguanidas | `Down`, `No`, `Steady`, `Up` |
| `diag_1`, `diag_2`, `diag_3` | Grupo del diagnóstico principal, secundario y adicional | `Causas externas`, `Circulatorio`, `Diabetes`, `Digestivo`, `Factores de salud`, `Genitourinario`, `Lesiones/cirugia traumatologica`, `Musculoesqueletico`, `Neoplasias`, `Otro`, `Respiratorio`, `Sin_diagnostico` |

Los valores van como texto, también los que parecen números: `"0"`, no `0`.

### Categóricas con muchos valores

Estos campos aceptan solo las categorías vistas en train, que están en `categorias` del `data.json`. La API las lee de ahí al arrancar.

| Campo | Qué es | Ejemplos |
|---|---|---|
| `medical_specialty` | Especialidad del médico que admite | `InternalMedicine`, `Cardiology`, `Faltante` |
| `payer_code` | Cobertura | `MC`, `HM`, `Faltante` |
| `discharge_disposition_id` | Destino al alta | `Discharged to home`, `Discharged/transferred to SNF` |
| `admission_source_id` | Origen de la admisión | `Emergency Room`, `Physician Referral` |

`Faltante` indica que el dato no estaba cargado en el registro original.

### Ejemplo

```json
{
  "time_in_hospital": 4,
  "num_lab_procedures": 44,
  "num_medications": 16,
  "number_diagnoses": 9,
  "age": "[70-80)",
  "patient_nbr_ordinal": "1",
  "number_emergency_disc": "0",
  "number_inpatient_disc": "1",
  "A1Cresult": "No medido",
  "familia_insulina": "Steady",
  "familia_biguanidas": "No",
  "diag_1": "Circulatorio",
  "diag_2": "Diabetes",
  "diag_3": "Circulatorio",
  "medical_specialty": "InternalMedicine",
  "payer_code": "MC",
  "discharge_disposition_id": "Discharged to home",
  "admission_source_id": "Emergency Room"
}
```

## Salida de `POST /predict`

| Campo | Tipo | Qué es |
|---|---|---|
| `probabilidad` | número entre 0 y 1 | Probabilidad de reingreso dentro de los 30 días, redondeada a 4 decimales |
| `clase` | 0 o 1 | 1 si `probabilidad` es mayor o igual que `umbral` |
| `umbral` | número entre 0 y 1 | Umbral de decisión de la versión cargada, leído de su etiqueta `umbral` en MLflow |
| `version_modelo` | texto | Nombre y versión del modelo que respondió |

### Ejemplo

```json
{
  "probabilidad": 0.1834,
  "clase": 1,
  "umbral": 0.14,
  "version_modelo": "reingreso_diabetes_rf_prod v3"
}
```

## Salida de `GET /`

```json
{
  "servicio": "Predicción de reingreso hospitalario temprano",
  "modelo_cargado": true,
  "version_modelo": "reingreso_diabetes_rf_prod v3",
  "umbral": 0.14
}
```

Si el modelo no se pudo cargar, `modelo_cargado` es `false` y `version_modelo` y `umbral` son `null`.

## Errores

| Código | Cuándo | Cuerpo |
|---|---|---|
| `401` | Falta el encabezado `X-API-Key` o la llave no es válida | `{"detail": "<motivo en lenguaje claro>"}` |
| `422` | Falta un campo, sobra un campo, un tipo no corresponde, un número está fuera de rango o una categoría no es válida | Formato estándar de FastAPI: una lista en `detail`, con el campo en `loc` y el motivo en `msg` |
| `503` | MLflow no responde o no hay un modelo con el alias `champion` | `{"detail": "<motivo en lenguaje claro>"}` |

Ejemplo de `422`, con una edad que no existe:

```json
{
  "detail": [
    {
      "type": "literal_error",
      "loc": ["body", "age"],
      "msg": "Input should be '[0-10)', '[10-20)', '[20-30)', '[30-40)', '[40-50)', '[50-60)', '[60-70)', '[70-80)', '[80-90)' or '[90-100)'",
      "input": "[100-110)"
    }
  ]
}
```

El último elemento de `loc` es el nombre del campo, que el frontend usa para mostrar el error.
