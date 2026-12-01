"""Frontend del servicio de reingreso hospitalario temprano en pacientes diabeticos.

Arma un formulario con las 18 variables de entrada del modelo a partir del
data.json que deja el DAG etl_diabetes en MinIO, envia el paciente a la API
(POST /predict) y muestra la probabilidad de reingreso, la clase y el umbral.

Con MODO_SIMULADO=1 devuelve una respuesta de prueba armada con la regla basal
(internaciones previas), sin llamar a la API. Sirve para probar el formulario
cuando la API o el modelo no estan disponibles.
"""

import json
import os

import boto3
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://fastapi:8800")
DATA_INFO_PATH = os.getenv("DATA_INFO_PATH", "s3://data/data_info/data.json")
MODO_SIMULADO = os.getenv("MODO_SIMULADO", "0") == "1"
API_KEY = os.getenv("API_KEY", "")

# Nombres para mostrar en el formulario. Las claves son las columnas que espera la API.
ETIQUETAS = {
    "age": "Edad",
    "time_in_hospital": "Días de internación",
    "num_lab_procedures": "Cantidad de análisis de laboratorio",
    "num_medications": "Cantidad de medicamentos",
    "number_diagnoses": "Cantidad de diagnósticos",
    "number_inpatient_disc": "Internaciones en el año previo",
    "number_emergency_disc": "Consultas de emergencia en el año previo",
    "patient_nbr_ordinal": "Encuentros previos del paciente en el dataset",
    "discharge_disposition_id": "Destino al alta",
    "admission_source_id": "Origen de la admisión",
    "medical_specialty": "Especialidad del médico",
    "payer_code": "Cobertura",
    "diag_1": "Diagnóstico principal",
    "diag_2": "Diagnóstico secundario",
    "diag_3": "Diagnóstico adicional",
    "A1Cresult": "Resultado de HbA1c",
    "familia_insulina": "Insulina",
    "familia_biguanidas": "Biguanidas (metformina)",
}


@st.cache_data(ttl=600)
def leer_data_info(ruta: str) -> dict:
    """Lee de MinIO el data.json con columnas, categorias y rangos de las variables.

    Args:
        ruta: ruta en S3 del data.json.

    Returns:
        Contenido del data.json.
    """
    bucket, key = ruta.replace("s3://", "").split("/", 1)
    objeto = boto3.client("s3").get_object(Bucket=bucket, Key=key)
    return json.loads(objeto["Body"].read())


def respuesta_simulada(paciente: dict) -> dict:
    """Respuesta de prueba con la regla basal: mas internaciones previas, mas riesgo.

    Solo sirve para probar el frontend sin la API; no es una prediccion del modelo.
    """
    niveles = ["0", "1", "2", "3 o mas"]
    nivel = niveles.index(paciente["number_inpatient_disc"])
    return {
        "probabilidad": round(nivel / (len(niveles) - 1), 2),
        "clase": int(nivel >= 1),
        "umbral": 1 / (len(niveles) - 1),
        "version_modelo": "simulada (regla basal)",
    }


def explicar_error_422(detalle: list) -> list:
    """Pasa los errores de validacion de la API a mensajes para el usuario."""
    mensajes = []
    for error in detalle:
        campo = error.get("loc", ["", "campo desconocido"])[-1]
        mensajes.append(f"{ETIQUETAS.get(campo, campo)}: {error.get('msg', 'valor no válido')}")
    return mensajes


st.set_page_config(page_title="Reingreso hospitalario", layout="wide")
st.title("Riesgo de reingreso hospitalario temprano")
st.write("Cargá los datos de la internación de un paciente diabético para estimar "
         "la probabilidad de que vuelva a internarse dentro de los 30 días.")
if MODO_SIMULADO:
    st.info("Modo simulado: la respuesta sale de la regla basal y no del modelo.")

try:
    info = leer_data_info(DATA_INFO_PATH)
except Exception as error:
    st.error("No se pudo leer el data.json desde MinIO. Corré el DAG etl_diabetes "
             f"y volvé a intentar. Detalle: {error}")
    st.stop()

variables = [c for c in info["columnas"] if c != info["id_grupo"]]
paciente = {}
with st.form("paciente"):
    columnas_formulario = st.columns(3)
    for i, variable in enumerate(variables):
        with columnas_formulario[i % 3]:
            etiqueta = ETIQUETAS.get(variable, variable)
            if variable in info["columnas_numericas"]:
                # Un data.json de una corrida anterior del ETL puede no traer los rangos:
                # en ese caso el campo queda sin limites y la API es la que valida.
                rango = info.get("rangos", {}).get(variable)
                if rango:
                    paciente[variable] = st.number_input(
                        etiqueta, min_value=rango["min"], max_value=rango["max"],
                        value=rango["mediana"], step=1)
                else:
                    paciente[variable] = st.number_input(etiqueta, min_value=0, value=1, step=1)
            else:
                opciones = info["categorias"][variable]
                por_defecto = info.get("categoria_mas_frecuente", {}).get(variable)
                indice = opciones.index(por_defecto) if por_defecto in opciones else 0
                paciente[variable] = st.selectbox(etiqueta, opciones, index=indice)
    enviado = st.form_submit_button("Predecir")

if enviado:
    if MODO_SIMULADO:
        resultado = respuesta_simulada(paciente)
    else:
        try:
            respuesta = requests.post(f"{API_URL}/predict", json=paciente, timeout=15,
                                      headers={"X-API-Key": API_KEY})
        except requests.exceptions.RequestException:
            st.error(f"La API no responde en {API_URL}. Revisá que el contenedor "
                     "fastapi esté levantado.")
            st.stop()
        if respuesta.status_code == 401:
            st.error("La API rechazó la llave de acceso. Revisá que API_KEY esté definida "
                     "en el .env y que los contenedores se hayan levantado con ese valor.")
            st.stop()
        if respuesta.status_code == 503:
            st.error("La API está levantada pero todavía no tiene un modelo para responder. "
                     "Hace falta un modelo con el alias champion en MLflow, que deja el "
                     "entrenamiento. Detalle de la API:")
            st.caption(respuesta.json().get("detail", respuesta.text))
            st.stop()
        if respuesta.status_code == 422:
            st.error("La API rechazó algunos datos:")
            for mensaje in explicar_error_422(respuesta.json().get("detail", [])):
                st.write(f"* {mensaje}")
            st.stop()
        if respuesta.status_code != 200:
            st.error(f"La API respondió con el código {respuesta.status_code}: {respuesta.text}")
            st.stop()
        resultado = respuesta.json()

    probabilidad = resultado["probabilidad"]
    reingresa = resultado["clase"] == 1
    col1, col2, col3 = st.columns(3)
    col1.metric("Probabilidad de reingreso", f"{probabilidad:.0%}")
    col2.metric("Clasificación", "Reingreso probable" if reingresa else "Reingreso poco probable")
    col3.metric("Umbral de decisión", f"{resultado['umbral']:.2f}")
    st.caption(f"Modelo: {resultado.get('version_modelo', 'sin informar')}")
