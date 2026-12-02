"""Lectura del lote y clave de cada fila para la predicción por lotes.

Son las dos reglas que el flujo de Metaflow y la notebook tienen que cumplir igual para que la clave de Valkey coincida:
las categóricas se leen como texto y la clave es el SHA-256 de los valores de la fila. Están acá, sin Metaflow,
para poder probarlas con tests.
"""
import hashlib

import pandas as pd


def tipos_de_lectura(feat: dict, columnas: list) -> dict:
    """Tipo con que se lee cada columna del CSV: texto para todo lo que no sea numérico del modelo.

    Al volver de un CSV, pandas lee como número cualquier columna cuyos valores parezcan números (por ejemplo, una
    columna de categorías "0", "1" que en ese lote no trae ninguna "3 o mas"). El modelo se entrenó con las categóricas
    como texto y con enteros no las reconoce: da otras probabilidades y no avisa.

    Tampoco hay que dejar que pandas convierta en dato faltante los textos «NULL», «NA» o «None»: «NULL» es una
    categoría de `discharge_disposition_id` y de `admission_source_id` en los datos del ETL (la tienen 1.129 y 1.965 de
    los 30.180 encuentros de prueba), y como `NaN` el modelo la trata distinto y la clave del hash deja de coincidir con
    la de la API.

    Args:
        feat: contenido de configs/features.yaml.
        columnas: columnas que recibe el modelo.

    Returns:
        Diccionario columna -> `str` para las categóricas; las numéricas no se incluyen.
    """
    return {c: str for c in columnas if c not in feat["numericas"]}


def leer_lote(ruta, feat: dict, columnas: list) -> pd.DataFrame:
    """Lee el CSV del lote con los tipos que espera el modelo.

    Args:
        ruta: archivo CSV con las variables de entrada.
        feat: contenido de configs/features.yaml.
        columnas: columnas que recibe el modelo.

    Returns:
        DataFrame con las categóricas como texto.
    """
    return pd.read_csv(ruta, dtype=tipos_de_lectura(feat, columnas), keep_default_na=False)


def clave_de_fila(valores) -> str:
    """Clave de Valkey de una fila: SHA-256 de sus valores separados por espacios.

    Los decimales se redondean a 2 cifras y el resto se deja como está; "7" y 7 se escriben igual.

    Args:
        valores: valores de la fila, en el orden de las columnas.

    Returns:
        Hash hexadecimal de 64 caracteres.
    """
    texto = " ".join(str(round(x, 2) if isinstance(x, float) else x) for x in valores)
    return hashlib.sha256(texto.encode()).hexdigest()


ETIQUETAS = {0: "no reingresa", 1: "reingresa en 30 dias"}


def etiqueta_basal(regla, valores, columnas: list) -> str:
    """Predicción de la regla basal para una entrada que no está en Valkey.

    La regla basal (`readmission.baseline.ReglaBasal`) solo mira las internaciones previas del paciente: es una
    respuesta barata y peor que la del champion, para una entrada que el lote no cubrió.

    Args:
        regla: `ReglaBasal` ya ajustada con el conjunto de entrenamiento.
        valores: valores de la entrada, en el orden de `columnas`.
        columnas: nombres de las columnas de la entrada.

    Returns:
        `"no reingresa"` o `"reingresa en 30 dias"`, las mismas etiquetas que guarda el flujo.
    """
    entrada = pd.DataFrame([list(valores)], columns=columnas)
    return ETIQUETAS[int(regla.predict(entrada)[0])]
