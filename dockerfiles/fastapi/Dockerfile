# Se construye desde la raíz del repo (ver docker-compose.yaml) para poder copiar
# el paquete readmission y configs/, que hacen falta para cargar el modelo.
# Python 3.13, la misma versión con que se entrena: el modelo se guarda con
# cloudpickle y puede no cargar con otra versión.
FROM python:3.13-slim

WORKDIR /app

RUN apt-get update \
  && apt-get install -y --no-install-recommends curl \
  && rm -rf /var/lib/apt/lists/*

COPY dockerfiles/fastapi/requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt

COPY src/ /app/src/
COPY configs/ /app/configs/
COPY dockerfiles/fastapi/app.py /app/app.py

ENV PYTHONPATH=/app/src

EXPOSE 8800
