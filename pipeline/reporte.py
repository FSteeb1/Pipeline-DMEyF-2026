"""Reporte acumulativo.

- reportes/metricas.csv: una fila por mes corrido, mes medido, modelo y métrica. El mes medido puede no ser
  el corrido: la ganancia de 202001 se calcula al correr 202003.
- reportes/curvas_ganancia.csv: la curva de ganancia de cada modelo en cada mes medido, cada 100 envíos.
El dashboard (pipeline/dashboard.py) se arma a partir de estas tablas.
"""
from pathlib import Path

import pandas as pd

from pipeline.validacion_datos import guardar

METRICAS = Path("reportes/metricas.csv")
COLUMNAS = ["mes_corrida", "mes", "modelo", "metrica", "valor"]
CURVAS = Path("reportes/curvas_ganancia.csv")


def agregar_metricas(mes_corrida, filas):
    """filas: lista de (mes, modelo, metrica, valor). Reemplaza las filas previas de esa corrida y esos meses."""
    nuevas = pd.DataFrame([(mes_corrida, *fila) for fila in filas], columns=COLUMNAS)
    if METRICAS.exists():
        previas = pd.read_csv(METRICAS)
        repetidas = (previas["mes_corrida"] == mes_corrida) & previas["mes"].isin(nuevas["mes"].unique())
        nuevas = pd.concat([previas[~repetidas], nuevas], ignore_index=True)
    guardar(lambda ruta: nuevas.to_csv(ruta, index=False), METRICAS)


def guardar_curva(mes, modelo, envios, ganancia):
    """Curva de ganancia de `modelo` en `mes`. Reemplaza la que hubiera de ese mes y modelo."""
    nueva = pd.DataFrame({"mes": mes, "modelo": modelo, "envios": envios, "ganancia": ganancia})
    if CURVAS.exists():
        previas = pd.read_csv(CURVAS)
        nueva = pd.concat([previas[(previas["mes"] != mes) | (previas["modelo"] != modelo)], nueva],
                          ignore_index=True)
    guardar(lambda ruta: nueva.to_csv(ruta, index=False), CURVAS)
