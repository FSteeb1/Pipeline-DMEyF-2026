"""Reporte acumulativo.

Por ahora, la tabla histórica de métricas, reportes/metricas.csv: una fila por mes corrido, mes medido,
modelo y métrica. El mes medido puede no ser el corrido: la ganancia de 202001 se calcula al correr 202003.
El HTML del reporte se arma a partir de esta tabla.
"""
from pathlib import Path

import pandas as pd

from pipeline.validacion_datos import guardar

METRICAS = Path("reportes/metricas.csv")
COLUMNAS = ["mes_corrida", "mes", "modelo", "metrica", "valor"]


def agregar_metricas(mes_corrida, filas):
    """filas: lista de (mes, modelo, metrica, valor). Reemplaza las filas previas de esa corrida y esos meses."""
    nuevas = pd.DataFrame([(mes_corrida, *fila) for fila in filas], columns=COLUMNAS)
    if METRICAS.exists():
        previas = pd.read_csv(METRICAS)
        repetidas = (previas["mes_corrida"] == mes_corrida) & previas["mes"].isin(nuevas["mes"].unique())
        nuevas = pd.concat([previas[~repetidas], nuevas], ignore_index=True)
    guardar(lambda ruta: nuevas.to_csv(ruta, index=False), METRICAS)
