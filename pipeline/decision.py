"""A qué clientes se les envía el estímulo.

Cada estrategia de config.yaml combina un modelo y una regla de corte:
- cantidad: los N clientes con mayor probabilidad.
- proporcion: esa proporción de los clientes del mes.
La estrategia campeona define la columna enviar de output/churn_<mes>.csv. Todas se guardan en
datos/decisiones/<mes>.parquet para compararlas cuando se conozcan las bajas.
"""
from pathlib import Path

import duckdb
import pandas as pd

from pipeline.validacion_datos import guardar

CARPETA_SALIDA = Path("output")
CARPETA_DECISIONES = Path("datos/decisiones")


class ErrorDeDecision(Exception):
    pass


def cantidad_de_envios(regla, valor, clientes):
    if regla == "cantidad":
        return min(int(valor), clientes)
    if regla == "proporcion":
        return round(valor * clientes)
    raise ErrorDeDecision(f"Regla desconocida: {regla}")


def marcar_envios(predicciones, envios):
    """1 a los `envios` clientes con mayor probabilidad; a igual probabilidad, por número de cliente."""
    orden = predicciones.sort_values(["probabilidad", "numero_de_cliente"], ascending=[False, True])
    enviar = pd.Series(0, index=predicciones.index)
    enviar.loc[orden.index[:envios]] = 1
    return enviar


def decidir(mes, predicciones_por_modelo, config):
    """predicciones_por_modelo: {modelo: DataFrame con numero_de_cliente y probabilidad}."""
    campeona = config["campeona"]
    if campeona not in config["estrategias"]:
        raise ErrorDeDecision(f"La campeona {campeona} no está entre las estrategias")

    decisiones = []
    for nombre, estrategia in config["estrategias"].items():
        predicciones = predicciones_por_modelo[estrategia["modelo"]]
        envios = cantidad_de_envios(estrategia["regla"], estrategia["valor"], len(predicciones))
        decisiones.append(predicciones.assign(estrategia=nombre, enviar=marcar_envios(predicciones, envios)))
    decisiones = pd.concat(decisiones, ignore_index=True)

    with duckdb.connect() as con:
        con.register("decisiones", decisiones)
        guardar(lambda ruta: con.execute(f"COPY decisiones TO '{ruta.as_posix()}' (FORMAT PARQUET)"),
                CARPETA_DECISIONES / f"{mes}.parquet")

    salida = decisiones.loc[decisiones["estrategia"] == campeona, ["numero_de_cliente", "probabilidad", "enviar"]]
    guardar(lambda ruta: salida.to_csv(ruta, index=False), CARPETA_SALIDA / f"churn_{mes}.csv")
    resumen = decisiones.groupby("estrategia")["enviar"].sum()
    print(f"Envíos de {mes}: " + ", ".join(f"{e} {n}" for e, n in resumen.items()) + f". Campeona: {campeona}",
          flush=True)
    return decisiones
