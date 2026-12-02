"""A qué clientes se les envía el estímulo.

Cada estrategia de config.yaml combina un modelo y una regla que decide cuántos envíos hacer:
- cantidad: los N clientes con mayor score.
- proporcion: esa proporción de los clientes del mes.
- umbral: los clientes cuya probabilidad calibrada (con el método que indique) es al menos el valor.
- optimo_mes_conocido: la proporción de envíos que maximizó la ganancia en el mes conocido (m-2).
Siempre se envía a los de mayor score (las reglas solo deciden cuántos).
La campeona define la columna enviar de output/churn_<mes>.csv; la columna probabilidad usa el método
de calibración de config.yaml. Todas las estrategias se guardan en datos/decisiones/<mes>.parquet para
compararlas cuando se conozcan las bajas.
"""
from pathlib import Path

import duckdb
import pandas as pd

from pipeline.ganancia import ganancia_suavizada
from pipeline.validacion_datos import guardar

CARPETA_SALIDA = Path("output")
CARPETA_DECISIONES = Path("datos/decisiones")


class ErrorDeDecision(Exception):
    pass


def cantidad_de_envios(estrategia, del_mes, del_conocido):
    regla, valor = estrategia["regla"], estrategia.get("valor")
    if regla == "cantidad":
        return min(int(valor), len(del_mes))
    if regla == "proporcion":
        return round(valor * len(del_mes))
    if regla == "umbral":
        return int((del_mes[f"probabilidad_{estrategia['calibracion']}"] >= valor).sum())
    if regla == "optimo_mes_conocido":
        _, envios = ganancia_suavizada(del_conocido["score"].to_numpy(),
                                       (del_conocido["clase_ternaria"] == "BAJA+2").to_numpy())
        return round(envios / len(del_conocido) * len(del_mes))
    raise ErrorDeDecision(f"Regla desconocida: {regla}")


def marcar_envios(del_mes, envios):
    """1 a los `envios` clientes con mayor score; a igual score, por número de cliente."""
    orden = del_mes.sort_values(["score", "numero_de_cliente"], ascending=[False, True])
    enviar = pd.Series(0, index=del_mes.index)
    enviar.loc[orden.index[:envios]] = 1
    return enviar


def decidir(mes, tablas_por_modelo, config):
    """tablas_por_modelo: {modelo: (tabla del mes, tabla del mes conocido)}, como las devuelve puntuar."""
    campeona = config["campeona"]
    if campeona not in config["estrategias"]:
        raise ErrorDeDecision(f"La campeona {campeona} no está entre las estrategias")

    enviar = {}
    for nombre, estrategia in config["estrategias"].items():
        del_mes, del_conocido = tablas_por_modelo[estrategia["modelo"]]
        enviar[nombre] = marcar_envios(del_mes, cantidad_de_envios(estrategia, del_mes, del_conocido))

    decisiones = pd.concat(
        [pd.DataFrame({"numero_de_cliente": tablas_por_modelo[config["estrategias"][nombre]["modelo"]][0]
                       ["numero_de_cliente"], "estrategia": nombre, "enviar": marca})
         for nombre, marca in enviar.items()], ignore_index=True)
    with duckdb.connect() as con:
        con.register("decisiones", decisiones)
        guardar(lambda ruta: con.execute(f"COPY decisiones TO '{ruta.as_posix()}' (FORMAT PARQUET)"),
                CARPETA_DECISIONES / f"{mes}.parquet")

    del_mes = tablas_por_modelo[config["estrategias"][campeona]["modelo"]][0]
    salida = pd.DataFrame({"numero_de_cliente": del_mes["numero_de_cliente"],
                           "probabilidad": del_mes[f"probabilidad_{config['calibracion']['metodo_salida']}"],
                           "enviar": enviar[campeona]})
    guardar(lambda ruta: salida.to_csv(ruta, index=False), CARPETA_SALIDA / f"churn_{mes}.csv")
    print(f"Envíos de {mes}: " + ", ".join(f"{e} {int(m.sum())}" for e, m in enviar.items())
          + f". Campeona: {campeona}", flush=True)
    return decisiones
