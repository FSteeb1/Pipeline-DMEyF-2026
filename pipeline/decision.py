"""A qué clientes se les envía el estímulo.

Cada estrategia de config.yaml combina un modelo y una regla que decide cuántos envíos hacer:
- proporcion: esa proporción de los clientes del mes.
- cantidad: los N clientes con mayor score.
Siempre se envía a los de mayor score. La campeona define output/churn_<mes>.csv, con la probabilidad
calibrada de su modelo. Todas las estrategias se guardan en datos/decisiones/<mes>.parquet para
compararlas cuando se conozcan las bajas.
La salida suma un campo opcional, rentabilidad_anual: la ganancia que el banco obtuvo del cliente en el
último año (mrentabilidad_annual del mes ya validado). Sirve para priorizar entre clientes de riesgo parecido.
Si la variable llegó rota en el mes, la validación la anuló y el campo queda vacío: no se reemplaza por nada.
"""
from pathlib import Path

import duckdb
import pandas as pd

from pipeline.validacion_datos import CARPETA_HISTORIA, guardar

CARPETA_SALIDA = Path("output")
CARPETA_DECISIONES = Path("datos/decisiones")
OBLIGATORIAS = ["numero_de_cliente", "probabilidad", "enviar"]
# Campo opcional: (nombre en la salida, variable del mes validado)
VALOR_DEL_CLIENTE = ("rentabilidad_anual", "mrentabilidad_annual")


class ErrorDeDecision(Exception):
    pass


def controlar_salida(salida, clientes):
    """Frena antes de escribir la salida si no cumple lo que pide la consigna: las tres columnas obligatorias
    primero, un cliente por fila y todos los clientes del mes, enviar en 0 o 1 y la probabilidad entre 0 y 1.
    Después de las obligatorias puede haber campos opcionales."""
    problemas = []
    if list(salida.columns[:len(OBLIGATORIAS)]) != OBLIGATORIAS:
        problemas.append(f"columnas {list(salida.columns)}")
    if salida["numero_de_cliente"].duplicated().any():
        problemas.append(f"{int(salida['numero_de_cliente'].duplicated().sum())} clientes repetidos")
    if len(salida) != clientes:
        problemas.append(f"{len(salida)} filas para {clientes} clientes")
    if not salida["enviar"].isin([0, 1]).all():
        problemas.append("valores de enviar distintos de 0 y 1")
    if salida["probabilidad"].isna().any() or not salida["probabilidad"].between(0, 1).all():
        problemas.append("probabilidades vacías o fuera de 0 a 1")
    if problemas:
        raise ErrorDeDecision("La salida no cumple el formato: " + "; ".join(problemas))


def valor_del_cliente(mes):
    """numero_de_cliente y rentabilidad anual del mes validado (NULL donde la validación la anuló)."""
    nombre, variable = VALOR_DEL_CLIENTE
    with duckdb.connect() as con:
        return con.execute(f'SELECT numero_de_cliente, "{variable}" AS {nombre} '
                           f"FROM read_parquet('{(CARPETA_HISTORIA / f'{mes}.parquet').as_posix()}')").df()


def cantidad_de_envios(estrategia, clientes):
    regla, valor = estrategia["regla"], estrategia["valor"]
    if regla == "cantidad":
        return min(int(valor), clientes)
    if regla == "proporcion":
        return round(valor * clientes)
    raise ErrorDeDecision(f"Regla desconocida: {regla}")


def marcar_envios(predicciones, envios):
    """1 a los `envios` clientes con mayor score; a igual score, por número de cliente."""
    orden = predicciones.sort_values(["score", "numero_de_cliente"], ascending=[False, True])
    enviar = pd.Series(0, index=predicciones.index)
    enviar.loc[orden.index[:envios]] = 1
    return enviar


def decidir(mes, predicciones_por_modelo, config):
    """predicciones_por_modelo: {modelo: tabla del mes con numero_de_cliente, score y probabilidad}."""
    estrategias, campeona = config["estrategias"], config["campeona"]
    if campeona not in estrategias:
        raise ErrorDeDecision(f"La campeona {campeona} no está entre las estrategias")

    enviar = {}
    for nombre, estrategia in estrategias.items():
        predicciones = predicciones_por_modelo[estrategia["modelo"]]
        enviar[nombre] = marcar_envios(predicciones, cantidad_de_envios(estrategia, len(predicciones)))

    decisiones = pd.concat(
        [pd.DataFrame({"numero_de_cliente": predicciones_por_modelo[estrategias[nombre]["modelo"]]["numero_de_cliente"],
                       "estrategia": nombre, "enviar": marca})
         for nombre, marca in enviar.items()], ignore_index=True)
    with duckdb.connect() as con:
        con.register("decisiones", decisiones)
        guardar(lambda ruta: con.execute(f"COPY decisiones TO '{ruta.as_posix()}' (FORMAT PARQUET)"),
                CARPETA_DECISIONES / f"{mes}.parquet")

    del_campeon = predicciones_por_modelo[estrategias[campeona]["modelo"]]
    salida = pd.DataFrame({"numero_de_cliente": del_campeon["numero_de_cliente"],
                           "probabilidad": del_campeon["probabilidad"], "enviar": enviar[campeona]})
    salida = salida.merge(valor_del_cliente(mes), on="numero_de_cliente", how="left", validate="one_to_one")
    controlar_salida(salida, len(del_campeon))
    guardar(lambda ruta: salida.to_csv(ruta, index=False), CARPETA_SALIDA / f"churn_{mes}.csv")
    print(f"Envíos de {mes}: " + ", ".join(f"{e} {int(m.sum())}" for e, m in enviar.items())
          + f". Campeona: {campeona}", flush=True)
    return decisiones
