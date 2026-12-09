"""Ensamble de modelos ya puntuados: promedia el puesto que le da cada modelo a cada cliente.

En config.yaml es un modelo más, con `ensamble_de: [modelo_a, modelo_b]`. No entrena nada: correr_mes.py lo arma
después de puntuar los modelos base (y sus segundas etapas), así que casi no suma tiempo al mes. Los modelos base
tienen que estar en alguna estrategia, porque solo se puntúan esos.
- score: el promedio de los puestos de cada modelo, como proporción de la cartera (de 0 a 1, 1 el de score más
  alto). Con la regla de proporción, decide a quién se contacta.
- probabilidad: el promedio de las probabilidades calibradas de los modelos base. Sirve para las bajas esperadas,
  no para elegir a quién contactar.
Backtest 2019 (experimentos/diversidad.py, 201909 + 201910): ponderado + sin_baja3_reciente dio 560,8 M, +4,4 M
contra el ponderado y +9,9 M contra sin_baja3_reciente.
"""
from functools import reduce

import pandas as pd

from pipeline.scoring import CARPETA_PREDICCIONES, guardar_tabla


class ErrorDeEnsamble(Exception):
    pass


def ensamblar(tablas):
    """tablas: la del mes de cada modelo base (numero_de_cliente, score, probabilidad). Devuelve la del ensamble."""
    renombradas = [t[["numero_de_cliente", "score", "probabilidad"]]
                   .rename(columns={"score": f"score_{i}", "probabilidad": f"probabilidad_{i}"})
                   for i, t in enumerate(tablas)]
    unidas = reduce(lambda a, b: a.merge(b, on="numero_de_cliente"), renombradas)
    if any(len(unidas) != len(t) for t in tablas):
        raise ErrorDeEnsamble("Los modelos del ensamble no puntuaron a los mismos clientes")
    puestos = unidas[[f"score_{i}" for i in range(len(tablas))]].rank(pct=True)
    probabilidades = unidas[[f"probabilidad_{i}" for i in range(len(tablas))]]
    return pd.DataFrame({"numero_de_cliente": unidas["numero_de_cliente"],
                         "score": puestos.mean(axis=1), "probabilidad": probabilidades.mean(axis=1)})


def aplicar_ensamble(mes, nombre, predicciones, config):
    """Arma el ensamble `nombre` para `mes` con las tablas de `predicciones` ({modelo: tabla del mes}) y lo guarda
    como predicciones del modelo `nombre`."""
    bases = config["modelos"][nombre]["ensamble_de"]
    faltan = [b for b in bases if b not in predicciones]
    if faltan:
        raise ErrorDeEnsamble(f"{nombre} necesita {faltan}, que no están en ninguna estrategia de config.yaml")
    resultado = ensamblar([predicciones[b] for b in bases])
    guardar_tabla(resultado, CARPETA_PREDICCIONES / nombre / f"{mes}.parquet")
    print(f"{nombre} para {mes}: promedio de los puestos de {bases}", flush=True)
    return resultado
