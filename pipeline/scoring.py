"""Score y probabilidad de BAJA+2 de cada cliente del mes según un modelo.

1. Aplica los modelos de modelos/<nombre>/<mes>/ (uno por semilla) y promedia: es el score.
2. Aplica los mismos modelos al mes conocido (m-2), que no vieron al entrenar y cuya BAJA+2 ya se sabe.
3. Con el mes conocido aprende a traducir el score a probabilidad (pipeline/calibracion.py) y traduce
   el score del mes con los tres métodos.
Guarda las dos tablas en datos/predicciones/<nombre>/: <mes>.parquet y <mes>_mes_conocido.parquet.
"""
import sys
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from pipeline.calibracion import calibrar
from pipeline.entrenamiento import CARPETA_MODELOS, leer_config, mes_de_periodo
from pipeline.features import calcular_features, periodo
from pipeline.target import CLASES
from pipeline.validacion_datos import guardar

CARPETA_PREDICCIONES = Path("datos/predicciones")
MESES_HASTA_CONOCIDO = 2   # cuando llega m, la BAJA+2 más reciente que se conoce es la de m-2


class ErrorDeScoring(Exception):
    pass


def mes_conocido(mes):
    return mes_de_periodo(periodo(mes) - MESES_HASTA_CONOCIDO)


def cargar_modelos(mes, nombre):
    carpeta = CARPETA_MODELOS / nombre / str(mes)
    archivos = sorted(carpeta.glob("semilla_*.txt"))
    if not archivos:
        raise ErrorDeScoring(f"No hay modelos en {carpeta}")
    return [lgb.Booster(model_file=str(archivo)) for archivo in archivos]


def aplicar(modelos, features):
    """Promedio de los modelos, con las columnas en el orden con que se entrenaron."""
    columnas = modelos[0].feature_name()
    faltan = sorted(set(columnas) - set(features.columns))
    if faltan:
        raise ErrorDeScoring(f"Faltan {len(faltan)} features, por ejemplo {faltan[:5]}")
    score = np.mean([modelo.predict(features[columnas]) for modelo in modelos], axis=0)
    return pd.DataFrame({"numero_de_cliente": features["numero_de_cliente"].to_numpy(), "score": score})


def leer_clase(mes):
    with duckdb.connect() as con:
        clases = con.execute(f"""
            SELECT numero_de_cliente, clase_ternaria FROM read_parquet('{CLASES.as_posix()}')
            WHERE foto_mes = {mes}
        """).df()
    if clases.empty or clases["clase_ternaria"].isna().any():
        raise ErrorDeScoring(f"La clase de {mes} todavía no se conoce")
    return clases


def guardar_tabla(tabla, destino):
    with duckdb.connect() as con:
        con.register("tabla", tabla)
        guardar(lambda ruta: con.execute(f"COPY tabla TO '{ruta.as_posix()}' (FORMAT PARQUET)"), destino)


def puntuar(mes, nombre, features, clientes_por_grupo):
    """features: las del mes y las del mes conocido, de calcular_features([mes, mes_conocido(mes)]).
    Devuelve (tabla del mes, tabla del mes conocido)."""
    conocido = mes_conocido(mes)
    modelos = cargar_modelos(mes, nombre)
    del_mes = aplicar(modelos, features[features["foto_mes"] == mes])
    del_conocido = aplicar(modelos, features[features["foto_mes"] == conocido])
    if del_mes.empty or del_conocido.empty:
        raise ErrorDeScoring(f"Faltan las features de {mes} o de {conocido}")
    del_conocido = del_conocido.merge(leer_clase(conocido), on="numero_de_cliente", how="left")

    traducciones = calibrar(del_conocido["score"].to_numpy(),
                            (del_conocido["clase_ternaria"] == "BAJA+2").to_numpy(), clientes_por_grupo)
    for metodo, traducir in traducciones.items():
        del_mes[f"probabilidad_{metodo}"] = traducir(del_mes["score"].to_numpy())
        del_conocido[f"probabilidad_{metodo}"] = traducir(del_conocido["score"].to_numpy())

    carpeta = CARPETA_PREDICCIONES / nombre
    guardar_tabla(del_mes, carpeta / f"{mes}.parquet")
    guardar_tabla(del_conocido, carpeta / f"{mes}_mes_conocido.parquet")
    print(f"{nombre} para {mes}: {len(del_mes)} clientes con {len(modelos)} modelos, "
          f"calibrado con {conocido}", flush=True)
    return del_mes, del_conocido


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Uso: python -m pipeline.scoring <yyyymm> <modelo>")
    mes = int(sys.argv[1])
    puntuar(mes, sys.argv[2], calcular_features([mes, mes_conocido(mes)]),
            leer_config()["calibracion"]["clientes_por_grupo"])
