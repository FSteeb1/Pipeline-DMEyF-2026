"""Score y probabilidad de BAJA+2 de cada cliente del mes según un modelo.

1. Aplica los modelos de modelos/<nombre>/<mes>/ (uno por semilla) y promedia (es el score).
2. Aplica los mismos modelos al mes conocido (m-2), cuya BAJA+2 ya se sabe.
3. Traduce el score a probabilidad con Platt (pipeline/calibracion.py). La forma se ajusta con el score que el
   pipeline guardó al procesar m-2: su modelo no había visto m-2. Si no está, con el del paso 2. El nivel
   corre todas las probabilidades hasta que su promedio sea la tasa de BAJA+2 de todos los meses conocidos.
Guarda las dos tablas en datos/predicciones/<nombre>/: <mes>.parquet y <mes>_mes_conocido.parquet.
"""
import sys
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from pipeline.calibracion import platt_media_larga
from pipeline.entrenamiento import CARPETA_MODELOS, mes_de_periodo
from pipeline.features import calcular_features, periodo
from pipeline.target import CLASES
from pipeline.validacion_datos import guardar

CARPETA_PREDICCIONES = Path("datos/predicciones")
# El pipeline arranca en 202001: para los primeros meses faltan los scores guardados de 201910 a 201912.
# Se toman los que guardó experimentos/franja_dudosa.py en una subcarpeta por modelo, también fuera de muestra
CARPETA_RESPALDO = Path("datos/scores_fuera_de_muestra")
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


def score_guardado(mes, modelo):
    """Score fuera de muestra del modelo para `mes`: el que guardó el pipeline al procesarlo o, si el mes es
    anterior al pipeline, el de CARPETA_RESPALDO. None si no hay ninguno."""
    for ruta in (CARPETA_PREDICCIONES / modelo / f"{mes}.parquet", CARPETA_RESPALDO / modelo / f"{mes}.parquet"):
        if ruta.exists():
            return pd.read_parquet(ruta)[["numero_de_cliente", "score"]]
    return None


def leer_clase(mes):
    with duckdb.connect() as con:
        clases = con.execute(f"""
            SELECT numero_de_cliente, clase_ternaria FROM read_parquet('{CLASES.as_posix()}')
            WHERE foto_mes = {mes}
        """).df()
    if clases.empty or clases["clase_ternaria"].isna().any():
        raise ErrorDeScoring(f"La clase de {mes} todavía no se conoce")
    return clases


def tasa_promedio(hasta):
    """Tasa de BAJA+2 de todos los meses con clase conocida hasta `hasta` inclusive."""
    with duckdb.connect() as con:
        return con.execute(f"""
            SELECT avg(CASE WHEN clase_ternaria = 'BAJA+2' THEN 1.0 ELSE 0.0 END)
            FROM read_parquet('{CLASES.as_posix()}')
            WHERE foto_mes <= {hasta} AND clase_ternaria IS NOT NULL
        """).fetchone()[0]


def guardar_tabla(tabla, destino):
    with duckdb.connect() as con:
        con.register("tabla", tabla)
        guardar(lambda ruta: con.execute(f"COPY tabla TO '{ruta.as_posix()}' (FORMAT PARQUET)"), destino)


def puntuar(mes, nombre, features):
    """features: las del mes y las del mes conocido, de calcular_features([mes, mes_conocido(mes)]).
    Devuelve la tabla del mes: numero_de_cliente, score y probabilidad."""
    conocido = mes_conocido(mes)
    modelos = cargar_modelos(mes, nombre)
    del_mes = aplicar(modelos, features[features["foto_mes"] == mes])
    del_conocido = aplicar(modelos, features[features["foto_mes"] == conocido])
    if del_mes.empty or del_conocido.empty:
        raise ErrorDeScoring(f"Faltan las features de {mes} o de {conocido}")
    del_conocido = del_conocido.merge(leer_clase(conocido), on="numero_de_cliente", how="left")

    guardado = score_guardado(conocido, nombre)
    calibracion = del_conocido if guardado is None else guardado.merge(leer_clase(conocido), on="numero_de_cliente",
                                                                       how="left")
    traducir = platt_media_larga(calibracion["score"].to_numpy(), (calibracion["clase_ternaria"] == "BAJA+2").to_numpy(),
                                 del_mes["score"].to_numpy(), tasa_promedio(conocido))
    del_mes["probabilidad"] = traducir(del_mes["score"].to_numpy())
    del_conocido["probabilidad"] = traducir(del_conocido["score"].to_numpy())

    carpeta = CARPETA_PREDICCIONES / nombre
    guardar_tabla(del_mes, carpeta / f"{mes}.parquet")
    guardar_tabla(del_conocido, carpeta / f"{mes}_mes_conocido.parquet")
    print(f"{nombre} para {mes}: {len(del_mes)} clientes con {len(modelos)} modelos, "
          f"calibrado con {conocido} ({'score guardado' if guardado is not None else 'modelo del mes'})", flush=True)
    return del_mes


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Uso: python -m pipeline.scoring <yyyymm> <modelo>")
    mes = int(sys.argv[1])
    puntuar(mes, sys.argv[2], calcular_features([mes, mes_conocido(mes)]))
