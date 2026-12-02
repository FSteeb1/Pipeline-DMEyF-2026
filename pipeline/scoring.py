"""Probabilidad de cada cliente del mes según un modelo.

Promedia las probabilidades de los modelos de modelos/<nombre>/<mes>/ (uno por semilla) y las guarda en
datos/predicciones/<nombre>/<mes>.parquet, para medir el desempeño cuando se conozcan las bajas.
Por ahora la probabilidad es el score del modelo, sin calibrar (con el modelo ponderado no es la
probabilidad de BAJA+2).
"""
import sys
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from pipeline.entrenamiento import CARPETA_MODELOS
from pipeline.features import calcular_features
from pipeline.validacion_datos import guardar

CARPETA_PREDICCIONES = Path("datos/predicciones")


class ErrorDeScoring(Exception):
    pass


def puntuar(mes, nombre, features=None):
    """Devuelve numero_de_cliente y probabilidad. `features` se puede pasar para no recalcularlas por modelo."""
    carpeta = CARPETA_MODELOS / nombre / str(mes)
    archivos = sorted(carpeta.glob("semilla_*.txt"))
    if not archivos:
        raise ErrorDeScoring(f"No hay modelos en {carpeta}")
    if features is None:
        features = calcular_features([mes])

    modelos = [lgb.Booster(model_file=str(archivo)) for archivo in archivos]
    # Las columnas, en el mismo orden con que se entrenó
    columnas = modelos[0].feature_name()
    faltan = sorted(set(columnas) - set(features.columns))
    if faltan:
        raise ErrorDeScoring(f"Faltan {len(faltan)} features, por ejemplo {faltan[:5]}")

    probabilidad = np.mean([modelo.predict(features[columnas]) for modelo in modelos], axis=0)
    predicciones = pd.DataFrame({"numero_de_cliente": features["numero_de_cliente"].to_numpy(),
                                 "probabilidad": probabilidad})

    destino = CARPETA_PREDICCIONES / nombre / f"{mes}.parquet"
    with duckdb.connect() as con:
        con.register("predicciones", predicciones)
        guardar(lambda ruta: con.execute(f"COPY predicciones TO '{ruta.as_posix()}' (FORMAT PARQUET)"), destino)
    print(f"{nombre} para {mes}: {len(predicciones)} clientes con {len(modelos)} modelos", flush=True)
    return predicciones


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Uso: python -m pipeline.scoring <yyyymm> <modelo>")
    puntuar(int(sys.argv[1]), sys.argv[2])
