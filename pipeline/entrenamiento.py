"""Entrenamiento de modelos para predecir un mes.

Cuando llega el mes m, entrena con los meses m-5 a m-3 (configurable en config.yaml): m-3 es el más
reciente con BAJA+3 conocido. Usa todas las bajas y una muestra de los CONTINUA, con los hiperparámetros,
los pesos y la cantidad de árboles de la mejor prueba de la búsqueda (experimentos/optimizar.py).
Entrena un modelo por semilla, los guarda en modelos/<nombre>/<mes>/ y los anota en modelos/registro.csv.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from pipeline.features import calcular_features, periodo
from pipeline.semillas import SEMILLAS
from pipeline.target import CLASES
from pipeline.validacion_datos import guardar

CONFIG = Path("config.yaml")
CARPETA_MODELOS = Path("modelos")
REGISTRO = CARPETA_MODELOS / "registro.csv"
CLAVE = ["numero_de_cliente", "foto_mes"]

class ErrorDeEntrenamiento(Exception):
    pass


def leer_config(ruta=CONFIG):
    return yaml.safe_load(ruta.read_text(encoding="utf-8"))


def mes_de_periodo(numero):
    """Inversa de periodo(): 24240 -> 201912."""
    anio, mes = divmod(numero - 1, 12)
    return anio * 100 + mes + 1


def meses_de_entrenamiento(mes, desde, hasta):
    """Meses de m - desde a m - hasta. Para 202001, con 5 y 3: 201908, 201909 y 201910."""
    return [mes_de_periodo(periodo(mes) - atras) for atras in range(desde, hasta - 1, -1)]


def leer_hiperparametros(ruta):
    """Parámetros de LightGBM, pesos por clase, árboles y número de prueba de la mejor prueba de la búsqueda."""
    mejor = json.loads(Path(ruta).read_text(encoding="utf-8"))
    buscados = dict(mejor["params"])
    # peso_baja1 -> BAJA+1: las clases que la búsqueda trató como positivas con un peso propio
    pesos = {"BAJA+" + k.removeprefix("peso_baja"): buscados.pop(k) for k in list(buscados) if k.startswith("peso_")}
    # Los fijos de la búsqueda (max_bin, bagging_freq...), salvo la métrica y la semilla
    fijos = {k: v for k, v in mejor["fijos"].items() if k not in ("metric", "seed")}
    return {**fijos, **buscados}, pesos, mejor["arboles"], mejor["prueba"]


def pesos_por_clase(clase, pesos):
    """BAJA+2 y CONTINUA pesan 1. Las demás clases pesan lo que eligió la búsqueda."""
    return np.select([clase == c for c in pesos], list(pesos.values()), 1.0)


def armar_datos(meses, columna_clase, muestra_continua, semilla):
    """Features y clase de los meses pedidos, con todas las bajas y una muestra de los CONTINUA."""
    features = calcular_features(meses)
    with duckdb.connect() as con:
        clases = con.execute(f"""
            SELECT numero_de_cliente, foto_mes, {columna_clase} AS clase
            FROM read_parquet('{CLASES.as_posix()}')
            WHERE foto_mes IN ({", ".join(str(m) for m in meses)})
        """).df()
    datos = features.merge(clases, on=CLAVE, how="left")

    faltan = sorted(set(meses) - set(datos["foto_mes"].unique()))
    if faltan:
        raise ErrorDeEntrenamiento(f"No hay datos de {faltan}")
    sin_clase = datos["clase"].isna()
    if sin_clase.any():
        raise ErrorDeEntrenamiento(
            f"{sin_clase.sum()} clientes sin clase en {sorted(datos.loc[sin_clase, 'foto_mes'].unique())}: "
            "faltan procesar los meses posteriores")

    sorteo = np.random.default_rng(semilla).random(len(datos))
    return datos[(datos["clase"] != "CONTINUA") | (sorteo < muestra_continua)]


def anotar_en_registro(fila):
    registro = pd.DataFrame([fila])
    if REGISTRO.exists() and REGISTRO.stat().st_size > 0:
        registro = pd.concat([pd.read_csv(REGISTRO), registro], ignore_index=True)
    guardar(lambda ruta: registro.to_csv(ruta, index=False), REGISTRO)


def entrenar(mes, nombre, config=None):
    """Entrena el modelo `nombre` de config.yaml para predecir `mes`. Devuelve las rutas de los modelos."""
    ajustes = (config or leer_config())["modelos"][nombre]
    meses = meses_de_entrenamiento(mes, ajustes["meses_atras_desde"], ajustes["meses_atras_hasta"])
    params, pesos, arboles, prueba = leer_hiperparametros(ajustes["hiperparametros"])
    if ajustes.get("hilos"):
        params["num_threads"] = ajustes["hilos"]

    inicio = time.time()
    # La muestra usa siempre la primera semilla, como la búsqueda: cambia solo el azar de LightGBM
    datos = armar_datos(meses, ajustes["clase"], ajustes["muestra_continua"], SEMILLAS[0])
    columnas = [c for c in datos.columns if c not in CLAVE + ["clase"]]
    clase = datos["clase"].to_numpy()
    dtrain = lgb.Dataset(datos[columnas], label=np.isin(clase, ["BAJA+2", *pesos]).astype(int),
                         weight=pesos_por_clase(clase, pesos))

    carpeta = CARPETA_MODELOS / nombre / str(mes)
    archivos = []
    for semilla in SEMILLAS[:ajustes["semillas"]]:
        modelo = lgb.train({**params, "seed": semilla}, dtrain, num_boost_round=arboles)
        archivo = carpeta / f"semilla_{semilla}.txt"
        guardar(lambda ruta: modelo.save_model(ruta), archivo)
        archivos.append(archivo)

    segundos = round(time.time() - inicio)
    anotar_en_registro({
        "fecha": datetime.now().isoformat(timespec="seconds"), "modelo": nombre, "mes_a_predecir": mes,
        "meses_entrena": " ".join(str(m) for m in meses), "filas": len(datos), "features": len(columnas),
        "arboles": arboles, "semillas": len(archivos), "hiperparametros": ajustes["hiperparametros"],
        "prueba": prueba, "segundos": segundos, "carpeta": carpeta.as_posix()})
    print(f"{nombre} para {mes}: {len(archivos)} modelos con {meses}, {len(datos)} filas, {segundos} s",
          flush=True)
    return archivos


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Uso: python -m pipeline.entrenamiento <yyyymm> <modelo>")
    entrenar(int(sys.argv[1]), sys.argv[2])
