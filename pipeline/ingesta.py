"""Paso 1: ingesta del archivo mensual.

Lee input/<yyyymm>.csv, controla que sea el mes que dice ser y que no se haya procesado antes,
y guarda una copia sin cambiar ningún valor en datos/crudo/<yyyymm>.parquet.
"""
import csv
import hashlib
import os
import re
import sys
from pathlib import Path

import duckdb

CARPETA_CRUDO = Path("datos/crudo")
MESES_PROCESADOS = Path("datos/meses_procesados.csv")
CLAVE = ["numero_de_cliente", "foto_mes"]


class ErrorDeIngesta(Exception):
    """El archivo no se puede procesar y el pipeline tiene que frenar."""


def leer_mes_del_nombre(ruta_csv):
    if not re.fullmatch(r"20\d{2}(0[1-9]|1[0-2])\.csv", ruta_csv.name):
        raise ErrorDeIngesta(f"El nombre tiene que ser yyyymm.csv y es {ruta_csv.name}")
    return int(ruta_csv.stem)


def mes_anterior(mes):
    """201912 para 202001, 202001 para 202002."""
    return mes - 89 if mes % 100 == 1 else mes - 1


def leer_meses_procesados(ruta):
    if not ruta.exists():
        return set()
    with open(ruta, newline="", encoding="utf-8") as archivo:
        return {int(fila["foto_mes"]) for fila in csv.DictReader(archivo)}


def calcular_sha256(ruta):
    with open(ruta, "rb") as archivo:
        return hashlib.file_digest(archivo, "sha256").hexdigest()


def controlar_secuencia(mes, carpeta_crudo, ruta_procesados):
    if mes in leer_meses_procesados(ruta_procesados):
        raise ErrorDeIngesta(f"El mes {mes} ya se procesó")
    anterior = mes_anterior(mes)
    if not (carpeta_crudo / f"{anterior}.parquet").exists():
        raise ErrorDeIngesta(f"Falta el mes anterior ({anterior})")


def controlar_contenido(con, mes):
    """Controla la tabla `mes` y devuelve la cantidad de clientes."""
    columnas = [fila[0] for fila in con.execute("DESCRIBE mes").fetchall()]
    faltan = [c for c in CLAVE if c not in columnas]
    if faltan:
        raise ErrorDeIngesta(f"Faltan las columnas {faltan}")

    fotos = [fila[0] for fila in con.execute("SELECT DISTINCT foto_mes FROM mes").fetchall()]
    if fotos != [str(mes)]:
        raise ErrorDeIngesta(f"El archivo es de {mes} y adentro tiene foto_mes {fotos}")

    filas, validos, distintos = con.execute("""
        SELECT count(*),
               count(TRY_CAST(numero_de_cliente AS BIGINT)),
               count(DISTINCT TRY_CAST(numero_de_cliente AS BIGINT))
        FROM mes
    """).fetchone()
    if validos < filas:
        raise ErrorDeIngesta(f"Hay {filas - validos} filas sin un numero_de_cliente válido")
    if distintos < filas:
        raise ErrorDeIngesta(f"Hay {filas - distintos} filas con un cliente repetido")
    return filas


def guardar_copia(con, destino):
    """Escribe en un archivo temporal y recién al final lo renombra."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(".tmp")
    con.execute(f"""
        COPY (SELECT * FROM mes ORDER BY CAST(numero_de_cliente AS BIGINT))
        TO '{temporal.as_posix()}' (FORMAT PARQUET)
    """)
    os.replace(temporal, destino)


def ingestar(ruta_csv, carpeta_crudo=CARPETA_CRUDO, ruta_procesados=MESES_PROCESADOS):
    ruta_csv = Path(ruta_csv)
    if not ruta_csv.exists():
        raise ErrorDeIngesta(f"No existe {ruta_csv}")

    mes = leer_mes_del_nombre(ruta_csv)
    controlar_secuencia(mes, carpeta_crudo, ruta_procesados)

    destino = carpeta_crudo / f"{mes}.parquet"
    with duckdb.connect() as con:
        con.read_csv(str(ruta_csv), header=True, sep=",", all_varchar=True).create("mes")
        clientes = controlar_contenido(con, mes)
        guardar_copia(con, destino)

    return {"foto_mes": mes, "clientes": clientes, "copia": str(destino),
            "sha256": calcular_sha256(ruta_csv)}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Uso: python -m pipeline.ingesta input/<yyyymm>.csv")
    try:
        print(ingestar(sys.argv[1]))
    except ErrorDeIngesta as error:
        sys.exit(f"Ingesta frenada: {error}")
