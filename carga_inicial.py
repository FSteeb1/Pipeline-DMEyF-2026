"""Carga inicial: se corre una sola vez, antes de procesar el primer mes.

Lee un archivo con varios meses, guarda la historia validada y la lista de variables que tiene que
traer cada mes. Después la historia crece con cada mes nuevo que pasa la ingesta y la validación.
"""
import argparse
from pathlib import Path

import duckdb
import pandas as pd

from pipeline.ingesta import CARPETA_CRUDO, CLAVE, controlar_contenido, guardar_copia, mes_anterior
from pipeline.validacion_datos import ESQUEMA, validar

# Columnas que no son variables
NO_VARIABLES = CLAVE + ["clase_ternaria"]


def meses_entre(desde, hasta):
    meses = [hasta]
    while meses[0] > desde:
        meses.insert(0, mes_anterior(meses[0]))
    return meses


def leer_crudo(con, ruta, meses):
    """Crea la tabla `crudo` con los meses pedidos, todo como texto."""
    lista = ", ".join(f"'{m}'" for m in meses)
    con.execute(f"""
        CREATE TABLE crudo AS
        SELECT * FROM read_csv('{ruta.as_posix()}', header = true, delim = ',', all_varchar = true)
        WHERE foto_mes IN ({lista})
    """)


def guardar_esquema(con):
    columnas = [fila[0] for fila in con.execute("DESCRIBE crudo").fetchall()]
    variables = [c for c in columnas if c not in NO_VARIABLES]
    pd.DataFrame({"variable": variables}).to_csv(ESQUEMA, index=False)
    return len(variables)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crudo", required=True, type=Path, help="archivo con todos los meses")
    parser.add_argument("--desde", required=True, type=int, help="primer mes, por ejemplo 201901")
    parser.add_argument("--hasta", required=True, type=int, help="último mes, por ejemplo 201912")
    args = parser.parse_args()
    if not args.crudo.exists():
        raise SystemExit(f"No existe {args.crudo}")
    if any(CARPETA_CRUDO.glob("*.parquet")):
        raise SystemExit(f"Ya hay historia en {CARPETA_CRUDO}. La carga inicial se corre una sola vez")
    meses = meses_entre(args.desde, args.hasta)

    # La base temporal va a disco porque todos los meses juntos no entran cómodos en memoria
    with duckdb.connect() as con:
        leer_crudo(con, args.crudo, meses)
        print("Variables:", guardar_esquema(con))
        for mes in meses:
            con.execute(f"CREATE OR REPLACE TABLE mes AS SELECT * FROM crudo WHERE foto_mes = '{mes}'")
            clientes = controlar_contenido(con, mes)
            guardar_copia(con, CARPETA_CRUDO / f"{mes}.parquet")
            print(mes, clientes, "clientes")

    # En orden, porque cada mes se compara solo con los anteriores
    for mes in meses:
        resumen = validar(mes)
        print(mes, "anuladas:", resumen["anuladas"], "avisos:", resumen["avisos"])


if __name__ == "__main__":
    main()
