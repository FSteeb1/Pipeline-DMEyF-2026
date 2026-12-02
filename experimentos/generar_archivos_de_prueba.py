"""Escribe los archivos mensuales de prueba en input/, sin clase, como los que entrega la cátedra.

En producción esos archivos llegan de afuera así que esto no es parte del pipeline.
"""
import argparse
from pathlib import Path

import duckdb

CARPETA_INPUT = Path("input")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crudo", required=True, type=Path, help="archivo con todos los meses")
    parser.add_argument("--meses", required=True, nargs="+", type=int, help="por ejemplo 202001 202002")
    args = parser.parse_args()
    if not args.crudo.exists():
        raise SystemExit(f"No existe {args.crudo}")

    for mes in args.meses:
        destino = CARPETA_INPUT / f"{mes}.csv"
        duckdb.execute(f"""
            COPY (
                SELECT COLUMNS(c -> c <> 'clase_ternaria')
                FROM read_csv('{args.crudo.as_posix()}', header = true, delim = ',', all_varchar = true)
                WHERE foto_mes = '{mes}'
            ) TO '{destino.as_posix()}' (HEADER, DELIMITER ',')
        """)
        print("Escrito", destino)


if __name__ == "__main__":
    main()
