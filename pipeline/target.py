"""Clase de cada cliente y mes, a partir de en qué meses siguientes aparece.

Recalcula todo cada vez que llega un mes.
Guarda datos/clases.parquet con numero_de_cliente, foto_mes, clase_ternaria y clase_extendida.

- clase_ternaria: CONTINUA si está dos meses después; si no, BAJA+1 si no está el mes siguiente y BAJA+2 si
  está. Se evalúa primero dos meses después: un cliente que falta un mes y vuelve es CONTINUA.
- clase_extendida: igual, pero marca BAJA+3 al que está uno y dos meses después y falta al tercero.
- Queda NULL cuando todavía no se procesaron los meses necesarios (dos para clase_ternaria, tres para la extendida)
"""
import sys
from pathlib import Path

import duckdb

from pipeline.validacion_datos import CARPETA_HISTORIA, guardar

CLASES = Path("datos/clases.parquet")


def calcular_clases(carpeta_historia=CARPETA_HISTORIA, destino=CLASES):
    meses = carpeta_historia / "*.parquet"
    # periodo: el mes como número correlativo (año * 12 + mes), para poder sumar meses
    consulta = f"""
        WITH presencia AS (
            SELECT numero_de_cliente, foto_mes, (foto_mes // 100) * 12 + foto_mes % 100 AS periodo
            FROM read_parquet('{meses.as_posix()}')
        ),
        ultimo AS (SELECT max(periodo) AS periodo FROM presencia),
        futuro AS (
            SELECT p.numero_de_cliente, p.foto_mes, p.periodo,
                   m1.numero_de_cliente IS NOT NULL AS mes_1,
                   m2.numero_de_cliente IS NOT NULL AS mes_2,
                   m3.numero_de_cliente IS NOT NULL AS mes_3
            FROM presencia p
            LEFT JOIN presencia m1 ON m1.numero_de_cliente = p.numero_de_cliente AND m1.periodo = p.periodo + 1
            LEFT JOIN presencia m2 ON m2.numero_de_cliente = p.numero_de_cliente AND m2.periodo = p.periodo + 2
            LEFT JOIN presencia m3 ON m3.numero_de_cliente = p.numero_de_cliente AND m3.periodo = p.periodo + 3
        ),
        ternaria AS (
            SELECT f.*,
                   CASE WHEN f.periodo + 2 > u.periodo THEN NULL
                        WHEN f.mes_2 THEN 'CONTINUA'
                        WHEN NOT f.mes_1 THEN 'BAJA+1'
                        ELSE 'BAJA+2' END AS clase_ternaria,
                   f.periodo + 3 <= u.periodo AS se_conoce_mes_3
            FROM futuro f, ultimo u
        )
        SELECT numero_de_cliente, foto_mes, clase_ternaria,
               CASE WHEN NOT se_conoce_mes_3 THEN NULL
                    WHEN mes_1 AND mes_2 AND NOT mes_3 THEN 'BAJA+3'
                    ELSE clase_ternaria END AS clase_extendida
        FROM ternaria
        ORDER BY foto_mes, numero_de_cliente
    """
    with duckdb.connect() as con:
        guardar(lambda ruta: con.execute(f"COPY ({consulta}) TO '{ruta.as_posix()}' (FORMAT PARQUET)"), destino)
        return con.execute(f"""
            SELECT foto_mes, clase_ternaria, clase_extendida, count(*) AS clientes
            FROM read_parquet('{destino.as_posix()}')
            GROUP BY ALL ORDER BY ALL
        """).df()


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("Uso: python -m pipeline.target")
    print(calcular_clases().to_string(index=False))
