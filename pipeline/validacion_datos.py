"""Paso 2: validación de los datos del mes.

Toma la copia del mes (datos/crudo), convierte los valores a número y controla columnas, clientes,
ceros y nulos. Guarda el mes validado en datos/historia y las medidas de calidad en datos/calidad.
Frena si el mes no es confiable. Si una variable viene entera en cero y eso no es normal, la pasa a NULL.
"""
import os
import sys
from pathlib import Path

import duckdb
import pandas as pd

from pipeline.ingesta import mes_anterior

CARPETA_CRUDO = Path("datos/crudo")
CARPETA_HISTORIA = Path("datos/historia")
CARPETA_CALIDAD = Path("datos/calidad")
ESQUEMA = Path("pipeline/esquema.csv")
CLAVE = ["numero_de_cliente", "foto_mes"]

# Con menos meses previos no hay con qué comparar. Se comparan como máximo los últimos 12.
MESES_MINIMOS = 3
MESES_COMPARADOS = 12

# PARÁMETROS PROVISORIOS, MODIFICAR DESPUÉS
PERMANENCIA_MINIMA = 0.95
CEROS_NORMALES_MAXIMOS = 0.90
CAMBIO_QUE_AVISA = 0.30


class ErrorDeValidacion(Exception):
    """Los datos no son confiables y el pipeline tiene que frenar."""


def leer_esquema(ruta):
    """Variables que tiene que traer cada mes, sin la clave."""
    return pd.read_csv(ruta)["variable"].tolist()


def controlar_columnas(columnas, variables):
    """Frena si falta una columna. Devuelve las que sobran, que no se usan."""
    faltan = [v for v in CLAVE + variables if v not in columnas]
    if faltan:
        raise ErrorDeValidacion(f"Faltan {len(faltan)} columnas: {faltan}")
    return [c for c in columnas if c not in CLAVE + variables]


def convertir_a_numeros(con, ruta_crudo, variables):
    """Crea la tabla `mes` con números. Frena si algún valor no se puede convertir."""
    origen = f"read_parquet('{ruta_crudo.as_posix()}')"
    fallas = ", ".join(
        f'count("{v}") - count(TRY_CAST("{v}" AS DOUBLE)) AS "{v}"' for v in variables)
    cantidad = con.execute(f"SELECT {fallas} FROM {origen}").df().iloc[0]
    con_fallas = cantidad[cantidad > 0].to_dict()
    if con_fallas:
        raise ErrorDeValidacion(f"Hay valores que no son números: {con_fallas}")

    claves = ", ".join(f"CAST({c} AS BIGINT) AS {c}" for c in CLAVE)
    valores = ", ".join(f'CAST("{v}" AS DOUBLE) AS "{v}"' for v in variables)
    con.execute(f"CREATE OR REPLACE TABLE mes AS SELECT {claves}, {valores} FROM {origen}")


def controlar_permanencia(con, mes, carpeta_historia):
    """Parte de los clientes del mes anterior que sigue en este. None si no hay mes anterior."""
    anterior = carpeta_historia / f"{mes_anterior(mes)}.parquet"
    if not anterior.exists():
        return None
    permanencia = con.execute(f"""
        SELECT avg(CASE WHEN m.numero_de_cliente IS NULL THEN 0 ELSE 1 END)
        FROM read_parquet('{anterior.as_posix()}') AS a
        LEFT JOIN mes AS m USING (numero_de_cliente)
    """).fetchone()[0]
    if permanencia < PERMANENCIA_MINIMA:
        raise ErrorDeValidacion(
            f"Solo sigue el {permanencia:.1%} de los clientes del mes anterior: el archivo puede estar incompleto")
    return permanencia


def medir_calidad(con, variables):
    """Proporción de ceros (entre los que tienen dato) y de nulos de cada variable."""
    medidas = ", ".join(
        f'avg(CASE WHEN "{v}" = 0 THEN 1 WHEN "{v}" IS NOT NULL THEN 0 END) AS "{v}__ceros", '
        f'avg(CASE WHEN "{v}" IS NULL THEN 1 ELSE 0 END) AS "{v}__nulos"' for v in variables)
    fila = con.execute(f"SELECT {medidas} FROM mes").df().iloc[0]
    return pd.DataFrame({"variable": variables,
                         "ceros": [fila[f"{v}__ceros"] for v in variables],
                         "nulos": [fila[f"{v}__nulos"] for v in variables]})


def leer_calidad_previa(mes, carpeta_calidad):
    """Medidas de los últimos meses anteriores a `mes`, o None si son muy pocos."""
    rutas = sorted(r for r in carpeta_calidad.glob("*.csv") if int(r.stem) < mes)[-MESES_COMPARADOS:]
    if len(rutas) < MESES_MINIMOS:
        return None
    return pd.concat([pd.read_csv(r) for r in rutas])


def comparar_con_historia(calidad, previa):
    """Agrega lo normal de cada variable (la mediana) y qué se hace: nada, avisar o anular."""
    if previa is None:
        return calidad.assign(ceros_normal=None, nulos_normal=None, accion="sin historia")

    normal = previa.groupby("variable")[["ceros", "nulos"]].median().add_suffix("_normal")
    comparada = calidad.merge(normal.reset_index(), on="variable", how="left")

    anular = (comparada["ceros"] == 1) & (comparada["ceros_normal"] < CEROS_NORMALES_MAXIMOS)
    cambio = ((comparada["ceros"] - comparada["ceros_normal"]).abs() > CAMBIO_QUE_AVISA) | (
        (comparada["nulos"] - comparada["nulos_normal"]).abs() > CAMBIO_QUE_AVISA)

    accion = pd.Series("nada", index=comparada.index).mask(cambio, "avisar").mask(anular, "anular")
    return comparada.assign(accion=accion)


def guardar(escribir, destino):
    """Escribe en un archivo temporal y recién al final lo renombra."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(".tmp")
    escribir(temporal)
    os.replace(temporal, destino)


def guardar_historia(con, variables, anuladas, destino):
    valores = ", ".join(
        f'CAST(NULL AS DOUBLE) AS "{v}"' if v in anuladas else f'"{v}"' for v in variables)
    consulta = f"SELECT {', '.join(CLAVE)}, {valores} FROM mes ORDER BY numero_de_cliente"
    guardar(lambda ruta: con.execute(f"COPY ({consulta}) TO '{ruta.as_posix()}' (FORMAT PARQUET)"), destino)


def validar(mes, carpeta_crudo=CARPETA_CRUDO, carpeta_historia=CARPETA_HISTORIA,
            carpeta_calidad=CARPETA_CALIDAD, ruta_esquema=ESQUEMA):
    ruta_crudo = carpeta_crudo / f"{mes}.parquet"
    if not ruta_crudo.exists():
        raise ErrorDeValidacion(f"No existe {ruta_crudo}: falta la ingesta")

    variables = leer_esquema(ruta_esquema)
    with duckdb.connect() as con:
        columnas = con.read_parquet(str(ruta_crudo)).columns
        sobran = controlar_columnas(columnas, variables)
        convertir_a_numeros(con, ruta_crudo, variables)
        permanencia = controlar_permanencia(con, mes, carpeta_historia)

        calidad = medir_calidad(con, variables)
        comparada = comparar_con_historia(calidad, leer_calidad_previa(mes, carpeta_calidad))
        anuladas = comparada.loc[comparada["accion"] == "anular", "variable"].tolist()

        guardar_historia(con, variables, anuladas, carpeta_historia / f"{mes}.parquet")
        guardar(lambda ruta: comparada.to_csv(ruta, index=False), carpeta_calidad / f"{mes}.csv")

    return {"foto_mes": mes, "columnas_que_sobran": sobran, "permanencia": permanencia,
            "anuladas": anuladas,
            "avisos": comparada.loc[comparada["accion"] == "avisar", "variable"].tolist()}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Uso: python -m pipeline.validacion_datos <yyyymm>")
    try:
        print(validar(int(sys.argv[1])))
    except ErrorDeValidacion as error:
        sys.exit(f"Validación frenada: {error}")
