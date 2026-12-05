"""¿Los perfiles del video a Miranda (Primera Competencia, 2021) aparecen igual en los BAJA+2 de 2019?

Los perfiles se definieron con un bosque y un agrupamiento sobre los datos de 2021. Para trasladarlos se usan
dos versiones que no dependen de la inflación, elegidas con los datos de 2021 antes de mirar 2019
(Pipeline/exploracion/perfiles_video_2021_reglas_y_arboles.json):
- reglas: cuatro reglas simples con cantidades y signos. Coinciden con las etiquetas del video en el 82,8%;
- árbol: un árbol de decisión de 3 niveles con los montos como posición del cliente dentro del mes. 83,1%.
Cada BAJA+2 se mira en su foto de BAJA+2 (dos meses antes de irse), como en el video.
Criterio fijado antes de correr: los perfiles pasan al dashboard si en 2019 cada uno queda a menos de 10 puntos de
su proporción en el video (sueldo 5,5%, activos 23,7%, endeudados 31,1%, casi no usan 39,7%).
Uso: python -m experimentos.perfiles_2019
"""
import duckdb
import numpy as np
import pandas as pd

from pipeline.target import CLASES
from pipeline.validacion_datos import CARPETA_HISTORIA

MESES = [201901, 201902, 201903, 201904, 201905, 201906, 201907, 201908, 201909, 201910]
# Meses sin variables rotas que afecten los rasgos (transferencias desde 201906; 201910 con homebanking en cero)
MESES_RASGOS = [201906, 201907, 201908, 201909]
VIDEO = {"sueldo": 0.055, "activos": 0.237, "endeudados": 0.311, "casi_no_usan": 0.397}
POSICIONES = ["mcuentas_saldo", "mtarjeta_visa_consumo", "mpayroll"]
# Cortes elegidos con 2021
MOVIMIENTOS_ACTIVOS, MOVIMIENTOS_ENDEUDADOS = 45, 28


def leer_bajas2(mes):
    """Variables de los BAJA+2 de `mes`, con la posición de algunos montos entre todos los clientes del mes."""
    ruta = (CARPETA_HISTORIA / f"{mes}.parquet").as_posix()
    rangos = ", ".join(f'CASE WHEN "{m}" IS NULL THEN NULL ELSE percent_rank() OVER (ORDER BY "{m}") END AS "{m}_pos"'
                       for m in POSICIONES)
    with duckdb.connect() as con:
        return con.execute(f"""
            WITH mes AS (SELECT *, {rangos} FROM read_parquet('{ruta}'))
            SELECT mes.* FROM mes JOIN read_parquet('{CLASES.as_posix()}') c USING (numero_de_cliente, foto_mes)
            WHERE c.clase_ternaria = 'BAJA+2'
        """).df()


def por_reglas(d):
    sueldo = d["cpayroll_trx"].fillna(0) > 0
    rojo = d["mcuentas_saldo"] < 0
    sin_visa = d["mtarjeta_visa_consumo"].fillna(0) <= 0
    mov = d["ctrx_quarter"]
    return np.select([sueldo, ~sueldo & rojo & (mov <= MOVIMIENTOS_ENDEUDADOS) & sin_visa, ~sueldo & (mov >= MOVIMIENTOS_ACTIVOS)],
                     ["sueldo", "endeudados", "activos"], "casi_no_usan")


def por_arbol(d):
    """El árbol de 3 niveles elegido con 2021, escrito como reglas (los NULL van por la rama de la izquierda)."""
    mov, saldo = d["ctrx_quarter"], d["mcuentas_saldo_pos"].fillna(0)
    visa, sueldo = d["mtarjeta_visa_consumo_pos"].fillna(0), d["mpayroll_pos"].fillna(0)
    return np.select([(mov <= 41.5) & (saldo <= 0.16) & (visa <= 0.17), (mov <= 41.5) & (saldo <= 0.16),
                      (mov <= 41.5) & (sueldo <= 0.48), mov <= 41.5, sueldo <= 0.47],
                     ["endeudados", "casi_no_usan", "casi_no_usan", "sueldo", "activos"], "sueldo")


def rasgos(d, perfil):
    """Rasgos de cada perfil para comparar con el reporte del video."""
    return pd.DataFrame({
        "clientes": d.groupby(perfil).size(),
        "% cobra sueldo": 100 * (d["cpayroll_trx"].fillna(0) > 0).groupby(perfil).mean(),
        "% cuenta en rojo": 100 * (d["mcuentas_saldo"] < 0).groupby(perfil).mean(),
        "movimientos (mediana)": d["ctrx_quarter"].groupby(perfil).median(),
        "% consume con Visa": 100 * (d["mtarjeta_visa_consumo"].fillna(0) > 0).groupby(perfil).mean(),
        "% le cobran mantenimiento": 100 * (d["mcomisiones_mantenimiento"].fillna(0) > 0).groupby(perfil).mean(),
    }).round(1)


def main():
    todos = pd.concat([leer_bajas2(m) for m in MESES], ignore_index=True)
    todos["reglas"], todos["arbol"] = por_reglas(todos), por_arbol(todos)
    for version in ("reglas", "arbol"):
        tabla = pd.crosstab(todos["foto_mes"], todos[version], normalize="index").mul(100).round(1)
        tabla["BAJA+2"] = todos.groupby("foto_mes").size()
        print(f"\n=== {version}: % de los BAJA+2 de cada mes en cada perfil ===")
        print(tabla.to_string())
        rasgo_meses = todos[todos["foto_mes"].isin(MESES_RASGOS)]
        total = rasgo_meses[version].value_counts(normalize=True)
        print(f"\n{version}, 201906 a 201909 contra el video (puntos de diferencia):")
        for p, v in VIDEO.items():
            print(f"  {p:14} {100 * total.get(p, 0):5.1f}% contra {100 * v:4.1f}%  ({100 * (total.get(p, 0) - v):+5.1f})")
        print(f"\n{version}, rasgos de cada perfil (201906 a 201909):")
        print(rasgos(rasgo_meses, rasgo_meses[version]).to_string())
    acuerdo = (todos["reglas"] == todos["arbol"]).mean()
    print(f"\nReglas y árbol coinciden en el {100 * acuerdo:.1f}% de los BAJA+2 de 2019")


if __name__ == "__main__":
    main()
