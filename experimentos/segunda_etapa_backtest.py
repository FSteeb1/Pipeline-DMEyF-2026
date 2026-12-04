"""Backtest en 2019 de la segunda etapa sobre el campeón (pasos 2 y 3).

Usa los scores fuera de muestra que guardó experimentos/franja_dudosa.py en datos/scores_fuera_de_muestra/, así que
no vuelve a entrenar el campeón.
Paso 2: entrena la segunda etapa con todas las variables en la franja de 201906 y 201907 y fija la lista de las
CANTIDAD que más usa. La lista sale solo de esos dos meses y se guarda en experimentos/resultados/.
Paso 3: con esa lista, para 201909 entrena con la franja de 201906 y 201907, y para 201910 con 201907 y 201908 (m-3 y
m-2, como haría el pipeline), reordena la franja del mes y compara la ganancia con proporción fija (2,5%) contra el
campeón sin reordenar. En los dos pasos se sacan las variables que vienen vacías en alguno de los meses que se usan
(los de entrenamiento y el mes a puntuar): dentro de la franja distinguirían un mes de otro, no a un cliente de otro.
Criterio, fijado antes de correr: si la suma de 201909 y 201910 gana más de 6 M, la segunda etapa pasa a ser la
campeona; entre -6 y +6 M queda como estrategia para seguir en 2020; si pierde más de 6 M, se descarta.

Uso: python -m experimentos.segunda_etapa_backtest [--modelo sin_baja3_reciente]
Por defecto, sobre el ponderado. Los resultados llevan el nombre del modelo.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from pipeline.features import calcular_features
from pipeline.ganancia import COSTO_ESTIMULO, GANANCIA_ACIERTO
from pipeline.segunda_etapa import NO_SON_VARIABLES, entrenar, filas_para_entrenar, importancia, reordenar, sin_vacias
from pipeline.semillas import SEMILLAS

CARPETA_SCORES = Path("datos/scores_fuera_de_muestra")
CARPETA_RESULTADOS = Path("experimentos/resultados")
FRANJA = (0.015, 0.05)        # del diagnóstico de 201906 a 201910 (experimentos/franja_dudosa.py)
PROPORCION = 0.025
CANTIDAD = 25
SEMILLAS_ETAPA = SEMILLAS[:5]
MESES_DE_LA_LISTA = [201906, 201907]
PRUEBAS = {201909: [201906, 201907], 201910: [201907, 201908]}


def tabla_del_mes(mes, modelo):
    """Score fuera de muestra y clase del modelo, con las features del mes."""
    scores = pd.read_parquet(CARPETA_SCORES / modelo / f"{mes}.parquet")
    return scores.merge(calcular_features([mes]), on="numero_de_cliente")


def ganancia(tabla):
    """Ganancia y aciertos de enviar al 2,5% de mayor score."""
    envios = round(PROPORCION * len(tabla))
    elegidos = tabla.sort_values(["score", "numero_de_cliente"], ascending=[False, True]).head(envios)
    aciertos = int((elegidos["clase_ternaria"] == "BAJA+2").sum())
    return aciertos * GANANCIA_ACIERTO - (envios - aciertos) * COSTO_ESTIMULO, aciertos, set(elegidos["numero_de_cliente"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", default="ponderado")
    modelo = parser.parse_args().modelo
    meses = sorted({m for entrena in PRUEBAS.values() for m in entrena} | set(PRUEBAS) | set(MESES_DE_LA_LISTA))
    tablas = {mes: tabla_del_mes(mes, modelo) for mes in meses}
    print(f"Meses cargados: {meses}", flush=True)

    # Paso 2: la lista fija de variables
    filas = filas_para_entrenar([tablas[m] for m in MESES_DE_LA_LISTA], FRANJA)
    todas = sin_vacias([c for c in filas.columns if c not in NO_SON_VARIABLES],
                       [tablas[m] for m in MESES_DE_LA_LISTA])
    modelos, _ = entrenar(filas, todas, SEMILLAS_ETAPA)
    usadas = importancia(modelos)
    lista = usadas.head(CANTIDAD).index.tolist()
    print(f"\nPaso 2: franja de {MESES_DE_LA_LISTA}, {len(filas)} clientes, "
          f"{int((filas['clase_ternaria'] == 'BAJA+2').sum())} BAJA+2; {int((usadas > 0).sum())} variables usadas")
    print(f"Las {CANTIDAD} que más usa:\n  " + "\n  ".join(lista), flush=True)
    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    (CARPETA_RESULTADOS / f"segunda_etapa_variables_{modelo}.json").write_text(
        json.dumps({"franja": FRANJA, "meses": MESES_DE_LA_LISTA, "variables": lista}, indent=2), encoding="utf-8")

    # Paso 3: backtest
    resultados = []
    for mes, entrena in PRUEBAS.items():
        variables = sin_vacias(lista, [tablas[m] for m in entrena + [mes]])
        filas = filas_para_entrenar([tablas[m] for m in entrena], FRANJA)
        modelos, calibracion = entrenar(filas, variables, SEMILLAS_ETAPA)
        reordenada = reordenar(tablas[mes], modelos, calibracion, variables, FRANJA)
        base, aciertos_base, enviados_base = ganancia(tablas[mes])
        nueva, aciertos_nueva, enviados_nueva = ganancia(reordenada)
        resultados.append({"mes": mes, "entrena_con": " ".join(map(str, entrena)), "variables": len(variables),
                           "ganancia_campeon": base, "ganancia_reordenada": nueva, "diferencia": nueva - base,
                           "aciertos_campeon": aciertos_base, "aciertos_reordenada": aciertos_nueva,
                           "clientes_que_cambian": len(enviados_nueva - enviados_base)})

    tabla = pd.DataFrame(resultados)
    tabla.to_csv(CARPETA_RESULTADOS / f"segunda_etapa_2019_{modelo}.csv", index=False)
    vista = tabla.copy()
    for columna in ["ganancia_campeon", "ganancia_reordenada", "diferencia"]:
        vista[columna] = (vista[columna] / 1e6).round(1)
    print("\nPaso 3: ganancia con proporción fija (millones)")
    print(vista.to_string(index=False))
    suma = tabla["diferencia"].sum() / 1e6
    decision = ("pasa a ser la campeona" if suma > 6 else "se descarta" if suma < -6
                else "queda como estrategia para seguir en 2020")
    print(f"\nDiferencia en la suma de 201909 y 201910: {suma:+.1f} M. Según el criterio fijado, {decision}.")


if __name__ == "__main__":
    main()
