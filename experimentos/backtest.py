"""Backtest en 2019 de las estrategias de corte y de las variantes de calibración.

Para cada mes de prueba (201908, 201909 y 201910) hace lo mismo que el pipeline: entrena el modelo con
m-5 a m-3 y lo aplica al mes y a los meses conocidos. Después compara, con las bajas reales del mes,
la ganancia de cada estrategia:
- proporción fija (2,5%) y proporción óptima de m-2;
- umbral 0,025 con cada método de calibración (grupos, isotónica, Platt), en tres variantes:
  - solo_m2: calibrado con m-2, como hoy;
  - varios_meses: calibrado con m-2 y con m-6 y m-7, anteriores a la ventana de entrenamiento;
  - nivel_largo: la calibración de m-2, corregida para que la tasa de BAJA+2 sea la promedio de todos
    los meses conocidos y no solo la de m-2.
Nota: 201908 es el mes con que la búsqueda eligió los hiperparámetros, y de donde salió el 2,5%, así que ahí los
resultados son optimistas. 201909 y 201910 son comparaciones limpias.
Entrena con las funciones del pipeline (los modelos quedan en modelos/ponderado/<mes>/ y en el registro),
pero no escribe en output/ ni en datos/. Guarda experimentos/resultados/backtest_2019.csv.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from pipeline.calibracion import calibrar, log_odds
from pipeline.entrenamiento import entrenar, leer_config, mes_de_periodo
from pipeline.features import calcular_features, periodo
from pipeline.ganancia import COSTO_ESTIMULO, GANANCIA_ACIERTO, ganancia_suavizada
from pipeline.scoring import aplicar, cargar_modelos, leer_clase
from pipeline.target import CLASES

MESES_PRUEBA = [201908, 201909, 201910]
MESES_ATRAS_EXTRA = [6, 7]   # meses conocidos anteriores a la ventana de entrenamiento (m-5 a m-3)
MODELO = "ponderado"
UMBRAL = 0.025
PROPORCION = 0.025
RESULTADO = Path("experimentos/resultados/backtest_2019.csv")


def atras(mes, meses):
    return mes_de_periodo(periodo(mes) - meses)


def con_clase(modelos, features, mes):
    """Score del mes y si cada cliente fue BAJA+2."""
    tabla = aplicar(modelos, features[features["foto_mes"] == mes]).merge(leer_clase(mes), on="numero_de_cliente")
    return tabla.assign(baja2=tabla["clase_ternaria"] == "BAJA+2")


def tasa_promedio(hasta):
    """Tasa de BAJA+2 de todos los meses con clase conocida hasta `hasta` inclusive."""
    with duckdb.connect() as con:
        return con.execute(f"""
            SELECT avg(CASE WHEN clase_ternaria = 'BAJA+2' THEN 1.0 ELSE 0.0 END)
            FROM read_parquet('{CLASES.as_posix()}')
            WHERE foto_mes <= {hasta} AND clase_ternaria IS NOT NULL
        """).fetchone()[0]


def corregir_nivel(probabilidad, tasa_de_calibracion, tasa_objetivo):
    """Corre la probabilidad en escala log-odds para que su tasa base pase de una a otra."""
    corrida = log_odds(probabilidad) + log_odds(tasa_objetivo) - log_odds(tasa_de_calibracion)
    return 1 / (1 + np.exp(-corrida))


def ganancia(tabla, envios):
    """Ganancia real de enviar a los `envios` clientes de mayor score."""
    elegidos = tabla.sort_values(["score", "numero_de_cliente"], ascending=[False, True]).head(envios)
    aciertos = int(elegidos["baja2"].sum())
    return aciertos * GANANCIA_ACIERTO - (envios - aciertos) * COSTO_ESTIMULO


def probar_mes(mes, config):
    clientes_por_grupo = config["calibracion"]["clientes_por_grupo"]
    entrenar(mes, MODELO, config)
    modelos = cargar_modelos(mes, MODELO)
    conocidos = [atras(mes, 2)] + [atras(mes, meses) for meses in MESES_ATRAS_EXTRA]
    features = calcular_features([mes] + conocidos)

    del_mes = con_clase(modelos, features, mes)
    del_m2 = con_clase(modelos, features, conocidos[0])
    varios = pd.concat([del_m2] + [con_clase(modelos, features, m) for m in conocidos[1:]])
    tasa_larga = tasa_promedio(conocidos[0])

    envios = {"proporcion_fija": round(PROPORCION * len(del_mes))}
    _, envios_m2 = ganancia_suavizada(del_m2["score"].to_numpy(), del_m2["baja2"].to_numpy())
    envios["optimo_m2"] = round(envios_m2 / len(del_m2) * len(del_mes))
    for variante, base in [("solo_m2", del_m2), ("varios_meses", varios), ("nivel_largo", del_m2)]:
        traducciones = calibrar(base["score"].to_numpy(), base["baja2"].to_numpy(), clientes_por_grupo)
        for metodo, traducir in traducciones.items():
            probabilidad = traducir(del_mes["score"].to_numpy())
            if variante == "nivel_largo":
                probabilidad = corregir_nivel(probabilidad, base["baja2"].mean(), tasa_larga)
            envios[f"umbral_{metodo}_{variante}"] = int((probabilidad >= UMBRAL).sum())

    filas = [{"mes": mes, "estrategia": e, "envios": n, "ganancia": ganancia(del_mes, n)} for e, n in envios.items()]
    maximo, envios_maximo = ganancia_suavizada(del_mes["score"].to_numpy(), del_mes["baja2"].to_numpy())
    filas.append({"mes": mes, "estrategia": "maximo_de_la_curva", "envios": envios_maximo, "ganancia": maximo})
    print(f"{mes}: {int(del_mes['baja2'].sum())} BAJA+2; m-2 con tasa {del_m2['baja2'].mean():.4f}, "
          f"promedio largo {tasa_larga:.4f}", flush=True)
    return filas


def main():
    config = leer_config()
    resultados = pd.DataFrame([fila for mes in MESES_PRUEBA for fila in probar_mes(mes, config)])
    RESULTADO.parent.mkdir(parents=True, exist_ok=True)
    resultados.to_csv(RESULTADO, index=False)

    tabla = resultados.pivot(index="estrategia", columns="mes", values="ganancia") / 1e6
    tabla["total"] = tabla.sum(axis=1)
    tabla["total_sin_201908"] = tabla[[201909, 201910]].sum(axis=1)
    print("\nGanancia (millones):")
    print(tabla.sort_values("total_sin_201908", ascending=False).round(1).to_string())
    print("\nEnvíos:")
    print(resultados.pivot(index="estrategia", columns="mes", values="envios").to_string())


if __name__ == "__main__":
    main()
