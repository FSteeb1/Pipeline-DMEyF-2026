"""Medición en 2019 de la columna probabilidad: de qué muestra sale la forma de Platt y cómo se fija el nivel.

Para cada mes de prueba (201908, 201909 y 201910) entrena, con las funciones del pipeline, el modelo del mes y
el de m-2. Ajusta Platt con cuatro muestras de calibración (la forma):
- m2_modelo_del_mes: m-2 puntuado con el modelo del mes, como hoy (sus BAJA+2 son BAJA+3 de m-3);
- m2_prediccion_guardada: m-2 puntuado con el modelo de m-2, que es lo que el pipeline guarda al procesar m-2;
- m6 y m7: esos meses puntuados con el modelo del mes (las BAJA+2 de m-6 son BAJA+1 de m-5).
Y prueba tres maneras de fijar el nivel:
- corrimiento_tasa_larga: corre los log-odds de la tasa del mes de calibración a la tasa larga, como hoy;
- media_tasa_larga: corre los log-odds hasta que el promedio del mes sea la tasa larga;
- media_tasa_3_meses: igual, con la tasa de m-4 a m-2.
Para cada combinación compara con las BAJA+2 reales del mes la suma de probabilidades, el Brier (error
cuadrático medio entre la probabilidad y el resultado) y los clientes con probabilidad >= 0,025. Como
referencia agrega el Brier de darles a todos la tasa larga. 201909 y 201910 son los meses limpios; 201908 es
el mes con que la búsqueda eligió los hiperparámetros.
Entrena con las funciones del pipeline (los modelos quedan en modelos/<modelo>/<mes>/ y en el registro),
pero no escribe en output/ ni en datos/. Guarda experimentos/resultados/calibracion_2019_<modelo>.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experimentos.backtest import atras, con_clase
from pipeline.calibracion import corregir_nivel, igualar_media, platt
from pipeline.entrenamiento import entrenar, leer_config
from pipeline.features import calcular_features
from pipeline.scoring import cargar_modelos, leer_clase, tasa_promedio

MESES_PRUEBA = [201908, 201909, 201910]
UMBRAL = 0.025
CARPETA_RESULTADOS = Path("experimentos/resultados")


def tasa_reciente(hasta, meses=3):
    """Tasa de BAJA+2 de los `meses` meses conocidos que terminan en `hasta`."""
    clases = pd.concat([leer_clase(atras(hasta, k)) for k in range(meses)])
    return float((clases["clase_ternaria"] == "BAJA+2").mean())


def medir(mes, forma, nivel, probabilidad, es_baja2):
    return {"mes": mes, "forma": forma, "nivel": nivel,
            "suma_probabilidades": float(probabilidad.sum()), "bajas2": int(es_baja2.sum()),
            "brier": float(np.mean((probabilidad - es_baja2) ** 2)),
            "clientes_sobre_umbral": int((probabilidad >= UMBRAL).sum())}


def probar_mes(mes, config, modelo):
    m2 = atras(mes, 2)
    entrenar(mes, modelo, config)
    entrenar(m2, modelo, config)
    modelos_del_mes, modelos_de_m2 = cargar_modelos(mes, modelo), cargar_modelos(m2, modelo)
    anteriores = {"m6": atras(mes, 6), "m7": atras(mes, 7)}
    features = calcular_features([mes, m2, *anteriores.values()])

    del_mes = con_clase(modelos_del_mes, features, mes)
    formas = {"m2_modelo_del_mes": con_clase(modelos_del_mes, features, m2),
              "m2_prediccion_guardada": con_clase(modelos_de_m2, features, m2)}
    formas.update({nombre: con_clase(modelos_del_mes, features, m) for nombre, m in anteriores.items()})
    tasa_larga, tasa_3 = tasa_promedio(m2), tasa_reciente(m2)
    es_baja2 = del_mes["baja2"].to_numpy(dtype=float)

    filas = [medir(mes, "constante", "tasa_larga", np.full(len(del_mes), tasa_larga), es_baja2)]
    for forma, base in formas.items():
        base_baja2 = base["baja2"].to_numpy(dtype=float)
        sin_nivel = platt(base["score"].to_numpy(), base_baja2)(del_mes["score"].to_numpy())
        niveles = {"corrimiento_tasa_larga": corregir_nivel(sin_nivel, base_baja2.mean(), tasa_larga),
                   "media_tasa_larga": igualar_media(sin_nivel, tasa_larga),
                   "media_tasa_3_meses": igualar_media(sin_nivel, tasa_3)}
        filas += [medir(mes, forma, nivel, probabilidad, es_baja2) for nivel, probabilidad in niveles.items()]
    print(f"{mes}: {int(es_baja2.sum())} BAJA+2 en {len(del_mes)} clientes; tasa larga {tasa_larga:.4f}, "
          f"últimos 3 meses {tasa_3:.4f}", flush=True)
    return filas


def main():
    config = leer_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", choices=list(config["modelos"]), default="ponderado")
    modelo = parser.parse_args().modelo
    resultados = pd.DataFrame([fila for mes in MESES_PRUEBA for fila in probar_mes(mes, config, modelo)])
    destino = CARPETA_RESULTADOS / f"calibracion_2019_{modelo}.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    resultados.to_csv(destino, index=False)

    resultados["esperadas_sobre_reales"] = resultados["suma_probabilidades"] / resultados["bajas2"]
    for titulo, columna, escala in [("Brier x 1.000", "brier", 1000),
                                    ("BAJA+2 esperadas sobre reales", "esperadas_sobre_reales", 1),
                                    ("Clientes con probabilidad >= 0,025", "clientes_sobre_umbral", 1)]:
        tabla = resultados.pivot_table(index=["forma", "nivel"], columns="mes", values=columna) * escala
        print(f"\nModelo {modelo}. {titulo}:\n{tabla.round(4).to_string()}")


if __name__ == "__main__":
    main()
