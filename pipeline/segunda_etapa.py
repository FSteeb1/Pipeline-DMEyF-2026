"""Segunda etapa: reordena la franja dudosa del ranking del campeón.

La franja son los clientes que el campeón deja entre el 1,5% y el 5% de la cartera (config.yaml), donde la tasa de
BAJA+2 anda cerca del 2,5% a partir del cual contactar deja de convenir: ahí el orden decide si el contacto gana o pierde.
Un modelo chico se entrena con la franja de meses con clase conocida, partiendo del score fuera de muestra del campeón
(el que les dio un modelo que no vio su clase), y aprende a corregir ese orden. En el mes a puntuar reordena la franja:
no cambia los valores del score, cambia a quién le toca cada uno. Los clientes de fuera de la franja no se mueven.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from pipeline.features import features_vacias

# Modelo chico y muy regularizado: la franja de dos meses son unas 9.000 filas con unas 250 BAJA+2
PARAMETROS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 4, "min_data_in_leaf": 200,
              "feature_fraction": 0.3, "lambda_l2": 20.0, "max_bin": 63, "verbosity": -1}
RONDAS = 100
NO_SON_VARIABLES = ["numero_de_cliente", "foto_mes", "score", "clase_ternaria"]


def logit(probabilidad):
    p = np.clip(probabilidad, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def puestos(tabla):
    """Puesto de cada cliente como proporción de la cartera (0 a 1), con el mismo orden que decision.py:
    mayor score primero y, a igual score, menor número de cliente."""
    orden = np.lexsort((tabla["numero_de_cliente"].to_numpy(), -tabla["score"].to_numpy()))
    puesto = np.empty(len(tabla))
    puesto[orden] = np.arange(1, len(tabla) + 1) / len(tabla)
    return puesto


def en_franja(tabla, franja):
    puesto = puestos(tabla)
    return (puesto > franja[0]) & (puesto <= franja[1])


def sin_vacias(variables, tablas):
    """Saca las variables que vienen en NULL para todos los clientes de alguno de los meses (por ejemplo, el lag de
    una variable anulada). Dentro de la franja, una feature así distingue un mes de otro, no a un cliente de otro, y
    el modelo aprendería la diferencia de tasa entre meses."""
    vacias = set()
    for tabla in tablas:
        vacias.update(features_vacias(tabla, int(tabla["foto_mes"].iloc[0])))
    return [v for v in variables if v not in vacias]


def filas_para_entrenar(tablas, franja):
    """Clientes de la franja de cada mes con clase, sin las BAJA+1: se aprende BAJA+2 contra CONTINUA.
    Cada tabla es un mes: numero_de_cliente, score fuera de muestra, clase_ternaria y las features."""
    partes = []
    for tabla in tablas:
        franja_del_mes = tabla[en_franja(tabla, franja)]
        partes.append(franja_del_mes[franja_del_mes["clase_ternaria"] != "BAJA+1"])
    return pd.concat(partes, ignore_index=True)


def entrenar(filas, variables, semillas):
    """Un modelo por semilla. Todos parten del logit del score calibrado en la franja (regresión logística), así
    aprenden solo la corrección y no el nivel. Devuelve los modelos y la calibración."""
    es_baja2 = (filas["clase_ternaria"] == "BAJA+2").to_numpy().astype(int)
    punto_de_partida = logit(filas["score"].to_numpy()).reshape(-1, 1)
    calibracion = LogisticRegression(C=np.inf).fit(punto_de_partida, es_baja2)
    inicio = calibracion.decision_function(punto_de_partida)
    modelos = [lgb.train({**PARAMETROS, "seed": semilla},
                         lgb.Dataset(filas[variables], label=es_baja2, init_score=inicio), num_boost_round=RONDAS)
               for semilla in semillas]
    return modelos, calibracion


def importancia(modelos):
    """Ganancia en los cortes de cada variable, sumada entre los modelos, de mayor a menor."""
    total = sum(pd.Series(m.feature_importance("gain"), index=m.feature_name()) for m in modelos)
    return total.sort_values(ascending=False)


def reordenar(tabla, modelos, calibracion, variables, franja):
    """Copia de la tabla del mes con el score reordenado dentro de la franja.

    Cada cliente de la franja recibe un puesto por el score corregido (punto de partida más la corrección de los
    modelos) y otro por el score del campeón; se ordenan por la suma de los dos, así la corrección pesa lo mismo que el
    campeón y no lo reemplaza. Los valores de score de la franja se reparten en ese orden nuevo."""
    tabla = tabla.reset_index(drop=True)
    indices = np.flatnonzero(en_franja(tabla, franja))
    base = tabla["score"].to_numpy()[indices]
    inicio = calibracion.decision_function(logit(base).reshape(-1, 1))
    correccion = np.mean([m.predict(tabla.loc[indices, variables], raw_score=True) for m in modelos], axis=0)
    suma_de_puestos = pd.Series(inicio + correccion).rank().to_numpy() + pd.Series(base).rank().to_numpy()
    reordenado = np.empty(len(indices))
    reordenado[np.argsort(-suma_de_puestos, kind="stable")] = np.sort(base)[::-1]
    score = tabla["score"].to_numpy().copy()
    score[indices] = reordenado
    return tabla.assign(score=score)
