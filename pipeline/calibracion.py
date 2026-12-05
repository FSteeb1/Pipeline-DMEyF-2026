"""Traducción del score del modelo a probabilidad de BAJA+2.

Se aprende en el mes conocido (m-2): el modelo de m no lo vio al entrenar y su BAJA+2 ya se sabe.
Tres métodos, para comparar cuál funciona mejor:
- grupos: los clientes ordenados por score, en grupos de igual tamaño; cada grupo recibe su tasa de BAJA+2.
- isotonica: regresión isotónica (a mayor score, mayor o igual probabilidad).
- platt: regresión logística sobre el log-odds del score.
En producción solo se usa platt_nivel_largo, pero los tres métodos quedan para el backtest (experimentos/backtest.py).
igualar_media todavía no se usa en producción: experimentos/calibracion_2019.py la compara con corregir_nivel.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

METODOS = ("grupos", "isotonica", "platt")


def log_odds(score):
    acotado = np.clip(score, 1e-6, 1 - 1e-6)
    return np.log(acotado / (1 - acotado))


def por_grupos(score, es_baja2, clientes_por_grupo):
    cantidad = max(len(score) // clientes_por_grupo, 1)
    # Bordes entre grupos; si hay scores repetidos, dos bordes pueden coincidir y se unen
    bordes = np.unique(np.quantile(score, np.linspace(0, 1, cantidad + 1)[1:-1]))
    grupo = np.searchsorted(bordes, score, side="right")
    tasas = np.array([es_baja2[grupo == g].mean() for g in range(len(bordes) + 1)])
    return lambda nuevo: tasas[np.searchsorted(bordes, nuevo, side="right")]


def isotonica(score, es_baja2):
    modelo = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(score, es_baja2)
    return modelo.predict


def platt(score, es_baja2):
    # Sin regularización
    modelo = LogisticRegression(C=np.inf).fit(log_odds(score).reshape(-1, 1), es_baja2)
    return lambda nuevo: modelo.predict_proba(log_odds(nuevo).reshape(-1, 1))[:, 1]


def calibrar(score, es_baja2, clientes_por_grupo):
    """Devuelve {método: función que traduce un score a probabilidad de BAJA+2}."""
    es_baja2 = np.asarray(es_baja2, dtype=float)
    return {"grupos": por_grupos(score, es_baja2, clientes_por_grupo),
            "isotonica": isotonica(score, es_baja2),
            "platt": platt(score, es_baja2)}


def corregir_nivel(probabilidad, tasa_de_calibracion, tasa_objetivo):
    """Corre la probabilidad en escala log-odds para que su tasa base pase de una a otra."""
    corrida = log_odds(probabilidad) + log_odds(tasa_objetivo) - log_odds(tasa_de_calibracion)
    return 1 / (1 + np.exp(-corrida))


def sigmoide(x):
    """Inversa de log_odds: pasa de log-odds a probabilidad."""
    return 1 / (1 + np.exp(-x))


def igualar_media(probabilidad, tasa_objetivo):
    """Corre todas las probabilidades la misma cantidad en log-odds hasta que su promedio sea `tasa_objetivo`.

    El corrimiento se busca por bisección entre -30 y 30: si el promedio queda alto, se baja, y si queda bajo,
    se sube. log_odds acota los valores entre -13,8 y 13,8, así que en ese intervalo el promedio va de casi 0
    a casi 1 y cualquier tasa razonable queda adentro.
    """
    base = log_odds(probabilidad)
    abajo, arriba = -30.0, 30.0
    # Cada vuelta parte el intervalo a la mitad: después de 60 queda en 60 / 2**60
    for _ in range(60):
        medio = (abajo + arriba) / 2
        if sigmoide(base + medio).mean() > tasa_objetivo:
            arriba = medio
        else:
            abajo = medio
    return sigmoide(base + (abajo + arriba) / 2)


def platt_nivel_largo(score, es_baja2, tasa_larga):
    """Platt ajustado en el mes conocido, corregido para que la tasa de BAJA+2 sea `tasa_larga`.

    La tasa de un solo mes salta mucho y no anticipa la del siguiente; la forma de la curva sí se aprovecha.
    """
    traducir = platt(score, np.asarray(es_baja2, dtype=float))
    tasa_del_mes = float(np.mean(es_baja2))
    return lambda nuevo: corregir_nivel(traducir(nuevo), tasa_del_mes, tasa_larga)
