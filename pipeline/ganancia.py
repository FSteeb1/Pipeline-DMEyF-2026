"""Ganancia de una lista de envíos."""
import numpy as np

GANANCIA_ACIERTO, COSTO_ESTIMULO = 1_072_500, 27_500
# La curva de ganancia se suaviza con un promedio móvil de 501 envíos antes de buscar su máximo
VENTANA_SUAVIZADO = 501


def ganancia_acumulada(score, es_baja2):
    """Curva de ganancia: la ganancia de enviar a los 1, 2, 3... clientes de mayor score."""
    orden = np.argsort(-score, kind="stable")
    return np.cumsum(np.where(es_baja2[orden], GANANCIA_ACIERTO, -COSTO_ESTIMULO))


def ganancia_suavizada(score, es_baja2):
    """Máximo de la curva de ganancia suavizada y la cantidad de envíos donde se alcanza."""
    acumulada = ganancia_acumulada(score, es_baja2)
    suavizada = np.convolve(acumulada, np.ones(VENTANA_SUAVIZADO) / VENTANA_SUAVIZADO, mode="valid")
    mejor = int(np.argmax(suavizada))
    # suavizada[k] promedia los cortes de k + 1 a k + 501 envíos: su centro es k + 251
    return float(suavizada[mejor]), mejor + VENTANA_SUAVIZADO // 2 + 1
