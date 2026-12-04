"""Diagnóstico: ¿las derivadas de las variables del resumen de tarjeta cambian más de distribución que las demás?

Las variables Visa_* y Master_* son una foto del último resumen, que cierra en un día que se corre con el calendario. La
idea a evaluar es que sus derivadas (lags, deltas, cambios relativos y tendencia) mezclan lo que hizo el cliente con el
día de cierre, y por eso cambian más de un mes a otro. Si es así, conviene probar entrenar sin ellas.

Para cada mes de 201905 a 201910 calcula el PSI de cada feature contra el mes anterior y lo resume en cuatro grupos:
valores y derivadas, del resumen de tarjeta y del resto. También lista las features que más cambian. Solo usa 2019.

Uso: python -m experimentos.drift_resumen_tarjeta
Guarda el PSI de cada feature y mes en experimentos/resultados/drift_resumen_tarjeta.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.features import SUFIJOS_HISTORIA_CURADA, calcular_features
from pipeline.validacion_datos import calcular_psi

MESES = [201904, 201905, 201906, 201907, 201908, 201909, 201910]
DERIVADAS = ("_lag1", "_lag2", "_delta1", "_delta2", "_relativo1", "_relativo2", "_tendencia4")
RESULTADO = Path("experimentos/resultados/drift_resumen_tarjeta.csv")


def grupo(feature):
    tarjeta = feature.startswith(("Visa_", "Master_"))
    derivada = feature.endswith(DERIVADAS)
    return ("resumen de tarjeta" if tarjeta else "resto") + (", derivadas" if derivada else ", valores")


def main():
    features = calcular_features(MESES)
    columnas = [c for c in features.columns if c not in ("numero_de_cliente", "foto_mes")
                and not c.endswith(SUFIJOS_HISTORIA_CURADA)]
    filas = []
    for anterior, mes in zip(MESES[:-1], MESES[1:]):
        referencia = features[features["foto_mes"] == anterior]
        actual = features[features["foto_mes"] == mes]
        for c in columnas:
            ref = referencia[c].to_numpy(np.float64)
            # Una feature vacía en alguno de los dos meses no se compara: eso ya lo maneja la regla de features vacías
            if np.isnan(ref).all() or actual[c].isna().all():
                continue
            filas.append({"mes": mes, "feature": c, "grupo": grupo(c),
                          "psi": calcular_psi(ref, actual[c].to_numpy(np.float64))})
    tabla = pd.DataFrame(filas)
    RESULTADO.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(RESULTADO, index=False)

    print("PSI contra el mes anterior, mediana por grupo:")
    print(tabla.pivot_table(index="grupo", columns="mes", values="psi", aggfunc="median").round(3).to_string())
    print("\nProporción de features con PSI > 0,25 (cambio fuerte), por grupo:")
    print(tabla.assign(fuerte=tabla["psi"] > 0.25)
          .pivot_table(index="grupo", columns="mes", values="fuerte", aggfunc="mean").round(2).to_string())
    print("\nLas 20 features con mayor PSI promedio en los seis meses:")
    print(tabla.groupby(["feature", "grupo"])["psi"].mean().sort_values(ascending=False).head(20).round(3).to_string())
    print(f"\nTabla completa en {RESULTADO}")


if __name__ == "__main__":
    main()
