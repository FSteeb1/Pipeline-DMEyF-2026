"""Diagnóstico para la segunda etapa: dónde se equivoca el campeón cerca del corte, mes por mes, en 2019.

Para cada mes de 201906 a 201910 entrena el campeón como lo haría el pipeline (ventana, semillas y reglas de
config.yaml) y puntúa el mes. Ese score es "fuera de muestra": el modelo no vio la clase del mes. Lo guarda con la
clase en datos/scores_fuera_de_muestra/<modelo>/<mes>.parquet, para usarlo después al entrenar y evaluar la segunda
etapa.
Si el archivo ya existe, no vuelve a entrenar.

Después ordena a los clientes de cada mes por score y mide la tasa local de BAJA+2 según el puesto:
- por tramos del 0,25% de la cartera, del primero al 10%;
- y en qué puesto (como % de la cartera) la tasa local, suavizada, baja del 5%, del 2,5% y del 1%.
Contactar a un cliente conviene si su probabilidad de BAJA+2 supera 27.500 / 1.100.000 = 2,5%. La franja dudosa es la
zona donde la tasa local está cerca de ese valor: ahí el orden decide si el contacto gana o pierde.

Uso: python -m experimentos.franja_dudosa [--modelo sin_baja3_reciente] [--meses 201906 ... 201912]
Por defecto, el ponderado en 201906 a 201910. Guarda la tabla de tramos en
experimentos/resultados/franja_dudosa_<modelo>.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.entrenamiento import entrenar, leer_config
from pipeline.features import calcular_features, features_vacias
from pipeline.scoring import aplicar, cargar_modelos, leer_clase

MESES = [201906, 201907, 201908, 201909, 201910]
CARPETA_SCORES = Path("datos/scores_fuera_de_muestra")
CARPETA_RESULTADOS = Path("experimentos/resultados")
TRAMO = 0.0025          # ancho de cada tramo, como proporción de la cartera
HASTA = 0.10            # hasta qué proporción de la cartera se miran los tramos
VENTANA = 1001          # clientes del promedio móvil para la tasa local suavizada
UMBRALES = [0.05, 0.025, 0.01]


def score_fuera_de_muestra(mes, config, modelo="ponderado"):
    """Score de `modelo` para `mes` con el modelo entrenado para ese mes, y la clase real."""
    ruta = CARPETA_SCORES / modelo / f"{mes}.parquet"
    if ruta.exists():
        return pd.read_parquet(ruta)
    features = calcular_features([mes])
    sacar = features_vacias(features, mes) if config["modelos"][modelo].get("sacar_features_vacias") else []
    entrenar(mes, modelo, config, sacar)
    tabla = aplicar(cargar_modelos(mes, modelo), features).merge(leer_clase(mes), on="numero_de_cliente")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_parquet(ruta, index=False)
    return tabla


def ordenar(tabla):
    """Clientes de mayor a menor score; a igual score, por número de cliente (como decision.py)."""
    orden = tabla.sort_values(["score", "numero_de_cliente"], ascending=[False, True]).reset_index(drop=True)
    return orden.assign(baja2=(orden["clase_ternaria"] == "BAJA+2").astype(float),
                        puesto=np.arange(1, len(orden) + 1) / len(orden))


def tramos(orden, mes):
    """Tasa de BAJA+2 en cada tramo de puestos."""
    limites = np.arange(0, HASTA + TRAMO / 2, TRAMO)
    filas = []
    for desde, hasta in zip(limites[:-1], limites[1:]):
        tramo = orden[(orden["puesto"] > desde) & (orden["puesto"] <= hasta)]
        filas.append({"mes": mes, "desde": round(desde, 4), "hasta": round(hasta, 4),
                      "clientes": len(tramo), "bajas2": int(tramo["baja2"].sum()), "tasa": tramo["baja2"].mean()})
    return filas


def cruces(orden):
    """Primer puesto (como proporción de la cartera) desde el cual la tasa local suavizada queda debajo de cada umbral."""
    local = orden["baja2"].rolling(VENTANA, center=True, min_periods=VENTANA // 2).mean()
    resultado = {}
    for umbral in UMBRALES:
        # El último puesto donde la tasa todavía está en o sobre el umbral: desde ahí para abajo, queda debajo
        encima = np.flatnonzero(local.to_numpy() >= umbral)
        resultado[umbral] = orden["puesto"].iloc[encima[-1]] if len(encima) else np.nan
    return resultado


def main():
    config = leer_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", choices=list(config["modelos"]), default="ponderado")
    parser.add_argument("--meses", nargs="+", type=int, default=MESES)
    args = parser.parse_args()
    resultado = CARPETA_RESULTADOS / f"franja_dudosa_{args.modelo}.csv"
    filas, resumen = [], []
    for mes in args.meses:
        orden = ordenar(score_fuera_de_muestra(mes, config, args.modelo))
        filas += tramos(orden, mes)
        cortes = cruces(orden)
        enviados = orden["puesto"] <= 0.025
        resumen.append({"mes": mes, "clientes": len(orden), "bajas2": int(orden["baja2"].sum()),
                        "capturadas_al_2,5%": f"{orden.loc[enviados, 'baja2'].sum() / orden['baja2'].sum():.0%}",
                        **{f"baja_del_{u:.1%}": f"{c:.2%}" for u, c in cortes.items()}})

    tabla = pd.DataFrame(filas)
    resultado.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(resultado, index=False)

    print("\nEn qué puesto (% de la cartera) la tasa local de BAJA+2 baja de cada umbral:")
    print(pd.DataFrame(resumen).to_string(index=False))
    print("\nTasa de BAJA+2 por tramo de puestos (%):")
    ancho = tabla.assign(tramo=lambda t: (100 * t["hasta"]).map(lambda x: f"hasta {x:.2f}%"))
    print((100 * ancho.pivot(index="tramo", columns="mes", values="tasa")).round(1)
          .reindex(ancho["tramo"].unique()).to_string())
    print(f"\nTabla completa en {resultado}")


if __name__ == "__main__":
    main()
