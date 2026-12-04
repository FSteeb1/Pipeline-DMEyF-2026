"""Desempeño de cada modelo y estrategia en un mes cuyas bajas ya se conocen.

Cuando llega el mes m se conoce la BAJA+2 de m-2. Para ese mes calcula con lo que se guardó al procesarlo:
- por estrategia: envíos, BAJA+2 acertadas y ganancia realizada;
- por modelo: AUC, máximo de la curva de ganancia (sin suavizar y suavizada) y sus envíos, y cuántas
  BAJA+2 esperaba la probabilidad calibrada (la suma de las probabilidades), para comparar con cuántas hubo;
  además guarda la curva de ganancia en reportes/curvas_ganancia.csv;
- del mes: cuántas BAJA+2 hubo y la ganancia máxima posible (todas acertadas, sin envíos de más).
Las filas van a la tabla de métricas (pipeline/reporte.py).
estabilidad_del_score compara la distribución del score del mes procesado con la del mes anterior (PSI):
es el primer aviso de que algo cambió, sin esperar dos meses a conocer las bajas.
Uso suelto, para meses ya procesados: python -m pipeline.desempeno <yyyymm medido> [...]
"""
import sys

import duckdb
import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline.decision import CARPETA_DECISIONES
from pipeline.entrenamiento import mes_de_periodo
from pipeline.features import periodo
from pipeline.ganancia import COSTO_ESTIMULO, GANANCIA_ACIERTO, ganancia_acumulada, ganancia_suavizada
from pipeline.ingesta import mes_anterior
from pipeline.reporte import agregar_metricas, guardar_curva
from pipeline.scoring import CARPETA_PREDICCIONES, MESES_HASTA_CONOCIDO, leer_clase
from pipeline.validacion_datos import calcular_psi

# La curva de ganancia se guarda cada PASO_CURVA envíos, hasta HASTA_CURVA
PASO_CURVA, HASTA_CURVA = 100, 15_000


def leer(ruta):
    with duckdb.connect() as con:
        return con.execute(f"SELECT * FROM read_parquet('{ruta.as_posix()}')").df()


def corrida_que_lo_mide(mes):
    """El mes cuya corrida mide a `mes`: dos meses después."""
    return mes_de_periodo(periodo(mes) + MESES_HASTA_CONOCIDO)


def medir(mes):
    """Filas (mes, modelo o estrategia, métrica, valor) del mes medido. Lista vacía si el mes no se procesó."""
    ruta_decisiones = CARPETA_DECISIONES / f"{mes}.parquet"
    if not ruta_decisiones.exists():
        return []
    clase = leer_clase(mes)
    real = clase.assign(baja2=clase["clase_ternaria"] == "BAJA+2")[["numero_de_cliente", "baja2"]]
    bajas = int(real["baja2"].sum())
    filas = [(mes, None, "bajas2", bajas), (mes, None, "ganancia_maxima_posible", bajas * GANANCIA_ACIERTO)]

    decisiones = leer(ruta_decisiones).merge(real, on="numero_de_cliente", how="left")
    for estrategia, grupo in decisiones.groupby("estrategia"):
        enviados = grupo[grupo["enviar"] == 1]
        aciertos = int(enviados["baja2"].sum())
        ganancia = aciertos * GANANCIA_ACIERTO - (len(enviados) - aciertos) * COSTO_ESTIMULO
        filas += [(mes, estrategia, "envios", len(enviados)), (mes, estrategia, "aciertos", aciertos),
                  (mes, estrategia, "ganancia", ganancia)]

    for ruta in sorted(CARPETA_PREDICCIONES.glob(f"*/{mes}.parquet")):
        modelo = ruta.parent.name
        tabla = leer(ruta).merge(real, on="numero_de_cliente", how="left")
        score, es_baja2 = tabla["score"].to_numpy(), tabla["baja2"].to_numpy()
        maximo, envios = ganancia_suavizada(score, es_baja2)
        curva = ganancia_acumulada(score, es_baja2)
        filas += [(mes, modelo, "auc", roc_auc_score(es_baja2, score)),
                  (mes, modelo, "ganancia_maxima_suavizada", maximo),
                  (mes, modelo, "envios_del_maximo", envios),
                  # El máximo sin suavizar es el mejor corte que hubo de verdad: la ganancia real nunca lo supera
                  (mes, modelo, "ganancia_maxima_curva", float(curva.max())),
                  (mes, modelo, "envios_del_maximo_curva", int(curva.argmax()) + 1)]
        filas.append((mes, modelo, "bajas2_esperadas", float(tabla["probabilidad"].sum())))
        puntos = np.arange(PASO_CURVA, min(HASTA_CURVA, len(curva)) + 1, PASO_CURVA)
        guardar_curva(mes, modelo, puntos, curva[puntos - 1])
    return filas


def estabilidad_del_score(mes):
    """Filas (mes, modelo, "psi_score", valor): PSI del score del mes contra el del mes anterior, por modelo.
    Sin fila si el modelo no tiene predicciones del mes anterior."""
    filas = []
    for ruta in sorted(CARPETA_PREDICCIONES.glob(f"*/{mes}.parquet")):
        anterior = ruta.parent / f"{mes_anterior(mes)}.parquet"
        if anterior.exists():
            psi = calcular_psi(leer(anterior)["score"].to_numpy(), leer(ruta)["score"].to_numpy())
            filas.append((mes, ruta.parent.name, "psi_score", psi))
    return filas


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Uso: python -m pipeline.desempeno <yyyymm medido> [...]")
    for mes in (int(m) for m in sys.argv[1:]):
        filas = medir(mes)
        if not filas:
            print(f"{mes}: no se procesó")
            continue
        agregar_metricas(corrida_que_lo_mide(mes), filas)
        print(f"\n{mes}: {filas[0][3]} BAJA+2")
        for _, nombre, metrica, valor in filas[2:]:
            if metrica in ("ganancia", "envios", "auc", "ganancia_maxima_suavizada"):
                print(f"  {nombre:32} {metrica:26} {valor:,.3f}" if metrica == "auc"
                      else f"  {nombre:32} {metrica:26} {valor:,.0f}")
