"""Dashboard de seguimiento: reportes/dashboard.html.

Se arma de cero en cada corrida con todo lo que se guardó de los meses procesados:
- reportes/metricas.csv: envíos, ganancia, AUC, calibración, tiempos, PSI del score, permanencia;
- reportes/curvas_ganancia.csv: la curva de ganancia de cada modelo en cada mes medido;
- datos/calidad/<mes>.csv: qué variables se anularon y cuánto cambió cada una (PSI);
- modelos/<modelo>/<mes>/: la importancia de variables del modelo de la campeona.
Este módulo junta esos datos en un único bloque, calcula el diagnóstico de cada mes y los inserta en la
plantilla pipeline/plantilla_dashboard.html, junto con plotly.js y las fuentes de pipeline/fuentes/, para que el
archivo abra sin conexión. Los gráficos y los textos de cada vista los arma la plantilla.
Uso suelto: python -m pipeline.dashboard
"""
import base64
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from pipeline.desempeno import corrida_que_lo_mide
from pipeline.entrenamiento import CARPETA_MODELOS, leer_config
from pipeline.ganancia import COSTO_ESTIMULO
from pipeline.reporte import CURVAS, METRICAS
from pipeline.validacion_datos import CARPETA_CALIDAD, guardar

DASHBOARD = Path("reportes/dashboard.html")
PLANTILLA = Path("pipeline/plantilla_dashboard.html")
FUENTES = Path("pipeline/fuentes")
# (familia, archivo, pesos) de cada fuente; las variables cubren un rango de pesos con un solo archivo
ARCHIVOS_DE_FUENTES = [("DM Sans", "DMSans.woff2", "400 700"), ("DM Mono", "DMMono-400.woff2", "400"),
                       ("DM Mono", "DMMono-500.woff2", "500"), ("Newsreader", "Newsreader.woff2", "400 500")]
LIMITE_SEGUNDOS = 15 * 60
# Diferencia mensual de ganancia entre dos modelos equivalentes, medida en 2019 (backtest del 3-dic)
RUIDO_MENSUAL = 6_000_000
# Por debajo de esta proporción de clientes que siguen, el mes se revisa (umbral de aviso de la validación)
PERMANENCIA_QUE_AVISA = 0.99
PSI_SCORE_QUE_AVISA = 0.25
# Cuántas variables muestran el mapa de drift (además de las críticas) y el ranking de importancia
VARIABLES_DE_DRIFT, VARIABLES_IMPORTANTES = 8, 10
SUFIJOS = re.compile(r"_(lag1|lag2|delta1|delta2|relativo1|relativo2|tendencia4)$")


# ---------- Lectura ----------

def leer_metricas():
    """Última medición de cada mes, modelo o estrategia y métrica."""
    tabla = pd.read_csv(METRICAS)
    tabla["modelo"] = tabla["modelo"].fillna("")
    return tabla.sort_values("mes_corrida").drop_duplicates(["mes", "modelo", "metrica"], keep="last")


def valor(tabla, mes, metrica, modelo=""):
    """Valor de una métrica, o None si no está."""
    fila = tabla[(tabla["mes"] == mes) & (tabla["metrica"] == metrica) & (tabla["modelo"] == modelo)]
    return None if fila.empty or pd.isna(fila["valor"].iloc[0]) else float(fila["valor"].iloc[0])


def leer_calidad(mes):
    ruta = CARPETA_CALIDAD / f"{mes}.csv"
    return pd.read_csv(ruta) if ruta.exists() else None


def leer_curvas():
    return pd.read_csv(CURVAS) if CURVAS.exists() else pd.DataFrame(columns=["mes", "modelo", "envios", "ganancia"])


# ---------- Cálculos por mes ----------

def anuladas_del_mes(calidad, criticas):
    """[variable, PSI, es crítica] de las variables anuladas (en cero o faltantes), las críticas primero."""
    if calidad is None:
        return []
    anuladas = calidad[calidad["accion"] == "anular"]
    filas = [[v, None if pd.isna(p) else round(float(p), 2), v in criticas]
             for v, p in zip(anuladas["variable"], anuladas["psi"])]
    return sorted(filas, key=lambda f: (not f[2], -(f[1] or -1)))


def diagnostico(segundos, criticas_anuladas, permanencia, psi_score):
    """Clase y texto del diagnóstico del mes."""
    if segundos is not None and segundos > LIMITE_SEGUNDOS:
        return "intervenir", f"El mes tardó {int(segundos // 60)} minutos, más que el límite de 15."
    motivos = []
    if criticas_anuladas:
        motivos.append(f"{len(criticas_anuladas)} variables críticas llegaron en cero o faltaron")
    if permanencia is not None and permanencia < PERMANENCIA_QUE_AVISA:
        motivos.append(f"siguen solo el {100 * permanencia:.1f}% de los clientes".replace(".", ","))
    if psi_score is not None and psi_score > PSI_SCORE_QUE_AVISA:
        motivos.append("la distribución del score cambió más de lo habitual")
    if motivos:
        return "revisar", (" y ".join(motivos) + ". Controlar la ganancia del mes cuando se mida.").capitalize()
    return "normal", "Los datos llegaron completos y el score se mantuvo estable."


def importancia(modelo, mes):
    """Variables más importantes del modelo de `mes` (ganancia en los cortes, en % del total, sumando cada
    variable con sus lags, deltas, relativos y tendencia). Lista vacía si el modelo no tiene archivos guardados."""
    archivos = sorted((CARPETA_MODELOS / modelo / str(mes)).glob("semilla_*.txt"))
    if not archivos:
        return []
    totales = None
    for archivo in archivos:
        booster = lgb.Booster(model_file=str(archivo))
        serie = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
        totales = serie if totales is None else totales.add(serie, fill_value=0)
    por_variable = totales.groupby(totales.index.str.replace(SUFIJOS, "", regex=True)).sum()
    por_variable = 100 * por_variable / por_variable.sum()
    return [[v, round(float(p), 1)] for v, p in por_variable.sort_values(ascending=False).head(VARIABLES_IMPORTANTES).items()]


def matriz_de_drift(procesados, criticas):
    """PSI contra el mes anterior de las variables críticas y de las que más cambiaron, en los meses procesados."""
    columnas = {}
    for mes in procesados:
        calidad = leer_calidad(mes)
        if calidad is not None:
            columnas[mes] = calidad.set_index("variable")["psi"].where(calidad.set_index("variable")["accion"] != "anular", -1)
    if not columnas:
        return {"variables": [], "valores": []}
    tabla = pd.DataFrame(columnas)
    otras = tabla.drop(index=[v for v in criticas if v in tabla.index]).max(axis=1).sort_values(ascending=False)
    variables = [v for v in criticas if v in tabla.index] + list(otras.head(VARIABLES_DE_DRIFT).index)
    valores = tabla.reindex(variables).reindex(columns=procesados)
    # -1 marca una variable anulada ese mes; NaN, un mes sin dato
    return {"variables": variables,
            "valores": [[None if pd.isna(x) else round(float(x), 2) for x in fila] for fila in valores.to_numpy()]}


# ---------- Armado ----------

def lift(aciertos, envios, bajas, clientes):
    """Precisión de los envíos sobre la tasa de bajas del mes: cuántas veces más BAJA+2 hay entre los contactados
    que en toda la cartera. 1 es contactar al azar. None si falta algún dato."""
    if not envios or aciertos is None or not bajas or not clientes:
        return None
    return (aciertos / envios) / (bajas / clientes)


def describir_estrategias(config):
    """Clave, nombre del modelo, modelo y rol de cada estrategia; la campeona primero."""
    campeona = config["campeona"]
    orden = [campeona] + [e for e in config["estrategias"] if e != campeona]
    return [{"clave": e, "modelo": config["estrategias"][e]["modelo"],
             "nombre": config["modelos"][config["estrategias"][e]["modelo"]].get("nombre", config["estrategias"][e]["modelo"]),
             "rol": "actual" if e == campeona else "alternativo"} for e in orden]


def datos_del_mes(tabla, mes, estrategias, criticas, curvas):
    campeona = estrategias[0]
    segundos = valor(tabla, mes, "segundos_total")
    anuladas = anuladas_del_mes(leer_calidad(mes), criticas)
    permanencia = valor(tabla, mes, "permanencia")
    psi = {e["modelo"]: valor(tabla, mes, "psi_score", e["modelo"]) for e in estrategias}
    clase, texto = diagnostico(segundos, [a for a in anuladas if a[2]], permanencia, psi[campeona["modelo"]])
    envios = valor(tabla, mes, "envios", campeona["clave"])
    datos = {
        "mes": mes, "clientes": valor(tabla, mes, "clientes"), "envios": envios,
        "costo": None if envios is None else envios * COSTO_ESTIMULO, "segundos": segundos, "permanencia": permanencia,
        "psi_score": psi, "anuladas": anuladas, "diagnostico": {"clase": clase, "texto": texto},
        "importancia": importancia(campeona["modelo"], mes),
    }
    bajas = valor(tabla, mes, "bajas2")
    if bajas is not None and valor(tabla, mes, "ganancia", campeona["clave"]) is not None:
        maximo = valor(tabla, mes, "ganancia_maxima_curva", campeona["modelo"])
        envios_por = {e["clave"]: valor(tabla, mes, "envios", e["clave"]) for e in estrategias}
        aciertos_por = {e["clave"]: valor(tabla, mes, "aciertos", e["clave"]) for e in estrategias}
        datos["medido"] = {
            "bajas": bajas, "medido_en": corrida_que_lo_mide(mes),
            "ganancia": {e["clave"]: valor(tabla, mes, "ganancia", e["clave"]) for e in estrategias},
            "aciertos": aciertos_por[campeona["clave"]],
            "envios": envios_por,
            # Lift en el corte de la estrategia de cada modelo
            "lift": {e["modelo"]: lift(aciertos_por[e["clave"]], envios_por[e["clave"]], bajas, datos["clientes"])
                     for e in estrategias},
            # Mejor corte real; si el mes se midió antes de existir esa métrica, el suavizado
            "alcanzable": maximo if maximo is not None else valor(tabla, mes, "ganancia_maxima_suavizada", campeona["modelo"]),
            "auc": {e["modelo"]: valor(tabla, mes, "auc", e["modelo"]) for e in estrategias},
            "calibracion": {e["modelo"]: (lambda esperadas: None if esperadas is None else esperadas / bajas)(
                valor(tabla, mes, "bajas2_esperadas", e["modelo"])) for e in estrategias},
            "curvas": {modelo: grupo.sort_values("envios")[["envios", "ganancia"]].to_numpy().tolist()
                       for modelo, grupo in curvas[curvas["mes"] == mes].groupby("modelo")},
        }
    return datos


def armar_datos():
    config = leer_config()
    tabla = leer_metricas()
    estrategias = describir_estrategias(config)
    criticas = config.get("variables_criticas", [])
    procesados = sorted(int(m) for m in tabla.loc[tabla["metrica"] == "segundos_total", "mes"].unique())
    curvas = leer_curvas()
    return {
        "estrategias": estrategias, "criticas": criticas, "ruido": RUIDO_MENSUAL, "limite_segundos": LIMITE_SEGUNDOS,
        "regla": config["cambio_de_campeona"], "meses": [datos_del_mes(tabla, m, estrategias, set(criticas), curvas) for m in procesados],
        "drift": {"meses": procesados, **matriz_de_drift(procesados, criticas)},
    }


def fuentes_embebidas():
    reglas = []
    for familia, archivo, pesos in ARCHIVOS_DE_FUENTES:
        contenido = base64.b64encode((FUENTES / archivo).read_bytes()).decode("ascii")
        reglas.append(f"@font-face {{ font-family: '{familia}'; font-weight: {pesos}; font-display: swap; "
                      f"src: url(data:font/woff2;base64,{contenido}) format('woff2'); }}")
    return "\n".join(reglas)


class SinNumpy(json.JSONEncoder):
    def default(self, objeto):
        if isinstance(objeto, np.generic):
            return objeto.item()
        return super().default(objeto)


def armar_dashboard():
    """Escribe reportes/dashboard.html con toda la historia de los meses procesados."""
    datos = json.dumps(armar_datos(), cls=SinNumpy, ensure_ascii=False).replace("</", "<\\/")
    pagina = (PLANTILLA.read_text(encoding="utf-8")
              .replace("/*FUENTES*/", fuentes_embebidas())
              .replace("<!--PLOTLY-->", f"<script>{get_plotlyjs()}</script>")
              .replace("/*DATOS*/null", datos))
    guardar(lambda ruta: ruta.write_text(pagina, encoding="utf-8"), DASHBOARD)
    return DASHBOARD


if __name__ == "__main__":
    print(f"Dashboard en {armar_dashboard()}")
