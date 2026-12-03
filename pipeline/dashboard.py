"""Dashboard de seguimiento del pipeline: reportes/dashboard.html.

Se arma de cero en cada corrida con toda la tabla de métricas (reportes/metricas.csv), así que siempre muestra
la historia completa. El archivo incluye plotly.js para que se pueda abrir sin conexión a internet.
Uso suelto: python -m pipeline.dashboard
"""
import html
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from pipeline.desempeno import corrida_que_lo_mide
from pipeline.entrenamiento import leer_config
from pipeline.reporte import METRICAS
from pipeline.validacion_datos import guardar

DASHBOARD = Path("reportes/dashboard.html")
LIMITE_MINUTOS = 15
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]

# Paleta categórica en orden fijo: cada estrategia conserva su color en todos los gráficos, y su modelo, el mismo
COLORES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Las etapas siguen el orden del pipeline, por eso van en una escala de un solo tono, de clara a oscura
COLORES_ETAPAS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
COLOR_REAL = "#8a8984"
TINTA, TINTA_SECUNDARIA, GRILLA, FONDO = "#1b1b1a", "#52514e", "#e4e3df", "#ffffff"
FUENTE = "'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

GRUPOS_DE_ETAPAS = {
    "Ingesta y validación": ("ingesta", "validacion", "clases"),
    "Features": ("features",),
    "Entrenamiento": ("entrenamiento_",),
    "Scoring": ("scoring_",),
    "Decisión y medición": ("decision", "desempeno"),
}


# ---------- Formatos ----------

def numero(valor, decimales=0):
    """Separador de miles con punto y decimales con coma: 152712 -> 152.712."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "§").replace(".", ",").replace("§", ".")


def millones(valor, con_signo=False):
    signo = "+" if con_signo and valor > 0 else ""
    return f"{'-' if valor < 0 else signo}$ {numero(abs(valor) / 1e6, 1)} M"


def duracion(segundos):
    minutos, resto = divmod(int(round(segundos)), 60)
    return f"{minutos} min {resto:02d} s" if minutos else f"{resto} s"


def etiqueta_mes(mes):
    anio, numero_mes = divmod(int(mes), 100)
    return f"{MESES[numero_mes - 1]} {anio}"


def enumerar(partes):
    return partes[0] if len(partes) == 1 else ", ".join(partes[:-1]) + " y " + partes[-1]


# ---------- Datos ----------

def leer_metricas():
    """Última medición de cada mes, modelo o estrategia y métrica."""
    tabla = pd.read_csv(METRICAS)
    tabla["modelo"] = tabla["modelo"].fillna("")
    return tabla.sort_values("mes_corrida").drop_duplicates(["mes", "modelo", "metrica"], keep="last")


def serie(tabla, metrica, modelo=""):
    filas = tabla[(tabla["metrica"] == metrica) & (tabla["modelo"] == modelo)]
    return filas.set_index("mes")["valor"].sort_index()


def describir_estrategias(config):
    """Nombre, corte, modelo y color de cada estrategia, con la campeona primero."""
    campeona = config["campeona"]
    orden = [campeona] + sorted(e for e in config["estrategias"] if e != campeona)
    estrategias = {}
    for posicion, clave in enumerate(orden):
        estrategia = config["estrategias"][clave]
        modelo = estrategia["modelo"]
        if estrategia["regla"] == "proporcion":
            corte = f"{numero(estrategia['valor'] * 100, 1)}% de los clientes"
        else:
            corte = f"{numero(estrategia['valor'])} clientes"
        estrategias[clave] = {"nombre": config["modelos"][modelo].get("nombre", modelo), "corte": corte,
                              "modelo": modelo, "color": COLORES[posicion % len(COLORES)],
                              "rol": "Campeona" if clave == campeona else "Retadora"}
    return estrategias


def modelos_con_color(estrategias):
    """Cada modelo toma el nombre y el color de la primera estrategia que lo usa."""
    modelos = {}
    for estrategia in estrategias.values():
        modelos.setdefault(estrategia["modelo"], {"nombre": estrategia["nombre"], "color": estrategia["color"]})
    return modelos


def evaluar_regla(tabla, config):
    """Para cada retadora: meses mirados, meses ganados, diferencia acumulada contra la campeona y si cumple."""
    regla, campeona = config["cambio_de_campeona"], config["campeona"]
    ganancia_campeona = serie(tabla, "ganancia", campeona)
    evaluacion = {}
    for clave in config["estrategias"]:
        if clave == campeona:
            continue
        diferencia = (serie(tabla, "ganancia", clave) - ganancia_campeona).dropna().tail(regla["meses_mirados"])
        ganados = int((diferencia > 0).sum())
        cumple = (len(diferencia) == regla["meses_mirados"] and ganados >= regla["meses_ganados"]
                  and diferencia.sum() > 0)
        evaluacion[clave] = {"meses": len(diferencia), "ganados": ganados, "acumulado": diferencia.sum(),
                             "cumple": cumple}
    return evaluacion


def tiempos_por_grupo(tabla):
    """Minutos de cada grupo de etapas, por mes procesado."""
    etapas = tabla[tabla["metrica"].str.startswith("segundos_") & (tabla["metrica"] != "segundos_total")]
    grupos = etapas["metrica"].str.removeprefix("segundos_").map(
        lambda etapa: next((g for g, prefijos in GRUPOS_DE_ETAPAS.items() if etapa.startswith(prefijos)), "Otras"))
    tiempos = etapas.assign(grupo=grupos).pivot_table(index="mes", columns="grupo", values="valor", aggfunc="sum")
    orden = [g for g in [*GRUPOS_DE_ETAPAS, "Otras"] if g in tiempos.columns]
    # Una etapa que no corrió ese mes no sumó tiempo
    return tiempos[orden].fillna(0) / 60


# ---------- Gráficos ----------

def estilo(figura, titulo_eje, alto=320):
    figura.update_layout(
        height=alto, margin=dict(l=60, r=16, t=36, b=36), paper_bgcolor=FONDO, plot_bgcolor=FONDO,
        font=dict(family=FUENTE, size=13, color=TINTA_SECUNDARIA), separators=",.", hovermode="x unified",
        hoverlabel=dict(bgcolor=FONDO, bordercolor=GRILLA, font=dict(color=TINTA)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        bargap=0.35, bargroupgap=0.08)
    figura.update_xaxes(type="category", showgrid=False, linecolor=GRILLA, ticks="")
    figura.update_yaxes(title=dict(text=titulo_eje, font=dict(size=12)), gridcolor=GRILLA, zeroline=False)
    return figura


def barra(nombre, x, y, color, formato):
    return go.Bar(name=nombre, x=x, y=y, marker=dict(color=color, line=dict(color=FONDO, width=2)),
                  hovertemplate=f"{formato}<extra>{html.escape(nombre)}</extra>")


def grafico_ganancia(tabla, estrategias, medidos):
    figura = go.Figure()
    x = [etiqueta_mes(m) for m in medidos]
    for clave, estrategia in estrategias.items():
        ganancia = serie(tabla, "ganancia", clave).reindex(medidos) / 1e6
        figura.add_trace(barra(estrategia["nombre"], x, ganancia, estrategia["color"], "$ %{y:,.1f} M"))
    figura.update_layout(barcornerradius=4)
    return estilo(figura, "Millones de $")


def grafico_auc(tabla, modelos, medidos):
    figura = go.Figure()
    x = [etiqueta_mes(m) for m in medidos]
    for clave, modelo in modelos.items():
        figura.add_trace(go.Scatter(name=modelo["nombre"], x=x, y=serie(tabla, "auc", clave).reindex(medidos),
                                    mode="lines+markers", line=dict(color=modelo["color"], width=2),
                                    marker=dict(size=8, line=dict(color=FONDO, width=2)),
                                    hovertemplate=f"%{{y:.3f}}<extra>{html.escape(modelo['nombre'])}</extra>"))
    figura.update_yaxes(tickformat=".3f")
    return estilo(figura, "AUC")


def grafico_calibracion(tabla, modelos, medidos):
    figura = go.Figure()
    x = [etiqueta_mes(m) for m in medidos]
    figura.add_trace(barra("Bajas reales", x, serie(tabla, "bajas2").reindex(medidos), COLOR_REAL, "%{y:,.0f}"))
    for clave, modelo in modelos.items():
        esperadas = serie(tabla, "bajas2_esperadas", clave).reindex(medidos)
        figura.add_trace(barra(f"Esperadas por {modelo['nombre']}", x, esperadas, modelo["color"], "%{y:,.0f}"))
    figura.update_layout(barcornerradius=4)
    return estilo(figura, "Clientes")


def grafico_tiempos(tabla):
    tiempos = tiempos_por_grupo(tabla)
    figura = go.Figure()
    x = [etiqueta_mes(m) for m in tiempos.index]
    for grupo, color in zip(tiempos.columns, COLORES_ETAPAS):
        figura.add_trace(barra(grupo, x, tiempos[grupo], color, "%{y:,.1f} min"))
    figura.update_layout(barmode="stack")
    figura.add_hline(y=LIMITE_MINUTOS, line=dict(color=TINTA_SECUNDARIA, width=1, dash="dash"),
                     annotation_text=f"Límite: {LIMITE_MINUTOS} min", annotation_position="top left",
                     annotation_font=dict(size=12, color=TINTA_SECUNDARIA))
    figura.update_yaxes(range=[0, LIMITE_MINUTOS * 1.1])
    return estilo(figura, "Minutos", alto=300)


class Graficos:
    """Pasa cada gráfico a HTML. El primero lleva plotly.js adentro y los demás lo reutilizan."""

    def __init__(self):
        self.hay_plotly_js = False

    def html(self, figura):
        texto = figura.to_html(full_html=False, include_plotlyjs=not self.hay_plotly_js,
                               config={"displaylogo": False, "responsive": True,
                                       "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]})
        self.hay_plotly_js = True
        return texto


# ---------- Bloques de HTML ----------

def tabla_html(encabezados, filas, total=None):
    cabecera = "".join(f"<th>{html.escape(e)}</th>" for e in encabezados)
    cuerpo = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in fila) + "</tr>" for fila in filas)
    pie = "<tr class='total'>" + "".join(f"<td>{c}</td>" for c in total) + "</tr>" if total else ""
    return f"<div class='tabla'><table><thead><tr>{cabecera}</tr></thead><tbody>{cuerpo}{pie}</tbody></table></div>"


def indicador(titulo, valor, detalle, aviso=None):
    marca = f"<span class='marca {aviso[0]}'>{html.escape(aviso[1])}</span>" if aviso else ""
    return (f"<div class='indicador'><div class='titulo'>{html.escape(titulo)}{marca}</div>"
            f"<div class='valor'>{valor}</div><div class='detalle'>{detalle}</div></div>")


def indicadores(tabla, config, estrategias, medidos):
    campeona = config["campeona"]
    ultimo = int(serie(tabla, "segundos_total").index.max())
    segundos = serie(tabla, "segundos_total")[ultimo]
    envios = serie(tabla, "envios", campeona).get(ultimo)
    clientes = serie(tabla, "clientes").get(ultimo)
    anuladas = int(serie(tabla, "variables_anuladas").get(ultimo, 0))
    avisos = int(serie(tabla, "variables_con_aviso").get(ultimo, 0))

    bloques = [
        indicador("Último mes procesado", etiqueta_mes(ultimo),
                  f"Procesado en {duracion(segundos)}, con un límite de {LIMITE_MINUTOS} min",
                  ("alerta", "Excede el límite") if segundos > LIMITE_MINUTOS * 60 else None),
        indicador("Clientes a estimular", numero(envios) if envios is not None else "Sin dato",
                  f"{estrategias[campeona]['corte']}, sobre {numero(clientes)} clientes"
                  if clientes is not None else ""),
        indicador("Validación de datos", f"{anuladas} {'variable anulada' if anuladas == 1 else 'variables anuladas'}",
                  f"{avisos} {'variable' if avisos == 1 else 'variables'} con cambios fuera de lo habitual",
                  ("revisar", "Revisar") if anuladas else None),
    ]
    if medidos:
        bloques += indicadores_de_ganancia(tabla, campeona, estrategias, medidos)
    return "<div class='indicadores'>" + "".join(bloques) + "</div>"


def indicadores_de_ganancia(tabla, campeona, estrategias, medidos):
    mes = medidos[-1]
    ganancia = serie(tabla, "ganancia", campeona)
    maximo = serie(tabla, "ganancia_maxima_suavizada", estrategias[campeona]["modelo"]).get(mes)
    captura = f", {numero(100 * ganancia[mes] / maximo)}% de lo alcanzable con el mejor corte" if maximo else ""
    bajas = serie(tabla, "bajas2").get(mes)
    acumulada = ganancia.reindex(medidos).sum()
    return [
        indicador(f"Ganancia de {etiqueta_mes(mes)}", millones(ganancia[mes]),
                  f"Último mes medido{captura}" + (f". Hubo {numero(bajas)} bajas" if bajas is not None else "")),
        indicador("Ganancia acumulada", millones(acumulada),
                  f"Campeona, en {len(medidos)} {'mes medido' if len(medidos) == 1 else 'meses medidos'}"),
    ]


def aviso_de_cambio(tabla, config, estrategias):
    regla = config["cambio_de_campeona"]
    texto_regla = (f"ganar al menos {regla['meses_ganados']} de los últimos {regla['meses_mirados']} "
                   "meses medidos y también en el acumulado de esos meses")
    filas = []
    for clave, resultado in evaluar_regla(tabla, config).items():
        nombre = html.escape(estrategias[clave]["nombre"])
        if resultado["meses"] < regla["meses_mirados"]:
            marca = ("neutro", "En observación")
            meses = f"{resultado['meses']} {'mes medido' if resultado['meses'] == 1 else 'meses medidos'}"
            texto = (f"<b>{nombre}</b> lleva {meses} y la regla de cambio necesita "
                     f"{regla['meses_mirados']}.")
        else:
            marca = ("revisar", "Revisar") if resultado["cumple"] else ("ok", "Sin cambios")
            conclusion = ("cumple la regla de cambio, por lo que corresponde evaluar si pasa a ser la campeona"
                          if resultado["cumple"] else "no cumple la regla de cambio")
            texto = (f"<b>{nombre}</b> ganó {resultado['ganados']} de los últimos {resultado['meses']} meses "
                     f"medidos, con una diferencia acumulada de {millones(resultado['acumulado'], con_signo=True)} "
                     f"frente a la campeona, y por eso {conclusion}.")
        filas.append(f"<div class='regla'><span class='marca {marca[0]}'>{marca[1]}</span><p>{texto}</p></div>")
    if not filas:
        return ""
    return (f"<section class='aviso'><h2>Campeona y retadora</h2>{''.join(filas)}"
            f"<p class='nota'>Regla de cambio: {texto_regla}. El cambio de campeona se define fuera del pipeline, "
            "con este reporte como base.</p></section>")


def pendientes_de_medir(procesados, medidos):
    pendientes = [m for m in procesados if m not in medidos]
    if not pendientes:
        return ""
    meses = enumerar([etiqueta_mes(m) for m in pendientes])
    corridas = enumerar([etiqueta_mes(corrida_que_lo_mide(m)) for m in pendientes])
    verbo = "se mide" if len(pendientes) == 1 else "se miden"
    return f" {meses} {verbo} al procesar {corridas}."


def seccion_ganancia(tabla, config, estrategias, procesados, medidos, graficos):
    descripcion = ("Ganancia de cada estrategia según las bajas que efectivamente ocurrieron. Un mes se puede medir "
                   "dos meses después de procesado, cuando ya se sabe qué clientes se dieron de baja."
                   + pendientes_de_medir(procesados, medidos))
    if not medidos:
        return (f"<section><h2>Ganancia realizada</h2><p class='descripcion'>{descripcion}</p>"
                "<p class='vacio'>Todavía no hay meses medidos.</p></section>")

    campeona = config["campeona"]
    retadoras = [c for c in estrategias if c != campeona]
    ganancias = {c: serie(tabla, "ganancia", c) for c in estrategias}
    maximo = serie(tabla, "ganancia_maxima_suavizada", estrategias[campeona]["modelo"])
    encabezados = (["Mes", "Bajas reales", "Clientes estimulados"]
                   + [f"Ganancia {estrategias[c]['nombre']}" for c in estrategias]
                   + [f"Diferencia {estrategias[c]['nombre']}" for c in retadoras]
                   + ["Captura de la campeona", "Ganancia máxima posible"])
    filas = []
    for mes in medidos:
        filas.append([etiqueta_mes(mes), numero(serie(tabla, "bajas2")[mes]),
                      numero(serie(tabla, "envios", campeona)[mes])]
                     + [millones(ganancias[c][mes]) for c in estrategias]
                     + [millones(ganancias[c][mes] - ganancias[campeona][mes], con_signo=True) for c in retadoras]
                     + [f"{numero(100 * ganancias[campeona][mes] / maximo[mes])}%" if mes in maximo else "",
                        millones(serie(tabla, "ganancia_maxima_posible")[mes])])
    total = (["Total", numero(serie(tabla, "bajas2").reindex(medidos).sum()),
              numero(serie(tabla, "envios", campeona).reindex(medidos).sum())]
             + [millones(ganancias[c].reindex(medidos).sum()) for c in estrategias]
             + [millones((ganancias[c] - ganancias[campeona]).reindex(medidos).sum(), con_signo=True)
                for c in retadoras]
             + ["", millones(serie(tabla, "ganancia_maxima_posible").reindex(medidos).sum())])
    nota = ("Captura: ganancia de la campeona sobre la que habría obtenido su modelo con el mejor corte de ese mes, "
            "que solo se conoce después. Ganancia máxima posible: estimular únicamente a los clientes que se dieron "
            "de baja.")
    return (f"<section><h2>Ganancia realizada</h2><p class='descripcion'>{descripcion}</p>"
            f"<div class='grafico'>{graficos.html(grafico_ganancia(tabla, estrategias, medidos))}</div>"
            f"{tabla_html(encabezados, filas, total)}<p class='nota'>{nota}</p></section>")


def seccion_modelos(tabla, estrategias, medidos, graficos):
    if not medidos:
        return ""
    modelos = modelos_con_color(estrategias)
    descripcion = ("El AUC mide qué tan bien ordena cada modelo a los clientes según su riesgo de baja: 1 es un "
                   "orden perfecto y 0,5 equivale al azar. Las bajas esperadas son la suma de las probabilidades "
                   "informadas, y cuanto más se acercan a las bajas reales, más confiable es la probabilidad del "
                   "archivo de salida.")
    return (f"<section><h2>Calidad de los modelos</h2><p class='descripcion'>{descripcion}</p>"
            "<div class='par'>"
            f"<div class='grafico'><h3>AUC por mes</h3>{graficos.html(grafico_auc(tabla, modelos, medidos))}</div>"
            f"<div class='grafico'><h3>Bajas esperadas y reales</h3>"
            f"{graficos.html(grafico_calibracion(tabla, modelos, medidos))}</div>"
            "</div></section>")


def seccion_operacion(tabla, procesados, graficos):
    descripcion = ("Tiempo de procesamiento de cada mes por etapa, frente al límite de 15 minutos, y resultado de "
                   "la validación de los datos de entrada. Una variable anulada vino entera en cero cuando "
                   "normalmente no lo está, y el pipeline la trata como dato faltante.")
    filas = [[etiqueta_mes(m), numero(serie(tabla, "clientes").get(m, 0)),
              duracion(serie(tabla, "segundos_total")[m]),
              numero(serie(tabla, "variables_anuladas").get(m, 0)),
              numero(serie(tabla, "variables_con_aviso").get(m, 0))] for m in procesados]
    encabezados = ["Mes", "Clientes", "Tiempo total", "Variables anuladas", "Variables con aviso"]
    return (f"<section><h2>Operación</h2><p class='descripcion'>{descripcion}</p>"
            f"<div class='grafico'>{graficos.html(grafico_tiempos(tabla))}</div>"
            f"{tabla_html(encabezados, filas)}</section>")


def armar_dashboard():
    """Escribe reportes/dashboard.html con toda la historia de la tabla de métricas."""
    config = leer_config()
    tabla = leer_metricas()
    estrategias = describir_estrategias(config)
    procesados = [int(m) for m in serie(tabla, "segundos_total").index]
    medidos = [int(m) for m in serie(tabla, "ganancia", config["campeona"]).index]

    graficos = Graficos()
    ganancia = seccion_ganancia(tabla, config, estrategias, procesados, medidos, graficos)
    modelos = seccion_modelos(tabla, estrategias, medidos, graficos)
    operacion = seccion_operacion(tabla, procesados, graficos)
    campeona = estrategias[config["campeona"]]
    retadoras = [e for c, e in estrategias.items() if c != config["campeona"]]
    subtitulo = (f"Campeona: {html.escape(campeona['nombre'])}, {campeona['corte']}"
                 + "".join(f" · Retadora: {html.escape(r['nombre'])}, {r['corte']}" for r in retadoras))
    generado = datetime.now().strftime("%d/%m/%Y %H:%M")

    pagina = (f"<!doctype html><html lang='es-AR'><head><meta charset='utf-8'>"
              f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
              f"<title>Seguimiento de bajas</title><style>{ESTILOS}</style></head><body><main>"
              f"<header><h1>Seguimiento mensual del modelo de bajas</h1><p class='subtitulo'>{subtitulo}</p></header>"
              f"{indicadores(tabla, config, estrategias, medidos)}{aviso_de_cambio(tabla, config, estrategias)}"
              f"{ganancia}{modelos}{operacion}"
              f"<footer>Generado el {generado} a partir de {METRICAS.as_posix()}.</footer></main></body></html>")
    guardar(lambda ruta: ruta.write_text(pagina, encoding="utf-8"), DASHBOARD)
    return DASHBOARD


ESTILOS = """
:root { color-scheme: light; --tinta: #1b1b1a; --tinta-2: #52514e; --tinta-3: #6f6e69; --linea: #e4e3df;
  --fondo: #f5f5f3; --superficie: #ffffff; --ok: #0a7d0a; --revisar: #a86a00; --alerta: #c0322f; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--fondo); color: var(--tinta);
  font: 14px/1.5 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; }
main { max-width: 1200px; margin: 0 auto; padding: 24px 16px 40px; }
header { margin-bottom: 20px; }
h1 { font-size: 22px; font-weight: 600; margin: 0 0 4px; }
h2 { font-size: 17px; font-weight: 600; margin: 0 0 6px; }
h3 { font-size: 14px; font-weight: 600; margin: 0 0 4px; color: var(--tinta-2); }
.subtitulo, .descripcion { color: var(--tinta-2); margin: 0 0 12px; max-width: 820px; }
section { background: var(--superficie); border: 1px solid var(--linea); border-radius: 8px;
  padding: 20px; margin-top: 16px; }
.indicadores { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }
.indicador { background: var(--superficie); border: 1px solid var(--linea); border-radius: 8px; padding: 14px 16px; }
.indicador .titulo { color: var(--tinta-2); font-size: 13px; display: flex; justify-content: space-between;
  gap: 8px; align-items: center; }
.indicador .valor { font-size: 24px; font-weight: 600; margin: 4px 0 2px; font-variant-numeric: tabular-nums; }
.indicador .detalle { color: var(--tinta-3); font-size: 12px; }
.marca { font-size: 11px; font-weight: 600; padding: 1px 8px; border-radius: 10px; border: 1px solid;
  white-space: nowrap; }
.marca.ok { color: var(--ok); } .marca.revisar { color: var(--revisar); } .marca.alerta { color: var(--alerta); }
.marca.neutro { color: var(--tinta-2); }
.regla { display: flex; gap: 12px; align-items: baseline; }
.regla p { margin: 4px 0; }
.par { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 20px; }
.grafico { min-width: 0; }
.tabla { overflow-x: auto; margin-top: 12px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 13px; }
th { text-align: right; font-weight: 600; color: var(--tinta-2); border-bottom: 1px solid var(--linea);
  padding: 6px 10px; white-space: nowrap; }
td { text-align: right; padding: 6px 10px; border-bottom: 1px solid var(--linea); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
tr.total td { font-weight: 600; border-bottom: none; }
.nota { color: var(--tinta-3); font-size: 12px; margin: 10px 0 0; }
.vacio { color: var(--tinta-3); }
footer { color: var(--tinta-3); font-size: 12px; margin-top: 20px; }
"""


if __name__ == "__main__":
    print(f"Dashboard en {armar_dashboard()}")
