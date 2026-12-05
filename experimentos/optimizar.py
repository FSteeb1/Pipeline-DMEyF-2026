"""Búsqueda de hiperparámetros de un modelo con Optuna.

Modelos (--modelo):
- ponderado: BAJA+2 positivo con peso 1; BAJA+1 y BAJA+3 positivos con un peso que también se busca.
- sin_baja3: BAJA+2 positivo con peso 1; BAJA+1 positivo con un peso que se busca; BAJA+3 cuenta como CONTINUA.
- sin_baja3_reciente: como sin_baja3, pero con la ventana un mes más reciente y max_bin 255.
- solo_baja2: solo BAJA+2 como positivo, con árboles de otra escala (muchas hojas, learning rate bajo, hojas con
  muchos clientes y regularización) y la mitad de los CONTINUA, para que esas hojas tengan con qué llenarse.
Las features son las mismas que usa el modelo en el pipeline (columnas_del_modelo, según config.yaml).
Los dos primeros entrenan con 201903 a 201905 y eligen por el AUC de 201908 contra BAJA+2. No entrenan con junio
porque saber si un cliente de junio es BAJA+3 requiere mirar septiembre, posterior al mes de validación. El modelo
sin BAJA+3 usa los mismos meses, así la comparación entre los dos aísla el efecto de BAJA+3.
sin_baja3_reciente entrena con 201904 a 201906: no usa BAJA+3, y la clase ternaria de junio (m-2 para 201908)
ya se conoce en agosto. Es el esquema m-4 a m-2 de producción.
Para ir más rápido entrena con todas las bajas y una muestra de los CONTINUA.
Si se corta, al volver a correrlo sigue desde la última prueba terminada.
"""
import argparse
import json
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import optuna

from pipeline.entrenamiento import columnas_del_modelo, leer_config, pesos_por_clase
from pipeline.features import calcular_features
from pipeline.ganancia import ganancia_suavizada
from pipeline.semillas import SEMILLAS
from pipeline.target import CLASES

MESES_ENTRENA = [201903, 201904, 201905]
MES_VALIDA = 201908
MUESTRA_CONTINUA = 0.10
BASE_OPTUNA = Path("datos/optuna.db")
CARPETA_RESULTADOS = Path("experimentos/resultados")
FIJOS = {"objective": "binary", "metric": "auc", "bagging_freq": 1, "max_bin": 31,
         "feature_pre_filter": False, "verbose": -1, "seed": SEMILLAS[0]}
# Para cada modelo: con qué columna de clase entrena, a qué clases, además de BAJA+2, se les busca un peso,
# con qué meses entrena y qué fijos cambian
MODELOS = {
    "ponderado": {"clase": "clase_extendida", "con_peso": ["BAJA+1", "BAJA+3"], "meses_entrena": MESES_ENTRENA},
    "sin_baja3": {"clase": "clase_ternaria", "con_peso": ["BAJA+1"], "meses_entrena": MESES_ENTRENA},
    # Retador con más diferencias respecto del campeón: ventana más reciente y max_bin por defecto de LightGBM
    "sin_baja3_reciente": {"clase": "clase_ternaria", "con_peso": ["BAJA+1"],
                           "meses_entrena": [201904, 201905, 201906], "fijos": {"max_bin": 255}},
    # Candidato a competidor: solo BAJA+2, con hiperparámetros de otra escala (la referencia de la Primera Competencia
    # usaba ~1.700 hojas, learning rate 0,02, min_data_in_leaf de 1.000 a 4.000 con todos los CONTINUA)
    "solo_baja2": {"clase": "clase_ternaria", "con_peso": [], "meses_entrena": [201904, 201905, 201906],
                   "muestra": 0.5,
                   "espacio": {"num_leaves": (256, 2048, True), "learning_rate": (0.01, 0.05, True),
                               "min_data_in_leaf": (200, 3000, True), "feature_fraction": (0.1, 0.5, False),
                               "bagging_fraction": (0.5, 0.95, False), "lambda_l1": (0.1, 10.0, True),
                               "lambda_l2": (0.1, 20.0, True), "min_gain_to_split": (0.0, 1.0, False)}},
    # solo_baja2 sin BAJA+1 ni BAJA+3 en el entrenamiento, con la ventana del campeón (los BAJA+3 de 201905 se conocen
    # en 201908). Mismo espacio que solo_baja2; la cuarta parte de los CONTINUA, para que entre en el tiempo del mes
    "solo_baja2_sin_otras_bajas": {"clase": "clase_extendida", "con_peso": [], "sacar": ["BAJA+1", "BAJA+3"],
                                   "meses_entrena": MESES_ENTRENA, "muestra": 0.25},
}
MODELOS["solo_baja2_sin_otras_bajas"]["espacio"] = MODELOS["solo_baja2"]["espacio"]
# Espacio de búsqueda por defecto: (mínimo, máximo, escala logarítmica)
ESPACIO = {"num_leaves": (8, 1024, True), "learning_rate": (0.005, 0.3, True), "min_data_in_leaf": (10, 3000, True),
           "feature_fraction": (0.1, 1.0, False), "bagging_fraction": (0.2, 1.0, False)}
ENTEROS = {"num_leaves", "min_data_in_leaf"}


def nombre_del_peso(clase):
    """BAJA+1 -> peso_baja1"""
    return "peso_" + clase.lower().replace("+", "")


def armar_datos(columna_clase, meses_entrena, muestra, ajustes, sacar=()):
    """Features y clase de los meses de entrenamiento y validación. Las clases de `sacar` no entran al entrenamiento."""
    features = calcular_features(meses_entrena + [MES_VALIDA])
    clases = duckdb.sql(f"SELECT * FROM read_parquet('{CLASES.as_posix()}')").df()
    datos = features.merge(clases, on=["numero_de_cliente", "foto_mes"], how="left")
    columnas = columnas_del_modelo([c for c in features.columns if c not in ("numero_de_cliente", "foto_mes")],
                                   ajustes)

    entrena = datos[datos["foto_mes"].isin(meses_entrena) & ~datos[columna_clase].isin(sacar)]
    sorteo = np.random.default_rng(SEMILLAS[0]).random(len(entrena))
    entrena = entrena[(entrena[columna_clase] != "CONTINUA") | (sorteo < muestra)]
    valida = datos[datos["foto_mes"] == MES_VALIDA]
    return entrena, valida, columnas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", choices=list(MODELOS), default="ponderado")
    parser.add_argument("--trials", type=int, default=200, help="total de pruebas, contando las ya hechas")
    argumentos = parser.parse_args()
    nombre, total = argumentos.modelo, argumentos.trials
    columna_clase, con_peso = MODELOS[nombre]["clase"], MODELOS[nombre]["con_peso"]
    meses_entrena = MODELOS[nombre]["meses_entrena"]
    fijos = {**FIJOS, **MODELOS[nombre].get("fijos", {})}
    muestra = MODELOS[nombre].get("muestra", MUESTRA_CONTINUA)
    espacio = MODELOS[nombre].get("espacio", ESPACIO)
    # Si el modelo está en config.yaml, la búsqueda usa sus mismas reglas de features
    ajustes = leer_config()["modelos"].get(nombre, {})
    resultado = CARPETA_RESULTADOS / f"optimizacion_{nombre}.json"          # la mejor prueba
    pruebas = CARPETA_RESULTADOS / f"optimizacion_{nombre}_pruebas.csv"     # todas las pruebas

    inicio = time.time()
    entrena, valida, columnas = armar_datos(columna_clase, meses_entrena, muestra, ajustes,
                                            MODELOS[nombre].get("sacar", ()))
    print(f"Modelo {nombre}. Datos en {time.time() - inicio:.0f} s: {len(entrena)} filas para entrenar, "
          f"{len(valida)} para validar, {len(columnas)} features. Entrena con {meses_entrena}, "
          f"max_bin {fijos['max_bin']}", flush=True)

    clase = entrena[columna_clase].to_numpy()
    positivo = np.isin(clase, ["BAJA+2"] + con_peso).astype(int)
    dtrain = lgb.Dataset(entrena[columnas], label=positivo, free_raw_data=False)
    dvalid = lgb.Dataset(valida[columnas], label=(valida["clase_ternaria"] == "BAJA+2").astype(int),
                         reference=dtrain)
    baja2_valida = (valida["clase_ternaria"] == "BAJA+2").to_numpy()

    def objetivo(trial):
        params = {**fijos}
        for nombre_param, (minimo, maximo, log) in espacio.items():
            sugerir = trial.suggest_int if nombre_param in ENTEROS else trial.suggest_float
            params[nombre_param] = sugerir(nombre_param, minimo, maximo, log=log)
        pesos = {c: trial.suggest_float(nombre_del_peso(c), 0.0, 1.0) for c in con_peso}
        dtrain.set_weight(pesos_por_clase(clase, pesos))
        comienzo = time.time()
        modelo = lgb.train(params, dtrain, num_boost_round=5000, valid_sets=[dvalid],
                           callbacks=[lgb.early_stopping(int(50 + 5 / params["learning_rate"]), verbose=False)])
        trial.set_user_attr("arboles", modelo.best_iteration)
        trial.set_user_attr("segundos", round(time.time() - comienzo))
        # La ganancia se registra para comparar las mejores pruebas, pero la búsqueda elige por AUC
        probabilidad = modelo.predict(valida[columnas], num_iteration=modelo.best_iteration)
        ganancia, envios = ganancia_suavizada(probabilidad, baja2_valida)
        trial.set_user_attr("ganancia", ganancia)
        trial.set_user_attr("envios", envios)
        return modelo.best_score["valid_0"]["auc"]

    BASE_OPTUNA.parent.mkdir(parents=True, exist_ok=True)
    estudio = optuna.create_study(direction="maximize", study_name=nombre,
                                  storage=f"sqlite:///{BASE_OPTUNA.as_posix()}", load_if_exists=True,
                                  sampler=optuna.samplers.TPESampler(seed=SEMILLAS[0]))
    hechas = len([t for t in estudio.trials if t.state == optuna.trial.TrialState.COMPLETE])
    faltan = max(total - hechas, 0)
    print(f"Pruebas hechas: {hechas}. Faltan: {faltan}", flush=True)
    # Al retomar, arranca de otra semilla (con la misma repetiría las primeras pruebas)
    estudio.sampler = optuna.samplers.TPESampler(seed=SEMILLAS[0] + hechas)

    def guardar_resultado(estudio, trial):
        mejor = estudio.best_trial
        resultado.parent.mkdir(parents=True, exist_ok=True)
        resultado.write_text(json.dumps({
            "modelo": nombre, "clase": columna_clase,
            "auc_validacion": mejor.value, "params": mejor.params, "arboles": mejor.user_attrs["arboles"],
            "prueba": mejor.number, "pruebas_terminadas": len(estudio.trials),
            "meses_entrena": meses_entrena, "mes_valida": MES_VALIDA, "muestra_continua": muestra,
            "fijos": fijos}, indent=2))
        estudio.trials_dataframe().to_csv(pruebas, index=False)
        ganancia = trial.user_attrs.get("ganancia")
        texto = f", ganancia {ganancia / 1e6:.1f} M con {trial.user_attrs['envios']} envíos" if ganancia else ""
        print(f"Prueba {trial.number}: AUC {trial.value:.5f}{texto}, {trial.user_attrs.get('segundos')} s. "
              f"Mejor: {mejor.value:.5f} (prueba {mejor.number})", flush=True)

    estudio.optimize(objetivo, n_trials=faltan, callbacks=[guardar_resultado])
    print(f"Terminado en {(time.time() - inicio) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
