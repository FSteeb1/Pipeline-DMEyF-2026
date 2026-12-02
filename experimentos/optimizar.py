"""Búsqueda de hiperparámetros con Optuna. Parte del entrenamiento offline, no de la producción.

Modelo: BAJA+2 es positivo con peso 1, y BAJA+1 y BAJA+3 son positivos con un peso que también se busca.
Entrena con 201903 a 201905 y elige por el AUC de 201908 contra BAJA+2. No entrena con junio porque saber
si un cliente de junio es BAJA+3 requiere mirar septiembre, posterior al mes de validación.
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

from pipeline.features import calcular_features
from pipeline.semillas import SEMILLAS
from pipeline.target import CLASES

MESES_ENTRENA = [201903, 201904, 201905]
MES_VALIDA = 201908
MUESTRA_CONTINUA = 0.10
GANANCIA_ACIERTO, COSTO_ESTIMULO = 1_072_500, 27_500
# La curva de ganancia se suaviza con un promedio móvil de 501 envíos antes de buscar su máximo
VENTANA_SUAVIZADO = 501
BASE_OPTUNA = Path("datos/optuna.db")
RESULTADO = Path("experimentos/resultados/optimizacion_f.json")      # la mejor prueba
PRUEBAS = Path("experimentos/resultados/optimizacion_f_pruebas.csv")  # todas las pruebas
FIJOS = {"objective": "binary", "metric": "auc", "bagging_freq": 1, "max_bin": 31,
         "feature_pre_filter": False, "verbose": -1, "seed": SEMILLAS[0]}


def armar_datos():
    """Features y clase de los meses de entrenamiento y validación."""
    features = calcular_features(MESES_ENTRENA + [MES_VALIDA])
    clases = duckdb.sql(f"SELECT * FROM read_parquet('{CLASES.as_posix()}')").df()
    datos = features.merge(clases, on=["numero_de_cliente", "foto_mes"], how="left")
    columnas = [c for c in features.columns if c not in ("numero_de_cliente", "foto_mes")]

    entrena = datos[datos["foto_mes"].isin(MESES_ENTRENA)]
    sorteo = np.random.default_rng(SEMILLAS[0]).random(len(entrena))
    entrena = entrena[(entrena["clase_extendida"] != "CONTINUA") | (sorteo < MUESTRA_CONTINUA)]
    valida = datos[datos["foto_mes"] == MES_VALIDA]
    return entrena, valida, columnas


def pesos(clase, peso_baja1, peso_baja3):
    return np.select([clase == "BAJA+1", clase == "BAJA+3"], [peso_baja1, peso_baja3], 1.0)


def ganancia_suavizada(probabilidad, es_baja2):
    """Máximo de la curva de ganancia suavizada y la cantidad de envíos donde se alcanza.

    No fija un rango de envíos: el mejor corte cambia con la cantidad de bajas de cada mes.
    """
    orden = np.argsort(-probabilidad, kind="stable")
    acumulada = np.cumsum(np.where(es_baja2[orden], GANANCIA_ACIERTO, -COSTO_ESTIMULO))
    suavizada = np.convolve(acumulada, np.ones(VENTANA_SUAVIZADO) / VENTANA_SUAVIZADO, mode="valid")
    mejor = int(np.argmax(suavizada))
    # suavizada[k] promedia los cortes de k + 1 a k + 501 envíos: su centro es k + 251
    return float(suavizada[mejor]), mejor + VENTANA_SUAVIZADO // 2 + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=200, help="total de pruebas, contando las ya hechas")
    total = parser.parse_args().trials

    inicio = time.time()
    entrena, valida, columnas = armar_datos()
    print(f"Datos en {time.time() - inicio:.0f} s: {len(entrena)} filas para entrenar, "
          f"{len(valida)} para validar, {len(columnas)} features", flush=True)

    positivo = entrena["clase_extendida"].isin(["BAJA+1", "BAJA+2", "BAJA+3"]).astype(int)
    dtrain = lgb.Dataset(entrena[columnas], label=positivo, free_raw_data=False)
    dvalid = lgb.Dataset(valida[columnas], label=(valida["clase_ternaria"] == "BAJA+2").astype(int),
                         reference=dtrain)
    baja2_valida = (valida["clase_ternaria"] == "BAJA+2").to_numpy()

    def objetivo(trial):
        params = {**FIJOS,
                  "num_leaves": trial.suggest_int("num_leaves", 8, 1024, log=True),
                  "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
                  "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 10, 3000, log=True),
                  "feature_fraction": trial.suggest_float("feature_fraction", 0.1, 1.0),
                  "bagging_fraction": trial.suggest_float("bagging_fraction", 0.2, 1.0)}
        dtrain.set_weight(pesos(entrena["clase_extendida"].to_numpy(),
                                trial.suggest_float("peso_baja1", 0.0, 1.0),
                                trial.suggest_float("peso_baja3", 0.0, 1.0)))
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
    estudio = optuna.create_study(direction="maximize", study_name="modelo_f",
                                  storage=f"sqlite:///{BASE_OPTUNA.as_posix()}", load_if_exists=True,
                                  sampler=optuna.samplers.TPESampler(seed=SEMILLAS[0]))
    hechas = len([t for t in estudio.trials if t.state == optuna.trial.TrialState.COMPLETE])
    faltan = max(total - hechas, 0)
    print(f"Pruebas hechas: {hechas}. Faltan: {faltan}", flush=True)
    # Al retomar, arranca de otra semilla (con la misma repetiría las primeras pruebas)
    estudio.sampler = optuna.samplers.TPESampler(seed=SEMILLAS[0] + hechas)

    def guardar_resultado(estudio, trial):
        mejor = estudio.best_trial
        RESULTADO.parent.mkdir(parents=True, exist_ok=True)
        RESULTADO.write_text(json.dumps({
            "auc_validacion": mejor.value, "params": mejor.params, "arboles": mejor.user_attrs["arboles"],
            "prueba": mejor.number, "pruebas_terminadas": len(estudio.trials),
            "meses_entrena": MESES_ENTRENA, "mes_valida": MES_VALIDA, "muestra_continua": MUESTRA_CONTINUA,
            "fijos": FIJOS}, indent=2))
        estudio.trials_dataframe().to_csv(PRUEBAS, index=False)
        ganancia = trial.user_attrs.get("ganancia")
        texto = f", ganancia {ganancia / 1e6:.1f} M con {trial.user_attrs['envios']} envíos" if ganancia else ""
        print(f"Prueba {trial.number}: AUC {trial.value:.5f}{texto}, {trial.user_attrs.get('segundos')} s. "
              f"Mejor: {mejor.value:.5f} (prueba {mejor.number})", flush=True)

    estudio.optimize(objetivo, n_trials=faltan, callbacks=[guardar_resultado])
    print(f"Terminado en {(time.time() - inicio) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
