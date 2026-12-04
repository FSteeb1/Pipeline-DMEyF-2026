# Pipeline de bajas de clientes

Trabajo final de Data Mining en Economía y Finanzas (UBA, 2026).

Cada mes, el pipeline recibe los datos de los clientes, estima quiénes se van a dar de baja dentro de dos meses (BAJA+2), decide a quiénes conviene contactar con un estímulo de retención y actualiza un dashboard de seguimiento. Los modelos y las estrategias se eligieron solo con datos de 2019; 2020 es la producción simulada.

## Procesar un mes

    cd ~/Pipeline-DMEyF-2026
    python correr_mes.py input/202007.csv

Al terminar quedan:
- `output/churn_<yyyymm>.csv`: la recomendación de la estrategia campeona, con `numero_de_cliente`, `probabilidad` y `enviar` (1 o 0).
- `reportes/dashboard.html`: el dashboard, que se abre con cualquier navegador y funciona sin conexión.
- `reportes/metricas.csv`: la tabla histórica de la que sale el dashboard.

Cada archivo se procesa una sola vez y en orden: para procesar un mes tiene que estar procesado el anterior. Si una etapa falla, el pipeline frena, dice en cuál fue y el mes no queda anotado, así que se puede volver a correr el mismo comando después de resolverlo. 

## Qué hace cada mes

| Etapa | Script | Qué hace |
|---|---|---|
| Ingesta | `pipeline/ingesta.py` | Valida el nombre, el mes y la cantidad de clientes del archivo; luego guarda una copia. |
| Validación | `pipeline/validacion_datos.py` | Convierte en `NULL` los ceros anómalos, trata como anuladas las variables faltantes, detiene el proceso si el archivo parece incompleto y alerta sobre cambios en las distribuciones mediante PSI. Los umbrales están definidos en `docs/umbrales.md`. |
| Clases | `pipeline/target.py` | Recalcula las etiquetas BAJA+1, BAJA+2 y BAJA+3 a partir del nuevo mes. |
| Features | `pipeline/features.py` | Calcula valores actuales, rezagos (*lags*), diferencias (*deltas*), cambios relativos de 1 y 2 meses, tendencias de 4 meses y sumas de las tarjetas. |
| Entrenamiento | `pipeline/entrenamiento.py` | Reentrena cada modelo utilizando su respectiva ventana de tres meses. |
| Scoring | `pipeline/scoring.py`, `pipeline/calibracion.py` | Calcula los scores de los clientes y los transforma en probabilidades calibradas. |
| Segunda etapa | `pipeline/segunda_etapa.py` | Reordena la franja de clientes con mayor incertidumbre del ranking del modelo principal, como estrategia alternativa. |
| Decisión | `pipeline/decision.py` | Determina qué clientes se seleccionan para cada estrategia y genera la salida del modelo principal. |
| Desempeño | `pipeline/desempeno.py`, `pipeline/ganancia.py` | Evalúa las estrategias correspondientes al mes de hace dos meses, para el cual ya se conocen las bajas efectivas, y calcula sus ganancias. |
| Reporte | `pipeline/reporte.py`, `pipeline/dashboard.py` | Actualiza la tabla histórica de métricas y genera el dashboard. |

`correr_mes.py` corre las etapas en orden y mide el tiempo de cada una.

## Modelos y estrategias

Todo está en `config.yaml`.

| Estrategia | Rol | Modelo |
|---|---|---|
| `ponderado_proporcion` | Principal: su recomendación es la que se entrega | LightGBM con BAJA+2 como positivo y BAJA+1 y BAJA+3 con pesos buscados por Optuna; entrena con m−5 a m−3; 5 semillas |
| `sin_baja3_reciente_proporcion` | Competidor | LightGBM con BAJA+2 y BAJA+1 con peso; entrena con m−4 a m−2; `max_bin` 255; 5 semillas |
| `ponderado_reordenado_proporcion` | En prueba | El campeón con su franja dudosa (del 1,5% al 5% de la cartera) reordenada por la segunda etapa |

Las tres contactan al 2,5% de los clientes de mayor score, el corte que ganó el backtest de 2019. Un competidor pasa a candidato a principal si gana en al menos 3 de los últimos 4 meses medidos y también en el acumulado.

**Meses con datos rotos.** Cada modelo se entrena sin las features que llegan vacías para todos los clientes del mes a puntuar, y un mes con alguna de las `variables_criticas` de `config.yaml` anulada no entra a la ventana de entrenamiento: se usa uno anterior.

## Instalar en una VM nueva

La VM usa la imagen del curso, con Python 3.14 en `/home/ds/.venv`.

    source /home/ds/.venv/bin/activate
    git clone https://github.com/FSteeb1/Pipeline-DMEyF-2026.git ~/Pipeline-DMEyF-2026
    cd ~/Pipeline-DMEyF-2026
    pip install -r requirements.txt

Después, una de dos:
- **Restaurar el respaldo** del bucket, que trae la historia, los modelos y los reportes hasta el último mes procesado:
      tar xzf ~/buckets/b1/respaldo_<fecha>.tar.gz
- **Empezar de cero:** carga inicial con 2019 y, si hacen falta, los archivos de prueba de 2020:
      python carga_inicial.py --crudo ~/buckets/b1/datasets/competencia_02_crudo.csv.gz --desde 201901 --hasta 201912
      python -m experimentos.generar_archivos_de_prueba --crudo ~/buckets/b1/datasets/competencia_02_crudo.csv.gz --meses 202001 202002 202003 202004 202005 202006
  La segunda etapa necesita además los scores fuera de muestra del modelo principal de 201910 a 201912 (`datos/scores_fuera_de_muestra/`), que deja `experimentos/franja_dudosa.py`. Sin ellos, en 202001 a 202003 queda igual que el campeón.

## Carpetas

| Carpeta | Contenido |
|---|---|
| `pipeline/` | Scripts del pipeline mensual: una etapa por archivo. |
| `experimentos/` | Búsqueda de hiperparámetros, backtests y diagnósticos, junto con sus resultados. |
| `docs/` | Documentación y criterios de validación. |
| `input/` | Archivo del mes, con formato `yyyymm.csv`. |
| `output/` | Recomendación del mes, en formato `churn_yyyymm.csv`. |
| `data/` | Copias de los archivos, historia validada, calidad, clases, predicciones, decisiones y meses procesados. |
| `modelos/` | Modelos entrenados por mes y `registro.csv`, con los meses y parámetros de entrenamiento de cada modelo. |
| `reportes/` | Tabla histórica de métricas, curvas de ganancia y dashboard. |

## Reproducibilidad

Las semillas están en `pipeline/semillas.py` y las versiones de las librerías, en `requirements.txt`. Los hiperparámetros de cada modelo salen de `experimentos/resultados/optimizacion_<modelo>.json`, y la evidencia que respalda las decisiones de los backtests de la misma carpeta.
