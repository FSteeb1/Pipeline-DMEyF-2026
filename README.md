# Pipeline 

Trabajo final de Data Mining en Economía y Finanzas (UBA, 2026).

Cada mes, el pipeline recibe los datos de los clientes, estima quiénes se van a dar de baja a los dos meses (BAJA+2), recomienda a quiénes estimular y actualiza un reporte de seguimiento.

**Estado:** Aún en desarrollo, así que la estructura puede cambiar.

## Qué hace cada mes

| Paso | Script |
|---|---|
| Recibe el archivo y controla que sea el correcto | `pipeline/ingesta.py` |
| Revisa la calidad de los datos | `pipeline/validacion_datos.py` |
| Calcula las features | `pipeline/features.py` |
| Mide cómo les fue a las predicciones de hace dos meses | `pipeline/target.py`, `pipeline/desempeno.py` |
| Reentrena los modelos y los controla antes de usarlos | `pipeline/entrenamiento.py`, `pipeline/validacion_modelo.py` |
| Calcula los scores de todos los modelos | `pipeline/scoring.py` |
| Decide a quién estimular | `pipeline/decision.py` |
| Actualiza el reporte | `pipeline/reporte.py` |

`correr_mes.py` ejecuta los pasos en orden.

## Carpetas

| Carpeta | Contenido |
|---|---|
| `input/` | Archivo del mes, `<yyyymm>.csv` |
| `output/` | Recomendación del mes, `churn_<yyyymm>.csv` |
| `reportes/` | Reporte de seguimiento |
| `datos/` | Historia, scores y registro de corridas |
| `modelos/` | Modelos entrenados y `registro.csv`, que indica cuál está en uso |
| `experimentos/` | Optimización y comparación de estrategias, con datos de 2019 |
| `tests/` | Pruebas |
| `docs/` | Decisiones y ficha de cada modelo |
