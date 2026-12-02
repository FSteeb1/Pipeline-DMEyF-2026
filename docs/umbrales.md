# Umbrales de la validación de datos

Los umbrales de `pipeline/validacion_datos.py` salen de mirar los meses 201901 a 202006: cuántos clientes siguen de un mes al otro, qué variables vienen enteras en cero y cuánto cambia cada variable. Los modelos se definen solo con 2019, como pide la consigna. Los meses de 2020 se usaron únicamente para estos controles, y 202007 a 202009 no se miraron.

## Clientes

| Qué se mide | Lo observado | Umbral | Qué hace |
|---|---|---|---|
| Parte de los clientes del mes anterior que sigue | 99,38% a 99,86% | menos de 99% | Avisa |
| Lo mismo, entre los activos (`ctrx_quarter` mayor o igual que la mediana) | 99,89% a 99,99% | menos de 99% | Frena |
| Parte de los que no siguen que cae en un mismo decil de `numero_de_cliente` | 15% a 24% | más de 50% | Frena |

Un mes con muchas bajas reales pierde sobre todo clientes inactivos, así que solo avisa. Un archivo incompleto pierde activos e inactivos por igual, o un rango entero de clientes, y frena. La baja se define por la ausencia del cliente: con un archivo incompleto aparecerían bajas que no existen.

## Variables enteras en cero

Una variable se pasa a NULL si en el mes ningún cliente tiene un valor distinto de cero y normalmente lo tienen al menos 100 clientes (mediana de los últimos 12 meses). Con más de 120.000 clientes por mes, que justo ninguno tenga valor no puede ser casualidad: el dato no se cargó.

Casos encontrados:

| Mes | Variables |
|---|---|
| 201904 | Débitos automáticos de Visa |
| 201905 | Rentabilidad, comisiones y márgenes |
| 201910 | Rentabilidad, comisiones, márgenes, homebanking y descuentos |
| 202002 | Descuentos de cajeros y de tarjetas |
| 202006 | 47 variables: saldo, actividad, consumos de tarjeta, cajeros, cajas, cheques, homebanking, mobile app, rentabilidad, comisiones y descuentos |

Se pasa a NULL y no al valor del mes anterior para no inventar datos.

## Cambios en la distribución

Para cada variable se calcula el PSI contra el último mes en que no fue anulada. Se arman grupos con ese mes: uno para los nulos, uno para los ceros y diez para el resto. Avisa si el PSI supera 0,25 y además el doble del máximo que tuvo la variable en los meses previos.

Un valor único para todas las variables avisaba de más: la comisión de mantenimiento, los sueldos en diciembre y enero (aguinaldo) y los límites de las tarjetas superan 0,25 seguido. Con el umbral por variable, la exploración da tres avisos de 202001 a 202006 (se confirma al reprocesar con el pipeline):

| Mes | Variable | Lectura |
|---|---|---|
| 202001 | `cforex` | Cambio en las operaciones en moneda extranjera |
| 202004 | `ccajas_transacciones` | Cierre de sucursales por la cuarentena |
| 202006 | `ctrx_quarter` | Cuenta movimientos de tres meses, y junio vino sin datos de actividad |

## Limitaciones

- Una variable que se deja de medir para siempre se anula hasta que su mediana de clientes con valor baja de 100. Desde ahí queda en cero.
- El control no ve cambios de definición ni variables rotas solo en parte, salvo que cambie mucho su PSI.
