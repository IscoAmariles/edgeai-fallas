# Plan de captura de datos

Para quien graba los datos con el microcontrolador (Jean y el equipo de captura). Complementa `docs/estandar_datos.md` (formato de los archivos): aquí se dice **cuánto, en qué condiciones y cómo** grabar para que los resultados sean creíbles. Las cifras de estadística salen de `src/tamano_muestra.py`; las de entrenamiento, de simulación (ver sección 4 y sus límites).

## 1. Resumen: qué pedir

| | Mínimo defendible | Recomendado |
|---|---|---|
| Piloto (validar cadena y formato) | 5 grabaciones por clase (20) | igual |
| Entrenamiento | **20 por clase** (80 en total) | 40–60 por clase (160–240) |
| **Test independiente** | **60 grabaciones** (15 por clase), si el modelo no falla ninguna | **120 grabaciones** (30 por clase) |
| Duración de cada grabación | ≥ 10 s en régimen estable | 12 s (se recorta el arranque) |
| Qué debe ser independiente | el test sale de **sesiones distintas** a las de entrenamiento | y, si es posible, de **máquinas distintas** |

La meta de la tesis es accuracy ≥ 95 %. Con pocas grabaciones de test **no se puede demostrar** (ver sección 3); se podrá decir lo que los datos sostienen, y esa frase también es un resultado válido.

## 2. La unidad es la grabación

Una **grabación** es la máquina en una condición fija (clase, rpm, carga) durante varios segundos. El modelo clasifica ventanas de ~0,3 s, pero las ventanas de una misma grabación son casi copias unas de otras, así que **no cuentan como datos independientes**: 100 ventanas de una grabación valen casi como 1. Por eso todo (separación train/test y tamaños de muestra) se cuenta en grabaciones, y por eso grabar 10 minutos seguidos de una sola condición no sustituye a grabar varias condiciones.

## 3. Cuántas grabaciones de test se necesitan

`python src/tamano_muestra.py` (límite inferior exacto de Clopper-Pearson, confianza 95 %, potencia 80 %, clases balanceadas).

La accuracy que se demuestra aquí es la **por grabación**: cada grabación se clasifica por el voto de sus ventanas (`src/estadistica.py::voto_por_grabacion`). La curva de la sección 4 usa accuracy **por ventana**, que es más exigente; en simulación la accuracy por grabación suele ser mayor.

**Para demostrar accuracy ≥ 95 %**, según la accuracy real del modelo:

| Accuracy real del modelo | Grabaciones de test totales | Por clase |
|---|---|---|
| 100 % | 59 | 15 |
| 99 % | 124 | 31 |
| 98 % | 286 | 72 |
| 97 % | 694 | 174 |
| 96 % | 2869 | 718 |

**Qué se puede afirmar** con las grabaciones que se logren (límite inferior de la accuracy verdadera):

| Grabaciones de test | 0 errores | 1 error | 2 errores | 3 errores |
|---|---|---|---|---|
| 20 | 86,1 % | 78,4 % | 71,7 % | 65,6 % |
| 40 | 92,8 % | 88,7 % | 85,1 % | 81,7 % |
| 60 | **95,1 %** | 92,3 % | 89,9 % | 87,6 % |
| 80 | 96,3 % | 94,2 % | 92,3 % | 90,6 % |
| 120 | 97,5 % | 96,1 % | 94,8 % | 93,7 % |
| 200 | 98,5 % | 97,7 % | 96,9 % | 96,2 % |

Lectura: con 40 grabaciones de test y ningún error solo se sostiene «≥ 92,8 %». Con 60 y cero errores se llega justo al 95 %. Con 120, se tolera hasta 1 error y se sigue por encima de 96 %. Si la accuracy real fuera 98 %, hacen falta cientos de grabaciones: el 95 % se demuestra con holgura solo si el modelo es casi perfecto. Exigir el 95 % **en cada clase por separado** multiplica por cuatro estas cifras.

Si no se alcanzan estas cantidades, el protocolo es: **validación cruzada por grabación** (`train.py --pliegues 5 --pliegue i`), reportar el intervalo y afirmar solo lo que sostiene la tabla.

## 4. Cuántas grabaciones de entrenamiento

Curva de aprendizaje **en simulación** (`python src/curva_aprendizaje.py`; sensor realista, `quitar_dc`, distribución amplia con fallas incipientes; test fijo de 80 grabaciones; accuracy por ventana, 3 semillas):

| Grabaciones por clase (train + val) | LSTM | Transformer | CNN-1D |
|---|---|---|---|
| 5 | 0,813 | 0,877 | 0,802 |
| 10 | 0,788 | 0,885 | 0,788 |
| 20 | 0,820 | **0,958** | 0,904 |
| 40 | 0,876 (inestable) | **0,960** | 0,937 |
| 60 | 0,960 | 0,963 | **0,971** |

Lectura, con cautela:

- **Con ≤ 10 por clase ningún modelo se acerca a la meta** (0,79–0,89), y menos aún con ejemplos de falla incipiente.
- **El Transformer llega a ~0,96 con 20 por clase** (80 grabaciones en total); la CNN y el LSTM necesitan **~60 por clase** (240 en total). El LSTM es además inestable con pocos datos.
- Son 3 semillas y conjuntos de entrenamiento no anidados; las diferencias pequeñas (p. ej. 5 vs. 10 por clase) son ruido, agravado porque con tan pocas grabaciones el conjunto de validación (1–2 por clase) es diminuto y la parada temprana es poco fiable.
- Es una distribución simulada con la que el modelo ya se entrenó bien; **con datos reales puede hacer falta más**. Cuando haya datos reales, repetir esta curva con subconjuntos del entrenamiento indica si más grabaciones todavía ayudan.

**Recomendación:** como mínimo **20 grabaciones por clase** (80 en total) repartidas en las condiciones de la sección 5; si es posible **40–60 por clase** (160–240). Esto, junto con el test de la sección 3, da una campaña de unas **140 grabaciones como mínimo** (80 + 60) y de **280–360 como objetivo** (160–240 + 120).

## 5. Qué condiciones cubrir

El modelo falla donde no ha visto datos (en simulación, entrenar sin cobertura bajó la accuracy de ≥ 0,98 a 0,54–0,77 en condiciones fuera de rango). Para cada clase (`normal`, `desbalanceo`, `desalineacion`, `desgaste`) conviene variar:

- **Velocidad (rpm):** al menos 3 niveles repartidos en todo el rango de operación real, incluidos los extremos.
- **Carga:** si la máquina opera con carga variable, al menos 2 niveles.
- **Severidad de la falla:** al menos 2–3 niveles (incipiente, moderada, severa). **La falla incipiente es la más difícil** y la que más importa para detección temprana; sin ejemplos incipientes el modelo no los reconocerá.
- **Ruido y entorno:** con y sin máquinas vecinas operando; distintas horas.
- **Montaje del sensor:** posición y orientación. Si se desmonta y remonta el sensor entre sesiones, regístralo: la gravedad cambia de eje (el pipeline lo tolera con `quitar_dc`, pero hay que ensayarlo).
- **Temperatura de operación:** grabar desde frío y en régimen térmico estable.
- **Clases balanceadas:** el mismo número de grabaciones por clase (o muy parecido).

## 6. Independencia: evitar que el test se parezca al entrenamiento

Dos grabaciones tomadas una tras otra en la misma sesión son casi duplicadas. Si unas caen en entrenamiento y otras en test, la accuracy sale inflada. Reglas:

1. **Separar por sesión, no por grabación**: todas las grabaciones de una misma sesión (día, montaje, máquina) van al mismo conjunto.
2. Si hay **más de una máquina**, reservar al menos una para el test (es la prueba real de generalización).
3. Si hay **una sola máquina**, separar por día y por montaje, y **declarar la limitación** en la tesis: los resultados valen para esa máquina.
4. El test se define **antes** de entrenar y no se usa para ajustar nada.

## 7. Procedimiento de cada grabación

1. Dejar la máquina en régimen estable (rpm y temperatura) antes de grabar; descartar el arranque.
2. Grabar ≥ 10 s (recomendado 12 s) con el protocolo serial (`edge/adquisicion_serial.py`) o el firmware equivalente.
3. Registrar en `meta.json`: `id`, `etiqueta`, `fs_vib`, `fs_aux`, `rpm`, y en `sensores` el modelo, el rango, la resolución y la orientación de montaje. Convención del `id`: `<maquina>_<clase>_<nnn>`.
4. Llevar una **bitácora de captura** (una fila por grabación): `id, fecha, hora, sesión, máquina, clase, severidad (si se conoce), rpm, carga, montaje del sensor, notas`.
5. Al terminar cada sesión: `python src/validar_datos.py <carpeta>`; corregir o repetir lo que reporte (huecos, saturación, etiquetas inválidas).
6. No editar ni re-etiquetar grabaciones a mano después de verlas clasificar.

## 8. Fases

| Fase | Contenido | Se decide |
|---|---|---|
| 0. Piloto | 5 por clase (20), una sesión | Que la cadena (sensor → serial → estándar → validador → entrenamiento) funcione y que `quitar_dc` y el montaje no den sorpresas. No se evalúa accuracy. |
| 1. Entrenamiento | las grabaciones de la sección 4, varias sesiones y condiciones | Qué arquitectura rinde mejor (con validación cruzada por grabación). |
| 2. Test independiente | 60–120 grabaciones de sesiones (y máquinas) distintas | Si se cumple la meta, con el intervalo de la sección 3. |

## 9. Preguntas abiertas para Jean

1. ¿Cómo se obtienen las fallas? (inducidas en banco, componentes dañados, datos históricos). Esto fija qué severidades son posibles.
2. ¿Cuántas máquinas o bancos hay disponibles y cuántas sesiones se pueden hacer?
3. ¿Qué rango de rpm y de carga cubre la operación real?
4. ¿Qué sensor y qué escala tendrá el microcontrolador (rango en g, bits, frecuencia de muestreo)? Esto confirma el estándar y los supuestos de simulación (13 bits, ±16 g, 3200 Hz).
5. ¿Hay límite de tiempo o de acceso a la máquina que acote cuántas grabaciones caben?
6. (Para el tutor) ¿La meta de accuracy ≥ 95 % se mide **por ventana** o **por grabación/decisión**? Cambia cuántas grabaciones se necesitan y cómo se reporta.

## 10. Límites de este plan

- Las cifras de la sección 3 son estadística exacta, pero asumen grabaciones **independientes**: si no lo son (misma sesión, mismo montaje), la confianza real es menor que la nominal.
- Las cifras de entrenamiento (sección 4) salen de **simulación** y orientan un mínimo; con datos reales puede hacer falta más.
- La decisión final del modelo la toman los resultados con datos reales; este plan solo asegura que esos resultados puedan sostener una conclusión.
