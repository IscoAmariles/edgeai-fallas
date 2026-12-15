# Bitácora — Sesión 02 · 14 de diciembre de 2026

**Objetivo:** definir un estándar de datos que pueda producir el microcontrolador, corregir defectos del simulador y proteger el pipeline con pruebas (TDD), antes del escenario difícil de la Sesión 03. Plan completo: hoja de ruta de 7 sesiones (Sesión 02 = estándar de datos + simulador realista + pruebas).

## 1. Decisiones

- **Los datos reales los producirá un microcontrolador** (vibración, temperatura, dP). Mientras no existan, se trabaja con datos simulados que cumplan el mismo estándar (`docs/estandar_datos.md`).
- **TDD con seams acordados antes de escribir pruebas** (6): ida y vuelta del formato, simulador sin aliasing, contexto auxiliar, `validar_datos`, split por grabación, equivalencia PyTorch vs. ONNX. El re-entrenamiento queda fuera de TDD (es una corrida experimental).
- `criterio_seleccion.yaml` **no se tocó**.

## 2. Defectos encontrados en la Sesión 01 y estado

| # | Defecto | Estado |
|---|---|---|
| P1 | Resonancia de desgaste a 2,5–3,5 kHz con fs = 5120 Hz (Nyquist 2560): señal aliasada | **Corregido.** Ahora 0,4–0,8 de Nyquist, declarada en `meta["f_res_hz"]`. |
| P2 | Solo 2 muestras de temperatura/dP por ventana | **Corregido.** `ventana.contexto_aux_s = 2.0` → 20 muestras, terminando con la ventana de vibración. |
| P3 | `test_set.npz` ya normalizado: el benchmark en borde no incluye el preprocesamiento | Pendiente (Sesión 04). |
| P4 | `summarize.py` mezcla todos los experimentos de `runs/` | Pendiente (Sesión 03). Ver §5: ya afecta la lectura de la tabla. |
| P5 (nuevo) | `cargar_csv` devolvía arrays con layout Fortran; la suma float32 del `Normalizador` dependía del layout (desviación estándar distinta en ~8e-4) | **Corregido** (`np.ascontiguousarray`), con prueba. El `Normalizador` sigue acumulando en float32; usar `float64` lo resolvería de raíz (pendiente). |

## 3. Qué se construyó

| Archivo | Cambio |
|---|---|
| `docs/estandar_datos.md` | Contrato con el microcontrolador: sensores de referencia, formato en disco, `meta.json`, protocolo serial y cálculo de ancho de banda. |
| `src/data.py` | `guardar_grabacion`, `cargar_csv` (fuente `archivos`, alias `csv`), `ventanear(..., contexto_aux_s)`. |
| `src/validar_datos.py` | Valida NaN, huecos en `t_s`, fs real vs. declarada (2 %), saturación y etiquetas. Código de salida 1 si hay problemas. |
| `src/simulate.py` | Resonancia dependiente de `fs`; CLI `--exportar` para escribir datos en el estándar. |
| `src/export.py` | Función pública `exportar_onnx` (el CLI la reutiliza). |
| `tests/` (18 pruebas) | formato (2), simulador (2), ventaneo (2), validador (6), split (3), ONNX (3). |
| `configs/*_s02.yaml` | fs_vib 3200 Hz, grabaciones de 10 s, contexto auxiliar de 2 s; experimentos `*_sim_s02`. |

Corrección al plan: un UART a 921 600 baud **no alcanza** para 3200 Hz en texto (0,83–1,09 Mbaud necesarios). Se recomienda USB-CDC o trama binaria.

Las pruebas de `split_por_grabacion` nacieron en verde porque la lógica ya existía (caracterización, no red → green).

## 4. Re-línea base (3 modelos × 5 semillas, GPU RTX 4050; latencias en CPU del portátil)

Datos: 84/16/20 grabaciones; 5124/976/1220 ventanas (train/val/test).

| Modelo | Parámetros | Accuracy FP32 | Accuracy INT8 | Latencia INT8 (ms)* | Tamaño INT8 (KB) | Épocas (media) |
|---|---|---|---|---|---|---|
| CNN-1D | 36 724 | 0,9534 ± 0,0054 | 0,9533 ± 0,0054 | 0,27 | 47 | 7,4 |
| LSTM | 78 324 | 0,9867 ± 0,0127 | 0,9867 ± 0,0130 | 0,24 | 90 | 12,4 |
| Transformer | 80 884 | 0,9895 ± 0,0092 | 0,9895 ± 0,0091 | 0,28 | 129 | 8,8 |

\* No es la cifra de la tesis: la válida se mide en la Raspberry.

Accuracy FP32 por semilla (0–4): LSTM 0,964 / 0,983 / 0,991 / 0,997 / 0,999 · Transformer 1,000 / 0,994 / 0,993 / 0,988 / 0,973 · CNN 0,952 / 0,964 / 0,953 / 0,949 / 0,950. La caída por INT8 fue ≤ 0,08 puntos en todos los modelos.

## 5. Análisis (con cautelas)

1. **El escenario ya no es trivial, pero no se puede atribuir la causa.** Respecto a la Sesión 01 (≥ 99,4 % en los tres) la accuracy bajó, sobre todo en la CNN. Cambiaron a la vez fs, duración, ventana efectiva (0,32 s), banda de la resonancia y contexto auxiliar; no hay ablación que separe el efecto de cada uno.
2. **La CNN se queda justo en la meta.** Su media INT8 es 0,9533 frente a la meta de 0,95; tres de cinco semillas están por debajo o a menos de 0,2 puntos de ella (0,949–0,952). En la semilla 0, 59 de las 305 ventanas de `desgaste` se clasificaron como `normal` (el resto de clases, sin errores). Es coherente con desgaste de baja severidad, pero **no lo verifiqué** por severidad.
3. **LSTM vs. Transformer no se distinguen.** 0,9867 ± 0,0127 contra 0,9895 ± 0,0092 con 5 semillas: la diferencia cae dentro de la dispersión. Con estos datos no hay base para elegir entre ellos. El LSTM necesitó más épocas (12,4 contra 8,8), como en la Sesión 01.
4. **Tabla comparativa contaminada (P4).** `results/comparativa.md` mezcla la Sesión 01 y la 02 y su línea «Seleccionado: cnn_sim» corresponde a la Sesión 01. **No usar esa línea.** Entre las filas `_s02` el desempate por tamaño también favorecería a la CNN, pero con la meta de accuracy rozada.
5. Los datos siguen siendo simulados: nada de esto es evidencia sobre el equipo real.

## 6. Problemas

| Problema | Causa | Solución |
|---|---|---|
| El proceso de entrenamiento del LSTM terminó con código 1 tras guardar las 5 semillas, sin traza | **No determinada.** MLflow funciona en aislamiento y el Transformer corrió bien al repetirlo. | Se relanzó el resto con `python -u` y registrando el código de salida de cada paso. Las corridas LSTM se conservaron (artefactos completos). Si reaparece, investigar. |
| `summarize.py` terminó con `UnicodeEncodeError` | `print` de «≥» con stdout redirigido (cp1252). | Los archivos `results/comparativa.*` se escriben antes del `print`, así que quedaron correctos. Pendiente: forzar UTF-8 en la salida. |
| `.venv` vacío | Las dependencias están en el Python de la Microsoft Store. | Las pruebas y corridas usaron ese `python`. Pendiente: poblar `.venv` o documentarlo. |

## 7. Pendientes

- [ ] Enviar `docs/estandar_datos.md` a Jean y a quien programe el microcontrolador para que lo valide.
- [ ] Modelo de sensor en el simulador (saturación y cuantización a bits): no estaba entre los seams acordados.
- [ ] Corregir P3, P4 y el `Normalizador` en float64.
- [ ] Validar `FIRMAS_AUX` con el equipo; Raspberry (modelo, RAM, AI HAT, fechas); invitar a Jean al repositorio.

## 8. Próxima sesión

Sesión 03: escenario difícil (severidad baja, rpm fuera de rango, ruido), ablación de entradas (vib / aux / ambas), 10 semillas y comparación estadística. Empezar por P4 para que cada escenario tenga su propia tabla.
