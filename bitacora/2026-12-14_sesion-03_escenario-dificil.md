# Bitácora — Sesión 03 · 14 de diciembre de 2026

**Objetivo:** que los modelos se diferencien (la Sesión 01 no pudo), medir robustez fuera de distribución y dar base estadística a la comparación LSTM vs. Transformer. Todo con datos simulados.

## 1. Decisiones

- **TDD con 4 seams acordados:** A resumen por escenario (P4), B test fuera de distribución, C ablación de entradas, D estadística. Pruebas: 18 → **40**.
- El simulador ganó `ruido_rango` y `temp_base_rango` (el escenario difícil los necesita). Se cubrieron con 2 pruebas dentro del seam del simulador ya acordado en la Sesión 02.
- **No se implementaron:** fallas combinadas y `evaluar_robustez` (curvas por severidad, SNR y rpm). No estaban en los seams elegidos.
- `criterio_seleccion.yaml` **no se tocó**.

## 2. Qué se construyó

| Archivo | Cambio |
|---|---|
| `src/estadistica.py` | `voto_por_grabacion`, `ic_bootstrap`, `mann_whitney`. |
| `src/summarize.py` | Reescrito: una sección por `escenario`, criterio y selección dentro de cada una, IC 95 % por grabación, Mann-Whitney por pares, salida UTF-8 (resuelve P4 y el error de cp1252 de la Sesión 02). Opciones `--runs`, `--salida`. |
| `src/models.py` | `entradas = vib | aux | ambas` (ablación). |
| `src/data.py` | Bloque `datos.test` aparte (train/val se parten 85/15 solo entre sí); `info["rango_rpm"]`; las ventanas conservan el id de su grabación. |
| `src/train.py` | Guarda `test_predicciones.npz` (id, y, pred), escribe `escenario` en las métricas, opción `--entradas`. |
| `src/analisis_errores.py` | Análisis exploratorio, sin pruebas: validación vs. test, error por clase y severidad, matriz de confusión. Salida en `results/analisis_dificil.md`. |
| `configs/*_dificil.yaml` | Escenario difícil. Las corridas de sesiones anteriores quedaron etiquetadas `s01_base` y `s02_base` (solo metadatos). |

**Escenario difícil.** Train/val: 30 grabaciones por clase, rpm 1500–3600, severidad 0,2–1,0, ruido 0,03–0,12 g, temperatura base 38–50 °C. **Test fuera de distribución** (10 por clase = 40 grabaciones): rpm 900–1400, severidad 0,05–0,3, ruido 0,08–0,25 g, temperatura base 25–65 °C. Cambian cuatro factores a la vez.

## 3. Resultados (10 semillas; test fuera de distribución; latencias en CPU del portátil)

| Modelo | Accuracy FP32 | Accuracy INT8 | IC 95 % por grabación† | Tamaño INT8 (KB) |
|---|---|---|---|---|
| CNN-1D | 0,540 ± 0,061 | 0,540 ± 0,061 | [0,405, 0,675] | 47 |
| LSTM | 0,708 ± 0,060 | 0,708 ± 0,061 | [0,657, 0,815] | 90 |
| Transformer | 0,771 ± 0,016 | 0,771 ± 0,016 | [0,690, 0,915] | 129 |

† Accuracy por grabación (voto de sus ventanas), promediada entre semillas, con bootstrap sobre las 40 grabaciones. **No es la misma métrica que las columnas de accuracy**, que es por ventana.

Mann-Whitney sobre la accuracy INT8 por semilla: CNN vs. LSTM p = 0,0003; CNN vs. Transformer p = 0,0002; LSTM vs. Transformer p = 0,028.

**Ablación** (3 semillas; F1 de validación en distribución / accuracy de test):

| Entradas | LSTM | Transformer | CNN |
|---|---|---|---|
| ambas (10 semillas) | 0,990 / 0,708 | 0,992 / 0,771 | 0,992 / 0,540 |
| solo vibración | 0,992 / 0,653 | 0,992 / 0,762 | 0,986 / 0,472 |
| solo auxiliares | 0,522 / 0,354 | 0,495 / 0,346 | 0,514 / 0,358 |

**Error por clase (Transformer, matriz agregada):** los errores dominantes son `normal` ↔ `desgaste` (1594 `normal` predichas como `desgaste`; 2152 `desgaste` como `normal`). Detalle de los tres modelos en `results/analisis_dificil.md`.

## 4. Análisis (con cautelas)

1. **El escenario sí separa a los modelos**, a diferencia de la Sesión 01: la accuracy cae de ≥ 0,95 en distribución a 0,54–0,77 fuera de ella.
2. **No sé qué factor causa la caída.** El test cambia rpm, severidad, ruido y temperatura a la vez. Atribuirla a cualquiera sería especulación; hace falta variar un factor por vez (la `evaluar_robustez` pendiente).
3. **Transformer vs. LSTM: indicio débil, no conclusión.** El Transformer promedia más y es mucho más estable (desviación 0,016 contra 0,060). Pero el p = 0,028 compara semillas sobre un único conjunto de test, así que mide variación por inicialización y no generalización a otras grabaciones; los IC por grabación se solapan casi por completo; y son tres comparaciones sin corrección (con Bonferroni el umbral sería 0,017).
4. **La CNN falla distinto:** acierta 0,21 en `desalineacion` y 0,49 en `desbalanceo`. Una hipótesis es que el cambio de rpm mueve las líneas 1x/2x fuera del rango visto en train, pero **no la verifiqué**.
5. **Los auxiliares no son un atajo que explique el 99 %.** Solo con temperatura y dP la F1 de validación es ≈ 0,5 (el azar es 0,25) y con solo vibración se iguala a «ambas» en validación. Fuera de distribución, el Transformer sin auxiliares queda casi igual (0,762 contra 0,771); en LSTM y CNN la diferencia es mayor (0,653 contra 0,708; 0,472 contra 0,540), pero se compara 3 contra 10 semillas y no se puede afirmar que los auxiliares ayuden. Además, la deriva de temperatura del test los perjudica por construcción.
6. **«Ninguno cumple» en el escenario difícil no es un veredicto.** El criterio (≥ 95 %) se definió para el uso previsto, y este escenario es una prueba de estrés deliberada. La selección sigue pendiente de los datos reales y de la medición en la Raspberry.
7. La severidad por tercios es ruidosa (en el Transformer no es monótona: 0,81 / 0,70 / 0,90) porque cada tercio mezcla grabaciones con distinta rpm y ruido.
8. Todo esto es con datos simulados.

## 5. Problemas

| Problema | Estado |
|---|---|
| **El proceso de entrenamiento del LSTM termina con código ≠ 0** (127 en las 3 invocaciones de esta sesión, 1 en la Sesión 02), siempre **después** de guardar todo: 10 de 10 y 3 de 3 corridas tienen métricas, predicciones y registro en MLflow completos. Transformer y CNN salen con 0. | **Causa no determinada.** Un repro mínimo (LSTM/GRU en CUDA y CPU, con y sin cuDNN) sale con 0. Los resultados no se ven afectados, pero los scripts no deben depender del código de salida del LSTM. |
| El IC por grabación y la accuracy por ventana viven en la misma tabla con métricas distintas | Documentado en la nota † de §3. |
| Las corridas de ablación no se exportan a ONNX | Intencional: solo importa la accuracy FP32; por eso su INT8 aparece como «—» y «Cumple metas» como «No». |

## 6. Pendientes

- [ ] Investigar el código de salida del LSTM.
- [ ] `evaluar_robustez`: variar un factor por vez (rpm, severidad, ruido, temperatura) para atribuir la caída.
- [ ] Fallas combinadas (diagnóstico cualitativo).
- [ ] P3 (preprocesamiento en el benchmark de borde) y `Normalizador` en float64.
- [ ] Modelo de sensor del simulador; validar `FIRMAS_AUX`; enviar el estándar de datos al responsable del microcontrolador.

## 7. Próxima sesión

Sesión 04: borde sin Raspberry (inferencia de punta a punta con numpy + onnxruntime, adquisición serial con emulador, paquete `edge_bundle/`). Conviene hacer antes `evaluar_robustez` si se quiere afirmar algo sobre robustez en la tesis.
