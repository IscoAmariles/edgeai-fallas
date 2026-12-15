# Bitácora — Sesión 06 · 14 de diciembre de 2026

**Objetivo:** preparar el pipeline para datos reales imperfectos antes de que lleguen: offset de gravedad en el acelerómetro, saturación y cuantización del ADC, y pocas grabaciones (validación cruzada). Todo con datos simulados.

## 1. Decisiones

- **TDD con 3 seams acordados:** A modelo de sensor en el simulador, B quitar componente continua (DC), C validación cruzada por grabación. Pruebas: 54 → **68**; las 14 nuevas se escribieron primero en rojo.
- Experimento acordado: con y sin `quitar_dc` sobre datos con sensor realista, y el caso sin offset.
- **Supuesto mío, exigente a propósito:** offset uniforme en [-1, 1] g en cada eje (orientación de montaje desconocida), ADC de 13 bits y ±16 g (tipo ADXL345). No es un sensor medido.

## 2. Qué se construyó

| Archivo | Cambio |
|---|---|
| `src/simulate.py` | `sensor={offset_g, rango_g, bits}`: offset por eje → saturación → cuantización (paso = 2·rango/2^bits). El offset sorteado queda en `meta["offset_g"]`. |
| `ventana.quitar_dc` | Media cero por eje en cada ventana de vibración. Implementado **igual** en `src/data.py`, `edge/inferencia.py`, `src/empaquetar.py` y `edge/benchmark_edge.py`; el paquete lo registra en `edge_config.json`. |
| `src/data.py`, `src/train.py` | `pliegues_por_grabacion` (estratificada, cada grabación es test una vez), `datos.cv`, `--pliegues K --pliegue i`. |
| `src/evaluar_robustez.py` | Respeta `quitar_dc` y admite `--sensor '<json>'`. |

La prueba de `quitar_dc` tiene poder: con la opción, el offset no cambia los logits (< 1e-3); sin ella sí (> 1e-2).

## 3. Resultados (5 semillas, accuracy INT8 en test; datos de la distribución amplia, ventana 1024)

| Entrenado con… | LSTM | Transformer | CNN |
|---|---|---|---|
| sensor con offset, **sin** `quitar_dc` | 0,446 ± 0,040 | 0,870 ± 0,015 | 0,833 ± 0,011 |
| sensor con offset, **con** `quitar_dc` | 0,960 ± 0,008 | 0,963 ± 0,007 | 0,972 ± 0,004 |
| sin offset, con `quitar_dc` | 0,979 ± 0,002 | 0,987 ± 0,003 | 0,977 ± 0,006 |
| *Sesión 04: sin offset, sin `quitar_dc`* | 0,981 | 0,984 | 0,978 |

**El caso crítico.** Los modelos de la Sesión 04 (entrenados sin offset ni `quitar_dc`) evaluados sobre las mismas grabaciones con sensor realista: **0,38 / 0,40 / 0,40** (LSTM / Transformer / CNN), cerca del azar (0,25). Es decir: si los datos reales traen offset y el entrenamiento no lo previó, **colapsan los tres**.

**Evaluación pareada sobre 40 grabaciones nuevas** (mismas grabaciones para todos los modelos, `results`: no guardada; se reproduce con `evaluar_robustez.py --sensor`):

| Modelo entrenado… | sin sensor | con sensor (offset + sat. + cuant.) |
|---|---|---|
| sin sensor, con `quitar_dc` (LSTM / Transf. / CNN) | 0,978 / 0,988 / 0,965 | 0,981 / 0,991 / 0,950 |
| con sensor, con `quitar_dc` | 0,988 / 0,998 / 0,983 | 0,991 / 0,994 / 0,991 |

## 4. Análisis (con cautelas)

1. **Sin tratar el DC, el offset es devastador**, sobre todo para el LSTM; con `quitar_dc` se recupera casi todo (0,96–0,97). Es un efecto enorme, muy por encima de la variabilidad entre semillas.
2. **`quitar_dc` no cuesta nada cuando no hay offset.** Esta comparación sí es pareada (mismos datos): diferencias de −0,2, +0,3 y −0,05 puntos, dentro de la dispersión entre semillas.
3. **La «brecha» de 1–2,5 puntos entre «con offset y quitar_dc» y «sin offset» NO es atribuible al sensor.** Descubrí que, con la misma semilla, activar el sensor **cambia las grabaciones subyacentes** (el sensor consume números del generador aleatorio: la rpm de una grabación pasó de 2347 a 4133). Las dos pruebas se hicieron sobre grabaciones distintas, y entre conjuntos de test la accuracy varía ±2–3 puntos. La evaluación pareada (arriba) no muestra penalización del sensor: tras quitar el DC, la cuantización de 13 bits (paso 3,9 mg) cambia la señal en ~1,7 mg rms, frente a un ruido de vibración de ≥ 30 mg.
4. **La saturación no se ejerció:** el máximo simulado es 2,4 g contra un rango de 16 g. Con fallas reales severas o un rango menor podría aparecer recorte, y eso no está probado.
5. **Conclusión práctica:** para datos reales conviene `ventana.quitar_dc: true` (no tiene costo medido y protege del colapso). Se refuerza que el estándar de datos pida registrar la orientación y la escala del sensor.
6. **Validación cruzada:** la conexión `--pliegues` se verificó con una corrida real de 1 época (pliegue 2 de 5: 164/28/48 grabaciones, 240 en total); esa accuracy (0,90) es solo humo, no un resultado.
7. Todo con datos simulados y un offset supuesto.

## 5. Problemas y pendientes

| Asunto | Estado |
|---|---|
| El sensor no debería alterar las grabaciones subyacentes: hay que sortear sus defectos con un generador aleatorio **independiente** para poder hacer comparaciones pareadas. | **Pendiente.** Cambiarlo altera las grabaciones de estas corridas, así que habría que repetir el experimento para reproducirlo; por eso no lo toqué. |
| El entrenamiento del LSTM sale con código 127 (CUDA + cuDNN) | Conocido (bitácora 04); las métricas son válidas. |
| Tests de `--pliegues` | Sin prueba automática; verificado con una corrida real. |

- [ ] Generador independiente para el sensor y repetir el experimento pareado.
- [ ] Usar validación cruzada con los datos reales cuando haya pocas grabaciones.
- [ ] Probar saturación real (señales cerca del rango) y deriva lenta del offset.
- [ ] Medir en la Raspberry; confirmar el estándar con quien programa el microcontrolador.

## 6. Próxima sesión

Con datos reales (o sin ellos): línea base clásica (características espectrales) y alternativas amigables con el borde; plan de captura con tamaños de muestra. Para datos reales: `validar_datos.py` → `quitar_dc: true` → validación cruzada por grabación.
