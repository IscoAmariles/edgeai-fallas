# Bitácora — Sesión 07 · 14 de diciembre de 2026

**Objetivo:** dejar por escrito cuánto, en qué condiciones y cómo grabar los datos reales, con cifras de tamaño de muestra, para que el equipo de captura (Jean) sepa qué pedirle al microcontrolador. Entregable: `docs/plan_captura_datos.md`.

## 1. Decisiones

- **TDD con 1 seam acordado:** el cálculo de tamaño de muestra de test (`src/tamano_muestra.py`). Pruebas: 68 → **75** (7 nuevas, escritas primero en rojo, con valores independientes: la regla de los tres, la forma cerrada para cero errores y una simulación Monte Carlo para la potencia).
- Curva de aprendizaje como experimento exploratorio (sin pruebas): 3 modelos × 5 tamaños × 3 semillas = 45 corridas, test fijo.

## 2. Qué se construyó

| Archivo | Qué hace |
|---|---|
| `src/tamano_muestra.py` | Límite inferior exacto de Clopper-Pearson y n mínimo de grabaciones para demostrar una accuracy con confianza y potencia dadas; tablas por línea de comandos. |
| `src/curva_aprendizaje.py` | Tabla accuracy vs. grabaciones por clase (`results/curva_aprendizaje.md`). |
| `configs/*_curva_n{5,10,20,40,60}.yaml` | Sensor realista + `quitar_dc`, test fijo de 80 grabaciones. |
| `docs/plan_captura_datos.md` | Plan: unidad de análisis, tamaños, condiciones a cubrir, independencia, procedimiento, fases, preguntas abiertas para Jean. |

## 3. Resultados

**Test (estadística exacta, grabaciones independientes):** demostrar accuracy ≥ 95 % con 95 % de confianza y 80 % de potencia exige 59 grabaciones si el modelo fuera perfecto, 124 si fuera 99 %, 286 si fuera 98 % y 694 si fuera 97 %. Con 40 grabaciones y cero errores solo se sostiene «≥ 92,8 %»; con 60 y cero errores, 95,1 %; con 120 y 2 errores, 94,8 % (no alcanza).

**Entrenamiento (simulación, accuracy por ventana, 3 semillas):**

| Grabaciones por clase | LSTM | Transformer | CNN-1D |
|---|---|---|---|
| 5 | 0,813 | 0,877 | 0,802 |
| 10 | 0,788 | 0,885 | 0,788 |
| 20 | 0,820 | 0,958 | 0,904 |
| 40 | 0,876 | 0,960 | 0,937 |
| 60 | 0,960 | 0,963 | 0,971 |

## 4. Análisis (con cautelas)

1. **Con ≤ 10 grabaciones por clase ningún modelo se acerca a la meta.** El Transformer llega a ~0,96 con 20 por clase; la CNN y el LSTM necesitan ~60 (y el LSTM es inestable con pocos datos).
2. **Esto es simulación.** Con datos reales, más variabilidad y fallas reales pueden exigir más; la curva debe repetirse con los datos reales.
3. Con 3 semillas y conjuntos no anidados, las diferencias pequeñas entre tamaños (5 vs. 10 por clase) son ruido; con 4–8 grabaciones de validación la parada temprana es poco fiable.
4. **Recomendación del plan:** mínimo 20 por clase de entrenamiento (80 en total) + 60 de test = ~140 grabaciones; objetivo 40–60 por clase + 120 de test = 280–360. El test debe salir de sesiones (idealmente máquinas) distintas a las de entrenamiento.
5. **Pendiente de aclarar con el tutor:** si la meta del 95 % se mide por ventana o por grabación. La estadística del plan es por grabación; la curva, por ventana (más exigente).
6. Las cifras estadísticas asumen grabaciones independientes: si varias son de la misma sesión, la confianza real es menor que la nominal.

## 5. Problemas

| Problema | Estado |
|---|---|
| El entrenamiento del LSTM sale con código 127 (CUDA + cuDNN) en las 15 invocaciones de la curva | Conocido (bitácora 04); las métricas son válidas. |
| `n_minimo_para_demostrar` recorre hasta 5000 tamaños: las pruebas tardan ~10 s | Aceptado; se podría cachear si molesta. |

## 6. Pendientes

- [ ] Enviar `docs/plan_captura_datos.md` y `docs/estandar_datos.md` a Jean y al responsable del microcontrolador; recoger respuestas a las preguntas de la sección 9.
- [ ] Preguntar al tutor si la meta es por ventana o por grabación.
- [ ] Repetir la curva de aprendizaje con datos reales cuando existan.
- [ ] Generador independiente para el sensor del simulador (bitácora 06), línea base clásica y cuantización estática INT8.
