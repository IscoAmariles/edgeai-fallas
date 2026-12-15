# Bitácora — Sesión 04 · 14 de diciembre de 2026

**Objetivo:** entender por qué ningún modelo cumplía el 95 % en el escenario difícil y entrenarlos para cumplir las metas. Todo con datos simulados. (La sesión del borde sin Raspberry pasa a ser la 05.)

## 1. Diagnóstico: qué factor causa la caída

`src/evaluar_robustez.py` (exploratorio, sin pruebas) evalúa modelos ya entrenados cambiando **un factor por vez** respecto a su distribución de entrenamiento. Modelos de la Sesión 03 (entrenados con severidad ≥ 0,2, rpm 1500–3600; 10 semillas; accuracy por ventana), `results/robustez_dificil.md`:

| Condición | LSTM | Transformer | CNN |
|---|---|---|---|
| en distribución | 0,988 | 0,996 | 0,999 |
| solo temperatura base | 0,978 | 0,996 | 0,997 |
| solo ruido | 0,896 | 0,859 | 0,866 |
| solo rpm | 0,896 | 0,890 | 0,805 |
| solo severidad | 0,828 | 0,842 | 0,647 |
| las cuatro | 0,655 | 0,704 | 0,384 |

- La temperatura base no importa (otra evidencia de que no es un atajo).
- El factor dominante es la **severidad baja**, que esos modelos nunca vieron: es **falta de cobertura de entrenamiento**, no un límite demostrado de las arquitecturas.
- El test es muy ruidoso: con otra semilla de simulación, «las cuatro» da 0,704 para el Transformer contra los 0,771 de la Sesión 03. Con 40 grabaciones, diferencias de ±0,07 no son interpretables.

## 2. Experimento: ampliar la cobertura y probar ventanas más largas

**Regla fijada antes de ver resultados** (`configs/regla_ventana.yaml`): por modelo, gana la ventana con mayor F1 de **validación** media (5 semillas); si difieren menos de 0,005, la más corta. El test de la ventana elegida es el titular.

Escenario `amplio`: train/val con 60 grabaciones por clase y test con 20 por clase (80 grabaciones nuevas, otra semilla), todo de la **misma distribución amplia**: rpm 800–4200, severidad 0,05–1,0, ruido 0,03–0,25 g, temperatura base 25–65 °C. Ventanas de 1024, 2048 y 4096 muestras (0,32 / 0,64 / 1,28 s), 3 modelos × 5 semillas = 45 corridas. El test es **en distribución**, no fuera de ella.

| Modelo | Ventana | F1 val | Accuracy test INT8 | Latencia INT8 (ms)* | KB INT8 |
|---|---|---|---|---|---|
| LSTM | **1024** | 0,981 | **0,981 ± 0,003** | 0,18 | 90 |
| LSTM | 2048 | 0,978 | 0,970 ± 0,004 | 0,27 | 90 |
| LSTM | 4096 | 0,930 ± 0,107 | 0,946 ± 0,034 | 0,49 | 90 |
| Transformer | **1024** | 0,987 | **0,984 ± 0,002** | 0,27 | 129 |
| Transformer | 2048 | 0,990 | 0,987 ± 0,009 | 0,39 | 137 |
| Transformer | 4096 | 0,991 | 0,988 ± 0,003 | 0,62 | 153 |
| CNN-1D | **1024** | 0,976 | **0,978 ± 0,001** | 0,24 | 47 |
| CNN-1D | 2048 | 0,976 | 0,986 ± 0,005 | 0,46 | 47 |
| CNN-1D | 4096 | 0,976 | 0,987 ± 0,005 | 0,66 | 47 |

\* CPU del portátil, no la Raspberry.

**La regla elige 1024 para los tres modelos** (las mejoras de las ventanas largas quedan dentro de la tolerancia o no existen; el LSTM empeora y se vuelve inestable a 4096). Con 1024, **los tres cumplen accuracy INT8 ≥ 0,95** con margen ≥ 2,8 puntos. Por el criterio de desempate queda `cnn_amplio_w1024` (47 KB). Mann-Whitney por semilla: CNN vs. Transformer p = 0,011; CNN vs. LSTM p = 0,090; LSTM vs. Transformer p = 0,209 (tres comparaciones, sin corrección). La accuracy por grabación (voto) es 1,00 en los tres.

## 3. Lo que NO se resolvió: el rincón peor

El test amplio promedia sobre todo el rango. En el **rincón peor** (severidad 0,05–0,3 + ruido 0,08–0,25 + rpm 900–1400 a la vez), las mismas grabaciones de la Sesión 03, los modelos de cobertura amplia dan (`results/robustez_amplio_w1024.md`):

| Condición | LSTM | Transformer | CNN |
|---|---|---|---|
| solo severidad / solo ruido / solo rpm | 0,96 / 0,98 / 1,00 | 0,99 / 0,98 / 1,00 | 0,97 / 0,96 / 0,99 |
| severidad + ruido | 0,908 | 0,929 | 0,902 |
| las cuatro | 0,830 | 0,845 | 0,845 |

- Cada factor por separado ya se maneja (≥ 0,96); lo difícil es la **combinación**. En el rincón peor, **no se alcanza el 95 %** (0,83–0,85 por ventana; 0,86–0,89 por grabación).
- Las ventanas largas **no ayudan ahí** (`results/robustez_amplio_w2048.md`, `w4096.md`: 0,81–0,87).
- Los errores restantes son casi todos `normal` ↔ `desgaste` (desgaste incipiente enterrado en ruido). No sé si ese rincón es físicamente separable con esta señal simulada o si hay un límite irreducible.

## 4. Consecuencias para la decisión de modelo

- **La cobertura de entrenamiento pesa más que la arquitectura.** Con cobertura estrecha, la CNN caía a 0,38 en el rincón (Transformer 0,70); con cobertura amplia las tres quedan en 0,83–0,85. El ranking se invierte según los datos de entrenamiento, así que **el modelo «seleccionado» (CNN) es también el más frágil cuando falta cobertura**. Si no se sabe qué cobertura tendrán los datos reales, el Transformer es la opción más prudente; si se sabe que es amplia, la CNN basta y es la más liviana.
- **Hay margen de latencia enorme:** 0,2–0,3 ms en el portátil frente a 50 ms. No se necesita optimizar para latencia salvo que la Raspberry resulte decenas de veces más lenta; hay que medirlo.
- **«Cumplir la meta» aquí significa:** ≥ 95 % sobre una distribución simulada **que yo definí**. No dice nada sobre datos reales. La meta sobre datos reales solo se puede verificar con ellos y midiendo en la Raspberry.

## 5. Problemas

| Problema | Estado |
|---|---|
| **El LSTM sale con código ≠ 0 al terminar** (127). | **Localizado:** ocurre con **CUDA + cuDNN**; con CPU o con cuDNN desactivado sale con 0, y no depende de MLflow ni de la duración. El fallo es al cerrar el proceso: las métricas y los artefactos están completos. **No cambié el código** para no alterar la reproducibilidad de las corridas hechas; opciones: `--device cpu` o desactivar cuDNN para el LSTM. |
| Mis comandos de lectura fallaban con `UnicodeEncodeError` (consola cp1252) | Se evita con `PYTHONIOENCODING=utf-8`. |

## 6. Pendientes

- [x] ~~Decidir si el rincón peor es un requisito~~ **Decidido (usuario, 14-dic-2026):** los escenarios difíciles se usan para **conocer el alcance** de los modelos, no como requisito para aprobarlos. **La decisión de modelo la toman los resultados con datos reales**, y se acepta cambiar a otra arquitectura mientras respete los estándares de edge AI (pequeña, cuantizable a INT8, exportable a ONNX, latencia y memoria holgadas en la Raspberry). No se afina más el rincón peor en simulación.
- [ ] Dejar abiertas arquitecturas alternativas amigables con el borde para la fase con datos reales (p. ej. CNN separable/TCN, GRU, o un clasificador clásico sobre características espectrales) y medir memoria (RSS) además de latencia en la Raspberry.
- [ ] Medir en la Raspberry (la latencia válida y el efecto de INT8 en ARM).
- [ ] Enviar `docs/estandar_datos.md` al responsable del microcontrolador.
- [ ] P3 (preprocesamiento en el benchmark de borde), `Normalizador` en float64, modelo de sensor, fallas combinadas.

## 7. Próxima sesión

Sesión 05: borde sin Raspberry (inferencia de punta a punta con numpy + onnxruntime, adquisición serial con emulador, paquete `edge_bundle/`). Para los experimentos finales, usar `configs/*_amplio_w1024.yaml`.
