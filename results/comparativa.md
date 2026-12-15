## Escenario: dificil

| Experimento | Modelo | Semillas | Parámetros | Accuracy FP32 | F1-macro FP32 | Accuracy INT8 | IC 95 % por grabación | Latencia INT8 (ms) | Tamaño INT8 (KB) | Cumple metas |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn_dificil | cnn | 10 | 36,724 | 0.5404 ± 0.0610 | 0.5195 ± 0.0820 | 0.5398 ± 0.0612 | [0.405, 0.675] | 0.22 ± 0.03 | 47 ± 0 | No |
| lstm_dificil | lstm | 10 | 78,324 | 0.7077 ± 0.0600 | 0.6983 ± 0.0592 | 0.7075 ± 0.0606 | [0.657, 0.815] | 0.20 ± 0.05 | 90 ± 0 | No |
| transformer_dificil | transformer | 10 | 80,884 | 0.7708 ± 0.0163 | 0.7704 ± 0.0174 | 0.7708 ± 0.0162 | [0.690, 0.915] | 0.28 ± 0.06 | 129 ± 0 | No |

Criterio: accuracy INT8 ≥ 0.95 y latencia INT8 ≤ 50 ms; desempate por `kb_int8` (menor gana).
**Seleccionado:** ninguno cumple aún

Mann-Whitney sobre la accuracy INT8 por semilla (p bilateral):
- cnn_dificil vs. lstm_dificil: p = 0.0003
- cnn_dificil vs. transformer_dificil: p = 0.0002
- lstm_dificil vs. transformer_dificil: p = 0.0283

## Escenario: dificil_ablacion

| Experimento | Modelo | Semillas | Parámetros | Accuracy FP32 | F1-macro FP32 | Accuracy INT8 | IC 95 % por grabación | Latencia INT8 (ms) | Tamaño INT8 (KB) | Cumple metas |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn_dificil_aux | cnn | 3 | 36,724 | 0.3575 ± 0.0122 | 0.2800 ± 0.0204 | — | [0.233, 0.508] | — | — | No |
| cnn_dificil_vib | cnn | 3 | 36,724 | 0.4716 ± 0.0473 | 0.4415 ± 0.0694 | — | [0.333, 0.608] | — | — | No |
| lstm_dificil_aux | lstm | 3 | 78,324 | 0.3542 ± 0.0118 | 0.2771 ± 0.0150 | — | [0.217, 0.500] | — | — | No |
| lstm_dificil_vib | lstm | 3 | 78,324 | 0.6531 ± 0.0350 | 0.6400 ± 0.0463 | — | [0.550, 0.792] | — | — | No |
| transformer_dificil_aux | transformer | 3 | 80,884 | 0.3462 ± 0.0174 | 0.2663 ± 0.0179 | — | [0.217, 0.492] | — | — | No |
| transformer_dificil_vib | transformer | 3 | 80,884 | 0.7616 ± 0.0118 | 0.7677 ± 0.0101 | — | [0.692, 0.917] | — | — | No |

Criterio: accuracy INT8 ≥ 0.95 y latencia INT8 ≤ 50 ms; desempate por `kb_int8` (menor gana).
**Seleccionado:** ninguno cumple aún

## Escenario: s01_base

| Experimento | Modelo | Semillas | Parámetros | Accuracy FP32 | F1-macro FP32 | Accuracy INT8 | IC 95 % por grabación | Latencia INT8 (ms) | Tamaño INT8 (KB) | Cumple metas |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn_sim | cnn | 5 | 36,724 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | — | 0.15 ± 0.02 | 47 ± 0 | Sí |
| lstm_sim | lstm | 5 | 78,324 | 0.9976 ± 0.0018 | 0.9976 ± 0.0018 | 0.9978 ± 0.0018 | — | 0.12 ± 0.01 | 90 ± 0 | Sí |
| transformer_sim | transformer | 5 | 80,884 | 0.9980 ± 0.0017 | 0.9980 ± 0.0017 | 0.9980 ± 0.0017 | — | 0.19 ± 0.01 | 129 ± 0 | Sí |

Criterio: accuracy INT8 ≥ 0.95 y latencia INT8 ≤ 50 ms; desempate por `kb_int8` (menor gana).
**Seleccionado:** cnn_sim

Mann-Whitney sobre la accuracy INT8 por semilla (p bilateral):
- cnn_sim vs. lstm_sim: p = 0.0254
- cnn_sim vs. transformer_sim: p = 0.0248
- lstm_sim vs. transformer_sim: p = 0.9150

## Escenario: s02_base

| Experimento | Modelo | Semillas | Parámetros | Accuracy FP32 | F1-macro FP32 | Accuracy INT8 | IC 95 % por grabación | Latencia INT8 (ms) | Tamaño INT8 (KB) | Cumple metas |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn_sim_s02 | cnn | 5 | 36,724 | 0.9534 ± 0.0054 | 0.9530 ± 0.0055 | 0.9533 ± 0.0054 | — | 0.27 ± 0.01 | 47 ± 0 | Sí |
| lstm_sim_s02 | lstm | 5 | 78,324 | 0.9867 ± 0.0127 | 0.9867 ± 0.0128 | 0.9867 ± 0.0130 | — | 0.24 ± 0.04 | 90 ± 0 | Sí |
| transformer_sim_s02 | transformer | 5 | 80,884 | 0.9895 ± 0.0092 | 0.9895 ± 0.0092 | 0.9895 ± 0.0091 | — | 0.28 ± 0.05 | 129 ± 0 | Sí |

Criterio: accuracy INT8 ≥ 0.95 y latencia INT8 ≤ 50 ms; desempate por `kb_int8` (menor gana).
**Seleccionado:** cnn_sim_s02

Mann-Whitney sobre la accuracy INT8 por semilla (p bilateral):
- cnn_sim_s02 vs. lstm_sim_s02: p = 0.0212
- cnn_sim_s02 vs. transformer_sim_s02: p = 0.0119
- lstm_sim_s02 vs. transformer_sim_s02: p = 0.8413

_Nota: latencias medidas en CPU local salvo que se indique; la cifra final se mide en la Raspberry._