| Experimento | Modelo | Semillas | Parámetros | Accuracy FP32 | F1-macro FP32 | Accuracy INT8 | Latencia INT8 (ms) | Tamaño INT8 (KB) | Cumple metas |
|---|---|---|---|---|---|---|---|---|---|
| cnn_sim | cnn | 5 | 36,724 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.15 ± 0.02 | 47 ± 0 | Sí |
| cnn_sim_s02 | cnn | 5 | 36,724 | 0.9534 ± 0.0054 | 0.9530 ± 0.0055 | 0.9533 ± 0.0054 | 0.27 ± 0.01 | 47 ± 0 | Sí |
| lstm_sim | lstm | 5 | 78,324 | 0.9976 ± 0.0018 | 0.9976 ± 0.0018 | 0.9978 ± 0.0018 | 0.12 ± 0.01 | 90 ± 0 | Sí |
| lstm_sim_s02 | lstm | 5 | 78,324 | 0.9867 ± 0.0127 | 0.9867 ± 0.0128 | 0.9867 ± 0.0130 | 0.24 ± 0.04 | 90 ± 0 | Sí |
| transformer_sim | transformer | 5 | 80,884 | 0.9980 ± 0.0017 | 0.9980 ± 0.0017 | 0.9980 ± 0.0017 | 0.19 ± 0.01 | 129 ± 0 | Sí |
| transformer_sim_s02 | transformer | 5 | 80,884 | 0.9895 ± 0.0092 | 0.9895 ± 0.0092 | 0.9895 ± 0.0091 | 0.28 ± 0.05 | 129 ± 0 | Sí |

Criterio: accuracy INT8 ≥ 0.95 y latencia INT8 ≤ 50 ms; desempate por `kb_int8` (menor gana).
**Seleccionado:** cnn_sim

_Nota: latencias medidas en CPU local salvo que se indique; la cifra final se mide en la Raspberry._