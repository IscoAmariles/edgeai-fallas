## Curva de aprendizaje (simulación: sensor realista, quitar_dc, distribución amplia)

Accuracy por ventana en un test fijo de 80 grabaciones; media ± desviación de las semillas disponibles.

| Grabaciones por clase | train / val | LSTM | Transformer | CNN-1D |
|---|---|---|---|---|
| 5 | 16 / 4 | 0.813 ± 0.027 (3 sem.) | 0.877 ± 0.015 (3 sem.) | 0.802 ± 0.025 (3 sem.) |
| 10 | 32 / 8 | 0.788 ± 0.021 (3 sem.) | 0.885 ± 0.004 (3 sem.) | 0.788 ± 0.003 (3 sem.) |
| 20 | 68 / 12 | 0.820 ± 0.054 (3 sem.) | 0.958 ± 0.004 (3 sem.) | 0.904 ± 0.012 (3 sem.) |
| 40 | 136 / 24 | 0.876 ± 0.076 (3 sem.) | 0.960 ± 0.004 (3 sem.) | 0.937 ± 0.014 (3 sem.) |
| 60 | 204 / 36 | 0.960 ± 0.007 (3 sem.) | 0.963 ± 0.008 (3 sem.) | 0.971 ± 0.002 (3 sem.) |
