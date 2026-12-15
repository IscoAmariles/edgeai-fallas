## Robustez por factor — condiciones de dificil, modelos de amplio_w2048 (5 semillas, 40 grabaciones por condición)

Accuracy por ventana / por grabación (voto), media ± desviación entre semillas.

| Condición | lstm | transformer | cnn |
|---|---|---|---|
| base (en distribución) | 0.998 ± 0.001 / 1.000 | 0.995 ± 0.010 / 0.995 | 1.000 ± 0.000 / 1.000 |
| solo rpm | 0.976 ± 0.013 / 0.990 | 0.996 ± 0.008 / 1.000 | 0.993 ± 0.002 / 1.000 |
| solo severidad | 0.934 ± 0.022 / 0.950 | 0.978 ± 0.010 / 0.980 | 0.942 ± 0.023 / 0.945 |
| solo ruido | 0.968 ± 0.005 / 0.995 | 0.982 ± 0.018 / 0.995 | 0.987 ± 0.002 / 1.000 |
| solo temperatura base | 0.998 ± 0.001 / 1.000 | 0.995 ± 0.010 / 0.995 | 1.000 ± 0.000 / 1.000 |
| severidad + ruido | 0.895 ± 0.013 / 0.925 | 0.925 ± 0.016 / 0.960 | 0.922 ± 0.013 / 0.965 |
| las cuatro (test difícil) | 0.812 ± 0.013 / 0.830 | 0.870 ± 0.011 / 0.880 | 0.849 ± 0.009 / 0.850 |
