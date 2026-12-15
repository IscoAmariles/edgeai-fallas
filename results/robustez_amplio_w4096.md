## Robustez por factor — condiciones de dificil, modelos de amplio_w4096 (5 semillas, 40 grabaciones por condición)

Accuracy por ventana / por grabación (voto), media ± desviación entre semillas.

| Condición | lstm | transformer | cnn |
|---|---|---|---|
| base (en distribución) | 0.965 ± 0.058 / 0.970 | 0.995 ± 0.004 / 1.000 | 1.000 ± 0.000 / 1.000 |
| solo rpm | 0.915 ± 0.065 / 0.920 | 0.998 ± 0.002 / 1.000 | 0.994 ± 0.007 / 0.990 |
| solo severidad | 0.884 ± 0.070 / 0.870 | 0.956 ± 0.018 / 0.955 | 0.947 ± 0.024 / 0.950 |
| solo ruido | 0.953 ± 0.037 / 0.980 | 0.989 ± 0.006 / 1.000 | 0.986 ± 0.010 / 0.990 |
| solo temperatura base | 0.942 ± 0.104 / 0.945 | 0.995 ± 0.004 / 1.000 | 1.000 ± 0.000 / 1.000 |
| severidad + ruido | 0.869 ± 0.037 / 0.870 | 0.913 ± 0.016 / 0.940 | 0.902 ± 0.022 / 0.915 |
| las cuatro (test difícil) | 0.831 ± 0.032 / 0.850 | 0.852 ± 0.017 / 0.835 | 0.853 ± 0.016 / 0.865 |
