## Robustez por factor — condiciones de dificil, modelos de amplio_w1024 (5 semillas, 40 grabaciones por condición)

Accuracy por ventana / por grabación (voto), media ± desviación entre semillas.

| Condición | lstm | transformer | cnn |
|---|---|---|---|
| base (en distribución) | 0.998 ± 0.000 / 1.000 | 0.999 ± 0.001 / 1.000 | 1.000 ± 0.000 / 1.000 |
| solo rpm | 0.996 ± 0.003 / 1.000 | 0.998 ± 0.001 / 1.000 | 0.995 ± 0.002 / 1.000 |
| solo severidad | 0.962 ± 0.012 / 0.980 | 0.993 ± 0.002 / 1.000 | 0.965 ± 0.014 / 0.975 |
| solo ruido | 0.978 ± 0.003 / 1.000 | 0.980 ± 0.008 / 1.000 | 0.961 ± 0.009 / 0.985 |
| solo temperatura base | 0.998 ± 0.000 / 1.000 | 0.999 ± 0.001 / 1.000 | 1.000 ± 0.000 / 1.000 |
| severidad + ruido | 0.908 ± 0.007 / 0.950 | 0.929 ± 0.006 / 0.975 | 0.902 ± 0.010 / 0.960 |
| las cuatro (test difícil) | 0.830 ± 0.006 / 0.860 | 0.845 ± 0.008 / 0.870 | 0.845 ± 0.011 / 0.890 |
