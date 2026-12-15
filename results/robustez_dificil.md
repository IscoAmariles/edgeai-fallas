## Robustez por factor — escenario dificil (10 semillas, 40 grabaciones por condición)

Accuracy por ventana / por grabación (voto), media ± desviación entre semillas.

| Condición | lstm | transformer | cnn |
|---|---|---|---|
| base (en distribución) | 0.988 ± 0.005 / 1.000 | 0.996 ± 0.002 / 1.000 | 0.999 ± 0.002 / 1.000 |
| solo rpm | 0.896 ± 0.025 / 0.900 | 0.890 ± 0.022 / 0.877 | 0.805 ± 0.098 / 0.810 |
| solo severidad | 0.828 ± 0.044 / 0.830 | 0.842 ± 0.032 / 0.850 | 0.647 ± 0.061 / 0.647 |
| solo ruido | 0.896 ± 0.023 / 0.935 | 0.859 ± 0.019 / 0.865 | 0.866 ± 0.023 / 0.868 |
| solo temperatura base | 0.978 ± 0.015 / 0.992 | 0.996 ± 0.002 / 1.000 | 0.997 ± 0.003 / 1.000 |
| severidad + ruido | 0.772 ± 0.035 / 0.830 | 0.788 ± 0.010 / 0.832 | 0.679 ± 0.064 / 0.695 |
| las cuatro (test difícil) | 0.655 ± 0.068 / 0.690 | 0.704 ± 0.011 / 0.743 | 0.384 ± 0.076 / 0.382 |
