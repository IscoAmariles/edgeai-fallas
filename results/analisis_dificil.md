## F1 de validación (en distribución) vs. accuracy de test (fuera de distribución) — escenario dificil

| Experimento | F1 val | Accuracy test |
|---|---|---|
| lstm_dificil | 0.990 | 0.708 |
| lstm_dificil_vib | 0.992 | 0.653 |
| lstm_dificil_aux | 0.522 | 0.354 |
| transformer_dificil | 0.992 | 0.771 |
| transformer_dificil_vib | 0.992 | 0.762 |
| transformer_dificil_aux | 0.495 | 0.346 |
| cnn_dificil | 0.992 | 0.540 |
| cnn_dificil_vib | 0.986 | 0.472 |
| cnn_dificil_aux | 0.514 | 0.358 |

## Accuracy por ventana (media de las semillas): por clase y por severidad (solo fallas)

| Modelo | normal | desbalanceo | desalineacion | desgaste | sev baja | sev media | sev alta |
|---|---|---|---|---|---|---|---|
| lstm | 0.760 | 0.942 | 0.597 | 0.532 | 0.588 | 0.726 | 0.806 |
| transformer | 0.655 | 0.948 | 0.893 | 0.588 | 0.811 | 0.703 | 0.901 |
| cnn | 0.653 | 0.494 | 0.212 | 0.803 | 0.266 | 0.681 | 0.687 |

## Matriz de confusión agregada de transformer (filas = real, columnas = predicha; normal, desbalanceo, desalineacion, desgaste)

```
  3997      1    508   1594
     3   5780    169    148
   583      0   5447     70
  2152      0    364   3584
```
