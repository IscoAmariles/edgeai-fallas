# edgeai-fallas

Clasificación de fallas en maquinaria industrial con modelos de IA desplegados en **Raspberry Pi**.
Trabajo de grado — Maestría en IA y Ciencia de Datos, UAO.
Autores: Francisco Javier Amariles Jurado y Jean Pierre Henriquez Ebratt.

Variables: **vibración triaxial**, **temperatura** y **diferencial de presión**.
Clases: `normal`, `desbalanceo`, `desalineacion`, `desgaste`.

## Metodología: TinyOps (TinyMLOps)

El resultado que vale es **el medido en el dispositivo de borde**, no en el PC. Cada etapa deja un artefacto versionado:

| Etapa | Script | Artefacto |
|---|---|---|
| 1. Datos | `src/simulate.py`, `src/data.py` | grabaciones, splits por grabación, normalización |
| 2. Entrenamiento | `src/train.py` | `model.pt`, `metrics.json` (+ MLflow) |
| 3. Optimización | `src/export.py` | `model_fp32.onnx`, `model_int8.onnx`, caída por cuantización |
| 4. Despliegue y 5. Medición en borde | `edge/benchmark_edge.py` | `edge_benchmark.json` (latencia real en la Raspberry) |
| Comparación | `src/summarize.py` | `results/comparativa.md` (tabla para la tesis) |

## Decisiones de diseño (justificación para la tesis)

1. **Comparación justa LSTM vs. Transformer.** Ambos comparten la misma entrada, el mismo embebido por parches y la misma fusión con temperatura y dP. Solo cambia el codificador de secuencia, con un número de parámetros similar (~80 k). La CNN-1D se incluye como línea base, que es la que prometió el anteproyecto.
2. **Split por grabación, no por ventana**, con semilla fija. Así se evita la fuga de datos y todos los modelos se evalúan sobre las mismas grabaciones.
3. **Normalización calculada solo con train.**
4. **Varias semillas por modelo** (`--seeds 0 1 2 3 4`). Se reporta media ± desviación.
5. **Criterio de selección fijado antes de ver resultados** en `configs/criterio_seleccion.yaml`: accuracy INT8 ≥ 95 %, latencia ≤ 50 ms y, si hay empate, gana el más liviano.
6. **Parches de 32 muestras.** Una ventana de 1024 muestras se convierte en 32 tokens, lo que mantiene acotado el costo de la atención en la CPU de la Raspberry.
7. **Datos simulados = validación** (indicación del tutor). Sirven para verificar el pipeline y que el modelo responde a firmas físicas conocidas. El entrenamiento definitivo se hace con datos reales.

## Uso

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Raspberry: source .venv/bin/activate)
pip install -r requirements.txt

python src/train.py --config configs/lstm.yaml --seeds 0 1 2 3 4
python src/train.py --config configs/transformer.yaml --seeds 0 1 2 3 4
python src/train.py --config configs/cnn.yaml --seeds 0 1 2 3 4

# exportar cada corrida a ONNX FP32/INT8 (PowerShell)
Get-ChildItem runs\*\seed* | ForEach-Object { python src/export.py --run $_.FullName }

python src/summarize.py                                   # -> results/comparativa.md (una sección por escenario)
python src/train.py --config configs/transformer_dificil.yaml --seeds 0 1 2 --entradas vib   # ablación (vib | aux)
python src/analisis_errores.py --escenario dificil > results/analisis_dificil.md
python src/train.py --config configs/cnn_amplio_w1024.yaml --pliegues 5 --pliegue 0   # validación cruzada por grabación (0..4)
python src/evaluar_robustez.py --escenario dificil --runs-escenario amplio_w1024 > results/robustez_amplio_w1024.md   # un factor por vez
python -m pytest                                          # pruebas (formato de datos, simulador, ventaneo, validador, split, ONNX)
mlflow ui --backend-store-uri sqlite:///mlflow.db         # -> http://127.0.0.1:5000
```

## Borde (Raspberry Pi)

El paquete `edge_bundle/` lleva los modelos ONNX, la normalización, grabaciones de ejemplo en bruto y las predicciones de referencia del PC. En la Raspberry solo se necesita `numpy` y `onnxruntime`:

```bash
python src/empaquetar.py --runs runs/cnn_amplio_w1024/seed0 runs/lstm_amplio_w1024/seed0 runs/transformer_amplio_w1024/seed0 --destino edge_bundle
scp -r edge_bundle pi@<ip>:~/                       # luego, en la Raspberry:
cd ~/edge_bundle && pip install -r requirements-edge.txt
python benchmark_edge.py --hilos 1 2 4              # latencia total, RSS, temperatura y coincidencia con el PC
python inferencia.py --modelo modelos/cnn_amplio_w1024_seed0
python adquisicion_serial.py --puerto /dev/ttyUSB0 ...   # microcontrolador -> estándar de datos (ver el docstring)
```
La cifra válida para la tesis es la medida en la Raspberry; si `coincidencia_con_referencia` ≠ 1,0 hay deriva de preprocesamiento o de cuantización.

## Datos: estándar para sensores reales y simulados

`docs/estandar_datos.md` define el formato que debe producir el microcontrolador (vibración, temperatura y dP) y que también usa el simulador:

```bash
python src/simulate.py --exportar data/sim/base --n-por-clase 10   # datos simulados en el estándar
python src/validar_datos.py data/sim/base                          # primer paso al recibir datos reales
```
Plan de captura (cuántas grabaciones, condiciones y protocolo): `docs/plan_captura_datos.md`; cifras con `python src/tamano_muestra.py`.

En el config: `datos: {fuente: archivos, archivos: {ruta: data/sim/base}}`. Hoja de ruta completa en la bitácora.

## Pendientes

- [x] Cargador de datos en el estándar (`cargar_csv`) y validador (`src/validar_datos.py`). Falta confirmar el estándar con Jean y con quien programe el microcontrolador.
- [ ] Validar con el equipo los supuestos de temperatura y dP por clase (`FIRMAS_AUX` en `src/simulate.py`).
- [ ] Medir en la Raspberry (paquete listo, ver bitácora 05): modelo, RAM y si tiene AI HAT.
- [x] Escenario difícil fuera de distribución (`configs/*_dificil.yaml`). Falta `evaluar_robustez` (un factor por vez) y fallas combinadas.
- [x] Offset de gravedad: sin `quitar_dc` los modelos colapsan (≈ 0,4); con `ventana.quitar_dc: true` se recupera casi todo. Usarlo con datos reales (bitácora 06).
- [ ] El proceso de entrenamiento del LSTM sale con código ≠ 0 al cerrar solo con CUDA + cuDNN (con CPU o sin cuDNN sale con 0); las métricas quedan completas. Ver bitácora 04.
- [x] Metas de accuracy alcanzadas en simulación con cobertura amplia (`configs/*_amplio_w1024.yaml`): ≥ 0,978 INT8 en los tres modelos. No se cumplen en el rincón peor (0,83–0,85) y falta medir en la Raspberry.

## Estructura

```
configs/   experimentos (.yaml) y criterio de selección
src/       simulate, data, models, train, export, empaquetar, summarize, estadistica, validar_datos, analisis_errores, evaluar_robustez
tests/     pruebas automáticas (pytest)
docs/      estandar_datos.md (contrato con el microcontrolador), plan_captura_datos.md
edge/      inferencia, adquisición serial y benchmark para la Raspberry Pi
data/      datos reales (NO se suben a git)
results/   tablas y figuras para la tesis
bitacora/  registro por sesión (comandos, resultados, decisiones)
runs/      corridas (ignorado en git)
```
