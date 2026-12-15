# Bitácora — Sesión 05 · 14 de diciembre de 2026

**Objetivo:** dejar el borde listo para correr en la Raspberry apenas llegue, sin tenerla: inferencia de punta a punta con solo numpy + onnxruntime, adquisición desde el microcontrolador, paquete copiable y benchmark que mida lo que importa. Cierra P3.

## 1. Decisiones

- **TDD con 4 seams acordados:** A inferencia de punta a punta, B protocolo serial, C paquete `edge_bundle`, D medición de memoria y latencia. Pruebas: 40 → **54**.
- Por la decisión del equipo (la elección de modelo la deciden los datos reales), el paquete lleva **los tres modelos** (CNN, LSTM, Transformer), no solo el «seleccionado».
- Los scripts del borde son independientes de `src/` (no importan PyTorch, sklearn, yaml ni scipy) y la referencia se calcula en el PC con el pipeline de entrenamiento: así el borde se valida contra una implementación **distinta**, no contra sí mismo.

## 2. Qué se construyó

| Archivo | Qué hace |
|---|---|
| `src/empaquetar.py` | Crea `edge_bundle/`: por modelo, ONNX FP32/INT8, `norm.json`, `edge_config.json`, grabaciones de test en bruto (`muestras/`) y `referencia.json` (predicciones por ventana del pipeline de entrenamiento). |
| `edge/inferencia.py` | Ventaneo + normalización + ONNX sobre señal cruda en el estándar de datos. Solo numpy + onnxruntime. |
| `edge/adquisicion_serial.py` | Protocolo `V,t_us,ax,ay,az` / `A,t_us,temp,dp` → carpeta en el estándar; descarta y cuenta líneas corruptas; **no rellena huecos** (quedan visibles al validador); emulador del microcontrolador; lector de puerto con pyserial. |
| `edge/benchmark_edge.py` | Reescrito: latencia del modelo y **total por decisión** (normalización + modelo), RSS, temperatura de CPU, y **coincidencia con la referencia**. |
| `src/export.py`, `src/data.py` | Refactors sin cambio de comportamiento: `exportar_run`, `preparar_grabaciones`. |
| `tests/` | 14 pruebas nuevas + fixture `mini_run` (corrida real mínima exportada por el mismo código del pipeline). |

## 3. Verificaciones

- El ventaneo del borde es **idéntico bit a bit** al de entrenamiento en 4 combinaciones de largo/salto/contexto.
- Las predicciones del borde coinciden con la referencia en FP32 e INT8.
- El paquete corre con `torch`, `sklearn`, `yaml`, `scipy`, `mlflow` y `pandas` bloqueados. **Mutación comprobada:** al inyectar `import torch` en `inferencia.py`, la prueba falla; se restauró.
- Dos pruebas nacieron en verde porque el código ya cumplía (el aislamiento de dependencias y el corte por duración); el resto se escribió primero en rojo.
- **Ensayo real** con los tres modelos `*_amplio_w1024` (semilla 0), paquete de 19 MB, torch bloqueado: coincidencia con la referencia = **1,000** en los seis casos (3 modelos × FP32/INT8).
- **Cadena completa** (muestra → emulador que cuantiza a cuentas con 0,0039 g/cuenta → protocolo serial → estándar → borde INT8): 4/4 grabaciones bien clasificadas por cada modelo. Son solo 4 grabaciones: es una verificación de humo, no una métrica.

## 4. Cifras en el PC (NO son las de la tesis)

Latencia total por decisión (mediana, 1 hilo, CPU del portátil x86): CNN INT8 0,33 ms · LSTM INT8 0,17 ms · Transformer INT8 0,20 ms; los FP32 quedan en 0,05 / 0,14 / 0,18 ms. RSS ≈ 75–77 MB en todos, **dominado por el runtime de onnxruntime**, así que no distingue entre modelos. La meta es ≤ 50 ms **en la Raspberry**. En x86 INT8 no acelera (en la CNN es más lento que FP32); en ARM puede ser distinto, por eso hay que medirlo allá.

## 5. Limitaciones

- Ningún componente se ha probado en ARM ni con un puerto serial real: el lector con pyserial no tiene pruebas y el protocolo se validó solo contra el emulador.
- El protocolo y las escalas de los sensores son una propuesta (`docs/estandar_datos.md`); falta que el responsable del microcontrolador los confirme.
- La coincidencia con la referencia usa solo 4 grabaciones por modelo (1 por clase).

## 6. En la Raspberry (cuando llegue)

```bash
# en el PC
python src/empaquetar.py --runs runs/cnn_amplio_w1024/seed0 runs/lstm_amplio_w1024/seed0 runs/transformer_amplio_w1024/seed0 --destino edge_bundle
scp -r edge_bundle pi@<ip>:~/
# en la Raspberry
cd ~/edge_bundle && pip install -r requirements-edge.txt
python benchmark_edge.py --hilos 1 2 4            # latencia, RSS, temperatura y coincidencia con el PC
python inferencia.py --modelo modelos/cnn_amplio_w1024_seed0
```
Registrar modelo de Pi, RAM, SO, versión de Python y de onnxruntime junto a `edge_benchmark.json`.

## 7. Pendientes

- [ ] Medir en la Raspberry y registrar los resultados (si la coincidencia ≠ 1,0, investigar cuantización o hardware antes de usar las cifras).
- [ ] Confirmar el estándar y las escalas con quien programa el microcontrolador; probar `lineas_desde_puerto` con hardware.
- [ ] `Normalizador` en float64; modelo de sensor del simulador; fallas combinadas.
- [ ] Alternativas amigables con el borde para la fase con datos reales (ver bitácora 04).

## 8. Próxima sesión

Con datos reales: `validar_datos.py` → entrenar con `fuente: archivos` → comparar los modelos y decidir (o cambiar de arquitectura) según esos resultados.
