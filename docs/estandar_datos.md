# Estándar de datos de sensores

Contrato entre quien programa el microcontrolador y el pipeline de entrenamiento. Los datos simulados (`python src/simulate.py --exportar ...`) y los reales usan **exactamente** este formato, y se validan con `python src/validar_datos.py <carpeta>`.

## 1. Perfil de referencia de los sensores

Es un perfil de partida: lo que realmente mida el hardware se declara en `meta.json`.

| Variable | Sensor de referencia | Unidad | Frecuencia de muestreo |
|---|---|---|---|
| Vibración triaxial | Acelerómetro MEMS (clase ADXL345 / ADXL355) | g | `fs_vib` = 3200 Hz, rango ±16 g |
| Temperatura | Sensor de temperatura de la máquina | °C | `fs_aux` = 10 Hz |
| Diferencial de presión | Transmisor de presión diferencial | bar | `fs_aux` = 10 Hz (igual que la temperatura) |

Restricciones físicas que el diseño del firmware debe respetar:

- **Nyquist:** con `fs_vib` = 3200 Hz solo se ve información hasta 1600 Hz. La falla de desgaste (impulsos que excitan una resonancia) debe caer bajo ese límite; por eso el simulador la coloca entre 0,4 y 0,8 de Nyquist.
- **Filtro antialias:** el acelerómetro debe tener su filtro pasa-bajos configurado por debajo de `fs_vib / 2`.
- **Temperatura y dP** son lentas. Si el sensor entrega menos de 10 Hz, el microcontrolador repite la última lectura.

## 2. Formato en disco

Una carpeta por grabación (una grabación = máquina en condición fija durante varios segundos). **El split train/val/test se hace por grabación**, así que nunca se mezclan ventanas de una misma carpeta entre conjuntos.

```
<carpeta_datos>/
  <id_grabacion>/
    vib.csv     t_s,ax_g,ay_g,az_g
    aux.csv     t_s,temp_c,dp_bar
    meta.json
```

- `t_s`: segundos desde el inicio de la grabación, muestras equiespaciadas. Una línea de cabecera, separador coma, punto decimal.
- `vib.csv` en **g** y `aux.csv` en **°C** y **bar** (ya convertidos; ver sección 4 para el crudo).
- Una grabación debe durar **≥ 10 s** (el modelo usa ventanas de vibración de ~0,3 s y 2 s de contexto de temperatura/dP).

### meta.json

| Campo | Obligatorio | Descripción |
|---|---|---|
| `id` | sí | Igual al nombre de la carpeta. |
| `etiqueta` | sí | `normal`, `desbalanceo`, `desalineacion` o `desgaste`. |
| `fs_vib`, `fs_aux` | sí | Frecuencias de muestreo declaradas (Hz). Se contrastan con los `t_s` reales. |
| `rpm` | recomendado | Velocidad de giro durante la grabación. |
| `maquina`, `fecha`, `sensores` | recomendado | Equipo, fecha ISO y modelos/posición de sensores. |
| `severidad` | opcional | 0–1 si se conoce (solo se usa para análisis). |

### Offset de gravedad y orientación del sensor

Un acelerómetro MEMS mide también la gravedad: ~1 g sobre el eje vertical, con signo y eje que dependen de cómo se monte. En simulación, sin tratarlo, los modelos colapsan (accuracy ≈ 0,4); quitando la media de cada ventana (`ventana.quitar_dc: true`) se recupera casi todo sin costo medido. Por eso `vib.csv` se entrega **tal como lo mide el sensor** (con su offset) y el pipeline lo quita; en `meta.json` conviene registrar en `sensores` la orientación de montaje y el rango/resolución del acelerómetro.

## 3. Validación

`python src/validar_datos.py <carpeta>` revisa por grabación: NaN, huecos en `t_s` (> 1,5 periodos), `fs` real contra la declarada (tolerancia 2 %), saturación del acelerómetro (|a| ≥ 99,9 % del rango) y etiquetas válidas. Sale con código 1 si encuentra algo.

## 4. Transporte serial (microcontrolador → Raspberry/PC)

Líneas de texto terminadas en `\n`, con enteros crudos y marca de tiempo en microsegundos:

```
V,<t_us>,<ax>,<ay>,<az>        # cuentas del ADC
A,<t_us>,<temp>,<dp>           # cuentas o décimas, según el sensor
```

Los factores de escala (g por cuenta, etc.) van en `meta.json` bajo `sensores`; el script de adquisición (Sesión 04) convierte a las unidades físicas del punto 2.

**Ancho de banda.** Una línea `V` ocupa entre 26 y 34 bytes. A 3200 Hz son **83–109 kB/s ≈ 0,83–1,09 Mbaud** en un UART (10 bits por byte). Un UART a 921 600 baud **no alcanza** en el peor caso. Opciones, de más a menos recomendada: USB-CDC (sin límite de baud); trama binaria (≈ 12 bytes por muestra → 38 kB/s); o bajar `fs_vib` a 1600 Hz con texto. Si se baja `fs_vib`, se revisa la banda de la falla de desgaste.

## 5. Generar datos simulados con este formato

```bash
python src/simulate.py --exportar data/sim/base --n-por-clase 10 --duracion-s 10 --fs-vib 3200
python src/validar_datos.py data/sim/base
```
Entrenar con esos archivos: `datos: {fuente: archivos, archivos: {ruta: data/sim/base}}` en el config.
