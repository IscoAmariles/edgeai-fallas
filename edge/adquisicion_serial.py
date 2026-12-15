"""
Adquisición desde el microcontrolador (protocolo serial) a una grabación en el estándar de datos
(docs/estandar_datos.md). Solo necesita numpy (y pyserial si se lee un puerto real).

Protocolo, una línea de texto por muestra (enteros crudos, tiempo del microcontrolador en microsegundos):
    V,<t_us>,<ax>,<ay>,<az>        vibración, en cuentas del ADC
    A,<t_us>,<temp>,<dp>           temperatura y diferencial de presión, en cuentas
Las líneas que no cumplen el protocolo se DESCARTAN y se cuentan (en un UART real se corrompen líneas).
Las muestras perdidas NO se rellenan: el hueco queda en `t_s` y lo detecta `validar_datos.py`.

Uso con el puerto real:
    python adquisicion_serial.py --puerto COM3 --baudios 921600 --salida datos/g001 --id g001 --etiqueta normal \
        --fs-vib 3200 --fs-aux 10 --duracion-s 12 --g-por-cuenta 0.0039 --temp-c-por-cuenta 0.01 --dp-bar-por-cuenta 0.001
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def emular_flujo(vib, aux, fs_vib, fs_aux, escalas, t0_us=0):
    """Reproduce una grabación como lo haría el microcontrolador (para desarrollar y probar sin hardware)."""
    cv = np.rint(vib / escalas["g_por_cuenta"]).astype(int)
    ca = np.stack([np.rint(aux[0] / escalas["temp_c_por_cuenta"]), np.rint(aux[1] / escalas["dp_bar_por_cuenta"])]).astype(int)
    ev = [(t0_us + int(round(i * 1e6 / fs_vib)), 0, f"V,{t0_us + int(round(i * 1e6 / fs_vib))},{cv[0, i]},{cv[1, i]},{cv[2, i]}")
          for i in range(vib.shape[1])]
    ev += [(t0_us + int(round(i * 1e6 / fs_aux)), 1, f"A,{t0_us + int(round(i * 1e6 / fs_aux))},{ca[0, i]},{ca[1, i]}")
           for i in range(aux.shape[1])]
    for _, _, linea in sorted(ev):
        yield linea


def _parsear(linea):
    """Devuelve ('V'|'A', t_us, valores) o None si la línea no cumple el protocolo."""
    p = linea.strip().split(",")
    try:
        if p[0] == "V" and len(p) == 5:
            return "V", int(p[1]), [int(x) for x in p[2:]]
        if p[0] == "A" and len(p) == 4:
            return "A", int(p[1]), [int(x) for x in p[2:]]
    except ValueError:
        pass
    return None


def grabar_desde_flujo(lineas, carpeta, meta: dict, escalas: dict, duracion_s=None) -> dict:
    """Consume líneas del protocolo y escribe vib.csv, aux.csv y meta.json en `carpeta`. Devuelve un resumen."""
    v, a, descartadas = [], [], 0
    t_ini = None
    for linea in lineas:
        r = _parsear(linea)
        if r is None:
            descartadas += 1
            continue
        tipo, t, vals = r
        t_ini = t if t_ini is None else t_ini
        if duracion_s is not None and (t - t_ini) / 1e6 >= duracion_s:
            break
        (v if tipo == "V" else a).append((t, vals))

    t0 = min(x[0] for x in v + a)  # origen común de tiempos
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    tv = np.array([(t - t0) / 1e6 for t, _ in v])
    ta = np.array([(t - t0) / 1e6 for t, _ in a])
    cv, ca = np.array([x for _, x in v]), np.array([x for _, x in a])
    np.savetxt(carpeta / "vib.csv", np.column_stack([tv, cv * escalas["g_por_cuenta"]]), delimiter=",", fmt="%.9g",
               header="t_s,ax_g,ay_g,az_g", comments="")
    np.savetxt(carpeta / "aux.csv", np.column_stack([ta, ca[:, 0] * escalas["temp_c_por_cuenta"], ca[:, 1] * escalas["dp_bar_por_cuenta"]]),
               delimiter=",", fmt="%.9g", header="t_s,temp_c,dp_bar", comments="")
    (carpeta / "meta.json").write_text(json.dumps({**meta, "sensores": dict(escalas)}, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"n_vib": len(v), "n_aux": len(a), "descartadas": descartadas}


def lineas_desde_puerto(puerto: str, baudios: int):
    """Lee líneas del puerto serial real (requiere `pip install pyserial`). No se prueba sin hardware."""
    import serial

    with serial.Serial(puerto, baudios, timeout=2) as s:
        while True:
            linea = s.readline().decode("ascii", errors="replace")
            if not linea:
                return
            yield linea


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", required=True)
    ap.add_argument("--baudios", type=int, default=921600)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--etiqueta", required=True)
    ap.add_argument("--fs-vib", type=float, required=True)
    ap.add_argument("--fs-aux", type=float, required=True)
    ap.add_argument("--duracion-s", type=float, default=12.0)
    ap.add_argument("--rpm", type=float)
    ap.add_argument("--g-por-cuenta", type=float, required=True)
    ap.add_argument("--temp-c-por-cuenta", type=float, required=True)
    ap.add_argument("--dp-bar-por-cuenta", type=float, required=True)
    a = ap.parse_args()
    escalas = {"g_por_cuenta": a.g_por_cuenta, "temp_c_por_cuenta": a.temp_c_por_cuenta, "dp_bar_por_cuenta": a.dp_bar_por_cuenta}
    meta = {"id": a.id, "etiqueta": a.etiqueta, "fs_vib": a.fs_vib, "fs_aux": a.fs_aux, **({"rpm": a.rpm} if a.rpm else {})}
    print(grabar_desde_flujo(lineas_desde_puerto(a.puerto, a.baudios), a.salida, meta, escalas, a.duracion_s))


if __name__ == "__main__":
    main()
