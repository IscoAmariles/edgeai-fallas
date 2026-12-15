"""
Benchmark EN LA RASPBERRY PI de un paquete `edge_bundle/` (ver src/empaquetar.py). Solo necesita numpy y onnxruntime:
    pip install numpy onnxruntime

    python benchmark_edge.py                         # todos los modelos del paquete, INT8 y FP32, 1 hilo
    python benchmark_edge.py --hilos 1 2 4 --n 500

Mide, por modelo, precisión y número de hilos:
  - latencia del modelo solo y latencia TOTAL por decisión (normalización + modelo): la cifra comparable con la meta de 50 ms;
  - memoria residual (RSS) del proceso y temperatura de la CPU (si hay sensor);
  - coincidencia con `referencia.json`: fracción de ventanas en las que la Raspberry predice lo mismo que el pipeline
    de entrenamiento en el PC. Si no es 1.0 hay deriva de preprocesamiento o de cuantización/hardware.
Escribe edge_benchmark.json junto a este script. Estas son las cifras de latencia que van al capítulo de resultados.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from inferencia import cargar_bundle, cargar_muestra, ventanear


def memoria_rss_mb():
    """Memoria residual del proceso en MB (psutil, /proc en Linux/Raspberry, o la API de Windows)."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        pass
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for linea in f:
                if linea.startswith("VmRSS:"):
                    return int(linea.split()[1]) / 1024
    except OSError:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                               "PagefileUsage", "PeakPagefileUsage")]

        k32, ps = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(c)
        if ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return c.WorkingSetSize / 2**20
    except (AttributeError, OSError, ImportError):
        pass
    return None


def temperatura_cpu_c():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


def _est(xs):
    return {"mediana": float(np.median(xs)), "p95": float(np.percentile(xs, 95)), "max": float(np.max(xs))}


def medir_bundle(carpeta_modelo, precision="int8", hilos=1, n_iter=500) -> dict:
    m = Path(carpeta_modelo)
    b = cargar_bundle(m, precision, hilos)
    c = b.cfg
    ref = json.loads((m / "referencia.json").read_text(encoding="utf-8"))[precision]

    ventanas, iguales, total = [], 0, 0
    for carpeta in sorted((m / "muestras").iterdir()):
        vib, aux = cargar_muestra(carpeta)
        pred = list(map(int, b.predecir_grabacion(vib, aux)["preds"]))
        iguales += sum(p == r for p, r in zip(pred, ref[carpeta.name]))
        total += max(len(pred), len(ref[carpeta.name]))
        V, A = ventanear(vib, aux, c["fs_vib"], c["fs_aux"], c["largo"], c["salto"], c["contexto_aux_s"], c.get("quitar_dc", False))
        ventanas += [(V[i : i + 1], A[i : i + 1]) for i in range(len(V))]

    for v, a in ventanas[:10]:  # calentamiento
        b.predecir_ventana(v, a)
    t_modelo, t_total = [], []
    for i in range(n_iter):
        v, a = ventanas[i % len(ventanas)]
        t0 = time.perf_counter()
        vn, an = b.normalizar(v, a)
        t1 = time.perf_counter()
        b.sesion.run(None, {"vib": vn, "aux": an})
        t2 = time.perf_counter()
        t_modelo.append((t2 - t1) * 1000)
        t_total.append((t2 - t0) * 1000)
    return {
        "modelo": m.name, "precision": precision, "hilos": hilos, "n_iter": n_iter,
        "lat_modelo_ms": _est(t_modelo), "lat_total_ms": _est(t_total),
        "memoria_rss_mb": memoria_rss_mb(), "temp_cpu_c": temperatura_cpu_c(),
        "coincidencia_con_referencia": iguales / total,
        "equipo": {"plataforma": platform.platform(), "maquina": platform.machine(), "onnxruntime": ort.__version__},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--hilos", type=int, nargs="+", default=[1])
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    resultados = []
    for m in sorted((Path(a.bundle) / "modelos").iterdir()):
        for prec in ("int8", "fp32"):
            for h in a.hilos:
                r = medir_bundle(m, prec, h, a.n)
                resultados.append(r)
                print(f"{m.name} | {prec} | {h} hilos | total {r['lat_total_ms']['mediana']:.2f} ms (p95 {r['lat_total_ms']['p95']:.2f}) | "
                      f"modelo {r['lat_modelo_ms']['mediana']:.2f} ms | RSS {r['memoria_rss_mb']:.0f} MB | coincide {r['coincidencia_con_referencia']:.3f}")
    (Path(a.bundle) / "edge_benchmark.json").write_text(json.dumps(resultados, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
