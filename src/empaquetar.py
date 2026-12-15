"""
Empaqueta modelos ya exportados (runs/<exp>/seed<k>/ con model_fp32.onnx y model_int8.onnx) en `edge_bundle/`,
la carpeta que se copia a la Raspberry (scp) y funciona con solo numpy + onnxruntime.

Por cada corrida crea modelos/<experimento>_<seed>/:
    model_fp32.onnx, model_int8.onnx
    norm.json         estadísticos de normalización (los de train)
    edge_config.json  fs, largo/salto de ventana, contexto auxiliar, clases
    muestras/<id>/    grabaciones de TEST en bruto (estándar de datos)
    referencia.json   predicciones por ventana calculadas AQUÍ con el pipeline de entrenamiento;
                      en la Raspberry se comparan para detectar deriva de preprocesamiento (principio TinyOps)

Uso:
    python src/empaquetar.py --runs runs/cnn_amplio_w1024/seed0 runs/transformer_amplio_w1024/seed0 --destino edge_bundle
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from data import Normalizador, guardar_grabacion, preparar_grabaciones, ventanear

RAIZ = Path(__file__).resolve().parents[1]
SCRIPTS_EDGE = ("inferencia.py", "adquisicion_serial.py", "benchmark_edge.py")


def _referencia(onnx_path: Path, grabs, norm: Normalizador, w: dict) -> dict:
    """Predicciones por ventana con el pipeline de ENTRENAMIENTO (data.ventanear + Normalizador)."""
    sesion = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ref = {}
    for g in grabs:
        v, a, _, _ = ventanear([g], w["largo"], w["salto"], w.get("contexto_aux_s"), w.get("quitar_dc", False))
        v, a = norm.aplicar(v, a)
        ref[g.id] = [int(sesion.run(None, {"vib": v[i : i + 1], "aux": a[i : i + 1]})[0].argmax()) for i in range(len(v))]
    return ref


def _muestras_de_test(cfg: dict, por_clase: int):
    _, _, te = preparar_grabaciones(cfg, cfg.get("semilla_split", 0))
    elegidas = []
    for c in sorted({g.etiqueta for g in te}):
        elegidas += [g for g in te if g.etiqueta == c][:por_clase]
    return elegidas


def empaquetar(runs, destino, muestras_por_clase: int = 1) -> Path:
    destino = Path(destino)
    (destino / "modelos").mkdir(parents=True, exist_ok=True)
    for run in map(Path, runs):
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        info = json.loads((run / "data_info.json").read_text(encoding="utf-8"))
        m = destino / "modelos" / f"{cfg['nombre']}_{run.name}"
        m.mkdir(parents=True, exist_ok=True)
        for f in ("model_fp32.onnx", "model_int8.onnx"):
            shutil.copy2(run / f, m / f)
        (m / "norm.json").write_text(json.dumps(info["normalizacion"]), encoding="utf-8")

        w = cfg["ventana"]
        grabs = _muestras_de_test(cfg, muestras_por_clase)
        edge_cfg = {
            "nombre": cfg["nombre"], "semilla": run.name, "escenario": cfg.get("escenario"), "modelo": cfg["modelo"]["tipo"],
            "clases": info["clases"], "fs_vib": grabs[0].fs_vib, "fs_aux": grabs[0].fs_aux,
            "largo": w["largo"], "salto": w["salto"], "contexto_aux_s": w.get("contexto_aux_s"),
            "quitar_dc": bool(w.get("quitar_dc", False)),
        }
        (m / "edge_config.json").write_text(json.dumps(edge_cfg, indent=2), encoding="utf-8")

        for g in grabs:
            guardar_grabacion(g, m / "muestras" / g.id)
        norm = Normalizador()
        for k, v in info["normalizacion"].items():
            setattr(norm, k, np.array(v))
        ref = {p: _referencia(m / f"model_{p}.onnx", grabs, norm, w) for p in ("fp32", "int8")}
        (m / "referencia.json").write_text(json.dumps(ref), encoding="utf-8")

    for f in SCRIPTS_EDGE:
        if (RAIZ / "edge" / f).exists():
            shutil.copy2(RAIZ / "edge" / f, destino / f)
    (destino / "requirements-edge.txt").write_text("numpy\nonnxruntime\n", encoding="utf-8")
    return destino


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--destino", default="edge_bundle")
    ap.add_argument("--muestras-por-clase", type=int, default=1)
    a = ap.parse_args()
    print("Paquete en", empaquetar(a.runs, a.destino, a.muestras_por_clase))


if __name__ == "__main__":
    main()
