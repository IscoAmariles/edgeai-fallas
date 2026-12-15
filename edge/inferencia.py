"""
Inferencia de punta a punta EN LA RASPBERRY. Solo necesita numpy y onnxruntime (sin torch, sklearn ni yaml):
    pip install numpy onnxruntime

Toma señal CRUDA en el estándar de datos (vib.csv, aux.csv) y hace lo mismo que el pipeline de entrenamiento:
ventaneo -> normalización con los estadísticos de train -> modelo ONNX. Así la latencia que se mide incluye el
preprocesamiento y la predicción es la que se desplegaría de verdad.

Uso:
    python inferencia.py --modelo modelos/cnn_amplio_w1024_seed0 [--precision int8] [--hilos 1]
Para cada grabación de modelos/<m>/muestras/ imprime la clase decidida por voto y la coincidencia con referencia.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def ventanear(vib, aux, fs_vib, fs_aux, largo, salto, contexto_aux_s=None, quitar_dc=False):
    """Mismas ventanas que src/data.py::ventanear. vib (3,N), aux (2,M) -> V (n,3,largo), A (n,2,largo_aux).

    Los auxiliares son el contexto de `contexto_aux_s` segundos que termina donde termina la ventana de vibración
    (si al inicio no hay historia suficiente, se rellena con la primera muestra).
    """
    ctx_s = contexto_aux_s if contexto_aux_s is not None else largo / fs_vib
    largo_aux = max(int(round(ctx_s * fs_aux)), 1)
    V, A = [], []
    for ini in range(0, vib.shape[1] - largo + 1, salto):
        ultimo = min(int((ini + largo) / fs_vib * fs_aux + 1e-9), aux.shape[1] - 1)
        a = aux[:, max(ultimo - largo_aux + 1, 0) : ultimo + 1]
        if a.shape[1] < largo_aux:
            a = np.pad(a, ((0, 0), (largo_aux - a.shape[1], 0)), mode="edge")
        v = vib[:, ini : ini + largo]
        V.append(v - v.mean(axis=1, keepdims=True) if quitar_dc else v)
        A.append(a)
    return np.stack(V), np.stack(A)


def cargar_muestra(carpeta):
    """Lee una grabación en el estándar de datos. Devuelve vib (3,N) y aux (2,M) en float32."""
    carpeta = Path(carpeta)
    vib = np.loadtxt(carpeta / "vib.csv", delimiter=",", skiprows=1, ndmin=2)[:, 1:].T
    aux = np.loadtxt(carpeta / "aux.csv", delimiter=",", skiprows=1, ndmin=2)[:, 1:].T
    return np.ascontiguousarray(vib, dtype=np.float32), np.ascontiguousarray(aux, dtype=np.float32)


class Bundle:
    def __init__(self, carpeta, precision="int8", hilos=1):
        carpeta = Path(carpeta)
        self.cfg = json.loads((carpeta / "edge_config.json").read_text(encoding="utf-8"))
        self.norm = {k: np.array(v) for k, v in json.loads((carpeta / "norm.json").read_text(encoding="utf-8")).items()}
        so = ort.SessionOptions()
        so.intra_op_num_threads = hilos
        self.sesion = ort.InferenceSession(str(carpeta / f"model_{precision}.onnx"), so, providers=["CPUExecutionProvider"])

    def normalizar(self, v, a):
        n = self.norm
        return ((v - n["mv"]) / n["sv"]).astype(np.float32), ((a - n["ma"]) / n["sa"]).astype(np.float32)

    def predecir_ventana(self, v, a):
        """Un solo paso de decisión: ventana cruda (1,3,L) y contexto auxiliar (1,2,La) -> logits (1,clases)."""
        v, a = self.normalizar(v, a)
        return self.sesion.run(None, {"vib": v, "aux": a})[0]

    def predecir_grabacion(self, vib, aux):
        c = self.cfg
        V, A = ventanear(vib, aux, c["fs_vib"], c["fs_aux"], c["largo"], c["salto"], c["contexto_aux_s"], c.get("quitar_dc", False))
        logits = np.concatenate([self.predecir_ventana(V[i : i + 1], A[i : i + 1]) for i in range(len(V))])
        preds = logits.argmax(1)
        return {"logits": logits, "preds": preds, "clase_voto": int(np.bincount(preds).argmax())}


def cargar_bundle(carpeta, precision="int8", hilos=1) -> Bundle:
    return Bundle(carpeta, precision, hilos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, help="carpeta modelos/<experimento>_<seed>")
    ap.add_argument("--precision", default="int8", choices=["fp32", "int8"])
    ap.add_argument("--hilos", type=int, default=1)
    a = ap.parse_args()
    m = Path(a.modelo)
    b = cargar_bundle(m, a.precision, a.hilos)
    ref = json.loads((m / "referencia.json").read_text(encoding="utf-8"))[a.precision]
    salida = {}
    for carpeta in sorted((m / "muestras").iterdir()):
        r = b.predecir_grabacion(*cargar_muestra(carpeta))
        etiqueta = json.loads((carpeta / "meta.json").read_text(encoding="utf-8"))["etiqueta"]
        salida[carpeta.name] = {"etiqueta_real": etiqueta, "clase_decidida": b.cfg["clases"][r["clase_voto"]],
                                "coincide_con_referencia": list(map(int, r["preds"])) == ref[carpeta.name]}
    print(json.dumps(salida, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
