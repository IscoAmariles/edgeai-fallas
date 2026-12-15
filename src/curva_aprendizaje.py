"""
Tabla de la curva de aprendizaje (exploratorio, sin pruebas): accuracy de test frente al número de grabaciones
por clase usadas en train+val, con el test FIJO. Lee runs/<modelo>_curva_n<N>/seed*/metrics.json.

Uso:  python src/curva_aprendizaje.py > results/curva_aprendizaje.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
MODELOS, TAMANOS = ("lstm", "transformer", "cnn"), (5, 10, 20, 40, 60)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("## Curva de aprendizaje (simulación: sensor realista, quitar_dc, distribución amplia)\n")
    print("Accuracy por ventana en un test fijo de 80 grabaciones; media ± desviación de las semillas disponibles.\n")
    print("| Grabaciones por clase | train / val | LSTM | Transformer | CNN-1D |\n|---|---|---|---|---|")
    for n in TAMANOS:
        celdas, partes = [], "—"
        for m in MODELOS:
            carpetas = sorted((RAIZ / "runs" / f"{m}_curva_n{n}").glob("seed*"))
            if not carpetas:
                celdas.append("—")
                continue
            acc = [json.loads((c / "metrics.json").read_text(encoding="utf-8"))["test"]["accuracy"] for c in carpetas]
            info = json.loads((carpetas[0] / "data_info.json").read_text(encoding="utf-8"))["n_grabaciones"]
            partes = f"{info['train']} / {info['val']}"
            celdas.append(f"{np.mean(acc):.3f} ± {np.std(acc):.3f} ({len(acc)} sem.)")
        print(f"| {n} | {partes} | " + " | ".join(celdas) + " |")


if __name__ == "__main__":
    main()
