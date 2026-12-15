"""
Análisis EXPLORATORIO (sin pruebas automáticas) de un escenario con test fuera de distribución:
  1. F1 de validación (en distribución) vs. accuracy de test (fuera de distribución), incluida la ablación.
  2. Accuracy por ventana según clase y según severidad de la grabación.
  3. Matriz de confusión agregada de un modelo.

Uso:  python src/analisis_errores.py --escenario dificil [--matriz transformer]
Requiere runs/<modelo>_<escenario>[_vib|_aux]/seed*/ y configs/<modelo>_<escenario>.yaml (bloque datos.test).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from simulate import CLASES, generar_grabaciones

RAIZ = Path(__file__).resolve().parents[1]
MODELOS = ("lstm", "transformer", "cnn")


def _medias(exp: str):
    ms = [json.loads(p.read_text(encoding="utf-8")) for p in (RAIZ / "runs" / exp).glob("seed*/metrics.json")]
    return (float(np.mean([m["mejor_val_f1"] for m in ms])), float(np.mean([m["test"]["accuracy"] for m in ms]))) if ms else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--escenario", default="dificil")
    ap.add_argument("--matriz", default="transformer", choices=MODELOS)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    print(f"## F1 de validación (en distribución) vs. accuracy de test (fuera de distribución) — escenario {a.escenario}\n")
    print("| Experimento | F1 val | Accuracy test |\n|---|---|---|")
    for m in MODELOS:
        for suf in ("", "_vib", "_aux"):
            r = _medias(f"{m}_{a.escenario}{suf}")
            if r:
                print(f"| {m}_{a.escenario}{suf} | {r[0]:.3f} | {r[1]:.3f} |")

    cfg = yaml.safe_load((RAIZ / "configs" / f"transformer_{a.escenario}.yaml").read_text(encoding="utf-8"))
    sev = {"test_" + g.id: g.meta["severidad"] for g in generar_grabaciones(**cfg["datos"]["test"])}
    tercios = [(0.05, 0.1333), (0.1333, 0.2167), (0.2167, 0.3001)]  # sev_rango del test partido en 3
    print("\n## Accuracy por ventana (media de las semillas): por clase y por severidad (solo fallas)\n")
    print("| Modelo | " + " | ".join(CLASES) + " | sev baja | sev media | sev alta |\n|---|---|---|---|---|---|---|---|")
    cm_pedida = None
    for m in MODELOS:
        ids, y, p = [], [], []
        for f in sorted((RAIZ / "runs" / f"{m}_{a.escenario}").glob("seed*/test_predicciones.npz")):
            d = np.load(f)
            ids += list(d["ids"]); y += list(d["y"]); p += list(d["pred"])
        if not ids:
            continue
        ids, y, p = np.array(ids), np.array(y), np.array(p)
        s, falla = np.array([sev[i] for i in ids]), y > 0
        clase = [(p[y == c] == c).mean() for c in range(4)]
        sevs = [(p[falla & (s >= lo) & (s < hi)] == y[falla & (s >= lo) & (s < hi)]).mean() for lo, hi in tercios]
        print(f"| {m} | " + " | ".join(f"{v:.3f}" for v in clase + sevs) + " |")
        if m == a.matriz:
            cm_pedida = np.zeros((4, 4), int)
            for r, c in zip(y, p):
                cm_pedida[r, c] += 1
    if cm_pedida is not None:
        print(f"\n## Matriz de confusión agregada de {a.matriz} (filas = real, columnas = predicha; {', '.join(CLASES)})\n")
        print("```\n" + "\n".join(" ".join(f"{v:6d}" for v in fila) for fila in cm_pedida) + "\n```")


if __name__ == "__main__":
    main()
