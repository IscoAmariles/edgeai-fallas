"""
Robustez de modelos ya entrenados: evalúa cada modelo en condiciones donde SOLO CAMBIA UN FACTOR respecto
a la distribución de entrenamiento (rpm, severidad, ruido, temperatura base), más combinaciones.
Así se puede atribuir la caída de accuracy del escenario difícil. Exploratorio (sin pruebas automáticas).

Uso:  python src/evaluar_robustez.py --escenario dificil [--semillas 10] > results/robustez_dificil.md
Con --runs-escenario se evalúan los modelos de otro escenario sobre las condiciones de éste.
Requiere runs/<modelo>_<escenario>/seed*/ (model.pt, config.yaml, data_info.json).
Las condiciones usan una semilla de simulación nueva (no la de train ni la del test difícil).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from data import Normalizador, ventanear
from estadistica import voto_por_grabacion
from models import ClasificadorFallas
from simulate import generar_grabaciones

RAIZ = Path(__file__).resolve().parents[1]
MODELOS = ("lstm", "transformer", "cnn")


def cargar(run: Path):
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    info = json.loads((run / "data_info.json").read_text(encoding="utf-8"))
    m = cfg["modelo"]
    modelo = ClasificadorFallas(m["tipo"], info["forma_vib"], info["forma_aux"], len(info["clases"]), **m.get("params", {}))
    modelo.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    norm = Normalizador()
    for k, v in info["normalizacion"].items():
        setattr(norm, k, np.array(v))
    return cfg, modelo.eval(), norm


@torch.no_grad()
def evaluar(modelo, norm, cfg, grabs):
    w = cfg["ventana"]
    v, a, y, ids = ventanear(grabs, w["largo"], w["salto"], w.get("contexto_aux_s"), w.get("quitar_dc", False))
    v, a = norm.aplicar(v, a)
    pred = np.concatenate([modelo(torch.from_numpy(v[i:i + 512]), torch.from_numpy(a[i:i + 512])).argmax(1).numpy()
                           for i in range(0, len(y), 512)])
    _, yg, pg = voto_por_grabacion(ids, y, pred)
    return float((pred == y).mean()), float((yg == pg).mean())


def condiciones(base: dict, cfg_test: dict) -> dict:
    """Cada condición = distribución de train con un (o varios) factor(es) cambiado(s) al valor del test difícil."""
    c = lambda *claves: {k: cfg_test[k] for k in claves}
    return {
        "base (en distribución)": {},
        "solo rpm": c("rpm_rango"),
        "solo severidad": c("sev_rango"),
        "solo ruido": c("ruido_rango"),
        "solo temperatura base": c("temp_base_rango"),
        "severidad + ruido": c("sev_rango", "ruido_rango"),
        "las cuatro (test difícil)": c("rpm_rango", "sev_rango", "ruido_rango", "temp_base_rango"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--escenario", default="dificil")
    ap.add_argument("--semillas", type=int, default=10)
    ap.add_argument("--runs-escenario", help="evaluar los modelos de OTRO escenario (por defecto, el mismo)")
    ap.add_argument("--n-por-clase", type=int, default=10)
    ap.add_argument("--sensor", help='JSON de perfil de sensor: añade la condición "+ sensor" (offset, saturación, cuantización)')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg0 = yaml.safe_load((RAIZ / "configs" / f"transformer_{a.escenario}.yaml").read_text(encoding="utf-8"))
    base = {**cfg0["datos"]["simulado"], "n_por_clase": a.n_por_clase, "semilla": 777}
    conds = condiciones(base, cfg0["datos"]["test"])
    if a.sensor:
        conds["+ sensor realista"] = {"sensor": json.loads(a.sensor)}
    conjuntos = {n: generar_grabaciones(**{**base, **ov}) for n, ov in conds.items()}  # mismas grabaciones para todos los modelos

    print(f"## Robustez por factor — condiciones de {a.escenario}, modelos de {a.runs_escenario or a.escenario} ({a.semillas} semillas, {a.n_por_clase * 4} grabaciones por condición)\n")
    print("Accuracy por ventana / por grabación (voto), media ± desviación entre semillas.\n")
    print("| Condición | " + " | ".join(MODELOS) + " |\n|---|" + "---|" * len(MODELOS))
    tabla = {n: {} for n in conds}
    for m in MODELOS:
        for s in range(a.semillas):
            cfg, modelo, norm = cargar(RAIZ / "runs" / f"{m}_{a.runs_escenario or a.escenario}" / f"seed{s}")
            for n, grabs in conjuntos.items():
                tabla[n].setdefault(m, []).append(evaluar(modelo, norm, cfg, grabs))
    for n in conds:
        celdas = []
        for m in MODELOS:
            x = np.array(tabla[n][m])
            celdas.append(f"{x[:, 0].mean():.3f} ± {x[:, 0].std():.3f} / {x[:, 1].mean():.3f}")
        print(f"| {n} | " + " | ".join(celdas) + " |")


if __name__ == "__main__":
    main()
