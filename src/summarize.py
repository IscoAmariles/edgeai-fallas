"""
Resume las corridas de runs/ en una tabla por ESCENARIO (media ± desviación por modelo) y aplica el
CRITERIO DE SELECCIÓN definido ANTES de ver resultados (configs/criterio_seleccion.yaml).

Cada escenario (campo `escenario` del config) se resume por separado: nunca se comparan ni se
seleccionan modelos entrenados en escenarios distintos. Si hay `test_predicciones.npz`, agrega el IC 95 %
(bootstrap sobre grabaciones, voto de ventanas); entre modelos del mismo escenario calcula Mann-Whitney
sobre la accuracy INT8 por semilla.

Uso:
    python src/summarize.py [--runs runs] [--salida results]
Salida: <salida>/comparativa.md y comparativa.csv (listas para la tesis).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

from estadistica import ic_bootstrap, mann_whitney, voto_por_grabacion

RAIZ = Path(__file__).resolve().parents[1]


def _ms(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.mean(xs)), float(np.std(xs))) if xs else (np.nan, np.nan)


def _ic_grabacion(carpetas):
    """IC 95 % de la accuracy por grabación (promediada entre semillas), o None si faltan predicciones."""
    aciertos, grabs_ref = [], None
    for c in carpetas:
        f = c / "test_predicciones.npz"
        if not f.exists():
            return None
        d = np.load(f)
        grabs, y_g, p_g = voto_por_grabacion(d["ids"], d["y"], d["pred"])
        if grabs_ref is not None and list(grabs) != list(grabs_ref):
            return None
        grabs_ref = grabs
        aciertos.append((y_g == p_g).astype(float))
    return ic_bootstrap(np.mean(aciertos, axis=0)) if aciertos else None


def resumir(runs_dir, criterio: dict) -> dict:
    """{escenario: {"filas": [...], "seleccionado": nombre|None, "comparaciones": [{"a","b","p"}]}}"""
    porescenario = defaultdict(lambda: defaultdict(list))
    for mf in sorted(Path(runs_dir).glob("*/seed*/metrics.json")):
        m = json.loads(mf.read_text(encoding="utf-8"))
        ex = mf.parent / "export.json"
        e = json.loads(ex.read_text(encoding="utf-8")) if ex.exists() else None
        porescenario[m.get("escenario", "sin_escenario")][m["experimento"]].append((m, e, mf.parent))

    resultado = {}
    for esc, exps in porescenario.items():
        filas, acc8_por_semilla = [], {}
        for nombre, rs in exps.items():
            acc8_lista = [r[1]["int8"]["accuracy"] if r[1] else None for r in rs]
            acc8_por_semilla[nombre] = [a for a in acc8_lista if a is not None]
            acc8, lat8 = _ms(acc8_lista), _ms([r[1]["int8"]["latencia_mediana_ms"] if r[1] else None for r in rs])
            filas.append({
                "experimento": nombre, "modelo": rs[0][0]["modelo"], "n_semillas": len(rs),
                "parametros": rs[0][0]["parametros"],
                "acc": _ms([r[0]["test"]["accuracy"] for r in rs]), "f1": _ms([r[0]["test"]["f1_macro"] for r in rs]),
                "acc_int8": acc8, "lat_int8_ms": lat8,
                "kb_int8": _ms([r[1]["int8"]["tamano_kb"] if r[1] else None for r in rs]),
                "cumple": bool(acc8[0] >= criterio["accuracy_minima"] and lat8[0] <= criterio["latencia_maxima_ms"]),
                "ic_acc_grabacion": _ic_grabacion([r[2] for r in rs]),
            })
        candidatos = sorted([f for f in filas if f["cumple"]], key=lambda f: f[criterio["desempate"]][0])
        comparaciones = [{"a": a, "b": b, "p": mann_whitney(acc8_por_semilla[a], acc8_por_semilla[b])}
                         for a, b in combinations(exps, 2) if len(acc8_por_semilla[a]) > 1 and len(acc8_por_semilla[b]) > 1]
        resultado[esc] = {"filas": filas, "seleccionado": candidatos[0]["experimento"] if candidatos else None,
                          "comparaciones": comparaciones}
    return resultado


def escribir(resultado: dict, salida, criterio: dict) -> str:
    f = lambda t, d=4: f"{t[0]:.{d}f} ± {t[1]:.{d}f}" if not np.isnan(t[0]) else "—"
    ic = lambda t: f"[{t[0]:.3f}, {t[1]:.3f}]" if t else "—"
    md = []
    for esc, r in resultado.items():
        md += [f"## Escenario: {esc}", "",
               "| Experimento | Modelo | Semillas | Parámetros | Accuracy FP32 | F1-macro FP32 | Accuracy INT8 | IC 95 % por grabación | Latencia INT8 (ms) | Tamaño INT8 (KB) | Cumple metas |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in r["filas"]:
            md.append(f"| {x['experimento']} | {x['modelo']} | {x['n_semillas']} | {x['parametros']:,} | {f(x['acc'])} | {f(x['f1'])} | "
                      f"{f(x['acc_int8'])} | {ic(x['ic_acc_grabacion'])} | {f(x['lat_int8_ms'], 2)} | {f(x['kb_int8'], 0)} | {'Sí' if x['cumple'] else 'No'} |")
        md += ["", f"Criterio: accuracy INT8 ≥ {criterio['accuracy_minima']} y latencia INT8 ≤ {criterio['latencia_maxima_ms']} ms; "
                  f"desempate por `{criterio['desempate']}` (menor gana).",
               f"**Seleccionado:** {r['seleccionado'] or 'ninguno cumple aún'}"]
        if r["comparaciones"]:
            md += ["", "Mann-Whitney sobre la accuracy INT8 por semilla (p bilateral):"]
            md += [f"- {c['a']} vs. {c['b']}: p = {c['p']:.4f}" for c in r["comparaciones"]]
        md.append("")
    md.append("_Nota: latencias medidas en CPU local salvo que se indique; la cifra final se mide en la Raspberry._")
    texto = "\n".join(md)

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "comparativa.md").write_text(texto, encoding="utf-8")
    with open(salida / "comparativa.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["escenario", "experimento", "modelo", "semillas", "parametros", "acc_media", "acc_std", "f1_media", "f1_std",
                    "acc_int8_media", "lat_int8_ms_media", "kb_int8_media", "ic_bajo", "ic_alto", "cumple", "seleccionado"])
        for esc, r in resultado.items():
            for x in r["filas"]:
                w.writerow([esc, x["experimento"], x["modelo"], x["n_semillas"], x["parametros"], *x["acc"], *x["f1"],
                            x["acc_int8"][0], x["lat_int8_ms"][0], x["kb_int8"][0], *(x["ic_acc_grabacion"] or ("", "")),
                            x["cumple"], x["experimento"] == r["seleccionado"]])
    return texto


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RAIZ / "runs"))
    ap.add_argument("--salida", default=str(RAIZ / "results"))
    ap.add_argument("--criterio", default=str(RAIZ / "configs" / "criterio_seleccion.yaml"))
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows (cp1252) no tiene "≥" ni "±"
    criterio = yaml.safe_load(Path(a.criterio).read_text(encoding="utf-8"))
    resultado = resumir(a.runs, criterio)
    if not resultado:
        print("No hay corridas en", a.runs, "- ejecuta primero src/train.py")
        return
    print(escribir(resultado, a.salida, criterio))


if __name__ == "__main__":
    main()
