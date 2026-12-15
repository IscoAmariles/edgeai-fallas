"""
Validador del estándar de datos (ver docs/estandar_datos.md). Es lo primero que se corre al recibir datos reales.

Uso:
    python src/validar_datos.py data/raw/<carpeta> [--rango-g 16]
Sale con código 1 si encuentra problemas.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from simulate import CLASES


def _validar_tiempo(nombre: str, archivo: str, t: np.ndarray, fs_declarada: float, campo: str) -> list[str]:
    """Revisa que la marca de tiempo sea regular y coincida con la fs declarada en meta.json."""
    problemas = []
    dt = np.diff(t)
    if len(dt) == 0:
        return [f"{nombre}: {archivo} tiene muy pocas muestras"]
    fs_real = 1.0 / np.median(dt)
    if abs(fs_real - fs_declarada) > 0.02 * fs_declarada:
        problemas.append(f"{nombre}: {campo} declarada {fs_declarada:g} Hz pero los timestamps de {archivo} indican {fs_real:.1f} Hz")
    if dt.max() > 1.5 / fs_real:
        problemas.append(f"{nombre}: hueco en {archivo} de {dt.max() * 1000:.1f} ms en t={t[np.argmax(dt)]:.3f} s")
    return problemas


def _validar_grabacion(carpeta: Path, rango_g: float) -> list[str]:
    nombre = carpeta.name
    meta = json.loads((carpeta / "meta.json").read_text(encoding="utf-8"))
    problemas = []
    vib = np.loadtxt(carpeta / "vib.csv", delimiter=",", skiprows=1, ndmin=2)
    if np.isnan(vib).any():
        problemas.append(f"{nombre}: vib.csv contiene NaN")
    problemas += _validar_tiempo(nombre, "vib.csv", vib[:, 0], float(meta["fs_vib"]), "fs_vib")
    n_sat = int((np.abs(vib[:, 1:]) >= 0.999 * rango_g).sum())
    if n_sat:
        problemas.append(f"{nombre}: saturación del acelerómetro en {n_sat} muestras (|a| >= {rango_g:g} g)")
    if meta.get("etiqueta") not in CLASES:
        problemas.append(f"{nombre}: etiqueta {meta.get('etiqueta')!r} no es una de {CLASES}")
    return problemas


def validar_carpeta(ruta, rango_g: float = 16.0) -> list[str]:
    """Devuelve una lista de problemas (vacía si los datos cumplen el estándar)."""
    problemas = []
    for meta_f in sorted(Path(ruta).glob("*/meta.json")):
        problemas += _validar_grabacion(meta_f.parent, rango_g)
    return problemas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ruta")
    ap.add_argument("--rango-g", type=float, default=16.0)
    a = ap.parse_args()
    problemas = validar_carpeta(a.ruta, a.rango_g)
    for p in problemas:
        print("PROBLEMA:", p)
    print(f"{len(problemas)} problema(s)" if problemas else "Datos válidos")
    sys.exit(1 if problemas else 0)


if __name__ == "__main__":
    main()
