"""
Carga, ventaneo, split por grabación y normalización.

Regla TinyOps clave: el split se hace POR GRABACIÓN, nunca por ventana. Si ventanas de una misma
grabación caen en train y en test, la precisión sale inflada (fuga de datos / data leakage).

Para usar datos reales basta con escribir un cargador que devuelva una lista de `Grabacion`
(ver simulate.py) y registrarlo en `cargar_grabaciones`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from simulate import CLASES, Grabacion, generar_grabaciones


def cargar_grabaciones(cfg: dict) -> list[Grabacion]:
    fuente = cfg["fuente"]
    if fuente == "simulado":
        return generar_grabaciones(**cfg.get("simulado", {}))
    if fuente in ("archivos", "csv"):
        return cargar_csv(cfg.get("archivos") or cfg["csv"])
    raise ValueError(f"Fuente de datos desconocida: {fuente}")


def guardar_grabacion(g: Grabacion, carpeta) -> None:
    """Escribe una grabación en el estándar: vib.csv, aux.csv y meta.json (ver docs/estandar_datos.md)."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    t_v = np.arange(g.vib.shape[1]) / g.fs_vib
    t_a = np.arange(g.aux.shape[1]) / g.fs_aux
    np.savetxt(carpeta / "vib.csv", np.column_stack([t_v, g.vib.T]), delimiter=",", fmt="%.9g",
               header="t_s,ax_g,ay_g,az_g", comments="")
    np.savetxt(carpeta / "aux.csv", np.column_stack([t_a, g.aux.T]), delimiter=",", fmt="%.9g",
               header="t_s,temp_c,dp_bar", comments="")
    meta = {**g.meta, "id": g.id, "etiqueta": CLASES[g.etiqueta], "fs_vib": g.fs_vib, "fs_aux": g.fs_aux}
    (carpeta / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def cargar_csv(cfg: dict) -> list[Grabacion]:
    """Carga todas las carpetas de `cfg["ruta"]` escritas en el estándar de datos."""
    grabs = []
    for meta_f in sorted(Path(cfg["ruta"]).glob("*/meta.json")):
        carpeta = meta_f.parent
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        vib = np.loadtxt(carpeta / "vib.csv", delimiter=",", skiprows=1, ndmin=2)[:, 1:].T
        aux = np.loadtxt(carpeta / "aux.csv", delimiter=",", skiprows=1, ndmin=2)[:, 1:].T
        extra = {k: v for k, v in meta.items() if k not in ("id", "etiqueta", "fs_vib", "fs_aux")}
        grabs.append(Grabacion(
            # contiguos en C: el layout de memoria altera la suma en float32 (p. ej. en el Normalizador)
            vib=np.ascontiguousarray(vib, dtype=np.float32), aux=np.ascontiguousarray(aux, dtype=np.float32),
            etiqueta=CLASES.index(meta["etiqueta"]), id=meta["id"],
            fs_vib=float(meta["fs_vib"]), fs_aux=float(meta["fs_aux"]), meta=extra,
        ))
    return grabs


def split_por_grabacion(grabs: list[Grabacion], fracciones=(0.7, 0.15, 0.15), semilla: int = 0):
    """Split estratificado por clase, a nivel de grabación."""
    rng = np.random.default_rng(semilla)
    tr, va, te = [], [], []
    for c in sorted({g.etiqueta for g in grabs}):
        gc = [g for g in grabs if g.etiqueta == c]
        idx = rng.permutation(len(gc))
        n_tr = int(round(fracciones[0] * len(gc)))
        n_va = int(round(fracciones[1] * len(gc)))
        tr += [gc[i] for i in idx[:n_tr]]
        va += [gc[i] for i in idx[n_tr : n_tr + n_va]]
        te += [gc[i] for i in idx[n_tr + n_va :]]
    ids = [set(g.id for g in s) for s in (tr, va, te)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "Fuga: grabación repetida"
    return tr, va, te


def pliegues_por_grabacion(grabs: list[Grabacion], k: int = 5, semilla: int = 0):
    """Validación cruzada estratificada por clase y por GRABACIÓN: devuelve k tuplas (train, val, test).

    Cada grabación es test en exactamente un pliegue; lo que queda se parte en train/val (85/15) por grabación.
    Con pocas grabaciones reales es más fiable que un único split.
    """
    por_clase = {c: [g for g in grabs if g.etiqueta == c] for c in sorted({g.etiqueta for g in grabs})}
    if min(len(v) for v in por_clase.values()) < k:
        raise ValueError(f"k={k} es mayor que las grabaciones de la clase más pequeña ({min(len(v) for v in por_clase.values())})")
    rng = np.random.default_rng(semilla)
    folds = [[] for _ in range(k)]
    for gc in por_clase.values():
        for j, i in enumerate(rng.permutation(len(gc))):
            folds[j % k].append(gc[i])
    pliegues = []
    for f, te in enumerate(folds):
        ids_te = {g.id for g in te}
        tr, va, sobrante = split_por_grabacion([g for g in grabs if g.id not in ids_te], fracciones=(0.85, 0.15, 0.0), semilla=semilla + f)
        pliegues.append((tr + sobrante, va, te))
    return pliegues


def ventanear(grabs: list[Grabacion], largo: int, salto: int, contexto_aux_s: float | None = None, quitar_dc: bool = False):
    """Corta ventanas sincronizadas de vibración y auxiliares.

    Los auxiliares (lentos) se toman como el CONTEXTO que termina donde termina la ventana de vibración:
    `contexto_aux_s` segundos hacia atrás (por defecto, el equivalente en tiempo de la ventana de vibración).
    Si al inicio de la grabación no hay historia suficiente, se rellena con la primera muestra.
    Con `quitar_dc` cada ventana de vibración queda con media cero por eje (un acelerómetro real mide ~1 g de gravedad).

    Devuelve vib (N, 3, largo), aux (N, 2, largo_aux), y (N,), ids (N,)
    """
    V, A, Y, I = [], [], [], []
    for g in grabs:
        ctx_s = contexto_aux_s if contexto_aux_s is not None else largo / g.fs_vib
        largo_aux = max(int(round(ctx_s * g.fs_aux)), 1)
        for ini in range(0, g.vib.shape[1] - largo + 1, salto):
            ultimo = int((ini + largo) / g.fs_vib * g.fs_aux + 1e-9)  # última muestra aux disponible al final de la ventana
            ultimo = min(ultimo, g.aux.shape[1] - 1)
            a = g.aux[:, max(ultimo - largo_aux + 1, 0) : ultimo + 1]
            if a.shape[1] < largo_aux:  # sin historia suficiente al inicio
                a = np.pad(a, ((0, 0), (largo_aux - a.shape[1], 0)), mode="edge")
            v = g.vib[:, ini : ini + largo]
            V.append(v - v.mean(axis=1, keepdims=True) if quitar_dc else v)
            A.append(a)
            Y.append(g.etiqueta)
            I.append(g.id)
    return np.stack(V), np.stack(A), np.array(Y, dtype=np.int64), np.array(I)


class Normalizador:
    """Media/desviación por canal, calculadas SOLO con train (otra fuente común de fuga)."""

    def ajustar(self, vib, aux):
        self.mv = vib.mean(axis=(0, 2), keepdims=True)[0]
        self.sv = vib.std(axis=(0, 2), keepdims=True)[0] + 1e-6
        self.ma = aux.mean(axis=(0, 2), keepdims=True)[0]
        self.sa = aux.std(axis=(0, 2), keepdims=True)[0] + 1e-6
        return self

    def aplicar(self, vib, aux):
        return ((vib - self.mv) / self.sv).astype(np.float32), ((aux - self.ma) / self.sa).astype(np.float32)

    def a_dict(self):
        return {k: getattr(self, k).tolist() for k in ("mv", "sv", "ma", "sa")}


class VentanasDS(Dataset):
    def __init__(self, vib, aux, y, ids=None):
        self.vib, self.aux, self.y = torch.from_numpy(vib), torch.from_numpy(aux), torch.from_numpy(y)
        self.ids = ids  # id de la grabación de cada ventana (para evaluar por grabación)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.vib[i], self.aux[i], self.y[i]


def _rango_rpm(grabs: list[Grabacion]):
    rpm = [g.meta["rpm"] for g in grabs if "rpm" in g.meta]
    return [min(rpm), max(rpm)] if rpm else None


def preparar_grabaciones(cfg: dict, semilla_split: int = 0):
    """Carga y parte las grabaciones en (train, val, test): la primera mitad de `preparar`."""
    d = cfg["datos"]
    grabs = cargar_grabaciones(d)
    if "cv" in d:  # validación cruzada: este run usa el pliegue pedido
        return pliegues_por_grabacion(grabs, d["cv"]["k"], semilla_split)[d["cv"]["pliegue"]]
    if "test" in d:
        # Test fuera de distribución: viene de su propio bloque; train/val se parten solo entre sí.
        tr, va, sobrante = split_por_grabacion(grabs, fracciones=(0.85, 0.15, 0.0), semilla=semilla_split)
        tr += sobrante  # el redondeo puede dejar alguna grabación fuera: se queda en train
        clave = "simulado" if d["fuente"] == "simulado" else ("archivos" if "archivos" in d else "csv")
        te = cargar_grabaciones({"fuente": d["fuente"], clave: d["test"]})
        for g in te:
            g.id = "test_" + g.id  # evita colisión de ids con las grabaciones de train/val
    else:
        tr, va, te = split_por_grabacion(grabs, semilla=semilla_split)
    return tr, va, te


def preparar(cfg: dict, semilla_split: int = 0):
    """Pipeline completo de datos. Devuelve datasets y metadatos."""
    tr, va, te = preparar_grabaciones(cfg, semilla_split)
    w = cfg["ventana"]
    conj = {n: ventanear(s, w["largo"], w["salto"], w.get("contexto_aux_s"), w.get("quitar_dc", False)) for n, s in (("train", tr), ("val", va), ("test", te))}
    norm = Normalizador().ajustar(conj["train"][0], conj["train"][1])
    ds = {}
    for n, (v, a, y, ids) in conj.items():
        v, a = norm.aplicar(v, a)
        ds[n] = VentanasDS(v, a, y, ids)
    info = {
        "clases": CLASES,
        "n_grabaciones": {"train": len(tr), "val": len(va), "test": len(te)},
        "rango_rpm": {n: _rango_rpm(sg) for n, sg in (("train", tr), ("val", va), ("test", te))},
        "n_ventanas": {n: len(d) for n, d in ds.items()},
        "forma_vib": list(ds["train"].vib.shape[1:]),
        "forma_aux": list(ds["train"].aux.shape[1:]),
        "normalizacion": norm.a_dict(),
    }
    return ds, info
