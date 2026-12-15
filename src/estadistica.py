"""
Estadística de la comparación entre modelos.

- voto_por_grabacion: la unidad de evaluación honesta es la GRABACIÓN (las ventanas de una misma
  grabación no son independientes), así que se decide la clase de cada grabación por voto de sus ventanas.
- ic_bootstrap: intervalo de confianza de la media remuestreando grabaciones.
- mann_whitney: prueba no paramétrica entre dos conjuntos de resultados (p. ej. accuracy por semilla).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import mannwhitneyu


def voto_por_grabacion(ids, y, pred):
    """Devuelve (grabaciones, y_verdadera, y_predicha) con un valor por grabación.

    La clase de una grabación es la más votada por sus ventanas; en empate gana la clase de menor índice.
    """
    ids, y, pred = np.asarray(ids), np.asarray(y), np.asarray(pred)
    grab = np.unique(ids)
    y_g, p_g = [], []
    for g in grab:
        m = ids == g
        y_g.append(int(np.bincount(y[m]).argmax()))
        p_g.append(int(np.bincount(pred[m]).argmax()))
    return grab, np.array(y_g), np.array(p_g)


def ic_bootstrap(valores, nivel: float = 0.95, n: int = 10_000, semilla: int = 0):
    """IC percentil de la media de `valores`, remuestreando con reemplazo."""
    v = np.asarray(valores, dtype=float)
    rng = np.random.default_rng(semilla)
    medias = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    a = (1 - nivel) / 2
    return float(np.quantile(medias, a)), float(np.quantile(medias, 1 - a))


def mann_whitney(a, b) -> float:
    """p-valor bilateral de la prueba U de Mann-Whitney."""
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
