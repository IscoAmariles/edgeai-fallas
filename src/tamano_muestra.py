"""
Tamaño de muestra de test: cuántas GRABACIONES hacen falta para demostrar, con confianza estadística, que la
accuracy verdadera es >= la meta (p. ej. 95 %). La unidad es la grabación, no la ventana: las ventanas de una
misma grabación no son independientes, así que contarlas inflaría la confianza.

Usa el límite inferior exacto de Clopper-Pearson (una cola). Con cero errores basta (1 - confianza)^(1/n) >= meta,
la «regla de los tres»: 59 grabaciones sin ningún error para demostrar 95 % con 95 % de confianza.

Uso:  python src/tamano_muestra.py [--meta 0.95] [--confianza 0.95] [--potencia 0.8]
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.stats import beta, binom


def limite_inferior(aciertos: int, n: int, confianza: float = 0.95) -> float:
    """Límite inferior exacto (Clopper-Pearson, una cola) de la accuracy verdadera dado `aciertos` de `n`."""
    if aciertos <= 0:
        return 0.0
    return float(beta.ppf(1 - confianza, aciertos, n - aciertos + 1))


def _aciertos_minimos(n: int, meta: float, confianza: float):
    """Menor número de aciertos de `n` cuyo límite inferior alcanza la meta (None si ni con n aciertos)."""
    if limite_inferior(n, n, confianza) < meta:
        return None
    lo, hi = 0, n
    while lo < hi:  # el límite crece con los aciertos: búsqueda binaria
        medio = (lo + hi) // 2
        if limite_inferior(medio, n, confianza) >= meta:
            hi = medio
        else:
            lo = medio + 1
    return lo


def n_minimo_para_demostrar(meta: float, p_real: float, confianza: float = 0.95, potencia: float = 0.8, n_max: int = 5000) -> int:
    """Menor n tal que, si la accuracy verdadera es `p_real`, con probabilidad >= `potencia` el límite inferior
    observado alcanza `meta`. Es conservador: la potencia debe cumplirse para ese n y para todos los mayores
    (la potencia exacta de un contraste binomial no es monótona en n)."""
    if p_real <= meta:
        raise ValueError(f"p_real={p_real} no supera la meta {meta}: no se puede demostrar")
    ok = []
    for n in range(1, n_max + 1):
        k = _aciertos_minimos(n, meta, confianza)
        ok.append(k is not None and binom.sf(k - 1, n, p_real) >= potencia)
    if not ok[-1]:
        raise ValueError(f"con n <= {n_max} no se alcanza la potencia {potencia}; sube n_max")
    n = n_max
    while n > 1 and ok[n - 2]:
        n -= 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=float, default=0.95)
    ap.add_argument("--confianza", type=float, default=0.95)
    ap.add_argument("--potencia", type=float, default=0.8)
    ap.add_argument("--clases", type=int, default=4)
    a = ap.parse_args()
    print(f"Grabaciones de test para demostrar accuracy >= {a.meta:.0%} (confianza {a.confianza:.0%}, potencia {a.potencia:.0%})\n")
    print("| Accuracy real del modelo | Grabaciones totales | Por clase (balanceado) | Si se exige la meta en CADA clase: por clase |")
    print("|---|---|---|---|")
    for p in (1.0, 0.99, 0.98, 0.97, 0.96):
        try:
            n = n_minimo_para_demostrar(a.meta, p, a.confianza, a.potencia)
            print(f"| {p:.0%} | {n} | {math.ceil(n / a.clases)} | {n} |")
        except ValueError:
            print(f"| {p:.0%} | > 5000 | — | — |")
    print(f"\nQué se puede afirmar (límite inferior exacto de la accuracy verdadera, confianza {a.confianza:.0%}) según grabaciones de test y errores:\n")
    print("| Grabaciones de test | 0 errores | 1 error | 2 errores | 3 errores |")
    print("|---|---|---|---|---|")
    for n in (20, 40, 60, 80, 120, 200):
        print(f"| {n} | " + " | ".join(f"{limite_inferior(n - e, n, a.confianza):.1%}" for e in range(4)) + " |")


if __name__ == "__main__":
    main()
