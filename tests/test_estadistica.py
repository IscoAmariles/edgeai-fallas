"""Seam D: estadística de la comparación (voto por grabación, IC bootstrap, Mann-Whitney)."""
import numpy as np
import pytest

from estadistica import ic_bootstrap, mann_whitney, voto_por_grabacion


def test_voto_por_grabacion_toma_la_clase_mas_votada_de_sus_ventanas():
    ids = np.array(["a", "a", "a", "b", "b", "b", "b"])
    y = np.array([1, 1, 1, 2, 2, 2, 2])
    pred = np.array([1, 1, 0, 2, 0, 0, 2])  # a: gana 1 (2 de 3); b: empate 0/2 -> gana la clase menor (0)
    grab, y_g, pred_g = voto_por_grabacion(ids, y, pred)
    assert list(grab) == ["a", "b"]
    assert list(y_g) == [1, 2]
    assert list(pred_g) == [1, 0]


def test_ic_bootstrap_de_un_valor_constante_es_un_punto():
    assert ic_bootstrap([0.9] * 20, semilla=0) == pytest.approx((0.9, 0.9))


def test_ic_bootstrap_contiene_la_media_y_es_reproducible():
    valores = [1] * 15 + [0] * 5  # media 0.75
    bajo, alto = ic_bootstrap(valores, nivel=0.95, n=5000, semilla=0)
    assert bajo < 0.75 < alto
    assert 0.5 <= bajo and alto <= 0.95  # plausible para n=20
    assert (bajo, alto) == ic_bootstrap(valores, nivel=0.95, n=5000, semilla=0)


def test_mann_whitney_con_muestras_totalmente_separadas_da_el_p_exacto():
    # U = 0: p bilateral exacto = 2 / C(10,5) = 2/252
    assert mann_whitney([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) == pytest.approx(2 / 252)


def test_mann_whitney_con_muestras_identicas_da_p_uno():
    assert mann_whitney([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
