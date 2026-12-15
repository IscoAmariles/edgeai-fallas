"""Seam 5: el split se hace por grabación (nunca por ventana), estratificado y reproducible."""
from collections import Counter

import numpy as np

from data import split_por_grabacion
from simulate import Grabacion


def _grabaciones(n_por_clase=20, n_clases=4):
    vacio = np.zeros((3, 1), dtype=np.float32)
    return [Grabacion(vib=vacio, aux=vacio[:2], etiqueta=c, id=f"c{c}_{i:02d}", fs_vib=1.0, fs_aux=1.0, meta={})
            for c in range(n_clases) for i in range(n_por_clase)]


def test_ninguna_grabacion_cae_en_dos_conjuntos():
    tr, va, te = split_por_grabacion(_grabaciones(), semilla=0)
    ids = [{g.id for g in s} for s in (tr, va, te)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(len(i) for i in ids) == 80


def test_cada_conjunto_tiene_todas_las_clases_en_proporcion_70_15_15():
    # 20 grabaciones por clase -> 14 / 3 / 3 por clase
    for conjunto, esperado in zip(split_por_grabacion(_grabaciones(), semilla=0), (14, 3, 3)):
        assert Counter(g.etiqueta for g in conjunto) == {0: esperado, 1: esperado, 2: esperado, 3: esperado}


def test_misma_semilla_mismo_split_y_semilla_distinta_otro_split():
    ids = lambda s: [[g.id for g in c] for c in s]
    a = ids(split_por_grabacion(_grabaciones(), semilla=0))
    assert a == ids(split_por_grabacion(_grabaciones(), semilla=0))
    assert a != ids(split_por_grabacion(_grabaciones(), semilla=1))
