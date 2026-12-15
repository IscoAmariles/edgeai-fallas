"""Seam C: validación cruzada por grabación (con pocas grabaciones reales un solo split es muy ruidoso)."""
from collections import Counter

import numpy as np
import pytest

from data import pliegues_por_grabacion, preparar_grabaciones
from simulate import Grabacion


def _grabaciones(n_por_clase=10, n_clases=4):
    vacio = np.zeros((3, 1), dtype=np.float32)
    return [Grabacion(vib=vacio, aux=vacio[:2], etiqueta=c, id=f"c{c}_{i:02d}", fs_vib=1.0, fs_aux=1.0, meta={})
            for c in range(n_clases) for i in range(n_por_clase)]


def test_cada_grabacion_es_test_exactamente_una_vez():
    pliegues = pliegues_por_grabacion(_grabaciones(), k=5, semilla=0)
    ids_test = [g.id for _, _, te in pliegues for g in te]
    assert len(pliegues) == 5
    assert sorted(ids_test) == sorted(g.id for g in _grabaciones())


def test_en_cada_pliegue_train_val_y_test_no_comparten_grabaciones_y_cubren_todo():
    todas = {g.id for g in _grabaciones()}
    for tr, va, te in pliegues_por_grabacion(_grabaciones(), k=5, semilla=0):
        ids = [{g.id for g in s} for s in (tr, va, te)]
        assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
        assert ids[0] | ids[1] | ids[2] == todas


def test_los_pliegues_estan_estratificados_por_clase():
    for tr, va, te in pliegues_por_grabacion(_grabaciones(n_por_clase=10), k=5, semilla=0):
        assert Counter(g.etiqueta for g in te) == {0: 2, 1: 2, 2: 2, 3: 2}   # 10 por clase / 5 pliegues
        assert all(Counter(g.etiqueta for g in va)[c] >= 1 for c in range(4))  # val nunca queda sin una clase


def test_misma_semilla_mismos_pliegues_y_semilla_distinta_otros():
    ids = lambda p: [[g.id for g in te] for _, _, te in p]
    a = ids(pliegues_por_grabacion(_grabaciones(), k=5, semilla=0))
    assert a == ids(pliegues_por_grabacion(_grabaciones(), k=5, semilla=0))
    assert a != ids(pliegues_por_grabacion(_grabaciones(), k=5, semilla=1))


def test_k_mayor_que_las_grabaciones_de_la_clase_mas_pequena_se_rechaza():
    with pytest.raises(ValueError):
        pliegues_por_grabacion(_grabaciones(n_por_clase=4), k=5, semilla=0)


def test_preparar_grabaciones_usa_el_pliegue_pedido_en_datos_cv():
    def cfg(p):
        return {"datos": {"fuente": "simulado", "cv": {"k": 5, "pliegue": p},
                          "simulado": {"n_por_clase": 10, "duracion_s": 1.0, "fs_vib": 3200.0, "semilla": 0}}}
    tests = [{g.id for g in preparar_grabaciones(cfg(p))[2]} for p in range(5)]
    assert all(len(t) == 8 for t in tests)                 # 40 grabaciones / 5 pliegues
    assert set().union(*tests) == {g.id for g in preparar_grabaciones(cfg(0))[0] + preparar_grabaciones(cfg(0))[1] + preparar_grabaciones(cfg(0))[2]}
    assert sum(len(t) for t in tests) == len(set().union(*tests))   # pliegues de test disjuntos
