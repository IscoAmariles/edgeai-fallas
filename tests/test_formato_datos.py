"""Seam 1: el estándar de datos en disco. guardar_grabacion -> cargar_csv debe ser una ida y vuelta exacta."""
import numpy as np

from data import cargar_csv, guardar_grabacion
from simulate import CLASES, generar_grabaciones


def test_ida_y_vuelta_conserva_senales_etiquetas_y_metadatos(tmp_path):
    originales = generar_grabaciones(n_por_clase=1, duracion_s=1.0, fs_vib=3200.0, semilla=3)
    for g in originales:
        guardar_grabacion(g, tmp_path / g.id)

    cargadas = {g.id: g for g in cargar_csv({"ruta": str(tmp_path)})}

    assert set(cargadas) == {g.id for g in originales}
    for g in originales:
        c = cargadas[g.id]
        np.testing.assert_array_equal(c.vib, g.vib)
        np.testing.assert_array_equal(c.aux, g.aux)
        assert CLASES[c.etiqueta] == CLASES[g.etiqueta]
        assert (c.fs_vib, c.fs_aux) == (g.fs_vib, g.fs_aux)
        assert c.meta["rpm"] == g.meta["rpm"]


def test_preparar_da_lo_mismo_desde_el_simulador_que_desde_archivos(tmp_path):
    """Criterio de la Sesión 02: entrenar con fuente 'archivos' equivale a entrenar con 'simulado'."""
    from data import preparar

    sim = {"n_por_clase": 10, "duracion_s": 3.0, "fs_vib": 3200.0, "semilla": 0}
    for g in generar_grabaciones(**sim):
        guardar_grabacion(g, tmp_path / g.id)
    base = {"ventana": {"largo": 1024, "salto": 512, "contexto_aux_s": 2.0}}

    ds_sim, _ = preparar({**base, "datos": {"fuente": "simulado", "simulado": sim}})
    ds_arc, _ = preparar({**base, "datos": {"fuente": "archivos", "archivos": {"ruta": str(tmp_path)}}})

    for conjunto in ("train", "val", "test"):
        np.testing.assert_array_equal(ds_arc[conjunto].vib.numpy(), ds_sim[conjunto].vib.numpy())
        np.testing.assert_array_equal(ds_arc[conjunto].aux.numpy(), ds_sim[conjunto].aux.numpy())
        np.testing.assert_array_equal(ds_arc[conjunto].y.numpy(), ds_sim[conjunto].y.numpy())
