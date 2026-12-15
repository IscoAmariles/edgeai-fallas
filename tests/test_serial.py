"""Seam B: protocolo serial microcontrolador -> grabación en el estándar de datos."""
import numpy as np
import pytest

from adquisicion_serial import emular_flujo, grabar_desde_flujo
from data import cargar_csv
from simulate import CLASES, generar_grabaciones
from validar_datos import validar_carpeta

ESCALAS = {"g_por_cuenta": 0.002, "temp_c_por_cuenta": 0.01, "dp_bar_por_cuenta": 0.001}


@pytest.fixture
def grabacion():
    g = [g for g in generar_grabaciones(n_por_clase=1, duracion_s=2.0, fs_vib=3200.0, semilla=4) if CLASES[g.etiqueta] == "desgaste"][0]
    meta = {"id": g.id, "etiqueta": "desgaste", "fs_vib": g.fs_vib, "fs_aux": g.fs_aux, "rpm": g.meta["rpm"]}
    return g, meta


def test_ida_y_vuelta_por_el_protocolo_conserva_la_senal_dentro_de_la_cuantizacion(grabacion, tmp_path):
    g, meta = grabacion
    res = grabar_desde_flujo(emular_flujo(g.vib, g.aux, g.fs_vib, g.fs_aux, ESCALAS), tmp_path / g.id, meta, ESCALAS)
    assert res["descartadas"] == 0 and res["n_vib"] == g.vib.shape[1] and res["n_aux"] == g.aux.shape[1]

    c = cargar_csv({"ruta": str(tmp_path)})[0]
    assert np.abs(c.vib - g.vib).max() <= ESCALAS["g_por_cuenta"] / 2 + 1e-6
    assert np.abs(c.aux[0] - g.aux[0]).max() <= ESCALAS["temp_c_por_cuenta"] / 2 + 1e-6
    assert np.abs(c.aux[1] - g.aux[1]).max() <= ESCALAS["dp_bar_por_cuenta"] / 2 + 1e-6
    assert CLASES[c.etiqueta] == "desgaste" and c.fs_vib == 3200.0
    assert validar_carpeta(tmp_path) == []   # lo que escribe el borde cumple el estándar


def test_las_lineas_corruptas_se_descartan_y_se_cuentan_sin_romper_la_adquisicion(grabacion, tmp_path):
    g, meta = grabacion
    lineas = list(emular_flujo(g.vib, g.aux, g.fs_vib, g.fs_aux, ESCALAS))
    basura = ["", "###", "V,12,3", "V,abc,1,2,3", "X,1,2,3", "A,5", "V,1,2,3,4,5"]
    for i, b in enumerate(basura):
        lineas.insert(100 + 37 * i, b)
    res = grabar_desde_flujo(iter(lineas), tmp_path / g.id, meta, ESCALAS)
    assert res["descartadas"] == len(basura)
    assert res["n_vib"] == g.vib.shape[1] and res["n_aux"] == g.aux.shape[1]


def test_las_muestras_perdidas_quedan_como_huecos_visibles_para_el_validador(grabacion, tmp_path):
    g, meta = grabacion
    lineas = list(emular_flujo(g.vib, g.aux, g.fs_vib, g.fs_aux, ESCALAS))
    idx_v = [i for i, l in enumerate(lineas) if l.startswith("V,")]
    for i in reversed(idx_v[2000:2050]):   # el microcontrolador pierde 50 muestras seguidas
        del lineas[i]
    res = grabar_desde_flujo(iter(lineas), tmp_path / g.id, meta, ESCALAS)
    assert res["n_vib"] == g.vib.shape[1] - 50
    problemas = validar_carpeta(tmp_path)
    assert len(problemas) == 1 and "hueco" in problemas[0]


def test_duracion_s_corta_la_adquisicion_en_el_tiempo_del_microcontrolador(grabacion, tmp_path):
    g, meta = grabacion
    res = grabar_desde_flujo(emular_flujo(g.vib, g.aux, g.fs_vib, g.fs_aux, ESCALAS), tmp_path / g.id, meta, ESCALAS, duracion_s=1.0)
    assert (res["n_vib"], res["n_aux"]) == (3200, 10)   # 1 s de una grabación de 2 s
