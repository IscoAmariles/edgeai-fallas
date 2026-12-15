"""Seam 4: validar_datos revisa una carpeta en el estándar y devuelve la lista de problemas encontrados."""
import json

import numpy as np

from data import guardar_grabacion
from simulate import generar_grabaciones
from validar_datos import validar_carpeta


def _carpeta_valida(tmp_path):
    for g in generar_grabaciones(n_por_clase=1, duracion_s=1.0, fs_vib=3200.0, semilla=5):
        guardar_grabacion(g, tmp_path / g.id)
    return tmp_path


def _reescribir_csv(archivo, fn):
    """Aplica fn(matriz) sobre los datos de un CSV del estándar (sin cabecera) y lo reescribe."""
    cab = archivo.read_text().splitlines()[0]
    datos = np.loadtxt(archivo, delimiter=",", skiprows=1)
    np.savetxt(archivo, fn(datos), delimiter=",", fmt="%.9g", header=cab, comments="")


def test_datos_validos_no_reportan_problemas(tmp_path):
    assert validar_carpeta(_carpeta_valida(tmp_path)) == []


def test_detecta_nan_en_vibracion(tmp_path):
    ruta = _carpeta_valida(tmp_path)
    victima = sorted(ruta.iterdir())[0]

    def con_nan(d):
        d[10, 1] = np.nan
        return d

    _reescribir_csv(victima / "vib.csv", con_nan)
    problemas = validar_carpeta(ruta)
    assert len(problemas) == 1
    assert victima.name in problemas[0] and "NaN" in problemas[0]


def test_detecta_huecos_en_el_tiempo(tmp_path):
    ruta = _carpeta_valida(tmp_path)
    victima = sorted(ruta.iterdir())[1]
    _reescribir_csv(victima / "vib.csv", lambda d: np.delete(d, np.arange(1000, 1100), axis=0))
    problemas = validar_carpeta(ruta)
    assert len(problemas) == 1
    assert victima.name in problemas[0] and "hueco" in problemas[0]


def test_detecta_fs_real_distinta_de_la_declarada(tmp_path):
    ruta = _carpeta_valida(tmp_path)
    victima = sorted(ruta.iterdir())[2]
    meta_f = victima / "meta.json"
    meta = json.loads(meta_f.read_text())
    meta["fs_vib"] = 1600.0  # los timestamps siguen siendo de 3200 Hz
    meta_f.write_text(json.dumps(meta))
    problemas = validar_carpeta(ruta)
    assert len(problemas) == 1
    assert victima.name in problemas[0] and "fs_vib" in problemas[0]


def test_detecta_saturacion_del_acelerometro(tmp_path):
    ruta = _carpeta_valida(tmp_path)
    victima = sorted(ruta.iterdir())[3]

    def saturar(d):
        d[500:520, 2] = 16.0  # ay pegado al tope de ±16 g
        return d

    _reescribir_csv(victima / "vib.csv", saturar)
    problemas = validar_carpeta(ruta, rango_g=16.0)
    assert len(problemas) == 1
    assert victima.name in problemas[0] and "saturación" in problemas[0]


def test_detecta_etiqueta_invalida(tmp_path):
    ruta = _carpeta_valida(tmp_path)
    victima = sorted(ruta.iterdir())[0]
    meta_f = victima / "meta.json"
    meta = json.loads(meta_f.read_text())
    meta["etiqueta"] = "cavitacion"  # no es una de las 4 clases
    meta_f.write_text(json.dumps(meta))
    problemas = validar_carpeta(ruta)
    assert len(problemas) == 1
    assert victima.name in problemas[0] and "etiqueta" in problemas[0]
