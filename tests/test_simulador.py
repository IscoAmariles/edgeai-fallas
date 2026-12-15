"""Seam 2: el simulador debe producir señales físicamente medibles a la fs del sensor."""
import numpy as np
import pytest

from simulate import CLASES, generar_grabaciones


@pytest.mark.parametrize("fs", [3200.0, 5120.0])
def test_resonancia_de_desgaste_es_medible_y_aparece_donde_se_declara(fs):
    grabs = generar_grabaciones(n_por_clase=5, duracion_s=2.0, fs_vib=fs, rpm_rango=(1800, 1800),
                                sev_rango=(1.0, 1.0), semilla=1)
    desgaste = [g for g in grabs if CLASES[g.etiqueta] == "desgaste"]
    assert desgaste

    for g in desgaste:
        f_res = g.meta["f_res_hz"]
        assert f_res <= 0.8 * fs / 2, "la resonancia debe quedar holgadamente bajo Nyquist"

        espectro = np.abs(np.fft.rfft(g.vib[0]))
        freqs = np.fft.rfftfreq(g.vib.shape[1], d=1 / fs)
        alta = freqs > 400  # fuera de 1x y primeros armónicos
        pico = freqs[alta][np.argmax(espectro[alta])]
        assert abs(pico - f_res) < 250, f"pico en {pico:.0f} Hz, se declaró resonancia a {f_res:.0f} Hz (¿aliasing?)"


def test_ruido_rango_controla_el_ruido_de_base():
    g = [g for g in generar_grabaciones(n_por_clase=3, duracion_s=2.0, ruido_rango=(0.5, 0.5), semilla=2)
         if CLASES[g.etiqueta] == "normal"][0]
    assert 0.45 < g.vib.std() < 0.56  # la señal normal es casi solo ruido


def test_temp_base_rango_permite_deriva_entre_maquinas():
    grabs = [g for g in generar_grabaciones(n_por_clase=30, duracion_s=1.0, temp_base_rango=(20, 80), semilla=3)
             if CLASES[g.etiqueta] == "normal"]
    medias = [g.aux[0].mean() for g in grabs]
    assert max(medias) - min(medias) > 30  # con el rango por defecto (38-50 °C) no pasaría de ~12


# ---- Seam A (Sesión 06): modelo de sensor -------------------------------------------------------------
def _grabs_sensor(sensor, **kw):
    return generar_grabaciones(n_por_clase=2, duracion_s=2.0, fs_vib=3200.0, sev_rango=(1.0, 1.0), sensor=sensor, semilla=7, **kw)


def test_offset_continuo_por_eje_aparece_en_la_media_y_en_meta():
    # gravedad sobre z (~1 g) y pequeños offsets en x e y
    sensor = {"offset_g": [[0.3, 0.3], [-0.2, -0.2], [1.0, 1.0]]}
    for g in _grabs_sensor(sensor):
        np.testing.assert_allclose(g.vib.mean(axis=1), [0.3, -0.2, 1.0], atol=0.05)
        assert g.meta["offset_g"] == [0.3, -0.2, 1.0]


def test_el_acelerometro_satura_en_su_rango():
    # offset de 1.9 g con un rango de ±2 g: la vibración empuja la señal contra el tope
    for g in _grabs_sensor({"rango_g": 2.0, "offset_g": [[1.9, 1.9]] * 3}):
        assert g.vib.max() == 2.0 and g.vib.min() >= -2.0
        assert (g.vib == 2.0).sum() > 0   # realmente se recorta, no solo queda por debajo


def test_la_senal_se_cuantiza_al_paso_del_adc():
    # ±2 g con 8 bits: paso = 4 / 256 = 2**-6 g (exacto en float32)
    paso = 2.0 ** -6
    for g in _grabs_sensor({"rango_g": 2.0, "bits": 8}):
        cuentas = g.vib / paso
        np.testing.assert_array_equal(cuentas, np.round(cuentas))
        assert len(np.unique(g.vib)) < 300   # a lo sumo 256 niveles
