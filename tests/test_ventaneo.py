"""Seam 3: ventanear debe dar a los auxiliares (temperatura, dP) suficiente historia por ventana."""
import numpy as np

from data import ventanear
from simulate import Grabacion


def _grabacion_rampa():
    """10 s. vib a 1000 Hz; aux a 10 Hz con temp[i] = i y dp[i] = -i (el valor delata su índice)."""
    n_aux = 100
    return Grabacion(
        vib=np.zeros((3, 10_000), dtype=np.float32),
        aux=np.stack([np.arange(n_aux), -np.arange(n_aux)]).astype(np.float32),
        etiqueta=0, id="rampa", fs_vib=1000.0, fs_aux=10.0, meta={},
    )


def test_contexto_aux_termina_donde_termina_la_ventana_de_vibracion():
    # ventana 39: ini=3900 -> termina en t=4.1 s. Con 2 s de contexto (20 muestras a 10 Hz)
    # las muestras disponibles son los índices 22..41.
    _, aux, _, _ = ventanear([_grabacion_rampa()], largo=200, salto=100, contexto_aux_s=2.0)
    np.testing.assert_array_equal(aux[39, 0], np.arange(22, 42))
    np.testing.assert_array_equal(aux[39, 1], -np.arange(22, 42))


def test_ventanas_iniciales_mantienen_la_forma_rellenando_con_la_primera_muestra():
    _, aux, _, _ = ventanear([_grabacion_rampa()], largo=200, salto=100, contexto_aux_s=2.0)
    assert aux.shape[1:] == (2, 20)
    assert np.isfinite(aux).all()
    # primera ventana termina en t=0.2 s: solo existen los índices 0..2; el resto repite el índice 0
    np.testing.assert_array_equal(aux[0, 0], [0] * 18 + [1, 2])
