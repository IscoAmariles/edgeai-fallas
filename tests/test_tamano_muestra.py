"""Seam: cuántas grabaciones de test hacen falta para DEMOSTRAR una accuracy mínima con confianza estadística."""
import numpy as np
import pytest

from tamano_muestra import limite_inferior, n_minimo_para_demostrar


def test_regla_de_los_tres_59_aciertos_de_59_demuestran_95_pct_y_58_de_58_no():
    # sin errores el límite exacto es (1 - confianza) ** (1 / n): 0.05 ** (1/59) = 0.9505, 0.05 ** (1/58) = 0.9497
    assert limite_inferior(59, 59, confianza=0.95) >= 0.95
    assert limite_inferior(58, 58, confianza=0.95) < 0.95


def test_sin_errores_el_limite_coincide_con_la_forma_cerrada():
    assert limite_inferior(20, 20, confianza=0.95) == pytest.approx(0.8609, abs=1e-4)   # 0.05 ** (1/20)


def test_sin_aciertos_el_limite_es_cero():
    assert limite_inferior(0, 30) == 0.0


def test_el_limite_crece_con_los_aciertos_y_con_el_tamano_y_baja_con_la_confianza():
    assert limite_inferior(45, 50) < limite_inferior(48, 50)
    assert limite_inferior(90, 100) < limite_inferior(900, 1000)            # misma tasa, más datos
    assert limite_inferior(45, 50, confianza=0.99) < limite_inferior(45, 50, confianza=0.90)


def test_si_el_modelo_fuera_perfecto_bastan_59_grabaciones():
    assert n_minimo_para_demostrar(meta=0.95, p_real=1.0, confianza=0.95, potencia=0.8) == 59


def test_n_minimo_alcanza_la_potencia_pedida_segun_una_simulacion_monte_carlo():
    n = n_minimo_para_demostrar(meta=0.95, p_real=0.98, confianza=0.95, potencia=0.8)
    rng = np.random.default_rng(0)
    exitos = rng.binomial(n, 0.98, size=20000)
    potencia = np.mean([limite_inferior(int(k), n) >= 0.95 for k in exitos])
    assert n > 59                          # con errores esperados hacen falta más grabaciones que con un modelo perfecto
    assert potencia >= 0.8 - 0.02          # tolerancia por el error de la simulación


def test_pedir_demostrar_una_meta_que_el_modelo_real_no_supera_es_un_error():
    with pytest.raises(ValueError):
        n_minimo_para_demostrar(meta=0.95, p_real=0.94)
