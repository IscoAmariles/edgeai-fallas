"""Seam B: ventana.quitar_dc deja cada ventana de vibración con media cero por eje, igual en entrenamiento y en el borde."""
import numpy as np

import data
from empaquetar import empaquetar
from inferencia import cargar_bundle, cargar_muestra, ventanear
from simulate import Grabacion

OFFSET = np.array([[1.0], [-0.5], [0.3]], dtype=np.float32)


def _grabacion():
    rng = np.random.default_rng(1)
    vib = (rng.normal(size=(3, 5000)) * 0.2 + OFFSET).astype(np.float32)
    return Grabacion(vib=vib, aux=rng.normal(size=(2, 50)).astype(np.float32), etiqueta=0, id="x", fs_vib=3200.0, fs_aux=10.0, meta={})


def test_quitar_dc_deja_cada_ventana_con_media_cero_por_eje():
    g = _grabacion()
    con, *_ = data.ventanear([g], 256, 128, 2.0, quitar_dc=True)
    sin, *_ = data.ventanear([g], 256, 128, 2.0)
    np.testing.assert_allclose(con.mean(axis=2), 0.0, atol=1e-5)
    assert abs(sin.mean(axis=2).mean(axis=0)[0] - 1.0) < 0.05   # sin la opción, el offset sigue ahí


def test_el_ventaneo_del_borde_con_quitar_dc_es_identico_al_de_entrenamiento():
    g = _grabacion()
    v_ref, a_ref, _, _ = data.ventanear([g], 256, 128, 2.0, quitar_dc=True)
    v, a = ventanear(g.vib, g.aux, g.fs_vib, g.fs_aux, 256, 128, 2.0, quitar_dc=True)
    np.testing.assert_array_equal(v, v_ref)
    np.testing.assert_array_equal(a, a_ref)


def test_preparar_aplica_quitar_dc_antes_de_normalizar():
    cfg = {"ventana": {"largo": 256, "salto": 128, "contexto_aux_s": 2.0, "quitar_dc": True},
           "datos": {"fuente": "simulado", "simulado": {"n_por_clase": 10, "duracion_s": 3.0, "fs_vib": 3200.0, "semilla": 0,
                                                        "sensor": {"offset_g": [[0.5, 0.5], [-0.5, -0.5], [1.0, 1.0]]}}}}
    ds, info = data.preparar(cfg)
    # la normalización se ajustó sobre datos SIN offset: la media global es ~0 y la ventana normalizada también
    np.testing.assert_allclose(info["normalizacion"]["mv"], 0.0, atol=1e-3)
    np.testing.assert_allclose(ds["train"].vib.numpy().mean(axis=2), 0.0, atol=1e-3)


def _logits(carpeta_modelo, precision, vib, aux):
    return cargar_bundle(carpeta_modelo, precision).predecir_grabacion(vib, aux)["logits"]


def test_con_quitar_dc_las_predicciones_no_dependen_del_offset_de_gravedad(mini_run_dc, mini_run_offset_sin_dc, tmp_path):
    for run, debe_ser_invariante in ((mini_run_dc, True), (mini_run_offset_sin_dc, False)):
        m = empaquetar([run], tmp_path / run.parent.name) / "modelos" / f"{run.parent.name}_seed0"
        muestra = sorted((m / "muestras").iterdir())[0]
        vib, aux = cargar_muestra(muestra)
        base = _logits(m, "fp32", vib, aux)
        desplazada = _logits(m, "fp32", vib + OFFSET, aux)       # el sensor se montó con otra orientación
        diferencia = float(np.abs(base - desplazada).max())
        if debe_ser_invariante:
            assert diferencia < 1e-3, diferencia
        else:
            assert diferencia > 1e-2, diferencia   # sin la opción el offset sí altera la salida: la prueba tiene poder


def test_el_paquete_con_quitar_dc_reproduce_su_referencia(mini_run_dc, tmp_path):
    import json

    m = empaquetar([mini_run_dc], tmp_path / "b") / "modelos" / "mini_dc_seed0"
    assert json.loads((m / "edge_config.json").read_text())["quitar_dc"] is True
    referencia = json.loads((m / "referencia.json").read_text())["fp32"]
    for carpeta in sorted((m / "muestras").iterdir()):
        r = cargar_bundle(m, "fp32").predecir_grabacion(*cargar_muestra(carpeta))
        assert list(r["preds"]) == referencia[carpeta.name]
