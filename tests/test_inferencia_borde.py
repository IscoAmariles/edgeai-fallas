"""Seam A: el borde (solo numpy + onnxruntime) reproduce lo que hace el pipeline de entrenamiento."""
import json

import numpy as np
import pytest

import data
from empaquetar import empaquetar
from inferencia import cargar_bundle, cargar_muestra, ventanear
from simulate import Grabacion


@pytest.mark.parametrize("largo,salto,contexto", [(256, 128, 2.0), (512, 100, 1.0), (256, 256, None), (200, 64, 0.5)])
def test_el_ventaneo_del_borde_es_identico_al_de_entrenamiento(largo, salto, contexto):
    rng = np.random.default_rng(0)
    g = Grabacion(vib=rng.normal(size=(3, 5000)).astype(np.float32), aux=rng.normal(size=(2, 50)).astype(np.float32),
                  etiqueta=0, id="x", fs_vib=3200.0, fs_aux=10.0, meta={})
    v_ref, a_ref, _, _ = data.ventanear([g], largo, salto, contexto)
    v, a = ventanear(g.vib, g.aux, g.fs_vib, g.fs_aux, largo, salto, contexto)
    np.testing.assert_array_equal(v, v_ref)
    np.testing.assert_array_equal(a, a_ref)


@pytest.mark.parametrize("precision", ["fp32", "int8"])
def test_las_predicciones_del_borde_coinciden_con_la_referencia_del_pipeline_de_entrenamiento(mini_run, tmp_path, precision):
    m = empaquetar([mini_run], tmp_path / "b") / "modelos" / "mini_seed0"
    referencia = json.loads((m / "referencia.json").read_text())[precision]
    bundle = cargar_bundle(m, precision=precision)

    for carpeta in sorted((m / "muestras").iterdir()):
        vib, aux = cargar_muestra(carpeta)
        resultado = bundle.predecir_grabacion(vib, aux)
        assert list(resultado["preds"]) == referencia[carpeta.name], carpeta.name
