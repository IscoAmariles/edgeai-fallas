"""Seam C: el paquete edge_bundle contiene todo lo que necesita la Raspberry y nada de PyTorch."""
import json

from empaquetar import empaquetar


def test_el_paquete_contiene_modelos_normalizacion_muestras_y_referencia(mini_run, tmp_path):
    destino = empaquetar([mini_run], tmp_path / "edge_bundle")
    m = destino / "modelos" / "mini_seed0"

    for f in ("model_fp32.onnx", "model_int8.onnx", "norm.json", "edge_config.json", "referencia.json"):
        assert (m / f).exists(), f
    assert (destino / "requirements-edge.txt").read_text().split() == ["numpy", "onnxruntime"]

    info = json.loads((mini_run / "data_info.json").read_text(encoding="utf-8"))
    assert json.loads((m / "norm.json").read_text()) == info["normalizacion"]

    cfg = json.loads((m / "edge_config.json").read_text())
    assert (cfg["largo"], cfg["salto"], cfg["contexto_aux_s"]) == (256, 128, 2.0)
    assert (cfg["fs_vib"], cfg["fs_aux"]) == (3200.0, 10.0)
    assert cfg["clases"] == info["clases"]

    muestras = sorted(p.name for p in (m / "muestras").iterdir())
    assert len(muestras) == 4 and all(n.startswith("sim_") for n in muestras)   # 1 por clase, del conjunto de test
    assert sorted(json.loads((m / "referencia.json").read_text())["int8"]) == muestras


def test_el_paquete_se_ejecuta_sin_torch_ni_otras_dependencias_de_entrenamiento(mini_run, tmp_path):
    import subprocess
    import sys

    destino = empaquetar([mini_run], tmp_path / "edge_bundle")
    guion = (
        "import sys, runpy\n"
        "for m in ('torch', 'sklearn', 'yaml', 'scipy', 'mlflow', 'pandas'):\n"
        "    sys.modules[m] = None  # 'import m' falla como en una Raspberry sin esos paquetes\n"
        f"sys.argv = ['inferencia.py', '--modelo', r'{destino / 'modelos' / 'mini_seed0'}', '--precision', 'int8']\n"
        f"runpy.run_path(r'{destino / 'inferencia.py'}', run_name='__main__')\n"
    )
    r = subprocess.run([sys.executable, "-c", guion], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    resultado = json.loads(r.stdout)
    assert len(resultado) == 4 and all(v["coincide_con_referencia"] for v in resultado.values())
