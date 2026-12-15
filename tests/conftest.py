import json

import pytest
import torch
import yaml

from data import preparar
from export import exportar_run
from models import ClasificadorFallas

SENSOR_CON_OFFSET = {"offset_g": [[-0.1, 0.1], [-0.1, 0.1], [0.9, 1.1]]}   # gravedad sobre z


def _crear_run(raiz, nombre, quitar_dc=False, sensor=None):
    """Corrida mínima REAL (modelo sin entrenar, exportado por el mismo exportar_run que usa el pipeline)."""
    run = raiz / nombre / "seed0"
    run.mkdir(parents=True)
    simulado = {"n_por_clase": 10, "duracion_s": 3.0, "fs_vib": 3200.0, "fs_aux": 10.0, "semilla": 0}
    if sensor:
        simulado["sensor"] = sensor
    ventana = {"largo": 256, "salto": 128, "contexto_aux_s": 2.0}
    if quitar_dc:
        ventana["quitar_dc"] = True
    cfg = {"nombre": nombre, "escenario": "prueba", "semilla_split": 0,
           "datos": {"fuente": "simulado", "simulado": simulado}, "ventana": ventana,
           "modelo": {"tipo": "cnn", "params": {"d": 16, "parche": 32}}}
    _, info = preparar(cfg)
    torch.manual_seed(0)
    modelo = ClasificadorFallas("cnn", info["forma_vib"], info["forma_aux"], len(info["clases"]), d=16, parche=32)
    torch.save(modelo.state_dict(), run / "model.pt")
    (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run / "data_info.json").write_text(json.dumps(info), encoding="utf-8")
    exportar_run(run)
    return run


@pytest.fixture(scope="session")
def mini_run(tmp_path_factory):
    return _crear_run(tmp_path_factory.mktemp("runs"), "mini")


@pytest.fixture(scope="session")
def mini_run_dc(tmp_path_factory):
    """Igual, pero con offset de gravedad en los datos y `ventana.quitar_dc: true`."""
    return _crear_run(tmp_path_factory.mktemp("runs_dc"), "mini_dc", quitar_dc=True, sensor=SENSOR_CON_OFFSET)


@pytest.fixture(scope="session")
def mini_run_offset_sin_dc(tmp_path_factory):
    """Con offset de gravedad pero SIN quitar_dc (el caso que se quiere evitar)."""
    return _crear_run(tmp_path_factory.mktemp("runs_off"), "mini_off", quitar_dc=False, sensor=SENSOR_CON_OFFSET)
