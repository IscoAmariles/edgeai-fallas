import json

import pytest
import torch
import yaml

from data import preparar
from export import exportar_run
from models import ClasificadorFallas


@pytest.fixture(scope="session")
def mini_run(tmp_path_factory):
    """Corrida mínima REAL (modelo sin entrenar, exportado por el mismo exportar_run que usa el pipeline)."""
    run = tmp_path_factory.mktemp("runs") / "mini" / "seed0"
    run.mkdir(parents=True)
    cfg = {
        "nombre": "mini", "escenario": "prueba", "semilla_split": 0,
        "datos": {"fuente": "simulado", "simulado": {"n_por_clase": 10, "duracion_s": 3.0, "fs_vib": 3200.0, "fs_aux": 10.0, "semilla": 0}},
        "ventana": {"largo": 256, "salto": 128, "contexto_aux_s": 2.0},
        "modelo": {"tipo": "cnn", "params": {"d": 16, "parche": 32}},
    }
    _, info = preparar(cfg)
    torch.manual_seed(0)
    modelo = ClasificadorFallas("cnn", info["forma_vib"], info["forma_aux"], len(info["clases"]), d=16, parche=32)
    torch.save(modelo.state_dict(), run / "model.pt")
    (run / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run / "data_info.json").write_text(json.dumps(info), encoding="utf-8")
    exportar_run(run)
    return run
