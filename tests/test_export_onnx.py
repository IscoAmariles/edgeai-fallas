"""Seam 6: el modelo exportado a ONNX debe dar los mismos logits que el modelo PyTorch."""
import numpy as np
import onnxruntime as ort
import pytest
import torch

from export import exportar_onnx
from models import ClasificadorFallas


@pytest.mark.parametrize("tipo", ["lstm", "transformer", "cnn"])
def test_onnx_fp32_reproduce_los_logits_de_pytorch(tipo, tmp_path):
    torch.manual_seed(0)
    modelo = ClasificadorFallas(tipo, [3, 256], [2, 20], 4, d=16, parche=32).eval()
    vib, aux = torch.randn(5, 3, 256), torch.randn(5, 2, 20)

    ruta = exportar_onnx(modelo, vib[:1], aux[:1], tmp_path / "m.onnx")

    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    for i in range(5):
        onnx_logits = sesion.run(None, {"vib": vib[i : i + 1].numpy(), "aux": aux[i : i + 1].numpy()})[0]
        with torch.no_grad():
            torch_logits = modelo(vib[i : i + 1], aux[i : i + 1]).numpy()
        np.testing.assert_allclose(onnx_logits, torch_logits, atol=1e-4)
