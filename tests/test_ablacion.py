"""Seam C: `entradas` permite entrenar con solo vibración, solo auxiliares o ambas (ablación)."""
import pytest
import torch

from models import ClasificadorFallas


def _modelo(tipo, entradas):
    torch.manual_seed(0)
    return ClasificadorFallas(tipo, [3, 256], [2, 20], 4, d=16, parche=32, entradas=entradas).eval()


def _logits(m, vib, aux):
    with torch.no_grad():
        return m(vib, aux)


@pytest.mark.parametrize("tipo", ["lstm", "transformer", "cnn"])
def test_solo_vibracion_ignora_los_auxiliares(tipo):
    m, vib = _modelo(tipo, "vib"), torch.randn(4, 3, 256)
    assert torch.equal(_logits(m, vib, torch.randn(4, 2, 20)), _logits(m, vib, torch.randn(4, 2, 20) * 50))
    assert not torch.allclose(_logits(m, vib, torch.zeros(4, 2, 20)), _logits(m, torch.randn(4, 3, 256), torch.zeros(4, 2, 20)))


@pytest.mark.parametrize("tipo", ["lstm", "transformer", "cnn"])
def test_solo_auxiliares_ignora_la_vibracion(tipo):
    m, aux = _modelo(tipo, "aux"), torch.randn(4, 2, 20)
    assert torch.equal(_logits(m, torch.randn(4, 3, 256), aux), _logits(m, torch.randn(4, 3, 256) * 50, aux))
    assert not torch.allclose(_logits(m, torch.zeros(4, 3, 256), aux), _logits(m, torch.zeros(4, 3, 256), torch.randn(4, 2, 20)))


def test_ambas_usa_las_dos_entradas_y_es_el_valor_por_defecto():
    m = ClasificadorFallas("cnn", [3, 256], [2, 20], 4, d=16, parche=32).eval()
    vib, aux = torch.randn(4, 3, 256), torch.randn(4, 2, 20)
    base = _logits(m, vib, aux)
    assert not torch.allclose(base, _logits(m, torch.randn(4, 3, 256), aux))
    assert not torch.allclose(base, _logits(m, vib, torch.randn(4, 2, 20)))


def test_entradas_invalidas_se_rechazan():
    with pytest.raises(ValueError):
        ClasificadorFallas("cnn", [3, 256], [2, 20], 4, d=16, parche=32, entradas="otra")
