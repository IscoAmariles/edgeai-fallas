"""Seam A: summarize agrupa por escenario, aplica el criterio dentro de cada uno y compara con estadística."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from summarize import resumir

CRITERIO = {"accuracy_minima": 0.95, "latencia_maxima_ms": 50, "desempate": "kb_int8"}
RAIZ = Path(__file__).resolve().parents[1]


def _corrida(runs, exp, modelo, semilla, acc_int8, kb=100, escenario=None, preds=None):
    d = runs / exp / f"seed{semilla}"
    d.mkdir(parents=True)
    m = {"experimento": exp, "modelo": modelo, "semilla": semilla, "parametros": 1000,
         "test": {"accuracy": acc_int8, "f1_macro": acc_int8}}
    if escenario:
        m["escenario"] = escenario
    (d / "metrics.json").write_text(json.dumps(m))
    (d / "export.json").write_text(json.dumps({"int8": {"accuracy": acc_int8, "latencia_mediana_ms": 1.0, "tamano_kb": kb}}))
    if preds:
        np.savez(d / "test_predicciones.npz", ids=preds["ids"], y=preds["y"], pred=preds["pred"])


def test_los_escenarios_no_se_mezclan_y_cada_uno_elige_su_modelo(tmp_path):
    for s in range(3):
        _corrida(tmp_path, "cnn_a", "cnn", s, 1.00, kb=47, escenario="facil")
        _corrida(tmp_path, "lstm_a", "lstm", s, 1.00, kb=90, escenario="facil")
        _corrida(tmp_path, "cnn_b", "cnn", s, 0.90, kb=47, escenario="dificil")   # no cumple en el difícil
        _corrida(tmp_path, "lstm_b", "lstm", s, 0.97, kb=90, escenario="dificil")
    res = resumir(tmp_path, CRITERIO)
    assert set(res) == {"facil", "dificil"}
    assert {f["experimento"] for f in res["facil"]["filas"]} == {"cnn_a", "lstm_a"}
    assert {f["experimento"] for f in res["dificil"]["filas"]} == {"cnn_b", "lstm_b"}
    assert res["facil"]["seleccionado"] == "cnn_a"      # empatan en accuracy; gana el más liviano
    assert res["dificil"]["seleccionado"] == "lstm_b"   # la CNN no cumple la meta en este escenario


def test_una_corrida_sin_escenario_va_a_sin_escenario(tmp_path):
    _corrida(tmp_path, "viejo", "cnn", 0, 0.99)
    assert list(resumir(tmp_path, CRITERIO)) == ["sin_escenario"]


def test_mann_whitney_entre_modelos_del_mismo_escenario_usa_accuracy_por_semilla(tmp_path):
    for s, (a, b) in enumerate(zip([0.90, 0.91, 0.92, 0.93, 0.94], [0.95, 0.96, 0.97, 0.98, 0.99])):
        _corrida(tmp_path, "lstm_x", "lstm", s, a, escenario="x")
        _corrida(tmp_path, "transformer_x", "transformer", s, b, escenario="x")
    comp = resumir(tmp_path, CRITERIO)["x"]["comparaciones"]
    assert len(comp) == 1
    assert {comp[0]["a"], comp[0]["b"]} == {"lstm_x", "transformer_x"}
    assert comp[0]["p"] == pytest.approx(2 / 252)  # separación total con 5 vs 5


def test_ic_por_grabacion_solo_aparece_si_hay_predicciones(tmp_path):
    ids = np.array(["g1", "g1", "g2", "g2", "g3"])
    y = np.array([0, 0, 1, 1, 2])
    for s in range(2):
        _corrida(tmp_path, "con", "cnn", s, 1.0, escenario="x", preds={"ids": ids, "y": y, "pred": y})   # todo correcto
        _corrida(tmp_path, "sin", "lstm", s, 1.0, escenario="x")
    filas = {f["experimento"]: f for f in resumir(tmp_path, CRITERIO)["x"]["filas"]}
    assert filas["con"]["ic_acc_grabacion"] == pytest.approx((1.0, 1.0))
    assert filas["sin"]["ic_acc_grabacion"] is None


def test_el_cli_no_se_cae_con_stdout_cp1252_y_escribe_las_tablas_en_utf8(tmp_path):
    for s in range(2):
        _corrida(tmp_path / "runs", "cnn_a", "cnn", s, 0.99, escenario="facil")
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    r = subprocess.run([sys.executable, str(RAIZ / "src" / "summarize.py"), "--runs", str(tmp_path / "runs"),
                        "--salida", str(tmp_path / "out")], capture_output=True, env=env)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    md = (tmp_path / "out" / "comparativa.md").read_text(encoding="utf-8")
    assert "facil" in md and "≥" in md
