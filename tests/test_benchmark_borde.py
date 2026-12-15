"""Seam D: el benchmark del borde mide latencia de punta a punta, memoria y coincidencia con la referencia."""
import json

from benchmark_edge import medir_bundle
from empaquetar import empaquetar


def _modelo(mini_run, tmp_path):
    return empaquetar([mini_run], tmp_path / "b") / "modelos" / "mini_seed0"


def test_el_reporte_incluye_latencia_total_memoria_y_coincidencia(mini_run, tmp_path):
    r = medir_bundle(_modelo(mini_run, tmp_path), precision="int8", hilos=1, n_iter=30)
    assert {"precision", "hilos", "n_iter", "lat_modelo_ms", "lat_total_ms", "memoria_rss_mb", "temp_cpu_c",
            "coincidencia_con_referencia", "equipo"} <= set(r)
    for k in ("lat_modelo_ms", "lat_total_ms"):
        assert set(r[k]) == {"mediana", "p95", "max"}
    # la latencia total incluye normalización + modelo, así que nunca puede ser menor que la del modelo solo
    assert r["lat_total_ms"]["mediana"] >= r["lat_modelo_ms"]["mediana"] > 0
    assert r["memoria_rss_mb"] > 0
    assert r["temp_cpu_c"] is None or r["temp_cpu_c"] > 0   # solo hay sensor térmico en la Raspberry
    assert r["coincidencia_con_referencia"] == 1.0
    json.dumps(r)   # el reporte se guarda como JSON


def test_la_coincidencia_baja_si_el_borde_deja_de_reproducir_la_referencia(mini_run, tmp_path):
    m = _modelo(mini_run, tmp_path)
    ref = json.loads((m / "referencia.json").read_text())
    for p in ref:
        for ventanas in ref[p].values():
            ventanas[:] = [(c + 1) % 4 for c in ventanas]   # referencia deliberadamente distinta
    (m / "referencia.json").write_text(json.dumps(ref))
    assert medir_bundle(m, precision="int8", hilos=1, n_iter=5)["coincidencia_con_referencia"] == 0.0
