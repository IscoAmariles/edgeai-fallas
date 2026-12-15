"""Seam B: un escenario puede tener un test fuera de distribución (datos.test) separado de train/val."""
from data import preparar


def _cfg(rpm_test):
    sim = {"n_por_clase": 10, "duracion_s": 3.0, "fs_vib": 3200.0, "rpm_rango": (1500, 3600), "semilla": 0}
    test = {"n_por_clase": 3, "duracion_s": 3.0, "fs_vib": 3200.0, "rpm_rango": rpm_test, "semilla": 1}
    return {"ventana": {"largo": 1024, "salto": 512, "contexto_aux_s": 2.0},
            "datos": {"fuente": "simulado", "simulado": sim, "test": test}}


def test_el_test_fuera_de_distribucion_usa_rpm_que_train_nunca_vio():
    _, info = preparar(_cfg(rpm_test=(900, 1400)))
    rpm = info["rango_rpm"]
    assert rpm["test"][1] < rpm["train"][0], "las rpm de test deben quedar por debajo de todo lo visto en train"
    assert rpm["test"][1] < rpm["val"][0]


def test_train_y_val_salen_solo_del_bloque_simulado_y_test_del_bloque_test():
    _, info = preparar(_cfg(rpm_test=(900, 1400)))
    g = info["n_grabaciones"]
    assert g["test"] == 12            # 3 por clase x 4 clases, todas de datos.test
    assert g["train"] + g["val"] == 40  # 10 por clase x 4 clases, todas de datos.simulado
    assert g["train"] > g["val"] > 0
